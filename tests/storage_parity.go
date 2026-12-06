// Standalone integration test. Run through scripts/test-native-storage.sh.
package main

// #cgo CFLAGS: -I${SRCDIR}/../include
// #include "welvet_c.h"
import "C"

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"os"
	"regexp"
	"unsafe"

	"github.com/openfluke/welvet/core"
	"github.com/openfluke/welvet/layers/dense"
	"github.com/openfluke/welvet/layers/parallel"
	"github.com/openfluke/welvet/quant"
	"github.com/openfluke/welvet/weights"
)

type wire struct{ bytes.Buffer }

func (w *wire) put(values ...any) {
	for _, v := range values {
		if err := binary.Write(&w.Buffer, binary.LittleEndian, v); err != nil {
			panic(err)
		}
	}
}

func (w *wire) store(s *weights.Store) error {
	var f32 []float32
	if s.DType == core.DTypeFloat32 {
		var err error
		f32, err = s.FlattenF32()
		if err != nil {
			return err
		}
	}
	w.put(int32(s.DType), int32(s.Rows), int32(s.Cols), s.Scale,
		int32(len(f32)), f32, int32(len(s.Native)), s.Native, int32(len(s.Bias)), s.Bias)
	return nil
}

func nativeStatus(s C.welvet_status) error {
	if s.code == 0 {
		return nil
	}
	return fmt.Errorf("OpenCL status %d: %s", int(s.code), C.GoString(&s.message[0]))
}

func data(w *wire) *C.uint8_t { return (*C.uint8_t)(unsafe.Pointer(&w.Bytes()[0])) }

func checkStorage(dtype core.DType, mode parallel.TrainMode) error {
	init := [2][]float32{{0.25, -0.5, 0.75, 0.125}, {-0.25, 0.5, 0.875, -0.125}}
	var descriptor wire
	descriptor.put(int32(0x314e4d57), int32(0), int32(len(init)), [4]int32{})
	layers := make([]*dense.Layer, len(init))
	ops := make([]any, len(init))
	for i, w := range init {
		var err error
		layers[i], err = dense.NewConfigured(2, 2, core.ActivationLinear, dtype, quant.FormatNone, w)
		if err != nil {
			return err
		}
		layers[i].Exec.Backend = core.BackendCPUTiled
		ops[i] = layers[i]
		descriptor.put(int32(1), int32(2), int32(2), int32(core.ActivationLinear), int32(dtype), w, int32(0))
	}
	for range len(layers) + 1 {
		descriptor.put([2]int32{}, [3]float64{}, int32(0)) // no branch modes, modifiers, CamSync
	}
	descriptor.put(int32(len(layers)))
	for _, layer := range layers {
		if err := descriptor.store(layer.Weights); err != nil {
			return err
		}
	}
	var session *C.welvet_model_session
	if err := nativeStatus(C.welvet_model_mount(data(&descriptor), C.size_t(descriptor.Len()), &session)); err != nil {
		return err
	}
	defer C.welvet_model_release(session)

	ref, err := parallel.NewStack(ops...)
	if err != nil {
		return err
	}
	input, target := core.NewTensor[float32](2, 2), core.NewTensor[float32](2, 2)
	copy(input.Data, []float32{0.25, -0.75, 0.5, 0.625})
	copy(target.Data, []float32{-0.5, 0.25, 0.125, -0.75})
	var batch wire
	for _, t := range []*core.Tensor[float32]{input, target} {
		batch.put([3]int32{2, 2, 2}, t.Data)
	}
	// A non-Float32 learning rate also exercises the native Float64 store.
	const lr = 0.190000000001
	for step := 1; step <= 3; step++ {
		if _, err := parallel.TrainStackMSE(ref, input, target, mode, lr); err != nil {
			return fmt.Errorf("Go step %d: %w", step, err)
		}
		var loss C.double
		if err := nativeStatus(C.welvet_model_train_mse(session, C.int32_t(mode), lr, 1, data(&batch), C.size_t(batch.Len()), &loss)); err != nil {
			return fmt.Errorf("step %d: %w", step, err)
		}
		var want wire
		want.put(int32(0x3153574e), int32(len(layers)))
		for _, layer := range layers {
			if err := want.store(layer.Weights); err != nil {
				return err
			}
		}
		want.put(int32(0)) // no operation-specific extras
		var out C.welvet_opencl_blob
		if err := nativeStatus(C.welvet_model_export_weights(session, &out)); err != nil {
			return err
		}
		got := C.GoBytes(unsafe.Pointer(out.data), C.int(out.size))
		C.welvet_opencl_blob_free(&out)
		if !bytes.Equal(want.Bytes(), got) {
			return fmt.Errorf("step %d: native snapshot differs\n  Go     %x\n  OpenCL %x", step, want.Bytes(), got)
		}
	}
	return nil
}

func main() {
	filter := regexp.MustCompile(".")
	if len(os.Args) > 1 {
		var err error
		filter, err = regexp.Compile(os.Args[1])
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(2)
		}
	}
	modes := []parallel.TrainMode{parallel.ModeNormalBP, parallel.ModeTween, parallel.ModeTweenChain,
		parallel.ModeTweenAlt, parallel.ModeTweenSplit, parallel.ModeTweenSplitHeadProxy,
		parallel.ModeTweenSplitLinear, parallel.ModeTweenSplitFastProxy, parallel.ModeTweenSplitLinearCache,
		parallel.ModeTweenSplitHeadProxyAsync, parallel.ModeTweenSplitSparse,
		parallel.ModeStepBP, parallel.ModeStepTween, parallel.ModeStepTweenChain, parallel.ModeStepTweenAlt,
		parallel.ModeStepTweenSplit, parallel.ModeStepTweenSplitHeadProxy, parallel.ModeStepTweenSplitLinear,
		parallel.ModeStepTweenSplitFastProxy, parallel.ModeStepTweenSplitLinearCache,
		parallel.ModeStepTweenSplitHeadProxyAsync, parallel.ModeStepTweenSplitSparse,
		parallel.ModeInherit, parallel.ModeFreeze, parallel.ModeShadow, parallel.ModeAdversarial, parallel.ModeMemory}
	if err := nativeStatus(C.welvet_opencl_init()); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	fmt.Println(C.GoString(C.welvet_runtime_identity()))
	failed, ran := false, false
	for _, mode := range modes {
		if !filter.MatchString(mode.String()) {
			continue
		}
		ran = true
		clean := true
		for _, dtype := range core.AllDTypes {
			if err := checkStorage(dtype, mode); err != nil {
				fmt.Fprintf(os.Stderr, "%s / %s: %v\n", mode, dtype, err)
				failed, clean = true, false
			}
		}
		if clean {
			fmt.Printf("%s: exact native stores across all %d dtypes\n", mode, len(core.AllDTypes))
		}
	}
	if failed {
		os.Exit(1)
	}
	if !ran {
		fmt.Fprintln(os.Stderr, "No modes matched the filter")
		os.Exit(2)
	}
}
