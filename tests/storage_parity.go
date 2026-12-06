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

	"github.com/openfluke/welvet/architecture"
	"github.com/openfluke/welvet/core"
	"github.com/openfluke/welvet/layers/dense"
	"github.com/openfluke/welvet/layers/parallel"
	"github.com/openfluke/welvet/quant"
	"github.com/openfluke/welvet/runtime/backward"
	"github.com/openfluke/welvet/runtime/step"
	"github.com/openfluke/welvet/runtime/training"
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

func (w *wire) denseChild(in, out int, dtype core.DType, init []float32) {
	w.put(int32(1), int32(in), int32(out), int32(core.ActivationLinear), int32(dtype), init, int32(0))
}

func (w *wire) noControls(n int) {
	for range n {
		w.put([2]int32{}, [3]float64{}, int32(0)) // no branch modes, modifiers, CamSync
	}
}

func (w *wire) denseStores(layers []*dense.Layer) error {
	w.put(int32(len(layers)))
	for _, layer := range layers {
		if err := w.store(layer.Weights); err != nil {
			return err
		}
	}
	return nil
}

func checkStorage(dtype core.DType, mode parallel.TrainMode) error {
	init := [2][]float32{{0.25, -0.5, 0.75, 0.125}, {-0.25, 0.5, 0.875, -0.125}}
	var descriptor wire
	var root int32
	var dims [4]int32
	if mode.RequiresGrid() {
		root, dims = 2, [4]int32{2, 1, 1, 1}
	}
	descriptor.put(int32(0x314e4d57), root, int32(len(init)), dims)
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
		descriptor.denseChild(2, 2, dtype, w)
	}
	descriptor.noControls(len(layers) + 1)
	if err := descriptor.denseStores(layers); err != nil {
		return err
	}

	input, target := core.NewTensor[float32](2, 2), core.NewTensor[float32](2, 2)
	copy(input.Data, []float32{0.25, -0.75, 0.5, 0.625})
	copy(target.Data, []float32{-0.5, 0.25, 0.125, -0.75})
	if mode.RequiresGrid() {
		return checkMeshSessionStorage(&descriptor, layers, ops, input, target, mode)
	}
	ref, err := parallel.NewStack(ops...)
	if err != nil {
		return err
	}
	return checkSessionStorage(&descriptor, layers, input, target, mode, 1, func(lr float64) error {
		_, err := parallel.TrainStackMSE(ref, input, target, mode, lr)
		return err
	})
}

func checkMeshSessionStorage(descriptor *wire, layers []*dense.Layer, ops []any, input, target *core.Tensor[float32], mode parallel.TrainMode) error {
	grid := architecture.NewGrid(len(ops), 1, 1, 1)
	grid.Exec.Backend, grid.Exec.MultiCore = core.BackendCPUTiled, false
	for i, op := range ops {
		var meta core.Layer
		switch node := op.(type) {
		case *dense.Layer:
			meta = node.Core
		case *parallel.Layer:
			meta = node.Core
		default:
			return fmt.Errorf("unsupported mesh fixture node %T", op)
		}
		descriptor.put([6]int32{1, 0, 0, 0, 0, 0}) // enabled, no remote link
		if err := grid.BindOp(i, 0, 0, 0, meta, op); err != nil {
			return err
		}
	}
	ticks := len(ops) + 1
	return checkSessionStorage(descriptor, layers, input, target, mode, ticks, func(lr float64) error {
		return trainMeshFixture(grid, input, target, mode, ticks, lr)
	})
}

// Go's Grid clock supplies the temporal tape; only local credit dispatch is
// composed here because Go doesn't expose a single mesh-mode training entry.
func trainMeshFixture(g *architecture.Grid, input, target *core.Tensor[float32], mode parallel.TrainMode, ticks int, lr float64) error {
	state := step.New[float32](g)
	for range ticks {
		state.SetInput(input)
		if _, err := step.Forward(g, state, true); err != nil {
			return err
		}
	}
	gap, err := training.MSEGrad(state.LayerData[len(g.Cells)-1], target)
	if err != nil {
		return err
	}
	if mode == parallel.ModeMeshBP || mode == parallel.ModeMeshTweenChain {
		_, grads, err := step.Backward(g, state, gap)
		if err != nil {
			return err
		}
		for i, cell := range g.Cells {
			if dw := grads[i][1]; dw != nil {
				ref, err := parallel.NewStack(cell.Op)
				if err != nil {
					return err
				}
				if err := parallel.ApplyGradSGDStack(ref, dw, lr); err != nil {
					return err
				}
			}
		}
		return nil
	}
	// Each fixture cell is one mesh-credit leaf. FastProxy and Sparse have
	// no hidden leaves here, but use GradWOnly for their Dense head.
	var rates []float64
	dwOnly := false
	switch mode {
	case parallel.ModeMeshTween:
		rates = []float64{lr * 0.5}
	case parallel.ModeMeshTweenAlt:
		rates = []float64{lr, lr * 0.5}
	case parallel.ModeMeshTweenSplit:
		rates = []float64{lr}
	case parallel.ModeMeshTweenSplitFastProxy, parallel.ModeMeshTweenSplitSparse:
		rates = []float64{lr}
		dwOnly = true
	default:
		return fmt.Errorf("unmapped mesh credit %s", mode)
	}
	for i := len(g.Cells) - 1; i >= 0; i-- {
		cell := &g.Cells[i]
		in, pre := state.HistoryIn[ticks-1][i], state.HistoryPre[ticks-1][i]
		ref, err := parallel.NewStack(cell.Op)
		if err != nil {
			return err
		}
		for _, rate := range rates {
			var dw *core.Tensor[float32]
			if layer, ok := cell.Op.(*dense.Layer); dwOnly && ok {
				dw, err = dense.GradWOnly(layer, gap, in, pre)
			} else {
				_, dw, err = backward.Cell(cell, gap, in, pre)
			}
			if err != nil {
				return err
			}
			if err := parallel.ApplyGradSGDStack(ref, dw, rate); err != nil {
				return err
			}
		}
		// Last-tick credit carries a frozen gap, resetting it on width changes.
		if gap.Len() != in.Len() {
			gap = core.NewTensor[float32](in.Shape...)
		}
	}
	return nil
}

// The combine order is the WMN1 wire enum order.
var parallelCombines = [...]parallel.CombineMode{
	parallel.CombineConcat, parallel.CombineAdd, parallel.CombineAvg, parallel.CombineFilter,
	parallel.CombineMax, parallel.CombineSparseK, parallel.CombineDisagree,
}

func checkParallelStorage(dtype core.DType, code int, combine parallel.CombineMode, mode parallel.TrainMode) error {
	const batch, seq, dim, branches = 2, 2, 3, 3
	values := func(n, seed int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32((i*13+seed)%29-14) / 32
		}
		return out
	}
	cfg := parallel.Config{Dim: dim, OutFeat: dim, Branches: branches, Combine: combine,
		SeqLen: seq, SparseK: 2, DisagreeBeta: 0.375}
	meshRoot := mode.RequiresGrid()
	twoNodes := meshRoot || mode.IsLineStep() || mode == parallel.ModeTweenChain
	outputWidth := cfg.OutDim()
	if mode == parallel.ModeTweenChain {
		// Change widths so the first hop needs the tail's input gradient.
		outputWidth = dim - 1
	}
	inputShape, targetShape := []int{batch, seq, dim}, []int{batch, seq, outputWidth}
	if mode != parallel.ModeNormalBP {
		// Go's Dense tail and local branch updates take rank 2.
		cfg.SeqLen = 0
		inputShape, targetShape = []int{batch * seq, dim}, []int{batch * seq, outputWidth}
	}
	input := core.NewTensor[float32](inputShape...)
	target := core.NewTensor[float32](targetShape...)
	copy(input.Data, values(len(input.Data), 3))
	copy(target.Data, values(len(target.Data), 11))

	packed := values(branches*dim*dim, 7)
	var gate []float32
	if combine == parallel.CombineFilter {
		gate = values(branches*dim, 17)
	}
	ref, err := parallel.NewConfigured(cfg, dtype, quant.FormatNone, packed, gate)
	if err != nil {
		return err
	}
	ref.Exec.Backend = core.BackendCPUTiled

	var descriptor wire
	var layers []*dense.Layer
	var ops []any
	controlCount := 2 + branches // session root, Parallel child and its branches
	if meshRoot {
		descriptor.put(int32(0x314e4d57), int32(2), int32(3), [4]int32{3, 1, 1, 1})
		controlCount += 2 // Dense ingress and tail
		// Keep injected samples away from the shape-changing Concat output.
		init := values(dim*dim, 19)
		ingress, err := dense.NewConfigured(dim, dim, core.ActivationLinear, dtype, quant.FormatNone, init)
		if err != nil {
			return err
		}
		ingress.Exec.Backend = core.BackendCPUTiled
		descriptor.denseChild(dim, dim, dtype, init)
		layers = append(layers, ingress)
		ops = append(ops, ingress)
	} else if twoNodes {
		descriptor.put(int32(0x314e4d57), int32(0), int32(2), [4]int32{}) // two-hop Stack
		controlCount++                                                    // Dense tail
	} else {
		descriptor.put(int32(0x314e4d57), int32(1), int32(1), [4]int32{}) // Parallel root
	}
	descriptor.put(int32(23), int32(code), int32(dim), int32(dim), int32(cfg.SeqLen),
		int32(cfg.SparseK), cfg.DisagreeBeta, int32(branches))
	ops = append(ops, ref)
	for i, op := range ref.Branches {
		layer := op.(*dense.Layer)
		layer.Exec.Backend = core.BackendCPUTiled
		layers = append(layers, layer)
		descriptor.denseChild(dim, dim, dtype, packed[i*dim*dim:(i+1)*dim*dim])
	}
	if ref.Gate == nil {
		descriptor.put(int32(0))
	} else {
		descriptor.put(int32(1))
		descriptor.denseChild(dim, branches, dtype, gate)
		ref.Gate.Exec.Backend = core.BackendCPUTiled
		layers = append(layers, ref.Gate)
	}
	trainGo := func(lr float64) error {
		_, err := parallel.TrainMSE(ref, input, target, mode, lr)
		return err
	}
	if twoNodes {
		tailInput := cfg.OutDim()
		tailInit := values(tailInput*outputWidth, 23)
		tail, err := dense.NewConfigured(tailInput, outputWidth, core.ActivationLinear, dtype, quant.FormatNone, tailInit)
		if err != nil {
			return err
		}
		tail.Exec.Backend = core.BackendCPUTiled
		descriptor.denseChild(tailInput, outputWidth, dtype, tailInit)
		layers = append(layers, tail)
		ops = append(ops, tail)
		if !meshRoot {
			stack, err := parallel.NewStack(ops...)
			if err != nil {
				return err
			}
			trainGo = func(lr float64) error {
				_, err := parallel.TrainStackMSE(stack, input, target, mode, lr)
				return err
			}
		}
	}
	descriptor.noControls(controlCount)
	if err := descriptor.denseStores(layers); err != nil {
		return err
	}

	if meshRoot {
		return checkMeshSessionStorage(&descriptor, layers, ops, input, target, mode)
	}
	return checkSessionStorage(&descriptor, layers, input, target, mode, 1, trainGo)
}

func checkSessionStorage(descriptor *wire, layers []*dense.Layer, input, target *core.Tensor[float32], mode parallel.TrainMode, ticks int, trainGo func(float64) error) error {
	var session *C.welvet_model_session
	if err := nativeStatus(C.welvet_model_mount(data(descriptor), C.size_t(descriptor.Len()), &session)); err != nil {
		return err
	}
	defer C.welvet_model_release(session)

	var batch wire
	for _, t := range []*core.Tensor[float32]{input, target} {
		batch.put(int32(len(t.Shape)))
		for _, d := range t.Shape {
			batch.put(int32(d))
		}
		batch.put(t.Data)
	}
	// A non-Float32 learning rate also exercises the native Float64 store.
	const lr = 0.190000000001
	for step := 1; step <= 3; step++ {
		if err := trainGo(lr); err != nil {
			return fmt.Errorf("Go step %d: %w", step, err)
		}
		var loss C.double
		if err := nativeStatus(C.welvet_model_train_mse(session, C.int32_t(mode), lr, C.int32_t(ticks), data(&batch), C.size_t(batch.Len()), &loss)); err != nil {
			return fmt.Errorf("step %d: %w", step, err)
		}
		var want wire
		want.put(int32(0x3153574e))
		if err := want.denseStores(layers); err != nil {
			return err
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
	if err := nativeStatus(C.welvet_opencl_init()); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	fmt.Println(C.GoString(C.welvet_runtime_identity()))
	failed, ran := false, false
	for _, mode := range parallel.AllTrainModes() {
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
		if mode >= parallel.ModeNormalBP && mode <= parallel.ModeStepTweenSplitSparse {
			for code, combine := range parallelCombines {
				clean := true
				for _, dtype := range core.AllDTypes {
					if err := checkParallelStorage(dtype, code, combine, mode); err != nil {
						fmt.Fprintf(os.Stderr, "%s / Parallel %s / %s: %v\n", mode, combine, dtype, err)
						failed, clean = true, false
					}
				}
				if clean {
					fmt.Printf("%s / Parallel %s: exact native stores across all %d dtypes\n", mode, combine, len(core.AllDTypes))
				}
			}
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
