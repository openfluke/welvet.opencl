#include "welvet/activate.hpp"
#include "welvet/dtype.hpp"
#include "welvet/opencl/cameral.hpp"
#include "welvet/opencl/device.hpp"
#include "welvet/opencl/kernels.hpp"
#include "welvet/runtime/cameral_train.hpp"
#include "welvet/runtime/training.hpp"
#include "welvet/stack.hpp"
#include "welvet/train_mode.hpp"
#include "welvet_c.h"

#include <array>
#include <cstring>
#include <iostream>
#include <memory>

namespace cl = welvet::opencl;

struct Scratch {
  cl::Buffer buffer;
  ~Scratch() { cl::buffer_release(&buffer); }
};

welvet::Status dense_smoke() {
  const std::array weights{1.0f, 2.0f, -1.0f, 1.0f};
  const std::array bias{1.0, -1.0};
  const std::array x{1.0f, 2.0f};
  const std::array grad{2.0f, -4.0f};
  std::array<float, 2> pre{}, post{}, dx{};
  std::array<float, 4> dw{}, updated{};
  double loss = -1;
  const auto status = welvet_dense_normalbp_f32(
      1, 2, 2, static_cast<int>(welvet::Activation::Linear),
      static_cast<int>(welvet::DType::Float32), 0, weights.data(), bias.data(), bias.size(),
      x.data(), grad.data(), 0, 0.25, pre.data(), post.data(), dx.data(), dw.data(),
      updated.data(), &loss);
  if (status.code != 0)
    return welvet::Status::Err(static_cast<welvet::StatusCode>(status.code), status.message);
  if (pre != std::array{6.0f, 0.0f} || post != pre || dx != std::array{6.0f, 0.0f} ||
      dw != std::array{2.0f, 4.0f, -4.0f, -8.0f} ||
      updated != std::array{0.5f, 1.0f, 0.0f, 3.0f} || loss != 0.0)
    return welvet::Status::Err(welvet::StatusCode::Internal, "unexpected Dense forward or backward result");
  std::cout << "GPU Dense: forward, input/weight gradients, and SGD match expected values\n";
  return welvet::Status::Ok();
}

welvet::Status cameral_smoke() {
  float grad = 1.0f;
  const float student = 0.0f, teacher = 1.0f;
  if (auto st = cl::launch_cam_shadow(&grad, &student, &teacher, 1, 0.50000001); !st)
    return st;
  if (grad != 0.0f)
    return welvet::Status::Err(welvet::StatusCode::Internal, "Shadow must round the correction before adding");

  const std::array weights{1.0f, 0x1p-24f, -1.0f, 0.0f};
  const std::array alpha{1.0, 1.0, 1.0, 0.0};
  std::array<float, 4> blended{};
  if (auto st = cl::launch_cam_blend(weights.data(), alpha.data(), blended.data(), 1, 4); !st)
    return st;
  if (blended != std::array<float, 4>{})
    return welvet::Status::Err(welvet::StatusCode::Internal, "CamSync must accumulate the mean in Float32");
  std::cout << "GPU Cameral: Shadow and CamSync match Go Float32 rounding\n";
  return welvet::Status::Ok();
}

welvet::Status dense_rounding_smoke() {
  using namespace welvet;
  const float w = 1.0f;
  dense::Layer layer;
  if (auto st = dense::new_layer(1, 1, Activation::ReLU2, DType::Float32, &w, &layer); !st)
    return st;
  layer.weights.bias = {0x1p-24};
  const TensorF32 x{{1, 1}, {1.0f}};
  TensorF32 pre, post;
  if (auto st = dense::forward_f32(layer, x, &pre, &post); !st) return st;
  if (pre.data != std::vector{1.0f} || post.data != pre.data)
    return Status::Err(StatusCode::Internal, "Dense activation must use the rounded preactivation");

  if (auto st = dense::new_layer(1, 1, Activation::LeakyReLU, DType::Float32, &w, &layer); !st)
    return st;
  pre = {{1, 1}, {-1.0f}};
  const TensorF32 gy{{1, 1}, {5.0f}};
  TensorF32 dx, dw;
  if (auto st = dense::backward_f32(layer, gy, x, pre, &dx, &dw); !st) return st;
  const float want = 0x1.999998p-5f; // float32(5 * float64(float32(0.01)))
  if (dx.data != std::vector{want} || dw.data != dx.data)
    return Status::Err(StatusCode::Internal, "Dense backward must round the activation derivative");
  return Status::Ok();
}

welvet::Status dense_proxy_smoke() {
  using namespace welvet;
  dense::Layer layer;
  if (auto st = dense::new_layer(1, 1, Activation::ReLU, DType::Float16, nullptr, &layer); !st)
    return st;
  const TensorF32 x{{3, 1}, {1e8f, 1.0f, -1e8f}};
  const TensorF32 gy{{3, 1}, {1.0f, 1.0f, 1.0f}};
  TensorF32 dw;
  if (auto st = dense::grad_w_only(layer, gy, x, {}, &dw); !st) return st;
  const float want = cl::runtime_identity().ends_with(":precision=f64") ? 1.0f : 0.0f;
  if (dw.shape != std::vector<std::int64_t>{1, 1} || dw.data != std::vector{want})
    return Status::Err(StatusCode::Internal, "Dense GradWOnly must skip activation with no pre");
  const TensorF32 pre{{3, 1}, {1.0f, -1.0f, 1.0f}};
  if (auto st = dense::grad_w_only(layer, gy, x, pre, &dw); !st) return st;
  if (dw.data != std::vector{0.0f})
    return Status::Err(StatusCode::Internal, "Dense GradWOnly must apply activation when pre is supplied");
  return Status::Ok();
}

welvet::Status mse_rounding_smoke() {
  if (!cl::runtime_identity().ends_with(":precision=f64")) return welvet::Status::Ok();

  // The exact quotient lands halfway between two Float32 numbers. Go
  // layers/parallel divides directly; Go runtime/training scales first.
  namespace training = welvet::runtime::training;
  welvet::TensorF32 pred{{49}, std::vector<float>(49)}, target = pred;
  pred.data[0] = 36.75f + 0x1p-18f;
  target.data[0] = -19.0f * 0x1p-25f;
  welvet::TensorF32 direct, scaled;
  if (auto st = training::mse_grad_parallel(pred, target, &direct); !st) return st;
  if (auto st = training::mse_grad(pred, target, &scaled); !st) return st;
  if (direct.data[0] != 0x1.800004p0f || scaled.data[0] != 0x1.800002p0f)
    return welvet::Status::Err(welvet::StatusCode::Internal, "MSE gradient disagrees with Go rounding");
  return welvet::Status::Ok();
}

welvet::Status step_mixed_smoke() {
  using namespace welvet;
  stack::Layer root;
  auto& parallel = root.children.emplace_back();
  parallel.kind = stack::Kind::Parallel;
  parallel.parallel_nest.dim = parallel.parallel_nest.out_feat = 1;
  parallel.controls.modes = {TrainMode::Freeze, TrainMode::Inherit};
  for (const float w : {1.0f, 2.0f}) {
    auto& branch = parallel.nested.emplace_back();
    branch.kind = stack::Kind::Dense;
    if (auto st = dense::new_layer(1, 1, Activation::Linear, DType::Float16, &w,
                                   &branch.dense_op); !st)
      return st;
  }
  const TensorF32 x{{1, 1}, {1.0f}}, target{{1, 1}, {0.0f}};
  double loss = -1;
  if (auto st = runtime::cameral_train::train_stack_mse(root, x, target, TrainMode::StepBP,
                                                      0.25, &loss); !st)
    return st;
  std::array<float, 2> weights{};
  if (auto st = stack::export_packed_f32(root, weights.data()); !st) return st;
  if (loss != 9.0 || weights != std::array{1.0f, 0.5f})
    return Status::Err(StatusCode::Internal, "StepBP did not honor the frozen Float16 branch");
  return Status::Ok();
}

struct Wire {
  std::vector<uint8_t> bytes;

  template <typename T>
  void put(T value) {
    const auto* start = reinterpret_cast<const uint8_t*>(&value);
    bytes.insert(bytes.end(), start, start + sizeof(value));
  }
};

Wire dense_model_descriptor(bool mesh) {
  Wire descriptor;
  for (int32_t v : {0x314e4d57, mesh ? 2 : 0, mesh ? 3 : 1,
                    mesh ? 1 : 0, mesh ? 1 : 0, mesh ? 3 : 0, mesh ? 1 : 0,
                    int32_t(welvet::stack::Kind::Dense), 2, 1,
                    int32_t(welvet::Activation::Linear), int32_t(welvet::DType::Float32)})
    descriptor.put(v);
  descriptor.put(1.0f);
  descriptor.put(2.0f);
  descriptor.put(int32_t(0)); // child bias count
  for (int i = 0; mesh && i < 2; ++i) descriptor.put(int32_t(welvet::stack::Kind::None));
  for (int i = 0; i < (mesh ? 4 : 2); ++i) { // root and child cameral controls
    descriptor.put(int32_t(0));
    descriptor.put(int32_t(0));
    for (int j = 0; j < 3; ++j) descriptor.put(0.0);
    descriptor.put(int32_t(0)); // no CamSync
  }
  for (int32_t v : {1, int32_t(welvet::DType::Float32), 1, 2}) descriptor.put(v);
  descriptor.put(1.0f);
  descriptor.put(int32_t(2));
  descriptor.put(1.0f);
  descriptor.put(2.0f);
  descriptor.put(int32_t(0)); // packed bytes
  descriptor.put(int32_t(0)); // bias
  if (mesh) {
    for (int i = 0; i < 3; ++i) {
      descriptor.put(int32_t(i == 0)); // enabled Dense, two disabled cells
      for (int j = 0; j < 5; ++j) descriptor.put(int32_t(0)); // no remote links
    }
  }
  return descriptor;
}

welvet::Status model_smoke() {
  const auto descriptor = dense_model_descriptor(false);
  const auto status = [](welvet_status st) {
    return st.code ? welvet::Status::Err(welvet::StatusCode(st.code), st.message) : welvet::Status::Ok();
  };
  welvet_model_session* raw = nullptr;
  if (auto st = status(welvet_model_mount(descriptor.bytes.data(), descriptor.bytes.size(), &raw)); !st)
    return st;
  const std::unique_ptr<welvet_model_session, decltype(&welvet_model_release)> session(raw, welvet_model_release);
  Wire input;
  for (int32_t v : {2, 1, 2}) input.put(v);
  input.put(1.0f);
  input.put(2.0f);
  Wire batch = input;
  for (int32_t v : {2, 1, 1}) batch.put(v);
  batch.put(0.0f);
  double loss = -1;
  if (auto st = status(welvet_model_train_mse(session.get(), int32_t(welvet::TrainMode::NormalBP),
                                             0.125, 1, batch.bytes.data(), batch.bytes.size(), &loss)); !st)
    return st;

  welvet_opencl_blob blob{};
  if (auto st = status(welvet_model_forward(session.get(), input.bytes.data(), input.bytes.size(), &blob)); !st)
    return st;
  float trained = 0;
  if (blob.size == 4 * sizeof(int32_t) + sizeof(float))
    std::memcpy(&trained, blob.data + 4 * sizeof(int32_t), sizeof(trained));
  welvet_opencl_blob_free(&blob);
  if (welvet_model_abi_version() != 1 || loss != 25 || trained != -1.25f)
    return welvet::Status::Err(welvet::StatusCode::Internal, "unexpected model-session training result");

  const auto mesh_descriptor = dense_model_descriptor(true);
  raw = nullptr;
  if (auto st = status(welvet_model_mount(mesh_descriptor.bytes.data(), mesh_descriptor.bytes.size(), &raw)); !st)
    return st;
  const std::unique_ptr<welvet_model_session, decltype(&welvet_model_release)> mesh(raw, welvet_model_release);
  for (const auto mode : {welvet::TrainMode::MeshBP, welvet::TrainMode::MeshTween}) {
    const auto st = welvet_model_train_mse(mesh.get(), int32_t(mode), 0.125, 1,
                                           batch.bytes.data(), batch.bytes.size(), &loss);
    if (st.code != int32_t(welvet::StatusCode::InvalidArgument) ||
        std::string_view(st.message) != "step: empty mesh output")
      return welvet::Status::Err(welvet::StatusCode::Internal,
                                 std::string("expected empty mesh output error, got: ") + st.message);
  }
  std::cout << "GPU model ABI: mount, train, and forward after update match expected values\n";
  return welvet::Status::Ok();
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--list") {
    const auto devices = cl::list_devices();
    for (const auto& d : devices)
      std::cout << '[' << d.index << "] " << d.vendor << ' ' << d.name
                << " driver=" << d.driver << " fp64=" << d.fp64
                << " compute_units=" << d.compute_units << '\n';
    if (devices.empty()) std::cerr << "No available OpenCL GPU with a kernel compiler\n";
    return devices.empty() ? 1 : 0;
  }
  const auto status = []() {
    if (auto st = cl::init_default_device(); !st) return st;
    std::cout << "welvet.opencl " << welvet_version() << '\n' << cl::runtime_identity() << '\n';
    Scratch x, y;
    const std::array in{1.0f, 2.0f, 3.0f, 4.0f};
    std::array<float, 4> out{};
    if (auto st = cl::buffer_alloc(sizeof(in), &x.buffer); !st) return st;
    if (auto st = cl::buffer_alloc(sizeof(out), &y.buffer); !st) return st;
    if (auto st = cl::buffer_upload(&x.buffer, in.data(), sizeof(in)); !st) return st;
    if (auto st = cl::launch_smoke_saxpy(x.buffer.device, y.buffer.device, 2.0f, 1.0f, in.size()); !st)
      return st;
    if (auto st = cl::buffer_download(y.buffer, out.data(), sizeof(out)); !st) return st;
    if (out != std::array{3.0f, 5.0f, 7.0f, 9.0f})
      return welvet::Status::Err(welvet::StatusCode::Internal, "unexpected OpenCL GPU result");
    std::cout << "GPU SAXPY: [3, 5, 7, 9]\n";
    if (auto st = dense_smoke(); !st) return st;
    if (auto st = dense_rounding_smoke(); !st) return st;
    if (auto st = dense_proxy_smoke(); !st) return st;
    if (auto st = cameral_smoke(); !st) return st;
    if (auto st = mse_rounding_smoke(); !st) return st;
    if (auto st = step_mixed_smoke(); !st) return st;
    return model_smoke();
  }();
  if (!status) std::cerr << status.message << '\n';
  return status ? 0 : 1;
}
