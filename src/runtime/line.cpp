#include "welvet/runtime/line.hpp"

#include "welvet/runtime/cameral_train.hpp"
#include "welvet/runtime/training.hpp"
#include "welvet/systems/tween.hpp"
#include "welvet/systems/tween_alt.hpp"
#include "welvet/systems/tween_split.hpp"

#include <string>
#include <utility>

namespace welvet::runtime::line {
namespace {

TensorF32 clone_t(const TensorF32& t) {
  TensorF32 o;
  o.shape = t.shape;
  o.data = t.data;
  return o;
}

Status gap_credit(Credit credit) {
  return Status::Gap(std::string("runtime.line Credit ") +
                     std::to_string(static_cast<int>(credit)) + " (unsupported Line credit on OpenCL)");
}

} // namespace

int in_flight(const State& st) { return static_cast<int>(st.flights.size()); }

Status tick(stack::Layer& ops, State* st, const TensorF32& input, const TensorF32* target,
            FlightRole role, double lr, TickResult* out, Credit credit) {
  if (!st || !out) {
    return Status::Err(StatusCode::InvalidArgument, "line: nil state/out");
  }
  if (input.data.empty()) {
    return Status::Err(StatusCode::InvalidArgument, "line: empty input");
  }
  if (role == FlightRole::Train && (!target || target->data.empty())) {
    return Status::Err(StatusCode::InvalidArgument, "line: RoleTrain needs target");
  }

  if (static_cast<int>(credit) < 0 ||
      static_cast<int>(credit) > static_cast<int>(Credit::FamilyTweenSplitSparse))
    return gap_credit(credit);

  std::vector<stack::Child*> flat;
  stack::flatten_ops(ops, &flat);
  const int n = static_cast<int>(flat.size());
  if (n == 0) {
    return Status::Err(StatusCode::InvalidArgument, "line: empty step line");
  }

  Flight fl_new;
  fl_new.role = role;
  fl_new.ins.resize(static_cast<std::size_t>(n));
  fl_new.pres.resize(static_cast<std::size_t>(n));
  fl_new.posts.resize(static_cast<std::size_t>(n));
  if (role == FlightRole::Train) {
    fl_new.target = clone_t(*target);
  }
  st->flights.push_back(std::move(fl_new));

  out->loss = 0.0;
  out->popped_train = false;
  out->action_out = TensorF32{};

  std::vector<Flight> alive;
  alive.reserve(st->flights.size());
  for (std::size_t i = 0; i < st->flights.size(); ++i) {
    Flight& fl = st->flights[i];
    const int layer = fl.stage;
    if (layer < 0 || layer >= n) {
      continue;
    }
    const TensorF32* in = nullptr;
    if (layer == 0) {
      in = &input;
    } else {
      in = &fl.posts[static_cast<std::size_t>(layer - 1)];
    }
    if (!in || in->data.empty()) {
      return Status::Err(StatusCode::InvalidArgument,
                         std::string("line: step bubble at layer ") + std::to_string(layer));
    }

    TensorF32 pre, post;
    if (auto st_f = stack::child_forward(*flat[static_cast<std::size_t>(layer)], *in, &pre, &post);
        !st_f) {
      return Status::Err(st_f.code, std::string("line fwd layer ") + std::to_string(layer) + ": " +
                                        st_f.message);
    }
    fl.ins[static_cast<std::size_t>(layer)] = clone_t(*in);
    fl.pres[static_cast<std::size_t>(layer)] = std::move(pre);
    fl.posts[static_cast<std::size_t>(layer)] = std::move(post);
    fl.stage++;

    if (fl.stage < n) {
      alive.push_back(std::move(fl));
      continue;
    }

    if (fl.role == FlightRole::Action) {
      out->action_out = clone_t(fl.posts[static_cast<std::size_t>(n - 1)]);
      continue;
    }

    double loss = 0.0;
    TensorF32 gy;
    if (auto st_m = training::mse(fl.posts[static_cast<std::size_t>(n - 1)], fl.target, &loss);
        !st_m) {
      return st_m;
    }
    if (auto st_g = training::mse_grad_parallel(fl.posts[static_cast<std::size_t>(n - 1)], fl.target, &gy);
        !st_g) {
      return st_g;
    }
    out->loss = loss;
    out->popped_train = true;

    TensorF32 g = std::move(gy);
    for (int j = n - 1; j >= 0; --j) {
      auto& child = *flat[static_cast<std::size_t>(j)];
      const auto& hop_in = fl.ins[static_cast<std::size_t>(j)];
      const auto& hop_pre = fl.pres[static_cast<std::size_t>(j)];
      const auto& hop_post = fl.posts[static_cast<std::size_t>(j)];
      TensorF32 next;
      Status credit_status;
      if (credit == Credit::FamilyBP) {
        // Go's line BP uses trainOpReturnGradIn, including explicit branch
        // modes in a Parallel hop (e.g. a frozen teacher).
        credit_status = cameral_train::train_child(child, g, hop_in, hop_pre, hop_post,
                                                    TrainMode::NormalBP, lr, &next);
      } else {
        // Local credits: frozen gap; gin = copy gy if same len else zeros (no chain rule).
        if (credit == Credit::FamilyTween) {
          credit_status = systems::tween::apply_projected(child, g, hop_in, lr * 0.5);
        } else if (credit == Credit::FamilyTweenSplit) {
          credit_status = systems::tween_split::apply_split_child(child, g, hop_in, lr);
        } else if (credit == Credit::FamilyTweenAlt) {
          credit_status = systems::tween_alt::apply_alt_child(child, g, hop_in, lr, 1);
        } else {
          // Line credits 4..9 → shared proxy variants 1..6 (HeadProxy…Sparse).
          const auto variant = static_cast<systems::tween_split::Variant>(
              static_cast<int>(credit) - static_cast<int>(Credit::FamilyTweenSplitHeadProxy) + 1);
          credit_status = systems::tween_split::apply_variant_child(child, g, hop_in, lr, variant);
        }
        next.shape = hop_in.shape;
        next.data.assign(hop_in.data.size(), 0.0f);
        if (g.data.size() == next.data.size()) next.data = g.data;
      }
      if (!credit_status) {
        return Status::Err(credit_status.code, std::string("line credit layer ") +
                                                   std::to_string(j) + ": " + credit_status.message);
      }
      g = std::move(next);
    }
  }
  st->flights = std::move(alive);
  return Status::Ok();
}

Status train_mse(stack::Layer& ops, State* st, const TensorF32& input, const TensorF32& target,
                 double lr, double* loss, Credit credit) {
  if (!loss) {
    return Status::Err(StatusCode::InvalidArgument, "line: nil loss");
  }
  TickResult tr;
  if (auto s = tick(ops, st, input, &target, FlightRole::Train, lr, &tr, credit); !s) return s;
  *loss = tr.loss;
  return Status::Ok();
}

} // namespace welvet::runtime::line
