#include "strata/kernels/loop_adapter.hpp"

#include <algorithm>
#include <stdexcept>

namespace strata::kernels {

const LoopLoraPair* LoopAdapter::lora(int, int64_t, LoopTarget) const { return nullptr; }

const LoopAdapter& loop_adapter() {
    static const LoopAdapter unloaded;
    return unloaded;
}

bool loop_adapter_load(const std::string&, int, float, int64_t, int64_t, int64_t, std::string& summary,
                       std::string& err) {
    summary.clear();
    err = "--loop-adapter requires the CUDA backend";
    return false;
}

bool loop_adapter_replicate(std::string&) { return true; }
void loop_adapter_free() {}

int64_t loop_extra_gdn_slots(int64_t, int64_t, int64_t) { return 0; }
int64_t loop_extra_qsa_slots(int64_t, int64_t, int64_t) { return 0; }

std::vector<LoopStep> build_loop_schedule(int64_t n_layers, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi) {
    const int64_t interval = std::max<int64_t>(1, qsa_interval);
    layer_lo = std::max<int64_t>(0, layer_lo);
    if (layer_hi < 0 || layer_hi > n_layers) layer_hi = n_layers;

    std::vector<LoopStep> schedule;
    if (layer_hi <= layer_lo) return schedule;
    schedule.reserve(static_cast<size_t>(layer_hi - layer_lo));
    for (int64_t layer = layer_lo; layer < layer_hi; ++layer) {
        LoopStep step;
        step.layer = layer;
        if (layer % interval == interval - 1) step.qsa_slot = layer / interval;
        else step.gdn_slot = layer - layer / interval;
        step.materialize_after = layer == layer_hi - 1;
        step.pending_before = layer > layer_lo;
        schedule.push_back(step);
    }
    return schedule;
}

bool loop_split_cyclic(const std::vector<int64_t>&) { return false; }

std::vector<LoopVisit> build_loop_itinerary(int64_t, int64_t, const std::vector<int64_t>&) { return {}; }

void loop_lora_add(const float*, int, float*, int, int, int64_t, LoopTarget, int, void*) {}
void loop_lora_add_f16(const uint16_t*, int, float*, int, int, int64_t, LoopTarget, int, void*) {}

[[noreturn]] static void require_cuda_loop() {
    throw std::logic_error("loop adapter kernel requires the CUDA backend");
}

void loop_workspace_entry(const float*, const float*, float*, int, int, void*) { require_cuda_loop(); }
void loop_cross_pass_mixer(const float*, const float*, float*, int, int, int, void*) { require_cuda_loop(); }
void loop_gdn_ab_epilogue(const float*, const float*, const float*, const float*, float*, float*, int, int, void*) {
    require_cuda_loop();
}
void loop_cd_hidden(const float*, const float*, float*, float, int, void*) { require_cuda_loop(); }

}  // namespace strata::kernels
