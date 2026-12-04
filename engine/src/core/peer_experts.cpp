// src/core/peer_experts.cpp - see include/strata/core/peer_experts.hpp.
// STRATA_EP_SPLIT_PREFILL (docs/EP_SPLIT_PREFILL.md): with the variable on, the prompt path of the peer card's stage
// reads this cache and res_ as its resident tier (cache(), res_table()).  Tappa 4b (s.13.2): the tier's tail is LENT
// to that prompt path for a prompt read (cache_mut(), res_table_mut(), lend_guard()): generate.cpp lays the stage's
// prompt buffers in the slots >= first after a quiesce(), marks their pairs kNotResident, and refills the same slots
// from the source arena before the next decode window.  With the guard up adapt() does not swap and fused_begin()
// refuses.  Off, none of it is called and the tier is never lent.
#include "strata/core/peer_experts.hpp"

#include "strata/core/device.hpp"   // primary_device() (STRATA_PRIMARY_DEVICE)
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/verify_kernels.hpp"   // gpu_stamp (STRATA_PEER_STAMP)
#include "strata/kernels/window_limits.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <cctype>
#include <climits>
#include <unistd.h>
#endif

namespace strata::core {

static bool g_peer_portable = false;
void set_peer_portable(bool on) { g_peer_portable = on; }
bool peer_portable() { return g_peer_portable; }

namespace {

constexpr int64_t H = strata::kernels::cpu::H;
constexpr int64_t CAP = strata::kernels::kWindowMaxT * 10;   // entries per layer: a window's rows x top-10
constexpr uint64_t kElChunk = 64ull << 20;   // STRATA_PEER2_ELASTIC: VRAM is taken and given back in these
constexpr size_t kElMinSlots = 16;           // ...and the tier never goes below this many experts

struct Meta {                           // one block, uploaded with one copy per layer
    unsigned long long ptr[CAP];
    int32_t start[CAP + 1];
    int32_t dst[CAP];
    int32_t tok[CAP];
    int32_t count[4];                   // [0] groups, [1] entries
    int32_t out_row[CAP];               // multi-GPU: compact row -> entry row in the host `out`
};
// STRATA_PEER_ONE_COPY: the plan's bytes in the shared block, rounded so the rows after it start 256-byte aligned
constexpr size_t kMetaPad = (sizeof(Meta) + 255) / 256 * 256;

/// Switches the calling thread to `dev` and back.  The engine's own thread lives on device 0.
struct On {
    int prev = 0;
    explicit On(int dev) { cudaGetDevice(&prev); if (prev != dev) cudaSetDevice(dev); }
    ~On() { int cur = 0; cudaGetDevice(&cur); if (cur != prev) cudaSetDevice(prev); }
};

/// #2666: `cudaDeviceCanAccessPeer` said yes and `cudaDeviceEnablePeerAccess` succeeded, and on a pair of GPUs behind a host bridge
/// (2x RTX A4000, "PHB" in nvidia-smi topo) `cudaMemcpyPeerAsync` then returned success having moved nothing: the peer's input rows
/// were zeros and the rows it sent back never arrived, so the first prompt's MoE output was garbage and the logits NaN.  Without
/// peer access enabled the same copies are right (the driver stages them).  So the pair is asked once, with a small copy each way,
/// whether the direct path really carries data.  true = both ways exact (or nothing could be tested: the old trust is kept).
/// Returns false when two CUDA GPUs sit behind separate PCIe root ports (PHB / SYS topology) without
/// NVLink / native P2P atomics. On such boards (e.g. Intel Xeon PHB + ACS, 2x RTX A4000) merely calling
/// cudaDeviceEnablePeerAccess + cudaMemcpyPeer can fault GPU 1's CUDA context (unspecified launch failure)
/// or stall at ~98 ms per copy. Skipping P2P upfront avoids poisoning the device and uses fast portable host staging.
bool p2p_topology_safe(int dev0, int dev1) {
    if (const char* np = std::getenv("STRATA_PEER_NO_P2P"); np != nullptr && np[0] != '\0' && std::atoi(np) == 0) return true;
#if !defined(STRATA_USE_HIP)
    int atomic_ok = 0;
    if (cudaDeviceGetP2PAttribute(&atomic_ok, cudaDevP2PAttrNativeAtomicSupported, dev0, dev1) == cudaSuccess && atomic_ok) {
        return true;   // NVLink or true hardware P2P switch with native atomics
    }
    (void) cudaGetLastError();
#if defined(__linux__)
    auto ancestors = [](int d) -> std::vector<std::string> {
        char bdf[64] = {};
        if (cudaDeviceGetPCIBusId(bdf, sizeof(bdf), d) != cudaSuccess) { (void) cudaGetLastError(); return {}; }
        for (char* p = bdf; *p; ++p) *p = (char) std::tolower((unsigned char) *p);
        std::string sys = std::string("/sys/bus/pci/devices/") + bdf;
        char resolved[PATH_MAX] = {};
        if (!realpath(sys.c_str(), resolved)) return {};
        std::vector<std::string> parts;
        std::string s(resolved);
        size_t pos = 0;
        while (pos < s.size()) {
            size_t nxt = s.find('/', pos);
            if (nxt == std::string::npos) nxt = s.size();
            if (nxt > pos) parts.push_back(s.substr(pos, nxt - pos));
            pos = nxt + 1;
        }
        if (!parts.empty()) parts.pop_back();   // drop the GPU's own BDF
        return parts;
    };
    const auto a0 = ancestors(dev0), a1 = ancestors(dev1);
    if (!a0.empty() && !a1.empty()) {
        size_t common_bridges = 0;
        const size_t n = std::min(a0.size(), a1.size());
        for (size_t i = 0; i < n && a0[i] == a1[i]; ++i) {
            // PCI bridge components look like "0000:00:02.0" (contains ':' and '.'), whereas root complex is "pci0000:00"
            if (a0[i].find(':') != std::string::npos && a0[i].find('.') != std::string::npos) ++common_bridges;
        }
        if (common_bridges == 0) return false;   // PHB / NODE / SYS (no shared PCIe switch)
    }
#endif
#endif
    return true;
}

bool p2p_copies_data(int device) {
    constexpr size_t kN = 1 << 14;   // floats
    std::vector<float> h(kN), back(kN);
    for (size_t i = 0; i < kN; ++i) h[i] = 1.0f + (float) ((i * 2654435761u) % 4093u);
    float* d[2] = {nullptr, nullptr};
    cudaStream_t st[2] = {nullptr, nullptr};
    const int dev[2] = {primary_device(), device};
    bool ok = true, tested = true;
    for (int k = 0; k < 2 && tested; ++k) {
        On on(dev[k]);
        if (cudaMalloc((void**) &d[k], kN * 4) != cudaSuccess ||
            cudaStreamCreateWithFlags(&st[k], cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            tested = false;
        }
    }
    double copy_ms = 0.0;
    for (int dir = 0; dir < 2 && tested && ok; ++dir) {   // 0: primary -> peer, 1: peer -> primary
        const int from = dir == 0 ? 0 : 1, to = 1 - from;
        {
            On on(dev[from]);
            if (cudaMemcpy(d[from], h.data(), kN * 4, cudaMemcpyHostToDevice) != cudaSuccess) { tested = false; break; }
        }
        {
            On on(dev[to]);
            if (cudaMemset(d[to], 0, kN * 4) != cudaSuccess) { tested = false; break; }
            const auto t0 = std::chrono::steady_clock::now();
            if (cudaMemcpyPeerAsync(d[to], dev[to], d[from], dev[from], kN * 4, st[to]) != cudaSuccess ||
                cudaStreamSynchronize(st[to]) != cudaSuccess) { tested = false; break; }
            copy_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (cudaMemcpy(back.data(), d[to], kN * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { tested = false; break; }
        }
        ok = std::memcmp(back.data(), h.data(), kN * 4) == 0;
        if (copy_ms > 5.0) break;
    }
    for (int k = 0; k < 2; ++k) {
        On on(dev[k]);
        if (st[k] != nullptr) cudaStreamDestroy(st[k]);
        if (d[k] != nullptr) cudaFree(d[k]);
    }
    if (!tested) { cudaGetLastError(); return false; }
    if (!ok) return false;
    return copy_ms <= 2.0;   // reject stalling PCIe host-bridge P2P (~98 ms/copy) in favor of portable host staging
}

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("peer experts: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

// ---- STRATA_PEER_FUSED helpers (docs/PEER_FUSED.md)

/// An integer knob, `def` when unset or malformed.
int env_int(const char* name, int def) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return def;
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    return end == v ? def : (int) x;
}

/// The kernel's `err` word as words (peer_fused::Err).
const char* fused_err_name(uint32_t e) {
    using namespace strata::core::peer_fused;
    switch (e) {
        case kErrNone: return "no error";
        case kErrTimeoutSeq: return "timeout waiting for the primary's doorbell";
        case kErrTimeoutReady: return "timeout waiting for block 0's plan";
        case kErrTimeoutBarrier: return "timeout at a grid barrier";
        case kErrAbort: return "aborted by the host";
        case kErrPlanOverflow: return "more entries in a step than the plan holds";
        case kErrBadWindow: return "a window geometry the kernel was not built for";
        case kErrBadType: return "a layer's gate/up or down type the kernel has no body for";
        case kErrTimeoutXq: return "timeout waiting for the primary's q8_1 rows of a step (STRATA_PEER2_STAGE)";
        case kErrTimeoutDone: return "timeout waiting for every block's count of the step before last (STRATA_PEER2_SKIP)";
        default: return "unknown";
    }
}

inline void store_u32(uint32_t* p, uint32_t v) { *(volatile uint32_t*) p = v; }
inline uint32_t load_u32(const uint32_t* p) { return *(const volatile uint32_t*) p; }

// STRATA_PEER_NOSWITCH: once refused by the driver the queries go back under the device switch
bool g_noswitch_refused = false;
void noswitch_refuse(cudaError_t e) {
    if (!g_noswitch_refused)
        std::fprintf(stderr, "strata: STRATA_PEER_NOSWITCH: the peer's stream refused a query without the device switch (%s): "
                             "switching the device for the peer's waits from here on\n", cudaGetErrorString(e));
    g_noswitch_refused = true;
    cudaGetLastError();
}

}  // namespace

bool PeerExperts::noswitch() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PEER_NOSWITCH"); return v != nullptr && std::atoi(v) != 0; }();
    return on && !g_noswitch_refused;
}

bool PeerExperts::stamp() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PEER_STAMP"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}

bool PeerExperts::refill_flush() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PEER_REFILL_FLUSH"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}

bool PeerExperts::one_copy() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PEER_ONE_COPY"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}

bool PeerExperts::fused_env() {
    static const bool on = [] { const char* v = std::getenv(peer_fused::kEnvOn); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}

bool PeerExperts::fused_hostwait() {
    static const bool on = [] { const char* v = std::getenv(peer_fused::kEnvHostWait); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}

PeerExperts::~PeerExperts() { close(); }

// ====================================================================================================================
// STRATA_PEER2_ELASTIC=1 (docs/PEER2_ELASTIC.md; the rules are in the header)
// ====================================================================================================================
bool PeerExperts::elastic_env() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PEER2_ELASTIC"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}

int64_t PeerExperts::elastic_free() const {
    On on(device_);
    return (int64_t) device_free_wide();
}

bool PeerExperts::elastic_shrink_by(int64_t bytes, std::string& err) {
    const int64_t have = cache_.slots(), floor = std::min<int64_t>(have, (int64_t) kElMinSlots);
    int64_t n = have;
    while (n > floor && (int64_t) (el_off_[(size_t) have] - el_off_[(size_t) n]) < bytes) --n;
    if (n >= have) return true;   // at the floor: nothing left to give
    for (int64_t s = n; s < have; ++s) {
        const auto& pr = el_plan_[(size_t) s];
        res_[(size_t) (pr.first * n_expert_ + pr.second)] = kNotResident;
    }
    On on(device_);
    if (!ck(cudaDeviceSynchronize(), "elastic: the device before a shrink", err)) return false;   // nothing reads the slots
    if (!cache_.elastic_shrink(n, err)) return false;
    resident_ = n;
    return true;
}

bool PeerExperts::elastic_grow_by(int64_t bytes, std::string& err) {
    const int64_t have = cache_.slots();
    int64_t n = have;
    while (n < (int64_t) el_plan_.size() && (int64_t) (el_off_[(size_t) n + 1] - el_off_[(size_t) have]) <= bytes) ++n;
    if (n == have) return true;
    On on(device_);
    if (!cache_.elastic_grow(std::vector<int64_t>(el_bytes_.begin() + (ptrdiff_t) have, el_bytes_.begin() + (ptrdiff_t) n), err)) return false;
    if (!ck(cudaDeviceSynchronize(), "elastic: the new slots", err)) return false;   // (zeroed on the legacy stream)
    for (int64_t s = have; s < n; ++s) {
        const auto& pr = el_plan_[(size_t) s];
        const uint8_t* b = src_->blob(pr.first, pr.second);
        if (b == nullptr || !cache_.fill_slot_blocking((int32_t) s, b, err, el_bytes_[(size_t) s])) {
            if (err.empty()) err = "elastic: an expert has no copy in RAM";
            std::string e2;   // the slots filled so far are not published: all of them go back
            for (int64_t t = have; t < s; ++t) {
                const auto& q = el_plan_[(size_t) t];
                res_[(size_t) (q.first * n_expert_ + q.second)] = kNotResident;
            }
            (void) cudaDeviceSynchronize();
            (void) cache_.elastic_shrink(have, e2);
            return false;
        }
        res_[(size_t) (pr.first * n_expert_ + pr.second)] = (int32_t) s;
    }
    resident_ = n;
    return true;
}

bool PeerExperts::elastic_tick(std::string& err) {
    if (!el_on_) return true;
    const int64_t need = el_need_.load(std::memory_order_acquire);
    if (need <= 0 || window_open_.load(std::memory_order_acquire)) return true;
    const int64_t before = cache_.slots();
    if (!elastic_shrink_by(need, err)) { err = "peer experts: " + err; return false; }
    el_need_.store(0, std::memory_order_release);
    if (cache_.slots() != before)
        std::fprintf(stderr, "strata peer2 elastic: GPU %d: -%lld experts while writing -> %lld, %.2f GiB\n", device_,
                     (long long) (before - cache_.slots()), (long long) cache_.slots(), cache_.gib());
    return true;
}

void PeerExperts::elastic_start() {
    if (!el_on_ || el_thr_.joinable()) return;
    std::fprintf(stderr, "strata peer2 elastic: GPU %d: on: %lld of %lld planned experts on the card (%.2f GiB), keeps %lld MiB of "
                         "the card free (%lld MiB now)\n", device_, (long long) cache_.slots(), (long long) el_plan_.size(),
                 cache_.gib(), (long long) (el_reserve_ >> 20), (long long) (elastic_free() >> 20));
    el_stop_ = false;
    el_thr_ = std::thread([this] { elastic_loop(); });
}

void PeerExperts::elastic_stop() {
    if (!el_thr_.joinable()) return;
    { std::lock_guard<std::mutex> lk(el_wait_mu_); el_stop_ = true; }
    el_cv_.notify_all();
    el_thr_.join();
}

void PeerExperts::elastic_loop() {
    using Clk = std::chrono::steady_clock;
    constexpr auto kPeriod = std::chrono::milliseconds(250);
    constexpr int64_t kMiB = 1ll << 20, kHyst = 256 * kMiB, kGrowMax = 1024 * kMiB;
    Clk::time_point calm = Clk::now(), last_grow{};
    int64_t low = std::numeric_limits<int64_t>::max();   // the least free VRAM since `calm`
    int backoff = 1;
    auto again = [&] { calm = Clk::now(); low = std::numeric_limits<int64_t>::max(); };
    auto stopped = [&] { std::lock_guard<std::mutex> lk(el_wait_mu_); return el_stop_; };
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(el_wait_mu_);
            if (el_cv_.wait_for(lk, kPeriod, [&] { return el_stop_; })) return;
        }
        const int64_t fr = elastic_free();
        std::string err;
        if (fr < el_reserve_) {
            // a reading near 0 only says "at least this short" (WDDM pages from there on): a whole GiB then
            const int64_t need = fr < 64 * kMiB ? 1024 * kMiB : el_reserve_ - fr + (int64_t) kElChunk;
            if (last_grow.time_since_epoch().count() != 0 && Clk::now() - last_grow < std::chrono::seconds(60))
                backoff = std::min(backoff * 2, 8);   // it grew too far
            last_grow = {};
            again();
            el_need_.store(need, std::memory_order_release);
            std::unique_lock<std::mutex> lk(el_mu_, std::try_to_lock);
            if (!lk.owns_lock() || window_open_.load(std::memory_order_acquire)) continue;   // the request's safe point does it
            const int64_t before = cache_.slots();
            const bool ok = elastic_shrink_by(need, err);
            el_need_.store(0, std::memory_order_release);
            if (!ok) std::fprintf(stderr, "strata peer2 elastic: GPU %d: shrinking failed: %s\n", device_, err.c_str());
            else if (cache_.slots() != before)
                std::fprintf(stderr, "strata peer2 elastic: GPU %d: %lld MiB free: -%lld experts -> %lld, %.2f GiB\n", device_,
                             (long long) (fr / kMiB), (long long) (before - cache_.slots()), (long long) cache_.slots(), cache_.gib());
            continue;
        }
        el_need_.store(0, std::memory_order_release);
        low = std::min(low, fr);
        if (Clk::now() - calm < std::chrono::seconds(5) * backoff) continue;
        int64_t spare = std::min(low - el_reserve_ - kHyst, kGrowMax);
        again();
        if (spare < (int64_t) kElChunk || el_prompt_.load(std::memory_order_acquire)) continue;
        int64_t grown = 0;
        while (spare >= (int64_t) kElChunk && !stopped()) {   // a chunk at a time: a request waits for one at most
            std::unique_lock<std::mutex> lk(el_mu_, std::try_to_lock);
            if (!lk.owns_lock() || el_prompt_.load(std::memory_order_acquire) || window_open_.load(std::memory_order_acquire)) break;
            const int64_t before = cache_.slots();
            if (!elastic_grow_by((int64_t) kElChunk, err)) {
                std::fprintf(stderr, "strata peer2 elastic: GPU %d: growing stopped: %s\n", device_, err.c_str());
                break;
            }
            if (cache_.slots() == before) break;   // the whole plan is on the card
            grown += cache_.slots() - before;
            spare -= (int64_t) kElChunk;
            last_grow = Clk::now();
            if (elastic_free() < el_reserve_) break;   // the next reading gives it back
        }
        if (grown > 0)
            std::fprintf(stderr, "strata peer2 elastic: GPU %d: +%lld experts -> %lld of %lld, %.2f GiB; %lld MiB free\n", device_,
                         (long long) grown, (long long) resident_, (long long) el_plan_.size(), cache_.gib(),
                         (long long) (elastic_free() / kMiB));
        again();
    }
}

void PeerExperts::close() {
    elastic_stop();
    if (device_ < 0) return;
    // STRATA_PEER_FUSED: a window's kernel may still be waiting for a doorbell that will never come: make it leave
    // (abort word + bounded drain) before the stream it runs on is destroyed
    if (fused_on_) fused_abort();
    {
        On on(device_);
        if (stream_) cudaStreamSynchronize(stream_);
        fused_close();
        if (refill_) cudaStreamSynchronize(refill_);
        cache_.close();
        if (d_stage_) cudaFree(d_stage_);   // STRATA_PEER_ONE_COPY: d_x_ and d_meta_ point into it
        else { if (d_x_) cudaFree(d_x_); if (d_meta_) cudaFree(d_meta_); }
        if (d_out_) cudaFree(d_out_);
        if (d_q8_) cudaFree(d_q8_);
        if (d_scratch_) cudaFree(d_scratch_);
        if (h_stage_) cudaFreeHost(h_stage_);
        else { if (h_x_) cudaFreeHost(h_x_); if (h_meta_) cudaFreeHost(h_meta_); }
        if (h_out_) cudaFreeHost(h_out_);
        if (h_stamp_) cudaFreeHost(h_stamp_);
        if (d_gate_vals_) cudaFree(d_gate_vals_);
        if (h_gate_) cudaFreeHost((void*) h_gate_);
        if (h_done_seq_) cudaFreeHost((void*) h_done_seq_);
        if (res_ev_) cudaEventDestroy(res_ev_);
        if (h_res_pin_) cudaFreeHost((void*) h_res_pin_);
        if (d_res_peer_) cudaFree(d_res_peer_);
        if (d_slot_off_peer_) cudaFree(d_slot_off_peer_);
        if (d_plans_) cudaFree(d_plans_);
        if (d_blocks_finished_arr_) cudaFree(d_blocks_finished_arr_);
        if (refill_ev_) cudaEventDestroy(refill_ev_);
        if (stream_) cudaStreamDestroy(stream_);
        if (refill_) cudaStreamDestroy(refill_);
    }
    d_x_ = d_out_ = h_x_ = h_out_ = nullptr;
    d_meta_ = h_meta_ = d_scratch_ = nullptr;
    d_stage_ = h_stage_ = nullptr;
    d_q8_ = nullptr;
    d_sx_ = d_sh_ = nullptr;
    h_stamp_ = m_stamp_ = nullptr;
    stamp_layer_ = -1;
    d_gate_vals_ = nullptr;
    h_gate_ = nullptr;
    h_done_seq_ = nullptr;
    res_ev_ = nullptr;
    h_res_pin_ = nullptr;
    res_ev_pending_ = false;
    d_done_seq_ = nullptr;
    d_blocks_finished_ = nullptr;
    d_res_peer_ = nullptr;
    d_slot_off_peer_ = nullptr;
    d_plans_ = nullptr;
    d_blocks_finished_arr_ = nullptr;
    for (int i = 0; i < 2; ++i) {
        d_seq_[i] = nullptr;
        d_target_flag_p_[i] = nullptr;
        d_m_x_[i] = nullptr;
        d_m_ids_[i] = nullptr;
        d_m_ymiss_[i] = nullptr;
    }
    h_target_flag_ = nullptr;
    d_target_flag_ = nullptr;
    signaled_target_flag_ = false;
    autonomous_ = false;
    seq_ = 0;
    stream_ = refill_ = nullptr;
    refill_ev_ = nullptr;
    lent_.store(false, std::memory_order_release);   // tappa 4b: a closed tier lends nothing
    lent_slots_ = 0;
    device_ = -1;
}

bool PeerExperts::open(int device, const std::vector<std::pair<int32_t, int32_t>>& ranked, const ExpertCache& primary,
                       ExpertSource& src, int64_t n_layers, int64_t n_expert, int reserve_mib, int64_t max_slots,
                       std::string& err, const PeerExperts* before, int ordinal, double share) {
    close();
    ordinal_ = ordinal;
    el_on_ = false;
    el_plan_.clear();
    el_bytes_.clear();
    el_off_.clear();
    left_.clear();
    left_count_ = took_left_ = 0;
    int count = 0;
    if (!ck(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err)) return false;
    if (device < 0 || device >= count || device == primary_device()) {
        err = "peer experts: CUDA device " + std::to_string(device) + " is not a valid secondary GPU (" + std::to_string(count) +
              " devices, primary=" + std::to_string(primary_device()) + "; set CUDA_VISIBLE_DEVICES)";
        return false;
    }
    const auto& lay = strata::kernels::cpu::expert_layout();
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    src_ = &src;
    res_.assign((size_t) (n_layers * n_expert), kNotResident);
    {   // direct access both ways (NVLink or another P2P path): the prompt path copies activations and results over it
        int a = 0, b = 0;
        cudaDeviceCanAccessPeer(&a, primary_device(), device);
        cudaDeviceCanAccessPeer(&b, device, primary_device());
        if (const char* np = std::getenv("STRATA_PEER_NO_P2P"); np != nullptr && std::atoi(np) != 0) a = 0;   // test knob: pretend the pair has no P2P
        p2p_ = a && b;
        if (p2p_ && !p2p_topology_safe(primary_device(), device)) {
            std::fprintf(stderr, "strata: peer GPU %d: GPUs sit behind a PCIe host bridge (PHB/SYS, no shared PCIe switch or NVLink); "
                                 "using portable host-pinned staging instead of P2P (STRATA_PEER_NO_P2P=0 overrides)\n", device);
            p2p_ = false;
        }
        if (p2p_) {
            On on0(primary_device());
            cudaError_t e0 = cudaDeviceEnablePeerAccess(device, 0);
            if (e0 == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); e0 = cudaSuccess; }
            On on1(device);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(primary_device(), 0);
            if (e1 == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); e1 = cudaSuccess; }
            p2p_ = e0 == cudaSuccess && e1 == cudaSuccess;
            // recommend, never force: the direct path is used only if a test copy each way arrives exact (#2666)
            if (p2p_ && !p2p_copies_data(device)) {
                std::fprintf(stderr, "strata: peer GPU %d: peer access is enabled but a test copy between the two GPUs arrived wrong "
                                     "(a host bridge between them, no real P2P): the prompt path takes the host route instead "
                                     "(STRATA_PEER_NO_P2P=1 does that by hand)\n", device);
                { On q0(primary_device()); cudaDeviceDisablePeerAccess(device); cudaGetLastError(); }
                { On q1(device); cudaDeviceDisablePeerAccess(primary_device()); cudaGetLastError(); }
                p2p_ = false;
            }
        }
    }
    On on(device);
    device_ = device;
    // scratch first, so the slots take what is really left
    int64_t ff = strata::kernels::cpu::FF;
    if (lay.native)
        for (const auto& f : lay.fmt) ff = std::max<int64_t>(ff, f.n_ff);
    const size_t scratch = std::max<size_t>((size_t) strata::kernels::moe_hit_grouped_scratch_bytes(CAP, H, ff),
                                            strata::kernels::native_expert_scratch_bytes(CAP, ff));
    // STRATA_PEER_ONE_COPY: the plan (kMetaPad bytes) and the activation rows in one block on each side, one copy a layer
    const bool one = one_copy();
    const size_t stage = kMetaPad + (size_t) CAP * H * sizeof(float);
    const bool alloc_ok =
        ck(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream", err) &&
        ck(cudaStreamCreateWithFlags(&refill_, cudaStreamNonBlocking), "refill stream", err) &&
        ck(cudaEventCreateWithFlags(&refill_ev_, cudaEventDisableTiming), "event", err) &&
        (one ? ck(cudaHostAlloc(&h_stage_, stage, cudaHostAllocPortable | cudaHostAllocMapped), "plan + input staging", err) &&
               ck(cudaMalloc(&d_stage_, stage), "plan + input", err)
             : ck(cudaHostAlloc((void**) &h_x_, (size_t) CAP * H * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "input staging", err) &&
               ck(cudaHostAlloc(&h_meta_, sizeof(Meta), cudaHostAllocPortable | cudaHostAllocMapped), "plan staging", err) &&
               ck(cudaMalloc((void**) &d_x_, (size_t) CAP * H * sizeof(float)), "input", err) &&
               ck(cudaMalloc(&d_meta_, sizeof(Meta)), "plan", err)) &&
        ck(cudaHostAlloc((void**) &h_out_, (size_t) CAP * H * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "result staging", err) &&
        ck(cudaMalloc((void**) &d_out_, (size_t) CAP * H * sizeof(float)), "result", err) &&
        ck(cudaMalloc((void**) &d_q8_, (size_t) CAP * (H / 32) * 36), "activations", err) &&
        ck(cudaMalloc(&d_scratch_, scratch), "scratch", err);
    if (!alloc_ok) { close(); return false; }
    if (one) {   // the plan at the start of the block, the rows after it
        h_meta_ = h_stage_;
        d_meta_ = d_stage_;
        h_x_ = (float*) ((uint8_t*) h_stage_ + kMetaPad);
        d_x_ = (float*) ((uint8_t*) d_stage_ + kMetaPad);
    }
    if (stamp()) {   // STRATA_PEER_STAMP: the stamp page, mapped so the host reads it without a copy
        const size_t n = (size_t) n_layers * 2;
        if (!ck(cudaHostAlloc((void**) &h_stamp_, n * sizeof(unsigned long long), cudaHostAllocPortable | cudaHostAllocMapped), "stamp page", err) ||
            !ck(cudaHostGetDevicePointer((void**) &m_stamp_, h_stamp_, 0), "stamp page device pointer", err)) {
            close();
            return false;
        }
        std::memset(h_stamp_, 0, n * sizeof(unsigned long long));
        spans_us_.clear();
        span_us_total = 0;
    }
    if (strata::kernels::cpu::hadamard_spec().any()) {   // APR: this device's copies of the sign vectors
        d_sx_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) H), (int) H);
        d_sh_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) ff), (int) ff);
    }

    // the pairs the primary does not hold, in rank order, as many as fit
    size_t free_b = 0, total_b = 0;
    if (!ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err)) { close(); return false; }
    const uint64_t reserve = (uint64_t) std::max(reserve_mib, 128) << 20;
    const uint64_t budget = free_b > reserve ? free_b - reserve : 0;
    std::vector<std::pair<int32_t, int32_t>> pick;
    std::vector<int64_t> sizes;
    uint64_t used = 0;
    // s.11.3 (STRATA_PEER2_SHARE): the first server leaves one candidate every 1/share to the second, counted over its
    // candidates in rank order up to where its budget ends (the pairs after that end go to the second anyway)
    const bool leave = ordinal == 0 && before == nullptr && share > 0.0 && share <= 0.5;
    if (leave) left_.assign((size_t) (n_layers * n_expert), 0);
    int64_t cand = 0;
    for (const auto& pr : ranked) {
        if (primary.slot_of(pr.first, pr.second) >= 0) continue;
        // two servers: the second takes the NEXT pairs of the ranking, the ones the first server did not fit either
        // (its tier ends where its budget ended, in rank order), so a pair lives on one card
        if (before != nullptr && before->has(pr.first, pr.second)) continue;
        if (leave) {
            const int64_t c = cand++;
            if ((int64_t) ((double) (c + 1) * share) > (int64_t) ((double) c * share)) {
                left_[(size_t) (pr.first * n_expert + pr.second)] = 1;
                ++left_count_;
                continue;   // the second server's: it skips what this one holds, so it finds this pair free
            }
        }
        const uint64_t b = lay.blob_bytes(pr.first);
        const uint64_t b256 = lay.native ? (b + 255) / 256 * 256 : lay.max_blob;
        if (used + b256 > budget) break;
        if (max_slots > 0 && (int64_t) pick.size() >= max_slots) break;
        used += b256;
        pick.push_back(pr);
        sizes.push_back((int64_t) b);
        if (before != nullptr && before->left_for_next(pr.first, pr.second)) ++took_left_;   // the second: a hot pair the first left it
    }
    if (leave) {
        // the pairs left after the first server's end were never its (the second takes them as the next of the
        // ranking): only those left BEFORE the end count as "left", so the log says what really moved
        int64_t beyond = 0;
        if (!pick.empty()) {
            const auto& last = pick.back();
            bool past = false;
            for (const auto& pr : ranked) {
                if (past && left_[(size_t) (pr.first * n_expert + pr.second)] != 0) { left_[(size_t) (pr.first * n_expert + pr.second)] = 0; ++beyond; }
                if (pr == last) past = true;
            }
        }
        left_count_ -= beyond;
    }
    if (pick.empty()) { err = "peer experts: no room or no expert left for the peer"; close(); return false; }
    // STRATA_EP_SPLIT_PREFILL: the stage's prompt MMQ reads a resident expert in its slot only when the slot has the
    // guard (ExpertCache::set_slot_guard, Prefill::slot_guard_bytes); it is NOT asked here because strata_prefill links
    // strata_engine (this file), so the call would be circular: the stage falls back to the gather for those experts
    // (slower, the same bits), as docs/EP_SPLIT_PREFILL.md s.10 says.  Not an allocation, not a behavior change.
    // Tappa 4b (s.13.2): the slots are sized a layer (open_sized), so `slot_offsets()` exists and generate.cpp's
    // `split_lend_slots` / `relayout` can take the tier's tail (the slots >= first: the pairs picked last here, the
    // coldest in rank order) as the stage's prompt buffers, as it does with the primary's cache.  The fill order
    // below is what makes the tail the cold end: slot 0 is the hottest pair the primary does not hold.
    // STRATA_PEER2_ELASTIC: `pick` (what the reserve allows, as without it) is the plan; what opens now is the part of it
    // the card really has room for, and the rest comes when there is
    bool opened = false;
    if (ordinal_ == 1 && elastic_env() && lay.native) {
        const char* a2 = std::getenv("STRATA_PEER2_ADAPT");
        if (a2 != nullptr && std::atoi(a2) != 0) {
            std::fprintf(stderr, "strata peer2 elastic: off: STRATA_PEER2_ADAPT=1 moves the pairs the plan keeps in place\n");
        } else {
            el_reserve_ = (int64_t) std::max(64, env_int("STRATA_PEER2_ELASTIC_RESERVE_MIB", 600)) << 20;
            const int64_t room = elastic_free() - el_reserve_;
            std::vector<uint64_t> off(sizes.size() + 1, 0);
            for (size_t i = 0; i < sizes.size(); ++i) off[i + 1] = off[i] + (uint64_t) (sizes[i] + 255) / 256 * 256;
            size_t live = sizes.size();
            while (live > 0 && (int64_t) off[live] + (int64_t) kElChunk > room) --live;   // (whole chunks are mapped)
            live = std::min(sizes.size(), std::max(live, kElMinSlots));
            const std::vector<int64_t> first(sizes.begin(), sizes.begin() + (ptrdiff_t) live);
            std::string why;
            if (cache_.open_sized_elastic(first, n_layers, n_expert, off.back() + kElChunk, kElChunk, why)) {
                opened = el_on_ = true;
                el_plan_ = pick;
                el_bytes_ = sizes;
                el_off_ = std::move(off);
                pick.resize(live);
            } else {
                std::fprintf(stderr, "strata peer2 elastic: off: %s\n", why.c_str());
            }
        }
    }
    if (!opened)
        opened = lay.native ? cache_.open_sized(sizes, n_layers, n_expert, err)
                            : cache_.open((int64_t) pick.size(), n_layers, n_expert, (int64_t) lay.max_blob, err);
    if (!opened) { err = "peer experts: " + err; close(); return false; }
    // open() zeroes the arena with cudaMemset on the legacy stream, which is not ordered against the non-blocking
    // refill stream: wait for it, or the zeroing can land on top of the fills
    if (!ck(cudaDeviceSynchronize(), "arena zeroing", err)) { close(); return false; }
    // mapped reads: advise the next kAhead pairs so their reads overlap
    constexpr size_t kAhead = 256;
    const bool advise = src.advise_pairs(pick.data(), (int64_t) std::min(kAhead, pick.size()));
    for (size_t i = 0; i < pick.size(); ++i) {
        const auto& pr = pick[i];
        if (advise && i + kAhead < pick.size()) (void) src.advise_pairs(&pick[i + kAhead], 1);
        const int32_t slot = cache_.admit(pr.first, pr.second);
        const uint8_t* b = src.blob(pr.first, pr.second);
        if (slot < 0 || b == nullptr || !cache_.fill_slot_blocking(slot, b, err, (int64_t) lay.blob_bytes(pr.first))) {
            err = "peer experts: fill failed: " + err;
            close();
            return false;
        }
        res_[(size_t) (pr.first * n_expert + pr.second)] = slot;
    }
    const auto& f0 = pick.front();
    if (!cache_.verify_slot(res_[(size_t) (f0.first * n_expert + f0.second)], src.blob(f0.first, f0.second), err,
                            (int64_t) lay.blob_bytes(f0.first))) {
        err = "peer experts: " + err;
        close();
        return false;
    }
    resident_ = (int64_t) pick.size();
    // STRATA_PEER_FUSED: the persistent kernel's shape, page and buffers (still under the peer's device).  A pack the
    // fused kernel is not built for keeps the per-layer path with a line on stderr; a CUDA error closes the tier.
    if (fused_env() && !fused_open(err)) { close(); return false; }
    static const bool auto_env = [] {
        const char* e = std::getenv("STRATA_PEER_AUTONOMOUS");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (auto_env && !fused_on_ && direct_mode()) {   // (the fused server has its own plan on the card)
        if (cudaMalloc((void**) &d_res_peer_, res_.size() * sizeof(int32_t)) == cudaSuccess) {
            cudaMemcpy(d_res_peer_, res_.data(), res_.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        }
        if (cache_.slot_offsets() != nullptr) {
            size_t n_slots = (size_t) cache_.slots();
            if (cudaMalloc((void**) &d_slot_off_peer_, (n_slots + 1) * sizeof(unsigned long long)) == cudaSuccess) {
                cudaMemcpy(d_slot_off_peer_, cache_.slot_offsets(), (n_slots + 1) * sizeof(unsigned long long), cudaMemcpyHostToDevice);
            }
        }
        cudaMalloc((void**) &d_plans_, 256 * sizeof(PeerPlanDevice));
        cudaMalloc((void**) &d_blocks_finished_arr_, 256 * sizeof(int));
        cudaMemset(d_blocks_finished_arr_, 0, 256 * sizeof(int));
        autonomous_ = (d_res_peer_ != nullptr && d_plans_ != nullptr && d_blocks_finished_arr_ != nullptr);
        if (autonomous_) {   // the table's later uploads (apply_pending, flip_pending) go from pinned memory and are ordered by an event
            autonomous_ = cudaHostAlloc((void**) &h_res_pin_, res_.size() * sizeof(int32_t), cudaHostAllocPortable) == cudaSuccess &&
                          cudaEventCreateWithFlags(&res_ev_, cudaEventDisableTiming) == cudaSuccess;
            if (!autonomous_) (void) cudaGetLastError();
        }
    } else {
        autonomous_ = false;
    }
    if (auto_env) {
        std::fprintf(stderr, "strata peer: STRATA_PEER_AUTONOMOUS requested: buffers %s (p2p=%d, direct=%d); the main card and the experts decide below\n",
                     autonomous_ ? "ready" : "not available", (int) p2p_, (int) direct_mode());
    }
    return true;
}

bool PeerExperts::direct_mode() {
    static const bool v = [] { const char* e = std::getenv("STRATA_PEER_DIRECT"); return e == nullptr || std::atoi(e) != 0; }();
    return v;
}

void PeerExperts::set_target_flag(volatile uint32_t* h_flag) {
    h_target_flag_ = h_flag;
    d_target_flag_ = nullptr;
    if (h_flag != nullptr && device_ >= 0) {
        On on(device_);
        cudaError_t e = cudaHostGetDevicePointer((void**) &d_target_flag_, (void*) h_flag, 0);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "strata peer: cudaHostGetDevicePointer failed for target flag: %s\n",
                         cudaGetErrorString(e));
            (void) cudaGetLastError();
            d_target_flag_ = nullptr;
        } else {
            static const bool ds = [] { const char* e = std::getenv("STRATA_PEER_DIRECT_SIGNAL"); return e != nullptr && std::atoi(e) != 0; }();
            if (ds)   // (the mapped flag is bound whenever a peer exists; it is only signalled with STRATA_PEER_DIRECT_SIGNAL=1)
                std::fprintf(stderr, "strata peer: direct hardware flag handoff enabled (d_target_flag_=%p)\n", (void*) d_target_flag_);
        }
    }
}

bool PeerExperts::bind_verifier_buffers(int par, volatile uint32_t* h_seq, volatile uint32_t* h_flag,
                                       const float* h_x, const int32_t* h_ids, float* h_ymiss) {
    if (device_ < 0 || par < 0 || par >= 2) return false;
    On on(device_);
    bool ok = true;
    if (h_seq) ok &= (cudaHostGetDevicePointer((void**) &d_seq_[par], (void*) h_seq, 0) == cudaSuccess);
    if (h_flag) ok &= (cudaHostGetDevicePointer((void**) &d_target_flag_p_[par], (void*) h_flag, 0) == cudaSuccess);
    if (h_x) ok &= (cudaHostGetDevicePointer((void**) &d_m_x_[par], (void*) h_x, 0) == cudaSuccess);
    if (h_ids) ok &= (cudaHostGetDevicePointer((void**) &d_m_ids_[par], (void*) h_ids, 0) == cudaSuccess);
    if (h_ymiss) ok &= (cudaHostGetDevicePointer((void**) &d_m_ymiss_[par], (void*) h_ymiss, 0) == cudaSuccess);
    if (!ok) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata peer: bind_verifier_buffers failed for par=%d\n", par);
        return false;
    }
    if (par == 0 && d_target_flag_p_[0]) d_target_flag_ = d_target_flag_p_[0];
    return true;
}

bool PeerExperts::launch_window(int par, int64_t lb, int64_t le, int T, int k, uint32_t want_flag_start, int G) {
    if (device_ < 0 || par < 0 || par >= 2 || !autonomous_) return false;
    uint32_t* const d_seq = d_seq_[par];
    uint32_t* const d_flag = d_target_flag_p_[par];
    const float* const d_x_m = d_m_x_[par];
    const int32_t* const d_ids_m = d_m_ids_[par];
    float* const d_ymiss_m = d_m_ymiss_[par];
    if (!d_seq || !d_flag || !d_x_m || !d_ids_m || !d_ymiss_m || !d_plans_ || !d_res_peer_) return false;

    if (G < 1) G = 1;
    On on(device_);
    const cudaStream_t s = stream_;
    // the residency table follows the swaps' copies on refill_: this window's plan kernels read it only after the upload landed
    if (res_ev_pending_ && res_ev_ != nullptr) { cudaStreamWaitEvent(s, res_ev_, 0); res_ev_pending_ = false; }
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native) return false;

    // nothing is queued for a window the plan cannot hold: a refusal half way would leave the peer's wait kernels spinning
    if ((int64_t) (G == 2 ? (T + 1) / 2 : T) * k > kPeerPlanCap || (int64_t) (G == 2 ? (T + 1) / 2 : T) * k > CAP) return false;
    const int64_t total_steps = (le - lb) * G;
    for (int64_t step = 0; step < total_steps; ++step) {
        const int64_t l = lb + step / G;
        const int grp = (int) (step % G);
        const uint32_t want = want_flag_start + (uint32_t) step;
        const int tb = G == 2 ? (grp == 0 ? 0 : (T + 1) / 2) : 0;
        const int te = G == 2 ? (grp == 0 ? (T + 1) / 2 : T) : T;
        const int n = te - tb;
        const int n_entries = n * k;
        if (n_entries > CAP || n_entries > kPeerPlanCap) return false;   // (the plan's arrays hold kPeerPlanCap entries)

        const auto& f = lay.fmt[(size_t) l];

        strata::kernels::wait_flag_ge(d_seq, want, s);

        PeerPlanDevice* pl = d_plans_ + (step % 256);
        strata::kernels::peer_plan(
            d_ids_m + (size_t) tb * k, (int) n_entries, k,
            d_res_peer_ + (size_t) l * (size_t) n_expert_, (int) n_expert_,
            cache_.device_slot(0), d_slot_off_peer_, (long long) lay.blob_bytes(l),
            pl->ptr, pl->start, pl->count, pl->dst, pl->tok, pl->out_row, s
        );

        const float* cur_x = d_x_m + (size_t) tb * H;
        if (f.had_gu) {
            strata::kernels::hadamard_rows(cur_x, d_x_, n, H, f.had_block, d_sx_, s);
            strata::kernels::quantize_q8_1_rows(d_x_, n, H, d_q8_, s);
        } else {
            strata::kernels::quantize_q8_1_rows(cur_x, n, H, d_q8_, s);
        }

        auto L = strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
        if (f.had_d) { L.had_block = f.had_block; L.d_signs = d_sh_; }
        strata::kernels::native_expert_grouped(
            L, pl->ptr, pl->start, pl->count, pl->dst, pl->tok,
            CAP, CAP, d_q8_, d_scratch_, d_out_, s
        );

        strata::kernels::scatter_rows_and_signal_fixed_f32(
            d_out_, d_ymiss_m + (size_t) tb * k * H, pl->out_row, pl->count + 1, (int) n_entries, H,
            d_blocks_finished_arr_ + (step % 256), s, d_flag, want
        );
    }
    return true;
}

bool PeerExperts::launch(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k,
                         const int32_t* kind, std::string& err, float* out, uint32_t want_flag, int32_t mine) {
    if (autonomous_) {
        signaled_target_flag_ = true;
        launched_direct_ = true;
        return true;
    }
    const bool direct = direct_mode() && out != nullptr;
    struct Timer {
        double& acc;
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~Timer() { acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }
    } timer{ms_launch};
    launched_direct_ = false;
    signaled_target_flag_ = false;
    launched_rows_ = 0;
    row_of_.clear();
    const int64_t n = n_tok * k;
    if (n > CAP) { err = "peer experts: window too large"; return false; }
    Meta& m = *(Meta*) h_meta_;
    int groups = 0, rows = 0;
    // distinct experts in routing order; each one's entries become compact rows (`mine`: this server's kind code,
    // 2 for the first server as always, 3 for the second)
    for (int64_t i = 0; i < n; ++i) {
        if (kind[i] != mine) continue;
        bool seen = false;
        for (int64_t j = 0; j < i; ++j)
            if (kind[j] == mine && ids[j] == ids[i]) { seen = true; break; }
        if (seen) continue;
        // STRATA_PEER_FUSED: inside a window the slot comes from the window's table (the one has() answered from)
        const int32_t slot = window_open_ ? own_win_[(size_t) (layer * n_expert_ + ids[i])]
                                          : res_[(size_t) (layer * n_expert_ + ids[i])];
        if (slot < 0) { err = "peer experts: an entry was planned for the peer but is not resident"; return false; }
        m.ptr[groups] = (unsigned long long) cache_.device_slot(slot);
        m.start[groups] = rows;
        for (int64_t j = i; j < n; ++j)
            if (kind[j] == mine && ids[j] == ids[i]) {
                m.dst[rows] = rows;
                m.tok[rows] = (int32_t) (j / k);
                m.out_row[rows] = (int32_t) j;
                row_of_.push_back((int32_t) j);
                ++rows;
            }
        ++groups;
        ++experts_;
    }
    if (window_open_) {
        // STRATA_PEER_FUSED: the kernel on the peer reads the same ids from the mapped page, plans with the same
        // table and writes the rows itself: here only the host's count of the step, for fused_end's check against
        // the kernel's `cnt[s]`.  No copy, no launch, nothing on the stream.  The plan above went into h_meta_ as
        // always; nothing reads it.
        if (out == nullptr) { err = "peer experts: fused: the step has no host rows for the kernel to write"; return false; }
        if (step_ >= win_steps_) {
            err = "peer experts: fused: step " + std::to_string(step_) + " is past the window's " + std::to_string(win_steps_);
            return false;
        }
        expect_[(size_t) step_] = ((uint32_t) groups << 16) | (uint32_t) rows;
        if (groups > 0) {
            m.start[groups] = rows;
            m.count[0] = groups;
            m.count[1] = rows;
            entries_ += rows;
            ++launches;
        } else if (skip_ && h_empty_ != nullptr) {
            // s.11.1 (STRATA_PEER2_SKIP): nothing of this server at this step - said to the primary's graph node (and to
            // finish() under HOSTWAIT) with the step's ring in the empty word, so nobody waits the kernel's round trip
            // over the link for a flag that carries no rows.  The kernel still serves the step (cnt[s] = 0, its flag).
            store_u32(h_empty_ + step_, (uint32_t) step_ + 1u);
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        launched_rows_ = rows;
        launched_direct_ = true;   // the kernel writes the mapped rows: the pool must not zero them
        ++step_;
        return true;
    }
    if (groups == 0) return true;
    m.start[groups] = rows;
    m.count[0] = groups;
    m.count[1] = rows;
    entries_ += rows;
    launched_rows_ = rows;
    // direct: x is the verifier's pinned (portable) doorbell row block - copied from where it is
    // (STRATA_PEER_ONE_COPY: into the shared block first, so the plan and the rows go up in one copy)
    const bool one = h_stage_ != nullptr;
    if (!direct || one) std::memcpy(h_x_, x, (size_t) (n_tok * H) * sizeof(float));
    On on(device_);
    const cudaStream_t s = stream_;
    // STRATA_PEER_STAMP: the layer's GPU span starts here, before the first copy (the stamp is a one-thread kernel)
    if (m_stamp_ != nullptr) { stamp_layer_ = layer; strata::kernels::gpu_stamp(m_stamp_, (int) (layer * 2), s); }
    if (one) {
        if (!ck(cudaMemcpyAsync(d_stage_, h_stage_, kMetaPad + (size_t) (n_tok * H) * sizeof(float), cudaMemcpyHostToDevice, s), "plan + input", err))
            return false;
    } else if (!ck(cudaMemcpyAsync(d_x_, direct ? x : h_x_, (size_t) (n_tok * H) * sizeof(float), cudaMemcpyHostToDevice, s), "input", err) ||
               !ck(cudaMemcpyAsync(d_meta_, h_meta_, sizeof(Meta), cudaMemcpyHostToDevice, s), "plan", err)) {
        return false;
    }
    Meta* dm = (Meta*) d_meta_;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (lay.native) {
        const auto& f = lay.fmt[(size_t) layer];
        // APR: Hadamard-folded gate/up take H (s * x); d_x_ is this device's private copy, rotated in place
        if (f.had_gu) strata::kernels::hadamard_rows(d_x_, d_x_, n_tok, H, f.had_block, d_sx_, s);
        strata::kernels::quantize_q8_1_rows(d_x_, n_tok, H, d_q8_, s);
        auto L = strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
        if (f.had_d) { L.had_block = f.had_block; L.d_signs = d_sh_; }
        strata::kernels::native_expert_grouped(L, dm->ptr, dm->start, dm->count, dm->dst, dm->tok, groups, rows, d_q8_,
                                               d_scratch_, d_out_, s);
    } else {
        err = "peer experts: only native packs are supported";
        return false;
    }
    ++seq_;
    static const bool direct_signal_env = [] {
        const char* e = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        return e != nullptr && std::atoi(e) != 0;
    }();
    uint32_t* const flag_target = (direct && direct_signal_env && want_flag > 0) ? d_target_flag_ : nullptr;
    if (direct) {   // the rows straight into the host `out` (zero-copy, coalesced float4 writes)
        try {
            if (d_blocks_finished_ != nullptr) {
                strata::kernels::scatter_rows_and_signal_f32(d_out_, out, dm->out_row, rows, H, d_done_seq_, seq_,
                                                             d_blocks_finished_, s, flag_target, want_flag);
            } else {
                strata::kernels::scatter_rows_f32(d_out_, out, dm->out_row, rows, H, s);
                if (flag_target != nullptr) strata::kernels::signal_stream_done(flag_target, want_flag, s);
                if (d_done_seq_ != nullptr) strata::kernels::signal_stream_done(d_done_seq_, seq_, s);
            }
        } catch (const std::exception& e) { err = std::string("peer experts: scatter: ") + e.what(); return false; }
        launched_direct_ = true;
        if (m_stamp_ != nullptr) strata::kernels::gpu_stamp(m_stamp_, (int) (layer * 2 + 1), s);   // after the last kernel
        if (flag_target != nullptr) {
            signaled_target_flag_ = true;
        }
        return true;
    }
    if (!ck(cudaMemcpyAsync(h_out_, d_out_, (size_t) rows * H * sizeof(float), cudaMemcpyDeviceToHost, s), "results", err))
        return false;
    if (m_stamp_ != nullptr) strata::kernels::gpu_stamp(m_stamp_, (int) (layer * 2 + 1), s);
    return true;
}

bool PeerExperts::finish(float* out, std::string& err) {
    if (window_open_) {
        // STRATA_PEER_FUSED: the kernel raises flag_out after the step's rows and the primary's graph waits on it
        // (wait_flag_ge on flag_out_dev0): nothing to do here.  STRATA_PEER_FUSED_HOSTWAIT=1 (bring-up): no graph
        // node, so the pool thread waits for the flag before it raises its own.
        launched_rows_ = 0;
        if (!fused_hostwait()) return true;
        // s.11.1 (STRATA_PEER2_SKIP): an empty step is not waited for here either (the graph's node, when there is one,
        // passes on the empty word): the step's rows are nobody's
        if (skip_ && step_ > 0 && expect_[(size_t) step_ - 1] == 0) return true;
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t want = (uint32_t) step_;   // the step just counted is ring step_ (= s + 1)
        for (unsigned spins = 0;; ++spins) {
            if (load_u32(h_flag_out_) >= want) break;   // UINT32_MAX from release_gpu_waits passes too: the verifier is failing the window
            if ((spins & 1023u) == 0u) {
                const uint32_t ew = load_u32(h_err_);
                if (ew != 0) {
                    err = "peer experts: fused: the kernel left with error " + std::to_string(ew) + " (" + fused_err_name(ew) +
                          ") before step " + std::to_string(step_ - 1);
                    return false;
                }
                if (load_u32(h_abort_) != 0) { err = "peer experts: fused: the window was aborted"; return false; }
                const auto el = std::chrono::steady_clock::now() - t0;
                if ((unsigned long long) std::chrono::duration_cast<std::chrono::nanoseconds>(el).count() > wait_ns_) {
                    err = "peer experts: fused: no flag from the kernel for step " + std::to_string(step_ - 1) + " within " +
                          std::to_string(wait_ns_ / 1000000ull) + " ms (STRATA_PEER_FUSED_HOSTWAIT)";
                    return false;
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        ms_wait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
    if (autonomous_) return true;
    if (launched_rows_ == 0) return true;
    ++launches;
    if (signaled_target_flag_) {
        signaled_target_flag_ = false;
        launched_rows_ = 0;
        return true;
    }
    const auto t0 = std::chrono::steady_clock::now();
    // spin on the stream (a blocking sync would sleep the pool thread and wake it late)
    cudaError_t e = cudaErrorNotReady;
    if (noswitch()) {   // STRATA_PEER_NOSWITCH: the query under the calling thread's device (the primary's)
        while ((e = cudaStreamQuery(stream_)) == cudaErrorNotReady) {
        }
        if (e != cudaSuccess) noswitch_refuse(e);   // asked again below, under the peer's device
    }
    if (e != cudaSuccess) {
        On on(device_);
        while ((e = cudaStreamQuery(stream_)) == cudaErrorNotReady) {
        }
        if (!ck(e, "finish", err)) return false;
    }
    ms_wait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (h_stamp_ != nullptr && stamp_layer_ >= 0) {   // STRATA_PEER_STAMP: the stream is done, both stamps have landed
        const volatile unsigned long long* st = h_stamp_ + stamp_layer_ * 2;
        const unsigned long long a = st[0], b = st[1];
        if (b >= a) {
            const float us = (float) ((double) (b - a) * 1e-3);
            spans_us_.push_back(us);
            span_us_total += us;
        }
        stamp_layer_ = -1;
    }
    if (launched_direct_) { launched_rows_ = 0; return true; }
    for (size_t r = 0; r < row_of_.size(); ++r)
        std::memcpy(out + (size_t) row_of_[r] * H, h_out_ + r * H, (size_t) H * sizeof(float));
    launched_rows_ = 0;
    return true;
}

bool PeerExperts::adapt(const float* usage, const int32_t* res0, int max_swaps, std::string& err, const PeerExperts* other) {
    // STRATA_PEER_FUSED: the window's kernel may be reading any slot right now; the swaps wait for the next gap
    if (window_open_) return true;
    // STRATA_EP_SPLIT_PREFILL tappa 4b: the tier's tail holds the stage's prompt buffers (lend_guard): no slot is
    // free to swap into, and res_ is the prompt's to write; the swaps wait for the refill.  true, nothing queued.
    if (lent_.load(std::memory_order_acquire)) return true;
    if (!pending_.empty() || max_swaps <= 0) return true;
    const auto t0 = std::chrono::steady_clock::now();
    struct Timed {   // the host time of this call (the decode's adapt thread), whichever way it returns
        const std::chrono::steady_clock::time_point t0;
        double& ms;
        ~Timed() { ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }
    } timed{t0, ms_adapt};
    const auto& lay = strata::kernels::cpu::expert_layout();
    struct Swap { float gain; int32_t layer, in, out; };
    std::vector<Swap> swaps;
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t l = 0; l < n_layers_; ++l) {
        cand.clear();
        vict.clear();
        const float* u = usage + l * n_expert_;
        const int32_t* r0 = res0 + l * n_expert_;
        const int32_t* r1 = res_.data() + l * n_expert_;
        for (int32_t e = 0; e < (int32_t) n_expert_; ++e) {
            if (r1[e] >= 0) vict.emplace_back(u[e], e);
            // two servers: a pair the other server holds or is bringing in is no candidate (one card a pair)
            else if (r0[e] < 0 && u[e] >= 2.0f && (other == nullptr || !other->claims(l, e))) cand.emplace_back(u[e], e);
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + 1.5f) break;
            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
        }
    }
    if (swaps.empty()) return true;
    std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
    if ((int) swaps.size() > max_swaps) swaps.resize((size_t) max_swaps);
    const bool gated = gate_landed_ != nullptr;
    if (gated) {   // the copies go in layer order and each layer's landing raises the gate's counter
        std::stable_sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.layer < b.layer; });
        gate_landed_->store(-1, std::memory_order_release);
        if (h_gate_ != nullptr) *h_gate_ = -1;
        gate_has_->assign((size_t) n_layers_, 0);
        *gate_last_ = -1;
    }
    On on(device_);
    int32_t issued_layer = -1;   // the layer whose copies are on the stream and not yet ticked
    auto tick = [&](int32_t layer) -> bool {
        if ((h_gate_ != nullptr
                 ? cudaMemcpyAsync((void*) h_gate_, d_gate_vals_ + layer, 4, cudaMemcpyDeviceToHost, refill_)
                 : cudaLaunchHostFunc(refill_, [](void* p) {
                auto* t = (Tick*) p;
                int32_t cur = t->counter->load(std::memory_order_relaxed);
                while (cur < t->layer && !t->counter->compare_exchange_weak(cur, t->layer, std::memory_order_release)) {}
            }, &ticks_[(size_t) layer])) == cudaSuccess)
            return true;
        (void) cudaGetLastError();
        cudaStreamSynchronize(refill_);   // no callback: wait here, the gate opens at once
        gate_landed_->store((int32_t) n_layers_, std::memory_order_release);
        return false;
    };
    for (const Swap& s : swaps) {
        const size_t in = (size_t) (s.layer * n_expert_ + s.in), out = (size_t) (s.layer * n_expert_ + s.out);
        const int32_t slot = res_[out];
        const uint8_t* b = src_->blob(s.layer, s.in);
        if (slot < 0 || b == nullptr) continue;
        if (gated && issued_layer >= 0 && issued_layer != s.layer) tick(issued_layer);
        if (!ck(cudaMemcpyAsync(cache_.device_slot(slot), b, (size_t) lay.blob_bytes(s.layer), cudaMemcpyHostToDevice,
                                refill_), "refill", err))
            return false;
        if (gated) {
            (*gate_has_)[(size_t) s.layer] = 1;
            *gate_last_ = std::max(*gate_last_, s.layer);
            issued_layer = s.layer;
        }
        res_[out] = kNotResident;              // evicted now: the CPU computes it meanwhile
        pending_.emplace_back((int32_t) in, slot);
        ++swaps_;
    }
    if (gated && issued_layer >= 0) tick(issued_layer);
    if (!ck(cudaEventRecord(refill_ev_, refill_), "refill event", err)) return false;
    // #2188: hand the copies and their landing signals to the GPU now (WDDM batches a stream's work until a driver
    // call flushes it, and the verify window only spins on the pinned int; Linux submits at once: a no-op)
    // STRATA_PEER_REFILL_FLUSH (ours): the same query, also without the overlap gate; the pool's poll_pending finds
    // the copies landed during the next window
    if ((gated && h_gate_ != nullptr && issued_layer >= 0) || refill_flush()) (void) cudaStreamQuery(refill_);
    return true;
}

volatile int32_t* PeerExperts::set_overlap_gate(std::atomic<int32_t>* landed, std::vector<uint8_t>* has, int32_t* last,
                                                bool copy_signal) {
    gate_landed_ = landed;
    gate_has_ = has;
    gate_last_ = last;
    ticks_.resize((size_t) n_layers_);
    for (int64_t l = 0; l < n_layers_; ++l) ticks_[(size_t) l] = {landed, (int32_t) l};
    if (copy_signal && h_gate_ == nullptr) {
        On on(device_);
        std::vector<int32_t> iota((size_t) n_layers_);
        for (size_t i = 0; i < iota.size(); ++i) iota[i] = (int32_t) i;
        int32_t* vals = nullptr;
        void* hp = nullptr;
        if (cudaMalloc((void**) &vals, iota.size() * 4) == cudaSuccess &&
            cudaMemcpy(vals, iota.data(), iota.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaHostAlloc(&hp, 64, cudaHostAllocPortable) == cudaSuccess) {
            *(volatile int32_t*) hp = -1;
            d_gate_vals_ = vals;
            h_gate_ = (volatile int32_t*) hp;
        } else {   // host functions then
            (void) cudaGetLastError();
            if (vals) cudaFree(vals);
        }
    }
    return h_gate_;
}

void PeerExperts::upload_device_table() {
    if (d_res_peer_ == nullptr || h_res_pin_ == nullptr || res_ev_ == nullptr) return;
    On on(device_);
    cudaEventSynchronize(res_ev_);   // the previous upload has read the pinned copy (an event never recorded returns at once)
    std::copy(res_.begin(), res_.end(), h_res_pin_);
    cudaMemcpyAsync(d_res_peer_, h_res_pin_, res_.size() * sizeof(int32_t), cudaMemcpyHostToDevice, refill_);
    cudaEventRecord(res_ev_, refill_);   // after the swaps' blob copies (queued earlier on refill_): a window that waits on it sees them landed
    res_ev_pending_ = true;
}

void PeerExperts::flip_pending() {
    for (const auto& [i, slot] : pending_) res_[(size_t) i] = slot;
    upload_device_table();   // (STRATA_ADAPT_OVERLAP: the host table flips now; the device table must follow, not wait for apply_pending)
}

void PeerExperts::apply_pending(bool wait) {
    // STRATA_EP_SPLIT_PREFILL tappa 4b: with the lend guard up pending_ is empty by contract (generate.cpp's lend
    // calls quiesce() -> apply_pending(true) BEFORE raising it, and adapt() queues nothing while it is up), so this
    // returns on the first line; no guard check here, on purpose: if the contract were ever broken, holding the
    // entries back would make them land on slots the refill has meanwhile given back to their own pairs.
    if (pending_.empty()) return;
    if (noswitch()) {   // STRATA_PEER_NOSWITCH: the event query works on any device's event
        const cudaError_t q = wait ? cudaEventSynchronize(refill_ev_) : cudaEventQuery(refill_ev_);
        if (q == cudaSuccess) { for (const auto& [i, slot] : pending_) res_[(size_t) i] = slot; pending_.clear(); return; }
        if (q != cudaErrorNotReady) noswitch_refuse(q);   // refused: asked again below under the peer's device
        else if (!wait) return;
    }
    {
        On on(device_);
        if (wait) cudaEventSynchronize(refill_ev_);
        else if (cudaEventQuery(refill_ev_) != cudaSuccess) return;
    }
    for (const auto& [i, slot] : pending_) res_[(size_t) i] = slot;
    upload_device_table();
    pending_.clear();
}

// STRATA_EP_SPLIT_PREFILL (docs/EP_SPLIT_PREFILL.md s.6, s.13.2): before the stage reads the slots, and inside
// generate.cpp's `lend` before the relayout writes the tail and the guard goes up (tappa 4b).  The window check comes
// FIRST: a fused window's kernel lives on stream_ waiting for a doorbell, and synchronizing that stream would wait with
// it; the design never calls this with a window open (adapt and the fused server run between decode windows, the prompt
// after them), so an open window is reported, not waited for.  Then the swaps of an earlier adapt() land (res_ final,
// pending_ empty: what the lend guard relies on), and both streams drain: no copy into a slot in flight while the stage
// reads them or the relayout overwrites them.  No allocation, nothing swapped.
bool PeerExperts::quiesce(std::string& err) {
    if (device_ < 0) return true;   // no tier: nothing to quiesce
    if (window_open_.load(std::memory_order_acquire)) {
        err = "peer experts: a fused window is still open";
        return false;
    }
    apply_pending(true);
    On on(device_);
    if (!ck(cudaStreamSynchronize(stream_), "quiesce: stream", err)) return false;
    if (!ck(cudaStreamSynchronize(refill_), "quiesce: refill stream", err)) return false;
    return true;
}

// ====================================================================================================================
// STRATA_PEER_FUSED=1 (docs/PEER_FUSED.md s.6): the peer's expert server as one persistent kernel a window.  Everything
// below runs only when fused_on_ (fused_open said yes); off, none of it is reached and nothing is allocated.
// ====================================================================================================================

bool PeerExperts::hook_begin(void* ctx, const peer_fused::WindowHost& w, std::string& err) {
    return static_cast<PeerExperts*>(ctx)->fused_begin(w, err);
}
bool PeerExperts::hook_end(void* ctx, std::string& err) { return static_cast<PeerExperts*>(ctx)->fused_end(err); }
void PeerExperts::hook_flush(void* ctx) { static_cast<PeerExperts*>(ctx)->fused_flush(); }
void PeerExperts::hook_abort(void* ctx) { static_cast<PeerExperts*>(ctx)->fused_abort(); }

/// open()'s fused part, under the peer's device.  Resolves the kernel's shape for the pack (one n_embd / n_ff, the
/// gate/up and down types free to differ a layer: the kernel picks the body from the layer's layout in VRAM),
/// allocates the mapped page, the VRAM tables and the layout table, fills the slot pointers and the hook.  A pack or
/// a setting the fused kernel does not cover is refused with one line on stderr and `true` (the per-layer path
/// stays); only a CUDA error returns false.
bool PeerExperts::fused_open(std::string& err) {
    using namespace peer_fused;
    fused_on_ = false;
    const auto& lay = strata::kernels::cpu::expert_layout();
    auto refuse = [this](const std::string& why) {
        std::fprintf(stderr, "strata: STRATA_PEER_FUSED: the fused expert server is not available for this run on GPU %d (%s): "
                             "the peer keeps the per-layer path\n", device_, why.c_str());
        return true;
    };
    // two servers (docs/PEER_FUSED2.md s.5): the second server's kernel can be left off by itself - its card may drive
    // the desktop, where the per-layer path's short kernels are the safe choice - while the first keeps its own
    const bool second = ordinal_ > 0;
    if (second && env_int(kEnvOn2, 1) == 0) return refuse(std::string(kEnvOn2) + "=0: the second server keeps the per-layer path");
    if (!lay.native) return refuse("not a native pack");
    if (!direct_mode()) return refuse("STRATA_PEER_DIRECT=0: the kernel writes the mapped rows itself");
    if ((int64_t) lay.fmt.size() < n_layers_) return refuse("the pack's layout has fewer layers than the model");
    if (n_layers_ <= 0) return refuse("no layers");
    // the knobs, read once here (the names are the contract's)
    const int minb = env_int(kEnvMinb, kMinBlocksDefault);
    // (the second server's cap of its own, STRATA_PEER2_FUSED_BLOCKS, so a card that drives the desktop can be left
    // SMs for it; unset, the common cap)
    const int blocks_cap = second ? env_int(kEnvBlocks2, env_int(kEnvBlocks, 0)) : env_int(kEnvBlocks, 0);
    const bool coop = env_int(kEnvCoop, 1) != 0;
    // the second server's waits are bounded under Windows' 2 s TDR by default (STRATA_PEER2_WAIT_MS): a kernel on the
    // desktop's card that outlives the timeout takes the display driver down with it; the first server keeps the
    // 20 s of the host's own layer wait
    const int wait_ms = second ? env_int(kEnvWaitMs2, kWaitMs2Default) : env_int(kEnvWaitMs, 20000);
    wait_ns_ = wait_ms > 0 ? (unsigned long long) wait_ms * 1000000ull : kWaitNsDefault;
    // s.11: the skip of the empty steps (on by default on the second server, whose link is the slow one; off on the
    // first) and the staged q8_1 rows (the second server only, off by default)
    skip_ = env_int(second ? kEnvSkip2 : kEnvSkip, second ? 1 : 0) != 0;
    stage_ = second && env_int(kEnvStage2, 0) != 0;
    // one layout a layer (s.3, d_lay_): the geometry must be the pack's one (the buffers are sized once), the types
    // are the layer's own; peer_fused_shape checks every layer against the kernel's bodies and this device's dispatch
    fused_lays_.assign((size_t) n_layers_, strata::kernels::NativeExpertLayout{});
    for (int64_t l = 0; l < n_layers_; ++l) {
        const auto& f = lay.fmt[(size_t) l];
        if (f.had_gu || f.had_d)
            return refuse("layer " + std::to_string(l) + " is Hadamard-folded (APR): hadamard_rows is not in the kernel");
        const auto L = strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
        if (L.n_embd != H) return refuse("layer " + std::to_string(l) + ": n_embd " + std::to_string((long long) L.n_embd));
        if (L.bytes == 0 || L.gu_row == 0 || L.d_row == 0)
            return refuse("layer " + std::to_string(l) + ": no native layout for gate/up " + std::to_string(f.gu_type) + ", down " + std::to_string(f.d_type));
        fused_lays_[(size_t) l] = L;
    }
    {
        std::string why;
        if (!strata::kernels::peer_fused_shape(fused_lays_.data(), (int) n_layers_, minb, blocks_cap, coop, shape_, why))
            return refuse(why);
    }
    fused_L_ = fused_lays_[0];   // the geometry (n_embd, n_ff: the same on every layer, checked by peer_fused_shape)
    if (shape_.blocks <= 0 || shape_.blocks_per_sm <= 0) return refuse("the kernel has no resident blocks on this device");
    if (fused_L_.n_ff % 32 != 0) return refuse("n_ff " + std::to_string((long long) fused_L_.n_ff) + " is not a multiple of 32");
    if (hq_offset(CAP, fused_L_.n_ff) + q8_bytes(CAP, fused_L_.n_ff) > strata::kernels::native_expert_scratch_bytes(CAP, fused_L_.n_ff))
        return refuse("the hq plane does not fit the scratch native_expert_grouped sizes");

    // ---- the mapped page (s.2b): host view, the peer's view (the kernel), the primary's view of flag_out (the graph)
    if (!ck(cudaHostAlloc((void**) &h_page_, kPageBytes, cudaHostAllocPortable | cudaHostAllocMapped), "fused page", err)) return false;
    std::memset(h_page_, 0, kPageBytes);
    uint8_t* m_page = nullptr;
    if (!ck(cudaHostGetDevicePointer((void**) &m_page, h_page_, 0), "fused page device pointer", err)) return false;
    h_flag_out_ = (uint32_t*) (h_page_ + kOffFlagOut);   m_flag_out_ = (uint32_t*) (m_page + kOffFlagOut);
    h_abort_ = (uint32_t*) (h_page_ + kOffAbort);        m_abort_ = (uint32_t*) (m_page + kOffAbort);
    h_err_ = (uint32_t*) (h_page_ + kOffErr);            m_err_ = (uint32_t*) (m_page + kOffErr);
    h_exit_ = (uint32_t*) (h_page_ + kOffExit);          m_exit_ = (uint32_t*) (m_page + kOffExit);
    h_cnt_ = (uint32_t*) (h_page_ + kOffCnt);            m_cnt_ = (uint32_t*) (m_page + kOffCnt);
    h_stamp_fused_ = (unsigned long long*) (h_page_ + kOffStamp);
    m_stamp_fused_ = (unsigned long long*) (m_page + kOffStamp);
    // s.11: the empty words (host-written, primary-read) and the xq ring (primary-written, peer-read) live in the page
    h_empty_ = skip_ ? (uint32_t*) (h_page_ + kOffEmpty) : nullptr;
    m_empty_ = skip_ ? (const uint32_t*) (m_page + kOffEmpty) : nullptr;
    h_xq_seq_ = stage_ ? (uint32_t*) (h_page_ + kOffXqSeq) : nullptr;
    m_xq_seq_ = stage_ ? (uint32_t*) (m_page + kOffXqSeq) : nullptr;
    if (stage_) {   // the xq page: kMaxTok rows of n_embd/32 q8_1 blocks, written by the primary, read by the kernel
        if (!ck(cudaHostAlloc((void**) &h_xq_, q8_bytes(kMaxTok, fused_L_.n_embd), cudaHostAllocPortable | cudaHostAllocMapped), "fused xq page", err)) return false;
        std::memset(h_xq_, 0, q8_bytes(kMaxTok, fused_L_.n_embd));
        if (!ck(cudaHostGetDevicePointer((void**) &m_xq_, h_xq_, 0), "fused xq page device pointer", err)) return false;
    }
    {
        On on0(primary_device());
        uint8_t* p0 = nullptr;
        if (!ck(cudaHostGetDevicePointer((void**) &p0, h_page_, 0), "fused page device pointer (primary)", err)) return false;
        flag_out_dev0_ = (const uint32_t*) (p0 + kOffFlagOut);
        empty_dev0_ = skip_ ? (const uint32_t*) (p0 + kOffEmpty) : nullptr;
        xq_seq_dev0_ = stage_ ? (uint32_t*) (p0 + kOffXqSeq) : nullptr;
        if (stage_ && !ck(cudaHostGetDevicePointer((void**) &xq_dev0_, h_xq_, 0), "fused xq page device pointer (primary)", err)) return false;
    }

    // ---- VRAM (s.3) and the pinned ownership rows (s.4); d_q8_, d_scratch_ and d_out_ are the per-layer path's
    const size_t own_n = (size_t) (n_layers_ * n_expert_);
    const int64_t slots = std::max<int64_t>(cache_.slots(), (int64_t) el_plan_.size());   // (elastic: every slot the tier may have)
    if (!ck(cudaMalloc((void**) &d_own_, own_n * sizeof(int32_t)), "fused ownership table", err) ||
        !ck(cudaMemset(d_own_, 0xFF, own_n * sizeof(int32_t)), "fused ownership table zeroing", err) ||   // every word -1
        !ck(cudaHostAlloc((void**) &h_own_, own_n * sizeof(int32_t), cudaHostAllocPortable), "fused ownership staging", err) ||
        !ck(cudaMalloc((void**) &d_slot_ptr_, (size_t) std::max<int64_t>(slots, 1) * sizeof(unsigned long long)), "fused slot table", err) ||
        !ck(cudaMalloc((void**) &d_plan_, 2 * sizeof(Plan)), "fused plan", err) ||
        !ck(cudaMemset(d_plan_, 0, 2 * sizeof(Plan)), "fused plan zeroing", err) ||
        !ck(cudaMalloc((void**) &d_sync_, sizeof(Sync)), "fused sync words", err) ||
        !ck(cudaMemset(d_sync_, 0, sizeof(Sync)), "fused sync words zeroing", err) ||
        !ck(cudaMalloc((void**) &d_lay_, fused_lays_.size() * sizeof(strata::kernels::NativeExpertLayout)), "fused layout table", err) ||
        !ck(cudaMemcpy(d_lay_, fused_lays_.data(), fused_lays_.size() * sizeof(strata::kernels::NativeExpertLayout), cudaMemcpyHostToDevice),
            "fused layout table copy", err))
        return false;
    std::memset(h_own_, 0xFF, own_n * sizeof(int32_t));
    {   // slot -> blob address: the slots do not move (adapt refills a victim's slot in place, the same layer)
        std::vector<unsigned long long> ptrs((size_t) std::max<int64_t>(slots, 1), 0ull);
        for (int64_t s = 0; s < slots; ++s) 
            ptrs[(size_t) s] = el_on_ ? (unsigned long long) (cache_.device_slot(0) + el_off_[(size_t) s])
                                      : (unsigned long long) cache_.device_slot((int32_t) s);
        if (!ck(cudaMemcpy(d_slot_ptr_, ptrs.data(), ptrs.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice), "fused slot table copy", err))
            return false;
    }
    // the memsets above ran on the legacy stream, which the non-blocking stream_ is not ordered against
    if (!ck(cudaDeviceSynchronize(), "fused tables", err)) return false;
    own_win_.assign(own_n, kNotResident);
    own_shadow_.assign(own_n, kNotResident);
    expect_.assign((size_t) kMaxSteps, 0u);
    for (auto& mp : map_cache_) mp = MappedPtr{};
    step_ = win_steps_ = 0;
    epoch_ = 0;
    window_open_ = false;

    // ---- the verifier's handle
    hook_ = Hook{};
    hook_.ctx = this;
    hook_.begin = &PeerExperts::hook_begin;
    hook_.end = &PeerExperts::hook_end;
    hook_.flush = &PeerExperts::hook_flush;
    hook_.abort = &PeerExperts::hook_abort;
    hook_.flag_out_host = h_flag_out_;
    hook_.flag_out_dev0 = fused_hostwait() ? nullptr : flag_out_dev0_;   // HOSTWAIT: no graph node, finish() waits
    // s.11: the skip's empty words go with the graph node (under HOSTWAIT finish() reads expect_ instead); the staged
    // rows need the primary's publish node, which the graph adds when it sees the page
    hook_.empty_dev0 = skip_ && hook_.flag_out_dev0 != nullptr ? empty_dev0_ : nullptr;
    hook_.xq_dev0 = stage_ ? xq_dev0_ : nullptr;
    hook_.xq_seq_dev0 = stage_ ? xq_seq_dev0_ : nullptr;
    fused_on_ = true;
    std::fprintf(stderr, "strata: STRATA_PEER_FUSED: the peer%s on GPU %d serves each window with one persistent kernel: %lld layers, gate/up types {%s}, "
                         "down types {%s} (n_embd %lld, n_ff %lld), minb %d, %d blocks (%d per SM x %d SMs), %zu B dynamic shared "
                         "(grid %zu B), %s launch, waits bounded at %d ms%s%s%s%s\n",
                 second ? " (second server)" : "", device_,
                 (long long) n_layers_, mask_text(shape_.gu_mask).c_str(), mask_text(shape_.d_mask).c_str(),
                 (long long) fused_L_.n_embd, (long long) fused_L_.n_ff, shape_.minb, shape_.blocks,
                 shape_.blocks_per_sm, shape_.sms, shape_.dyn_shared, shape_.grid_bytes, shape_.cooperative ? "cooperative" : "plain", wait_ms,
                 fused_hostwait() ? "; STRATA_PEER_FUSED_HOSTWAIT: the pool thread waits for the kernel's flag, no graph node" : "",
                 stamp() ? "; STRATA_PEER_STAMP: the spans come from the kernel's own stamps" : "",
                 skip_ ? (second ? "; STRATA_PEER2_SKIP: a step with no entry here does not hold the primary" : "; STRATA_PEER_SKIP: a step with no entry here does not hold the primary") : "",
                 stage_ ? "; STRATA_PEER2_STAGE: the primary publishes the step's rows as q8_1 (2 880 B a row instead of 10 240)" : "");
    return true;
}

/// Frees fused_open's allocations (the caller is under the peer's device and has drained the stream).
void PeerExperts::fused_close() {
    if (h_page_) cudaFreeHost(h_page_);
    if (h_xq_) cudaFreeHost(h_xq_);
    h_xq_ = m_xq_ = xq_dev0_ = nullptr;
    h_empty_ = nullptr;
    m_empty_ = nullptr;
    empty_dev0_ = nullptr;
    h_xq_seq_ = m_xq_seq_ = xq_seq_dev0_ = nullptr;
    skip_ = stage_ = false;
    if (h_own_) cudaFreeHost(h_own_);
    if (d_own_) cudaFree(d_own_);
    if (d_slot_ptr_) cudaFree(d_slot_ptr_);
    if (d_plan_) cudaFree(d_plan_);
    if (d_sync_) cudaFree(d_sync_);
    if (d_lay_) cudaFree(d_lay_);
    d_lay_ = nullptr;
    fused_lays_.clear();
    h_page_ = nullptr;
    h_flag_out_ = m_flag_out_ = h_abort_ = m_abort_ = h_err_ = m_err_ = h_exit_ = m_exit_ = h_cnt_ = m_cnt_ = nullptr;
    h_stamp_fused_ = m_stamp_fused_ = nullptr;
    flag_out_dev0_ = nullptr;
    d_own_ = nullptr;
    d_slot_ptr_ = nullptr;
    d_plan_ = nullptr;
    d_sync_ = nullptr;
    h_own_ = nullptr;
    own_win_.clear();
    own_shadow_.clear();
    expect_.clear();
    for (auto& mp : map_cache_) mp = MappedPtr{};
    hook_ = peer_fused::Hook{};
    host_res_fused_ = nullptr;
    other_res_fused_ = nullptr;
    window_open_ = false;
    fused_on_ = false;
    step_ = win_steps_ = 0;
}

/// cudaStreamQuery(stream_) without the device switch (the stream carries its context, as STRATA_PEER_NOSWITCH
/// relies on); if the driver refuses it, the same query under the peer's device.
cudaError_t PeerExperts::fused_query() {
    cudaError_t e = cudaStreamQuery(stream_);
    if (e == cudaSuccess || e == cudaErrorNotReady) return e;
    cudaGetLastError();
    On on(device_);
    return cudaStreamQuery(stream_);
}

/// Polls the stream until it is idle, fails, or `limit_s` passed (then cudaErrorNotReady).  A sleep between polls:
/// this waits for a kernel to leave, not for a layer's rows.
cudaError_t PeerExperts::fused_drain(double limit_s, double spin_s) {
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        const cudaError_t e = fused_query();
        if (e != cudaErrorNotReady) return e;
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el > limit_s) return cudaErrorNotReady;
        // s.11.1: with the skip the kernel may still be serving the window's last EMPTY steps (microseconds) when the
        // primary's sync returns; fused_end asks for a busy stretch first, so that tail never costs a 1 ms sleep
        if (el < spin_s) continue;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

/// The peer's device pointer of one of the verifier's mapped pages (the caller is under the peer's device).  Cached
/// by host address: the pages move only when the verifier reallocates them.
bool PeerExperts::fused_map(const void* host, void** dev, std::string& err) {
    if (host == nullptr) { err = "peer experts: fused: the verifier handed a null mapped page"; return false; }
    for (auto& mp : map_cache_)
        if (mp.host == host) { *dev = mp.dev; return true; }
    void* d = nullptr;
    if (!ck(cudaHostGetDevicePointer(&d, const_cast<void*>(host), 0), "fused: a mapped page's device pointer", err)) return false;
    // the oldest entry goes (four pages, four entries: a reallocation replaces one)
    MappedPtr* slot = &map_cache_[0];
    for (auto& mp : map_cache_)
        if (mp.host == nullptr) { slot = &mp; break; }
    if (slot->host != nullptr) {
        for (size_t i = 1; i < sizeof map_cache_ / sizeof map_cache_[0]; ++i) map_cache_[i - 1] = map_cache_[i];
        slot = &map_cache_[sizeof map_cache_ / sizeof map_cache_[0] - 1];
    }
    *slot = MappedPtr{host, d};
    *dev = d;
    return true;
}

/// Before the window's graph launch (hook.begin): the ownership table, the words, the kernel.
bool PeerExperts::fused_begin(const peer_fused::WindowHost& w, std::string& err) {
    using namespace peer_fused;
    if (!fused_on_) { err = "peer experts: fused: the fused server is off"; return false; }
    // STRATA_EP_SPLIT_PREFILL tappa 4b: a window over slots that hold the stage's prompt buffers would read them as
    // experts; the design refills before the first window (generate.cpp), so this is an error, never a different text
    if (lent_.load(std::memory_order_acquire)) { err = "peer experts: tier slots are lent to the prompt path"; return false; }
    On on(device_);
    // (1) the previous window's kernel must have left: two persistent grids on one card would deadlock each other
    {
        const cudaError_t e = cudaStreamQuery(stream_);
        if (e == cudaErrorNotReady) { err = "peer experts: fused: the previous window's kernel is still running"; return false; }
        if (!ck(e, "fused: the stream before the window", err)) return false;
    }
    // the stream is idle, so a window still marked open was left so by a fused_abort / fused_end whose 5 s drain gave
    // up while the kernel was alive (window_open_ stays up until then, to keep adapt() off the slots it reads): the
    // kernel has left now, the window closes here
    window_open_ = false;
    // the geometry the page and the plan were sized for
    if (w.G < 1 || w.G > 2) { err = "peer experts: fused: " + std::to_string(w.G) + " row groups a layer (1 or 2)"; return false; }
    if (w.lb < 0 || w.le <= w.lb || w.le > n_layers_) {
        err = "peer experts: fused: layers [" + std::to_string(w.lb) + ", " + std::to_string(w.le) + ") of " + std::to_string(n_layers_);
        return false;
    }
    const int steps = (w.le - w.lb) * w.G;
    if (steps > kMaxSteps) { err = "peer experts: fused: " + std::to_string(steps) + " steps a window, the page holds " + std::to_string(kMaxSteps); return false; }
    if (w.T <= 0 || w.T > kMaxTok) { err = "peer experts: fused: " + std::to_string(w.T) + " rows a window (at most " + std::to_string(kMaxTok) + ")"; return false; }
    if (w.k <= 0 || (int64_t) w.T * w.k > CAP) { err = "peer experts: fused: " + std::to_string((long long) w.T * w.k) + " entries a step (at most " + std::to_string((long long) CAP) + ")"; return false; }
    if (w.n_embd != fused_L_.n_embd) { err = "peer experts: fused: the verifier's n_embd " + std::to_string((long long) w.n_embd) + " is not the kernel's " + std::to_string((long long) fused_L_.n_embd); return false; }
    for (int g = 0; g < w.G; ++g)
        if (w.gtb[g] < 0 || w.gte[g] < w.gtb[g] || w.gte[g] > w.T) { err = "peer experts: fused: group " + std::to_string(g) + " rows [" + std::to_string(w.gtb[g]) + ", " + std::to_string(w.gte[g]) + ") of " + std::to_string(w.T); return false; }
    {   // the window's layers are the ones the layout table (d_lay_) was built from at open: the pack does not change
        // under a run, this only says so if it ever did
        const auto& lay = strata::kernels::cpu::expert_layout();
        if ((int64_t) fused_lays_.size() < w.le) { err = "peer experts: fused: the layout table is shorter than the window"; return false; }
        for (int l = w.lb; l < w.le; ++l) {
            const auto& f = lay.fmt[(size_t) l];
            const auto& L = fused_lays_[(size_t) l];
            if (f.gu_type != L.gu_type || f.d_type != L.d_type || f.n_embd != L.n_embd || f.n_ff != L.n_ff || f.had_gu || f.had_d) {
                err = "peer experts: fused: layer " + std::to_string(l) + " has another layout than the kernel's table (gate/up " +
                      std::to_string(f.gu_type) + ", down " + std::to_string(f.d_type) + ", n_ff " + std::to_string((long long) f.n_ff) + ")";
                return false;
            }
        }
    }
    // (2) the window's ownership (s.4): the peer computes what it holds and the primary does not; the device gets
    // only the layers whose row changed since the last window (the swaps of adapt), from the pinned rows
    const size_t own_n = (size_t) (n_layers_ * n_expert_);
    if (other_res_fused_ == nullptr) {
        for (size_t i = 0; i < own_n; ++i)
            own_win_[i] = (res_[i] >= 0 && (host_res_fused_ == nullptr || host_res_fused_[i] < 0)) ? res_[i] : kNotResident;
    } else {
        // two servers, the second: a pair the first server holds is the first's (the dispatch asks it before this
        // one), so it is left out here as the primary's are - the two kernels never plan the same entry.  The first's
        // table is read at the same moment the first's own fused_begin reads it (both begins run back to back on the
        // verifier's thread before the graph launch), so the two window tables agree.
        const int32_t* other = other_res_fused_;
        for (size_t i = 0; i < own_n; ++i)
            own_win_[i] = (res_[i] >= 0 && (host_res_fused_ == nullptr || host_res_fused_[i] < 0) && other[i] < 0) ? res_[i] : kNotResident;
    }
    const size_t row_bytes = (size_t) n_expert_ * sizeof(int32_t);
    for (int64_t l = 0; l < n_layers_; ++l) {
        const size_t o = (size_t) (l * n_expert_);
        if (std::memcmp(own_win_.data() + o, own_shadow_.data() + o, row_bytes) == 0) continue;
        std::memcpy(h_own_ + o, own_win_.data() + o, row_bytes);
        if (!ck(cudaMemcpyAsync(d_own_ + o, h_own_ + o, row_bytes, cudaMemcpyHostToDevice, stream_), "fused: ownership row", err)) return false;
        std::memcpy(own_shadow_.data() + o, own_win_.data() + o, row_bytes);
    }
    // (3) the words: the page by the host (volatile stores, then a fence: the kernel reads them through the PCIe
    // aperture), the kernel's own words by a memset on its stream, before the launch
    store_u32(h_flag_out_, 0);
    store_u32(h_abort_, 0);
    store_u32(h_err_, 0);
    store_u32(h_exit_, 0);
    for (int s = 0; s < steps; ++s) {
        store_u32(h_cnt_ + s, 0);
        *(volatile unsigned long long*) (h_stamp_fused_ + 2 * s) = 0;
        *(volatile unsigned long long*) (h_stamp_fused_ + 2 * s + 1) = 0;
        if (h_empty_ != nullptr) store_u32(h_empty_ + s, 0);   // s.11.1: no step is empty until launch() says so
    }
    if (h_xq_seq_ != nullptr) store_u32(h_xq_seq_, 0);        // s.11.2: no q8_1 rows published yet
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!ck(cudaMemsetAsync(d_sync_, 0, sizeof(Sync), stream_), "fused: sync words", err)) return false;
    // (4) the verifier's pages as the peer sees them
    void *seq_d = nullptr, *x_d = nullptr, *ids_d = nullptr, *ymiss_d = nullptr;
    if (!fused_map(w.seq_h, &seq_d, err) || !fused_map(w.x_h, &x_d, err) || !fused_map(w.ids_h, &ids_d, err) ||
        !fused_map(w.ymiss_h, &ymiss_d, err))
        return false;
    // (5) the launch argument
    Window win;
    win.steps = steps;
    win.G = w.G;
    win.lb = w.lb;
    win.T = w.T;
    win.k = w.k;
    for (int g = 0; g < 2; ++g) { win.gtb[g] = w.gtb[g]; win.gte[g] = w.gte[g]; }
    win.n_embd = fused_L_.n_embd;
    win.n_ff = fused_L_.n_ff;
    win.n_expert = n_expert_;
    win.epoch = ++epoch_;
    win.nblocks = shape_.blocks;
    win.wait_ns = wait_ns_;
    win.seq = (const uint32_t*) seq_d;
    win.x = (const float*) x_d;
    win.ids = (const int32_t*) ids_d;
    win.ymiss = (float*) ymiss_d;
    win.flag_out = m_flag_out_;
    win.abort = m_abort_;
    win.err = m_err_;
    win.exit = m_exit_;
    win.cnt = m_cnt_;
    win.stamp = m_stamp_fused_;
    win.own = d_own_;
    win.slot_ptr = d_slot_ptr_;
    win.plan = d_plan_;
    win.q8 = d_q8_;
    win.hq = (uint8_t*) d_scratch_ + hq_offset(CAP, fused_L_.n_ff);   // where native_expert_grouped puts hq
    win.out = d_out_;
    win.sync = d_sync_;
    win.lay = d_lay_;                    // one layout a layer: the kernel picks each step's bodies from it
    win.n_layers = (int) n_layers_;
    // s.11: with the skip the primary rings ahead of the flags on empty steps (the kernel guards its own double buffer);
    // with the stage the kernel copies the primary's q8_1 rows from the xq page.  Off: 0 / null, the kernel of before.
    win.ahead = skip_ ? 1 : 0;
    win.empty = skip_ ? m_empty_ : nullptr;   // the kernel reads a step's ids, then this word: raised = the host found it empty
    win.xq = stage_ ? (const void*) m_xq_ : nullptr;
    win.xq_seq = stage_ ? (const uint32_t*) m_xq_seq_ : nullptr;
    // (6) one launch a window, then a query so WDDM hands it to the card now instead of at the next driver call
    std::string lerr;
    if (!strata::kernels::peer_fused_launch(win, shape_, stream_, lerr)) {
        err = "peer experts: fused: launch: " + lerr;
        return false;
    }
    {
        const cudaError_t q = cudaStreamQuery(stream_);
        if (q != cudaSuccess && q != cudaErrorNotReady && !ck(q, "fused: the stream after the launch", err)) return false;
    }
    window_open_ = true;
    step_ = 0;
    win_steps_ = steps;
    win_G_ = w.G;
    win_lb_ = w.lb;
    return true;
}

/// After the window's cudaStreamSynchronize (hook.end): the kernel has left, no error, every step's count agrees.
bool PeerExperts::fused_end(std::string& err) {
    using namespace peer_fused;
    if (!fused_on_) return true;
    const bool was_open = window_open_;
    // (s.11.1: with the skip the kernel may be a few empty steps behind the primary's sync: a busy 500 us first)
    const cudaError_t e = fused_drain(5.0, skip_ ? 0.0005 : 0.0);
    // from here has / launch / finish are the per-layer path again - unless the kernel is still alive: then the window
    // stays open (adapt() must not refill the slots it reads) and the verifier's guard aborts it; the next begin
    // closes it once the stream is idle
    if (e != cudaErrorNotReady) window_open_ = false;
    if (!was_open) return true;
    ++fused_windows_;
    fused_steps_ += step_;
    if (e == cudaErrorNotReady) { err = "peer experts: fused: the window's kernel is still running 5 s after the window ended"; return false; }
    if (!ck(e, "fused: the window's kernel", err)) return false;
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint32_t ew = load_u32(h_err_);
    if (ew != 0) {
        // the step the error hit: the first whose flag stamp is missing (flag_out itself is UINT32_MAX after an error
        // exit, and two steps' flags may land out of order)
        int s = -1;
        for (int i = 0; i < win_steps_; ++i)
            if (*(const volatile unsigned long long*) (h_stamp_fused_ + 2 * i + 1) == 0) { s = i; break; }
        err = "peer experts: fused: the kernel left with error " + std::to_string(ew) + " (" + fused_err_name(ew) + ")";
        if (s >= 0) err += " at step " + std::to_string(s) + " (layer " + std::to_string(win_lb_ + s / win_G_) + ", group " + std::to_string(s % win_G_) + ")";
        return false;
    }
    const uint32_t ex = load_u32(h_exit_);
    if (ex != epoch_) {
        err = "peer experts: fused: the kernel did not report its exit (exit word " + std::to_string(ex) + ", epoch " + std::to_string(epoch_) + ")";
        return false;
    }
    if (step_ != win_steps_) {
        err = "peer experts: fused: the host served " + std::to_string(step_) + " of the window's " + std::to_string(win_steps_) + " steps";
        return false;
    }
    for (int s = 0; s < step_; ++s) {
        const uint32_t dev = load_u32(h_cnt_ + s), host = expect_[(size_t) s];
        if (dev == host) continue;
        err = "peer experts: fused: plan mismatch at step " + std::to_string(s) + " (layer " + std::to_string(win_lb_ + s / win_G_) +
              "): device " + std::to_string(dev >> 16) + " x " + std::to_string(dev & 0xFFFFu) + ", host " +
              std::to_string(host >> 16) + " x " + std::to_string(host & 0xFFFFu);
        return false;
    }
    // the kernel's stamps: doorbell seen -> flag raised, a span a step (the work, without the submission gaps)
    for (int s = 0; s < step_; ++s) {
        const unsigned long long a = *(const volatile unsigned long long*) (h_stamp_fused_ + 2 * s);
        const unsigned long long b = *(const volatile unsigned long long*) (h_stamp_fused_ + 2 * s + 1);
        if (a == 0 || b < a) continue;
        const float us = (float) ((double) (b - a) * 1e-3);
        spans_us_.push_back(us);
        span_us_total += us;
    }
    return true;
}

/// From the verifier's layer-wait loop (hook.flush): under WDDM the peer's stream sits in the driver's buffer until a
/// call touches it; the query is that call.
void PeerExperts::fused_flush() {
    if (!fused_on_) return;
    (void) fused_query();
}

/// From release_gpu_waits and close() (hook.abort): the kernel leaves at its next poll; the stream is drained within
/// 5 s.  The window closes when the kernel has left (the per-layer path serves until the next begin); if the drain
/// gives up it stays open - a kernel still on the card reads the slots, so adapt() must keep off them - and the next
/// fused_begin closes it once the stream is idle (close() drains the stream before it frees anything).
void PeerExperts::fused_abort() {
    if (!fused_on_ || h_abort_ == nullptr) return;
    store_u32(h_abort_, 1);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const cudaError_t e = fused_drain(5.0);
    if (e == cudaErrorNotReady) {
        std::fprintf(stderr, "strata: STRATA_PEER_FUSED: the peer's kernel did not leave within 5 s of the abort: the window stays "
                             "open (no slot refill) until its stream is idle\n");
        return;
    }
    if (e != cudaSuccess)
        cudaGetLastError();   // the stream's own error: the verifier reports the window; the next begin asks the stream again
    window_open_ = false;
}

}  // namespace strata::core
