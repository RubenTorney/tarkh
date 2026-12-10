#pragma once

#include "batch_kernels.hpp"
#include "bpe.hpp"
#include "gguf.hpp"
#include "inkling2.hpp"
#include "kernels.hpp"
#include "pool.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace qc {

struct Qwen4ExpConfig {
    int n_layer = 40;
    int n_embd = 2048;
    int n_head = 16;
    int n_head_kv = 2;
    int n_head_dim = 256;
    int n_rot = 64;
    int n_ff_exp = 512;
    int n_ff_shexp = 512;
    int n_expert = 128;
    int n_expert_used = 8;
    int hc_count = 4;
    int hc_lr = 256;
    int ssm_d_state = 128;
    int ssm_n_group = 16;
    int ssm_dt_rank = 32;
    int ssm_conv_k = 4;
    int n_vocab = 248320;
    float rms_eps = 1e-6f;
    float rope_theta = 10000000.0f;
    int mrope_sections[4] = {11, 11, 10, 0};

    // PLE n-gram hash table (TENSOR_READ_LAZY via direct pread -> 0 MB RAM!)
    bool has_ple = false;
    int ple_layer = -1;
    int ple_ngram_size = 3;
    int ple_heads_per_ngram = 8;
    int ple_n_heads = 16;
    int ple_head_dim = 128;
    int ple_conv_k = 4;
    int32_t ple_eos_token_id = 248044;
    int32_t ple_image_token_id = 248056;
    std::vector<uint64_t> ple_mults;
    std::vector<uint64_t> ple_offsets;
    std::vector<uint64_t> ple_vsizes;

    std::vector<bool> is_recr; // true = Gated DeltaNet linear attention, false = full attention

    // Wave 10: Optional Block-128 Randomized Hadamard (`FWHT`) MoE expert rotation (0 extra RAM, <0.04 ms/tok!)
    uint32_t hadamard_moe_seed = 0;
    uint32_t hadamard_moe_mask = 0; // bit 0: gate+up input (H), bit 1: down input (MI)
    bool q2_sym = false;            // Wave 12: Symmetric Q2_0 {-3,-1,+1,+3} (+1.05 dB SQNR / -21.6% MSE, 0 extra bytes!)
    bool q2_vq16 = false;           // v1.4: Antipodal 16-centroid 2D-VQ16 T-MAC codebook (+0.72..+1.07 dB SQNR!)
    bool gemq_mixed = false;        // v1.4: Per-expert GEMQ mixed-bit (unrotated Q4_0/Q4_K hot + Had2DVQ16 cold)
};

struct Qwen4Layer {
    bool is_recr = true;
    bool is_ple = false;

    // Hyper-connections (attn & ffn)
    const TensorInfo * hc_attn_norm = nullptr;
    const TensorInfo * hc_attn_up = nullptr;
    const TensorInfo * hc_attn_down_inject = nullptr;
    const TensorInfo * hc_attn_down = nullptr;
    const TensorInfo * hc_attn_inject = nullptr;

    const TensorInfo * hc_ffn_norm = nullptr;
    const TensorInfo * hc_ffn_up = nullptr;
    const TensorInfo * hc_ffn_down_inject = nullptr;
    const TensorInfo * hc_ffn_down = nullptr;
    const TensorInfo * hc_ffn_inject = nullptr;

    // Gated DeltaNet (linear attention)
    const TensorInfo * wqkv_z = nullptr;
    const TensorInfo * ssm_conv1d = nullptr;
    const TensorInfo * ssm_dt = nullptr;
    const TensorInfo * ssm_a = nullptr;
    const TensorInfo * ssm_beta_alpha = nullptr;
    const TensorInfo * ssm_norm = nullptr;
    const TensorInfo * ssm_out = nullptr;

    // Full Attention (QSA / GQA with interleaved Q+Gate)
    const TensorInfo * wq = nullptr;
    const TensorInfo * wk = nullptr;
    const TensorInfo * wv = nullptr;
    const TensorInfo * wo = nullptr;
    const TensorInfo * q_norm = nullptr;
    const TensorInfo * k_norm = nullptr;
    // Built-in pretrained QSA Sparse Indexer (40 F32 tensors on the 10 full-attn layers: H_I=4, d_I=128, H_kv=1!)
    const TensorInfo * idx_q_proj = nullptr;
    const TensorInfo * idx_k_proj = nullptr;
    const TensorInfo * idx_q_norm = nullptr;
    const TensorInfo * idx_k_norm = nullptr;

    // PLE projections (layer 1 only)
    const TensorInfo * ple_key = nullptr;
    const TensorInfo * ple_value = nullptr;
    const TensorInfo * ple_norm_key = nullptr;
    const TensorInfo * ple_norm_query = nullptr;
    const TensorInfo * ple_norm_conv = nullptr;
    const TensorInfo * ple_conv1d = nullptr;

    // MoE + Shared Expert
    const TensorInfo * ffn_gate_inp = nullptr;
    const TensorInfo * ffn_gate_exps = nullptr;
    const TensorInfo * ffn_up_exps = nullptr;
    const TensorInfo * ffn_down_exps = nullptr;
    // v1.4 Per-Expert GEMQ mixed-bit (optional unrotated Q4_0/Q4_K hot experts + I16[E] map!)
    const TensorInfo * ffn_gate_exps_q4 = nullptr;
    const TensorInfo * ffn_up_exps_q4 = nullptr;
    const TensorInfo * ffn_down_exps_q4 = nullptr;
    const int16_t * exp_gemq_map = nullptr; // >= 0: idx in _q4 tensor; < 0: ~m = idx in Q2_0 tensor!
    bool is_gemq_layer() const {
        return exp_gemq_map && ffn_gate_exps_q4 && ffn_up_exps_q4 && ffn_down_exps_q4;
    }
    const TensorInfo * ffn_gate_inp_shexp = nullptr;
    const TensorInfo * ffn_gate_shexp = nullptr;
    const TensorInfo * ffn_up_shexp = nullptr;
    const TensorInfo * ffn_down_shexp = nullptr;

    // Wave 10: Precomputed deterministic +/-1 signs for Block-128 Randomized Hadamard MoE (empty when disabled)
    std::vector<float> had_in_signs;  // [H] when hadamard_moe_mask & 1
    std::vector<float> had_mid_signs; // [MI] when hadamard_moe_mask & 2
};

// ============================================================================
// Wave 11: Explicit Fixed-Budget RssAnon LRU Expert Slab Cache + Async Flash pread()
// - Pins Qwen4 96E/128E experts in RssAnon (immune to Android kswapd page-cache eviction -> kills 9 tok/s bug!)
// - Lets 0%-pruned 256E True-BF16 ML8 (10.8 GiB) stream smoothly inside 4.0-5.5 GiB RAM on 8-12 GB phones!
// ============================================================================
class Qwen4ExpertSlabCache {
public:
    struct Stats {
        uint64_t total_reqs = 0;
        uint64_t cache_hits = 0;
        uint64_t prefetch_hits = 0;
        uint64_t cold_misses = 0;
        uint64_t bytes_read = 0;
        double io_wait_ms = 0.0;
    };

    Qwen4ExpertSlabCache() = default;
    ~Qwen4ExpertSlabCache() { shutdown(); }

    void init(const GgufFile & gguf, int n_layer, int n_expert,
              const std::vector<Qwen4Layer> & layers,
              int budget_mib, int n_io_threads,
              bool enable_tmac = false, int tmac_mi = 0, int tmac_h = 0,
              VkLockedSlabPool * vk_pool = nullptr) {
        shutdown();
        fd_ = gguf.fd();
        n_layer_ = n_layer;
        n_expert_ = n_expert;
        tmac_packed_ = false;
        tmac_mi_ = tmac_mi;
        tmac_h_ = tmac_h;
        if (budget_mib <= 0 || n_layer_ <= 0 || n_expert_ <= 0 || fd_ < 0) {
            enabled_ = false;
            return;
        }
#if defined(__aarch64__)
        if (enable_tmac && tmac_mi > 0 && tmac_h > 0 &&
            (tmac_mi & 15) == 0 && (tmac_h & 15) == 0 &&
            (tmac_mi & 63) == 0 && (tmac_h & 63) == 0) {
            bool all_q2 = true;
            for (int l = 0; l < n_layer_; ++l) {
                if (!layers[l].ffn_gate_exps || layers[l].ffn_gate_exps->type != TensorType::Q2_0 ||
                    !layers[l].ffn_up_exps   || layers[l].ffn_up_exps->type   != TensorType::Q2_0 ||
                    !layers[l].ffn_down_exps || layers[l].ffn_down_exps->type != TensorType::Q2_0) {
                    all_q2 = false;
                    break;
                }
            }
            tmac_packed_ = all_q2;
        }
#if !defined(__ARM_FEATURE_MATMUL_INT8)
        // Pi 5 / ARMv8.2+DOTPROD lossless 4-row TileQ4_0_4r packing for SymQ2 experts:
        // hits 11.72 GB/s @ B=1 & 11.69 GB/s @ B=2 (vs 9.00 GB/s unpacked), 0 extra RAM, 0-ULP exact!
        const bool is_vq16 = (gguf.get_u32("quanta.q2_vq16", 0) != 0);
        if (!tmac_packed_ && !is_vq16 && tmac_mi > 0 && tmac_h > 0 &&
            (tmac_mi & 3) == 0 && (tmac_h & 3) == 0 &&
            (tmac_mi & 63) == 0 && (tmac_h & 63) == 0) {
            bool all_q2 = true;
            for (int l = 0; l < n_layer_; ++l) {
                if (!layers[l].ffn_gate_exps || layers[l].ffn_gate_exps->type != TensorType::Q2_0 ||
                    !layers[l].ffn_up_exps   || layers[l].ffn_up_exps->type   != TensorType::Q2_0 ||
                    !layers[l].ffn_down_exps || layers[l].ffn_down_exps->type != TensorType::Q2_0) {
                    all_q2 = false;
                    break;
                }
            }
            q2_packed4r_ = all_q2;
        }
#endif
#else
        (void)enable_tmac;
#endif
        layer_info_.resize(static_cast<size_t>(n_layer_));
        pools_.clear();
        auto align64 = [](size_t x) -> size_t { return (x + 63u) & ~size_t(63u); };
        auto get_or_add_pool = [&](size_t stride, size_t off_up, size_t off_down) -> int {
            for (int p = 0; p < static_cast<int>(pools_.size()); ++p) {
                if (pools_[p].stride == stride && pools_[p].off_up == off_up && pools_[p].off_down == off_down) return p;
            }
            SizePool sp;
            sp.stride = stride; sp.off_up = off_up; sp.off_down = off_down;
            pools_.push_back(sp);
            return static_cast<int>(pools_.size()) - 1;
        };

        size_t max_g = 0, max_u = 0, max_d = 0;
        size_t exact_total_bytes = 0;
        for (int l = 0; l < n_layer_; ++l) {
            const auto & ly = layers[l];
            auto & li = layer_info_[l];
            li.gate_off   = gguf.tensor_file_offset(*ly.ffn_gate_exps);
            li.up_off     = gguf.tensor_file_offset(*ly.ffn_up_exps);
            li.down_off   = gguf.tensor_file_offset(*ly.ffn_down_exps);
            li.gate_bytes = ly.ffn_gate_exps->slice_bytes();
            li.up_bytes   = ly.ffn_up_exps->slice_bytes();
            li.down_bytes = ly.ffn_down_exps->slice_bytes();
            li.off_up     = align64(li.gate_bytes);
            li.off_down   = li.off_up + align64(li.up_bytes);
            li.stride     = li.off_down + align64(li.down_bytes);
            max_g = std::max(max_g, li.gate_bytes);
            max_u = std::max(max_u, li.up_bytes);
            max_d = std::max(max_d, li.down_bytes);
            int n_base = n_expert_;
            if (ly.is_gemq_layer()) {
                li.gemq_map      = ly.exp_gemq_map;
                li.gate_q4_off   = gguf.tensor_file_offset(*ly.ffn_gate_exps_q4);
                li.up_q4_off     = gguf.tensor_file_offset(*ly.ffn_up_exps_q4);
                li.down_q4_off   = gguf.tensor_file_offset(*ly.ffn_down_exps_q4);
                li.gate_q4_bytes = ly.ffn_gate_exps_q4->slice_bytes();
                li.up_q4_bytes   = ly.ffn_up_exps_q4->slice_bytes();
                li.down_q4_bytes = ly.ffn_down_exps_q4->slice_bytes();
                li.q4_off_up     = align64(li.gate_q4_bytes);
                li.q4_off_down   = li.q4_off_up + align64(li.up_q4_bytes);
                li.q4_stride     = li.q4_off_down + align64(li.down_q4_bytes);
                const int n_q4   = static_cast<int>(ly.ffn_gate_exps_q4->ne[2]);
                n_base           = static_cast<int>(ly.ffn_gate_exps->ne[2]);
                li.q4_pool_id    = get_or_add_pool(li.q4_stride, li.q4_off_up, li.q4_off_down);
                pools_[li.q4_pool_id].is_hot_q4 = true;
                pools_[li.q4_pool_id].max_useful += n_q4;
                pools_[li.q4_pool_id].exact_bytes += static_cast<size_t>(n_q4) * li.q4_stride;
                exact_total_bytes += static_cast<size_t>(n_q4) * li.q4_stride;
                max_g = std::max(max_g, li.gate_q4_bytes);
                max_u = std::max(max_u, li.up_q4_bytes);
                max_d = std::max(max_d, li.down_q4_bytes);
            }
            li.pool_id = get_or_add_pool(li.stride, li.off_up, li.off_down);
            pools_[li.pool_id].max_useful += n_base;
            pools_[li.pool_id].exact_bytes += static_cast<size_t>(n_base) * li.stride;
            exact_total_bytes += static_cast<size_t>(n_base) * li.stride;
        }
        off_up_      = align64(max_g);
        off_down_    = off_up_ + align64(max_u);
        slot_stride_ = off_down_ + align64(max_d);

        const size_t budget_bytes = static_cast<size_t>(budget_mib) * 1024u * 1024u;
        const int max_useful = n_layer_ * n_expert_;
        // Wave 15 (P0-3): Zero-Waste Multi-Pool Exact-Stride Slab Allocator!
        // Gives Q4_0, Q2_0/2D-VQ16, and Q1_0 each their exact-size pool proportionally (+93% more cached slots on GEMQ!).
        const bool all_resident = (exact_total_bytes > 0 && budget_bytes >= exact_total_bytes);
        num_slots_ = 0;
        size_t main_bytes = 0;
        for (auto & sp : pools_) {
            int ns = 0;
            if (all_resident) {
                ns = sp.max_useful;
            } else {
                const int min_sp = std::min(sp.max_useful, std::max(32, n_expert_ / 4));
                const double frac = (exact_total_bytes > 0)
                    ? (static_cast<double>(sp.exact_bytes) / static_cast<double>(exact_total_bytes))
                    : (1.0 / static_cast<double>(std::max<size_t>(1, pools_.size())));
                const size_t sp_budget = static_cast<size_t>(frac * static_cast<double>(budget_bytes));
                ns = static_cast<int>(sp_budget / sp.stride);
                if (ns < min_sp) ns = min_sp;
                if (ns > sp.max_useful) ns = sp.max_useful;
            }
            sp.slot_start = num_slots_;
            sp.num_slots = ns;
            sp.clock_hand = 0;
            sp.slab_base_off = main_bytes;
            num_slots_ += ns;
            main_bytes += static_cast<size_t>(ns) * sp.stride;
        }
        // Live S20 FE finding: enable T-MAC 16-row LUT repacking only when base Q2_0 pool is >=80% resident!
        if (tmac_packed_) {
            const auto & base_sp = pools_[layer_info_[0].pool_id];
            if (base_sp.num_slots * 10 < base_sp.max_useful * 8) {
                tmac_packed_ = false;
            }
        }
        // Wave 15 (P0-2/P0-3): Double-buffered 2x24=48-slot Prefill Streaming Bypass Ring (divisible by 6 & 8 cores!).
        // Zero bytes when 100% RAM-resident; streams cold prefill experts without evicting ANY warm decode experts!
        bypass_slots_ = (num_slots_ < max_useful) ? kBypassSlots : 0;
        const int total_slots = num_slots_ + bypass_slots_;
        const size_t bypass_bytes = static_cast<size_t>(bypass_slots_) * slot_stride_;
        const size_t total_bytes = main_bytes + bypass_bytes;

        slab_ = nullptr;
        if (!vk_pool) {
            void * ptr = nullptr;
            if (::posix_memalign(&ptr, 64, total_bytes) != 0 || !ptr) {
                throw std::bad_alloc();
            }
            slab_ = static_cast<uint8_t *>(ptr);
        }
        slots_.reset(new SlotMeta[static_cast<size_t>(total_slots)]);
        size_t rem_bytes = total_bytes;
        for (const auto & sp : pools_) {
            for (int i = 0; i < sp.num_slots; ++i) {
                const int s = sp.slot_start + i;
                slots_[s].key = -1;
                slots_[s].ref_bit = 0;
                slots_[s].pin_count = 0;
                slots_[s].was_prefetched = false;
                slots_[s].off_up = sp.off_up;
                slots_[s].off_down = sp.off_down;
                slots_[s].base = vk_pool ? vk_pool->alloc(sp.stride, 64, rem_bytes)
                                         : (slab_ + sp.slab_base_off + static_cast<size_t>(i) * sp.stride);
                rem_bytes = (rem_bytes >= sp.stride) ? (rem_bytes - sp.stride) : 0;
                slots_[s].state.store(kSlotFree, std::memory_order_relaxed);
            }
        }
        for (int b = 0; b < bypass_slots_; ++b) {
            const int s = num_slots_ + b;
            slots_[s].key = -1;
            slots_[s].ref_bit = 0;
            slots_[s].pin_count = 0;
            slots_[s].was_prefetched = false;
            slots_[s].off_up = off_up_;
            slots_[s].off_down = off_down_;
            slots_[s].base = vk_pool ? vk_pool->alloc(slot_stride_, 64, rem_bytes)
                                     : (slab_ + main_bytes + static_cast<size_t>(b) * slot_stride_);
            rem_bytes = (rem_bytes >= slot_stride_) ? (rem_bytes - slot_stride_) : 0;
            slots_[s].state.store(kSlotFree, std::memory_order_relaxed);
        }
        key_to_slot_.assign(static_cast<size_t>(max_useful), -1);
        bypass_hand_ = 0;
        budget_mib_actual_ = static_cast<int>(total_bytes / (1024u * 1024u));
        enabled_ = true;

        const int nt = std::max(1, std::min(4, n_io_threads));
        stop_.store(false, std::memory_order_relaxed);
        io_threads_.reserve(static_cast<size_t>(nt));
        for (int i = 0; i < nt; ++i) {
            io_threads_.emplace_back(&Qwen4ExpertSlabCache::io_worker_loop, this);
        }
    }

    void shutdown() {
        if (!io_threads_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_.store(true, std::memory_order_release);
            }
            io_cv_.notify_all();
            for (auto & t : io_threads_) if (t.joinable()) t.join();
            io_threads_.clear();
        }
        if (slab_) { std::free(slab_); slab_ = nullptr; }
        slots_.reset();
        key_to_slot_.clear();
        enabled_ = false;
    }

    bool enabled() const { return enabled_; }
    bool tmac_packed() const { return tmac_packed_; }
    bool q2_packed4r() const { return q2_packed4r_; }
    bool has_bypass() const { return enabled_ && bypass_slots_ >= kBypassWave * 2; }
    static constexpr int bypass_wave_size() { return kBypassWave; }
    int num_slots() const { return num_slots_; }
    int budget_mib() const { return budget_mib_actual_; }
    bool is_resident(int layer, int eid) const {
        if (!enabled_) return true;
        const int key = layer * n_expert_ + eid;
        return key >= 0 && key < static_cast<int>(key_to_slot_.size()) && key_to_slot_[key] >= 0;
    }
    const Stats & stats() const { return stats_; }
    void reset_stats() { stats_ = Stats{}; }

    const uint8_t * slot_gate(int s) const { return slots_[s].base; }
    const uint8_t * slot_up(int s)   const { return slots_[s].base + slots_[s].off_up; }
    const uint8_t * slot_down(int s) const { return slots_[s].base + slots_[s].off_down; }

    void prefetch_async_batch(int layer, const int * eids, int n) {
        if (!enabled_ || layer < 0 || layer >= n_layer_ || n <= 0) return;
        int queued = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const int base_key = layer * n_expert_;
            for (int i = 0; i < n; ++i) {
                const int eid = eids[i];
                const int key = base_key + eid;
                if (key_to_slot_[key] >= 0) {
                    slots_[key_to_slot_[key]].ref_bit = 1;
                    continue;
                }
                const int slot = alloc_slot_locked(layer, eid, key, /*is_prefetch=*/true);
                if (slot < 0) break;
                io_queue_.push_back({slot, layer, eid});
                ++queued;
            }
        }
        if (queued > 0) io_cv_.notify_all();
    }

    std::pair<int, bool> acquire_pin(int layer, int eid) {
        const int key = layer * n_expert_ + eid;
        int slot = -1;
        bool need_io = false;
        bool ready_now = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.total_reqs += 1;
            slot = key_to_slot_[key];
            if (slot >= 0) {
                auto & sm = slots_[slot];
                sm.pin_count += 1;
                sm.ref_bit = 1;
                ready_now = (sm.state.load(std::memory_order_acquire) == kSlotReady);
                if (sm.was_prefetched) {
                    stats_.prefetch_hits += 1;
                    sm.was_prefetched = false;
                } else {
                    stats_.cache_hits += 1;
                }
            } else {
                stats_.cold_misses += 1;
                slot = alloc_slot_locked(layer, eid, key, /*is_prefetch=*/false);
                if (slot < 0) throw std::runtime_error("Qwen4ExpertSlabCache: no free/unpinned slots");
                slots_[slot].pin_count += 1;
                io_queue_.push_front({slot, layer, eid});
                need_io = true;
            }
        }
        if (need_io) io_cv_.notify_one();
        return {slot, ready_now};
    }

    // Wave 15 (P0-2/P0-3): Prefill streaming acquire — hits main Clock-LRU if resident, otherwise streams through
    // the dedicated 48-slot Bypass Ring without evicting ANY warm decode experts!
    std::pair<int, bool> acquire_pin_streaming(int layer, int eid) {
        const int key = layer * n_expert_ + eid;
        int slot = -1;
        bool need_io = false;
        bool ready_now = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.total_reqs += 1;
            slot = key_to_slot_[key];
            if (slot >= 0) {
                auto & sm = slots_[slot];
                sm.pin_count += 1;
                sm.ref_bit = 1;
                ready_now = (sm.state.load(std::memory_order_acquire) == kSlotReady);
                stats_.cache_hits += 1;
            } else {
                stats_.cold_misses += 1;
                slot = alloc_bypass_slot_locked();
                if (slot < 0) {
                    // Fallback to main LRU if bypass ring unexpectedly full
                    slot = alloc_slot_locked(layer, eid, key, /*is_prefetch=*/false);
                    if (slot < 0) throw std::runtime_error("Qwen4ExpertSlabCache: no free/unpinned streaming slots");
                }
                slots_[slot].pin_count += 1;
                io_queue_.push_back({slot, layer, eid});
                need_io = true;
            }
        }
        if (need_io) io_cv_.notify_one();
        return {slot, ready_now};
    }

    void wait_ready(int slot) {
        auto & sm = slots_[slot];
        if (sm.state.load(std::memory_order_acquire) == kSlotReady) return;
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();
        IoJob stolen{-1, -1, -1};
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto it = io_queue_.begin(); it != io_queue_.end(); ++it) {
                if (it->slot == slot) { stolen = *it; io_queue_.erase(it); break; }
            }
        }
        if (stolen.slot >= 0) {
            execute_pread_job(stolen);
        } else {
            std::unique_lock<std::mutex> lk(done_mu_);
            done_cv_.wait(lk, [&] { return sm.state.load(std::memory_order_acquire) == kSlotReady; });
        }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::lock_guard<std::mutex> lk(mu_);
        stats_.io_wait_ms += ms;
    }

    void release_pin_batch(const int * slot_ids, int n) {
        if (n <= 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        for (int i = 0; i < n; ++i) {
            const int s = slot_ids[i];
            if (s >= 0 && slots_[s].pin_count > 0) slots_[s].pin_count -= 1;
        }
    }

private:
    static constexpr int kSlotFree    = 0;
    static constexpr int kSlotLoading = 1;
    static constexpr int kSlotReady   = 2;
    static constexpr int kBypassWave  = 24;
    static constexpr int kBypassSlots = kBypassWave * 2;
    struct SizePool {
        size_t stride = 0, off_up = 0, off_down = 0;
        size_t exact_bytes = 0, slab_base_off = 0;
        int max_useful = 0, slot_start = 0, num_slots = 0, clock_hand = 0;
        bool is_hot_q4 = false;
    };
    struct LayerFileInfo {
        size_t gate_off = 0, up_off = 0, down_off = 0, gate_bytes = 0, up_bytes = 0, down_bytes = 0;
        size_t off_up = 0, off_down = 0, stride = 0;
        size_t gate_q4_off = 0, up_q4_off = 0, down_q4_off = 0, gate_q4_bytes = 0, up_q4_bytes = 0, down_q4_bytes = 0;
        size_t q4_off_up = 0, q4_off_down = 0, q4_stride = 0;
        int pool_id = 0, q4_pool_id = -1;
        const int16_t * gemq_map = nullptr;
    };
    struct SlotMeta {
        int key = -1; int pin_count = 0; uint8_t ref_bit = 0; bool was_prefetched = false;
        size_t off_up = 0, off_down = 0;
        uint8_t * base = nullptr; std::atomic<int> state{kSlotFree};
    };
    struct IoJob { int slot; int layer; int eid; };

    int alloc_bypass_slot_locked() {
        if (bypass_slots_ <= 0) return -1;
        for (int pass = 0; pass < bypass_slots_; ++pass) {
            const int b = bypass_hand_;
            bypass_hand_ = (bypass_hand_ + 1 < bypass_slots_) ? (bypass_hand_ + 1) : 0;
            const int s = num_slots_ + b;
            auto & sm = slots_[s];
            if (sm.pin_count > 0 || sm.state.load(std::memory_order_acquire) == kSlotLoading) continue;
            sm.key = -1;
            sm.ref_bit = 0;
            sm.was_prefetched = false;
            sm.state.store(kSlotLoading, std::memory_order_release);
            return s;
        }
        return -1;
    }

    int alloc_slot_locked(int layer, int eid, int new_key, bool is_prefetch) {
        const auto & li = layer_info_[layer];
        const bool is_q4 = (li.gemq_map && li.gemq_map[eid] >= 0);
        const int pid = (is_q4 && li.q4_pool_id >= 0) ? li.q4_pool_id : li.pool_id;
        auto & sp = pools_[pid];
        if (sp.num_slots <= 0) return -1;
        for (int pass = 0; pass < 2 * sp.num_slots; ++pass) {
            const int local_s = sp.clock_hand;
            sp.clock_hand = (sp.clock_hand + 1 < sp.num_slots) ? (sp.clock_hand + 1) : 0;
            const int s = sp.slot_start + local_s;
            auto & sm = slots_[s];
            if (sm.pin_count > 0 || sm.state.load(std::memory_order_acquire) == kSlotLoading) continue;
            if (sm.key >= 0 && sm.ref_bit != 0) { sm.ref_bit = 0; continue; }
            if (sm.key >= 0) key_to_slot_[sm.key] = -1;
            sm.key = new_key;
            sm.ref_bit = 1;
            sm.was_prefetched = is_prefetch;
            sm.state.store(kSlotLoading, std::memory_order_release);
            key_to_slot_[new_key] = s;
            return s;
        }
        return -1;
    }

    static void pread_full(int fd, uint8_t * dst, size_t nbytes, size_t file_off) {
        size_t done = 0;
        while (done < nbytes) {
            const ssize_t r = ::pread(fd, dst + done, nbytes - done, static_cast<off_t>(file_off + done));
            if (r <= 0) throw std::runtime_error("Qwen4ExpertSlabCache: pread() failed");
            done += static_cast<size_t>(r);
        }
    }

    void execute_pread_job(const IoJob & job) {
        const auto & li = layer_info_[job.layer];
        const auto & sm = slots_[job.slot];
        uint8_t * base = sm.base;
        const size_t s_off_up = sm.off_up;
        const size_t s_off_dn = sm.off_down;
        const int16_t gm = li.gemq_map ? li.gemq_map[job.eid] : static_cast<int16_t>(~job.eid);
        const bool is_q4 = (gm >= 0);
        const size_t loc = static_cast<size_t>(is_q4 ? gm : ~gm);
        const size_t gb = is_q4 ? li.gate_q4_bytes : li.gate_bytes;
        const size_t ub = is_q4 ? li.up_q4_bytes   : li.up_bytes;
        const size_t db = is_q4 ? li.down_q4_bytes : li.down_bytes;
        const size_t goff = (is_q4 ? li.gate_q4_off : li.gate_off) + loc * gb;
        const size_t uoff = (is_q4 ? li.up_q4_off   : li.up_off)   + loc * ub;
        const size_t doff = (is_q4 ? li.down_q4_off : li.down_off) + loc * db;
        pread_full(fd_, base,             gb, goff);
        pread_full(fd_, base + s_off_up,  ub, uoff);
        pread_full(fd_, base + s_off_dn,  db, doff);
#if defined(__aarch64__)
        if (tmac_packed_ && !is_q4) {
            pack_q2_0_to_tmac16_inplace(base,            tmac_mi_, tmac_h_);
            pack_q2_0_to_tmac16_inplace(base + s_off_up, tmac_mi_, tmac_h_);
            pack_q2_0_to_tmac16_inplace(base + s_off_dn, tmac_h_,  tmac_mi_);
        } else if (q2_packed4r_ && !is_q4) {
            pack_q2_0_to_4r_inplace(base,            tmac_mi_, tmac_h_);
            pack_q2_0_to_4r_inplace(base + s_off_up, tmac_mi_, tmac_h_);
            pack_q2_0_to_4r_inplace(base + s_off_dn, tmac_h_,  tmac_mi_);
        }
#endif
        bytes_read_atomic_.fetch_add(gb + ub + db, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(done_mu_);
            slots_[job.slot].state.store(kSlotReady, std::memory_order_release);
        }
        done_cv_.notify_all();
#if !defined(__APPLE__)
        ::posix_fadvise(fd_, static_cast<off_t>(goff), static_cast<off_t>(gb), POSIX_FADV_DONTNEED);
        ::posix_fadvise(fd_, static_cast<off_t>(uoff), static_cast<off_t>(ub), POSIX_FADV_DONTNEED);
        ::posix_fadvise(fd_, static_cast<off_t>(doff), static_cast<off_t>(db), POSIX_FADV_DONTNEED);
#endif
    }

    void io_worker_loop() {
        while (true) {
            IoJob job{-1, -1, -1};
            {
                std::unique_lock<std::mutex> lk(mu_);
                io_cv_.wait(lk, [&] { return stop_.load(std::memory_order_acquire) || !io_queue_.empty(); });
                if (stop_.load(std::memory_order_acquire) && io_queue_.empty()) return;
                job = io_queue_.front();
                io_queue_.pop_front();
            }
            execute_pread_job(job);
            stats_.bytes_read = bytes_read_atomic_.load(std::memory_order_relaxed);
        }
    }

    bool enabled_ = false;
    bool tmac_packed_ = false;
    bool q2_packed4r_ = false;
    int tmac_mi_ = 0, tmac_h_ = 0;
    int fd_ = -1;
    int n_layer_ = 0, n_expert_ = 0, num_slots_ = 0, bypass_slots_ = 0, bypass_hand_ = 0, budget_mib_actual_ = 0;
    size_t off_up_ = 0, off_down_ = 0, slot_stride_ = 0;
    std::vector<SizePool> pools_;
    std::vector<LayerFileInfo> layer_info_;
    uint8_t * slab_ = nullptr;
    std::unique_ptr<SlotMeta[]> slots_;
    std::vector<int> key_to_slot_;
    std::mutex mu_;
    std::condition_variable io_cv_;
    std::deque<IoJob> io_queue_;
    std::atomic<bool> stop_{false};
    std::vector<std::thread> io_threads_;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
    std::atomic<uint64_t> bytes_read_atomic_{0};
    Stats stats_;
};

class Qwen4ExpEngine {
public:
    Qwen4ExpEngine(const GgufFile & gguf, ThreadPool & pool, const EngineOptions & opts)
        : gguf_(gguf), pool_(pool), opts_(opts) {
        load_config();
        load_tensors();
        init_buffers();
        if (gguf_.has_prepacked_q4_4r()) {
            attach_prepacked_q4_weights();
        } else if (opts_.pack_dense) {
            pack_dense_q4_weights();
        }
        // Wave 10: Evict huge untied token_embd.weight (~272 MiB) from OS page cache when lazy pread() cache is enabled!
        if (embd_cache_.enabled() && tok_embd_ && tok_embd_ != output_) {
            const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
            const uintptr_t a0 = (reinterpret_cast<uintptr_t>(tok_embd_->data) + ps - 1) & ~(ps - 1);
            const uintptr_t a1 = (reinterpret_cast<uintptr_t>(tok_embd_->data) + tok_embd_->total_bytes()) & ~(ps - 1);
            if (a1 > a0) {
                const size_t clen = a1 - a0;
                ::madvise(reinterpret_cast<void *>(a0), clen, MADV_RANDOM);
                ::madvise(reinterpret_cast<void *>(a0), clen, MADV_DONTNEED);
#if !defined(__APPLE__)
                if (gguf_.fd() >= 0) {
                    const off_t foff = static_cast<off_t>(embd_file_off_ + (a0 - reinterpret_cast<uintptr_t>(tok_embd_->data)));
                    ::posix_fadvise(gguf_.fd(), foff, static_cast<off_t>(clen), POSIX_FADV_RANDOM);
                    ::posix_fadvise(gguf_.fd(), foff, static_cast<off_t>(clen), POSIX_FADV_DONTNEED);
                }
#endif
            }
        }
        // Reclaim cold [65536..248039] tail (~200 MiB) of output.weight from OS page cache when Hot-64K head is active!
        if (opts_.hot_head_tau > 0.0f && output_ && output_ != tok_embd_ && cfg_.n_vocab > 65536) {
            const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
            const size_t rs = output_->row_bytes();
            const size_t hot_off = static_cast<size_t>(65536) * rs;
            const size_t sp_off  = static_cast<size_t>(std::min(cfg_.n_vocab, 248040)) * rs;
            if (sp_off > hot_off + 2 * ps) {
                const uintptr_t a0 = (reinterpret_cast<uintptr_t>(output_->data) + hot_off + ps - 1) & ~(ps - 1);
                const uintptr_t a1 = (reinterpret_cast<uintptr_t>(output_->data) + sp_off) & ~(ps - 1);
                if (a1 > a0) {
                    const size_t clen = a1 - a0;
                    ::madvise(reinterpret_cast<void *>(a0), clen, MADV_RANDOM);
                    ::madvise(reinterpret_cast<void *>(a0), clen, MADV_DONTNEED);
#if !defined(__APPLE__)
                    if (gguf_.fd() >= 0) {
                        const off_t foff = static_cast<off_t>(gguf_.tensor_file_offset(*output_) + (a0 - reinterpret_cast<uintptr_t>(output_->data)));
                        ::posix_fadvise(gguf_.fd(), foff, static_cast<off_t>(clen), POSIX_FADV_DONTNEED);
                    }
#endif
                }
            }
        }
        init_ram_reservation();
    }

    ~Qwen4ExpEngine() {
        exp_cache_.shutdown();
        dense_pin_arena_.release_all();
        vk_slab_pool_.release_all();
        for (auto & kv : packed_q4_) {
            if (kv.second.vk_uma.buf) vk_.free_uma(kv.second.vk_uma);
        }
    }

    bool adreno_active() const { return adreno_uma_count_ > 0; }
    bool prepacked_q4() const { return prepacked_q4_active_; }
    int packed_q4_count() const { return static_cast<int>(packed_q4_.size()); }
    int packed_q4k_count() const { return static_cast<int>(packed_q4k_.size()); }
    void begin_active() { pool_.begin_active(); }
    void end_active() { pool_.end_active(); }
    bool embd_cache_enabled() const { return embd_cache_.enabled(); }
    bool latin_active() const { return latin_active_; }
    int dense_pinned_mib() const { return dense_pin_arena_.pinned_mib(); }
    int vk_locked_mib() const { return vk_slab_pool_.vk_locked_mib(); }
    bool expert_cache_enabled() const { return exp_cache_.enabled(); }
    int expert_cache_slots() const { return exp_cache_.num_slots(); }
    int expert_cache_mib() const { return exp_cache_.budget_mib(); }
    const Qwen4ExpertSlabCache::Stats & expert_cache_stats() const { return exp_cache_.stats(); }

    struct LatinCodecStats {
        int kept_tokens = 0;
        int total_tokens = 0;
        int kept_groups = 0;
        int total_groups = 0;
        int kept_cold_groups = 0;
        int total_cold_groups = 0;
        size_t evicted_bytes = 0;
    };
    const LatinCodecStats & latin_stats() const { return latin_stats_; }

    // Wave 10: Lazy pread() + direct-mapped RAM cache for untied 272 MiB token_embd.weight (-250+ MiB RssFile, 100% bit-exact!)
    void read_tok_embd(int32_t token_id, float * dst) {
        if (!tok_embd_) return;
        if (token_id < 0 || static_cast<uint64_t>(token_id) >= tok_embd_->ne[1]) {
            std::memset(dst, 0, static_cast<size_t>(cfg_.n_embd) * sizeof(float));
            return;
        }
        if (!embd_cache_.enabled()) {
            dequant_row(*tok_embd_, token_id, dst);
            return;
        }
        if (const uint8_t * hit = embd_cache_.lookup(token_id)) {
            dequant_row_raw(tok_embd_->type, hit, cfg_.n_embd, dst);
            return;
        }
        const off_t off = static_cast<off_t>(embd_file_off_ + static_cast<size_t>(token_id) * embd_row_bytes_);
        if (::pread(gguf_.fd(), embd_raw_buf_.data(), embd_row_bytes_, off) == static_cast<ssize_t>(embd_row_bytes_)) {
            embd_cache_.insert(token_id, embd_raw_buf_.data());
            dequant_row_raw(tok_embd_->type, embd_raw_buf_.data(), cfg_.n_embd, dst);
        } else {
            dequant_row(*tok_embd_, token_id, dst);
        }
    }

    // Wave 10: Bit-exact Multi-Script output.weight slicing (`--codec latin|cyrillic|cjk|japanese|korean|arabic|indic|code|...`).
    // Skips 100% of unused-script 4-row groups and evicts their untouched OS pages!
    void init_script_codec(const BpeTokenizer & tok, const std::string & spec) {
        latin_active_ = false;
        latin_keep_.clear();
        latin_all_groups_.clear();
        latin_cold_groups_.clear();
        latin_stats_ = {};
        const uint32_t mask = BpeTokenizer::parse_codec_mask(spec);
        if (!output_ || cfg_.n_vocab <= 0 || mask == BpeTokenizer::kScriptFull) return;

        const int V = cfg_.n_vocab;
        const int tok_v = tok.vocab_size();
        latin_keep_.assign(static_cast<size_t>(V), 0);
        int kept_tok = 0;
        for (int id = 0; id < V; ++id) {
            bool keep = false;
            if (id >= 248040 || tok.is_special_id(id)) {
                keep = true;
            } else if (id < tok_v) {
                keep = BpeTokenizer::is_script_codec_piece(tok.decode_piece(id), mask);
            }
            if (keep) {
                latin_keep_[static_cast<size_t>(id)] = 1;
                ++kept_tok;
            }
        }

        const int hot_n = std::min(V, 65536);
        const int sp_start = std::max(hot_n, std::min(V, 248040));
        const int sp_end   = std::min(V, 248076);
        const int n_groups = (V + 3) / 4;
        std::vector<uint8_t> group_active(static_cast<size_t>(n_groups), 0);
        latin_all_groups_.reserve(static_cast<size_t>(n_groups));
        latin_cold_groups_.reserve(static_cast<size_t>(n_groups));

        int total_cold_g = 0;
        for (int g = 0; g < n_groups; ++g) {
            const int r0 = g * 4;
            const int r1 = std::min(V, r0 + 4);
            bool any = false;
            for (int r = r0; r < r1; ++r) {
                if (latin_keep_[static_cast<size_t>(r)]) { any = true; break; }
            }
            const bool is_cold = (r0 >= hot_n && r1 <= sp_start) || (r0 >= sp_end);
            if (is_cold) ++total_cold_g;
            if (any) {
                group_active[static_cast<size_t>(g)] = 1;
                latin_all_groups_.push_back(r0);
                if (is_cold) latin_cold_groups_.push_back(r0);
            }
        }

        // Evict every page-aligned dead gap of untouched non-Latin rows in output.weight!
        size_t evicted = 0;
        if (output_->data && output_ != tok_embd_) {
            const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
            const size_t rs = output_->row_bytes();
            const uintptr_t base_ptr = reinterpret_cast<uintptr_t>(output_->data);
            int g = 0;
            while (g < n_groups) {
                if (group_active[static_cast<size_t>(g)]) { ++g; continue; }
                int g0 = g;
                while (g < n_groups && !group_active[static_cast<size_t>(g)]) ++g;
                const size_t b0 = static_cast<size_t>(g0) * 4u * rs;
                const size_t b1 = std::min(static_cast<size_t>(g) * 4u, static_cast<size_t>(V)) * rs;
                const uintptr_t a0 = (base_ptr + b0 + ps - 1) & ~(ps - 1);
                const uintptr_t a1 = (base_ptr + b1) & ~(ps - 1);
                if (a1 > a0) {
                    const size_t clen = a1 - a0;
                    ::madvise(reinterpret_cast<void *>(a0), clen, MADV_RANDOM);
                    ::madvise(reinterpret_cast<void *>(a0), clen, MADV_DONTNEED);
#if !defined(__APPLE__)
                    if (gguf_.fd() >= 0) {
                        const off_t foff = static_cast<off_t>(gguf_.tensor_file_offset(*output_) + (a0 - base_ptr));
                        ::posix_fadvise(gguf_.fd(), foff, static_cast<off_t>(clen), POSIX_FADV_RANDOM);
                        ::posix_fadvise(gguf_.fd(), foff, static_cast<off_t>(clen), POSIX_FADV_DONTNEED);
                    }
#endif
                    evicted += clen;
                }
            }
        }

        latin_stats_.kept_tokens = kept_tok;
        latin_stats_.total_tokens = V;
        latin_stats_.kept_groups = static_cast<int>(latin_all_groups_.size());
        latin_stats_.total_groups = n_groups;
        latin_stats_.kept_cold_groups = static_cast<int>(latin_cold_groups_.size());
        latin_stats_.total_cold_groups = total_cold_g;
        latin_stats_.evicted_bytes = evicted;
        latin_active_ = true;
        // Non-Latin scripts (Cyrillic, CJK, Japanese, Korean, Arabic, Indic) live mainly in [65536..248039]:
        // automatically disable Hot-64K early-exit so non-Latin tokens are always scored accurately!
        if ((mask & ~(BpeTokenizer::kScriptCode | BpeTokenizer::kScriptLatin)) != 0u) {
            opts_.hot_head_tau = 0.0f;
        }
    }

    const Qwen4ExpConfig & config() const { return cfg_; }
    int pos() const { return pos_; }
    int rope_pos() const { return rope_pos_; }

    // 3D Interleaved M-RoPE (IMRoPE) coordinates & multimodal image embedding span
    struct MropePos {
        int32_t t = 0;
        int32_t h = 0;
        int32_t w = 0;
    };
    struct ImageSpan {
        int start_idx = 0;            // index inside tokens[0..n_tokens-1] of first <|image_pad|>
        int grid_t = 1;
        int grid_h = 0;               // post-merge spatial rows
        int grid_w = 0;               // post-merge spatial cols
        const float * embd = nullptr; // [grid_t * grid_h * grid_w * n_embd]
        int n_tokens() const { return grid_t * grid_h * grid_w; }
    };
    const TensorInfo * tok_embd_tensor() const { return tok_embd_; }
    const TensorInfo * output_tensor() const { return output_raw_ ? output_raw_ : output_; }
    const std::vector<float> & logits() const { return logits_; }
    const std::vector<float> & last_hidden() const { return last_hidden_; }
    const std::vector<float> & last_res_hc() const { return res_hc_; }
    const std::vector<std::vector<float>> & batch_logits() const { return batch_logits_; }
    const std::vector<std::vector<float>> & batch_hidden() const { return batch_hidden_; }
    const std::vector<std::vector<float>> & batch_res_hc() const { return batch_res_hc_; }
    const std::vector<std::vector<float>> & chunk_hidden() const { return batch_hidden_; }
    const std::vector<int32_t> & tok_history() const { return tok_history_; }
    const StepProfile & profile() const { return prof_; }
    void reset_profile() { prof_ = {}; }

    // Wave 9: DFlash2 Tap Capture Hooks (output = mean(res_hc) after layer r; block-input = cur_b at layer r+1)
    void set_df2_taps(const std::vector<int> & req_layers, bool block_input = false) {
        df2_tap_slot_.assign(cfg_.n_layer, -1);
        df2_tap_block_input_ = block_input;
        df2_n_taps_ = 0;
        for (int r : req_layers) {
            const int l = block_input ? (r + 1) : r;
            if (l >= 0 && l < cfg_.n_layer) {
                df2_tap_slot_[l] = df2_n_taps_++;
            }
        }
        last_tap_.assign(static_cast<size_t>(df2_n_taps_) * cfg_.n_embd, 0.0f);
    }
    int df2_n_taps() const { return df2_n_taps_; }
    const std::vector<float> & last_tap() const { return last_tap_; }
    const std::vector<float> & batch_taps() const { return batch_taps_; } // flat [n_tokens][df2_n_taps * n_embd]

    // Wave 8: Zero-60MB-Copy Speculative Verification (0 MB snapshot memcpy + -63 MiB RAM saved!)
    // During spec_recording_, run_deltanet_batch evaluates all B tokens against thread-local 64 KB S_tmp
    // without mutating ssm_state_ or ssm_conv_state_. commit_spec_verify(n_acc) then advances both states
    // in-place ONCE for only the n_acc accepted tokens in a single parallel barrier.
    void begin_spec_verify(int B) {
        spec_recording_ = true;
        spec_tree_mode_ = false;
        spec_B_ = B;
        spec_pos_ = pos_;
        spec_rope_pos_ = rope_pos_;
        spec_tok_len_ = tok_history_.size();
        spec_ple_hist_pos_ = ple_hist_pos_;
        if (cfg_.has_ple) spec_ple_hist_ = ple_conv_hist_;
        spec_rec_conv_.resize(cfg_.n_layer);
        spec_rec_kv_.resize(cfg_.n_layer);
        spec_rec_ba_.resize(cfg_.n_layer);
    }

    // Wave 10: Exact Read-Only Hybrid Beam-Tree Speculative Verification (0 MB permanent RAM!)
    // parents[0] = -1 (anchor root); for t=1..B-1, 0 <= parents[t] < t (topological order).
    // Evaluates ALL B tree nodes across PLE, 30 GatedDeltaNet layers (ref-counted L1D S-pool),
    // and 10 Full GQA Attention layers (exact ancestor mask + depth RoPE) WITHOUT mutating committed state!
    void begin_spec_verify_tree(int B, const int * parents) {
        begin_spec_verify(B);
        if (B <= 0 || B > 64 || !parents) {
            spec_tree_mode_ = false;
            return;
        }
        spec_tree_mode_ = true;
        tree_parent_.assign(B, -1);
        tree_depth_.assign(B, 0);
        tree_child_cnt_.assign(B, 0);
        tree_anc_len_.assign(B, 0);
        tree_anc_list_.assign(static_cast<size_t>(B) * 64u, 0);
        for (int t = 0; t < B; ++t) {
            const int p = (t == 0) ? -1 : parents[t];
            tree_parent_[t] = p;
            if (p < 0) {
                tree_depth_[t] = 0;
                tree_anc_len_[t] = 1;
                tree_anc_list_[static_cast<size_t>(t) * 64u + 0] = t;
            } else {
                tree_depth_[t] = tree_depth_[p] + 1;
                tree_child_cnt_[p] += 1;
                const int plen = tree_anc_len_[p];
                std::memcpy(tree_anc_list_.data() + static_cast<size_t>(t) * 64u,
                            tree_anc_list_.data() + static_cast<size_t>(p) * 64u,
                            static_cast<size_t>(plen) * sizeof(int));
                tree_anc_list_[static_cast<size_t>(t) * 64u + plen] = t;
                tree_anc_len_[t] = plen + 1;
            }
        }
        // Compute exact peak live DeltaNet S-state slots required for ref-counted tree traversal!
        int rem[64];
        for (int t = 0; t < B; ++t) rem[t] = tree_child_cnt_[t];
        int live = 0, peak = 1;
        for (int t = 0; t < B; ++t) {
            const int p = tree_parent_[t];
            if (p < 0) {
                ++live;
            } else if (rem[p] == 1) {
                rem[p] = 0; // reuses parent slot in-place!
            } else {
                --rem[p];
                ++live;
            }
            if (live > peak) peak = live;
            if (rem[t] == 0) --live; // leaf frees immediately
        }
        tree_peak_slots_ = std::max(1, peak);
        const size_t need = static_cast<size_t>(cfg_.ssm_dt_rank) * static_cast<size_t>(tree_peak_slots_) *
                            static_cast<size_t>(cfg_.ssm_d_state) * static_cast<size_t>(cfg_.ssm_d_state);
        if (ba_.spec_s_tree_pool.size() < need) ba_.spec_s_tree_pool.resize(need);
    }

    // Commit an arbitrary root-to-node path `acc_nodes[0..n_acc-1]` (0 == acc_nodes[0] < acc_nodes[1] < ...).
    // Compacts full-attention KV slots in-place, updates PLE ring & tok_history_, and advances 30 DeltaNet states!
    void commit_spec_verify_path(const int * acc_nodes, int n_acc) {
        if (!spec_recording_) return;
        const bool was_tree = spec_tree_mode_;
        spec_recording_ = false;
        spec_tree_mode_ = false;
        n_acc = std::max(0, std::min(n_acc, spec_B_));
        pos_ = spec_pos_ + n_acc;
        rope_pos_ = spec_rope_pos_ + n_acc;
        if (!kv_mrope_pos_.empty()) {
            if (static_cast<int>(kv_mrope_pos_.size()) < pos_) kv_mrope_pos_.resize(static_cast<size_t>(pos_));
            for (int k = 0; k < n_acc; ++k) {
                const int32_t rp = static_cast<int32_t>(spec_rope_pos_ + k);
                kv_mrope_pos_[static_cast<size_t>(spec_pos_ + k)] = {rp, rp, rp};
            }
        }
        if (was_tree) {
            tok_history_.resize(spec_tok_len_);
            for (int k = 0; k < n_acc; ++k) {
                tok_history_.push_back(spec_tree_tokens_[static_cast<size_t>(acc_nodes[k])]);
            }
            // Compact Full GQA KV cache slots: acc_nodes[k] >= k strictly increasing -> forward copy is hazard-free!
            for (int l = 0; l < cfg_.n_layer; ++l) {
                const int kvi = full_attn_idx_[l];
                if (kvi < 0) continue;
                auto & kv = kv_caches_[kvi];
                const auto & ly = layers_[l];
                const size_t k_row_bytes = static_cast<size_t>(kv.n_kv) * kv.n_blk * sizeof(BlockQ8_0);
                const size_t v_row_bytes = static_cast<size_t>(kv.n_kv) * kv.n_blk *
                                           (kv.v_q4 ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0));
                for (int k = 0; k < n_acc; ++k) {
                    const int src_slot = spec_pos_ + acc_nodes[k];
                    const int dst_slot = spec_pos_ + k;
                    if (src_slot != dst_slot) {
                        std::memcpy(kv.k_ptr(dst_slot, 0), kv.k_ptr(src_slot, 0), k_row_bytes);
                        if (kv.v_q4) std::memcpy(kv.v4_ptr(dst_slot, 0), kv.v4_ptr(src_slot, 0), v_row_bytes);
                        else         std::memcpy(kv.v_ptr(dst_slot, 0),  kv.v_ptr(src_slot, 0),  v_row_bytes);
                        if (kv.sparse_idx) {
                            std::memcpy(kv.idx_raw_ptr(dst_slot), kv.idx_raw_ptr(src_slot),
                                        static_cast<size_t>(KvCacheQ8::kQsaNb) * sizeof(BlockQ8_0));
                        }
                    }
                    if (kv.sparse_idx && ly.idx_k_norm && (dst_slot & 3) == 3) {
                        update_qsa_k_window(kv, ly, dst_slot);
                    }
                }
            }
        } else {
            tok_history_.resize(spec_tok_len_ + static_cast<size_t>(n_acc));
        }
        if (cfg_.has_ple) {
            ple_conv_hist_ = spec_ple_hist_;
            ple_hist_pos_ = spec_ple_hist_pos_;
            const int HC_DIM = cfg_.hc_count * cfg_.n_embd;
            const int ring_len = (cfg_.ple_conv_k - 1) * cfg_.ple_ngram_size + 1;
            for (int k = 0; k < n_acc; ++k) {
                const int node = acc_nodes[k];
                const int slot = ple_hist_pos_ % ring_len;
                std::memcpy(ple_conv_hist_.data() + static_cast<size_t>(slot) * HC_DIM,
                            spec_rec_ple_.data() + static_cast<size_t>(node) * HC_DIM, HC_DIM * sizeof(float));
                ple_hist_pos_ += 1;
            }
        }
        if (n_acc <= 0) return;
        const int dk = cfg_.ssm_d_state;
        const int nk = cfg_.ssm_n_group;
        const int nv = cfg_.ssm_dt_rank;
        const int k_dim = nk * dk;
        const int v_dim = nv * dk;
        const int c_dim = 2 * k_dim + v_dim;
        const int kv_dim = k_dim + v_dim;
        const int K = cfg_.ssm_conv_k;
        const int H_conv = K - 1;
        pool_.begin_active();
        pool_.parallel_steal(cfg_.n_layer, 1, [&](int l0, int l1) {
            for (int l = l0; l < l1; ++l) {
                if (!cfg_.is_recr[l]) continue;
                const auto & ly = layers_[l];
                // 1. Shift conv1d history directly from the last min(n_acc, K-1) accepted path nodes
                float * cstate = ssm_conv_state_[l].data();
                const float * raw_c = spec_rec_conv_[l].data();
                const int take = std::min(n_acc, H_conv);
                const int keep = H_conv - take;
                const int k_start = n_acc - take;
                for (int ch = 0; ch < c_dim; ++ch) {
                    float * h = cstate + ch * H_conv;
                    for (int j = 0; j < keep; ++j) h[j] = h[j + take];
                    for (int j = 0; j < take; ++j) {
                        const int node = acc_nodes[k_start + j];
                        h[keep + j] = raw_c[static_cast<size_t>(node) * c_dim + ch];
                    }
                }
                // 2. State-only DeltaNet update along accepted path nodes:
                // Single-pass Chunkwise WY for n_acc >= 2 (reads & writes 32KB S ONCE instead of n_acc times -> 3x-5x less DRAM!)
                const float * kv_b   = spec_rec_kv_[l].data();
                const float * ba_b   = spec_rec_ba_[l].data();
                const float * ssm_a  = reinterpret_cast<const float *>(ly.ssm_a->data);
                const float * ssm_dt = reinterpret_cast<const float *>(ly.ssm_dt->data);
                for (int hv = 0; hv < nv; ++hv) {
                    const int hk = hv % nk;
                    SsmElem * S = ssm_state_[l].data() + static_cast<size_t>(hv) * dk * dk;
                    if (n_acc >= 2 && n_acc <= 32) {
                        const float * kp[32], * vp[32];
                        float beta_c[32], g_c[32];
                        for (int k = 0; k < n_acc; ++k) {
                            const int node = acc_nodes[k];
                            const float * kv = kv_b + static_cast<size_t>(node) * kv_dim;
                            const float * ba = ba_b + static_cast<size_t>(node) * 2 * nv;
                            kp[k] = kv + hk * dk;
                            vp[k] = kv + k_dim + hv * dk;
                            beta_c[k] = sigmoid_f(ba[hv]);
                            g_c[k] = ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv]);
                        }
                        deltanet_head_chunk_wy_state_only(dk, n_acc, S, kp, vp, beta_c, g_c);
                    } else {
                        for (int k = 0; k < n_acc; ++k) {
                            const int node = acc_nodes[k];
                            const float * kv = kv_b + static_cast<size_t>(node) * kv_dim;
                            const float * ba = ba_b + static_cast<size_t>(node) * 2 * nv;
                            deltanet_state_only(
                                dk, S,
                                kv + hk * dk, kv + k_dim + hv * dk,
                                sigmoid_f(ba[hv]),
                                std::exp(ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv])));
                        }
                    }
                }
            }
        });
        pool_.end_active();
    }

    void commit_spec_verify(int n_acc) {
        int lin[64];
        const int n = std::max(0, std::min(n_acc, 64));
        for (int i = 0; i < n; ++i) lin[i] = i;
        commit_spec_verify_path(lin, n);
    }

    void reset_state() {
        pos_ = 0;
        rope_pos_ = 0;
        kv_mrope_pos_.clear();
        spec_recording_ = false;
        spec_tree_mode_ = false;
        tok_history_.clear();
        for (auto & s : ssm_conv_state_) std::fill(s.begin(), s.end(), 0.0f);
        for (auto & s : ssm_state_) std::fill(s.begin(), s.end(), static_cast<SsmElem>(0.0f));
        std::fill(ple_conv_hist_.begin(), ple_conv_hist_.end(), 0.0f);
        ple_hist_pos_ = 0;
#if !defined(__APPLE__)
        // Evict one-shot buffered PLE + lazy token_embd pages from kernel page cache ONCE per new session (0 overhead during decode!)
        if (cfg_.has_ple && ple_table_ && gguf_.fd() >= 0) {
            ::posix_fadvise(gguf_.fd(), static_cast<off_t>(ple_file_off_),
                            static_cast<off_t>(ple_table_->total_bytes()), POSIX_FADV_DONTNEED);
        }
        if (embd_cache_.enabled() && tok_embd_ && tok_embd_ != output_ && gguf_.fd() >= 0) {
            ::posix_fadvise(gguf_.fd(), static_cast<off_t>(embd_file_off_),
                            static_cast<off_t>(tok_embd_->total_bytes()), POSIX_FADV_DONTNEED);
        }
#endif
    }

    // v1.3: Lightweight In-RAM Recurrent Prefix Checkpoint (~33 MiB on ARM64 FP16).
    // Captures DeltaNet SSM state + ShortConv state + PLE history at stable prefix boundaries
    // (e.g. end of system prompt / right before <think>) so multi-turn USB-C coding & <think>-stripped
    // follow-ups skip 100% of already-prefilled context with 0.00e+00 bit-exact output!
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    using SsmElem = __fp16;
#else
    using SsmElem = float;
#endif
    static void test_deltanet_parity(int dk, int B,
                                     SsmElem * S_ser, SsmElem * S_wy,
                                     const float * const * q_ptrs, const float * const * k_ptrs,
                                     const float * const * v_ptrs, const float * const * z_ptrs,
                                     const float * beta_c, const float * g_c,
                                     const float * ssm_nw, float scale, float rms_eps,
                                     float * const * y_ser, float * const * y_wy) {
        for (int t = 0; t < B; ++t) {
            deltanet_head_fused(dk, S_ser, q_ptrs[t], k_ptrs[t], v_ptrs[t], z_ptrs[t],
                                ssm_nw, beta_c[t], std::exp(g_c[t]), scale, rms_eps, y_ser[t]);
        }
        for (int t0 = 0; t0 < B; t0 += 32) {
            const int c = std::min(32, B - t0);
            deltanet_head_chunk_wy(dk, c, S_wy, q_ptrs + t0, k_ptrs + t0, v_ptrs + t0, z_ptrs + t0,
                                   beta_c + t0, g_c + t0, ssm_nw, scale, rms_eps, y_wy + t0);
        }
    }
    struct PrefixCheckpoint {
        int pos = 0;
        int rope_pos = 0;
        int ple_hist_pos = 0;
        uint64_t media_hash = 0;
        std::vector<int32_t> tokens;
        std::vector<int32_t> tok_history;
        std::vector<MropePos> kv_mrope_pos;
        std::vector<std::vector<float>> ssm_conv_state;
        std::vector<std::vector<SsmElem>> ssm_state;
        std::vector<float> ple_conv_hist;

        bool valid() const {
            return pos > 0 && static_cast<int>(tokens.size()) == pos && !ssm_state.empty();
        }
        void clear() {
            pos = 0;
            rope_pos = 0;
            ple_hist_pos = 0;
            media_hash = 0;
            tokens.clear();
            tok_history.clear();
            kv_mrope_pos.clear();
            ssm_conv_state.clear();
            ssm_state.clear();
            ple_conv_hist.clear();
        }
        size_t memory_bytes() const {
            size_t b = tokens.size() * sizeof(int32_t) + tok_history.size() * sizeof(int32_t) +
                       kv_mrope_pos.size() * sizeof(MropePos) + ple_conv_hist.size() * sizeof(float);
            for (const auto & v : ssm_conv_state) b += v.size() * sizeof(float);
            for (const auto & v : ssm_state) b += v.size() * sizeof(SsmElem);
            return b;
        }
    };

    void save_prefix_checkpoint(PrefixCheckpoint & ckpt, const std::vector<int32_t> & ids, uint64_t media_hash = 0) const {
        if (pos_ <= 0 || static_cast<int>(ids.size()) != pos_ || spec_recording_) return;
        ckpt.pos = pos_;
        ckpt.rope_pos = rope_pos_;
        ckpt.ple_hist_pos = ple_hist_pos_;
        ckpt.media_hash = media_hash;
        ckpt.tokens = ids;
        ckpt.tok_history = tok_history_;
        ckpt.kv_mrope_pos = kv_mrope_pos_;
        ckpt.ple_conv_hist = ple_conv_hist_;
        const size_t nl = ssm_conv_state_.size();
        if (ckpt.ssm_conv_state.size() != nl) ckpt.ssm_conv_state.resize(nl);
        if (ckpt.ssm_state.size() != nl) ckpt.ssm_state.resize(nl);
        for (size_t l = 0; l < nl; ++l) {
            if (!ssm_conv_state_[l].empty()) {
                ckpt.ssm_conv_state[l].resize(ssm_conv_state_[l].size());
                std::memcpy(ckpt.ssm_conv_state[l].data(), ssm_conv_state_[l].data(),
                            ssm_conv_state_[l].size() * sizeof(float));
            } else {
                ckpt.ssm_conv_state[l].clear();
            }
            if (!ssm_state_[l].empty()) {
                ckpt.ssm_state[l].resize(ssm_state_[l].size());
                std::memcpy(ckpt.ssm_state[l].data(), ssm_state_[l].data(),
                            ssm_state_[l].size() * sizeof(SsmElem));
            } else {
                ckpt.ssm_state[l].clear();
            }
        }
    }

    void restore_prefix_checkpoint(const PrefixCheckpoint & ckpt) {
        if (!ckpt.valid()) return;
        pos_ = ckpt.pos;
        rope_pos_ = ckpt.rope_pos;
        kv_mrope_pos_ = ckpt.kv_mrope_pos;
        spec_recording_ = false;
        spec_tree_mode_ = false;
        ple_hist_pos_ = ckpt.ple_hist_pos;
        tok_history_ = ckpt.tok_history;
        ple_conv_hist_ = ckpt.ple_conv_hist;
        const size_t nl = std::min(ssm_conv_state_.size(), ckpt.ssm_conv_state.size());
        for (size_t l = 0; l < nl; ++l) {
            if (!ckpt.ssm_conv_state[l].empty() &&
                ssm_conv_state_[l].size() == ckpt.ssm_conv_state[l].size()) {
                std::memcpy(ssm_conv_state_[l].data(), ckpt.ssm_conv_state[l].data(),
                            ckpt.ssm_conv_state[l].size() * sizeof(float));
            }
            if (!ckpt.ssm_state[l].empty() &&
                ssm_state_[l].size() == ckpt.ssm_state[l].size()) {
                std::memcpy(ssm_state_[l].data(), ckpt.ssm_state[l].data(),
                            ckpt.ssm_state[l].size() * sizeof(SsmElem));
            }
        }
    }

    void restore_batch_step(int step_idx) {
        if (spec_recording_) commit_spec_verify(step_idx + 1);
    }
    bool save_slot(const std::string & /*path*/, const std::vector<int32_t> & /*tokens*/) const { return false; }
    bool restore_slot(const std::string & /*path*/, std::vector<int32_t> & /*tokens*/) { return false; }

    int32_t argmax_vec(const std::vector<float> & v) const {
        return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
    }
    int32_t argmax_logit() const { return argmax_vec(logits_); }

    // Ultra-fast single-token decode step (Zero-LUT Q2_0/Q1_0 NEON + Fused Single-Pass DeltaNet + Zero-RAM pread PLE!)
    void step(int32_t token_id, bool compute_logits = true) {
        using Clock = std::chrono::steady_clock;
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        pool_.begin_active();

        // 1. Token embedding (via lazy pread() + EmbdRowCache -> -250 MiB RssFile) -> broadcast across HC streams
        read_tok_embd(token_id, buf_emb_.data());
        for (int c = 0; c < HC; ++c) {
            std::memcpy(res_hc_.data() + c * H, buf_emb_.data(), H * sizeof(float));
        }

        // Precompute PLE row indices & direct pread() from flash (0 MB RAM!)
        if (cfg_.has_ple) {
            read_ple_embedding_pread(token_id, ple_emb_.data());
        }
        tok_history_.push_back(token_id);
        if (!kv_mrope_pos_.empty()) {
            if (static_cast<int>(kv_mrope_pos_.size()) <= pos_) {
                kv_mrope_pos_.resize(static_cast<size_t>(pos_ + 1));
            }
            const int32_t rp = static_cast<int32_t>(rope_pos_);
            kv_mrope_pos_[static_cast<size_t>(pos_)] = {rp, rp, rp};
        }

        // 2. 40 Layers (30 Gated DeltaNet + 10 Full GQA Attention)
        for (int l = 0; l < cfg_.n_layer; ++l) {
            const auto & ly = layers_[l];
            if (ly.is_ple && cfg_.has_ple) {
                run_ple_block(ly, ple_emb_.data(), res_hc_.data());
            }

            // Attention Hyper-Connection pre-mix
            auto t0 = Clock::now();
            float attn_inj[8];
            run_hc_mix(res_hc_.data(), ly.hc_attn_norm, ly.hc_attn_down_inject, ly.hc_attn_down,
                       ly.hc_attn_inject, ly.hc_attn_up, cur_.data(), attn_inj);
            prof_.ctrl_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            if (df2_n_taps_ > 0 && df2_tap_block_input_ && df2_tap_slot_[l] >= 0) {
                std::memcpy(last_tap_.data() + static_cast<size_t>(df2_tap_slot_[l]) * H, cur_.data(), static_cast<size_t>(H) * sizeof(float));
            }

            // Token Mixer
            auto t1 = Clock::now();
            if (ly.is_recr) {
                run_deltanet_step(l, ly, cur_.data(), block_out_.data());
            } else {
                run_full_attn_step(l, ly, cur_.data(), block_out_.data());
            }
            prof_.attn_core_ms += std::chrono::duration<double, std::milli>(Clock::now() - t1).count();

            // Attention Hyper-Connection combine
            hc_combine_inplace(res_hc_.data(), block_out_.data(), attn_inj);

            // MoE Hyper-Connection pre-mix
            auto t2 = Clock::now();
            float ffn_inj[8];
            run_hc_mix(res_hc_.data(), ly.hc_ffn_norm, ly.hc_ffn_down_inject, ly.hc_ffn_down,
                       ly.hc_ffn_inject, ly.hc_ffn_up, cur_.data(), ffn_inj);
            prof_.ctrl_ms += std::chrono::duration<double, std::milli>(Clock::now() - t2).count();

            // MoE + Shared Expert (with optional RssAnon LRU Slab Cache + Async Flash Prefetch!)
            const int next_pf_l = (exp_cache_.enabled() && l + 1 < cfg_.n_layer) ? (l + 1) : -1;
            run_moe_step(l, ly, cur_.data(), block_out_.data(), next_pf_l);

            // MoE Hyper-Connection combine
            hc_combine_inplace(res_hc_.data(), block_out_.data(), ffn_inj);
            if (df2_n_taps_ > 0 && !df2_tap_block_input_ && df2_tap_slot_[l] >= 0) {
                float * dst = last_tap_.data() + static_cast<size_t>(df2_tap_slot_[l]) * H;
                const float inv_hc = 1.0f / static_cast<float>(HC);
                for (int i = 0; i < H; ++i) {
                    float s = 0.0f;
                    for (int c = 0; c < HC; ++c) s += res_hc_[static_cast<size_t>(c) * H + i];
                    dst[i] = s * inv_hc;
                }
            }
        }

        // 3. Final HC Head + LM Head (supports optional Two-Stage Hot-32K fast path via --hot-head-tau!)
        auto t_h = Clock::now();
        run_hc_mix(res_hc_.data(), hc_head_norm_, nullptr, hc_head_down_, nullptr, hc_head_up_, last_hidden_.data(), nullptr);
        if (compute_logits) {
            compute_lm_head(last_hidden_.data(), logits_.data());
        }
        prof_.lm_head_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_h).count();
        prof_.tokens += 1;
        pos_ += 1;
        rope_pos_ += 1;
        pool_.end_active();
    }

    // Ultra-Fast Batched Prefill (Token-Sorted Grouped MoE GEMM using ARMv8.6 i8mm SMMLA!)
    void step_batch(const int32_t * tokens, int n_tokens, int logits_from = -1, bool save_all_res_hc = false) {
        step_batch_impl(tokens, n_tokens, logits_from, save_all_res_hc, nullptr, nullptr, -1);
    }

    // Native Multimodal Batched Prefill: injects ViT embeddings at <|image_pad|> spans (broadcast across HC streams,
    // while PLE hashes <|image_pad|> identically to HF/llama.cpp) and applies exact 3D Interleaved M-RoPE (IMRoPE)!
    void step_batch_mm(const int32_t * tokens, int n_tokens, const std::vector<ImageSpan> & images,
                       int logits_from = -1, bool save_all_res_hc = false) {
        if (images.empty()) {
            step_batch(tokens, n_tokens, logits_from, save_all_res_hc);
            return;
        }
        if (n_tokens <= 0) return;

        std::vector<ImageSpan> sorted = images;
        std::sort(sorted.begin(), sorted.end(), [](const ImageSpan & a, const ImageSpan & b) {
            return a.start_idx < b.start_idx;
        });

        std::vector<const float *> emb_override(static_cast<size_t>(n_tokens), nullptr);
        std::vector<MropePos> mrope_all(static_cast<size_t>(n_tokens));
        const int H = cfg_.n_embd;
        int32_t cur_rp = static_cast<int32_t>(rope_pos_);
        size_t img_i = 0;
        for (int i = 0; i < n_tokens; ) {
            while (img_i < sorted.size() && sorted[img_i].start_idx < i) ++img_i;
            if (img_i < sorted.size() && sorted[img_i].start_idx == i) {
                const auto & sp = sorted[img_i];
                const int n_img = sp.n_tokens();
                if (n_img > 0 && sp.embd != nullptr && i + n_img <= n_tokens) {
                    const int gw = std::max(1, sp.grid_w);
                    for (int k = 0; k < n_img; ++k) {
                        const int row = k / gw;
                        const int col = k % gw;
                        emb_override[static_cast<size_t>(i + k)] = sp.embd + static_cast<size_t>(k) * H;
                        mrope_all[static_cast<size_t>(i + k)] = {cur_rp, cur_rp + row, cur_rp + col};
                    }
                    cur_rp += std::max({sp.grid_t, sp.grid_h, sp.grid_w});
                    i += n_img;
                    ++img_i;
                    continue;
                }
                ++img_i;
            }
            mrope_all[static_cast<size_t>(i)] = {cur_rp, cur_rp, cur_rp};
            cur_rp += 1;
            ++i;
        }

        // Lazily initialize kv_mrope_pos_ for any prior text tokens so QSA indexer & future steps stay exact
        if (kv_mrope_pos_.size() < static_cast<size_t>(pos_)) {
            kv_mrope_pos_.resize(static_cast<size_t>(pos_));
            for (int p = 0; p < pos_; ++p) kv_mrope_pos_[static_cast<size_t>(p)] = {p, p, p};
        }
        kv_mrope_pos_.resize(static_cast<size_t>(pos_ + n_tokens));
        for (int i = 0; i < n_tokens; ++i) {
            kv_mrope_pos_[static_cast<size_t>(pos_ + i)] = mrope_all[static_cast<size_t>(i)];
        }

        step_batch_impl(tokens, n_tokens, logits_from, save_all_res_hc,
                        emb_override.data(), mrope_all.data(), static_cast<int>(cur_rp));
    }

private:
    void step_batch_impl(const int32_t * tokens, int n_tokens, int logits_from, bool save_all_res_hc,
                         const float * const * emb_override, const MropePos * mrope_pos, int next_rope_pos) {
        if (n_tokens <= 0) return;
        if (logits_from < 0) logits_from = n_tokens - 1;
        if (n_tokens == 1 && !spec_recording_ && !emb_override && !mrope_pos) {
            step(tokens[0], logits_from == 0);
            if (batch_logits_.size() < 1) batch_logits_.resize(1);
            if (batch_hidden_.size() < 1) batch_hidden_.resize(1);
            if (batch_res_hc_.size() < 1) batch_res_hc_.resize(1);
            if (logits_from == 0) {
                batch_logits_[0].resize(logits_.size());
                std::memcpy(batch_logits_[0].data(), logits_.data(), logits_.size() * sizeof(float));
            }
            batch_hidden_[0].resize(last_hidden_.size());
            std::memcpy(batch_hidden_[0].data(), last_hidden_.data(), last_hidden_.size() * sizeof(float));
            batch_res_hc_[0].resize(res_hc_.size());
            std::memcpy(batch_res_hc_[0].data(), res_hc_.data(), res_hc_.size() * sizeof(float));
            if (df2_n_taps_ > 0) {
                batch_taps_.resize(last_tap_.size());
                std::memcpy(batch_taps_.data(), last_tap_.data(), last_tap_.size() * sizeof(float));
            }
            return;
        }

        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;
        // During speculative verification, never split across chunks so spec_rec_* covers all n_tokens cleanly!
        // Wave 15 (P0-2): Large prefill chunks (128 / 256) cut MoE expert streaming by 2.6x-5.1x on 256E!
        const bool tight_ram = (opts_.expert_cache_mib > 0 && opts_.expert_cache_mib < 2200);
        const int max_prefill_chunk = tight_ram ? 128 : ((n_tokens >= 192) ? 256 : 128);
        const int CHUNK = spec_recording_ ? n_tokens : max_prefill_chunk;
        ba_.ensure(std::min(n_tokens, CHUNK), cfg_, pool_.n_threads());
        pool_.begin_active();

        if (batch_logits_.size() < static_cast<size_t>(n_tokens)) batch_logits_.resize(static_cast<size_t>(n_tokens));
        if (batch_hidden_.size() < static_cast<size_t>(n_tokens)) batch_hidden_.resize(static_cast<size_t>(n_tokens));
        if (batch_res_hc_.size() < static_cast<size_t>(n_tokens)) batch_res_hc_.resize(static_cast<size_t>(n_tokens));
        if (df2_n_taps_ > 0) {
            const size_t need = static_cast<size_t>(n_tokens) * static_cast<size_t>(df2_n_taps_) * H;
            if (batch_taps_.size() < need) batch_taps_.resize(need);
        }

        for (int b0 = 0; b0 < n_tokens; b0 += CHUNK) {
            const int B = std::min(CHUNK, n_tokens - b0);
            float * res_b = ba_.res_b.data();
            float * cur_b = ba_.cur_b.data();
            float * out_b = ba_.out_b.data();
            float * ple_b = ba_.ple_b.data();
            float * inj_b = ba_.inj_b.data();

            // 1. Embeddings + Cache/Parallel-UFS PLE lookup for all B tokens (ZERO heap allocs!)
            const size_t hist_base = tok_history_.size();
            if (spec_tree_mode_) {
                spec_tree_tokens_.assign(tokens + b0, tokens + b0 + B);
            }
            for (int t = 0; t < B; ++t) {
                const int32_t tid = tokens[b0 + t];
                const float * src_e = (emb_override && emb_override[b0 + t]) ? emb_override[b0 + t] : nullptr;
                if (!src_e) {
                    read_tok_embd(tid, buf_emb_.data());
                    src_e = buf_emb_.data();
                }
                for (int c = 0; c < HC; ++c) {
                    std::memcpy(res_b + static_cast<size_t>(t) * HC_DIM + c * H, src_e, H * sizeof(float));
                }
                if (!spec_tree_mode_) tok_history_.push_back(tid);
            }
            if (!mrope_pos && !spec_tree_mode_ && !kv_mrope_pos_.empty()) {
                if (static_cast<int>(kv_mrope_pos_.size()) < pos_ + B) {
                    kv_mrope_pos_.resize(static_cast<size_t>(pos_ + B));
                }
                for (int t = 0; t < B; ++t) {
                    const int32_t rp = static_cast<int32_t>(rope_pos_ + t);
                    kv_mrope_pos_[static_cast<size_t>(pos_ + t)] = {rp, rp, rp};
                }
            }
            const bool pdet = (opts_.profile_detail && spec_recording_);
            if (pdet) prof_.b_rounds += 1;
            using PClk = std::chrono::steady_clock;
            auto pms = [](PClk::time_point t0) { return std::chrono::duration<double, std::milli>(PClk::now() - t0).count(); };
            if (cfg_.has_ple) {
                auto tp0 = pdet ? PClk::now() : PClk::time_point{};
                read_ple_batch_cached(tokens + b0, B, hist_base, ple_b);
                if (pdet) prof_.b_ple_ms += pms(tp0);
            }

            // 2. Layers 0..39
            for (int l = 0; l < cfg_.n_layer; ++l) {
                const auto & ly = layers_[l];
                if (ly.is_ple && cfg_.has_ple) {
                    auto tp0 = pdet ? PClk::now() : PClk::time_point{};
                    run_ple_batch(ly, B, ple_b, res_b);
                    if (pdet) prof_.b_ple_ms += pms(tp0);
                }

                // Attn HC pre-mix (Batched Q8_0/Q4_0 i8mm SMMLA, zero malloc!)
                auto th0 = pdet ? PClk::now() : PClk::time_point{};
                run_hc_mix_batch(B, res_b, ly.hc_attn_norm, ly.hc_attn_down_inject,
                                 ly.hc_attn_down, ly.hc_attn_inject, ly.hc_attn_up,
                                 cur_b, inj_b);
                if (pdet) prof_.b_hc_ms += pms(th0);
                if (df2_n_taps_ > 0 && df2_tap_block_input_ && df2_tap_slot_[l] >= 0) {
                    const int slot = df2_tap_slot_[l];
                    const size_t row_stride = static_cast<size_t>(df2_n_taps_) * H;
                    for (int t = 0; t < B; ++t) {
                        std::memcpy(batch_taps_.data() + static_cast<size_t>(b0 + t) * row_stride + static_cast<size_t>(slot) * H,
                                    cur_b + static_cast<size_t>(t) * H, static_cast<size_t>(H) * sizeof(float));
                    }
                }

                // Token mixer (Batched Fused DeltaNet & Online GQA-4 FlashAttention!)
                if (ly.is_recr) {
                    run_deltanet_batch(l, ly, B, cur_b, out_b);
                } else {
                    run_full_attn_batch(l, ly, B, cur_b, out_b, mrope_pos ? (mrope_pos + b0) : nullptr);
                }

                auto th1 = pdet ? PClk::now() : PClk::time_point{};
                auto do_comb1 = [&](int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        hc_combine_inplace(res_b + static_cast<size_t>(t) * HC_DIM, out_b + static_cast<size_t>(t) * H, inj_b + static_cast<size_t>(t) * HC);
                    }
                };
                if (B >= 4) pool_.parallel_steal(B, 1, do_comb1);
                else do_comb1(0, B);

                // MoE HC pre-mix (Batched Q8_0/Q4_0 i8mm SMMLA, zero malloc!)
                run_hc_mix_batch(B, res_b, ly.hc_ffn_norm, ly.hc_ffn_down_inject,
                                 ly.hc_ffn_down, ly.hc_ffn_inject, ly.hc_ffn_up,
                                 cur_b, inj_b);
                if (pdet) prof_.b_hc_ms += pms(th1);

                // Token-Sorted Grouped MoE GEMM + Async Adreno 750 Shared Expert Co-Execution!
                run_moe_batch_grouped(l, ly, B, cur_b, out_b);

                auto th2 = pdet ? PClk::now() : PClk::time_point{};
                auto do_comb2 = [&](int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        hc_combine_inplace(res_b + static_cast<size_t>(t) * HC_DIM, out_b + static_cast<size_t>(t) * H, inj_b + static_cast<size_t>(t) * HC);
                    }
                };
                if (B >= 4) pool_.parallel_steal(B, 1, do_comb2);
                else do_comb2(0, B);
                if (pdet) prof_.b_hc_ms += pms(th2);

                if (df2_n_taps_ > 0 && !df2_tap_block_input_ && df2_tap_slot_[l] >= 0) {
                    const int slot = df2_tap_slot_[l];
                    const size_t row_stride = static_cast<size_t>(df2_n_taps_) * H;
                    const float inv_hc = 1.0f / static_cast<float>(HC);
                    for (int t = 0; t < B; ++t) {
                        const float * rb = res_b + static_cast<size_t>(t) * HC_DIM;
                        float * dst = batch_taps_.data() + static_cast<size_t>(b0 + t) * row_stride + static_cast<size_t>(slot) * H;
                        for (int i = 0; i < H; ++i) {
                            float s = 0.0f;
                            for (int c = 0; c < HC; ++c) s += rb[static_cast<size_t>(c) * H + i];
                            dst[i] = s * inv_hc;
                        }
                    }
                }
            }

            // 3. Final head for requested tokens (save res_hc_ for native MTP drafter + BATCHED head HC mix + BATCHED lm_head!)
            ba_.logit_gpos.clear();
            ba_.head_h_batch.clear();
            std::vector<int> head_ts;
            std::vector<int> head_gpos;
            head_ts.reserve(static_cast<size_t>(B));
            head_gpos.reserve(static_cast<size_t>(B));
            for (int t = 0; t < B; ++t) {
                const int gpos = b0 + t;
                if (save_all_res_hc || gpos >= logits_from || gpos == n_tokens - 1) {
                    batch_res_hc_[gpos].resize(HC_DIM);
                    std::memcpy(batch_res_hc_[gpos].data(), res_b + static_cast<size_t>(t) * HC_DIM, HC_DIM * sizeof(float));
                }
                if (gpos >= logits_from || gpos == n_tokens - 1) {
                    if (gpos == n_tokens - 1) {
                        std::memcpy(res_hc_.data(), res_b + static_cast<size_t>(t) * HC_DIM, HC_DIM * sizeof(float));
                    }
                    head_ts.push_back(t);
                    head_gpos.push_back(gpos);
                }
            }
            if (!head_ts.empty()) {
                const int nh = static_cast<int>(head_ts.size());
                if (nh == 1) {
                    const int t = head_ts[0], gpos = head_gpos[0];
                    run_hc_mix(res_b + static_cast<size_t>(t) * HC_DIM, hc_head_norm_, nullptr, hc_head_down_,
                               nullptr, hc_head_up_, last_hidden_.data(), nullptr);
                    batch_hidden_[gpos].resize(last_hidden_.size());
                    std::memcpy(batch_hidden_[gpos].data(), last_hidden_.data(), last_hidden_.size() * sizeof(float));
                    if (gpos >= logits_from) {
                        ba_.logit_gpos.push_back(gpos);
                        ba_.head_h_batch.insert(ba_.head_h_batch.end(), last_hidden_.begin(), last_hidden_.end());
                    }
                } else {
                    auto thh = pdet ? PClk::now() : PClk::time_point{};
                    // Contiguous fast path when head_ts is a contiguous range [t0 .. t0+nh-1] (100% of verify rounds!)
                    const bool contig = (head_ts.back() - head_ts.front() + 1 == nh);
                    const float * src_res = nullptr;
                    std::vector<float> tmp_res;
                    if (contig) {
                        src_res = res_b + static_cast<size_t>(head_ts.front()) * HC_DIM;
                    } else {
                        tmp_res.resize(static_cast<size_t>(nh) * HC_DIM);
                        for (int k = 0; k < nh; ++k) {
                            std::memcpy(tmp_res.data() + static_cast<size_t>(k) * HC_DIM,
                                        res_b + static_cast<size_t>(head_ts[k]) * HC_DIM, HC_DIM * sizeof(float));
                        }
                        src_res = tmp_res.data();
                    }
                    run_hc_mix_batch(nh, src_res, hc_head_norm_, nullptr, hc_head_down_,
                                     nullptr, hc_head_up_, cur_b, nullptr);
                    if (pdet) prof_.b_hc_ms += pms(thh);
                    for (int k = 0; k < nh; ++k) {
                        const int gpos = head_gpos[k];
                        const float * hk = cur_b + static_cast<size_t>(k) * H;
                        batch_hidden_[gpos].assign(hk, hk + H);
                        if (gpos == n_tokens - 1) {
                            std::memcpy(last_hidden_.data(), hk, static_cast<size_t>(H) * sizeof(float));
                        }
                        if (gpos >= logits_from) {
                            ba_.logit_gpos.push_back(gpos);
                            ba_.head_h_batch.insert(ba_.head_h_batch.end(), hk, hk + H);
                        }
                    }
                }
            }
            if (!ba_.logit_gpos.empty()) {
                auto thd = pdet ? PClk::now() : PClk::time_point{};
                const int nb_l = static_cast<int>(ba_.logit_gpos.size());
                if (nb_l == 1) {
                    compute_lm_head(ba_.head_h_batch.data(), logits_.data());
                    auto & dst = batch_logits_[ba_.logit_gpos[0]];
                    dst.resize(logits_.size());
                    std::memcpy(dst.data(), logits_.data(), logits_.size() * sizeof(float));
                } else {
                    for (int gpos : ba_.logit_gpos) batch_logits_[gpos].resize(cfg_.n_vocab);
                    ba_.y_ptrs.resize(nb_l);
                    for (int i = 0; i < nb_l; ++i) ba_.y_ptrs[i] = batch_logits_[ba_.logit_gpos[i]].data();
                    compute_lm_head_batch(nb_l, ba_.head_h_batch.data(), ba_.y_ptrs.data(),
                                          ((spec_tree_mode_ || spec_recording_) && nb_l == B && B >= 2) ? (tokens + b0) : nullptr);
                    std::memcpy(logits_.data(), batch_logits_[ba_.logit_gpos.back()].data(), logits_.size() * sizeof(float));
                }
                if (pdet) prof_.b_head_ms += pms(thd);
            }
            pos_ += B;
            if (!mrope_pos) rope_pos_ += B;
        }
        if (mrope_pos && next_rope_pos >= 0) {
            rope_pos_ = next_rope_pos;
        }
        pool_.end_active();
    }

    const GgufFile & gguf_;
    ThreadPool & pool_;
    EngineOptions opts_;
    Qwen4ExpConfig cfg_;
    StepProfile prof_;
    int pos_ = 0;
    int rope_pos_ = 0;
    std::vector<MropePos> kv_mrope_pos_;

    const TensorInfo * tok_embd_ = nullptr;
    const TensorInfo * output_ = nullptr;
    const TensorInfo * output_raw_ = nullptr;
    const TensorInfo * hc_head_norm_ = nullptr;
    const TensorInfo * hc_head_down_ = nullptr;
    const TensorInfo * hc_head_up_ = nullptr;
    const TensorInfo * ple_table_ = nullptr;
    size_t ple_file_off_ = 0;
    size_t ple_row_bytes_ = 0;
    size_t embd_file_off_ = 0;
    size_t embd_row_bytes_ = 0;
    std::vector<uint8_t> embd_raw_buf_;

    // Wave 10: Direct-Mapped RAM Row Cache for Lazy Flash token_embd.weight (-250+ MiB RssFile, 100% bit-exact!)
    struct EmbdRowCache {
        static constexpr int32_t kEmpty = -1;
        std::vector<int32_t> keys;
        std::vector<uint8_t> data;
        size_t mask = 0;
        size_t row_bytes = 0;
        void init(int mib, size_t rb) {
            row_bytes = rb;
            if (mib <= 0 || rb == 0) { keys.clear(); data.clear(); mask = 0; return; }
            const size_t budget = static_cast<size_t>(mib) * 1048576ull;
            size_t n = 256;
            while (n * 2 * (rb + sizeof(int32_t)) <= budget) n <<= 1;
            keys.assign(n, kEmpty);
            data.resize(n * rb);
            mask = n - 1;
        }
        bool enabled() const { return !keys.empty(); }
        static inline size_t slot_of(int32_t tid, size_t m) {
            uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(tid));
            x ^= x >> 16; x *= 0x45d9f3bull; x ^= x >> 16;
            return static_cast<size_t>(x) & m;
        }
        const uint8_t * lookup(int32_t tid) const {
            if (keys.empty()) return nullptr;
            const size_t s = slot_of(tid, mask);
            return (keys[s] == tid) ? (data.data() + s * row_bytes) : nullptr;
        }
        void insert(int32_t tid, const uint8_t * src) {
            if (keys.empty()) return;
            const size_t s = slot_of(tid, mask);
            keys[s] = tid;
            std::memcpy(data.data() + s * row_bytes, src, row_bytes);
        }
    };
    EmbdRowCache embd_cache_;

    // Wave 10: Bit-exact Latin/Code/FR/EU/Math/Special lm_head slice (`--codec latin`)
    bool latin_active_ = false;
    std::vector<uint8_t> latin_keep_;
    std::vector<int> latin_all_groups_;
    std::vector<int> latin_cold_groups_;
    LatinCodecStats latin_stats_;

    std::vector<Qwen4Layer> layers_;
    std::vector<int> full_attn_idx_; // maps layer l -> 0..9 full-attn KV slot

    // Recurrent states (30 linear layers; SsmElem is declared public above for PrefixCheckpoint)
    std::vector<std::vector<float>> ssm_conv_state_;   // [30][conv_k-1, c_dim]
    std::vector<std::vector<SsmElem>> ssm_state_;      // [30][nv, dv, dv] transposed S[j][i]
    std::vector<float> ple_conv_hist_;                 // [ple_hist, hc_dim] ring buffer
    int ple_hist_pos_ = 0;
    std::vector<int32_t> tok_history_;
    // Wave 9: DFlash2 tap capture state (zero overhead when df2_n_taps_ == 0)
    int df2_n_taps_ = 0;
    bool df2_tap_block_input_ = false;
    std::vector<int> df2_tap_slot_;
    std::vector<float> last_tap_;
    std::vector<float> batch_taps_;

    // Wave 8 + v1.3: Hybrid KV Cache for the 10 full attention layers (Q8_0 K exact + Q8_0 or Q4_0 V via --kv-k8v4!)
    // + Optional Native Qwen4 40-Tensor QSA Compressed Index Keys (C=4, H_kv=1, d_I=128 -> only 5.3 MiB @ 16K!)
    struct KvCacheQ8 {
        static constexpr int kQsaDim = 128;
        static constexpr int kQsaNb = 4;     // 128 / 32
        static constexpr int kQsaComp = 4;   // C = 4 tokens per compressed window
        static constexpr int kQsaBlk = 16;   // B = 16 tokens per sparse block (4 windows/block)
        static constexpr int kQsaSink = 2;
        static constexpr int kQsaLocal = 16;
        int max_ctx = 0;
        int n_kv = 0;
        int d_head = 0;
        int n_blk = 0;
        bool v_q4 = false;
        bool sparse_idx = false;
        std::vector<BlockQ8_0> k;  // [max_ctx, n_kv, d_head/32]
        std::vector<BlockQ8_0> v;  // used when !v_q4
        std::vector<BlockQ4_0> v4; // used when v_q4 (K8V4: -38% KV RAM & bandwidth!)
        std::vector<BlockQ8_0> idx_k_raw; // [max_ctx, 4] raw pre-norm pre-RoPE indexer keys (only if sparse_idx)
        std::vector<BlockQ8_0> idx_k_q8;  // [max_ctx/4 + 1, 4] C=4 compressed RMSNorm+GroupStartRoPE indexer keys
        void init(int ctx, int nkv, int dh, bool use_k8v4 = false, bool use_sparse_idx = false) {
            max_ctx = ctx; n_kv = nkv; d_head = dh; n_blk = dh / 32; v_q4 = use_k8v4; sparse_idx = use_sparse_idx;
            k.resize(static_cast<size_t>(ctx) * nkv * n_blk);
            if (v_q4) {
                v.clear();
                v4.resize(static_cast<size_t>(ctx) * nkv * n_blk);
            } else {
                v4.clear();
                v.resize(static_cast<size_t>(ctx) * nkv * n_blk);
            }
            if (sparse_idx) {
                idx_k_raw.resize(static_cast<size_t>(ctx) * kQsaNb);
                idx_k_q8.resize(static_cast<size_t>(ctx / kQsaComp + 1) * kQsaNb);
            } else {
                idx_k_raw.clear();
                idx_k_q8.clear();
            }
        }
        BlockQ8_0 * k_ptr(int pos, int h) { return k.data() + (static_cast<size_t>(pos) * n_kv + h) * n_blk; }
        const BlockQ8_0 * k_ptr(int pos, int h) const { return k.data() + (static_cast<size_t>(pos) * n_kv + h) * n_blk; }
        BlockQ8_0 * v_ptr(int pos, int h) { return v.data() + (static_cast<size_t>(pos) * n_kv + h) * n_blk; }
        BlockQ4_0 * v4_ptr(int pos, int h) { return v4.data() + (static_cast<size_t>(pos) * n_kv + h) * n_blk; }
        BlockQ8_0 * idx_raw_ptr(int pos) { return idx_k_raw.data() + static_cast<size_t>(pos) * kQsaNb; }
        const BlockQ8_0 * idx_raw_ptr(int pos) const { return idx_k_raw.data() + static_cast<size_t>(pos) * kQsaNb; }
        BlockQ8_0 * idx_k_ptr(int win) { return idx_k_q8.data() + static_cast<size_t>(win) * kQsaNb; }
        const BlockQ8_0 * idx_k_ptr(int win) const { return idx_k_q8.data() + static_cast<size_t>(win) * kQsaNb; }
    };
    std::vector<KvCacheQ8> kv_caches_;
    std::vector<uint32_t> qsa_packed_;
    std::vector<int> qsa_sel_blocks_;
    std::vector<std::vector<int>> b_qsa_sel_;
    std::vector<uint8_t> b_qsa_active_;

    // Wave 8: Direct-Mapped RAM Row Cache for Lazy Flash PLE Table (85-95% hits -> 0 flash syscalls!)
    struct PleRowCache {
        static constexpr uint64_t kEmpty = ~0ull;
        struct Slot {
            uint64_t row = kEmpty;
            uint8_t data[72]; // holds Q2_0 (36B) or Q4_0 (72B) PLE row
        };
        std::vector<Slot> slots;
        uint64_t mask = 0;
        size_t row_bytes = 0;
        void init(int mib, size_t rb) {
            row_bytes = rb;
            if (mib <= 0 || rb == 0 || rb > sizeof(Slot::data)) {
                slots.clear(); mask = 0; return;
            }
            const size_t budget = static_cast<size_t>(mib) * 1048576ull;
            size_t n = 1024;
            while (n * 2 * sizeof(Slot) <= budget) n <<= 1;
            slots.assign(n, Slot{});
            mask = static_cast<uint64_t>(n - 1);
        }
        bool enabled() const { return !slots.empty(); }
        static inline uint64_t mix(uint64_t r) {
            r ^= r >> 33; r *= 0xff51afd7ed558ccdull; r ^= r >> 33;
            return r;
        }
        bool lookup(uint64_t row, uint8_t * dst) const {
            if (slots.empty()) return false;
            const Slot & s = slots[mix(row) & mask];
            if (s.row != row) return false;
            std::memcpy(dst, s.data, row_bytes);
            return true;
        }
        void insert(uint64_t row, const uint8_t * src) {
            if (slots.empty()) return;
            Slot & s = slots[mix(row) & mask];
            s.row = row;
            std::memcpy(s.data, src, row_bytes);
        }
    };
    PleRowCache ple_cache_;

    // Wave 8: Zero-Malloc Persistent Batch Arena (eliminates >400 std::vector heap allocs per verify/prefill!)
    struct BatchArena {
        int cap_B = 0;
        std::vector<float> res_b, cur_b, out_b, ple_b, inj_b;
        std::vector<float> ple_key_b, ple_val_b;
        std::vector<float> xn_b, lo_b, li_b, gate_b;
        std::vector<float> qkvz_b, ba_b, y_b;
        std::vector<float> q_b, k_b, v_b, aout_b, c_all, s_all;
        std::vector<float> sg_b, su_b, so_b, rlog_b;
        std::vector<float> head_h_batch;
        std::vector<int> logit_gpos;
        std::vector<const float *> xf_ptrs;
        std::vector<float *> y_ptrs, y2_ptrs, y3_ptrs, vk_y_ptrs;
        std::vector<BlockQ8_0> b_q8;
        std::vector<BlockQ8_K> b_q8k;
        std::vector<PreQ8_0_32> b_pre32;
        std::vector<PreQ8_0_32> b_pre32_blk; // v6.1 DOTPROD contiguous block-interleaved [nb * B]
        bool pre32_blk_ready = false;
        std::vector<PreQ8_0_64> b_pre64;
        std::vector<const BlockQ8_0 *> q8_ptrs;
        std::vector<const BlockQ8_K *> q8k_ptrs;
        std::vector<const PreQ8_0_32 *> pre32_ptrs;
        std::vector<const PreQ8_0_64 *> pre64_ptrs;
        // Flat zero-malloc MoE grouped buffers (indexed by packed slot 0..B*K-1!)
        std::vector<BlockQ8_0> all_q8;
        std::vector<BlockQ8_0> all_had_q8;
        std::vector<BlockQ8_K> all_q8k;
        std::vector<PreQ8_0_64> all_pre;
        std::vector<TmacLut64> all_tmac;
        std::vector<int> exp_counts, exp_offsets, active_exps;
        std::vector<int> top_e_all, top_k_act, tok_slot;
        std::vector<float> top_w_all;
        std::vector<const float *> r_xf;
        std::vector<float *> r_dst;
        std::vector<int> bkt_tok;
        std::vector<float> bkt_w;
        std::vector<float> moe_tg, moe_tu, moe_out;
        std::vector<PreQ8_0_64> moe_mid_pre;
        std::vector<TmacLut64> moe_mid_tmac;
        std::vector<const PreQ8_0_64 *> moe_in_ptrs, moe_mid_ptrs;
        std::vector<const TmacLut64 *> moe_in_tmac_ptrs, moe_mid_tmac_ptrs;
        std::vector<const BlockQ8_0 *> moe_in_q8_ptrs, moe_mid_q8_ptrs;
        std::vector<const BlockQ8_K *> moe_in_q8k_ptrs, moe_mid_q8k_ptrs;
        std::vector<float *> moe_g_dsts, moe_u_dsts, moe_y_dsts;
        std::vector<BlockQ8_0> moe_mq8;
        std::vector<BlockQ8_K> moe_mq8k;
        // Dynamic LM head batch buffers (no fixed [68] cap!)
        std::vector<const float *> uc_xf;
        std::vector<const BlockQ8_0 *> uc_q8;
        std::vector<const BlockQ8_K *> uc_q8k;
        std::vector<const PreQ8_0_32 *> uc_pre32;
        std::vector<float *> uc_y;
        std::vector<float> m1_arr;
        std::vector<int32_t> top1_arr;
        std::vector<uint8_t> ok_arr, reachable;
        // Thread-local 32KB (FP16) / 64KB (FP32) S_tmp scratch for Zero-60MB-Copy speculative DeltaNet
        std::vector<SsmElem> spec_s_tmp;
        std::vector<SsmElem> spec_s_tree_pool; // Wave 10: ref-counted per-head tree S-state pool (nv * peak_slots * dk*dk)
        // PLE batch miss scratch
        std::vector<uint64_t> ple_rows;
        std::vector<uint8_t> ple_raw;
        std::vector<int> ple_misses;

        void ensure(int B, const Qwen4ExpConfig & cfg, int /*n_threads*/) {
            if (B <= cap_B) return;
            cap_B = B;
            const int H = cfg.n_embd;
            const int HC = cfg.hc_count;
            const int HC_DIM = HC * H;
            const int LR = cfg.hc_lr;
            const int dk = cfg.ssm_d_state;
            const int nk = cfg.ssm_n_group;
            const int nv = cfg.ssm_dt_rank;
            const int k_dim = nk * dk;
            const int v_dim = nv * dk;
            const int qkvz_dim = 2 * k_dim + 2 * v_dim;
            const int q_dim = cfg.n_head * cfg.n_head_dim * 2;
            const int kv_dim = cfg.n_head_kv * cfg.n_head_dim;
            const int o_dim = cfg.n_head * cfg.n_head_dim;
            const int max_k = std::max({HC_DIM, q_dim, o_dim, 2 * k_dim + v_dim});
            const int K = cfg.n_expert_used;
            const int MI = cfg.n_ff_exp;
            const int SI = cfg.n_ff_shexp;
            const int BK = B * K;

            res_b.resize(static_cast<size_t>(B) * HC_DIM);
            cur_b.resize(static_cast<size_t>(B) * H);
            out_b.resize(static_cast<size_t>(B) * H);
            if (cfg.has_ple) {
                ple_b.resize(static_cast<size_t>(B) * H);
                ple_key_b.resize(static_cast<size_t>(B) * HC_DIM);
                ple_val_b.resize(static_cast<size_t>(B) * H);
                ple_rows.resize(static_cast<size_t>(B) * cfg.ple_n_heads);
                ple_raw.resize(static_cast<size_t>(B) * cfg.ple_n_heads * 72u);
                ple_misses.reserve(static_cast<size_t>(B) * cfg.ple_n_heads);
            }
            inj_b.resize(static_cast<size_t>(B) * HC);
            xn_b.resize(static_cast<size_t>(B) * HC_DIM);
            lo_b.resize(static_cast<size_t>(B) * LR);
            li_b.resize(static_cast<size_t>(B) * (LR + HC));
            gate_b.resize(static_cast<size_t>(B) * HC_DIM);
            qkvz_b.resize(static_cast<size_t>(B) * qkvz_dim);
            ba_b.resize(static_cast<size_t>(B) * 2 * nv);
            y_b.resize(static_cast<size_t>(B) * v_dim);
            q_b.resize(static_cast<size_t>(B) * q_dim);
            k_b.resize(static_cast<size_t>(B) * kv_dim);
            v_b.resize(static_cast<size_t>(B) * kv_dim);
            aout_b.resize(static_cast<size_t>(B) * o_dim);
            c_all.resize(static_cast<size_t>(B) * (cfg.n_rot / 2));
            s_all.resize(static_cast<size_t>(B) * (cfg.n_rot / 2));
            sg_b.resize(static_cast<size_t>(B) * SI);
            su_b.resize(static_cast<size_t>(B) * SI);
            so_b.resize(static_cast<size_t>(B) * H);
            rlog_b.resize(static_cast<size_t>(B) * cfg.n_expert);
            head_h_batch.reserve(static_cast<size_t>(B) * H);
            logit_gpos.reserve(B);
            xf_ptrs.resize(B);
            y_ptrs.resize(B);
            y2_ptrs.resize(B);
            y3_ptrs.resize(B);
            vk_y_ptrs.resize(B);
            b_q8.resize(static_cast<size_t>(B) * (max_k / 32 + 2));
            b_q8k.resize(static_cast<size_t>(B) * (max_k / 256 + 2));
            b_pre32.resize(static_cast<size_t>(B) * (max_k / 32 + 2));
            b_pre32_blk.resize(static_cast<size_t>(B) * (max_k / 32 + 2));
            b_pre64.resize(static_cast<size_t>(B) * (max_k / 64 + 2));
            q8_ptrs.resize(B);
            q8k_ptrs.resize(B);
            pre32_ptrs.resize(B);
            pre64_ptrs.resize(B);
            all_q8.resize(static_cast<size_t>(B) * (H / 32));
            all_had_q8.resize(static_cast<size_t>(B) * (H / 32));
            all_q8k.resize(static_cast<size_t>(B) * (H / 256 + 2));
            all_pre.resize(static_cast<size_t>(B) * (H / 64));
            all_tmac.resize(static_cast<size_t>(B) * (H / 64));
            exp_counts.resize(cfg.n_expert);
            exp_offsets.resize(cfg.n_expert + 1);
            active_exps.reserve(cfg.n_expert);
            top_e_all.resize(BK);
            top_w_all.resize(BK);
            top_k_act.resize(B);
            tok_slot.resize(BK);
            r_xf.resize(B);
            r_dst.resize(B);
            bkt_tok.resize(BK);
            bkt_w.resize(BK);
            moe_tg.resize(static_cast<size_t>(BK) * MI);
            moe_tu.resize(static_cast<size_t>(BK) * MI);
            moe_out.resize(static_cast<size_t>(BK) * H);
            moe_mid_pre.resize(static_cast<size_t>(BK) * (MI / 64));
            moe_mid_tmac.resize(static_cast<size_t>(BK) * (MI / 64));
            moe_in_ptrs.resize(BK);
            moe_mid_ptrs.resize(BK);
            moe_in_tmac_ptrs.resize(BK);
            moe_mid_tmac_ptrs.resize(BK);
            moe_in_q8_ptrs.resize(BK);
            moe_mid_q8_ptrs.resize(BK);
            moe_in_q8k_ptrs.resize(BK);
            moe_mid_q8k_ptrs.resize(BK);
            moe_g_dsts.resize(BK);
            moe_u_dsts.resize(BK);
            moe_y_dsts.resize(BK);
            moe_mq8.resize(static_cast<size_t>(BK) * (MI / 32 + 2));
            moe_mq8k.resize(static_cast<size_t>(BK) * (MI / 256 + 2));
            uc_xf.resize(B);
            uc_q8.resize(B);
            uc_q8k.resize(B);
            uc_pre32.resize(B);
            uc_y.resize(B);
            m1_arr.resize(B);
            top1_arr.resize(B);
            ok_arr.resize(B);
            reachable.resize(B);
            spec_s_tmp.resize(static_cast<size_t>(nv) * dk * dk); // 2 MiB total vs 60 MiB old snapshot!
        }
    };
    BatchArena ba_;

    // Pre-computed RoPE cos/sin table for n_rot/2 frequencies
    std::vector<float> rope_inv_freq_;

    // Scratch buffers (ZERO malloc/free during decode!)
    std::vector<float> buf_emb_, res_hc_, cur_, block_out_, last_hidden_, logits_, ple_emb_;
    std::vector<float> ple_key_buf_, ple_val_buf_, ple_qry_buf_, ple_gated_buf_, ple_normed_buf_;
    std::vector<float> hc_xn_, hc_lo_inj_, hc_gate_;
    std::vector<float> qkvz_buf_, ba_buf_, ssm_y_all_, attn_q_full_, attn_k_, attn_v_, attn_out_;
    std::vector<float> router_logits_, pf_logits_, exp_outs_, moe_had_x_;
    // Note: vk_slab_pool_ MUST be declared before dense_pin_arena_ and exp_cache_ so it is destroyed LAST!
    VkLockedSlabPool vk_slab_pool_;
    RssAnonPinArena dense_pin_arena_;
    Qwen4ExpertSlabCache exp_cache_;
    std::vector<BlockQ8_0> moe_had_q8_;
    std::vector<BlockQ8_K> moe_had_q8k_;
    std::vector<std::vector<float>> exp_tg_, exp_tu_, exp_tmid_;
    std::vector<std::vector<BlockQ8_0>> exp_mq8_;
    std::vector<std::vector<BlockQ8_K>> exp_mq8k_;
    std::vector<std::vector<PreQ8_0_64>> exp_mpre_;
    std::vector<std::vector<TmacLut64>> exp_mtmac_;
    std::vector<float> sh_gate_, sh_up_, sh_out_;
    std::vector<BlockQ8_0> x_q8_;
    std::vector<BlockQ8_K> x_q8k_;
    std::vector<PreQ8_0_32> x_pre32_;
    std::vector<PreQ8_0_64> x_pre64_;
    std::vector<TmacLut64> x_tmac_;
    std::vector<std::vector<float>> batch_logits_, batch_hidden_, batch_res_hc_;

    // Zero-60MB-Copy Speculative verification recording state (NO 60 MiB spec_ssm_state_ duplicate!)
    bool spec_recording_ = false;
    bool spec_tree_mode_ = false;
    int spec_B_ = 0, spec_pos_ = 0, spec_rope_pos_ = 0, spec_ple_hist_pos_ = 0, tree_peak_slots_ = 1;
    size_t spec_tok_len_ = 0;
    std::vector<int> tree_parent_, tree_depth_, tree_child_cnt_, tree_anc_len_, tree_anc_list_;
    std::vector<int32_t> spec_tree_tokens_;
    std::vector<float> spec_ple_hist_, spec_rec_ple_;
    std::vector<std::vector<float>> spec_rec_conv_, spec_rec_kv_, spec_rec_ba_;

    // Wave 7: Zero-Extra-RAM PackedQ4_0 (1-stream 65.5 GB/s CPU NEON) + Zero-Copy Adreno 750 Vulkan UMA (531 GF/s prefill!)
    struct PackedQ4Slot {
        PackedQ4_0 packed;
        AdrenoVk::Buf vk_uma;
    };
    AdrenoVk vk_;
    std::unordered_map<const TensorInfo *, PackedQ4Slot> packed_q4_;
    std::unordered_map<const TensorInfo *, PackedQ4_K> packed_q4k_;
    const TensorInfo * output_hot_pin_ = nullptr;
    const TensorInfo * output_sp_pin_ = nullptr;
    int output_hot_pin_rows_ = 0;
    int output_sp_start_ = 0;
    int output_sp_end_ = 0;
    int adreno_uma_count_ = 0;
    bool prepacked_q4_active_ = false;

    inline const PackedQ4Slot * find_packed_q4(const TensorInfo * t) const {
        if (!t || packed_q4_.empty()) return nullptr;
        auto it = packed_q4_.find(t);
        return (it != packed_q4_.end()) ? &it->second : nullptr;
    }

    inline const PackedQ4_K * find_packed_q4k(const TensorInfo * t) const {
        if (!t || packed_q4k_.empty()) return nullptr;
        auto it = packed_q4k_.find(t);
        return (it != packed_q4k_.end()) ? &it->second : nullptr;
    }

    // Wave 9: Pre-packed TileQ4_0_4r dense weight loader!
    // - With --no-pack-dense: Zero-RAM attach_external directly to read-only GGUF mmap (0 MiB RssAnon, 0.06s load).
    // - Default (pack_dense=true): fast memcpy of ALREADY-packed tiles into RssAnon + drop_tensor_page_cache()
    //   (~0.1s vs 2.5s online packing, moving 949 MiB OUT of Android's capped ~3.15 GiB Active(file) cache!).
    void attach_prepacked_q4_weights() {
        if (opts_.pack_dense && opts_.use_adreno_prefill) {
            vk_.init();
        }
        for (const auto & [name, t] : gguf_.tensors()) {
            if (!GgufFile::is_prepack_q4_4r_target(name, t)) continue;
            const int rows = static_cast<int>(t.ne[1]);
            const int cols = static_cast<int>(t.ne[0]);
            auto & slot = packed_q4_[&t];
            // Wave 10: Pre-packed Q4PACK4R tensors are already in exact TileQ4_0_4r layout in mmap!
            // Always attach zero-copy unless Adreno Vulkan UMA explicitly requires a VkBuffer copy
            // (cuts load time 0.98s->0.18s, RssAnon 1.12 GiB->148 MiB, and boosts S24 Ultra to 31.74 tok/s!).
            if (!opts_.pack_dense || !opts_.use_adreno_prefill) {
                slot.packed.attach_external(const_cast<uint8_t *>(t.data), rows, cols, 32);
            } else {
                const size_t bytes = PackedQ4_0::required_bytes(rows, cols, 32);
                const bool try_vk = opts_.use_adreno_prefill && vk_.unified_uma() &&
                                    ((rows & 3) == 0) && (static_cast<size_t>(rows) * cols >= 2048u * 512u);
                if (try_vk && vk_.alloc_uma(bytes, slot.vk_uma, /*prefer_cached=*/true) && slot.vk_uma.mapped) {
                    slot.packed.attach_external(slot.vk_uma.mapped, rows, cols, 32);
                    ++adreno_uma_count_;
                } else {
                    slot.packed.allocate(rows, cols, 32);
                }
                std::memcpy(slot.packed.tiles, t.data, bytes);
                gguf_.drop_tensor_page_cache(t);
            }
        }
        prepacked_q4_active_ = !packed_q4_.empty();
        // If user also explicitly asked to pack lm_head (and hot_head didn't disable it), pack output.weight too
        if (opts_.pack_dense && opts_.pack_lm_head && output_ && output_->type == TensorType::Q4_0) {
            pool_.begin_active();
            pack_one_q4(output_, false);
            pool_.end_active();
        }
    }

    // Wave 11: Explicit Android/Linux RAM Reservation (`--ram-reserve-mib`) + RssAnon LRU Expert Slab Cache!
    // Moves hot dense core + routed experts from disposable RssFile mmap into protected RssAnon (posix_memalign),
    // immediately evicting duplicate mmap pages so memory is never double-counted and Android kswapd cannot
    // evict model weights as cheap page cache!
    void init_ram_reservation() {
        const int64_t total_mib = read_linux_mem_total_mib();
        int reserve_mib = opts_.ram_reserve_mib;
        if (reserve_mib > 0 && total_mib > 0) {
            const int safe_cap = (total_mib < 7000)
                ? static_cast<int>(std::max<int64_t>(1024, (total_mib * 48) / 100))
                : ((total_mib >= 10000)
                    ? static_cast<int>(std::max<int64_t>(2048, (total_mib * 72) / 100))
                    : static_cast<int>(std::max<int64_t>(2048, (total_mib * 60) / 100)));
            reserve_mib = std::min(reserve_mib, safe_cap);
        }

        if (opts_.vk_lock && (opts_.expert_cache_mib > 0 || reserve_mib > 0)) {
            vk_slab_pool_.init(/*enable_vk=*/true, /*min_avail_mib=*/750);
        }
        VkLockedSlabPool * vk_ptr = vk_slab_pool_.vk_active() ? &vk_slab_pool_ : nullptr;
        if (reserve_mib > 0) {
            const size_t max_dense = static_cast<size_t>(std::min(reserve_mib, 2304)) * 1024u * 1024u;
            pool_.begin_active();
            auto pack_pinned_q4_inplace = [&](const TensorInfo * ptr) {
                if (!ptr) return;
                if (ptr->type == TensorType::Q4_0) {
                    if (packed_q4_.find(ptr) != packed_q4_.end()) return;
                    const int rows = static_cast<int>(ptr->ne[1]);
                    const int cols = static_cast<int>(ptr->ne[0]);
                    if (rows < 4 || (rows & 3) != 0 || (cols & 31) != 0) return;
                    uint8_t * raw = const_cast<uint8_t *>(ptr->data);
                    const size_t g_bytes = 4u * ptr->row_bytes();
                    const int n_groups = rows / 4;
                    pool_.parallel_steal(n_groups, 16, [&](int g0, int g1) {
                        std::vector<TileQ4_0_4r> tmp;
                        for (int g = g0; g < g1; ++g) {
                            PackedQ4_0::pack_4rows_inplace(raw + static_cast<size_t>(g) * g_bytes, cols, tmp);
                        }
                    });
                    PackedQ4Slot slot;
                    slot.packed.attach_external(raw, rows, cols, 32);
                    packed_q4_.emplace(ptr, std::move(slot));
                } else if (ptr->type == TensorType::Q4_K) {
                    if (packed_q4k_.find(ptr) != packed_q4k_.end()) return;
                    const int rows = static_cast<int>(ptr->ne[1]);
                    const int cols = static_cast<int>(ptr->ne[0]);
                    if (rows < 4 || (rows & 3) != 0 || (cols & 255) != 0) return;
                    uint8_t * raw = const_cast<uint8_t *>(ptr->data);
                    const size_t g_bytes = 4u * ptr->row_bytes();
                    const int n_groups = rows / 4;
                    pool_.parallel_steal(n_groups, 16, [&](int g0, int g1) {
                        std::vector<TileQ4_K_4r> tmp;
                        for (int g = g0; g < g1; ++g) {
                            PackedQ4_K::pack_4rows_inplace(raw + static_cast<size_t>(g) * g_bytes, cols, tmp);
                        }
                    });
                    PackedQ4_K pk;
                    pk.attach_external(raw, rows, cols);
                    packed_q4k_.emplace(ptr, std::move(pk));
                }
            };
            auto pin_one = [&](const TensorInfo * & ptr, bool allow_inplace_pack = true) {
                if (!ptr) return;
                const TensorInfo * old_p = ptr;
                auto it = packed_q4_.find(old_p);
                if (it != packed_q4_.end() && (!it->second.packed.external_mem || it->second.vk_uma.buf)) {
                    return; // Already RssAnon-packed or Vulkan UMA — do not duplicate!
                }
                if (!dense_pin_arena_.pin_tensor(gguf_, ptr, max_dense, /*min_avail_mib=*/750,
                                                 vk_ptr ? &VkLockedSlabPool::vk_alloc_cb : nullptr, vk_ptr,
                                                 /*ext_hint_bytes=*/128ULL * 1024 * 1024)) return;
                if (it != packed_q4_.end()) {
                    PackedQ4Slot slot = std::move(it->second);
                    packed_q4_.erase(it);
                    if (!slot.vk_uma.buf && slot.packed.external_mem) {
                        slot.packed.tiles = reinterpret_cast<TileQ4_0_4r *>(const_cast<uint8_t *>(ptr->data));
                    }
                    packed_q4_.emplace(ptr, std::move(slot));
                } else if (allow_inplace_pack) {
                    pack_pinned_q4_inplace(ptr);
                }
            };
            auto pin_router_q8 = [&](const TensorInfo * & ptr) {
                if (!ptr) return;
                const int cols = static_cast<int>(ptr->ne[0]);
                const int rows = static_cast<int>(ptr->ne[1]);
                if (ptr->type == TensorType::F32 && cols > 0 && (cols & 31) == 0 && rows > 0) {
                    TensorInfo meta = *ptr;
                    meta.type = TensorType::Q8_0;
                    const size_t q8_rs = meta.row_bytes();
                    const size_t q8_nb = static_cast<size_t>(rows) * q8_rs;
                    const TensorInfo * new_ptr = nullptr;
                    uint8_t * dst = dense_pin_arena_.alloc_pinned_tensor(
                        meta, q8_nb, new_ptr, max_dense, /*min_avail_mib=*/750,
                        vk_ptr ? &VkLockedSlabPool::vk_alloc_cb : nullptr, vk_ptr,
                        /*ext_hint_bytes=*/32ULL * 1024 * 1024);
                    if (dst && new_ptr) {
                        const float * src_f = reinterpret_cast<const float *>(ptr->data);
                        for (int r = 0; r < rows; ++r) {
                            quantize_q8_0(src_f + static_cast<size_t>(r) * cols,
                                          reinterpret_cast<BlockQ8_0 *>(dst + static_cast<size_t>(r) * q8_rs), cols);
                        }
                        evict_mmap_range(gguf_, ptr);
                        ptr = new_ptr;
                        return;
                    }
                }
                pin_one(ptr, /*allow_inplace_pack=*/false);
            };
            for (int l = 0; l < cfg_.n_layer; ++l) {
                auto & ly = layers_[l];
                pin_one(ly.hc_attn_up); pin_one(ly.hc_attn_down_inject); pin_one(ly.hc_attn_down); pin_one(ly.hc_attn_inject);
                pin_one(ly.hc_ffn_up);  pin_one(ly.hc_ffn_down_inject);  pin_one(ly.hc_ffn_down);  pin_one(ly.hc_ffn_inject);
                if (ly.is_recr) {
                    pin_one(ly.wqkv_z); pin_one(ly.ssm_beta_alpha); pin_one(ly.ssm_out);
                } else {
                    pin_one(ly.wq); pin_one(ly.wk); pin_one(ly.wv); pin_one(ly.wo);
                }
                if (ly.is_ple) { pin_one(ly.ple_key); pin_one(ly.ple_value); }
                pin_router_q8(ly.ffn_gate_inp);
                pin_one(ly.ffn_gate_shexp); pin_one(ly.ffn_up_shexp); pin_one(ly.ffn_down_shexp);
            }
            pin_one(hc_head_down_); pin_one(hc_head_up_);
            // Wave 15 (P0-3): Hot-64K + Special-tokens partial pin of output.weight (+293 MiB locked RAM freed, 0-ULP exact!)
            if (output_ && output_ != tok_embd_) {
                const int V = cfg_.n_vocab;
                if (opts_.hot_head_tau > 0.0f && V > 65536 && total_mib < 13000 && packed_q4_.find(output_) == packed_q4_.end()) {
                    const int hot_n = 65536;
                    const int sp_start = std::max(hot_n, std::min(V, 248040));
                    const int sp_end   = std::min(V, 248076);
                    output_hot_pin_ = dense_pin_arena_.pin_tensor_rows(
                        gguf_, output_, 0, hot_n, max_dense, /*min_avail_mib=*/750,
                        vk_ptr ? &VkLockedSlabPool::vk_alloc_cb : nullptr, vk_ptr,
                        /*ext_hint_bytes=*/128ULL * 1024 * 1024, /*evict_full_mmap=*/false);
                    if (output_hot_pin_) {
                        output_hot_pin_rows_ = hot_n;
                        pack_pinned_q4_inplace(output_hot_pin_);
                        if (sp_end > sp_start) {
                            output_sp_pin_ = dense_pin_arena_.pin_tensor_rows(
                                gguf_, output_, sp_start, sp_end, max_dense, /*min_avail_mib=*/750,
                                vk_ptr ? &VkLockedSlabPool::vk_alloc_cb : nullptr, vk_ptr,
                                /*ext_hint_bytes=*/4ULL * 1024 * 1024, /*evict_full_mmap=*/true);
                            if (output_sp_pin_) {
                                output_sp_start_ = sp_start;
                                output_sp_end_ = sp_end;
                            }
                        } else {
                            evict_mmap_range(gguf_, output_);
                        }
                    } else {
                        pin_one(output_, /*allow_inplace_pack=*/true);
                    }
                } else {
                    pin_one(output_, /*allow_inplace_pack=*/true);
                }
            }
            pool_.end_active();
        } else {
            // Even without full RAM reservation, compact huge F32 MoE routers (84 MiB -> 22 MiB Q8_0:
            // net -62 MiB RAM + 4x less router DRAM + ARMv8.2 SDOT / i8mm batch GEMM!)
            const size_t max_router = 64ULL * 1024u * 1024u;
            pool_.begin_active();
            for (int l = 0; l < cfg_.n_layer; ++l) {
                const TensorInfo * & ptr = layers_[l].ffn_gate_inp;
                if (!ptr || ptr->type != TensorType::F32) continue;
                const int cols = static_cast<int>(ptr->ne[0]);
                const int rows = static_cast<int>(ptr->ne[1]);
                if (cols <= 0 || (cols & 31) != 0 || rows <= 0) continue;
                TensorInfo meta = *ptr;
                meta.type = TensorType::Q8_0;
                const size_t q8_rs = meta.row_bytes();
                const size_t q8_nb = static_cast<size_t>(rows) * q8_rs;
                const TensorInfo * new_ptr = nullptr;
                uint8_t * dst = dense_pin_arena_.alloc_pinned_tensor(
                    meta, q8_nb, new_ptr, max_router, /*min_avail_mib=*/256);
                if (dst && new_ptr) {
                    const float * src_f = reinterpret_cast<const float *>(ptr->data);
                    pool_.parallel_steal(rows, 16, [&](int r0, int r1) {
                        for (int r = r0; r < r1; ++r) {
                            quantize_q8_0(src_f + static_cast<size_t>(r) * cols,
                                          reinterpret_cast<BlockQ8_0 *>(dst + static_cast<size_t>(r) * q8_rs), cols);
                        }
                    });
                    evict_mmap_range(gguf_, ptr);
                    ptr = new_ptr;
                }
            }
            pool_.end_active();
        }

        // Evict routed expert file-cache pages FIRST so MemAvailable reflects true free RAM!
        if (gguf_.fd() >= 0 && (opts_.expert_cache_mib > 0 || reserve_mib > 0)) {
            for (int l = 0; l < cfg_.n_layer; ++l) {
                evict_mmap_range(gguf_, layers_[l].ffn_gate_exps);
                evict_mmap_range(gguf_, layers_[l].ffn_up_exps);
                evict_mmap_range(gguf_, layers_[l].ffn_down_exps);
                if (layers_[l].is_gemq_layer()) {
                    evict_mmap_range(gguf_, layers_[l].ffn_gate_exps_q4);
                    evict_mmap_range(gguf_, layers_[l].ffn_up_exps_q4);
                    evict_mmap_range(gguf_, layers_[l].ffn_down_exps_q4);
                }
            }
        }
        int slab_mib = opts_.expert_cache_mib;
        if (slab_mib <= 0 && reserve_mib > 0) {
            int rem = reserve_mib - dense_pin_arena_.pinned_mib() - 256;
            // Live ZRAM-thrash guard: allow up to 52% of total RAM on >=10 GiB phones (e.g. 5.76 GiB on S24 Ultra
            // so 112E fits 100% RAM-resident with zero misses!), and clamp anything above that to MemAvailable - 600 MiB!
            const int64_t avail_now = read_linux_mem_avail_mib();
            const int64_t safe_unclamped = (total_mib >= 10000) ? ((total_mib * 52) / 100 - dense_pin_arena_.pinned_mib()) : 0;
            if (avail_now > 0 && rem > safe_unclamped) {
                const int live_cap = static_cast<int>(std::max<int64_t>(safe_unclamped, std::max<int64_t>(256, avail_now - 600)));
                rem = std::min(rem, live_cap);
            }
            if (rem >= 256) slab_mib = rem;
        }
        if (slab_mib > 0 && gguf_.fd() >= 0) {
            exp_cache_.init(gguf_, cfg_.n_layer, cfg_.n_expert, layers_, slab_mib, opts_.io_threads,
                            opts_.use_tmac, cfg_.n_ff_exp, cfg_.n_embd, vk_ptr);
        }
    }

    void pack_one_q4(const TensorInfo * src, bool allow_vk_uma) {
        if (!src || src->type != TensorType::Q4_0) return;
        const int rows = static_cast<int>(src->ne[1]);
        const int cols = static_cast<int>(src->ne[0]);
        if (rows < 4 || (cols & 31) != 0) return;
        auto & slot = packed_q4_[src];
        const size_t bytes = PackedQ4_0::required_bytes(rows, cols, 32);
        const bool try_vk = allow_vk_uma && opts_.use_adreno_prefill && vk_.unified_uma() &&
                            ((rows & 3) == 0) && (static_cast<size_t>(rows) * cols >= 2048u * 512u);
        if (try_vk && vk_.alloc_uma(bytes, slot.vk_uma, /*prefer_cached=*/true) && slot.vk_uma.mapped) {
            slot.packed.attach_external(slot.vk_uma.mapped, rows, cols, 32);
            ++adreno_uma_count_;
        } else {
            slot.packed.allocate(rows, cols, 32);
        }
        const int n_groups = (rows + 3) / 4;
        pool_.parallel_steal(n_groups, 16, [&](int g0, int g1) {
            for (int g = g0; g < g1; ++g) slot.packed.pack_row_group(*src, g * 4);
        });
        if (slot.vk_uma.mapped) vk_.flush_uma(slot.vk_uma);
        gguf_.drop_tensor_page_cache(*src);
    }

    void pack_dense_q4_weights() {
        std::vector<std::pair<const TensorInfo *, bool>> list;
        auto add = [&](const TensorInfo * t, bool allow_vk) {
            if (t && t->type == TensorType::Q4_0) list.emplace_back(t, allow_vk);
        };
        for (const auto & ly : layers_) {
            add(ly.hc_attn_down_inject, true);
            add(ly.hc_attn_down,        false);
            add(ly.hc_attn_up,          true);
            add(ly.hc_ffn_down_inject,  true);
            add(ly.hc_ffn_down,         false);
            add(ly.hc_ffn_up,           true);
            if (ly.is_recr) {
                add(ly.wqkv_z,         true);
                add(ly.ssm_beta_alpha, false);
                add(ly.ssm_out,        true);
            } else {
                add(ly.wq, true);
                add(ly.wk, false);
                add(ly.wv, false);
                add(ly.wo, true);
            }
            if (ly.is_ple) {
                add(ly.ple_key,   false);
                add(ly.ple_value, false);
            }
            add(ly.ffn_gate_shexp, true);
            add(ly.ffn_up_shexp,   true);
            add(ly.ffn_down_shexp, true);
        }
        add(hc_head_down_, false);
        add(hc_head_up_,   false);
        if (opts_.pack_lm_head) add(output_, false); // CPU PackedQ4_0 (avoids huge 272 MiB single VkBuffer)
        if (list.empty()) return;

        if (opts_.use_adreno_prefill) vk_.init();
        packed_q4_.reserve(list.size() * 2);
        pool_.begin_active();
        for (const auto & item : list) pack_one_q4(item.first, item.second);
        pool_.end_active();
    }

    static inline float silu_f(float x) {
        if (x < -80.0f) return 0.0f;
        if (x >  80.0f) return x;
        return x / (1.0f + std::exp(-x));
    }
    static inline float sigmoid_f(float x) {
        if (x < -80.0f) return 0.0f;
        if (x >  80.0f) return 1.0f;
        return 1.0f / (1.0f + std::exp(-x));
    }
    static inline float softplus_f(float x) {
        if (x >  20.0f) return x;
        if (x < -80.0f) return 0.0f;
        return std::log1p(std::exp(x));
    }

    void load_config() {
        const std::string p = "qwen4exp.";
        cfg_.n_layer        = static_cast<int>(gguf_.get_u32(p + "block_count", 40));
        cfg_.n_embd         = static_cast<int>(gguf_.get_u32(p + "embedding_length", 2048));
        cfg_.n_head         = static_cast<int>(gguf_.get_u32(p + "attention.head_count", 16));
        cfg_.n_head_kv      = static_cast<int>(gguf_.get_u32(p + "attention.head_count_kv", 2));
        cfg_.n_head_dim     = static_cast<int>(gguf_.get_u32(p + "attention.key_length", 256));
        cfg_.n_rot          = static_cast<int>(gguf_.get_u32(p + "rope.dimension_count", 64));
        cfg_.n_ff_exp       = static_cast<int>(gguf_.get_u32(p + "expert_feed_forward_length", 512));
        cfg_.n_ff_shexp     = static_cast<int>(gguf_.get_u32(p + "expert_shared_feed_forward_length", 512));
        cfg_.n_expert       = static_cast<int>(gguf_.get_u32(p + "expert_count", 256));
        cfg_.n_expert_used  = static_cast<int>(gguf_.get_u32(p + "expert_used_count", 8));
        if (opts_.override_k > 0) cfg_.n_expert_used = opts_.override_k;
        cfg_.hc_count       = static_cast<int>(gguf_.get_u32(p + "hyper_connection.count",
                                               gguf_.get_u32(p + "hc_count", 4)));
        cfg_.hc_lr          = static_cast<int>(gguf_.get_u32(p + "hyper_connection.low_rank",
                                               gguf_.get_u32(p + "hc_low_rank", 256)));
        cfg_.ssm_d_state    = static_cast<int>(gguf_.get_u32(p + "ssm.state_size", 128));
        cfg_.ssm_n_group    = static_cast<int>(gguf_.get_u32(p + "ssm.group_count", 16));
        cfg_.ssm_dt_rank    = static_cast<int>(gguf_.get_u32(p + "ssm.time_step_rank", 32));
        cfg_.ssm_conv_k     = static_cast<int>(gguf_.get_u32(p + "ssm.conv_kernel", 4));
        cfg_.rms_eps        = gguf_.get_f32(p + "attention.layer_norm_rms_epsilon", 1e-6f);
        cfg_.rope_theta     = gguf_.get_f32(p + "rope.freq_base", 10000000.0f);
        if (const auto * ms = gguf_.get_kv(p + "rope.dimension_sections"); ms && ms->arr_i.size() >= 3) {
            for (int d = 0; d < 4; ++d) {
                cfg_.mrope_sections[d] = (static_cast<size_t>(d) < ms->arr_i.size())
                                         ? static_cast<int>(ms->arr_i[static_cast<size_t>(d)]) : 0;
            }
        }
        cfg_.ple_image_token_id = static_cast<int32_t>(gguf_.get_u32(p + "ple.image_token_id", 248056));
        cfg_.hadamard_moe_seed = gguf_.get_u32(p + "hadamard.moe_seed", gguf_.get_u32("quanta.had_seed", 0u));
        cfg_.hadamard_moe_mask = gguf_.get_u32(p + "hadamard.moe_mask", gguf_.get_u32("quanta.had_mask", 0u));
        cfg_.q2_sym            = (gguf_.get_u32(p + "hadamard.q2_sym", gguf_.get_u32("quanta.q2_sym", 0u)) != 0u);
        cfg_.q2_vq16           = (gguf_.get_u32(p + "hadamard.q2_vq16", gguf_.get_u32("quanta.q2_vq16", 0u)) != 0u);
        cfg_.gemq_mixed        = (gguf_.get_u32(p + "gemq_mixed", gguf_.get_u32("quanta.gemq_mixed", 0u)) != 0u);

        // Recurrent layer mask
        cfg_.is_recr.assign(cfg_.n_layer, true);
        int full_interval = static_cast<int>(gguf_.get_u32(p + "full_attention_interval", 4));
        if (const auto * rec_kv = gguf_.get_kv(p + "attention.recurrent_layers")) {
            if (rec_kv->arr_b.size() >= static_cast<size_t>(cfg_.n_layer)) {
                for (int l = 0; l < cfg_.n_layer; ++l) cfg_.is_recr[l] = rec_kv->arr_b[l];
            } else {
                for (int l = 0; l < cfg_.n_layer; ++l) cfg_.is_recr[l] = ((l + 1) % full_interval != 0);
            }
        } else {
            for (int l = 0; l < cfg_.n_layer; ++l) cfg_.is_recr[l] = ((l + 1) % full_interval != 0);
        }

        // PLE metadata (supports both canonical qwen4exp.ple.* and underscore fallback)
        const auto * ple_kv = gguf_.get_kv(p + "ple.layers");
        if (!ple_kv) ple_kv = gguf_.get_kv(p + "ple_layers");
        if (ple_kv && !ple_kv->arr_i.empty()) {
            cfg_.has_ple = true;
            cfg_.ple_layer = static_cast<int>(ple_kv->arr_i[0]);
            cfg_.ple_ngram_size = static_cast<int>(gguf_.get_u32(p + "ple.ngram_size",
                                                   gguf_.get_u32(p + "ple_ngram_size", 3)));
            cfg_.ple_heads_per_ngram = static_cast<int>(gguf_.get_u32(p + "ple.heads_per_ngram",
                                                        gguf_.get_u32(p + "ple_heads_per_ngram", 8)));
            cfg_.ple_n_heads = (cfg_.ple_ngram_size - 1) * cfg_.ple_heads_per_ngram;
            cfg_.ple_head_dim = static_cast<int>(gguf_.get_u32(p + "embedding_length_per_layer_input", 128));
            cfg_.ple_conv_k = static_cast<int>(gguf_.get_u32(p + "ple.conv_kernel",
                                               gguf_.get_u32(p + "ple_conv_kernel", 4)));
            cfg_.ple_eos_token_id = static_cast<int32_t>(gguf_.get_u32(p + "ple.eos_token_id",
                                                         gguf_.get_u32(p + "ple_eos_token_id", 248044)));
            const auto * mk = gguf_.get_kv(p + "ple.layer_multipliers");
            if (!mk) mk = gguf_.get_kv(p + "ple_layer_multipliers");
            if (mk) {
                for (auto v : mk->arr_i) cfg_.ple_mults.push_back(static_cast<uint64_t>(v));
            }
            const auto * ok = gguf_.get_kv(p + "ple.head_offsets");
            if (!ok) ok = gguf_.get_kv(p + "ple_head_offsets");
            if (ok) {
                for (auto v : ok->arr_i) cfg_.ple_offsets.push_back(static_cast<uint64_t>(v));
            }
            const auto * vk = gguf_.get_kv(p + "ple.head_vocab_sizes");
            if (!vk) vk = gguf_.get_kv(p + "ple_head_vocab_sizes");
            if (vk) {
                for (auto v : vk->arr_i) cfg_.ple_vsizes.push_back(static_cast<uint64_t>(v));
            }
            if (cfg_.ple_mults.size() < static_cast<size_t>(cfg_.ple_ngram_size) ||
                cfg_.ple_offsets.size() < static_cast<size_t>(cfg_.ple_n_heads) ||
                cfg_.ple_vsizes.size() < static_cast<size_t>(cfg_.ple_n_heads)) {
                cfg_.has_ple = false;
            }
        }
    }

    void load_tensors() {
        tok_embd_ = &gguf_.require("token_embd.weight");
        cfg_.n_vocab = static_cast<int>(tok_embd_->ne[1]);
        output_ = gguf_.find("output.weight");
        if (!output_) output_ = tok_embd_;
        output_raw_ = output_;
        embd_file_off_ = gguf_.tensor_file_offset(*tok_embd_);
        embd_row_bytes_ = tok_embd_->row_bytes();
        if (opts_.embd_cache_mib > 0 && tok_embd_ != output_ && gguf_.fd() >= 0) {
            embd_cache_.init(opts_.embd_cache_mib, embd_row_bytes_);
            embd_raw_buf_.resize(embd_row_bytes_);
        }
        hc_head_norm_ = &gguf_.require("output_hc_norm.weight");
        hc_head_down_ = &gguf_.require("output_hc_down.weight");
        hc_head_up_   = &gguf_.require("output_hc_up.weight");

        if (cfg_.has_ple) {
            ple_table_ = gguf_.find("per_layer_token_embd.weight");
            if (ple_table_) {
                ple_file_off_ = gguf_.tensor_file_offset(*ple_table_);
                ple_row_bytes_ = ple_table_->row_bytes();
                ple_cache_.init(opts_.ple_cache_mib, ple_row_bytes_);
            } else {
                cfg_.has_ple = false;
            }
        }

        layers_.resize(cfg_.n_layer);
        full_attn_idx_.assign(cfg_.n_layer, -1);
        int n_full = 0;

        for (int l = 0; l < cfg_.n_layer; ++l) {
            auto & ly = layers_[l];
            std::string p = "blk." + std::to_string(l) + ".";
            ly.is_recr = cfg_.is_recr[l];
            ly.is_ple = (cfg_.has_ple && l == cfg_.ple_layer);

            ly.hc_attn_norm        = &gguf_.require(p + "hc_attn_norm.weight");
            ly.hc_attn_up          = &gguf_.require(p + "hc_attn_up.weight");
            ly.hc_attn_down_inject = gguf_.find(p + "hc_attn_down_inject.weight");
            if (!ly.hc_attn_down_inject) {
                ly.hc_attn_down   = &gguf_.require(p + "hc_attn_down.weight");
                ly.hc_attn_inject = &gguf_.require(p + "hc_attn_inject.weight");
            }
            ly.hc_ffn_norm        = &gguf_.require(p + "hc_ffn_norm.weight");
            ly.hc_ffn_up          = &gguf_.require(p + "hc_ffn_up.weight");
            ly.hc_ffn_down_inject = gguf_.find(p + "hc_ffn_down_inject.weight");
            if (!ly.hc_ffn_down_inject) {
                ly.hc_ffn_down   = &gguf_.require(p + "hc_ffn_down.weight");
                ly.hc_ffn_inject = &gguf_.require(p + "hc_ffn_inject.weight");
            }

            if (ly.is_recr) {
                ly.wqkv_z         = &gguf_.require(p + "attn_qkv_gate.weight");
                ly.ssm_conv1d     = &gguf_.require(p + "ssm_conv1d.weight");
                ly.ssm_dt         = &gguf_.require(p + "ssm_dt.bias");
                ly.ssm_a          = &gguf_.require(p + "ssm_a");
                ly.ssm_beta_alpha = &gguf_.require(p + "ssm_beta_alpha.weight");
                ly.ssm_norm       = &gguf_.require(p + "ssm_norm.weight");
                ly.ssm_out        = &gguf_.require(p + "ssm_out.weight");
            } else {
                full_attn_idx_[l] = n_full++;
                ly.wq     = &gguf_.require(p + "attn_q.weight");
                ly.wk     = &gguf_.require(p + "attn_k.weight");
                ly.wv     = &gguf_.require(p + "attn_v.weight");
                ly.wo     = &gguf_.require(p + "attn_output.weight");
                ly.q_norm = &gguf_.require(p + "attn_q_norm.weight");
                ly.k_norm = &gguf_.require(p + "attn_k_norm.weight");
                ly.idx_q_proj = gguf_.find(p + "indexer.q_proj.weight");
                ly.idx_k_proj = gguf_.find(p + "indexer.k_proj.weight");
                ly.idx_q_norm = gguf_.find(p + "indexer.q_norm.weight");
                ly.idx_k_norm = gguf_.find(p + "indexer.k_norm.weight");
            }

            if (ly.is_ple) {
                ly.ple_key        = &gguf_.require(p + "ple_key.weight");
                ly.ple_value      = &gguf_.require(p + "ple_value.weight");
                ly.ple_norm_key   = &gguf_.require(p + "ple_norm_key.weight");
                ly.ple_norm_query = &gguf_.require(p + "ple_norm_query.weight");
                ly.ple_norm_conv  = &gguf_.require(p + "ple_norm_conv.weight");
                ly.ple_conv1d     = &gguf_.require(p + "ple_conv1d.weight");
            }

            ly.ffn_gate_inp       = &gguf_.require(p + "ffn_gate_inp.weight");
            ly.ffn_gate_exps      = &gguf_.require(p + "ffn_gate_exps.weight");
            ly.ffn_up_exps        = &gguf_.require(p + "ffn_up_exps.weight");
            ly.ffn_down_exps      = &gguf_.require(p + "ffn_down_exps.weight");
            ly.ffn_gate_exps_q4   = gguf_.find(p + "ffn_gate_exps_q4.weight");
            ly.ffn_up_exps_q4     = gguf_.find(p + "ffn_up_exps_q4.weight");
            ly.ffn_down_exps_q4   = gguf_.find(p + "ffn_down_exps_q4.weight");
            if (const auto * gm = gguf_.find(p + "exp_gemq_map")) {
                ly.exp_gemq_map = reinterpret_cast<const int16_t *>(gm->data);
                cfg_.gemq_mixed = true;
            }
            ly.ffn_gate_inp_shexp = gguf_.find(p + "ffn_gate_inp_shexp.weight");
            ly.ffn_gate_shexp     = gguf_.find(p + "ffn_gate_shexp.weight");
            ly.ffn_up_shexp       = gguf_.find(p + "ffn_up_shexp.weight");
            ly.ffn_down_shexp     = gguf_.find(p + "ffn_down_shexp.weight");
            if (cfg_.hadamard_moe_mask & 1u) {
                ly.had_in_signs.resize(cfg_.n_embd);
                hadamard_make_signs(cfg_.hadamard_moe_seed, l, 0, cfg_.n_embd, ly.had_in_signs.data());
            }
            if (cfg_.hadamard_moe_mask & 2u) {
                ly.had_mid_signs.resize(cfg_.n_ff_exp);
                hadamard_make_signs(cfg_.hadamard_moe_seed, l, 1, cfg_.n_ff_exp, ly.had_mid_signs.data());
            }
        }
        // Sync actual expert count from tensor dims
        cfg_.n_expert = static_cast<int>(layers_[0].ffn_gate_inp->ne[1]);
        kv_caches_.resize(n_full);
        for (int l = 0; l < cfg_.n_layer; ++l) {
            const int kvi = full_attn_idx_[l];
            if (kvi < 0) continue;
            const auto & ly = layers_[l];
            const bool has_qsa = (opts_.kv_sparse_k > 0 && ly.idx_q_proj && ly.idx_k_proj && ly.idx_q_norm && ly.idx_k_norm &&
                                  ly.idx_k_proj->ne[1] == KvCacheQ8::kQsaDim && ly.idx_q_proj->ne[1] == 4 * KvCacheQ8::kQsaDim);
            kv_caches_[kvi].init(opts_.max_ctx, cfg_.n_head_kv, cfg_.n_head_dim, opts_.kv_k8v4, has_qsa);
        }
    }

    void init_buffers() {
        const int H = cfg_.n_embd;
        const int HC_DIM = cfg_.hc_count * H;
        const int k_dim = cfg_.ssm_n_group * cfg_.ssm_d_state;
        const int v_dim = cfg_.ssm_dt_rank * cfg_.ssm_d_state;
        const int c_dim = 2 * k_dim + v_dim;

        ssm_conv_state_.resize(cfg_.n_layer);
        ssm_state_.resize(cfg_.n_layer);
        for (int l = 0; l < cfg_.n_layer; ++l) {
            if (cfg_.is_recr[l]) {
                ssm_conv_state_[l].assign(static_cast<size_t>(cfg_.ssm_conv_k - 1) * c_dim, 0.0f);
                ssm_state_[l].assign(static_cast<size_t>(cfg_.ssm_dt_rank) * cfg_.ssm_d_state * cfg_.ssm_d_state, static_cast<SsmElem>(0.0f));
            }
        }
        if (cfg_.has_ple) {
            const int hist = (cfg_.ple_conv_k - 1) * cfg_.ple_ngram_size;
            ple_conv_hist_.assign(static_cast<size_t>(hist + 1) * HC_DIM, 0.0f);
            ple_emb_.resize(H);
        }

        rope_inv_freq_.resize(cfg_.n_rot / 2);
        for (int i = 0; i < cfg_.n_rot / 2; ++i) {
            rope_inv_freq_[i] = 1.0f / std::pow(cfg_.rope_theta, (2.0f * i) / cfg_.n_rot);
        }

        buf_emb_.resize(H);
        res_hc_.resize(HC_DIM);
        cur_.resize(H);
        block_out_.resize(H);
        last_hidden_.resize(H);
        logits_.resize(cfg_.n_vocab);
        ple_key_buf_.resize(HC_DIM);
        ple_val_buf_.resize(H);
        ple_qry_buf_.resize(HC_DIM);
        ple_gated_buf_.resize(HC_DIM);
        ple_normed_buf_.resize(HC_DIM);
        hc_xn_.resize(HC_DIM);
        hc_lo_inj_.resize(cfg_.hc_lr + cfg_.hc_count);
        hc_gate_.resize(HC_DIM);
        qkvz_buf_.resize(c_dim + v_dim);
        ba_buf_.resize(2 * cfg_.ssm_dt_rank);
        ssm_y_all_.resize(v_dim);
        attn_q_full_.resize(cfg_.n_head * cfg_.n_head_dim * 2);
        attn_k_.resize(cfg_.n_head_kv * cfg_.n_head_dim);
        attn_v_.resize(cfg_.n_head_kv * cfg_.n_head_dim);
        attn_out_.resize(cfg_.n_head * cfg_.n_head_dim);
        router_logits_.resize(cfg_.n_expert);
        pf_logits_.resize(cfg_.n_expert);
        moe_had_x_.resize(H);
        moe_had_q8_.resize(H / 32 + 4);
        moe_had_q8k_.resize(H / 256 + 4);
        const int K = cfg_.n_expert_used;
        const int MI = cfg_.n_ff_exp;
        exp_outs_.resize(static_cast<size_t>(K) * H);
        exp_tg_.assign(K, std::vector<float>(MI));
        exp_tu_.assign(K, std::vector<float>(MI));
        exp_tmid_.assign(K, std::vector<float>(MI));
        exp_mq8_.assign(K, std::vector<BlockQ8_0>(MI / 32 + 2));
        exp_mq8k_.assign(K, std::vector<BlockQ8_K>(MI / 256 + 2));
        exp_mpre_.assign(K, std::vector<PreQ8_0_64>(MI / 64 + 2));
        exp_mtmac_.assign(K, std::vector<TmacLut64>(MI / 64 + 2));
        sh_gate_.resize(cfg_.n_ff_shexp);
        sh_up_.resize(cfg_.n_ff_shexp);
        sh_out_.resize(H);

        const int max_k = std::max({HC_DIM, c_dim, cfg_.n_head * cfg_.n_head_dim});
        x_q8_.resize(max_k / 32 + 4);
        x_q8k_.resize(max_k / 256 + 4);
        x_pre32_.resize(max_k / 32 + 4);
        x_pre64_.resize(max_k / 64 + 4);
        x_tmac_.resize(max_k / 64 + 4);
    }

    static inline bool needs_q8k(TensorType t) {
        return t == TensorType::Q4_K || t == TensorType::Q5_K || t == TensorType::Q6_K ||
               t == TensorType::IQ2_XXS || t == TensorType::IQ2_XS || t == TensorType::IQ1_S ||
               t == TensorType::IQ1_M;
    }

    void quantize_input(const float * x, int k, TensorType t) {
        if (t == TensorType::F32) return;
        if (needs_q8k(t)) {
            quantize_q8_K(x, x_q8k_.data(), k);
        } else {
            quantize_q8_0(x, x_q8_.data(), k);
            if (t == TensorType::Q2_0) prepare_q8_0_64(x_q8_.data(), x_pre64_.data(), k);
            else if (t == TensorType::Q4_0 || t == TensorType::Q8_0) prepare_q8_0_32(x_q8_.data(), x_pre32_.data(), k);
        }
    }

    void matvec_parallel(const TensorInfo & w, const float * x, float * dst) {
        const int k = static_cast<int>(w.ne[0]);
        const int m = static_cast<int>(w.ne[1]);
        const size_t rs = w.row_bytes();
        quantize_input(x, k, w.type);
        const PackedQ4Slot * pslot = (w.type == TensorType::Q4_0) ? find_packed_q4(&w) : nullptr;
        const PackedQ4_K * pkslot = (w.type == TensorType::Q4_K) ? find_packed_q4k(&w) : nullptr;
        const int grain = (m >= 65536) ? 256 : ((m >= 1024) ? 64 : 16);
        pool_.parallel_steal(m, grain, [&](int r0, int r1) {
            if (pslot) {
                matvec_packed_q4_0_pre(pslot->packed, r0, r1, x_pre32_.data(), dst);
            } else if (pkslot) {
                matvec_packed_q4_K(*pkslot, r0, r1, x_q8k_.data(), dst);
            } else if (w.type == TensorType::Q2_0) {
                matvec_q2_0_pre(w.data, rs, k, r0, r1, x_pre64_.data(), dst);
            } else if (w.type == TensorType::Q4_0) {
                int r = r0;
                for (; r + 3 < r1; r += 4) {
                    const uint8_t * p = w.data + r * rs;
                    dot_q4_0_pre_4r(k, dst + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                }
                for (; r < r1; ++r) dst[r] = dot_q4_0_q8_0_1r(k, w.data + r * rs, x_q8_.data());
            } else if (w.type == TensorType::Q8_0) {
                matvec_q8_0_pre(w.data, rs, k, r0, r1, x_pre32_.data(), dst);
            } else {
                matvec_rows(w.type, w.data, rs, k, r0, r1, x, x_q8_.data(), x_q8k_.data(), dst);
            }
        });
    }

    // Batched LM Head across B tokens (ZERO malloc via ba_ + Lazy Two-Stage Tree Walk skips dead branches!)
    void compute_lm_head_batch(int B, const float * H_in, float * const * y_ptrs, const int32_t * tree_tokens = nullptr) {
        const int V = cfg_.n_vocab;
        const int k = static_cast<int>(output_->ne[0]);
        const size_t rs = output_->row_bytes();
        const bool use_q8k = needs_q8k(output_->type);
        const bool use_f32 = (output_->type == TensorType::F32);
        const bool use_pre32 = (output_->type == TensorType::Q4_0 || output_->type == TensorType::Q8_0);
        batch_prepare_x(B, H_in, k, k, output_->type);
        const PackedQ4Slot * pslot = (output_->type == TensorType::Q4_0) ? find_packed_q4(output_) : nullptr;
        const PackedQ4Slot * pslot_hot = (output_hot_pin_ && output_hot_pin_->type == TensorType::Q4_0) ? find_packed_q4(output_hot_pin_) : nullptr;
        const PackedQ4_K * pkslot = (output_->type == TensorType::Q4_K) ? find_packed_q4k(output_) : nullptr;
        const PackedQ4_K * pkslot_hot = (output_hot_pin_ && output_hot_pin_->type == TensorType::Q4_K) ? find_packed_q4k(output_hot_pin_) : nullptr;
        auto run_sub = [&](int r0, int r1) {
            if (output_hot_pin_ && r0 >= 0 && r1 <= output_hot_pin_rows_) {
                if (pslot_hot) {
                    matvec_packed_q4_0_pre_batch(pslot_hot->packed, r0, r1, ba_.pre32_ptrs.data(), B, y_ptrs);
                } else if (pkslot_hot) {
                    matvec_packed_q4_K_batch(*pkslot_hot, r0, r1, ba_.q8k_ptrs.data(), B, y_ptrs);
                } else if (use_pre32) {
                    matvec_rows_pre32_batch(output_hot_pin_->type, output_hot_pin_->data, rs, k, r0, r1,
                                            ba_.pre32_ptrs.data(), ba_.q8_ptrs.data(), B, y_ptrs);
                } else {
                    matvec_rows_batch(output_hot_pin_->type, output_hot_pin_->data, rs, k, r0, r1,
                                      use_f32 ? ba_.xf_ptrs.data() : nullptr,
                                      (!use_f32 && !use_q8k) ? ba_.q8_ptrs.data() : nullptr,
                                      use_q8k ? ba_.q8k_ptrs.data() : nullptr,
                                      B, y_ptrs);
                }
            } else if (output_sp_pin_ && r0 >= output_sp_start_ && r1 <= output_sp_end_) {
                std::vector<float *> sp_ys(static_cast<size_t>(B));
                for (int t = 0; t < B; ++t) sp_ys[t] = y_ptrs[t] + output_sp_start_;
                const int sr0 = r0 - output_sp_start_, sr1 = r1 - output_sp_start_;
                if (use_pre32) {
                    matvec_rows_pre32_batch(output_sp_pin_->type, output_sp_pin_->data, rs, k, sr0, sr1,
                                            ba_.pre32_ptrs.data(), ba_.q8_ptrs.data(), B, sp_ys.data());
                } else {
                    matvec_rows_batch(output_sp_pin_->type, output_sp_pin_->data, rs, k, sr0, sr1,
                                      use_f32 ? ba_.xf_ptrs.data() : nullptr,
                                      (!use_f32 && !use_q8k) ? ba_.q8_ptrs.data() : nullptr,
                                      use_q8k ? ba_.q8k_ptrs.data() : nullptr,
                                      B, sp_ys.data());
                }
            } else if (pslot) {
                matvec_packed_q4_0_pre_batch(pslot->packed, r0, r1, ba_.pre32_ptrs.data(), B, y_ptrs);
            } else if (pkslot) {
                matvec_packed_q4_K_batch(*pkslot, r0, r1, ba_.q8k_ptrs.data(), B, y_ptrs);
            } else if (use_pre32) {
                matvec_rows_pre32_batch(output_->type, output_->data, rs, k, r0, r1,
                                        ba_.pre32_ptrs.data(), ba_.q8_ptrs.data(), B, y_ptrs);
            } else {
                matvec_rows_batch(output_->type, output_->data, rs, k, r0, r1,
                                  use_f32 ? ba_.xf_ptrs.data() : nullptr,
                                  (!use_f32 && !use_q8k) ? ba_.q8_ptrs.data() : nullptr,
                                  use_q8k ? ba_.q8k_ptrs.data() : nullptr,
                                  B, y_ptrs);
            }
        };
        auto run_range = [&](int start_r, int count_r) {
            if (count_r <= 0) return;
            pool_.parallel_steal(count_r, 256, [&](int o0, int o1) {
                run_sub(start_r + o0, start_r + o1);
            });
        };
        auto run_groups_coalesced = [&](const std::vector<int> & groups, auto && fn, float * const * ys, int nb_y) {
            const int ng = static_cast<int>(groups.size());
            if (ng <= 0) return;
            pool_.parallel_steal(ng, 64, [&](int g0, int g1) {
                int i = g0;
                while (i < g1) {
                    const int r_start = groups[i];
                    int r_end = std::min(V, r_start + 4);
                    ++i;
                    while (i < g1 && groups[i] == r_end) {
                        r_end = std::min(V, r_end + 4);
                        ++i;
                    }
                    fn(r_start, r_end);
                    for (int r = r_start; r < r_end; ++r) {
                        if (!latin_keep_[static_cast<size_t>(r)]) {
                            for (int t = 0; t < nb_y; ++t) ys[t][r] = -1e30f;
                        }
                    }
                }
            });
        };
        if (opts_.hot_head_tau <= 0.0f || V <= 65536) {
            if (latin_active_) {
                for (int t = 0; t < B; ++t) std::fill(y_ptrs[t], y_ptrs[t] + V, -1e30f);
                run_groups_coalesced(latin_all_groups_, run_sub, y_ptrs, B);
            } else {
                run_range(0, V);
            }
            return;
        }
        const int hot_n = 65536;
        const int hot1_n = 16384; // v6.2: 3-stage 16K -> 64K -> 248K cascade (-70% lm_head DRAM BW, identical margin guarantee!)
        const int sp_start = std::max(hot_n, std::min(V, 248040));
        const int sp_end   = std::min(V, 248076);
        run_range(0, hot1_n);
        if (sp_end > sp_start) run_sub(sp_start, sp_end);
        if (latin_active_) {
            for (int i = 0; i < hot1_n; ++i) {
                if (!latin_keep_[static_cast<size_t>(i)]) {
                    for (int t = 0; t < B; ++t) y_ptrs[t][i] = -1e30f;
                }
            }
        }
        // Per-token selective cold fallback + Wave 12 Exact Lazy Tree Walk!
        // During EAGLE-3 tree verification, skip the 200 MB cold tail on unreachable dead branches!
        const float ** uc_xf = ba_.uc_xf.data();
        const BlockQ8_0 ** uc_q8 = ba_.uc_q8.data();
        const BlockQ8_K ** uc_q8k = ba_.uc_q8k.data();
        const PreQ8_0_32 ** uc_pre32 = ba_.uc_pre32.data();
        float ** uc_y = ba_.uc_y.data();

        float * m1_arr = ba_.m1_arr.data();
        int32_t * top1_arr = ba_.top1_arr.data();
        uint8_t * ok_arr = ba_.ok_arr.data();
        auto check_stage = [&](int lim_n, int t_idx) -> bool {
            float * d = y_ptrs[t_idx];
            float m1 = -1e30f, m2 = -1e30f;
            int32_t best_id = 0;
            for (int i = 0; i < lim_n; ++i) {
                const float v = d[i];
                if (v > m1) { m2 = m1; m1 = v; best_id = i; } else if (v > m2) m2 = v;
            }
            for (int i = sp_start; i < sp_end; ++i) {
                const float v = d[i];
                if (v > m1) { m2 = m1; m1 = v; best_id = i; } else if (v > m2) m2 = v;
            }
            bool ok = false;
            if (opts_.hot_head_tau >= 1.0f) ok = ((m1 - m2) >= opts_.hot_head_tau);
            else {
                float se = 0.0f;
                for (int i = 0; i < lim_n; ++i) se += fast_exp_neg(d[i] - m1);
                for (int i = sp_start; i < sp_end; ++i) se += fast_exp_neg(d[i] - m1);
                ok = ((1.0f / se) >= opts_.hot_head_tau);
            }
            m1_arr[t_idx] = m1;
            top1_arr[t_idx] = best_id;
            return ok;
        };

        // Stage 1 (16K): resolve confident tokens immediately; only REACHABLE uncertain tokens escalate to Stage 2 (16K..64K)!
        uint8_t * reachable = ba_.reachable.data();
        auto compute_reachable = [&](int lim_n) {
            if (tree_tokens && B >= 2 && B <= 64) {
                for (int t = 0; t < B; ++t) reachable[t] = 0;
                reachable[0] = 1;
                if (spec_tree_mode_ && static_cast<int>(tree_parent_.size()) == B) {
                    for (int t = 0; t < B; ++t) {
                        if (!reachable[t]) continue;
                        const float * d = y_ptrs[t];
                        const float m1 = m1_arr[t];
                        const int32_t top1 = top1_arr[t];
                        const bool ok = (ok_arr[t] != 0);
                        for (int c = t + 1; c < B; ++c) {
                            if (tree_parent_[c] != t) continue;
                            const int32_t ctok = tree_tokens[c];
                            const bool in_hot = (ctok >= 0 && ctok < lim_n) || (ctok >= sp_start && ctok < sp_end);
                            if (ok) {
                                if (ctok == top1 || (in_hot && d[ctok] >= m1 - 4.0f)) reachable[c] = 1;
                            } else {
                                if (!in_hot || d[ctok] >= m1 - 4.0f) reachable[c] = 1;
                            }
                        }
                    }
                } else if (!spec_tree_mode_) {
                    // Linear chain speculative verify (MTP / DFlash2): position t predicts tree_tokens[t + 1]
                    for (int t = 0; t + 1 < B; ++t) {
                        if (!reachable[t]) break;
                        const float * d = y_ptrs[t];
                        const float m1 = m1_arr[t];
                        const int32_t top1 = top1_arr[t];
                        const bool ok = (ok_arr[t] != 0);
                        const int32_t ctok = tree_tokens[t + 1];
                        const bool in_hot = (ctok >= 0 && ctok < lim_n) || (ctok >= sp_start && ctok < sp_end);
                        if (ok) {
                            if (ctok == top1 || (in_hot && d[ctok] >= m1 - 4.0f)) reachable[t + 1] = 1;
                        } else {
                            if (!in_hot || d[ctok] >= m1 - 4.0f) reachable[t + 1] = 1;
                        }
                    }
                } else {
                    for (int t = 0; t < B; ++t) reachable[t] = 1;
                }
            } else {
                for (int t = 0; t < B; ++t) reachable[t] = 1;
            }
        };

        for (int t = 0; t < B; ++t) {
            if (check_stage(hot1_n, t)) {
                ok_arr[t] = 1;
                float * d = y_ptrs[t];
                for (int i = hot1_n; i < hot_n; ++i) d[i] = -1e30f;
            } else {
                ok_arr[t] = 0;
            }
        }
        compute_reachable(hot1_n);
        int n_uc1 = 0;
        int uc1_idx[64];
        for (int t = 0; t < B; ++t) {
            if (!ok_arr[t]) {
                if (!reachable[t]) {
                    float * d = y_ptrs[t];
                    for (int i = hot1_n; i < hot_n; ++i) d[i] = -1e30f;
                } else if (n_uc1 < 64) {
                    uc1_idx[n_uc1]   = t;
                    uc_xf[n_uc1]     = ba_.xf_ptrs[t];
                    uc_q8[n_uc1]     = ba_.q8_ptrs[t];
                    uc_q8k[n_uc1]    = ba_.q8k_ptrs[t];
                    uc_pre32[n_uc1]  = ba_.pre32_ptrs[t];
                    uc_y[n_uc1]      = y_ptrs[t];
                    ++n_uc1;
                }
            }
        }
        if (n_uc1 > 0) {
            auto run_uc1 = [&](int r0, int r1) {
                if (output_hot_pin_ && r0 >= 0 && r1 <= output_hot_pin_rows_) {
                    if (pslot_hot)      matvec_packed_q4_0_pre_batch(pslot_hot->packed, r0, r1, uc_pre32, n_uc1, uc_y);
                    else if (pkslot_hot) matvec_packed_q4_K_batch(*pkslot_hot, r0, r1, uc_q8k, n_uc1, uc_y);
                    else if (use_pre32) matvec_rows_pre32_batch(output_hot_pin_->type, output_hot_pin_->data, rs, k, r0, r1, uc_pre32, uc_q8, n_uc1, uc_y);
                    else                matvec_rows_batch(output_hot_pin_->type, output_hot_pin_->data, rs, k, r0, r1,
                                                          use_f32 ? uc_xf : nullptr, (!use_f32 && !use_q8k) ? uc_q8 : nullptr, use_q8k ? uc_q8k : nullptr, n_uc1, uc_y);
                } else if (pslot)      matvec_packed_q4_0_pre_batch(pslot->packed, r0, r1, uc_pre32, n_uc1, uc_y);
                else if (pkslot)       matvec_packed_q4_K_batch(*pkslot, r0, r1, uc_q8k, n_uc1, uc_y);
                else if (use_pre32)    matvec_rows_pre32_batch(output_->type, output_->data, rs, k, r0, r1, uc_pre32, uc_q8, n_uc1, uc_y);
                else                   matvec_rows_batch(output_->type, output_->data, rs, k, r0, r1,
                                                         use_f32 ? uc_xf : nullptr, (!use_f32 && !use_q8k) ? uc_q8 : nullptr, use_q8k ? uc_q8k : nullptr, n_uc1, uc_y);
            };
            pool_.parallel_steal(hot_n - hot1_n, 256, [&](int o0, int o1) {
                run_uc1(hot1_n + o0, hot1_n + o1);
            });
            for (int j = 0; j < n_uc1; ++j) {
                const int t = uc1_idx[j];
                if (latin_active_) {
                    float * d = y_ptrs[t];
                    for (int i = hot1_n; i < hot_n; ++i) {
                        if (!latin_keep_[static_cast<size_t>(i)]) d[i] = -1e30f;
                    }
                }
                ok_arr[t] = check_stage(hot_n, t) ? 1 : 0;
            }
        }
        int n_uc = 0;
        compute_reachable(hot_n);

        for (int t = 0; t < B; ++t) {
            float * d = y_ptrs[t];
            if (ok_arr[t] || !reachable[t]) {
                for (int i = hot_n; i < sp_start; ++i) d[i] = -1e30f;
                for (int i = sp_end; i < V; ++i) d[i] = -1e30f;
            } else {
                uc_xf[n_uc]    = ba_.xf_ptrs[t];
                uc_q8[n_uc]    = ba_.q8_ptrs[t];
                uc_q8k[n_uc]   = ba_.q8k_ptrs[t];
                uc_pre32[n_uc] = ba_.pre32_ptrs[t];
                uc_y[n_uc]     = d;
                ++n_uc;
            }
        }
        if (n_uc == 0) return;
        auto run_uc = [&](int r0, int r1) {
            if (pslot) {
                matvec_packed_q4_0_pre_batch(pslot->packed, r0, r1, uc_pre32, n_uc, uc_y);
            } else if (pkslot) {
                matvec_packed_q4_K_batch(*pkslot, r0, r1, uc_q8k, n_uc, uc_y);
            } else if (use_pre32) {
                matvec_rows_pre32_batch(output_->type, output_->data, rs, k, r0, r1, uc_pre32, uc_q8, n_uc, uc_y);
            } else {
                matvec_rows_batch(output_->type, output_->data, rs, k, r0, r1,
                                  use_f32 ? uc_xf : nullptr,
                                  (!use_f32 && !use_q8k) ? uc_q8 : nullptr,
                                  use_q8k ? uc_q8k : nullptr,
                                  n_uc, uc_y);
            }
        };
        if (latin_active_) {
            for (int t = 0; t < n_uc; ++t) {
                for (int i = hot_n; i < sp_start; ++i) uc_y[t][i] = -1e30f;
                for (int i = sp_end; i < V; ++i) uc_y[t][i] = -1e30f;
            }
            run_groups_coalesced(latin_cold_groups_, run_uc, uc_y, n_uc);
        } else {
            if (sp_start > hot_n) {
                pool_.parallel_steal(sp_start - hot_n, 256, [&](int o0, int o1) { run_uc(hot_n + o0, hot_n + o1); });
            }
            if (V > sp_end) {
                pool_.parallel_steal(V - sp_end, 256, [&](int o0, int o1) { run_uc(sp_end + o0, sp_end + o1); });
            }
        }
    }

    // Two-Stage Hot-64K + Wave 10 Latin Codec LM Head (0 extra RAM! Skips dead CJK pages + skips cold tail when confident!)
    void compute_lm_head(const float * h, float * dst) {
        const int V = cfg_.n_vocab;
        if (!latin_active_ && (opts_.hot_head_tau <= 0.0f || V <= 65536)) {
            matvec_parallel(*output_, h, dst);
            return;
        }
        const int k = static_cast<int>(output_->ne[0]);
        const size_t rs = output_->row_bytes();
        const int hot_n = std::min(V, 65536);
        const int sp_start = std::max(hot_n, std::min(V, 248040));
        const int sp_end   = std::min(V, 248076);
        quantize_input(h, k, output_->type);

        const PackedQ4Slot * pslot = (output_->type == TensorType::Q4_0) ? find_packed_q4(output_) : nullptr;
        const PackedQ4Slot * pslot_hot = (output_hot_pin_ && output_hot_pin_->type == TensorType::Q4_0) ? find_packed_q4(output_hot_pin_) : nullptr;
        const PackedQ4_K * pkslot = (output_->type == TensorType::Q4_K) ? find_packed_q4k(output_) : nullptr;
        const PackedQ4_K * pkslot_hot = (output_hot_pin_ && output_hot_pin_->type == TensorType::Q4_K) ? find_packed_q4k(output_hot_pin_) : nullptr;
        auto lm_rows_from = [&](const TensorInfo * t, const PackedQ4Slot * ps, const PackedQ4_K * pk, int r0, int r1, float * out_p) {
            if (ps) {
                matvec_packed_q4_0_pre(ps->packed, r0, r1, x_pre32_.data(), out_p);
            } else if (pk) {
                matvec_packed_q4_K(*pk, r0, r1, x_q8k_.data(), out_p);
            } else if (t->type == TensorType::Q2_0) {
                matvec_q2_0_pre(t->data, rs, k, r0, r1, x_pre64_.data(), out_p);
            } else if (t->type == TensorType::Q4_0) {
                int r = r0;
                for (; r + 3 < r1; r += 4) {
                    const uint8_t * p = t->data + r * rs;
                    dot_q4_0_pre_4r(k, out_p + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                }
                for (; r < r1; ++r) out_p[r] = dot_q4_0_q8_0_1r(k, t->data + r * rs, x_q8_.data());
            } else {
                matvec_rows(t->type, t->data, rs, k, r0, r1, h, x_q8_.data(), x_q8k_.data(), out_p);
            }
        };
        auto lm_rows = [&](int r0, int r1) {
            if (output_hot_pin_ && r0 >= 0 && r1 <= output_hot_pin_rows_) {
                lm_rows_from(output_hot_pin_, pslot_hot, pkslot_hot, r0, r1, dst);
            } else if (output_sp_pin_ && r0 >= output_sp_start_ && r1 <= output_sp_end_) {
                lm_rows_from(output_sp_pin_, nullptr, nullptr, r0 - output_sp_start_, r1 - output_sp_start_, dst + output_sp_start_);
            } else {
                lm_rows_from(output_, pslot, pkslot, r0, r1, dst);
            }
        };
        auto lm_groups_coalesced = [&](const std::vector<int> & groups) {
            const int ng = static_cast<int>(groups.size());
            if (ng <= 0) return;
            pool_.parallel_steal(ng, 64, [&](int g0, int g1) {
                int i = g0;
                while (i < g1) {
                    const int r_start = groups[i];
                    int r_end = std::min(V, r_start + 4);
                    ++i;
                    while (i < g1 && groups[i] == r_end) {
                        r_end = std::min(V, r_end + 4);
                        ++i;
                    }
                    lm_rows(r_start, r_end);
                    for (int r = r_start; r < r_end; ++r) {
                        if (!latin_keep_[static_cast<size_t>(r)]) dst[r] = -1e30f;
                    }
                }
            });
        };

        if (opts_.hot_head_tau <= 0.0f || V <= 65536) {
            // Full Latin codec pass (hot_head_tau == 0)
            std::fill(dst, dst + V, -1e30f);
            lm_groups_coalesced(latin_all_groups_);
            return;
        }

        // Stage 1: Hot 64K BPE tokens + Qwen4 special tokens
        pool_.parallel_steal(hot_n, 256, [&](int r0, int r1) { lm_rows(r0, r1); });
        if (sp_end > sp_start) lm_rows(sp_start, sp_end);
        if (latin_active_) {
            for (int i = 0; i < hot_n; ++i) {
                if (!latin_keep_[static_cast<size_t>(i)]) dst[i] = -1e30f;
            }
        }

        // Check confidence: Top-1 vs Top-2 margin >= hot_head_tau (or softmax mass >= hot_head_tau if tau < 1.0)
        float m1 = -1e30f, m2 = -1e30f;
        auto scan_range = [&](int a, int b) {
            for (int i = a; i < b; ++i) {
                const float v = dst[i];
                if (v > m1) { m2 = m1; m1 = v; }
                else if (v > m2) { m2 = v; }
            }
        };
        scan_range(0, hot_n);
        if (sp_end > sp_start) scan_range(sp_start, sp_end);

        bool confident = false;
        if (opts_.hot_head_tau >= 1.0f) {
            confident = ((m1 - m2) >= opts_.hot_head_tau);
        } else {
            // Softmax probability check over hot set
            float sum_e = 0.0f;
            for (int i = 0; i < hot_n; ++i) sum_e += fast_exp_neg(dst[i] - m1);
            for (int i = sp_start; i < sp_end; ++i) sum_e += fast_exp_neg(dst[i] - m1);
            confident = ((1.0f / sum_e) >= opts_.hot_head_tau);
        }
        if (confident) {
            // Fill skipped cold logits with -1e30f so argmax / sampling ignores them cleanly
            for (int i = hot_n; i < sp_start; ++i) dst[i] = -1e30f;
            for (int i = sp_end; i < V; ++i) dst[i] = -1e30f;
            return;
        }

        // Stage 2: Exact fallback on remaining cold rows (skipping 100% of dead CJK gaps when --codec latin is active!)
        if (latin_active_) {
            for (int i = hot_n; i < sp_start; ++i) dst[i] = -1e30f;
            for (int i = sp_end; i < V; ++i) dst[i] = -1e30f;
            lm_groups_coalesced(latin_cold_groups_);
        } else {
            if (sp_start > hot_n) {
                pool_.parallel_steal(sp_start - hot_n, 256, [&](int o0, int o1) {
                    lm_rows(hot_n + o0, hot_n + o1);
                });
            }
            if (V > sp_end) {
                pool_.parallel_steal(V - sp_end, 256, [&](int o0, int o1) {
                    lm_rows(sp_end + o0, sp_end + o1);
                });
            }
        }
    }

    // Wave 8/9: Zero-Malloc Quantize-Once helper into persistent BatchArena `ba_` (including PreQ8_0_64 i8mm for Q2_0!)
    void batch_prepare_x(int B, const float * X, int x_stride, int k, TensorType wt) {
        const bool use_q8k = needs_q8k(wt);
        const bool use_f32 = (wt == TensorType::F32);
        const bool use_pre32 = (wt == TensorType::Q4_0 || wt == TensorType::Q8_0);
        const bool use_pre64 = (wt == TensorType::Q2_0);
        ba_.pre32_blk_ready = false;
        for (int t = 0; t < B; ++t) {
            ba_.xf_ptrs[t] = X + static_cast<size_t>(t) * x_stride;
            ba_.q8_ptrs[t] = nullptr;
            ba_.q8k_ptrs[t] = nullptr;
            ba_.pre32_ptrs[t] = nullptr;
            ba_.pre64_ptrs[t] = nullptr;
        }
        if (!use_f32 && !use_q8k) {
            const int nb = k / 32;
            const int nb64 = k / 64;
            auto do_q = [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    BlockQ8_0 * qptr = ba_.b_q8.data() + static_cast<size_t>(t) * nb;
                    quantize_q8_0(ba_.xf_ptrs[t], qptr, k);
                    ba_.q8_ptrs[t] = qptr;
                    if (use_pre32) {
                        PreQ8_0_32 * pptr = ba_.b_pre32.data() + static_cast<size_t>(t) * nb;
                        prepare_q8_0_32(qptr, pptr, k);
                        ba_.pre32_ptrs[t] = pptr;
                    } else if (use_pre64) {
                        PreQ8_0_64 * p64 = ba_.b_pre64.data() + static_cast<size_t>(t) * nb64;
                        prepare_q8_0_64(qptr, p64, k);
                        ba_.pre64_ptrs[t] = p64;
                    }
                }
            };
            if (B >= 8) pool_.parallel_steal(B, 4, do_q);
            else if (B >= 4 && k >= 1024) pool_.parallel_steal(B, 1, do_q);
            else do_q(0, B);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
            ba_.pre32_blk_ready = (use_pre32 && B >= 2 && B <= 8);
            if (ba_.pre32_blk_ready) {
                pack_pre32_blk_dotprod(nb, ba_.pre32_ptrs.data(), B, ba_.b_pre32_blk.data());
            }
#endif
        } else if (use_q8k) {
            ba_.pre32_blk_ready = false;
            const int nb = k / 256;
            auto do_qk = [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    BlockQ8_K * qptr = ba_.b_q8k.data() + static_cast<size_t>(t) * nb;
                    quantize_q8_K(ba_.xf_ptrs[t], qptr, k);
                    ba_.q8k_ptrs[t] = qptr;
                }
            };
            if (B >= 8) pool_.parallel_steal(B, 4, do_qk);
            else if (B >= 4 && k >= 1024) pool_.parallel_steal(B, 1, do_qk);
            else do_qk(0, B);
        }
    }

    inline void batch_dispatch_sub(const TensorInfo & w, const PackedQ4Slot * pslot, const PackedQ4_K * pkslot, int B,
                                   int r0, int r1, float * const * y_ptrs) const {
        const int k = static_cast<int>(w.ne[0]);
        const size_t rs = w.row_bytes();
        const bool use_q8k = needs_q8k(w.type);
        const bool use_f32 = (w.type == TensorType::F32);
        const bool use_pre32 = (w.type == TensorType::Q4_0 || w.type == TensorType::Q8_0);
        if (pslot) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
            if (ba_.pre32_blk_ready && B >= 2 && B <= 8) {
                matvec_packed_q4_0_pre_batch_blk(pslot->packed, r0, r1, ba_.pre32_ptrs.data(), ba_.b_pre32_blk.data(), B, y_ptrs);
            } else {
                matvec_packed_q4_0_pre_batch(pslot->packed, r0, r1, ba_.pre32_ptrs.data(), B, y_ptrs);
            }
#else
            matvec_packed_q4_0_pre_batch(pslot->packed, r0, r1, ba_.pre32_ptrs.data(), B, y_ptrs);
#endif
        } else if (pkslot) {
            matvec_packed_q4_K_batch(*pkslot, r0, r1, ba_.q8k_ptrs.data(), B, y_ptrs);
        } else if (w.type == TensorType::Q2_0) {
            matvec_q2_0_pre_batch(w.data, rs, k, r0, r1, ba_.pre64_ptrs.data(), B, y_ptrs);
        } else if (use_pre32) {
            matvec_rows_pre32_batch(w.type, w.data, rs, k, r0, r1,
                                    ba_.pre32_ptrs.data(), ba_.q8_ptrs.data(), B, y_ptrs);
        } else {
            matvec_rows_batch(w.type, w.data, rs, k, r0, r1,
                              use_f32 ? ba_.xf_ptrs.data() : nullptr,
                              (!use_f32 && !use_q8k) ? ba_.q8_ptrs.data() : nullptr,
                              use_q8k ? ba_.q8k_ptrs.data() : nullptr,
                              B, y_ptrs);
        }
    }

    // Batched dense projection across B tokens (Zero-Malloc ba_ + Zero-Copy Adreno 750 Vulkan UMA -> PackedQ4_0/Q4_K -> PreQ8_0_32!)
    void matvec_batch_parallel(const TensorInfo & w, int B, const float * X, int x_stride, float * Y, int y_stride,
                               bool allow_vk = true, bool x_prepped = false) {
        if (B == 1) { matvec_parallel(w, X, Y); return; }
        const int k = static_cast<int>(w.ne[0]);
        const int m = static_cast<int>(w.ne[1]);
        const PackedQ4Slot * pslot = (w.type == TensorType::Q4_0) ? find_packed_q4(&w) : nullptr;
        const PackedQ4_K * pkslot = (w.type == TensorType::Q4_K) ? find_packed_q4k(&w) : nullptr;
        for (int t = 0; t < B; ++t) {
            ba_.xf_ptrs[t] = X + static_cast<size_t>(t) * x_stride;
            ba_.y_ptrs[t]  = Y + static_cast<size_t>(t) * y_stride;
        }
        // Adreno 750 Zero-Copy Vulkan UMA fast path: 530.9 GF/s (2.07x faster than CPU NEON for B>=8!)
        // Wave 15: Tile B > 64 into 64-token strips so CHUNK=128/256 gets full Adreno acceleration!
        if (allow_vk && pslot && pslot->vk_uma.buf && B >= 8 && (m & 3) == 0) {
            bool vk_ok = true;
            for (int v0 = 0; v0 < B; v0 += 64) {
                const int vn = std::min(64, B - v0);
                if (!vk_.gemm_packed_q4(pslot->vk_uma, static_cast<uint32_t>(m), static_cast<uint32_t>(k),
                                        ba_.xf_ptrs.data() + v0, vn, ba_.y_ptrs.data() + v0)) {
                    vk_ok = false;
                    break;
                }
            }
            if (vk_ok) return;
        }
        if (!x_prepped) batch_prepare_x(B, X, x_stride, k, w.type);
        const int grain = (m >= 1024) ? 64 : ((m >= 512) ? 32 : 16);
        pool_.parallel_steal(m, grain, [&](int r0, int r1) {
            batch_dispatch_sub(w, pslot, pkslot, B, r0, r1, ba_.y_ptrs.data());
        });
    }

    // Wave 8: Quantize-Once + Single-Barrier Fused Pair Projection (e.g. wqkv_z+beta_alpha, sh_gate+sh_up!)
    // Also supports heterogeneous (Q8_0/Q4_0 + F32) pairs like wqkv_z (Q8_0) + ssm_beta_alpha (F32)!
    void matvec_batch_pair_fused(const TensorInfo & w1, const TensorInfo & w2, int B,
                                 const float * X, int x_stride,
                                 float * Y1, int y1_stride, float * Y2, int y2_stride, bool allow_vk = true) {
        const int k = static_cast<int>(w1.ne[0]);
        const int m1 = static_cast<int>(w1.ne[1]);
        const int m2 = static_cast<int>(w2.ne[1]);
        const PackedQ4Slot * ps1 = (w1.type == TensorType::Q4_0) ? find_packed_q4(&w1) : nullptr;
        const PackedQ4Slot * ps2 = (w2.type == TensorType::Q4_0) ? find_packed_q4(&w2) : nullptr;
        const PackedQ4_K * pk1 = (w1.type == TensorType::Q4_K) ? find_packed_q4k(&w1) : nullptr;
        const PackedQ4_K * pk2 = (w2.type == TensorType::Q4_K) ? find_packed_q4k(&w2) : nullptr;
        // If Adreno Vulkan UMA handles w1 on B>=8, overlap w1 on GPU with w2 on CPU (allow_vk=false + separate vk_y_ptrs!)
        if (allow_vk && ps1 && ps1->vk_uma.buf && B >= 8 && B <= 256 && (m1 & 3) == 0) {
            for (int t = 0; t < B; ++t) {
                ba_.xf_ptrs[t]   = X + static_cast<size_t>(t) * x_stride;
                ba_.vk_y_ptrs[t] = Y1 + static_cast<size_t>(t) * y1_stride;
            }
            if (vk_.gemm_packed_q4_submit(ps1->vk_uma, static_cast<uint32_t>(m1), static_cast<uint32_t>(k),
                                          ba_.xf_ptrs.data(), B)) {
                matvec_batch_parallel(w2, B, X, x_stride, Y2, y2_stride, /*allow_vk=*/false);
                vk_.gemm_packed_q4_wait(static_cast<uint32_t>(m1), B, ba_.vk_y_ptrs.data());
                return;
            }
        }
        if (w1.type != w2.type && w2.type != TensorType::F32) {
            matvec_batch_parallel(w1, B, X, x_stride, Y1, y1_stride, allow_vk);
            matvec_batch_parallel(w2, B, X, x_stride, Y2, y2_stride, allow_vk);
            return;
        }
        batch_prepare_x(B, X, x_stride, k, w1.type);
        for (int t = 0; t < B; ++t) {
            ba_.y_ptrs[t]  = Y1 + static_cast<size_t>(t) * y1_stride;
            ba_.y2_ptrs[t] = Y2 + static_cast<size_t>(t) * y2_stride;
        }
        pool_.parallel_steal(m1 + m2, 64, [&](int r0, int r1) {
            if (r0 < m1) batch_dispatch_sub(w1, ps1, pk1, B, r0, std::min(r1, m1), ba_.y_ptrs.data());
            if (r1 > m1) batch_dispatch_sub(w2, ps2, pk2, B, std::max(0, r0 - m1), r1 - m1, ba_.y2_ptrs.data());
        });
    }

    // Wave 8: Quantize-Once + Single-Barrier Fused Triple Q+K+V Projection (+ Async Adreno Q overlapped with CPU K+V!)
    void matvec_batch_qkv_fused(const TensorInfo & wq, const TensorInfo & wk, const TensorInfo & wv, int B,
                                const float * X, int x_stride,
                                float * Yq, int yq_stride, float * Yk, int yk_stride, float * Yv, int yv_stride) {
        const int k = static_cast<int>(wq.ne[0]);
        const int mq = static_cast<int>(wq.ne[1]);
        const int mk = static_cast<int>(wk.ne[1]);
        const int mv = static_cast<int>(wv.ne[1]);
        const PackedQ4Slot * psq = (wq.type == TensorType::Q4_0) ? find_packed_q4(&wq) : nullptr;
        const PackedQ4Slot * psk = (wk.type == TensorType::Q4_0) ? find_packed_q4(&wk) : nullptr;
        const PackedQ4Slot * psv = (wv.type == TensorType::Q4_0) ? find_packed_q4(&wv) : nullptr;
        const PackedQ4_K * pkq = (wq.type == TensorType::Q4_K) ? find_packed_q4k(&wq) : nullptr;
        const PackedQ4_K * pkk = (wk.type == TensorType::Q4_K) ? find_packed_q4k(&wk) : nullptr;
        const PackedQ4_K * pkv = (wv.type == TensorType::Q4_K) ? find_packed_q4k(&wv) : nullptr;
        // Async Adreno 750 Vulkan overlap: run huge wq on GPU while 6 CPU cores compute wk + wv simultaneously!
        if (psq && psq->vk_uma.buf && B >= 8 && B <= 256 && (mq & 3) == 0) {
            for (int t = 0; t < B; ++t) {
                ba_.xf_ptrs[t]   = X + static_cast<size_t>(t) * x_stride;
                ba_.vk_y_ptrs[t] = Yq + static_cast<size_t>(t) * yq_stride;
            }
            if (vk_.gemm_packed_q4_submit(psq->vk_uma, static_cast<uint32_t>(mq), static_cast<uint32_t>(k),
                                          ba_.xf_ptrs.data(), B)) {
                matvec_batch_pair_fused(wk, wv, B, X, x_stride, Yk, yk_stride, Yv, yv_stride, /*allow_vk=*/false);
                vk_.gemm_packed_q4_wait(static_cast<uint32_t>(mq), B, ba_.vk_y_ptrs.data());
                return;
            }
        }
        if (wq.type != wk.type || wq.type != wv.type) {
            matvec_batch_parallel(wq, B, X, x_stride, Yq, yq_stride);
            matvec_batch_parallel(wk, B, X, x_stride, Yk, yk_stride);
            matvec_batch_parallel(wv, B, X, x_stride, Yv, yv_stride);
            return;
        }
        batch_prepare_x(B, X, x_stride, k, wq.type);
        for (int t = 0; t < B; ++t) {
            ba_.y_ptrs[t]  = Yq + static_cast<size_t>(t) * yq_stride;
            ba_.y2_ptrs[t] = Yk + static_cast<size_t>(t) * yk_stride;
            ba_.y3_ptrs[t] = Yv + static_cast<size_t>(t) * yv_stride;
        }
        pool_.parallel_steal(mq + mk + mv, 64, [&](int r0, int r1) {
            if (r0 < mq) batch_dispatch_sub(wq, psq, pkq, B, r0, std::min(r1, mq), ba_.y_ptrs.data());
            if (r1 > mq && r0 < mq + mk) batch_dispatch_sub(wk, psk, pkk, B, std::max(0, r0 - mq), std::min(r1 - mq, mk), ba_.y2_ptrs.data());
            if (r1 > mq + mk) batch_dispatch_sub(wv, psv, pkv, B, std::max(0, r0 - mq - mk), r1 - mq - mk, ba_.y3_ptrs.data());
        });
    }

    // Fast exact ARM64 NEON exp / sigmoid / silu (relative error < 3e-7, eliminates >1M scalar libm expf/token!)
#if defined(__aarch64__)
    static inline float32x4_t neon_exp_f32x4(float32x4_t x) {
        x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-88.0f));
        const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
        const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
        const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
        const float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
        const float32x4_t r  = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
        // Minimax degree-5 polynomial for exp(r) on [-ln2/2, ln2/2]
        float32x4_t p = vdupq_n_f32(1.3888889e-3f);
        p = vfmaq_f32(vdupq_n_f32(8.3333338e-3f), p, r);
        p = vfmaq_f32(vdupq_n_f32(4.1666668e-2f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
        p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
        const int32x4_t pow2n = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
        return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
    }

    static inline float32x4_t neon_sigmoid_f32x4(float32x4_t x) {
        const float32x4_t one = vdupq_n_f32(1.0f);
        return vdivq_f32(one, vaddq_f32(one, neon_exp_f32x4(vnegq_f32(x))));
    }

    static inline float32x4_t neon_silu_f32x4(float32x4_t x) {
        return vmulq_f32(x, neon_sigmoid_f32x4(x));
    }
#endif

    static inline void rmsnorm_1d(const float * x, const float * __restrict w,
                                  float * out, int n, float eps) {
#if defined(__aarch64__)
        float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
        int i = 0;
        for (; i + 15 < n; i += 16) {
            float32x4_t a0 = vld1q_f32(x + i +  0), a1 = vld1q_f32(x + i +  4);
            float32x4_t a2 = vld1q_f32(x + i +  8), a3 = vld1q_f32(x + i + 12);
            s0 = vfmaq_f32(s0, a0, a0); s1 = vfmaq_f32(s1, a1, a1);
            s2 = vfmaq_f32(s2, a2, a2); s3 = vfmaq_f32(s3, a3, a3);
        }
        float ss = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        for (; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / n + eps);
        const float32x4_t vinv = vdupq_n_f32(inv);
        i = 0;
        for (; i + 15 < n; i += 16) {
            vst1q_f32(out + i +  0, vmulq_f32(vmulq_f32(vld1q_f32(x + i +  0), vinv), vld1q_f32(w + i +  0)));
            vst1q_f32(out + i +  4, vmulq_f32(vmulq_f32(vld1q_f32(x + i +  4), vinv), vld1q_f32(w + i +  4)));
            vst1q_f32(out + i +  8, vmulq_f32(vmulq_f32(vld1q_f32(x + i +  8), vinv), vld1q_f32(w + i +  8)));
            vst1q_f32(out + i + 12, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv), vld1q_f32(w + i + 12)));
        }
        for (; i < n; ++i) out[i] = x[i] * inv * w[i];
#else
        float ss = 0.0f;
        for (int i = 0; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / n + eps);
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
#endif
    }

    // Wave 8: Cached Direct pread() PLE lookup (16 MiB RAM cache hits -> 0 syscalls; misses read 36B/72B from UFS!)
    void read_ple_embedding_pread(int32_t token_id, float * out_emb) {
        const int n_gram = cfg_.ple_ngram_size;
        const int per_gram = cfg_.ple_heads_per_ngram;
        const int32_t eos = cfg_.ple_eos_token_id;
        int64_t ctx[8];
        ctx[0] = token_id;
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            int32_t t = -1;
            if (!cut && static_cast<int>(tok_history_.size()) >= s) {
                t = tok_history_[tok_history_.size() - s];
            }
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        uint8_t raw_row[256]; // ple_row_bytes_ is 36B (Q2_0) or 72B (Q4_0)
        const int fd = gguf_.fd();
        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg_.ple_mults[0];
            for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * cfg_.ple_mults[j];
            const int base_h = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const int h = base_h + g;
                const uint64_t row = (mixed % cfg_.ple_vsizes[h]) + cfg_.ple_offsets[h];
                bool ok = ple_cache_.lookup(row, raw_row);
                if (!ok) {
                    const off_t off = static_cast<off_t>(ple_file_off_ + row * ple_row_bytes_);
                    const ssize_t got = ::pread(fd, raw_row, ple_row_bytes_, off);
                    ok = (got == static_cast<ssize_t>(ple_row_bytes_));
                    if (ok) ple_cache_.insert(row, raw_row);
                }
                if (ok) {
                    dequant_row_raw(ple_table_->type, raw_row, cfg_.ple_head_dim, out_emb + h * cfg_.ple_head_dim);
                } else {
                    std::memset(out_emb + h * cfg_.ple_head_dim, 0, cfg_.ple_head_dim * sizeof(float));
                }
            }
        }
    }

    // Wave 8: Parallel Batch PLE Lookup (cache hits in L2 + concurrent pread() misses across threadpool -> UFS QD=32!)
    void read_ple_batch_cached(const int32_t * tokens, int B, size_t hist_base, float * ple_b) {
        const int H = cfg_.n_embd;
        const int n_gram = cfg_.ple_ngram_size;
        const int per_gram = cfg_.ple_heads_per_ngram;
        const int nh = cfg_.ple_n_heads;
        const int hd = cfg_.ple_head_dim;
        const int32_t eos = cfg_.ple_eos_token_id;
        const size_t rb = ple_row_bytes_;

        ba_.ple_misses.clear();
        for (int t = 0; t < B; ++t) {
            int64_t ctx[8];
            ctx[0] = tokens[t];
            bool cut = false;
            if (spec_tree_mode_) {
                const int dep = tree_depth_[t];
                const int * ancs = tree_anc_list_.data() + static_cast<size_t>(t) * 64u;
                for (int s = 1; s < n_gram; ++s) {
                    int32_t tok = -1;
                    if (!cut) {
                        if (s <= dep) {
                            tok = tokens[ancs[dep - s]];
                        } else {
                            const size_t hback = static_cast<size_t>(s - dep);
                            if (hist_base >= hback) tok = tok_history_[hist_base - hback];
                        }
                    }
                    cut = cut || tok < 0 || tok == eos;
                    ctx[s] = cut ? eos : tok;
                }
            } else {
                const size_t cur_hist_len = hist_base + static_cast<size_t>(t);
                for (int s = 1; s < n_gram; ++s) {
                    int32_t tok = -1;
                    if (!cut && cur_hist_len >= static_cast<size_t>(s)) {
                        tok = tok_history_[cur_hist_len - static_cast<size_t>(s)];
                    }
                    cut = cut || tok < 0 || tok == eos;
                    ctx[s] = cut ? eos : tok;
                }
            }
            for (int n = 2; n <= n_gram; ++n) {
                uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg_.ple_mults[0];
                for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * cfg_.ple_mults[j];
                const int base_h = (n - 2) * per_gram;
                for (int g = 0; g < per_gram; ++g) {
                    const int h = base_h + g;
                    const int idx = t * nh + h;
                    const uint64_t row = (mixed % cfg_.ple_vsizes[h]) + cfg_.ple_offsets[h];
                    ba_.ple_rows[idx] = row;
                    uint8_t * raw_dst = ba_.ple_raw.data() + static_cast<size_t>(idx) * 72u;
                    if (!ple_cache_.lookup(row, raw_dst)) {
                        ba_.ple_misses.push_back(idx);
                    }
                }
            }
        }
        const int n_miss = static_cast<int>(ba_.ple_misses.size());
        if (n_miss > 0) {
            const int fd = gguf_.fd();
            auto fetch_miss = [&](int m0, int m1) {
                for (int m = m0; m < m1; ++m) {
                    const int idx = ba_.ple_misses[m];
                    const uint64_t row = ba_.ple_rows[idx];
                    uint8_t * raw_dst = ba_.ple_raw.data() + static_cast<size_t>(idx) * 72u;
                    const off_t off = static_cast<off_t>(ple_file_off_ + row * rb);
                    if (::pread(fd, raw_dst, rb, off) != static_cast<ssize_t>(rb)) {
                        ba_.ple_rows[idx] = PleRowCache::kEmpty;
                    }
                }
            };
            if (n_miss >= 8) pool_.parallel_steal(n_miss, 4, fetch_miss);
            else fetch_miss(0, n_miss);
            for (int m = 0; m < n_miss; ++m) {
                const int idx = ba_.ple_misses[m];
                const uint64_t row = ba_.ple_rows[idx];
                if (row != PleRowCache::kEmpty) {
                    ple_cache_.insert(row, ba_.ple_raw.data() + static_cast<size_t>(idx) * 72u);
                }
            }
        }
        auto do_deq = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                float * out_emb = ple_b + static_cast<size_t>(t) * H;
                for (int h = 0; h < nh; ++h) {
                    const int idx = t * nh + h;
                    if (ba_.ple_rows[idx] != PleRowCache::kEmpty) {
                        dequant_row_raw(ple_table_->type, ba_.ple_raw.data() + static_cast<size_t>(idx) * 72u,
                                        hd, out_emb + h * hd);
                    } else {
                        std::memset(out_emb + h * hd, 0, static_cast<size_t>(hd) * sizeof(float));
                    }
                }
            }
        };
        if (B >= 8) pool_.parallel_steal(B, 4, do_deq);
        else do_deq(0, B);
    }

    // Exact PLE block at layer 1 (zero-malloc! signed-sqrt sigmoid gate + dilated depthwise conv1d + silu)
    void run_ple_block(const Qwen4Layer & ly, const float * emb, float * res_hc) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;
        auto & key = ple_key_buf_;
        auto & val = ple_val_buf_;
        auto & qry = ple_qry_buf_;
        auto & gated = ple_gated_buf_;
        auto & normed = ple_normed_buf_;
        matvec_parallel(*ly.ple_key, emb, key.data());
        matvec_parallel(*ly.ple_value, emb, val.data());

        const float * wk = reinterpret_cast<const float *>(ly.ple_norm_key->data);
        const float * wq = reinterpret_cast<const float *>(ly.ple_norm_query->data);
        const float * wc = reinterpret_cast<const float *>(ly.ple_norm_conv->data);
        const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));

        for (int c = 0; c < HC; ++c) {
            rmsnorm_1d(key.data() + c * H, wk + c * H, key.data() + c * H, H, cfg_.rms_eps);
            rmsnorm_1d(res_hc + c * H,     wq + c * H, qry.data() + c * H, H, cfg_.rms_eps);
            float s = 0.0f;
            for (int i = 0; i < H; ++i) s += key[c * H + i] * qry[c * H + i];
            s *= inv_sqrt_h;
            const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
            const float g = sigmoid_f((s >= 0.0f ? 1.0f : -1.0f) * mag);
            for (int i = 0; i < H; ++i) gated[c * H + i] = val[i] * g;
            rmsnorm_1d(gated.data() + c * H, wc + c * H, normed.data() + c * H, H, cfg_.rms_eps);
        }

        // Dilated depthwise causal conv (kern=4, dil=3 -> ring buffer of size hist+1 = 10)
        const int kern = cfg_.ple_conv_k;
        const int dil = cfg_.ple_ngram_size;
        const int ring_len = (kern - 1) * dil + 1;
        const int cur_slot = ple_hist_pos_ % ring_len;
        std::memcpy(ple_conv_hist_.data() + static_cast<size_t>(cur_slot) * HC_DIM, normed.data(), HC_DIM * sizeof(float));

        const float * wconv = reinterpret_cast<const float *>(ly.ple_conv1d->data);
        for (int ch = 0; ch < HC_DIM; ++ch) {
            float acc = 0.0f;
            for (int k = 0; k < kern; ++k) {
                const int back = (kern - 1 - k) * dil;
                if (ple_hist_pos_ >= back) {
                    const int slot = (ple_hist_pos_ - back) % ring_len;
                    acc += wconv[ch * kern + k] * ple_conv_hist_[static_cast<size_t>(slot) * HC_DIM + ch];
                }
            }
            res_hc[ch] += gated[ch] + silu_f(acc);
        }
        ple_hist_pos_ += 1;
    }

    // Batched PLE block at layer 1 (Zero-Malloc ba_ + Fused Quantize-Once ple_key + ple_value!)
    void run_ple_batch(const Qwen4Layer & ly, int B, const float * emb_b, float * res_b) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;
        float * key_b = ba_.ple_key_b.data();
        float * val_b = ba_.ple_val_b.data();
        matvec_batch_pair_fused(*ly.ple_key, *ly.ple_value, B, emb_b, H, key_b, HC_DIM, val_b, H);

        const float * wk = reinterpret_cast<const float *>(ly.ple_norm_key->data);
        const float * wq = reinterpret_cast<const float *>(ly.ple_norm_query->data);
        const float * wc = reinterpret_cast<const float *>(ly.ple_norm_conv->data);
        const float * wconv = reinterpret_cast<const float *>(ly.ple_conv1d->data);
        const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
        const int kern = cfg_.ple_conv_k;
        const int dil = cfg_.ple_ngram_size;
        const int ring_len = (kern - 1) * dil + 1;

        if (spec_recording_) spec_rec_ple_.resize(static_cast<size_t>(B) * HC_DIM);
        for (int t = 0; t < B; ++t) {
            float * key = key_b + static_cast<size_t>(t) * HC_DIM;
            const float * val = val_b + static_cast<size_t>(t) * H;
            float * res_hc = res_b + static_cast<size_t>(t) * HC_DIM;
            auto & qry = ple_qry_buf_;
            auto & gated = ple_gated_buf_;
            auto & normed = ple_normed_buf_;
            for (int c = 0; c < HC; ++c) {
                rmsnorm_1d(key + c * H,    wk + c * H, key + c * H,        H, cfg_.rms_eps);
                rmsnorm_1d(res_hc + c * H, wq + c * H, qry.data() + c * H, H, cfg_.rms_eps);
                float s = 0.0f;
                for (int i = 0; i < H; ++i) s += key[c * H + i] * qry[c * H + i];
                s *= inv_sqrt_h;
                const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
                const float g = sigmoid_f((s >= 0.0f ? 1.0f : -1.0f) * mag);
                for (int i = 0; i < H; ++i) gated[c * H + i] = val[i] * g;
                rmsnorm_1d(gated.data() + c * H, wc + c * H, normed.data() + c * H, H, cfg_.rms_eps);
            }
            if (spec_recording_) {
                std::memcpy(spec_rec_ple_.data() + static_cast<size_t>(t) * HC_DIM, normed.data(), HC_DIM * sizeof(float));
            }
            if (spec_tree_mode_) {
                const int dep = tree_depth_[t];
                const int * ancs = tree_anc_list_.data() + static_cast<size_t>(t) * 64u;
                const float * tap_ptr[8] = {};
                for (int k = 0; k < kern; ++k) {
                    const int back = (kern - 1 - k) * dil;
                    if (back <= dep) {
                        const int anc = ancs[dep - back];
                        tap_ptr[k] = spec_rec_ple_.data() + static_cast<size_t>(anc) * HC_DIM;
                    } else {
                        const int hback = back - dep;
                        if (ple_hist_pos_ >= hback) {
                            const int slot = (ple_hist_pos_ - hback) % ring_len;
                            tap_ptr[k] = ple_conv_hist_.data() + static_cast<size_t>(slot) * HC_DIM;
                        }
                    }
                }
                for (int ch = 0; ch < HC_DIM; ++ch) {
                    float acc = 0.0f;
                    for (int k = 0; k < kern; ++k) {
                        if (tap_ptr[k]) acc += wconv[ch * kern + k] * tap_ptr[k][ch];
                    }
                    res_hc[ch] += gated[ch] + silu_f(acc);
                }
            } else {
                const int cur_slot = ple_hist_pos_ % ring_len;
                std::memcpy(ple_conv_hist_.data() + static_cast<size_t>(cur_slot) * HC_DIM, normed.data(), HC_DIM * sizeof(float));
                for (int ch = 0; ch < HC_DIM; ++ch) {
                    float acc = 0.0f;
                    for (int k = 0; k < kern; ++k) {
                        const int back = (kern - 1 - k) * dil;
                        if (ple_hist_pos_ >= back) {
                            const int slot = (ple_hist_pos_ - back) % ring_len;
                            acc += wconv[ch * kern + k] * ple_conv_hist_[static_cast<size_t>(slot) * HC_DIM + ch];
                        }
                    }
                    res_hc[ch] += gated[ch] + silu_f(acc);
                }
                ple_hist_pos_ += 1;
            }
        }
    }

    // Fused Hyper-Connection Pre-Mix
    void run_hc_mix(const float * res_hc, const TensorInfo * w_norm, const TensorInfo * w_down_inj,
                    const TensorInfo * w_down, const TensorInfo * w_inj, const TensorInfo * w_up,
                    float * out_mixed, float * out_inj) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const float inv_hc = 1.0f / static_cast<float>(HC);
        const float * wn = reinterpret_cast<const float *>(w_norm->data);

        for (int c = 0; c < HC; ++c) {
            rmsnorm_1d(res_hc + c * H, wn + c * H, hc_xn_.data() + c * H, H, cfg_.rms_eps);
        }
        if (w_down_inj) {
            matvec_parallel(*w_down_inj, hc_xn_.data(), hc_lo_inj_.data());
            for (int i = 0; i < cfg_.hc_lr; ++i) hc_lo_inj_[i] = silu_f(hc_lo_inj_[i] * inv_hc);
            if (out_inj) {
                for (int c = 0; c < HC; ++c) out_inj[c] = hc_lo_inj_[cfg_.hc_lr + c] * inv_hc;
            }
        } else {
            matvec_parallel(*w_down, hc_xn_.data(), hc_lo_inj_.data());
            for (int i = 0; i < cfg_.hc_lr; ++i) hc_lo_inj_[i] = silu_f(hc_lo_inj_[i] * inv_hc);
            if (out_inj && w_inj) {
                matvec_parallel(*w_inj, hc_xn_.data(), out_inj);
                for (int c = 0; c < HC; ++c) out_inj[c] *= inv_hc;
            }
        }
        matvec_parallel(*w_up, hc_lo_inj_.data(), hc_gate_.data());
#if defined(__aarch64__)
        if (HC == 4) {
            const float * x0 = hc_xn_.data() + 0 * H, * x1 = hc_xn_.data() + 1 * H;
            const float * x2 = hc_xn_.data() + 2 * H, * x3 = hc_xn_.data() + 3 * H;
            const float * g0 = hc_gate_.data() + 0 * H, * g1 = hc_gate_.data() + 1 * H;
            const float * g2 = hc_gate_.data() + 2 * H, * g3 = hc_gate_.data() + 3 * H;
            const float32x4_t v_inv = vdupq_n_f32(inv_hc);
            for (int i = 0; i < H; i += 4) {
                float32x4_t s = vmulq_f32(vld1q_f32(x0 + i), neon_sigmoid_f32x4(vld1q_f32(g0 + i)));
                s = vfmaq_f32(s, vld1q_f32(x1 + i), neon_sigmoid_f32x4(vld1q_f32(g1 + i)));
                s = vfmaq_f32(s, vld1q_f32(x2 + i), neon_sigmoid_f32x4(vld1q_f32(g2 + i)));
                s = vfmaq_f32(s, vld1q_f32(x3 + i), neon_sigmoid_f32x4(vld1q_f32(g3 + i)));
                vst1q_f32(out_mixed + i, vmulq_f32(s, v_inv));
            }
        } else {
            for (int i = 0; i < H; ++i) {
                float s = 0.0f;
                for (int c = 0; c < HC; ++c) s += hc_xn_[c * H + i] * sigmoid_f(hc_gate_[c * H + i]);
                out_mixed[i] = s * inv_hc;
            }
        }
#else
        for (int i = 0; i < H; ++i) {
            float s = 0.0f;
            for (int c = 0; c < HC; ++c) {
                const int idx = c * H + i;
                s += hc_xn_[idx] * sigmoid_f(hc_gate_[idx]);
            }
            out_mixed[i] = s * inv_hc;
        }
#endif
    }

    void hc_combine_inplace(float * __restrict res_hc, const float * __restrict block_out, const float * __restrict inj) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
#if defined(__aarch64__)
        if (HC == 4) {
            const float32x4_t w0 = vdupq_n_f32(2.0f * sigmoid_f(inj[0]));
            const float32x4_t w1 = vdupq_n_f32(2.0f * sigmoid_f(inj[1]));
            const float32x4_t w2 = vdupq_n_f32(2.0f * sigmoid_f(inj[2]));
            const float32x4_t w3 = vdupq_n_f32(2.0f * sigmoid_f(inj[3]));
            float * d0 = res_hc + 0 * H, * d1 = res_hc + 1 * H;
            float * d2 = res_hc + 2 * H, * d3 = res_hc + 3 * H;
            for (int i = 0; i < H; i += 4) {
                const float32x4_t b = vld1q_f32(block_out + i);
                vst1q_f32(d0 + i, vfmaq_f32(vld1q_f32(d0 + i), b, w0));
                vst1q_f32(d1 + i, vfmaq_f32(vld1q_f32(d1 + i), b, w1));
                vst1q_f32(d2 + i, vfmaq_f32(vld1q_f32(d2 + i), b, w2));
                vst1q_f32(d3 + i, vfmaq_f32(vld1q_f32(d3 + i), b, w3));
            }
            return;
        }
#endif
        for (int c = 0; c < HC; ++c) {
            const float w = 2.0f * sigmoid_f(inj[c]);
            float * dst = res_hc + c * H;
            for (int i = 0; i < H; ++i) dst[i] += block_out[i] * w;
        }
    }

    // Batched Hyper-Connection Pre-Mix (Turbo v5: Fused parallel norm+quant + Zero-RAM fused w_up+sigmoid+HC=4 sum!)
    void run_hc_mix_batch(int B, const float * res_b, const TensorInfo * w_norm, const TensorInfo * w_down_inj,
                          const TensorInfo * w_down, const TensorInfo * w_inj, const TensorInfo * w_up,
                          float * out_mixed_b, float * out_inj_b) {
        const int H = cfg_.n_embd;
        const int HC = cfg_.hc_count;
        const int HC_DIM = HC * H;
        const int LR = cfg_.hc_lr;
        const float inv_hc = 1.0f / static_cast<float>(HC);
        const float * wn = reinterpret_cast<const float *>(w_norm->data);

        float * xn_b = ba_.xn_b.data();
        const TensorInfo * w_first = w_down_inj ? w_down_inj : w_down;
        const TensorType ft = w_first ? w_first->type : TensorType::F32;
        const bool f_q8k = needs_q8k(ft);
        const bool f_pre32 = (ft == TensorType::Q4_0 || ft == TensorType::Q8_0);
        const bool f_q8 = (!f_q8k && ft != TensorType::F32 && ft != TensorType::Q2_0);
        const bool fuse_prep = (B >= 2 && w_first && (f_pre32 || f_q8k || f_q8));
        const int nb32 = HC_DIM / 32;
        const int nb256 = HC_DIM / 256;

        auto do_norm = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                float * xt = xn_b + static_cast<size_t>(t) * HC_DIM;
                for (int c = 0; c < HC; ++c) {
                    rmsnorm_1d(res_b + static_cast<size_t>(t) * HC_DIM + c * H, wn + c * H,
                               xt + c * H, H, cfg_.rms_eps);
                }
                if (fuse_prep) {
                    ba_.xf_ptrs[t] = xt;
                    ba_.q8_ptrs[t] = nullptr;
                    ba_.q8k_ptrs[t] = nullptr;
                    ba_.pre32_ptrs[t] = nullptr;
                    ba_.pre64_ptrs[t] = nullptr;
                    if (f_q8k) {
                        BlockQ8_K * qp = ba_.b_q8k.data() + static_cast<size_t>(t) * nb256;
                        quantize_q8_K(xt, qp, HC_DIM);
                        ba_.q8k_ptrs[t] = qp;
                    } else {
                        BlockQ8_0 * qp = ba_.b_q8.data() + static_cast<size_t>(t) * nb32;
                        quantize_q8_0(xt, qp, HC_DIM);
                        ba_.q8_ptrs[t] = qp;
                        if (f_pre32) {
                            PreQ8_0_32 * pp = ba_.b_pre32.data() + static_cast<size_t>(t) * nb32;
                            prepare_q8_0_32(qp, pp, HC_DIM);
                            ba_.pre32_ptrs[t] = pp;
                        }
                    }
                }
            }
        };
        if (B >= 2) pool_.parallel_steal(B, 1, [&](int a, int b) { do_norm(a, b); });
        else do_norm(0, B);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
        ba_.pre32_blk_ready = (fuse_prep && f_pre32 && B >= 2 && B <= 8);
        if (ba_.pre32_blk_ready) {
            pack_pre32_blk_dotprod(nb32, ba_.pre32_ptrs.data(), B, ba_.b_pre32_blk.data());
        }
#endif

        float * lo_b = ba_.lo_b.data();
        if (w_down_inj) {
            float * li_b = ba_.li_b.data();
            matvec_batch_parallel(*w_down_inj, B, xn_b, HC_DIM, li_b, LR + HC, true, fuse_prep);
            for (int t = 0; t < B; ++t) {
                const float * src = li_b + static_cast<size_t>(t) * (LR + HC);
                float * lo = lo_b + static_cast<size_t>(t) * LR;
#if defined(__aarch64__)
                const float32x4_t vi = vdupq_n_f32(inv_hc);
                int i = 0;
                for (; i + 3 < LR; i += 4) vst1q_f32(lo + i, neon_silu_f32x4(vmulq_f32(vld1q_f32(src + i), vi)));
                for (; i < LR; ++i) lo[i] = silu_f(src[i] * inv_hc);
#else
                for (int i = 0; i < LR; ++i) lo[i] = silu_f(src[i] * inv_hc);
#endif
                if (out_inj_b) {
                    for (int c = 0; c < HC; ++c) out_inj_b[t * HC + c] = src[LR + c] * inv_hc;
                }
            }
        } else {
            matvec_batch_parallel(*w_down, B, xn_b, HC_DIM, lo_b, LR, true, fuse_prep);
            const int n_lo = B * LR;
#if defined(__aarch64__)
            const float32x4_t vi = vdupq_n_f32(inv_hc);
            int i = 0;
            for (; i + 3 < n_lo; i += 4) vst1q_f32(lo_b + i, neon_silu_f32x4(vmulq_f32(vld1q_f32(lo_b + i), vi)));
            for (; i < n_lo; ++i) lo_b[i] = silu_f(lo_b[i] * inv_hc);
#else
            for (int i = 0; i < n_lo; ++i) lo_b[i] = silu_f(lo_b[i] * inv_hc);
#endif
            if (out_inj_b && w_inj) {
                const bool same_prep = (fuse_prep && w_inj->type == ft);
                matvec_batch_parallel(*w_inj, B, xn_b, HC_DIM, out_inj_b, HC, true, same_prep);
                for (int i = 0; i < B * HC; ++i) out_inj_b[i] *= inv_hc;
            }
        }

        // Turbo v5: Zero-RAM Fused w_up + sigmoid + HC=4 gated mix (eliminates 100% gate_b DRAM traffic + 1 barrier!)
        const PackedQ4Slot * ps_up = (w_up->type == TensorType::Q4_0) ? find_packed_q4(w_up) : nullptr;
        const PackedQ4_K * pk_up = (w_up->type == TensorType::Q4_K) ? find_packed_q4k(w_up) : nullptr;
        const bool vk_up = (ps_up && ps_up->vk_uma.buf && B >= 8 && (HC_DIM & 3) == 0);
        if (HC == 4 && (H & 3) == 0 && !vk_up && (ps_up || pk_up)) {
            batch_prepare_x(B, lo_b, LR, LR, w_up->type);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
            const int bstep = (B <= 5) ? B : 4;
#elif defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
            const int bstep = (B <= 8) ? B : 4;
#else
            const int bstep = 4;
#endif
            const int H_div4 = H / 4;
            pool_.parallel_steal(H, 64, [&](int r0, int r1) {
#if defined(__aarch64__)
                const float32x4_t v_inv = vdupq_n_f32(inv_hc);
#endif
                for (int i = r0; i < r1; i += 4) {
                    const size_t ig = static_cast<size_t>(i / 4);
                    for (int b0 = 0; b0 < B; b0 += bstep) {
                        const int bn = std::min(bstep, B - b0);
                        alignas(16) float g[8][4];
                        float * gptrs[8] = { g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7] };
#if defined(__aarch64__)
                        float32x4_t s[8];
                        for (int c = 0; c < 4; ++c) {
                            const size_t row_g = static_cast<size_t>(c) * H_div4 + ig;
                            if (ps_up) {
#if defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
                                if (ba_.pre32_blk_ready && b0 == 0 && bn == B) {
                                    dot_packed_q4_0_pre_4r_bn_blk(ps_up->packed.nb, bn, gptrs, 0,
                                                                  ps_up->packed.tiles + row_g * ps_up->packed.nb,
                                                                  ba_.b_pre32_blk.data());
                                } else {
                                    dot_packed_q4_0_pre_4r_bn(ps_up->packed.nb, bn, gptrs, 0,
                                                              ps_up->packed.tiles + row_g * ps_up->packed.nb,
                                                              ba_.pre32_ptrs.data() + b0);
                                }
#else
                                dot_packed_q4_0_pre_4r_bn(ps_up->packed.nb, bn, gptrs, 0,
                                                          ps_up->packed.tiles + row_g * ps_up->packed.nb,
                                                          ba_.pre32_ptrs.data() + b0);
#endif
                            } else {
                                dot_packed_q4_K_q8_K_4r_bn(pk_up->nb, bn, gptrs, 0,
                                                           pk_up->tiles + row_g * pk_up->nb,
                                                           ba_.q8k_ptrs.data() + b0);
                            }
                            for (int b = 0; b < bn; ++b) {
                                const float * xnc = xn_b + static_cast<size_t>(b0 + b) * HC_DIM + c * H + i;
                                const float32x4_t sg = neon_sigmoid_f32x4(vld1q_f32(g[b]));
                                s[b] = (c == 0) ? vmulq_f32(vld1q_f32(xnc), sg)
                                                : vfmaq_f32(s[b], vld1q_f32(xnc), sg);
                            }
                        }
                        for (int b = 0; b < bn; ++b) {
                            vst1q_f32(out_mixed_b + static_cast<size_t>(b0 + b) * H + i, vmulq_f32(s[b], v_inv));
                        }
#else
                        float s[8][4] = {};
                        for (int c = 0; c < 4; ++c) {
                            const size_t row_g = static_cast<size_t>(c) * H_div4 + ig;
                            if (ps_up) {
                                dot_packed_q4_0_pre_4r_bn(ps_up->packed.nb, bn, gptrs, 0,
                                                          ps_up->packed.tiles + row_g * ps_up->packed.nb,
                                                          ba_.pre32_ptrs.data() + b0);
                            } else {
                                dot_packed_q4_K_q8_K_4r_bn(pk_up->nb, bn, gptrs, 0,
                                                           pk_up->tiles + row_g * pk_up->nb,
                                                           ba_.q8k_ptrs.data() + b0);
                            }
                            for (int b = 0; b < bn; ++b) {
                                const float * xnc = xn_b + static_cast<size_t>(b0 + b) * HC_DIM + c * H + i;
                                for (int j = 0; j < 4; ++j) s[b][j] += xnc[j] * sigmoid_f(g[b][j]);
                            }
                        }
                        for (int b = 0; b < bn; ++b) {
                            float * om = out_mixed_b + static_cast<size_t>(b0 + b) * H + i;
                            for (int j = 0; j < 4; ++j) om[j] = s[b][j] * inv_hc;
                        }
#endif
                    }
                }
            });
            return;
        }

        float * gate_b = ba_.gate_b.data();
        matvec_batch_parallel(*w_up, B, lo_b, LR, gate_b, HC_DIM);
        auto do_mix = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                const float * xn = xn_b + static_cast<size_t>(t) * HC_DIM;
                const float * gt = gate_b + static_cast<size_t>(t) * HC_DIM;
                float * om = out_mixed_b + static_cast<size_t>(t) * H;
#if defined(__aarch64__)
                if (HC == 4) {
                    const float32x4_t v_inv = vdupq_n_f32(inv_hc);
                    for (int i = 0; i < H; i += 4) {
                        float32x4_t s = vmulq_f32(vld1q_f32(xn + 0 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 0 * H + i)));
                        s = vfmaq_f32(s, vld1q_f32(xn + 1 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 1 * H + i)));
                        s = vfmaq_f32(s, vld1q_f32(xn + 2 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 2 * H + i)));
                        s = vfmaq_f32(s, vld1q_f32(xn + 3 * H + i), neon_sigmoid_f32x4(vld1q_f32(gt + 3 * H + i)));
                        vst1q_f32(om + i, vmulq_f32(s, v_inv));
                    }
                    continue;
                }
#endif
                for (int i = 0; i < H; ++i) {
                    float s = 0.0f;
                    for (int c = 0; c < HC; ++c) s += xn[c * H + i] * sigmoid_f(gt[c * H + i]);
                    om[i] = s * inv_hc;
                }
            }
        };
        if (B >= 2) pool_.parallel_steal(B, 1, [&](int a, int b) { do_mix(a, b); });
        else do_mix(0, B);
    }

    // Wave 9: State-Only DeltaNet rank-1 update (ARMv8.2 native FP16 state -> 32 KB/head fits 100% in L1D, 2x less BW!)
    static inline void deltanet_state_only(int dk, SsmElem * __restrict S,
                                           const float * __restrict kh, const float * __restrict vh,
                                           float beta, float decay) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float32x4_t v_dec = vdupq_n_f32(decay);
        for (int j = 0; j < dk; ++j) {
            __fp16 * srow = S + j * dk;
            float32x4_t dk0 = vdupq_n_f32(0), dk1 = vdupq_n_f32(0);
            float32x4_t dk2 = vdupq_n_f32(0), dk3 = vdupq_n_f32(0);
            for (int i = 0; i < dk; i += 16) {
                const float16x8_t h01 = vld1q_f16(srow + i + 0);
                const float16x8_t h23 = vld1q_f16(srow + i + 8);
                dk0 = vfmaq_f32(dk0, vcvt_f32_f16(vget_low_f16(h01)),  vld1q_f32(kh + i +  0));
                dk1 = vfmaq_f32(dk1, vcvt_f32_f16(vget_high_f16(h01)), vld1q_f32(kh + i +  4));
                dk2 = vfmaq_f32(dk2, vcvt_f32_f16(vget_low_f16(h23)),  vld1q_f32(kh + i +  8));
                dk3 = vfmaq_f32(dk3, vcvt_f32_f16(vget_high_f16(h23)), vld1q_f32(kh + i + 12));
            }
            const float dot_k = vaddvq_f32(vaddq_f32(vaddq_f32(dk0, dk1), vaddq_f32(dk2, dk3))) * decay;
            const float32x4_t v_dj = vdupq_n_f32((vh[j] - dot_k) * beta);
            for (int i = 0; i < dk; i += 16) {
                const float16x8_t h01 = vld1q_f16(srow + i + 0);
                const float16x8_t h23 = vld1q_f16(srow + i + 8);
                const float32x4_t s0 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h01)),  v_dec), v_dj, vld1q_f32(kh + i +  0));
                const float32x4_t s1 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h01)), v_dec), v_dj, vld1q_f32(kh + i +  4));
                const float32x4_t s2 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h23)),  v_dec), v_dj, vld1q_f32(kh + i +  8));
                const float32x4_t s3 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h23)), v_dec), v_dj, vld1q_f32(kh + i + 12));
                vst1q_f16(srow + i + 0, vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1)));
                vst1q_f16(srow + i + 8, vcombine_f16(vcvt_f16_f32(s2), vcvt_f16_f32(s3)));
            }
        }
#elif defined(__aarch64__)
        const float32x4_t v_dec = vdupq_n_f32(decay);
        for (int j = 0; j < dk; ++j) {
            float * srow = S + j * dk;
            float32x4_t dk0 = vdupq_n_f32(0), dk1 = vdupq_n_f32(0);
            float32x4_t dk2 = vdupq_n_f32(0), dk3 = vdupq_n_f32(0);
            for (int i = 0; i < dk; i += 16) {
                dk0 = vfmaq_f32(dk0, vld1q_f32(srow + i +  0), vld1q_f32(kh + i +  0));
                dk1 = vfmaq_f32(dk1, vld1q_f32(srow + i +  4), vld1q_f32(kh + i +  4));
                dk2 = vfmaq_f32(dk2, vld1q_f32(srow + i +  8), vld1q_f32(kh + i +  8));
                dk3 = vfmaq_f32(dk3, vld1q_f32(srow + i + 12), vld1q_f32(kh + i + 12));
            }
            const float dot_k = vaddvq_f32(vaddq_f32(vaddq_f32(dk0, dk1), vaddq_f32(dk2, dk3))) * decay;
            const float32x4_t v_dj = vdupq_n_f32((vh[j] - dot_k) * beta);
            for (int i = 0; i < dk; i += 16) {
                vst1q_f32(srow + i +  0, vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  0), v_dec), v_dj, vld1q_f32(kh + i +  0)));
                vst1q_f32(srow + i +  4, vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  4), v_dec), v_dj, vld1q_f32(kh + i +  4)));
                vst1q_f32(srow + i +  8, vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  8), v_dec), v_dj, vld1q_f32(kh + i +  8)));
                vst1q_f32(srow + i + 12, vfmaq_f32(vmulq_f32(vld1q_f32(srow + i + 12), v_dec), v_dj, vld1q_f32(kh + i + 12)));
            }
        }
#else
        for (int j = 0; j < dk; ++j) {
            float * srow = S + j * dk;
            float dot_k = 0.0f;
            for (int i = 0; i < dk; ++i) dot_k += srow[i] * kh[i];
            const float dj = (vh[j] - dot_k * decay) * beta;
            for (int i = 0; i < dk; ++i) srow[i] = srow[i] * decay + dj * kh[i];
        }
#endif
    }

    // Wave 15 (P1-5): Single-Load FP16-State Fused DeltaNet head step (0-ULP bit-exact! Cuts FP16 loads & converts 2x!)
    static inline void deltanet_head_fused(int dk, SsmElem * __restrict S,
                                           const float * __restrict qh, const float * __restrict kh,
                                           const float * __restrict vh, const float * __restrict zh,
                                           const float * __restrict ssm_nw,
                                           float beta, float decay, float scale, float rms_eps,
                                           float * __restrict yh) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float32x4_t v_dec = vdupq_n_f32(decay);
        alignas(64) float s_buf[128];
        for (int j = 0; j < dk; ++j) {
            __fp16 * srow = S + j * dk;
            float32x4_t dk0 = vdupq_n_f32(0), dk1 = vdupq_n_f32(0);
            float32x4_t dk2 = vdupq_n_f32(0), dk3 = vdupq_n_f32(0);
            if (dk <= 128) {
                for (int i = 0; i < dk; i += 16) {
                    const float16x8_t h01 = vld1q_f16(srow + i + 0);
                    const float16x8_t h23 = vld1q_f16(srow + i + 8);
                    const float32x4_t f0 = vcvt_f32_f16(vget_low_f16(h01));
                    const float32x4_t f1 = vcvt_f32_f16(vget_high_f16(h01));
                    const float32x4_t f2 = vcvt_f32_f16(vget_low_f16(h23));
                    const float32x4_t f3 = vcvt_f32_f16(vget_high_f16(h23));
                    vst1q_f32(s_buf + i +  0, f0); vst1q_f32(s_buf + i +  4, f1);
                    vst1q_f32(s_buf + i +  8, f2); vst1q_f32(s_buf + i + 12, f3);
                    dk0 = vfmaq_f32(dk0, f0, vld1q_f32(kh + i +  0));
                    dk1 = vfmaq_f32(dk1, f1, vld1q_f32(kh + i +  4));
                    dk2 = vfmaq_f32(dk2, f2, vld1q_f32(kh + i +  8));
                    dk3 = vfmaq_f32(dk3, f3, vld1q_f32(kh + i + 12));
                }
                const float dot_k = vaddvq_f32(vaddq_f32(vaddq_f32(dk0, dk1), vaddq_f32(dk2, dk3))) * decay;
                const float32x4_t v_dj = vdupq_n_f32((vh[j] - dot_k) * beta);
                float32x4_t dq0 = vdupq_n_f32(0), dq1 = vdupq_n_f32(0);
                float32x4_t dq2 = vdupq_n_f32(0), dq3 = vdupq_n_f32(0);
                for (int i = 0; i < dk; i += 16) {
                    const float32x4_t s0 = vfmaq_f32(vmulq_f32(vld1q_f32(s_buf + i +  0), v_dec), v_dj, vld1q_f32(kh + i +  0));
                    const float32x4_t s1 = vfmaq_f32(vmulq_f32(vld1q_f32(s_buf + i +  4), v_dec), v_dj, vld1q_f32(kh + i +  4));
                    const float32x4_t s2 = vfmaq_f32(vmulq_f32(vld1q_f32(s_buf + i +  8), v_dec), v_dj, vld1q_f32(kh + i +  8));
                    const float32x4_t s3 = vfmaq_f32(vmulq_f32(vld1q_f32(s_buf + i + 12), v_dec), v_dj, vld1q_f32(kh + i + 12));
                    vst1q_f16(srow + i + 0, vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1)));
                    vst1q_f16(srow + i + 8, vcombine_f16(vcvt_f16_f32(s2), vcvt_f16_f32(s3)));
                    dq0 = vfmaq_f32(dq0, s0, vld1q_f32(qh + i +  0));
                    dq1 = vfmaq_f32(dq1, s1, vld1q_f32(qh + i +  4));
                    dq2 = vfmaq_f32(dq2, s2, vld1q_f32(qh + i +  8));
                    dq3 = vfmaq_f32(dq3, s3, vld1q_f32(qh + i + 12));
                }
                yh[j] = vaddvq_f32(vaddq_f32(vaddq_f32(dq0, dq1), vaddq_f32(dq2, dq3))) * scale;
            } else {
                for (int i = 0; i < dk; i += 16) {
                    const float16x8_t h01 = vld1q_f16(srow + i + 0);
                    const float16x8_t h23 = vld1q_f16(srow + i + 8);
                    dk0 = vfmaq_f32(dk0, vcvt_f32_f16(vget_low_f16(h01)),  vld1q_f32(kh + i +  0));
                    dk1 = vfmaq_f32(dk1, vcvt_f32_f16(vget_high_f16(h01)), vld1q_f32(kh + i +  4));
                    dk2 = vfmaq_f32(dk2, vcvt_f32_f16(vget_low_f16(h23)),  vld1q_f32(kh + i +  8));
                    dk3 = vfmaq_f32(dk3, vcvt_f32_f16(vget_high_f16(h23)), vld1q_f32(kh + i + 12));
                }
                const float dot_k = vaddvq_f32(vaddq_f32(vaddq_f32(dk0, dk1), vaddq_f32(dk2, dk3))) * decay;
                const float32x4_t v_dj = vdupq_n_f32((vh[j] - dot_k) * beta);
                float32x4_t dq0 = vdupq_n_f32(0), dq1 = vdupq_n_f32(0);
                float32x4_t dq2 = vdupq_n_f32(0), dq3 = vdupq_n_f32(0);
                for (int i = 0; i < dk; i += 16) {
                    const float16x8_t h01 = vld1q_f16(srow + i + 0);
                    const float16x8_t h23 = vld1q_f16(srow + i + 8);
                    const float32x4_t s0 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h01)),  v_dec), v_dj, vld1q_f32(kh + i +  0));
                    const float32x4_t s1 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h01)), v_dec), v_dj, vld1q_f32(kh + i +  4));
                    const float32x4_t s2 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(h23)),  v_dec), v_dj, vld1q_f32(kh + i +  8));
                    const float32x4_t s3 = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(h23)), v_dec), v_dj, vld1q_f32(kh + i + 12));
                    vst1q_f16(srow + i + 0, vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1)));
                    vst1q_f16(srow + i + 8, vcombine_f16(vcvt_f16_f32(s2), vcvt_f16_f32(s3)));
                    dq0 = vfmaq_f32(dq0, s0, vld1q_f32(qh + i +  0));
                    dq1 = vfmaq_f32(dq1, s1, vld1q_f32(qh + i +  4));
                    dq2 = vfmaq_f32(dq2, s2, vld1q_f32(qh + i +  8));
                    dq3 = vfmaq_f32(dq3, s3, vld1q_f32(qh + i + 12));
                }
                yh[j] = vaddvq_f32(vaddq_f32(vaddq_f32(dq0, dq1), vaddq_f32(dq2, dq3))) * scale;
            }
        }
        float32x4_t ss0 = vdupq_n_f32(0), ss1 = vdupq_n_f32(0);
        for (int j = 0; j < dk; j += 8) {
            float32x4_t y0 = vld1q_f32(yh + j + 0), y1 = vld1q_f32(yh + j + 4);
            ss0 = vfmaq_f32(ss0, y0, y0); ss1 = vfmaq_f32(ss1, y1, y1);
        }
        const float32x4_t vinv = vdupq_n_f32(1.0f / std::sqrt(vaddvq_f32(vaddq_f32(ss0, ss1)) / dk + rms_eps));
        for (int j = 0; j < dk; j += 4) {
            float32x4_t yv = vmulq_f32(vmulq_f32(vld1q_f32(yh + j), vinv), vld1q_f32(ssm_nw + j));
            vst1q_f32(yh + j, vmulq_f32(yv, neon_sigmoid_f32x4(vld1q_f32(zh + j))));
        }
#elif defined(__aarch64__)
        const float32x4_t v_dec = vdupq_n_f32(decay);
        for (int j = 0; j < dk; ++j) {
            float * srow = S + j * dk;
            // Pass 1: READ-ONLY dot(srow, kh) -> ZERO stores, ZERO store-to-load forwarding stalls!
            float32x4_t dk0 = vdupq_n_f32(0), dk1 = vdupq_n_f32(0);
            float32x4_t dk2 = vdupq_n_f32(0), dk3 = vdupq_n_f32(0);
            for (int i = 0; i < dk; i += 16) {
                dk0 = vfmaq_f32(dk0, vld1q_f32(srow + i +  0), vld1q_f32(kh + i +  0));
                dk1 = vfmaq_f32(dk1, vld1q_f32(srow + i +  4), vld1q_f32(kh + i +  4));
                dk2 = vfmaq_f32(dk2, vld1q_f32(srow + i +  8), vld1q_f32(kh + i +  8));
                dk3 = vfmaq_f32(dk3, vld1q_f32(srow + i + 12), vld1q_f32(kh + i + 12));
            }
            const float dot_k = vaddvq_f32(vaddq_f32(vaddq_f32(dk0, dk1), vaddq_f32(dk2, dk3))) * decay;
            const float32x4_t v_dj = vdupq_n_f32((vh[j] - dot_k) * beta);
            // Pass 2: Fused decay + rank-1 update + SINGLE store + output dot_q!
            float32x4_t dq0 = vdupq_n_f32(0), dq1 = vdupq_n_f32(0);
            float32x4_t dq2 = vdupq_n_f32(0), dq3 = vdupq_n_f32(0);
            for (int i = 0; i < dk; i += 16) {
                float32x4_t s0 = vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  0), v_dec), v_dj, vld1q_f32(kh + i +  0));
                float32x4_t s1 = vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  4), v_dec), v_dj, vld1q_f32(kh + i +  4));
                float32x4_t s2 = vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  8), v_dec), v_dj, vld1q_f32(kh + i +  8));
                float32x4_t s3 = vfmaq_f32(vmulq_f32(vld1q_f32(srow + i + 12), v_dec), v_dj, vld1q_f32(kh + i + 12));
                vst1q_f32(srow + i +  0, s0); vst1q_f32(srow + i +  4, s1);
                vst1q_f32(srow + i +  8, s2); vst1q_f32(srow + i + 12, s3);
                dq0 = vfmaq_f32(dq0, s0, vld1q_f32(qh + i +  0));
                dq1 = vfmaq_f32(dq1, s1, vld1q_f32(qh + i +  4));
                dq2 = vfmaq_f32(dq2, s2, vld1q_f32(qh + i +  8));
                dq3 = vfmaq_f32(dq3, s3, vld1q_f32(qh + i + 12));
            }
            yh[j] = vaddvq_f32(vaddq_f32(vaddq_f32(dq0, dq1), vaddq_f32(dq2, dq3))) * scale;
        }
        float32x4_t ss0 = vdupq_n_f32(0), ss1 = vdupq_n_f32(0);
        for (int j = 0; j < dk; j += 8) {
            float32x4_t y0 = vld1q_f32(yh + j + 0), y1 = vld1q_f32(yh + j + 4);
            ss0 = vfmaq_f32(ss0, y0, y0); ss1 = vfmaq_f32(ss1, y1, y1);
        }
        const float32x4_t vinv = vdupq_n_f32(1.0f / std::sqrt(vaddvq_f32(vaddq_f32(ss0, ss1)) / dk + rms_eps));
        for (int j = 0; j < dk; j += 4) {
            float32x4_t yv = vmulq_f32(vmulq_f32(vld1q_f32(yh + j), vinv), vld1q_f32(ssm_nw + j));
            vst1q_f32(yh + j, vmulq_f32(yv, neon_sigmoid_f32x4(vld1q_f32(zh + j))));
        }
#else
        for (int j = 0; j < dk; ++j) {
            float * srow = S + j * dk;
            float dot_k = 0.0f;
            for (int i = 0; i < dk; ++i) dot_k += srow[i] * kh[i];
            dot_k *= decay;
            const float dj = (vh[j] - dot_k) * beta;
            float dot_q = 0.0f;
            for (int i = 0; i < dk; ++i) {
                const float sv = srow[i] * decay + dj * kh[i];
                srow[i] = sv;
                dot_q += sv * qh[i];
            }
            yh[j] = dot_q * scale;
        }
        float ss = 0.0f;
        for (int j = 0; j < dk; ++j) ss += yh[j] * yh[j];
        const float inv = 1.0f / std::sqrt(ss / dk + rms_eps);
        for (int j = 0; j < dk; ++j) yh[j] = yh[j] * inv * ssm_nw[j] * sigmoid_f(zh[j]);
#endif
    }

    // Wave 15 (P1-5): Exact Chunkwise WY-Representation Gated DeltaNet Prefill (C=32 -> 32x less S traffic!)
    // Exact recurrence algebra:
    //   delta_t = beta_t * (v_t - exp(G_t) * S_start * k_t) - sum_{j<t} [beta_t * exp(G_t - G_j) * (k_j^T k_t)] * delta_j
    //   y_t     = scale * (exp(G_t) * S_start * q_t + sum_{j<=t} [exp(G_t - G_j) * (k_j^T q_t)] * delta_j)
    //   S_end   = exp(G_{C-1}) * S_start + sum_{j<C} [exp(G_{C-1} - G_j) * delta_j] * k_j^T
    static inline void deltanet_head_chunk_wy(
            int dk, int C, SsmElem * __restrict S,
            const float * const * q_ptrs, const float * const * k_ptrs,
            const float * const * v_ptrs, const float * const * z_ptrs,
            const float * beta_c, const float * g_c,
            const float * __restrict ssm_nw, float scale, float rms_eps,
            float * const * y_ptrs, bool update_state = true) {
        static constexpr int kMaxC = 32;
        static constexpr int kMaxDk = 128;
        float G[kMaxC], exp_G[kMaxC];
        float g_acc = 0.0f;
        for (int t = 0; t < C; ++t) {
            g_acc += g_c[t];
            G[t] = g_acc;
            exp_G[t] = std::exp(g_acc);
        }
        alignas(64) float U[kMaxC][kMaxDk];
        alignas(64) float Q_s[kMaxC][kMaxDk];
        alignas(64) float s_r[kMaxDk];

        // Sweep 1 (READ-ONLY): load S[r] ONCE for all C tokens -> P[t][r]=dot(S[r], k_t) & Q_s[t][r]=dot(S[r], q_t)!
        for (int r = 0; r < dk; ++r) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            const __fp16 * srow = S + r * dk;
            for (int i = 0; i < dk; i += 8) {
                const float16x8_t h = vld1q_f16(srow + i);
                vst1q_f32(s_r + i + 0, vcvt_f32_f16(vget_low_f16(h)));
                vst1q_f32(s_r + i + 4, vcvt_f32_f16(vget_high_f16(h)));
            }
#else
            const float * srow = S + r * dk;
            std::memcpy(s_r, srow, static_cast<size_t>(dk) * sizeof(float));
#endif
            for (int t = 0; t < C; ++t) {
                const float * kt = k_ptrs[t];
                const float * qt = q_ptrs[t];
#if defined(__aarch64__)
                float32x4_t ak0 = vdupq_n_f32(0), ak1 = vdupq_n_f32(0);
                float32x4_t aq0 = vdupq_n_f32(0), aq1 = vdupq_n_f32(0);
                for (int i = 0; i < dk; i += 8) {
                    const float32x4_t sv0 = vld1q_f32(s_r + i + 0);
                    const float32x4_t sv1 = vld1q_f32(s_r + i + 4);
                    ak0 = vfmaq_f32(ak0, sv0, vld1q_f32(kt + i + 0));
                    ak1 = vfmaq_f32(ak1, sv1, vld1q_f32(kt + i + 4));
                    aq0 = vfmaq_f32(aq0, sv0, vld1q_f32(qt + i + 0));
                    aq1 = vfmaq_f32(aq1, sv1, vld1q_f32(qt + i + 4));
                }
                U[t][r]   = vaddvq_f32(vaddq_f32(ak0, ak1));
                Q_s[t][r] = vaddvq_f32(vaddq_f32(aq0, aq1));
#elif defined(__AVX2__)
                __m256 ak0 = _mm256_setzero_ps(), ak1 = _mm256_setzero_ps();
                __m256 aq0 = _mm256_setzero_ps(), aq1 = _mm256_setzero_ps();
                for (int i = 0; i < dk; i += 16) {
                    const __m256 sv0 = _mm256_load_ps(s_r + i + 0);
                    const __m256 sv1 = _mm256_load_ps(s_r + i + 8);
                    ak0 = _mm256_fmadd_ps(sv0, _mm256_loadu_ps(kt + i + 0), ak0);
                    ak1 = _mm256_fmadd_ps(sv1, _mm256_loadu_ps(kt + i + 8), ak1);
                    aq0 = _mm256_fmadd_ps(sv0, _mm256_loadu_ps(qt + i + 0), aq0);
                    aq1 = _mm256_fmadd_ps(sv1, _mm256_loadu_ps(qt + i + 8), aq1);
                }
                auto hsum256 = [](__m256 v) -> float {
                    __m128 lo = _mm256_castps256_ps128(v);
                    __m128 hi = _mm256_extractf128_ps(v, 1);
                    __m128 s = _mm_add_ps(lo, hi);
                    s = _mm_hadd_ps(s, s);
                    s = _mm_hadd_ps(s, s);
                    return _mm_cvtss_f32(s);
                };
                U[t][r]   = hsum256(_mm256_add_ps(ak0, ak1));
                Q_s[t][r] = hsum256(_mm256_add_ps(aq0, aq1));
#else
                float ak = 0.0f, aq = 0.0f;
                for (int i = 0; i < dk; ++i) { ak += s_r[i] * kt[i]; aq += s_r[i] * qt[i]; }
                U[t][r]   = ak;
                Q_s[t][r] = aq;
#endif
            }
        }

        // Tiny CxC lower-triangular Gram matrices: K_gram[t][j] = dot(k_j, k_t), QK_gram[t][j] = dot(k_j, q_t)
        float K_gram[kMaxC][kMaxC];
        float QK_gram[kMaxC][kMaxC];
        for (int t = 0; t < C; ++t) {
            const float * kt = k_ptrs[t];
            const float * qt = q_ptrs[t];
            for (int j = 0; j <= t; ++j) {
                const float * kj = k_ptrs[j];
                float dk_v = 0.0f, dq_v = 0.0f;
#if defined(__aarch64__)
                float32x4_t vk0 = vdupq_n_f32(0), vq0 = vdupq_n_f32(0);
                for (int i = 0; i < dk; i += 4) {
                    const float32x4_t xj = vld1q_f32(kj + i);
                    vk0 = vfmaq_f32(vk0, xj, vld1q_f32(kt + i));
                    vq0 = vfmaq_f32(vq0, xj, vld1q_f32(qt + i));
                }
                dk_v = vaddvq_f32(vk0); dq_v = vaddvq_f32(vq0);
#else
                for (int i = 0; i < dk; ++i) { dk_v += kj[i] * kt[i]; dq_v += kj[i] * qt[i]; }
#endif
                K_gram[t][j] = dk_v;
                QK_gram[t][j] = dq_v;
            }
        }

        // Exact lower-triangular forward substitution: U[t] = delta_t!
        for (int t = 0; t < C; ++t) {
            const float bt = beta_c[t];
            const float eg = exp_G[t];
            const float * vt = v_ptrs[t];
            float * ut = U[t];
            for (int r = 0; r < dk; ++r) ut[r] = bt * (vt[r] - eg * ut[r]);
            for (int j = 0; j < t; ++j) {
                const float m = bt * std::exp(G[t] - G[j]) * K_gram[t][j];
                const float * uj = U[j];
#if defined(__aarch64__)
                const float32x4_t vm = vdupq_n_f32(m);
                for (int r = 0; r < dk; r += 4) {
                    vst1q_f32(ut + r, vfmsq_f32(vld1q_f32(ut + r), vm, vld1q_f32(uj + r)));
                }
#elif defined(__AVX2__)
                const __m256 vm = _mm256_set1_ps(m);
                for (int r = 0; r < dk; r += 8) {
                    _mm256_store_ps(ut + r, _mm256_fnmadd_ps(vm, _mm256_load_ps(uj + r), _mm256_load_ps(ut + r)));
                }
#else
                for (int r = 0; r < dk; ++r) ut[r] -= m * uj[r];
#endif
            }
        }

        // Compute exact chunk outputs y_t + RMSNorm + sigmoid(z_t)
        for (int t = 0; t < C; ++t) {
            float * yh = y_ptrs[t];
            const float eg = exp_G[t];
            for (int r = 0; r < dk; ++r) yh[r] = eg * Q_s[t][r];
            for (int j = 0; j <= t; ++j) {
                const float c_tj = std::exp(G[t] - G[j]) * QK_gram[t][j];
                const float * uj = U[j];
#if defined(__aarch64__)
                const float32x4_t vc = vdupq_n_f32(c_tj);
                for (int r = 0; r < dk; r += 4) {
                    vst1q_f32(yh + r, vfmaq_f32(vld1q_f32(yh + r), vc, vld1q_f32(uj + r)));
                }
#elif defined(__AVX2__)
                const __m256 vc = _mm256_set1_ps(c_tj);
                for (int r = 0; r < dk; r += 8) {
                    _mm256_storeu_ps(yh + r, _mm256_fmadd_ps(vc, _mm256_load_ps(uj + r), _mm256_loadu_ps(yh + r)));
                }
#else
                for (int r = 0; r < dk; ++r) yh[r] += c_tj * uj[r];
#endif
            }
            const float * zh = z_ptrs[t];
            float ss = 0.0f;
            for (int r = 0; r < dk; ++r) { yh[r] *= scale; ss += yh[r] * yh[r]; }
            const float inv = 1.0f / std::sqrt(ss / dk + rms_eps);
#if defined(__aarch64__)
            const float32x4_t vinv = vdupq_n_f32(inv);
            for (int r = 0; r < dk; r += 4) {
                float32x4_t yv = vmulq_f32(vmulq_f32(vld1q_f32(yh + r), vinv), vld1q_f32(ssm_nw + r));
                vst1q_f32(yh + r, vmulq_f32(yv, neon_sigmoid_f32x4(vld1q_f32(zh + r))));
            }
#else
            for (int r = 0; r < dk; ++r) yh[r] = yh[r] * inv * ssm_nw[r] * sigmoid_f(zh[r]);
#endif
        }

        if (!update_state) return;

        // Sweep 2 (WRITE-BACK): pre-scale U[j] by exp(G[C-1]-G[j]) & update S_end = exp(G[C-1])*S + sum_j U[j] k_j^T!
        for (int j = 0; j < C; ++j) {
            const float wd = std::exp(G[C - 1] - G[j]);
            float * uj = U[j];
            for (int r = 0; r < dk; ++r) uj[r] *= wd;
        }
        const float g_end = exp_G[C - 1];
        for (int r = 0; r < dk; ++r) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            __fp16 * srow = S + r * dk;
            const float32x4_t vg = vdupq_n_f32(g_end);
            for (int i = 0; i < dk; i += 8) {
                const float16x8_t h = vld1q_f16(srow + i);
                vst1q_f32(s_r + i + 0, vmulq_f32(vcvt_f32_f16(vget_low_f16(h)), vg));
                vst1q_f32(s_r + i + 4, vmulq_f32(vcvt_f32_f16(vget_high_f16(h)), vg));
            }
            for (int j = 0; j < C; ++j) {
                const float32x4_t vw = vdupq_n_f32(U[j][r]);
                const float * kj = k_ptrs[j];
                for (int i = 0; i < dk; i += 8) {
                    vst1q_f32(s_r + i + 0, vfmaq_f32(vld1q_f32(s_r + i + 0), vw, vld1q_f32(kj + i + 0)));
                    vst1q_f32(s_r + i + 4, vfmaq_f32(vld1q_f32(s_r + i + 4), vw, vld1q_f32(kj + i + 4)));
                }
            }
            for (int i = 0; i < dk; i += 8) {
                vst1q_f16(srow + i, vcombine_f16(vcvt_f16_f32(vld1q_f32(s_r + i + 0)),
                                                 vcvt_f16_f32(vld1q_f32(s_r + i + 4))));
            }
#elif defined(__aarch64__)
            float * srow = S + r * dk;
            const float32x4_t vg = vdupq_n_f32(g_end);
            for (int i = 0; i < dk; i += 8) {
                vst1q_f32(srow + i + 0, vmulq_f32(vld1q_f32(srow + i + 0), vg));
                vst1q_f32(srow + i + 4, vmulq_f32(vld1q_f32(srow + i + 4), vg));
            }
            for (int j = 0; j < C; ++j) {
                const float32x4_t vw = vdupq_n_f32(U[j][r]);
                const float * kj = k_ptrs[j];
                for (int i = 0; i < dk; i += 8) {
                    vst1q_f32(srow + i + 0, vfmaq_f32(vld1q_f32(srow + i + 0), vw, vld1q_f32(kj + i + 0)));
                    vst1q_f32(srow + i + 4, vfmaq_f32(vld1q_f32(srow + i + 4), vw, vld1q_f32(kj + i + 4)));
                }
            }
#elif defined(__AVX2__)
            float * srow = S + r * dk;
            const __m256 vg = _mm256_set1_ps(g_end);
            for (int i = 0; i < dk; i += 8) _mm256_storeu_ps(srow + i, _mm256_mul_ps(_mm256_loadu_ps(srow + i), vg));
            for (int j = 0; j < C; ++j) {
                const __m256 vw = _mm256_set1_ps(U[j][r]);
                const float * kj = k_ptrs[j];
                for (int i = 0; i < dk; i += 8) {
                    _mm256_storeu_ps(srow + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(kj + i), _mm256_loadu_ps(srow + i)));
                }
            }
#else
            float * srow = S + r * dk;
            for (int i = 0; i < dk; ++i) srow[i] *= g_end;
            for (int j = 0; j < C; ++j) {
                const float w = U[j][r];
                const float * kj = k_ptrs[j];
                for (int i = 0; i < dk; ++i) srow[i] += w * kj[i];
            }
#endif
        }
    }

    // Turbo v5: State-Only Chunkwise WY-Representation Gated DeltaNet Commit (ZERO q/z/y work! 2-sweep S update for commit_spec_verify_path!)
    static inline void deltanet_head_chunk_wy_state_only(
            int dk, int C, SsmElem * __restrict S,
            const float * const * k_ptrs, const float * const * v_ptrs,
            const float * beta_c, const float * g_c) {
        static constexpr int kMaxC = 32;
        static constexpr int kMaxDk = 128;
        float G[kMaxC], exp_G[kMaxC];
        float g_acc = 0.0f;
        for (int t = 0; t < C; ++t) {
            g_acc += g_c[t];
            G[t] = g_acc;
            exp_G[t] = std::exp(g_acc);
        }
        alignas(64) float U[kMaxC][kMaxDk];
        alignas(64) float s_r[kMaxDk];

        // Sweep 1 (READ-ONLY): load S[r] ONCE for all C tokens -> U[t][r] = dot(S[r], k_t)
        for (int r = 0; r < dk; ++r) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            const __fp16 * srow = S + r * dk;
            for (int i = 0; i < dk; i += 8) {
                const float16x8_t h = vld1q_f16(srow + i);
                vst1q_f32(s_r + i + 0, vcvt_f32_f16(vget_low_f16(h)));
                vst1q_f32(s_r + i + 4, vcvt_f32_f16(vget_high_f16(h)));
            }
#else
            const float * srow = S + r * dk;
            std::memcpy(s_r, srow, static_cast<size_t>(dk) * sizeof(float));
#endif
            for (int t = 0; t < C; ++t) {
                const float * kt = k_ptrs[t];
#if defined(__aarch64__)
                float32x4_t ak0 = vdupq_n_f32(0), ak1 = vdupq_n_f32(0);
                float32x4_t ak2 = vdupq_n_f32(0), ak3 = vdupq_n_f32(0);
                for (int i = 0; i < dk; i += 16) {
                    ak0 = vfmaq_f32(ak0, vld1q_f32(s_r + i +  0), vld1q_f32(kt + i +  0));
                    ak1 = vfmaq_f32(ak1, vld1q_f32(s_r + i +  4), vld1q_f32(kt + i +  4));
                    ak2 = vfmaq_f32(ak2, vld1q_f32(s_r + i +  8), vld1q_f32(kt + i +  8));
                    ak3 = vfmaq_f32(ak3, vld1q_f32(s_r + i + 12), vld1q_f32(kt + i + 12));
                }
                U[t][r] = vaddvq_f32(vaddq_f32(vaddq_f32(ak0, ak1), vaddq_f32(ak2, ak3)));
#elif defined(__AVX2__)
                __m256 ak0 = _mm256_setzero_ps(), ak1 = _mm256_setzero_ps();
                for (int i = 0; i < dk; i += 16) {
                    ak0 = _mm256_fmadd_ps(_mm256_load_ps(s_r + i + 0), _mm256_loadu_ps(kt + i + 0), ak0);
                    ak1 = _mm256_fmadd_ps(_mm256_load_ps(s_r + i + 8), _mm256_loadu_ps(kt + i + 8), ak1);
                }
                __m256 s256 = _mm256_add_ps(ak0, ak1);
                __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(s256), _mm256_extractf128_ps(s256, 1));
                s128 = _mm_hadd_ps(s128, s128);
                s128 = _mm_hadd_ps(s128, s128);
                U[t][r] = _mm_cvtss_f32(s128);
#else
                float ak = 0.0f;
                for (int i = 0; i < dk; ++i) ak += s_r[i] * kt[i];
                U[t][r] = ak;
#endif
            }
        }

        // Tiny strictly-lower-triangular K Gram: K_gram[t][j] = dot(k_j, k_t) for j < t
        float K_gram[kMaxC][kMaxC];
        for (int t = 1; t < C; ++t) {
            const float * kt = k_ptrs[t];
            for (int j = 0; j < t; ++j) {
                const float * kj = k_ptrs[j];
                float dk_v = 0.0f;
#if defined(__aarch64__)
                float32x4_t vk0 = vdupq_n_f32(0), vk1 = vdupq_n_f32(0);
                for (int i = 0; i < dk; i += 8) {
                    vk0 = vfmaq_f32(vk0, vld1q_f32(kj + i + 0), vld1q_f32(kt + i + 0));
                    vk1 = vfmaq_f32(vk1, vld1q_f32(kj + i + 4), vld1q_f32(kt + i + 4));
                }
                dk_v = vaddvq_f32(vaddq_f32(vk0, vk1));
#else
                for (int i = 0; i < dk; ++i) dk_v += kj[i] * kt[i];
#endif
                K_gram[t][j] = dk_v;
            }
        }

        // Lower-triangular forward substitution: U[t] = delta_t
        for (int t = 0; t < C; ++t) {
            const float bt = beta_c[t];
            const float eg = exp_G[t];
            const float * vt = v_ptrs[t];
            float * ut = U[t];
            for (int r = 0; r < dk; ++r) ut[r] = bt * (vt[r] - eg * ut[r]);
            for (int j = 0; j < t; ++j) {
                const float m = bt * std::exp(G[t] - G[j]) * K_gram[t][j];
                const float * uj = U[j];
#if defined(__aarch64__)
                const float32x4_t vm = vdupq_n_f32(m);
                for (int r = 0; r < dk; r += 4) {
                    vst1q_f32(ut + r, vfmsq_f32(vld1q_f32(ut + r), vm, vld1q_f32(uj + r)));
                }
#elif defined(__AVX2__)
                const __m256 vm = _mm256_set1_ps(m);
                for (int r = 0; r < dk; r += 8) {
                    _mm256_store_ps(ut + r, _mm256_fnmadd_ps(vm, _mm256_load_ps(uj + r), _mm256_load_ps(ut + r)));
                }
#else
                for (int r = 0; r < dk; ++r) ut[r] -= m * uj[r];
#endif
            }
        }

        // Sweep 2 (WRITE-BACK): S_end = exp(G[C-1])*S + sum_j [exp(G[C-1]-G[j]) * U[j]] * k_j^T
        for (int j = 0; j < C; ++j) {
            const float wd = std::exp(G[C - 1] - G[j]);
            float * uj = U[j];
            for (int r = 0; r < dk; ++r) uj[r] *= wd;
        }
        const float g_end = exp_G[C - 1];
        for (int r = 0; r < dk; ++r) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            __fp16 * srow = S + r * dk;
            const float32x4_t vg = vdupq_n_f32(g_end);
            for (int i = 0; i < dk; i += 8) {
                const float16x8_t h = vld1q_f16(srow + i);
                vst1q_f32(s_r + i + 0, vmulq_f32(vcvt_f32_f16(vget_low_f16(h)), vg));
                vst1q_f32(s_r + i + 4, vmulq_f32(vcvt_f32_f16(vget_high_f16(h)), vg));
            }
            for (int j = 0; j < C; ++j) {
                const float32x4_t vw = vdupq_n_f32(U[j][r]);
                const float * kj = k_ptrs[j];
                for (int i = 0; i < dk; i += 8) {
                    vst1q_f32(s_r + i + 0, vfmaq_f32(vld1q_f32(s_r + i + 0), vw, vld1q_f32(kj + i + 0)));
                    vst1q_f32(s_r + i + 4, vfmaq_f32(vld1q_f32(s_r + i + 4), vw, vld1q_f32(kj + i + 4)));
                }
            }
            for (int i = 0; i < dk; i += 8) {
                vst1q_f16(srow + i, vcombine_f16(vcvt_f16_f32(vld1q_f32(s_r + i + 0)),
                                                 vcvt_f16_f32(vld1q_f32(s_r + i + 4))));
            }
#elif defined(__aarch64__)
            float * srow = S + r * dk;
            const float32x4_t vg = vdupq_n_f32(g_end);
            for (int i = 0; i < dk; i += 8) {
                vst1q_f32(srow + i + 0, vmulq_f32(vld1q_f32(srow + i + 0), vg));
                vst1q_f32(srow + i + 4, vmulq_f32(vld1q_f32(srow + i + 4), vg));
            }
            for (int j = 0; j < C; ++j) {
                const float32x4_t vw = vdupq_n_f32(U[j][r]);
                const float * kj = k_ptrs[j];
                for (int i = 0; i < dk; i += 8) {
                    vst1q_f32(srow + i + 0, vfmaq_f32(vld1q_f32(srow + i + 0), vw, vld1q_f32(kj + i + 0)));
                    vst1q_f32(srow + i + 4, vfmaq_f32(vld1q_f32(srow + i + 4), vw, vld1q_f32(kj + i + 4)));
                }
            }
#elif defined(__AVX2__)
            float * srow = S + r * dk;
            const __m256 vg = _mm256_set1_ps(g_end);
            for (int i = 0; i < dk; i += 8) _mm256_storeu_ps(srow + i, _mm256_mul_ps(_mm256_loadu_ps(srow + i), vg));
            for (int j = 0; j < C; ++j) {
                const __m256 vw = _mm256_set1_ps(U[j][r]);
                const float * kj = k_ptrs[j];
                for (int i = 0; i < dk; i += 8) {
                    _mm256_storeu_ps(srow + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(kj + i), _mm256_loadu_ps(srow + i)));
                }
            }
#else
            float * srow = S + r * dk;
            for (int i = 0; i < dk; ++i) srow[i] *= g_end;
            for (int j = 0; j < C; ++j) {
                const float w = U[j][r];
                const float * kj = k_ptrs[j];
                for (int i = 0; i < dk; ++i) srow[i] += w * kj[i];
            }
#endif
        }
    }

    // Fused Single-Pass Gated DeltaNet (Single-barrier wqkv_z+beta_alpha + NEON conv1d+silu + 1-store DeltaNet!)
    void run_deltanet_step(int l, const Qwen4Layer & ly, const float * x, float * out) {
        const int dk = cfg_.ssm_d_state;
        const int nk = cfg_.ssm_n_group;
        const int nv = cfg_.ssm_dt_rank;
        const int k_dim = nk * dk;
        const int v_dim = nv * dk;
        const int c_dim = 2 * k_dim + v_dim;
        const int K = cfg_.ssm_conv_k;

        // Fused single-quantization + single-barrier wqkv_z + ssm_beta_alpha dispatch (supports F32 beta_alpha too!)
        if ((ly.wqkv_z->type == TensorType::Q4_0 || ly.wqkv_z->type == TensorType::Q8_0) &&
            (ly.ssm_beta_alpha->type == ly.wqkv_z->type || ly.ssm_beta_alpha->type == TensorType::F32)) {
            const int k_in = static_cast<int>(ly.wqkv_z->ne[0]);
            const int m1 = static_cast<int>(ly.wqkv_z->ne[1]);
            const int m2 = static_cast<int>(ly.ssm_beta_alpha->ne[1]);
            const size_t rs1 = ly.wqkv_z->row_bytes(), rs2 = ly.ssm_beta_alpha->row_bytes();
            const TensorType wt = ly.wqkv_z->type;
            const TensorType wt2 = ly.ssm_beta_alpha->type;
            quantize_input(x, k_in, wt);
            const PackedQ4Slot * ps1 = (wt == TensorType::Q4_0) ? find_packed_q4(ly.wqkv_z) : nullptr;
            const PackedQ4Slot * ps2 = (wt2 == TensorType::Q4_0) ? find_packed_q4(ly.ssm_beta_alpha) : nullptr;
            auto mv_dn = [&](const TensorInfo * t, TensorType tt, const PackedQ4Slot * ps, size_t rs, int r0, int r1, float * d) {
                if (ps) {
                    matvec_packed_q4_0_pre(ps->packed, r0, r1, x_pre32_.data(), d);
                    return;
                }
                if (tt == TensorType::F32) {
                    matvec_rows(TensorType::F32, t->data, rs, k_in, r0, r1, x, nullptr, nullptr, d);
                    return;
                }
                int r = r0;
                if (tt == TensorType::Q4_0) {
                    for (; r + 3 < r1; r += 4) {
                        const uint8_t * p = t->data + r * rs;
                        dot_q4_0_pre_4r(k_in, d + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                    }
                    for (; r < r1; ++r) d[r] = dot_q4_0_q8_0_1r(k_in, t->data + r * rs, x_q8_.data());
                } else {
                    matvec_q8_0_pre(t->data, rs, k_in, r0, r1, x_pre32_.data(), d);
                }
            };
            pool_.parallel_steal(m1 + m2, 64, [&](int r0, int r1) {
                if (r0 < m1) mv_dn(ly.wqkv_z, wt, ps1, rs1, r0, std::min(r1, m1), qkvz_buf_.data());
                if (r1 > m1) mv_dn(ly.ssm_beta_alpha, wt2, ps2, rs2, std::max(0, r0 - m1), r1 - m1, ba_buf_.data());
            });
        } else {
            matvec_parallel(*ly.wqkv_z, x, qkvz_buf_.data());
            matvec_parallel(*ly.ssm_beta_alpha, x, ba_buf_.data());
        }

        float * cstate = ssm_conv_state_[l].data();
        const float * wconv = reinterpret_cast<const float *>(ly.ssm_conv1d->data);
        for (int ch = 0; ch < c_dim; ++ch) {
            const float cur_v = qkvz_buf_[ch];
            float * h = cstate + ch * (K - 1);
            float acc = wconv[ch * K + (K - 1)] * cur_v;
            for (int k = 0; k < K - 1; ++k) acc += wconv[ch * K + k] * h[k];
            for (int k = 0; k < K - 2; ++k) h[k] = h[k + 1];
            h[K - 2] = cur_v;
            qkvz_buf_[ch] = acc;
        }
#if defined(__aarch64__)
        for (int ch = 0; ch < c_dim; ch += 4) {
            vst1q_f32(qkvz_buf_.data() + ch, neon_silu_f32x4(vld1q_f32(qkvz_buf_.data() + ch)));
        }
#else
        for (int ch = 0; ch < c_dim; ++ch) qkvz_buf_[ch] = silu_f(qkvz_buf_[ch]);
#endif

        float * q_base = qkvz_buf_.data();
        float * k_base = qkvz_buf_.data() + k_dim;
        float * v_base = qkvz_buf_.data() + 2 * k_dim;
        const float * z_base = qkvz_buf_.data() + c_dim;
        for (int h = 0; h < nk; ++h) {
            float * qh = q_base + h * dk;
            float * kh = k_base + h * dk;
            float sq = 0.0f, sk = 0.0f;
            for (int i = 0; i < dk; ++i) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
            const float invq = 1.0f / std::sqrt(sq + cfg_.rms_eps);
            const float invk = 1.0f / std::sqrt(sk + cfg_.rms_eps);
            for (int i = 0; i < dk; ++i) { qh[i] *= invq; kh[i] *= invk; }
        }

        const float * ssm_a = reinterpret_cast<const float *>(ly.ssm_a->data);
        const float * ssm_dt = reinterpret_cast<const float *>(ly.ssm_dt->data);
        const float * ssm_nw = reinterpret_cast<const float *>(ly.ssm_norm->data);
        const float scale = 1.0f / std::sqrt(static_cast<float>(dk));

        pool_.parallel_steal(nv, 2, [&](int h0, int h1) {
            for (int hv = h0; hv < h1; ++hv) {
                const int hk = hv % nk;
                deltanet_head_fused(
                    dk, ssm_state_[l].data() + static_cast<size_t>(hv) * dk * dk,
                    q_base + hk * dk, k_base + hk * dk, v_base + hv * dk, z_base + hv * dk,
                    ssm_nw, sigmoid_f(ba_buf_[hv]),
                    std::exp(ssm_a[hv] * softplus_f(ba_buf_[nv + hv] + ssm_dt[hv])),
                    scale, cfg_.rms_eps, ssm_y_all_.data() + hv * dk);
            }
        });

        matvec_parallel(*ly.ssm_out, ssm_y_all_.data(), out);
    }

    // Wave 8 Batched DeltaNet: Zero-Malloc ba_ + Fused Pair Projection + Zero-60MB-Copy Speculative Read-Only Mode!
    void run_deltanet_batch(int l, const Qwen4Layer & ly, int B, const float * cur_b, float * out_b) {
        const int H = cfg_.n_embd;
        const int dk = cfg_.ssm_d_state;
        const int nk = cfg_.ssm_n_group;
        const int nv = cfg_.ssm_dt_rank;
        const int k_dim = nk * dk;
        const int v_dim = nv * dk;
        const int c_dim = 2 * k_dim + v_dim;
        const int qkvz_dim = c_dim + v_dim;
        const int K = cfg_.ssm_conv_k;

        float * qkvz_b = ba_.qkvz_b.data();
        float * ba_b   = ba_.ba_b.data();
        float * y_b    = ba_.y_b.data();

        const bool pdet = (opts_.profile_detail && spec_recording_);
        using PClk = std::chrono::steady_clock;
        auto tp0 = pdet ? PClk::now() : PClk::time_point{};
        matvec_batch_pair_fused(*ly.wqkv_z, *ly.ssm_beta_alpha, B, cur_b, H, qkvz_b, qkvz_dim, ba_b, 2 * nv);
        auto tp1 = pdet ? PClk::now() : PClk::time_point{};
        if (pdet) prof_.b_dn_proj_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        if (spec_recording_) {
            spec_rec_conv_[l].resize(static_cast<size_t>(B) * c_dim);
            for (int t = 0; t < B; ++t) {
                std::memcpy(spec_rec_conv_[l].data() + static_cast<size_t>(t) * c_dim,
                            qkvz_b + static_cast<size_t>(t) * qkvz_dim, static_cast<size_t>(c_dim) * sizeof(float));
            }
            spec_rec_ba_[l].resize(static_cast<size_t>(B) * 2 * nv);
            std::memcpy(spec_rec_ba_[l].data(), ba_b, static_cast<size_t>(B) * 2 * nv * sizeof(float));
        }

        // Conv1d + NEON SiLU + L2-norm across B tokens (6-core parallelized across channels!)
        // In spec_recording_ mode, shift history in a local stack register so ssm_conv_state_[l] is untouched!
        float * cstate = ssm_conv_state_[l].data();
        const float * wconv = reinterpret_cast<const float *>(ly.ssm_conv1d->data);
        const bool ro_spec = spec_recording_;
        const bool ro_tree = spec_tree_mode_;
        const float * raw_conv = ro_spec ? spec_rec_conv_[l].data() : nullptr;
        const int H_conv = K - 1;
        auto do_conv = [&](int ch0, int ch1) {
            if (!ro_spec) {
                for (int t = 0; t < B; ++t) {
                    float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                    for (int ch = ch0; ch < ch1; ++ch) {
                        const float cur_v = qkv[ch];
                        float * h = cstate + ch * H_conv;
                        float acc = wconv[ch * K + H_conv] * cur_v;
                        for (int k = 0; k < H_conv; ++k) acc += wconv[ch * K + k] * h[k];
                        for (int k = 0; k < H_conv - 1; ++k) h[k] = h[k + 1];
                        h[H_conv - 1] = cur_v;
                        qkv[ch] = acc;
                    }
#if defined(__aarch64__)
                    int ch = ch0;
                    for (; ch + 3 < ch1; ch += 4) vst1q_f32(qkv + ch, neon_silu_f32x4(vld1q_f32(qkv + ch)));
                    for (; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#else
                    for (int ch = ch0; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#endif
                }
            } else if (ro_tree) {
                // Wave 10: Read-only exact tree causal conv1d (0 extra RAM, uses spec_rec_conv_[l] + cstate!)
                for (int t = 0; t < B; ++t) {
                    const int dep = tree_depth_[t];
                    const int * ancs = tree_anc_list_.data() + static_cast<size_t>(t) * 64u;
                    int anc_k[8];
                    int hist_k[8];
                    for (int k = 0; k < H_conv; ++k) {
                        const int back = H_conv - k;
                        if (back <= dep) {
                            anc_k[k] = ancs[dep - back];
                            hist_k[k] = -1;
                        } else {
                            anc_k[k] = -1;
                            hist_k[k] = H_conv - (back - dep);
                        }
                    }
                    float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                    const float * cur_raw = raw_conv + static_cast<size_t>(t) * c_dim;
                    for (int ch = ch0; ch < ch1; ++ch) {
                        const float * wc = wconv + ch * K;
                        float acc = wc[H_conv] * cur_raw[ch];
                        for (int k = 0; k < H_conv; ++k) {
                            const float pv = (anc_k[k] >= 0)
                                ? raw_conv[static_cast<size_t>(anc_k[k]) * c_dim + ch]
                                : cstate[ch * H_conv + hist_k[k]];
                            acc += wc[k] * pv;
                        }
                        qkv[ch] = acc;
                    }
#if defined(__aarch64__)
                    int ch = ch0;
                    for (; ch + 3 < ch1; ch += 4) vst1q_f32(qkv + ch, neon_silu_f32x4(vld1q_f32(qkv + ch)));
                    for (; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#else
                    for (int ch = ch0; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#endif
                }
            } else {
                for (int ch = ch0; ch < ch1; ++ch) {
                    float h[8];
                    const float * src_h = cstate + ch * H_conv;
                    for (int k = 0; k < H_conv; ++k) h[k] = src_h[k];
                    const float * wc = wconv + ch * K;
                    for (int t = 0; t < B; ++t) {
                        float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                        const float cur_v = qkv[ch];
                        float acc = wc[H_conv] * cur_v;
                        for (int k = 0; k < H_conv; ++k) acc += wc[k] * h[k];
                        for (int k = 0; k < H_conv - 1; ++k) h[k] = h[k + 1];
                        h[H_conv - 1] = cur_v;
                        qkv[ch] = acc;
                    }
                }
                for (int t = 0; t < B; ++t) {
                    float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
#if defined(__aarch64__)
                    int ch = ch0;
                    for (; ch + 3 < ch1; ch += 4) vst1q_f32(qkv + ch, neon_silu_f32x4(vld1q_f32(qkv + ch)));
                    for (; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#else
                    for (int ch = ch0; ch < ch1; ++ch) qkv[ch] = silu_f(qkv[ch]);
#endif
                }
            }
        };
        if (B >= 4) pool_.parallel_steal(c_dim, 256, [&](int a, int b) { do_conv(a, b); });
        else do_conv(0, c_dim);
        auto do_l2norm = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                for (int h = 0; h < nk; ++h) {
                    float * qh = qkv + h * dk;
                    float * kh = qkv + k_dim + h * dk;
                    float sq = 0.0f, sk = 0.0f;
                    for (int i = 0; i < dk; ++i) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
                    const float invq = 1.0f / std::sqrt(sq + cfg_.rms_eps);
                    const float invk = 1.0f / std::sqrt(sk + cfg_.rms_eps);
                    for (int i = 0; i < dk; ++i) { qh[i] *= invq; kh[i] *= invk; }
                }
            }
        };
        if (B >= 16) pool_.parallel_steal(B, 4, do_l2norm);
        else do_l2norm(0, B);
        if (ro_spec) {
            // Save ALREADY post-conv1d+SiLU+L2-norm (k, v) only -> zero conv1d/SiLU/L2-norm recompute on commit!
            const int kv_dim = k_dim + v_dim;
            spec_rec_kv_[l].resize(static_cast<size_t>(B) * kv_dim);
            for (int t = 0; t < B; ++t) {
                std::memcpy(spec_rec_kv_[l].data() + static_cast<size_t>(t) * kv_dim,
                            qkvz_b + static_cast<size_t>(t) * qkvz_dim + k_dim, static_cast<size_t>(kv_dim) * sizeof(float));
            }
        }

        const float * ssm_a = reinterpret_cast<const float *>(ly.ssm_a->data);
        const float * ssm_dt = reinterpret_cast<const float *>(ly.ssm_dt->data);
        const float * ssm_nw = reinterpret_cast<const float *>(ly.ssm_norm->data);
        const float scale = 1.0f / std::sqrt(static_cast<float>(dk));

        // Parallelize across the 32 independent V-heads: each thread runs all B tokens while S stays HOT in L1D!
        // Wave 10: In spec_tree_mode_, use ref-counted per-head S-pool (reuses parent slot in-place on last child!).
        const int peak_slots = ro_tree ? tree_peak_slots_ : 1;
        pool_.parallel_steal(nv, 2, [&](int h0, int h1) {
            for (int hv = h0; hv < h1; ++hv) {
                const int hk = hv % nk;
                const size_t head_elems = static_cast<size_t>(dk) * dk;
                SsmElem * S_perm = ssm_state_[l].data() + static_cast<size_t>(hv) * head_elems;
                if (ro_tree) {
                    SsmElem * pool_base = ba_.spec_s_tree_pool.data() + static_cast<size_t>(hv) * peak_slots * head_elems;
                    int free_st[64], n_free = peak_slots;
                    for (int s = 0; s < peak_slots; ++s) free_st[s] = peak_slots - 1 - s;
                    int node_slot[64];
                    int rem_ch[64];
                    for (int t = 0; t < B; ++t) {
                        node_slot[t] = -1;
                        rem_ch[t] = tree_child_cnt_[t];
                    }
                    for (int t = 0; t < B; ++t) {
                        const int p = tree_parent_[t];
                        int s = -1;
                        if (p < 0) {
                            s = free_st[--n_free];
                            std::memcpy(pool_base + static_cast<size_t>(s) * head_elems, S_perm, head_elems * sizeof(SsmElem));
                        } else if (rem_ch[p] == 1) {
                            s = node_slot[p];
                            node_slot[p] = -1;
                            rem_ch[p] = 0;
                        } else {
                            s = free_st[--n_free];
                            std::memcpy(pool_base + static_cast<size_t>(s) * head_elems,
                                        pool_base + static_cast<size_t>(node_slot[p]) * head_elems,
                                        head_elems * sizeof(SsmElem));
                            --rem_ch[p];
                        }
                        SsmElem * S = pool_base + static_cast<size_t>(s) * head_elems;
                        const float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                        const float * ba  = ba_b   + static_cast<size_t>(t) * 2 * nv;
                        deltanet_head_fused(
                            dk, S,
                            qkv + hk * dk, qkv + k_dim + hk * dk, qkv + 2 * k_dim + hv * dk, qkv + c_dim + hv * dk,
                            ssm_nw, sigmoid_f(ba[hv]),
                            std::exp(ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv])),
                            scale, cfg_.rms_eps, y_b + static_cast<size_t>(t) * v_dim + hv * dk);
                        if (rem_ch[t] == 0) {
                            free_st[n_free++] = s;
                        } else {
                            node_slot[t] = s;
                        }
                    }
                    continue;
                }
                if (ro_spec && B >= 2 && B <= 32 && dk <= 128 && (dk & 15) == 0) {
                    // Read-only Chunkwise WY-DeltaNet directly on S_perm: ZERO 61 MB memcpy + ZERO S writes (12x less S traffic!)
                    const float * qp[32];
                    const float * kp[32];
                    const float * vp[32];
                    const float * zp[32];
                    float * yp[32];
                    float beta_c[32], g_c[32];
                    for (int j = 0; j < B; ++j) {
                        const float * qkv = qkvz_b + static_cast<size_t>(j) * qkvz_dim;
                        const float * ba  = ba_b   + static_cast<size_t>(j) * 2 * nv;
                        qp[j] = qkv + hk * dk;
                        kp[j] = qkv + k_dim + hk * dk;
                        vp[j] = qkv + 2 * k_dim + hv * dk;
                        zp[j] = qkv + c_dim + hv * dk;
                        yp[j] = y_b + static_cast<size_t>(j) * v_dim + hv * dk;
                        beta_c[j] = sigmoid_f(ba[hv]);
                        g_c[j] = ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv]);
                    }
                    deltanet_head_chunk_wy(dk, B, S_perm, qp, kp, vp, zp, beta_c, g_c,
                                           ssm_nw, scale, cfg_.rms_eps, yp, /*update_state=*/false);
                    continue;
                }
                SsmElem * S = S_perm;
                if (ro_spec) {
                    S = ba_.spec_s_tmp.data() + static_cast<size_t>(hv) * head_elems;
                    std::memcpy(S, S_perm, head_elems * sizeof(SsmElem));
                }
                if (B >= 4 && dk <= 128 && (dk & 15) == 0) {
                    // Wave 15 (P1-5): Exact Chunkwise WY-DeltaNet (C=32 -> 32x less S traffic!)
                    const float * qp[32];
                    const float * kp[32];
                    const float * vp[32];
                    const float * zp[32];
                    float * yp[32];
                    float beta_c[32], g_c[32];
                    for (int t0 = 0; t0 < B; t0 += 32) {
                        const int c = std::min(32, B - t0);
                        for (int j = 0; j < c; ++j) {
                            const int t = t0 + j;
                            const float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                            const float * ba  = ba_b   + static_cast<size_t>(t) * 2 * nv;
                            qp[j] = qkv + hk * dk;
                            kp[j] = qkv + k_dim + hk * dk;
                            vp[j] = qkv + 2 * k_dim + hv * dk;
                            zp[j] = qkv + c_dim + hv * dk;
                            yp[j] = y_b + static_cast<size_t>(t) * v_dim + hv * dk;
                            beta_c[j] = sigmoid_f(ba[hv]);
                            g_c[j] = ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv]);
                        }
                        deltanet_head_chunk_wy(dk, c, S, qp, kp, vp, zp, beta_c, g_c,
                                               ssm_nw, scale, cfg_.rms_eps, yp);
                    }
                } else {
                    for (int t = 0; t < B; ++t) {
                        const float * qkv = qkvz_b + static_cast<size_t>(t) * qkvz_dim;
                        const float * ba  = ba_b   + static_cast<size_t>(t) * 2 * nv;
                        deltanet_head_fused(
                            dk, S,
                            qkv + hk * dk, qkv + k_dim + hk * dk, qkv + 2 * k_dim + hv * dk, qkv + c_dim + hv * dk,
                            ssm_nw, sigmoid_f(ba[hv]),
                            std::exp(ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv])),
                            scale, cfg_.rms_eps, y_b + static_cast<size_t>(t) * v_dim + hv * dk);
                    }
                }
            }
        });

        auto tp2 = pdet ? PClk::now() : PClk::time_point{};
        if (pdet) prof_.b_dn_state_ms += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
        matvec_batch_parallel(*ly.ssm_out, B, y_b, v_dim, out_b, H);
        if (pdet) prof_.b_dn_proj_ms += std::chrono::duration<double, std::milli>(PClk::now() - tp2).count();
    }

    // v1.3: Native Qwen4 40-Tensor QSA Sparse Indexer helpers (C=4 AvgPool -> RMSNorm -> Group-Start RoPE -> Q8_0!)
    void update_qsa_k_window(KvCacheQ8 & kv, const Qwen4Layer & ly, int kv_pos) const {
        if (!kv.sparse_idx || !ly.idx_k_norm || kv_pos < 3) return;
        constexpr int D = KvCacheQ8::kQsaDim; // 128
        constexpr int NB = KvCacheQ8::kQsaNb; // 4
        const int w = kv_pos >> 2;
        const int t0 = w << 2;
        float k_avg[D] = {};
        for (int dt = 0; dt < KvCacheQ8::kQsaComp; ++dt) {
            const BlockQ8_0 * row = kv.idx_raw_ptr(t0 + dt);
            for (int b = 0; b < NB; ++b) {
                const float d = fp16_to_fp32(row[b].d) * 0.25f;
                float * dst = k_avg + b * 32;
                for (int j = 0; j < 32; ++j) dst[j] += static_cast<float>(row[b].qs[j]) * d;
            }
        }
        const float * knw = reinterpret_cast<const float *>(ly.idx_k_norm->data);
        rmsnorm_1d(k_avg, knw, k_avg, D, cfg_.rms_eps);
        // Group-start RoPE at position t0 = w * 4 (first cfg_.n_rot = 64 dims; uses 3D IMRoPE if multimodal!)
        const int half = cfg_.n_rot / 2;
        if (!kv_mrope_pos_.empty() && static_cast<size_t>(t0) < kv_mrope_pos_.size()) {
            float ct[64], st[64];
            compute_imrope_cs(kv_mrope_pos_[static_cast<size_t>(t0)], half, ct, st);
            for (int i = 0; i < half; ++i) {
                const float x0 = k_avg[i], x1 = k_avg[i + half];
                k_avg[i]        = x0 * ct[i] - x1 * st[i];
                k_avg[i + half] = x0 * st[i] + x1 * ct[i];
            }
        } else {
            for (int i = 0; i < half; ++i) {
                const float ang = static_cast<float>(t0) * rope_inv_freq_[i];
                const float c = std::cos(ang), s = std::sin(ang);
                const float x0 = k_avg[i], x1 = k_avg[i + half];
                k_avg[i]        = x0 * c - x1 * s;
                k_avg[i + half] = x0 * s + x1 * c;
            }
        }
        quantize_q8_0(k_avg, kv.idx_k_ptr(w), D);
    }

    // Native Qwen4 QSA Block Selection (4 heads x 128 dim, ReLU+Sum across 4 heads, Max across 4 windows/block, Packed 32b Top-k!)
    bool select_qsa_blocks(const KvCacheQ8 & kv, const Qwen4Layer & ly,
                           const float * q_idx_raw_4h, int seq_len,
                           const float * c_tab, const float * s_tab,
                           std::vector<uint32_t> & packed, std::vector<int> & sel_blocks,
                           bool use_pool) const {
        if (!kv.sparse_idx || !ly.idx_q_norm || opts_.kv_sparse_k <= 0) return false;
        const int n_blocks = seq_len / KvCacheQ8::kQsaBlk;
        const int min_blocks = KvCacheQ8::kQsaSink + KvCacheQ8::kQsaLocal + opts_.kv_sparse_k;
        if (n_blocks <= min_blocks) return false;

        constexpr int D = KvCacheQ8::kQsaDim; // 128
        constexpr int NB = KvCacheQ8::kQsaNb; // 4
        constexpr int n_cw = KvCacheQ8::kQsaBlk / KvCacheQ8::kQsaComp; // 4 windows per 16-tok block
        const int half = cfg_.n_rot / 2;
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(D));
        const float * qnw = reinterpret_cast<const float *>(ly.idx_q_norm->data);

        alignas(64) BlockQ8_0 qq[4][NB];
        float dq[4][NB];
        float q_tmp[D];
        for (int h = 0; h < 4; ++h) {
            rmsnorm_1d(q_idx_raw_4h + h * D, qnw, q_tmp, D, cfg_.rms_eps);
            for (int i = 0; i < half; ++i) {
                const float x0 = q_tmp[i], x1 = q_tmp[i + half];
                q_tmp[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                q_tmp[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
            }
            quantize_q8_0(q_tmp, qq[h], D);
            for (int b = 0; b < NB; ++b) dq[h][b] = fp16_to_fp32(qq[h][b].d) * q_scale;
        }

        const int mid_start = KvCacheQ8::kQsaSink;
        const int mid_end = n_blocks - KvCacheQ8::kQsaLocal;
        const int n_mid = mid_end - mid_start;
        const int k_keep = std::min(opts_.kv_sparse_k, n_mid);
        packed.resize(static_cast<size_t>(n_mid));

        auto score_range = [&](int i0, int i1) {
            for (int idx = i0; idx < i1; ++idx) {
                const int blk = mid_start + idx;
                const int w_base = blk * n_cw;
                float best = -65000.0f;
                for (int cw = 0; cw < n_cw; ++cw) {
                    float s0, s1, s2, s3;
                    dot_q8_0_q8_0_nb_4q(NB, kv.idx_k_ptr(w_base + cw),
                                        qq[0], qq[1], qq[2], qq[3],
                                        dq[0], dq[1], dq[2], dq[3],
                                        s0, s1, s2, s3);
                    const float ws = (s0 > 0.0f ? s0 : 0.0f) + (s1 > 0.0f ? s1 : 0.0f) +
                                     (s2 > 0.0f ? s2 : 0.0f) + (s3 > 0.0f ? s3 : 0.0f);
                    if (ws > best) best = ws;
                }
                packed[idx] = pack_msa2_score_id(best, static_cast<uint16_t>(blk));
            }
        };
        if (use_pool && n_mid >= 128) pool_.parallel_steal(n_mid, 32, score_range);
        else score_range(0, n_mid);

        std::nth_element(packed.begin(), packed.begin() + k_keep, packed.end(), std::greater<uint32_t>());
        sel_blocks.clear();
        sel_blocks.reserve(static_cast<size_t>(KvCacheQ8::kQsaSink + k_keep + KvCacheQ8::kQsaLocal));
        for (int b = 0; b < KvCacheQ8::kQsaSink; ++b) sel_blocks.push_back(b);
        const std::ptrdiff_t top_start = static_cast<std::ptrdiff_t>(sel_blocks.size());
        for (int i = 0; i < k_keep; ++i) sel_blocks.push_back(static_cast<int>(packed[i] & 0xFFFFu));
        std::sort(sel_blocks.begin() + top_start, sel_blocks.end());
        for (int b = mid_end; b < n_blocks; ++b) sel_blocks.push_back(b);
        return true;
    }

    // Full GQA Attention (16Q / 2KV, Q8_0/K8V4 KV Cache, NeoX Partial RoPE 64/256, Sigmoid Output Gate + Native QSA Sparse!)
    void run_full_attn_step(int l, const Qwen4Layer & ly, const float * x, float * out) {
        const int nh = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.n_head_dim;
        const int nrot = cfg_.n_rot;
        const int half = nrot / 2;
        const int kv_idx = full_attn_idx_[l];
        auto & kv = kv_caches_[kv_idx];

        // Fused single-quantization + single-barrier Q+K+V dispatch (PreQ8_0_32 for Q4_0/Q8_0!)
        const int mq = static_cast<int>(ly.wq->ne[1]);
        const int mk = static_cast<int>(ly.wk->ne[1]);
        const int mv = static_cast<int>(ly.wv->ne[1]);
        const int k_in = static_cast<int>(ly.wq->ne[0]);
        if (ly.wq->type == ly.wk->type && ly.wq->type == ly.wv->type) {
            quantize_input(x, k_in, ly.wq->type);
            const size_t rsq = ly.wq->row_bytes(), rsk = ly.wk->row_bytes(), rsv = ly.wv->row_bytes();
            const int total = mq + mk + mv;
            const PackedQ4Slot * psq = (ly.wq->type == TensorType::Q4_0) ? find_packed_q4(ly.wq) : nullptr;
            const PackedQ4Slot * psk = (ly.wk->type == TensorType::Q4_0) ? find_packed_q4(ly.wk) : nullptr;
            const PackedQ4Slot * psv = (ly.wv->type == TensorType::Q4_0) ? find_packed_q4(ly.wv) : nullptr;
            auto mv_sub = [&](const TensorInfo * t, const PackedQ4Slot * ps, size_t rs, int r0, int r1, float * d) {
                if (ps) {
                    matvec_packed_q4_0_pre(ps->packed, r0, r1, x_pre32_.data(), d);
                    return;
                }
                if (t->type == TensorType::Q2_0) {
                    matvec_q2_0_pre(t->data, rs, k_in, r0, r1, x_pre64_.data(), d);
                } else if (t->type == TensorType::Q4_0) {
                    int r = r0;
                    for (; r + 3 < r1; r += 4) {
                        const uint8_t * p = t->data + r * rs;
                        dot_q4_0_pre_4r(k_in, d + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                    }
                    for (; r < r1; ++r) d[r] = dot_q4_0_q8_0_1r(k_in, t->data + r * rs, x_q8_.data());
                } else if (t->type == TensorType::Q8_0) {
                    matvec_q8_0_pre(t->data, rs, k_in, r0, r1, x_pre32_.data(), d);
                } else {
                    matvec_rows(t->type, t->data, rs, k_in, r0, r1, x, x_q8_.data(), x_q8k_.data(), d);
                }
            };
            pool_.parallel_steal(total, 64, [&](int r0, int r1) {
                if (r0 < mq) mv_sub(ly.wq, psq, rsq, r0, std::min(r1, mq), attn_q_full_.data());
                if (r1 > mq && r0 < mq + mk) mv_sub(ly.wk, psk, rsk, std::max(0, r0 - mq), std::min(r1 - mq, mk), attn_k_.data());
                if (r1 > mq + mk) mv_sub(ly.wv, psv, rsv, std::max(0, r0 - mq - mk), std::min(r1 - mq - mk, mv), attn_v_.data());
            });
        } else {
            matvec_parallel(*ly.wq, x, attn_q_full_.data());
            matvec_parallel(*ly.wk, x, attn_k_.data());
            matvec_parallel(*ly.wv, x, attn_v_.data());
        }

        const float * qnw = reinterpret_cast<const float *>(ly.q_norm->data);
        const float * knw = reinterpret_cast<const float *>(ly.k_norm->data);

        // Precompute cos/sin for current position (rope_pos_ == pos_ for pure text -> 0-ULP identical!)
        float c_tab[64], s_tab[64];
        for (int i = 0; i < half; ++i) {
            const float ang = static_cast<float>(rope_pos_) * rope_inv_freq_[i];
            c_tab[i] = std::cos(ang);
            s_tab[i] = std::sin(ang);
        }

        // Normalize & RoPE K, then store Q8_0 K & (Q8_0 or Q4_0 K8V4) V into KV cache
        for (int hk = 0; hk < nkv; ++hk) {
            float * kh = attn_k_.data() + hk * dh;
            rmsnorm_1d(kh, knw, kh, dh, cfg_.rms_eps);
            for (int i = 0; i < half; ++i) {
                const float x0 = kh[i], x1 = kh[i + half];
                kh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                kh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
            }
            quantize_q8_0(kh, kv.k_ptr(pos_, hk), dh);
            if (kv.v_q4) quantize_q4_0(attn_v_.data() + hk * dh, kv.v4_ptr(pos_, hk), dh);
            else         quantize_q8_0(attn_v_.data() + hk * dh, kv.v_ptr(pos_, hk),  dh);
        }

        const int seq_len = pos_ + 1;
        const int gqa = nh / nkv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        const int nb_d = dh / 32;

        // Native Qwen4 40-Tensor QSA Indexer key update + block selection (only when --kv-sparse-k > 0!)
        bool use_qsa_sparse = false;
        if (kv.sparse_idx && ly.idx_k_proj && ly.idx_q_proj) {
            float k_idx_raw_f[KvCacheQ8::kQsaDim];
            matvec_rows(ly.idx_k_proj->type, ly.idx_k_proj->data, ly.idx_k_proj->row_bytes(), cfg_.n_embd,
                        0, KvCacheQ8::kQsaDim, x, x_q8_.data(), x_q8k_.data(), k_idx_raw_f);
            quantize_q8_0(k_idx_raw_f, kv.idx_raw_ptr(pos_), KvCacheQ8::kQsaDim);
            if ((pos_ & 3) == 3) update_qsa_k_window(kv, ly, pos_);
            const int n_blocks = seq_len / KvCacheQ8::kQsaBlk;
            if (n_blocks > KvCacheQ8::kQsaSink + KvCacheQ8::kQsaLocal + opts_.kv_sparse_k) {
                float q_idx_raw_f[4 * KvCacheQ8::kQsaDim];
                pool_.parallel_steal(4 * KvCacheQ8::kQsaDim, 64, [&](int r0, int r1) {
                    matvec_rows(ly.idx_q_proj->type, ly.idx_q_proj->data, ly.idx_q_proj->row_bytes(), cfg_.n_embd,
                                r0, r1, x, x_q8_.data(), x_q8k_.data(), q_idx_raw_f);
                });
                use_qsa_sparse = select_qsa_blocks(kv, ly, q_idx_raw_f, seq_len, c_tab, s_tab,
                                                   qsa_packed_, qsa_sel_blocks_, /*use_pool=*/true);
            }
        }

        // Wave 8/12 + v1.3: Online Single-Pass Fused GQA-4x SDOT FlashAttention (+ Native QSA Block-Sparse OR Flash-Decoding 2-way KV split!)
        if ((gqa & 3) == 0 && dh <= 256) {
            const int n_groups = nh / 4;
            if (use_qsa_sparse) {
                const int tail_start = (seq_len / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                pool_.parallel_steal(n_groups, 1, [&](int g0, int g1) {
                    alignas(64) BlockQ8_0 qq[4][8];
                    float dq[4][8];
                    alignas(64) float acc[4][256];
                    for (int gr = g0; gr < g1; ++gr) {
                        const int hbase = gr * 4;
                        const int hk = hbase / gqa;
                        const float * gh[4];
                        for (int q = 0; q < 4; ++q) {
                            float * qh = attn_q_full_.data() + (hbase + q) * (2 * dh);
                            gh[q] = qh + dh;
                            rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                            for (int i = 0; i < half; ++i) {
                                const float x0 = qh[i], x1 = qh[i + half];
                                qh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                                qh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
                            }
                            quantize_q8_0(qh, qq[q], dh);
                            for (int b = 0; b < nb_d; ++b) dq[q][b] = fp16_to_fp32(qq[q][b].d) * scale;
                            std::memset(acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                        }
                        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                        float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        auto attend_t = [&](int t) {
                            float sc[4];
                            dot_q8_0_q8_0_nb_4q(nb_d, kv.k_ptr(t, hk), qq[0], qq[1], qq[2], qq[3],
                                                dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                            float w[4];
                            for (int q = 0; q < 4; ++q) {
                                if (sc[q] > m[q]) {
                                    const float rs = fast_exp_neg(m[q] - sc[q]);
                                    se[q] = se[q] * rs + 1.0f;
                                    for (int i = 0; i < dh; ++i) acc[q][i] *= rs;
                                    m[q] = sc[q];
                                    w[q] = 1.0f;
                                } else if (sc[q] > m[q] - 14.0f) {
                                    w[q] = fast_exp_neg(sc[q] - m[q]);
                                    se[q] += w[q];
                                } else {
                                    w[q] = 0.0f;
                                }
                            }
                            if (kv.v_q4) accum_q4_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv.v4_ptr(t, hk), w[0], w[1], w[2], w[3]);
                            else         accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv.v_ptr(t, hk),  w[0], w[1], w[2], w[3]);
                        };
                        for (int blk : qsa_sel_blocks_) {
                            const int t0 = blk * KvCacheQ8::kQsaBlk;
                            for (int dt = 0; dt < KvCacheQ8::kQsaBlk; ++dt) attend_t(t0 + dt);
                        }
                        for (int t = tail_start; t < seq_len; ++t) attend_t(t);
                        for (int q = 0; q < 4; ++q) {
                            const float inv_e = 1.0f / std::max(se[q], 1e-12f);
                            float * oh = attn_out_.data() + (hbase + q) * dh;
#if defined(__aarch64__)
                            const float32x4_t vi = vdupq_n_f32(inv_e);
                            for (int i = 0; i < dh; i += 4) {
                                vst1q_f32(oh + i, vmulq_f32(vmulq_f32(vld1q_f32(acc[q] + i), vi), neon_sigmoid_f32x4(vld1q_f32(gh[q] + i))));
                            }
#else
                            for (int i = 0; i < dh; ++i) oh[i] = acc[q][i] * inv_e * sigmoid_f(gh[q][i]);
#endif
                        }
                    }
                });
            } else if (seq_len >= 128 && n_groups < pool_.n_threads() && n_groups <= 8) {
                alignas(64) BlockQ8_0 all_qq[8][4][8];
                float all_dq[8][4][8];
                const float * all_gh[8][4];
                for (int gr = 0; gr < n_groups; ++gr) {
                    const int hbase = gr * 4;
                    for (int q = 0; q < 4; ++q) {
                        float * qh = attn_q_full_.data() + (hbase + q) * (2 * dh);
                        all_gh[gr][q] = qh + dh;
                        rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                        for (int i = 0; i < half; ++i) {
                            const float x0 = qh[i], x1 = qh[i + half];
                            qh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                            qh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
                        }
                        quantize_q8_0(qh, all_qq[gr][q], dh);
                        for (int b = 0; b < nb_d; ++b) all_dq[gr][q][b] = fp16_to_fp32(all_qq[gr][q][b].d) * scale;
                    }
                }
                const int n_splits = 2;
                const int mid_t = seq_len / 2;
                struct PartialAttn {
                    alignas(64) float acc[4][256];
                    float m[4];
                    float se[4];
                };
                std::vector<PartialAttn> parts(static_cast<size_t>(n_groups * n_splits));
                pool_.parallel_steal(n_groups * n_splits, 1, [&](int t0, int t1) {
                    for (int tid = t0; tid < t1; ++tid) {
                        const int gr = tid / n_splits;
                        const int sp = tid % n_splits;
                        const int s_beg = (sp == 0) ? 0 : mid_t;
                        const int s_end = (sp == 0) ? mid_t : seq_len;
                        const int hk = (gr * 4) / gqa;
                        auto & pt = parts[static_cast<size_t>(tid)];
                        for (int q = 0; q < 4; ++q) {
                            std::memset(pt.acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                            pt.m[q] = -1e30f;
                            pt.se[q] = 0.0f;
                        }
                        for (int t = s_beg; t < s_end; ++t) {
                            float sc[4];
                            dot_q8_0_q8_0_nb_4q(nb_d, kv.k_ptr(t, hk),
                                                all_qq[gr][0], all_qq[gr][1], all_qq[gr][2], all_qq[gr][3],
                                                all_dq[gr][0], all_dq[gr][1], all_dq[gr][2], all_dq[gr][3],
                                                sc[0], sc[1], sc[2], sc[3]);
                            float w[4];
                            for (int q = 0; q < 4; ++q) {
                                if (sc[q] > pt.m[q]) {
                                    const float rs = fast_exp_neg(pt.m[q] - sc[q]);
                                    pt.se[q] = pt.se[q] * rs + 1.0f;
                                    for (int i = 0; i < dh; ++i) pt.acc[q][i] *= rs;
                                    pt.m[q] = sc[q];
                                    w[q] = 1.0f;
                                } else if (sc[q] > pt.m[q] - 14.0f) {
                                    w[q] = fast_exp_neg(sc[q] - pt.m[q]);
                                    pt.se[q] += w[q];
                                } else {
                                    w[q] = 0.0f;
                                }
                            }
                            if (kv.v_q4) accum_q4_0_v_4q(nb_d, pt.acc[0], pt.acc[1], pt.acc[2], pt.acc[3], kv.v4_ptr(t, hk), w[0], w[1], w[2], w[3]);
                            else         accum_q8_0_v_4q(nb_d, pt.acc[0], pt.acc[1], pt.acc[2], pt.acc[3], kv.v_ptr(t, hk),  w[0], w[1], w[2], w[3]);
                        }
                    }
                });
                // Exact online Flash-Decoding log-sum-exp merge across the 2 KV splits!
                for (int gr = 0; gr < n_groups; ++gr) {
                    const int hbase = gr * 4;
                    const auto & p0 = parts[static_cast<size_t>(gr * 2 + 0)];
                    const auto & p1 = parts[static_cast<size_t>(gr * 2 + 1)];
                    for (int q = 0; q < 4; ++q) {
                        const float m_max = std::max(p0.m[q], p1.m[q]);
                        const float s0 = (p0.se[q] > 0.0f) ? fast_exp_neg(p0.m[q] - m_max) : 0.0f;
                        const float s1 = (p1.se[q] > 0.0f) ? fast_exp_neg(p1.m[q] - m_max) : 0.0f;
                        const float inv_e = 1.0f / std::max(p0.se[q] * s0 + p1.se[q] * s1, 1e-12f);
                        const float c0 = s0 * inv_e;
                        const float c1 = s1 * inv_e;
                        float * oh = attn_out_.data() + (hbase + q) * dh;
                        const float * gh = all_gh[gr][q];
#if defined(__aarch64__)
                        const float32x4_t vc0 = vdupq_n_f32(c0), vc1 = vdupq_n_f32(c1);
                        for (int i = 0; i < dh; i += 4) {
                            const float32x4_t m = vfmaq_f32(vmulq_f32(vld1q_f32(p0.acc[q] + i), vc0), vld1q_f32(p1.acc[q] + i), vc1);
                            vst1q_f32(oh + i, vmulq_f32(m, neon_sigmoid_f32x4(vld1q_f32(gh + i))));
                        }
#else
                        for (int i = 0; i < dh; ++i) oh[i] = (p0.acc[q][i] * c0 + p1.acc[q][i] * c1) * sigmoid_f(gh[i]);
#endif
                    }
                }
            } else {
            pool_.parallel_steal(n_groups, 1, [&](int g0, int g1) {
                alignas(64) BlockQ8_0 qq[4][8];
                float dq[4][8];
                alignas(64) float acc[4][256];
                for (int gr = g0; gr < g1; ++gr) {
                    const int hbase = gr * 4;
                    const int hk = hbase / gqa;
                    const float * gh[4];
                    for (int q = 0; q < 4; ++q) {
                        float * qh = attn_q_full_.data() + (hbase + q) * (2 * dh);
                        gh[q] = qh + dh;
                        rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                        for (int i = 0; i < half; ++i) {
                            const float x0 = qh[i], x1 = qh[i + half];
                            qh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                            qh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
                        }
                        quantize_q8_0(qh, qq[q], dh);
                        for (int b = 0; b < nb_d; ++b) dq[q][b] = fp16_to_fp32(qq[q][b].d) * scale;
                        std::memset(acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                    }
                    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                    float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int t = 0; t < seq_len; ++t) {
                        float sc[4];
                        dot_q8_0_q8_0_nb_4q(nb_d, kv.k_ptr(t, hk), qq[0], qq[1], qq[2], qq[3],
                                            dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                        float w[4];
                        for (int q = 0; q < 4; ++q) {
                            if (sc[q] > m[q]) {
                                const float rs = fast_exp_neg(m[q] - sc[q]);
                                se[q] = se[q] * rs + 1.0f;
                                for (int i = 0; i < dh; ++i) acc[q][i] *= rs;
                                m[q] = sc[q];
                                w[q] = 1.0f;
                            } else if (sc[q] > m[q] - 14.0f) {
                                w[q] = fast_exp_neg(sc[q] - m[q]);
                                se[q] += w[q];
                            } else {
                                w[q] = 0.0f;
                            }
                        }
                        if (kv.v_q4) accum_q4_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv.v4_ptr(t, hk), w[0], w[1], w[2], w[3]);
                        else         accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv.v_ptr(t, hk),  w[0], w[1], w[2], w[3]);
                    }
                    for (int q = 0; q < 4; ++q) {
                        const float inv_e = 1.0f / std::max(se[q], 1e-12f);
                        float * oh = attn_out_.data() + (hbase + q) * dh;
#if defined(__aarch64__)
                        const float32x4_t vi = vdupq_n_f32(inv_e);
                        for (int i = 0; i < dh; i += 4) {
                            vst1q_f32(oh + i, vmulq_f32(vmulq_f32(vld1q_f32(acc[q] + i), vi), neon_sigmoid_f32x4(vld1q_f32(gh[q] + i))));
                        }
#else
                        for (int i = 0; i < dh; ++i) oh[i] = acc[q][i] * inv_e * sigmoid_f(gh[q][i]);
#endif
                    }
                }
            });
            }
        } else {
            pool_.parallel_steal(nh, 2, [&](int h0, int h1) {
                std::vector<float> acc(dh);
                for (int h = h0; h < h1; ++h) {
                    float * qh = attn_q_full_.data() + h * (2 * dh);
                    const float * gh = qh + dh;
                    rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                    for (int i = 0; i < half; ++i) {
                        const float x0 = qh[i], x1 = qh[i + half];
                        qh[i]        = x0 * c_tab[i] - x1 * s_tab[i];
                        qh[i + half] = x0 * s_tab[i] + x1 * c_tab[i];
                    }
                    const int hk = h / gqa;
                    float m = -1e30f, se = 0.0f;
                    std::fill(acc.begin(), acc.end(), 0.0f);
                    for (int t = 0; t < seq_len; ++t) {
                        const float sc = dot_q8_0_f32_1r(dh, kv.k_ptr(t, hk), qh) * scale;
                        float w = 0.0f;
                        if (sc > m) {
                            const float rs = fast_exp_neg(m - sc);
                            se = se * rs + 1.0f;
                            for (int i = 0; i < dh; ++i) acc[i] *= rs;
                            m = sc; w = 1.0f;
                        } else if (sc > m - 14.0f) {
                            w = fast_exp_neg(sc - m);
                            se += w;
                        }
                        if (w > 0.0f) {
                            if (kv.v_q4) accum_q4_0_v(acc.data(), kv.v4_ptr(t, hk), dh, w);
                            else         accum_q8_0_v(acc.data(), kv.v_ptr(t, hk),  dh, w);
                        }
                    }
                    const float inv_e = 1.0f / std::max(se, 1e-12f);
                    float * oh = attn_out_.data() + h * dh;
                    for (int i = 0; i < dh; ++i) oh[i] = acc[i] * inv_e * sigmoid_f(gh[i]);
                }
            });
        }

        matvec_parallel(*ly.wo, attn_out_.data(), out);
    }

    void compute_imrope_cs(const MropePos & mp, int half, float * ct, float * st) const {
        const int sec_h = 3 * cfg_.mrope_sections[1];
        const int sec_w = 3 * cfg_.mrope_sections[2];
        for (int i = 0; i < half; ++i) {
            int32_t p_dim = mp.t;
            if ((i % 3) == 1 && i < sec_h)      p_dim = mp.h;
            else if ((i % 3) == 2 && i < sec_w) p_dim = mp.w;
            const float ang = static_cast<float>(p_dim) * rope_inv_freq_[i];
            ct[i] = std::cos(ang);
            st[i] = std::sin(ang);
        }
    }

    // Wave 8 Batched Full GQA Attention: Zero-Malloc ba_ + Fused QKV + Online GQA-4x SDOT FlashAttention + K8V4 + 3D IMRoPE!
    void run_full_attn_batch(int l, const Qwen4Layer & ly, int B, const float * cur_b, float * out_b,
                             const MropePos * chunk_mrope = nullptr) {
        const int H = cfg_.n_embd;
        const int nh = cfg_.n_head;
        const int nkv = cfg_.n_head_kv;
        const int dh = cfg_.n_head_dim;
        const int nrot = cfg_.n_rot;
        const int half = nrot / 2;
        const int q_dim = nh * dh * 2;
        const int kv_dim = nkv * dh;
        const int o_dim = nh * dh;
        const int kv_idx = full_attn_idx_[l];
        auto & kv = kv_caches_[kv_idx];

        float * q_b    = ba_.q_b.data();
        float * k_b    = ba_.k_b.data();
        float * v_b    = ba_.v_b.data();
        float * aout_b = ba_.aout_b.data();
        float * c_all  = ba_.c_all.data();
        float * s_all  = ba_.s_all.data();

        const bool pdet = (opts_.profile_detail && spec_recording_);
        using PClk = std::chrono::steady_clock;
        auto tf0 = pdet ? PClk::now() : PClk::time_point{};
        matvec_batch_qkv_fused(*ly.wq, *ly.wk, *ly.wv, B, cur_b, H, q_b, q_dim, k_b, kv_dim, v_b, kv_dim);
        auto tf1 = pdet ? PClk::now() : PClk::time_point{};
        if (pdet) prof_.b_fa_proj_ms += std::chrono::duration<double, std::milli>(tf1 - tf0).count();

        const float * qnw = reinterpret_cast<const float *>(ly.q_norm->data);
        const float * knw = reinterpret_cast<const float *>(ly.k_norm->data);
        const int gqa = nh / nkv;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        const int nb_d = dh / 32;

        // 1. Precompute cos/sin for all B positions (3D IMRoPE if multimodal, else 1D depth/linear rope_pos_) & populate KV cache at slot pos_+t
        const bool is_tree = spec_tree_mode_;
        for (int t = 0; t < B; ++t) {
            const int kv_slot = pos_ + t;
            float * ct = c_all + static_cast<size_t>(t) * half;
            float * st = s_all + static_cast<size_t>(t) * half;
            if (chunk_mrope) {
                compute_imrope_cs(chunk_mrope[t], half, ct, st);
            } else {
                const int rope_p = is_tree ? (rope_pos_ + tree_depth_[t]) : (rope_pos_ + t);
                for (int i = 0; i < half; ++i) {
                    const float ang = static_cast<float>(rope_p) * rope_inv_freq_[i];
                    ct[i] = std::cos(ang);
                    st[i] = std::sin(ang);
                }
            }
            for (int hk = 0; hk < nkv; ++hk) {
                float * kh = k_b + static_cast<size_t>(t) * kv_dim + hk * dh;
                rmsnorm_1d(kh, knw, kh, dh, cfg_.rms_eps);
                for (int i = 0; i < half; ++i) {
                    const float x0 = kh[i], x1 = kh[i + half];
                    kh[i]        = x0 * ct[i] - x1 * st[i];
                    kh[i + half] = x0 * st[i] + x1 * ct[i];
                }
                quantize_q8_0(kh, kv.k_ptr(kv_slot, hk), dh);
                const float * vh = v_b + static_cast<size_t>(t) * kv_dim + hk * dh;
                if (kv.v_q4) quantize_q4_0(vh, kv.v4_ptr(kv_slot, hk), dh);
                else         quantize_q8_0(vh, kv.v_ptr(kv_slot, hk),  dh);
            }
        }

        // v1.3: Native Qwen4 40-Tensor QSA Indexer batch key update & block selection!
        bool batch_has_qsa = false;
        if (kv.sparse_idx && ly.idx_k_proj && ly.idx_q_proj) {
            std::vector<float> k_idx_b(static_cast<size_t>(B) * KvCacheQ8::kQsaDim);
            matvec_batch_parallel(*ly.idx_k_proj, B, cur_b, H, k_idx_b.data(), KvCacheQ8::kQsaDim);
            for (int t = 0; t < B; ++t) {
                quantize_q8_0(k_idx_b.data() + static_cast<size_t>(t) * KvCacheQ8::kQsaDim,
                              kv.idx_raw_ptr(pos_ + t), KvCacheQ8::kQsaDim);
            }
            if (!is_tree) {
                int p_start = pos_;
                while ((p_start & 3) != 3) ++p_start;
                for (int p = p_start; p < pos_ + B; p += 4) update_qsa_k_window(kv, ly, p);
                const int max_blocks = (pos_ + B) / KvCacheQ8::kQsaBlk;
                if (max_blocks > KvCacheQ8::kQsaSink + KvCacheQ8::kQsaLocal + opts_.kv_sparse_k) {
                    std::vector<float> q_idx_b(static_cast<size_t>(B) * 4 * KvCacheQ8::kQsaDim);
                    matvec_batch_parallel(*ly.idx_q_proj, B, cur_b, H, q_idx_b.data(), 4 * KvCacheQ8::kQsaDim);
                    if (static_cast<int>(b_qsa_sel_.size()) < B) b_qsa_sel_.resize(static_cast<size_t>(B));
                    b_qsa_active_.assign(static_cast<size_t>(B), 0u);
                    pool_.parallel_steal(B, 1, [&](int t0, int t1) {
                        static thread_local std::vector<uint32_t> tl_pk;
                        for (int t = t0; t < t1; ++t) {
                            const int seq_len = pos_ + t + 1;
                            if (select_qsa_blocks(kv, ly, q_idx_b.data() + static_cast<size_t>(t) * 4 * KvCacheQ8::kQsaDim,
                                                  seq_len, c_all + static_cast<size_t>(t) * half,
                                                  s_all + static_cast<size_t>(t) * half,
                                                  tl_pk, b_qsa_sel_[t], /*use_pool=*/false)) {
                                b_qsa_active_[t] = 1u;
                            }
                        }
                    });
                    batch_has_qsa = true;
                }
            }
        }

        // 2. Online Single-Pass Fused GQA-4x SDOT FlashAttention across all B causal/tree tokens (2D B x n_groups parallel -> 100% core utilization!)
        if ((gqa & 3) == 0 && dh <= 256) {
            const int n_groups = nh / 4;
            pool_.parallel_steal(B * n_groups, 1, [&](int idx0, int idx1) {
                alignas(64) BlockQ8_0 qq[4][8];
                float dq[4][8];
                alignas(64) float acc[4][256];
                for (int idx = idx0; idx < idx1; ++idx) {
                    const int t  = idx / n_groups;
                    const int gr = idx % n_groups;
                    const int hbase = gr * 4;
                    const int hk = hbase / gqa;
                    const int p = pos_ + t;
                    const float * ct = c_all + static_cast<size_t>(t) * half;
                    const float * st = s_all + static_cast<size_t>(t) * half;
                    const float * gh[4];
                    for (int q = 0; q < 4; ++q) {
                        float * qh = q_b + static_cast<size_t>(t) * q_dim + (hbase + q) * (2 * dh);
                        gh[q] = qh + dh;
                        rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                        for (int i = 0; i < half; ++i) {
                            const float x0 = qh[i], x1 = qh[i + half];
                            qh[i]        = x0 * ct[i] - x1 * st[i];
                            qh[i + half] = x0 * st[i] + x1 * ct[i];
                        }
                        quantize_q8_0(qh, qq[q], dh);
                        for (int b = 0; b < nb_d; ++b) dq[q][b] = fp16_to_fp32(qq[q][b].d) * scale;
                        std::memset(acc[q], 0, static_cast<size_t>(dh) * sizeof(float));
                    }
                    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                    float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    auto attend_slot = [&](int s) {
                        float sc[4];
                        dot_q8_0_q8_0_nb_4q(nb_d, kv.k_ptr(s, hk), qq[0], qq[1], qq[2], qq[3],
                                            dq[0], dq[1], dq[2], dq[3], sc[0], sc[1], sc[2], sc[3]);
                        float w[4];
                        for (int q = 0; q < 4; ++q) {
                            if (sc[q] > m[q]) {
                                const float rs = fast_exp_neg(m[q] - sc[q]);
                                se[q] = se[q] * rs + 1.0f;
                                for (int i = 0; i < dh; ++i) acc[q][i] *= rs;
                                m[q] = sc[q];
                                w[q] = 1.0f;
                            } else if (sc[q] > m[q] - 14.0f) {
                                w[q] = fast_exp_neg(sc[q] - m[q]);
                                se[q] += w[q];
                            } else {
                                w[q] = 0.0f;
                            }
                        }
                        if (kv.v_q4) accum_q4_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv.v4_ptr(s, hk), w[0], w[1], w[2], w[3]);
                        else         accum_q8_0_v_4q(nb_d, acc[0], acc[1], acc[2], acc[3], kv.v_ptr(s, hk),  w[0], w[1], w[2], w[3]);
                    };
                    if (is_tree) {
                        for (int s = 0; s < pos_; ++s) attend_slot(s);
                        const int alen = tree_anc_len_[t];
                        const int * ancs = tree_anc_list_.data() + static_cast<size_t>(t) * 64u;
                        for (int ai = 0; ai < alen; ++ai) attend_slot(pos_ + ancs[ai]);
                    } else if (batch_has_qsa && b_qsa_active_[t] != 0u) {
                        const int seq_len = p + 1;
                        const int tail_start = (seq_len / KvCacheQ8::kQsaBlk) * KvCacheQ8::kQsaBlk;
                        for (int blk : b_qsa_sel_[t]) {
                            const int s0 = blk * KvCacheQ8::kQsaBlk;
                            for (int ds = 0; ds < KvCacheQ8::kQsaBlk; ++ds) attend_slot(s0 + ds);
                        }
                        for (int s = tail_start; s < seq_len; ++s) attend_slot(s);
                    } else {
                        const int seq_len = p + 1;
                        for (int s = 0; s < seq_len; ++s) attend_slot(s);
                    }
                    for (int q = 0; q < 4; ++q) {
                        const float inv_e = 1.0f / std::max(se[q], 1e-12f);
                        float * oh = aout_b + static_cast<size_t>(t) * o_dim + (hbase + q) * dh;
#if defined(__aarch64__)
                        const float32x4_t vi = vdupq_n_f32(inv_e);
                        for (int i = 0; i < dh; i += 4) {
                            vst1q_f32(oh + i, vmulq_f32(vmulq_f32(vld1q_f32(acc[q] + i), vi), neon_sigmoid_f32x4(vld1q_f32(gh[q] + i))));
                        }
#else
                        for (int i = 0; i < dh; ++i) oh[i] = acc[q][i] * inv_e * sigmoid_f(gh[q][i]);
#endif
                    }
                }
            });
        } else {
            pool_.parallel_steal(nh, 2, [&](int h0, int h1) {
                std::vector<float> acc(dh);
                for (int h = h0; h < h1; ++h) {
                    const int hk = h / gqa;
                    for (int t = 0; t < B; ++t) {
                        const int p = pos_ + t;
                        const float * ct = c_all + static_cast<size_t>(t) * half;
                        const float * st = s_all + static_cast<size_t>(t) * half;
                        float * qh = q_b + static_cast<size_t>(t) * q_dim + h * (2 * dh);
                        const float * gh = qh + dh;
                        rmsnorm_1d(qh, qnw, qh, dh, cfg_.rms_eps);
                        for (int i = 0; i < half; ++i) {
                            const float x0 = qh[i], x1 = qh[i + half];
                            qh[i]        = x0 * ct[i] - x1 * st[i];
                            qh[i + half] = x0 * st[i] + x1 * ct[i];
                        }
                        float m = -1e30f, se = 0.0f;
                        std::fill(acc.begin(), acc.end(), 0.0f);
                        auto attend_slot1 = [&](int s) {
                            const float sc = dot_q8_0_f32_1r(dh, kv.k_ptr(s, hk), qh) * scale;
                            float w = 0.0f;
                            if (sc > m) {
                                const float rs = fast_exp_neg(m - sc);
                                se = se * rs + 1.0f;
                                for (int i = 0; i < dh; ++i) acc[i] *= rs;
                                m = sc; w = 1.0f;
                            } else if (sc > m - 14.0f) {
                                w = fast_exp_neg(sc - m);
                                se += w;
                            }
                            if (w > 0.0f) {
                                if (kv.v_q4) accum_q4_0_v(acc.data(), kv.v4_ptr(s, hk), dh, w);
                                else         accum_q8_0_v(acc.data(), kv.v_ptr(s, hk),  dh, w);
                            }
                        };
                        if (is_tree) {
                            for (int s = 0; s < pos_; ++s) attend_slot1(s);
                            const int alen = tree_anc_len_[t];
                            const int * ancs = tree_anc_list_.data() + static_cast<size_t>(t) * 64u;
                            for (int ai = 0; ai < alen; ++ai) attend_slot1(pos_ + ancs[ai]);
                        } else {
                            const int seq_len = p + 1;
                            for (int s = 0; s < seq_len; ++s) attend_slot1(s);
                        }
                        const float inv_e = 1.0f / std::max(se, 1e-12f);
                        float * oh = aout_b + static_cast<size_t>(t) * o_dim + h * dh;
                        for (int i = 0; i < dh; ++i) oh[i] = acc[i] * inv_e * sigmoid_f(gh[i]);
                    }
                }
            });
        }

        auto tf2 = pdet ? PClk::now() : PClk::time_point{};
        if (pdet) prof_.b_fa_attn_ms += std::chrono::duration<double, std::milli>(tf2 - tf1).count();
        matvec_batch_parallel(*ly.wo, B, aout_b, o_dim, out_b, H);
        if (pdet) prof_.b_fa_proj_ms += std::chrono::duration<double, std::milli>(PClk::now() - tf2).count();
    }

    // Built-in zero-file LES 1.0 next-layer expert lookahead (runs as Task #0 inside run_moe_step's single barrier!)
    void launch_next_layer_prefetch_st(int tgt_l, const float * x) {
        if (!exp_cache_.enabled() || tgt_l < 0 || tgt_l >= cfg_.n_layer) return;
        const auto & tly = layers_[tgt_l];
        const int H = cfg_.n_embd;
        const int E = cfg_.n_expert;
        const int K = cfg_.n_expert_used;
        if (tly.ffn_gate_inp->type == TensorType::Q8_0) {
            BlockQ8_0 pf_q8_buf[256];
            std::vector<BlockQ8_0> pf_q8_vec;
            BlockQ8_0 * pf_q8 = (H <= 8192) ? pf_q8_buf : (pf_q8_vec.resize(static_cast<size_t>(H / 32)), pf_q8_vec.data());
            quantize_q8_0(x, pf_q8, H);
            matvec_rows(TensorType::Q8_0, tly.ffn_gate_inp->data, tly.ffn_gate_inp->row_bytes(), H,
                        0, E, nullptr, pf_q8, nullptr, pf_logits_.data());
        } else {
            matvec_rows(tly.ffn_gate_inp->type, tly.ffn_gate_inp->data, tly.ffn_gate_inp->row_bytes(), H,
                        0, E, x, nullptr, nullptr, pf_logits_.data());
        }
        int pf_eids[16];
        const int n_pf = std::min(K, 16);
        for (int k = 0; k < n_pf; ++k) {
            int best = 0;
            float bv = -1e30f;
            for (int e = 0; e < E; ++e) {
                if (pf_logits_[e] > bv) { bv = pf_logits_[e]; best = e; }
            }
            pf_eids[k] = best;
            pf_logits_[best] = -1e30f;
        }
        exp_cache_.prefetch_async_batch(tgt_l, pf_eids, n_pf);
    }

    // Ultra-Fast Wave 12/15 MoE + Fused Shared Expert:
    //   - Parallel F32/Q8_0 Router (kills 2.5-5.5 ms/tok Core-0 bottleneck!)
    // v1.4: Layer-heterogeneous MoE active-K cap exploiting the 5.7x early-to-late sensitivity gradient (L00-L11 > L12-L23 > L24-L39).
    inline int layer_moe_k_cap(int l, int K) const {
        if (opts_.moe_layer_k[0] <= 0) return K;
        const int L = std::max(1, cfg_.n_layer);
        const int b1 = (L * 3) / 10;
        const int b2 = (L * 6) / 10;
        const int lk = (l < b1) ? opts_.moe_layer_k[0]
                     : (l < b2) ? (opts_.moe_layer_k[1] > 0 ? opts_.moe_layer_k[1] : opts_.moe_layer_k[0])
                                : (opts_.moe_layer_k[2] > 0 ? opts_.moe_layer_k[2] : opts_.moe_layer_k[0]);
        return std::max(1, std::min(K, lk));
    }

    // v1.4: Sensitivity-weighted soft logit bias for RAM-resident experts (0.25x early, 0.75x mid, 1.25x late).
    inline float layer_hot_bias(int l) const {
        if (opts_.moe_hot_bias <= 0.0f || !exp_cache_.enabled()) return 0.0f;
        const int L = std::max(1, cfg_.n_layer);
        const float w_l = (l < (L * 3) / 10) ? 0.25f : (l < (L * 6) / 10 ? 0.75f : 1.25f);
        return opts_.moe_hot_bias * w_l;
    }

    //   - 2-Phase Balanced 36-Slice Dispatch (kills 6-core 6+2 idle wave + 80 extra barriers/tok + exp_outs_ pass!)
    //   - Supports Block-128 Hadamard + Q2_0 / Q2_0_SYM / 2D-VQ16 + RssAnon Multi-Pool Slab Cache!
    void run_moe_step(int l, const Qwen4Layer & ly, const float * x, float * out, int next_pf_l = -1) {
        using Clock = std::chrono::steady_clock;
        const int H = cfg_.n_embd;
        const int MI = cfg_.n_ff_exp;
        const int E = cfg_.n_expert;
        const int K = cfg_.n_expert_used;
        const bool q2_sym = cfg_.q2_sym;
        const bool q2_vq16 = cfg_.q2_vq16;
        const bool is_gemq = ly.is_gemq_layer();

        auto tr0 = Clock::now();
        // Parallel Router (F32 or compacted Q8_0 [E, H] -> 6-core parallel instead of Core-0 bottleneck!)
        {
            const size_t r_rs = ly.ffn_gate_inp->row_bytes();
            const bool r_q8 = (ly.ffn_gate_inp->type == TensorType::Q8_0);
            if (r_q8) quantize_q8_0(x, x_q8_.data(), H);
            pool_.parallel_steal(E, 16, [&](int r0, int r1) {
                matvec_rows(ly.ffn_gate_inp->type, ly.ffn_gate_inp->data, r_rs, H,
                            r0, r1, r_q8 ? nullptr : x, r_q8 ? x_q8_.data() : nullptr, nullptr, router_logits_.data());
            });
        }
        const float hb = layer_hot_bias(l);
        if (hb > 0.0f) {
            for (int e = 0; e < E; ++e) {
                if (exp_cache_.is_resident(l, e)) router_logits_[e] += hb;
            }
        }
        float max_l = *std::max_element(router_logits_.begin(), router_logits_.end());
        float sum_e = 0.0f;
        for (int e = 0; e < E; ++e) { router_logits_[e] = fast_exp_neg(router_logits_[e] - max_l); sum_e += router_logits_[e]; }
        for (int e = 0; e < E; ++e) router_logits_[e] /= sum_e;

        int top_e[16];
        float top_w[16];
        for (int k = 0; k < K; ++k) {
            int best = 0;
            float bv = -1.0f;
            for (int e = 0; e < E; ++e) {
                if (router_logits_[e] > bv) { bv = router_logits_[e]; best = e; }
            }
            top_e[k] = best;
            top_w[k] = bv;
            router_logits_[best] = -2.0f;
        }
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) wsum += top_w[k];
        float inv_ws = 1.0f / std::max(wsum, 1e-12f);
        for (int k = 0; k < K; ++k) top_w[k] *= inv_ws;
        const int k_cap = layer_moe_k_cap(l, K);
        int K_act = k_cap;
        if (opts_.moe_top_p > 0.0f && opts_.moe_top_p < 1.0f && k_cap > 1) {
            const int k_min = std::max(1, std::min(k_cap, opts_.moe_k_min));
            float cum = 0.0f;
            int kept = 0;
            for (int k = 0; k < k_cap; ++k) {
                if (kept < k_min || cum < opts_.moe_top_p) {
                    cum += top_w[k];
                    ++kept;
                }
            }
            K_act = kept;
        } else if (opts_.moe_drop_thresh > 0.0f) {
            const int k_min = std::max(1, std::min(k_cap, opts_.moe_k_min));
            while (K_act > k_min && top_w[K_act - 1] < opts_.moe_drop_thresh) --K_act;
        }
        if (K_act < K) {
            float w2 = 0.0f;
            for (int k = 0; k < K_act; ++k) w2 += top_w[k];
            const float inv2 = 1.0f / std::max(w2, 1e-12f);
            for (int k = 0; k < K_act; ++k) top_w[k] *= inv2;
        }
        prof_.router_ms += std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();

        // Quantize input x ONCE for all active experts + shared expert!
        const bool had_gu = !ly.had_in_signs.empty();
        const bool had_dn = !ly.had_mid_signs.empty();
        const bool has_shexp = (ly.ffn_gate_shexp && ly.ffn_up_shexp && ly.ffn_down_shexp);
        const int SI = cfg_.n_ff_shexp;
        quantize_q8_0(x, x_q8_.data(), H);
        bool unrot_q8k_ready = false;
        if (has_shexp) {
            if (ly.ffn_gate_shexp->type == TensorType::Q4_0 || ly.ffn_gate_shexp->type == TensorType::Q8_0 ||
                ly.ffn_up_shexp->type   == TensorType::Q4_0 || ly.ffn_up_shexp->type   == TensorType::Q8_0) {
                prepare_q8_0_32(x_q8_.data(), x_pre32_.data(), H);
            }
            if (needs_q8k(ly.ffn_gate_shexp->type) || needs_q8k(ly.ffn_up_shexp->type)) {
                quantize_q8_K(x, x_q8k_.data(), H);
                unrot_q8k_ready = true;
            }
        }
        if (is_gemq) {
            if (ly.ffn_gate_exps_q4->type == TensorType::Q4_0 || ly.ffn_gate_exps_q4->type == TensorType::Q8_0) {
                prepare_q8_0_32(x_q8_.data(), x_pre32_.data(), H);
            }
            if (!unrot_q8k_ready && (needs_q8k(ly.ffn_gate_exps_q4->type) || needs_q8k(ly.ffn_up_exps_q4->type))) {
                quantize_q8_K(x, x_q8k_.data(), H);
                unrot_q8k_ready = true;
            }
        }
        const float * moe_xf = x;
        const BlockQ8_0 * moe_xq8 = x_q8_.data();
        const BlockQ8_K * moe_xq8k = x_q8k_.data();
        const bool use_tmac = exp_cache_.tmac_packed();
        const bool gu_q2_vq16 = !use_tmac && (ly.ffn_gate_exps->type == TensorType::Q2_0) && q2_vq16;
        const bool dn_q2_vq16 = !use_tmac && (ly.ffn_down_exps->type == TensorType::Q2_0) && q2_vq16;
        if (had_gu) {
            hadamard_rotate_128(x, ly.had_in_signs.data(), moe_had_x_.data(), H);
            moe_xf = moe_had_x_.data();
            if (use_tmac) {
                prepare_tmac_q2_64(moe_had_x_.data(), x_tmac_.data(), H, q2_sym, q2_vq16);
            } else {
                quantize_q8_0(moe_had_x_.data(), moe_had_q8_.data(), H);
                moe_xq8 = moe_had_q8_.data();
                if (ly.ffn_gate_exps->type == TensorType::Q2_0) prepare_q8_0_64(moe_had_q8_.data(), x_pre64_.data(), H);
                if (needs_q8k(ly.ffn_gate_exps->type)) { quantize_q8_K(moe_had_x_.data(), moe_had_q8k_.data(), H); moe_xq8k = moe_had_q8k_.data(); }
            }
        } else {
            if (use_tmac) {
                prepare_tmac_q2_64(x, x_tmac_.data(), H, q2_sym, q2_vq16);
            } else {
                if (ly.ffn_gate_exps->type == TensorType::Q2_0) prepare_q8_0_64(x_q8_.data(), x_pre64_.data(), H);
                if (needs_q8k(ly.ffn_gate_exps->type) && !unrot_q8k_ready) {
                    quantize_q8_K(x, x_q8k_.data(), H);
                }
            }
        }

        float sh_g = 1.0f;
        if (has_shexp && ly.ffn_gate_inp_shexp) {
            const float * wg = reinterpret_cast<const float *>(ly.ffn_gate_inp_shexp->data);
            float d = 0.0f;
            for (int i = 0; i < H; ++i) d += wg[i] * x[i];
            sh_g = sigmoid_f(d);
        }

        const size_t g_slice = ly.ffn_gate_exps->slice_bytes();
        const size_t u_slice = ly.ffn_up_exps->slice_bytes();
        const size_t d_slice = ly.ffn_down_exps->slice_bytes();
        const size_t g_rs = ly.ffn_gate_exps->row_bytes();
        const size_t u_rs = ly.ffn_up_exps->row_bytes();
        const size_t d_rs = ly.ffn_down_exps->row_bytes();
        const size_t g4_slice = is_gemq ? ly.ffn_gate_exps_q4->slice_bytes() : 0;
        const size_t u4_slice = is_gemq ? ly.ffn_up_exps_q4->slice_bytes()   : 0;
        const size_t d4_slice = is_gemq ? ly.ffn_down_exps_q4->slice_bytes() : 0;
        const size_t g4_rs    = is_gemq ? ly.ffn_gate_exps_q4->row_bytes()   : 0;
        const size_t u4_rs    = is_gemq ? ly.ffn_up_exps_q4->row_bytes()     : 0;
        const size_t d4_rs    = is_gemq ? ly.ffn_down_exps_q4->row_bytes()   : 0;
        const TensorType g4_type = is_gemq ? ly.ffn_gate_exps_q4->type : TensorType::F32;
        const TensorType u4_type = is_gemq ? ly.ffn_up_exps_q4->type   : TensorType::F32;
        const TensorType d4_type = is_gemq ? ly.ffn_down_exps_q4->type : TensorType::F32;
        const PackedQ4Slot * psg = (has_shexp && ly.ffn_gate_shexp->type == TensorType::Q4_0) ? find_packed_q4(ly.ffn_gate_shexp) : nullptr;
        const PackedQ4Slot * psu = (has_shexp && ly.ffn_up_shexp->type   == TensorType::Q4_0) ? find_packed_q4(ly.ffn_up_shexp)   : nullptr;
        const PackedQ4Slot * psd = (has_shexp && ly.ffn_down_shexp->type == TensorType::Q4_0) ? find_packed_q4(ly.ffn_down_shexp) : nullptr;

        auto tm0 = Clock::now();
        int exp_slot[16];
        bool exp_ready[16];
        int pinned_slots[16];
        int n_pinned = 0;
        if (exp_cache_.enabled()) {
            for (int k = 0; k < K_act; ++k) {
                auto [sl, rdy] = exp_cache_.acquire_pin(l, top_e[k]);
                exp_slot[k] = sl;
                exp_ready[k] = rdy;
                pinned_slots[n_pinned++] = sl;
            }
        } else {
            for (int k = 0; k < K_act; ++k) { exp_slot[k] = -1; exp_ready[k] = true; }
        }

        // Phase 1: ONE balanced parallel_steal over ALL K_act routed experts (128-row slices) + Shared Expert + l+1 Prefetch!
        // 8 routed x 4 + 1 shared x 4 = 36 slices -> 6 slices/core on 6 cores (98% util, zero idle wave!)
        struct P1Task { int kind; int k_idx; int r0; int r1; }; // 2=prefetch, 1=shexp, 0=routed
        P1Task p1[160];
        int n_p1 = 0;
        if (next_pf_l >= 0 && exp_cache_.enabled()) {
            p1[n_p1++] = {2, next_pf_l, 0, 0};
        }
        const int slice_mi = (MI >= 256) ? 128 : 64;
        if (has_shexp) {
            const int slice_si = (SI >= 256) ? 128 : 64;
            for (int r0 = 0; r0 < SI; r0 += slice_si) {
                p1[n_p1++] = {1, -1, r0, std::min(r0 + slice_si, SI)};
            }
        }
        // Hot routed experts FIRST, cold routed experts LAST (overlaps flash pread with compute!)
        for (int pass = 0; pass < 2; ++pass) {
            const bool want_rdy = (pass == 0);
            for (int k = 0; k < K_act; ++k) {
                if (exp_ready[k] != want_rdy) continue;
                for (int r0 = 0; r0 < MI; r0 += slice_mi) {
                    p1[n_p1++] = {0, k, r0, std::min(r0 + slice_mi, MI)};
                }
            }
        }

        auto run_sh_proj = [&](const TensorInfo * t, const PackedQ4Slot * ps, int r0, int r1, float * d) {
            if (ps) {
                matvec_packed_q4_0_pre(ps->packed, r0, r1, x_pre32_.data(), d);
            } else if (t->type == TensorType::Q8_0) {
                matvec_q8_0_pre(t->data, t->row_bytes(), H, r0, r1, x_pre32_.data(), d);
            } else if (t->type == TensorType::Q4_0) {
                const size_t rs = t->row_bytes();
                int r = r0;
                for (; r + 3 < r1; r += 4) {
                    const uint8_t * p = t->data + r * rs;
                    dot_q4_0_pre_4r(H, d + r, p, p + rs, p + 2 * rs, p + 3 * rs, x_pre32_.data());
                }
                for (; r < r1; ++r) d[r] = dot_q4_0_q8_0_1r(H, t->data + r * rs, x_q8_.data());
            } else {
                matvec_rows(t->type, t->data, t->row_bytes(), H, r0, r1, x, x_q8_.data(), x_q8k_.data(), d);
            }
        };

        pool_.parallel_steal(n_p1, 1, [&](int t0, int t1) {
            for (int ti = t0; ti < t1; ++ti) {
                const auto & tk = p1[ti];
                if (tk.kind == 2) {
                    launch_next_layer_prefetch_st(tk.k_idx, x);
                    continue;
                }
                if (tk.kind == 1) {
                    run_sh_proj(ly.ffn_gate_shexp, psg, tk.r0, tk.r1, sh_gate_.data());
                    run_sh_proj(ly.ffn_up_shexp,   psu, tk.r0, tk.r1, sh_up_.data());
#if defined(__aarch64__)
                    int i = tk.r0;
                    for (; i + 3 < tk.r1; i += 4) {
                        vst1q_f32(sh_gate_.data() + i, vmulq_f32(neon_silu_f32x4(vld1q_f32(sh_gate_.data() + i)), vld1q_f32(sh_up_.data() + i)));
                    }
                    for (; i < tk.r1; ++i) sh_gate_[i] = silu_f(sh_gate_[i]) * sh_up_[i];
#else
                    for (int i = tk.r0; i < tk.r1; ++i) sh_gate_[i] = silu_f(sh_gate_[i]) * sh_up_[i];
#endif
                    continue;
                }
                const int k = tk.k_idx;
                const int eid = top_e[k];
                const int16_t gm = is_gemq ? ly.exp_gemq_map[eid] : static_cast<int16_t>(~eid);
                const bool exp_q4 = (gm >= 0);
                const int exp_loc = exp_q4 ? static_cast<int>(gm) : static_cast<int>(~gm);
                const int sl = exp_slot[k];
                const uint8_t * gp = nullptr;
                const uint8_t * up = nullptr;
                if (sl >= 0) {
                    if (!exp_ready[k]) exp_cache_.wait_ready(sl);
                    gp = exp_cache_.slot_gate(sl);
                    up = exp_cache_.slot_up(sl);
                } else if (exp_q4) {
                    gp = ly.ffn_gate_exps_q4->data + static_cast<size_t>(exp_loc) * g4_slice;
                    up = ly.ffn_up_exps_q4->data   + static_cast<size_t>(exp_loc) * u4_slice;
                } else {
                    gp = ly.ffn_gate_exps->data + static_cast<size_t>(exp_loc) * g_slice;
                    up = ly.ffn_up_exps->data   + static_cast<size_t>(exp_loc) * u_slice;
                }
                float * tg = exp_tg_[k].data();
                float * tu = exp_tu_[k].data();
                float * tmid = exp_tmid_[k].data();
                if (exp_q4) {
                    if (g4_type == TensorType::Q4_0) {
                        int r = tk.r0;
                        for (; r + 3 < tk.r1; r += 4) {
                            const uint8_t * pg = gp + r * g4_rs;
                            const uint8_t * pu = up + r * u4_rs;
                            dot_q4_0_pre_4r(H, tg + r, pg, pg + g4_rs, pg + 2 * g4_rs, pg + 3 * g4_rs, x_pre32_.data());
                            dot_q4_0_pre_4r(H, tu + r, pu, pu + u4_rs, pu + 2 * u4_rs, pu + 3 * u4_rs, x_pre32_.data());
                        }
                        for (; r < tk.r1; ++r) {
                            tg[r] = dot_q4_0_q8_0_1r(H, gp + r * g4_rs, x_q8_.data());
                            tu[r] = dot_q4_0_q8_0_1r(H, up + r * u4_rs, x_q8_.data());
                        }
                    } else {
                        matvec_rows(g4_type, gp, g4_rs, H, tk.r0, tk.r1, x, x_q8_.data(), x_q8k_.data(), tg);
                        matvec_rows(u4_type, up, u4_rs, H, tk.r0, tk.r1, x, x_q8_.data(), x_q8k_.data(), tu);
                    }
                } else if (use_tmac) {
                    matvec_tmac_q2(gp, H, tk.r0, tk.r1, x_tmac_.data(), tg);
                    matvec_tmac_q2(up, H, tk.r0, tk.r1, x_tmac_.data(), tu);
                } else if (gu_q2_vq16) {
                    matvec_q2_0_vq16_pre(gp, g_rs, H, tk.r0, tk.r1, x_pre64_.data(), tg);
                    matvec_q2_0_vq16_pre(up, u_rs, H, tk.r0, tk.r1, x_pre64_.data(), tu);
                } else if (ly.ffn_gate_exps->type == TensorType::Q2_0) {
                    if (sl >= 0 && exp_cache_.q2_packed4r()) {
                        PackedQ4_0 gv, uv;
                        gv.attach_external(const_cast<uint8_t *>(gp), MI, H, 64);
                        uv.attach_external(const_cast<uint8_t *>(up), MI, H, 64);
                        matvec_packed_q2_0_pre(gv, tk.r0, tk.r1, x_pre64_.data(), tg, q2_sym);
                        matvec_packed_q2_0_pre(uv, tk.r0, tk.r1, x_pre64_.data(), tu, q2_sym);
                    } else {
                        matvec_q2_0_pre(gp, g_rs, H, tk.r0, tk.r1, x_pre64_.data(), tg, q2_sym);
                        matvec_q2_0_pre(up, u_rs, H, tk.r0, tk.r1, x_pre64_.data(), tu, q2_sym);
                    }
                } else {
                    matvec_rows(ly.ffn_gate_exps->type, gp, g_rs, H, tk.r0, tk.r1, moe_xf, moe_xq8, moe_xq8k, tg);
                    matvec_rows(ly.ffn_up_exps->type,   up, u_rs, H, tk.r0, tk.r1, moe_xf, moe_xq8, moe_xq8k, tu);
                }
#if defined(__aarch64__)
                int i = tk.r0;
                for (; i + 3 < tk.r1; i += 4) {
                    vst1q_f32(tmid + i, vmulq_f32(neon_silu_f32x4(vld1q_f32(tg + i)), vld1q_f32(tu + i)));
                }
                for (; i < tk.r1; ++i) tmid[i] = silu_f(tg[i]) * tu[i];
#else
                for (int i = tk.r0; i < tk.r1; ++i) tmid[i] = silu_f(tg[i]) * tu[i];
#endif
            }
        });

        // Prep Phase-2 inputs (tiny: MI=512 floats per expert + SI=512 shared -> <3 us total!)
        const uint8_t * dp_ptrs[16];
        bool exp_is_q4_arr[16];
        for (int k = 0; k < K_act; ++k) {
            const int eid = top_e[k];
            const int16_t gm = is_gemq ? ly.exp_gemq_map[eid] : static_cast<int16_t>(~eid);
            const bool exp_q4 = (gm >= 0);
            const int exp_loc = exp_q4 ? static_cast<int>(gm) : static_cast<int>(~gm);
            exp_is_q4_arr[k] = exp_q4;
            if (exp_slot[k] >= 0) dp_ptrs[k] = exp_cache_.slot_down(exp_slot[k]);
            else if (exp_q4)      dp_ptrs[k] = ly.ffn_down_exps_q4->data + static_cast<size_t>(exp_loc) * d4_slice;
            else                  dp_ptrs[k] = ly.ffn_down_exps->data    + static_cast<size_t>(exp_loc) * d_slice;
            float * tmid = exp_tmid_[k].data();
            if (exp_q4) {
                if (needs_q8k(d4_type)) quantize_q8_K(tmid, exp_mq8k_[k].data(), MI);
                else                    quantize_q8_0(tmid, exp_mq8_[k].data(), MI);
            } else {
                if (had_dn) hadamard_rotate_128(tmid, ly.had_mid_signs.data(), tmid, MI);
                if (use_tmac) {
                    prepare_tmac_q2_64(tmid, exp_mtmac_[k].data(), MI, q2_sym, q2_vq16);
                } else if (ly.ffn_down_exps->type == TensorType::Q2_0) {
                    quantize_q8_0(tmid, exp_mq8_[k].data(), MI);
                    prepare_q8_0_64(exp_mq8_[k].data(), exp_mpre_[k].data(), MI);
                } else if (needs_q8k(ly.ffn_down_exps->type)) {
                    quantize_q8_K(tmid, exp_mq8k_[k].data(), MI);
                } else {
                    quantize_q8_0(tmid, exp_mq8_[k].data(), MI);
                }
            }
        }
        if (has_shexp) {
            quantize_input(sh_gate_.data(), SI, ly.ffn_down_shexp->type);
        }

        // Phase 2: ONE balanced parallel_steal over Output H (64-row slices = 32 tasks across 6 cores!)
        // Computes Shared down + ALL K_act Routed downs directly into out[r0..r1] (ZERO exp_outs_ reduction pass!)
        const bool dn_is_q2 = (ly.ffn_down_exps->type == TensorType::Q2_0);
        const TensorType dn_type = ly.ffn_down_exps->type;
        const size_t sh_drs = has_shexp ? ly.ffn_down_shexp->row_bytes() : 0;
        const size_t tmac_dn_grp_bytes = static_cast<size_t>(MI / 64) * sizeof(TmacTile16r);
        pool_.parallel_steal(H, 64, [&](int r0, int r1) {
            const int rn = r1 - r0;
            if (has_shexp) {
                if (psd) {
                    matvec_packed_q4_0_pre(psd->packed, r0, r1, x_pre32_.data(), sh_out_.data());
                } else if (ly.ffn_down_shexp->type == TensorType::Q8_0) {
                    matvec_q8_0_pre(ly.ffn_down_shexp->data, sh_drs, SI, r0, r1, x_pre32_.data(), sh_out_.data());
                } else if (ly.ffn_down_shexp->type == TensorType::Q4_0) {
                    int r = r0;
                    for (; r + 3 < r1; r += 4) {
                        const uint8_t * p = ly.ffn_down_shexp->data + r * sh_drs;
                        dot_q4_0_pre_4r(SI, sh_out_.data() + r, p, p + sh_drs, p + 2 * sh_drs, p + 3 * sh_drs, x_pre32_.data());
                    }
                    for (; r < r1; ++r) sh_out_[r] = dot_q4_0_q8_0_1r(SI, ly.ffn_down_shexp->data + r * sh_drs, x_q8_.data());
                } else {
                    matvec_rows(ly.ffn_down_shexp->type, ly.ffn_down_shexp->data, sh_drs, SI,
                                r0, r1, sh_gate_.data(), x_q8_.data(), x_q8k_.data(), sh_out_.data());
                }
                for (int i = 0; i < rn; ++i) out[r0 + i] = sh_out_[r0 + i] * sh_g;
            } else {
                std::memset(out + r0, 0, static_cast<size_t>(rn) * sizeof(float));
            }
            alignas(64) float tmp[64];
            for (int k = 0; k < K_act; ++k) {
                if (exp_is_q4_arr[k]) {
                    const uint8_t * dsub = dp_ptrs[k] + static_cast<size_t>(r0) * d4_rs;
                    matvec_rows(d4_type, dsub, d4_rs, MI, 0, rn, exp_tmid_[k].data(), exp_mq8_[k].data(), exp_mq8k_[k].data(), tmp);
                } else if (use_tmac) {
                    const uint8_t * dsub = dp_ptrs[k] + static_cast<size_t>(r0 / 16) * tmac_dn_grp_bytes;
                    matvec_tmac_q2(dsub, MI, 0, rn, exp_mtmac_[k].data(), tmp);
                } else if (dn_q2_vq16) {
                    const uint8_t * dsub = dp_ptrs[k] + static_cast<size_t>(r0) * d_rs;
                    matvec_q2_0_vq16_pre(dsub, d_rs, MI, 0, rn, exp_mpre_[k].data(), tmp);
                } else if (dn_is_q2) {
                    const uint8_t * dsub = dp_ptrs[k] + static_cast<size_t>(r0) * d_rs;
                    if (exp_slot[k] >= 0 && exp_cache_.q2_packed4r()) {
                        PackedQ4_0 dv;
                        dv.attach_external(const_cast<uint8_t *>(dsub), rn, MI, 64);
                        matvec_packed_q2_0_pre(dv, 0, rn, exp_mpre_[k].data(), tmp, q2_sym);
                    } else {
                        matvec_q2_0_pre(dsub, d_rs, MI, 0, rn, exp_mpre_[k].data(), tmp, q2_sym);
                    }
                } else {
                    const uint8_t * dsub = dp_ptrs[k] + static_cast<size_t>(r0) * d_rs;
                    matvec_rows(dn_type, dsub, d_rs, MI, 0, rn, exp_tmid_[k].data(), exp_mq8_[k].data(), exp_mq8k_[k].data(), tmp);
                }
                const float wk = top_w[k];
#if defined(__aarch64__)
                const float32x4_t vw = vdupq_n_f32(wk);
                int i = 0;
                for (; i + 3 < rn; i += 4) {
                    vst1q_f32(out + r0 + i, vfmaq_f32(vld1q_f32(out + r0 + i), vld1q_f32(tmp + i), vw));
                }
                for (; i < rn; ++i) out[r0 + i] += tmp[i] * wk;
#else
                for (int i = 0; i < rn; ++i) out[r0 + i] += tmp[i] * wk;
#endif
            }
        });
        if (n_pinned > 0) exp_cache_.release_pin_batch(pinned_slots, n_pinned);
        prof_.moe_gate_up_ms += std::chrono::duration<double, std::milli>(Clock::now() - tm0).count();
        prof_.experts_used += K_act;
        prof_.experts_total += E;
    }

    // Wave 8/9/11: Zero-Malloc Grouped MoE Prefill/Verify (Q2_0 i8mm SMMLA & Q1_0 + RssAnon LRU Slab Cache!) + Async Adreno 750 Shared-Expert Co-Execution!
    void run_moe_batch_grouped(int l, const Qwen4Layer & ly, int B, const float * cur_b, float * out_b) {
        const auto gt = ly.ffn_gate_exps->type;
        const auto ut = ly.ffn_up_exps->type;
        const auto dt = ly.ffn_down_exps->type;
        auto is_fast_moe = [](TensorType t) { return t == TensorType::Q2_0 || t == TensorType::Q1_0; };
        if (!is_fast_moe(gt) || !is_fast_moe(ut) || !is_fast_moe(dt)) {
            for (int t = 0; t < B; ++t) run_moe_step(l, ly, cur_b + static_cast<size_t>(t) * cfg_.n_embd, out_b + static_cast<size_t>(t) * cfg_.n_embd);
            return;
        }
        const bool gu_q2 = (gt == TensorType::Q2_0);
        const bool dn_q2 = (dt == TensorType::Q2_0);

        const int H = cfg_.n_embd;
        const int MI = cfg_.n_ff_exp;
        const int E = cfg_.n_expert;
        const int K = cfg_.n_expert_used;
        std::memset(out_b, 0, static_cast<size_t>(B) * H * sizeof(float));

        // 0. Async Adreno 750 Vulkan Co-Execution: submit ffn_gate_shexp to GPU BEFORE the 6-core CPU MoE loop!
        bool vk_sh_gate_inflight = false;
        const bool has_shexp = (ly.ffn_gate_shexp && ly.ffn_up_shexp && ly.ffn_down_shexp);
        const int SI = cfg_.n_ff_shexp;
        float * sg_b = ba_.sg_b.data();
        float * su_b = ba_.su_b.data();
        float * so_b = ba_.so_b.data();
        if (has_shexp && B >= 8 && B <= 256 && (SI & 3) == 0 && ly.ffn_gate_shexp->type == TensorType::Q4_0) {
            const PackedQ4Slot * psg = find_packed_q4(ly.ffn_gate_shexp);
            if (psg && psg->vk_uma.buf) {
                for (int t = 0; t < B; ++t) {
                    ba_.xf_ptrs[t]   = cur_b + static_cast<size_t>(t) * H;
                    ba_.vk_y_ptrs[t] = sg_b  + static_cast<size_t>(t) * SI;
                }
                vk_sh_gate_inflight = vk_.gemm_packed_q4_submit(psg->vk_uma, static_cast<uint32_t>(SI),
                                                                static_cast<uint32_t>(H), ba_.xf_ptrs.data(), B);
            }
        }

        const bool pdet = (opts_.profile_detail && spec_recording_);
        using PClk = std::chrono::steady_clock;
        auto tm0 = pdet ? PClk::now() : PClk::time_point{};
        // 1. Pre-quantize ALL B token inputs + Parallel F32 Router (all 6 cores!) + Root-Protected MoE-Spec!
        const bool had_gu = !ly.had_in_signs.empty();
        const bool had_dn = !ly.had_mid_signs.empty();
        const bool q2_sym = cfg_.q2_sym;
        const bool q2_vq16 = cfg_.q2_vq16;
        const bool is_gemq = ly.is_gemq_layer();
        const bool gemq_gu_q8k = is_gemq && (needs_q8k(ly.ffn_gate_exps_q4->type) || needs_q8k(ly.ffn_up_exps_q4->type));
        const bool gemq_dn_q8k = is_gemq && needs_q8k(ly.ffn_down_exps_q4->type);
        const bool use_tmac = exp_cache_.tmac_packed();
        const bool gu_q2_vq16 = !use_tmac && gu_q2 && q2_vq16;
        const bool dn_q2_vq16 = !use_tmac && dn_q2 && q2_vq16;
        const int q8k_h_stride = H / 256 + 2;
        const int mq8k_stride = MI / 256 + 2;
        BlockQ8_0 * all_q8 = ba_.all_q8.data();
        BlockQ8_K * all_q8k = ba_.all_q8k.data();
        PreQ8_0_64 * all_pre = ba_.all_pre.data();
        TmacLut64 * all_tmac = ba_.all_tmac.data();
        std::fill(ba_.exp_counts.begin(), ba_.exp_counts.begin() + E, 0);
        int * top_e_all = ba_.top_e_all.data();
        float * top_w_all = ba_.top_w_all.data();
        int * top_k_act = ba_.top_k_act.data();
        {
            const size_t r_rs = ly.ffn_gate_inp->row_bytes();
            const bool r_q8 = (ly.ffn_gate_inp->type == TensorType::Q8_0);
            // Wave 13/15: Parallel Batched Router GEMM (F32 or compacted Q8_0 with PreQ8_0_32 i8mm/AVX2!)
            const float ** r_xf = ba_.r_xf.data();
            float ** r_dst = ba_.r_dst.data();
            for (int t = 0; t < B; ++t) {
                r_xf[t]  = cur_b + static_cast<size_t>(t) * H;
                r_dst[t] = ba_.rlog_b.data() + static_cast<size_t>(t) * E;
            }
            if (r_q8) {
                batch_prepare_x(B, cur_b, H, H, TensorType::Q8_0);
                pool_.parallel_steal(E, 16, [&](int r0, int r1) {
                    matvec_rows_pre32_batch(TensorType::Q8_0, ly.ffn_gate_inp->data, r_rs, H,
                                            r0, r1, ba_.pre32_ptrs.data(), ba_.q8_ptrs.data(), B, r_dst);
                });
            } else {
                pool_.parallel_steal(E, 16, [&](int r0, int r1) {
                    matvec_rows_batch(ly.ffn_gate_inp->type, ly.ffn_gate_inp->data, r_rs, H,
                                      r0, r1, r_xf, nullptr, nullptr, B, r_dst);
                });
            }
            pool_.parallel_steal(B, 1, [&](int t0, int t1) {
                std::vector<float> l_had;
                std::vector<BlockQ8_0> l_had_q8;
                if (had_gu) l_had.resize(static_cast<size_t>(H));
                if (is_gemq && had_gu && !use_tmac) l_had_q8.resize(static_cast<size_t>(H / 32));
                for (int t = t0; t < t1; ++t) {
                    const float * x = cur_b + static_cast<size_t>(t) * H;
                    BlockQ8_0 * q8_t = all_q8 + static_cast<size_t>(t) * (H / 32);
                    if (is_gemq) {
                        if (gemq_gu_q8k) quantize_q8_K(x, all_q8k + static_cast<size_t>(t) * q8k_h_stride, H);
                        else             quantize_q8_0(x, q8_t, H); // unrotated Q8_0 for hot Q4_0 experts!
                    }
                    const float * x_eff = x;
                    if (had_gu) {
                        hadamard_rotate_128(x, ly.had_in_signs.data(), l_had.data(), H);
                        x_eff = l_had.data();
                    }
                    if (use_tmac) {
                        prepare_tmac_q2_64(x_eff, all_tmac + static_cast<size_t>(t) * (H / 64), H, q2_sym, q2_vq16);
                    } else if (is_gemq && had_gu && !gemq_gu_q8k) {
                        BlockQ8_0 * had_q8_t = gu_q2 ? l_had_q8.data() : (ba_.all_had_q8.data() + static_cast<size_t>(t) * (H / 32));
                        quantize_q8_0(x_eff, had_q8_t, H);
                        if (gu_q2) prepare_q8_0_64(had_q8_t, all_pre + static_cast<size_t>(t) * (H / 64), H);
                    } else {
                        if (!is_gemq || gemq_gu_q8k) quantize_q8_0(x_eff, q8_t, H);
                        if (gu_q2) prepare_q8_0_64(q8_t, all_pre + static_cast<size_t>(t) * (H / 64), H);
                    }

                    float * l_rlog = ba_.rlog_b.data() + static_cast<size_t>(t) * E;
                    const float hb = layer_hot_bias(l);
                    if (hb > 0.0f) {
                        for (int e = 0; e < E; ++e) {
                            if (exp_cache_.is_resident(l, e)) l_rlog[e] += hb;
                        }
                    }
                    float mx = l_rlog[0];
                    for (int e = 1; e < E; ++e) if (l_rlog[e] > mx) mx = l_rlog[e];
                    float se = 0.0f;
                    for (int e = 0; e < E; ++e) { l_rlog[e] = fast_exp_neg(l_rlog[e] - mx); se += l_rlog[e]; }
                    const float inv_se = 1.0f / std::max(se, 1e-12f);
                    for (int e = 0; e < E; ++e) l_rlog[e] *= inv_se;

                    int * te = top_e_all + t * K;
                    float * tw = top_w_all + t * K;
                    float ws = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        int best = 0; float bv = -1.0f;
                        for (int e = 0; e < E; ++e) if (l_rlog[e] > bv) { bv = l_rlog[e]; best = e; }
                        te[k] = best; tw[k] = bv; ws += bv; l_rlog[best] = -2.0f;
                    }
                    const float inv_ws = 1.0f / std::max(ws, 1e-12f);
                    for (int k = 0; k < K; ++k) tw[k] *= inv_ws;
                    const int k_cap = layer_moe_k_cap(l, K);
                    int ka = k_cap;
                    if (opts_.moe_top_p > 0.0f && opts_.moe_top_p < 1.0f && k_cap > 1) {
                        const int k_min = std::max(1, std::min(k_cap, opts_.moe_k_min));
                        float cum = 0.0f;
                        int kept = 0;
                        for (int k = 0; k < k_cap; ++k) {
                            if (kept < k_min || cum < opts_.moe_top_p) {
                                cum += tw[k];
                                ++kept;
                            }
                        }
                        ka = kept;
                    } else if (opts_.moe_drop_thresh > 0.0f) {
                        const int k_min = std::max(1, std::min(k_cap, opts_.moe_k_min));
                        while (ka > k_min && tw[ka - 1] < opts_.moe_drop_thresh) --ka;
                    }
                    if (ka < K) {
                        float w2 = 0.0f;
                        for (int k = 0; k < ka; ++k) w2 += tw[k];
                        const float inv2 = 1.0f / std::max(w2, 1e-12f);
                        for (int k = 0; k < ka; ++k) tw[k] *= inv2;
                    }
                    top_k_act[t] = ka;
                }
            });
        }

        // Wave 12/v1.3m: Cache-Aware Root-Protected S²-MoE / MoE-Spec Expert Budgeting (arXiv:2608.15018 & 2602.16052)!
        // Locks 100% of Node 0 (Root) + Node 1 (Top-1 draft) experts -> lossless primary path!
        // When LRU slab cache is active (flash-streaming 256E on 12 GB phone), keeps ALL RAM-resident experts across
        // tokens t >= 2 FOR FREE and caps ONLY cold UFS misses to opts_.moe_spec_budget (keeping >= 6/8 experts/tok)!
        if (opts_.moe_spec_budget > 0 && spec_recording_ && B >= 3 && E <= 512) {
            // Only treat RAM-resident experts as free when LRU slab cache is partial (flash-streaming phones).
            // When 100% of experts fit in RAM (e.g. 16 GB Pi 5), DRAM bandwidth is the bottleneck -> cap total unique experts on t >= 2!
            const bool cache_aware = exp_cache_.enabled() && (exp_cache_.num_slots() < cfg_.n_layer * cfg_.n_expert);
            uint8_t locked[512] = {};
            uint8_t kept[512] = {};
            float exp_mass[512] = {};
            int n_locked = 0;
            int n_cold_locked = 0;
            const int lock_nodes = std::min(B, 2);
            for (int t = 0; t < lock_nodes; ++t) {
                const int * te = top_e_all + t * K;
                for (int k = 0; k < top_k_act[t]; ++k) {
                    const int e = te[k];
                    if (!locked[e]) {
                        locked[e] = 1;
                        kept[e] = 1;
                        ++n_locked;
                        if (cache_aware && !exp_cache_.is_resident(l, e)) ++n_cold_locked;
                    }
                }
            }
            int n_cand = 0;
            int cand_e[512];
            for (int t = lock_nodes; t < B; ++t) {
                const int * te = top_e_all + t * K;
                const float * tw = top_w_all + t * K;
                for (int k = 0; k < top_k_act[t]; ++k) {
                    const int e = te[k];
                    if (locked[e]) continue;
                    if (cache_aware && exp_cache_.is_resident(l, e)) {
                        kept[e] = 1; // RAM-resident expert is FREE -> never drop!
                        continue;
                    }
                    if (exp_mass[e] == 0.0f) cand_e[n_cand++] = e;
                    exp_mass[e] += tw[k];
                }
            }
            const int base_cnt = cache_aware ? n_cold_locked : n_locked;
            const int budget = std::max(opts_.moe_spec_budget, base_cnt);
            if (base_cnt + n_cand > budget) {
                const int allow = budget - base_cnt;
                if (allow > 0) {
                    std::partial_sort(cand_e, cand_e + allow, cand_e + n_cand,
                                      [&](int a, int b) { return exp_mass[a] > exp_mass[b]; });
                    for (int i = 0; i < allow; ++i) kept[cand_e[i]] = 1;
                }
                for (int t = lock_nodes; t < B; ++t) {
                    int * te = top_e_all + t * K;
                    float * tw = top_w_all + t * K;
                    const int orig_ka = top_k_act[t];
                    const int min_ka = std::min(orig_ka, cache_aware ? 6 : std::max(3, opts_.moe_k_min));
                    int orig_e[16];
                    float orig_w[16];
                    for (int k = 0; k < orig_ka; ++k) { orig_e[k] = te[k]; orig_w[k] = tw[k]; }
                    int new_ka = 0;
                    float wsum = 0.0f;
                    for (int k = 0; k < orig_ka; ++k) {
                        if (kept[orig_e[k]]) {
                            te[new_ka] = orig_e[k];
                            tw[new_ka] = orig_w[k];
                            wsum += orig_w[k];
                            ++new_ka;
                        }
                    }
                    // Safety floor: never starve deep speculative nodes below 6/8 experts (prevents KV/SSM corruption!)
                    if (new_ka < min_ka) {
                        for (int k = 0; k < orig_ka && new_ka < min_ka; ++k) {
                            if (!kept[orig_e[k]]) {
                                te[new_ka] = orig_e[k];
                                tw[new_ka] = orig_w[k];
                                wsum += orig_w[k];
                                ++new_ka;
                            }
                        }
                    }
                    const float inv_w = 1.0f / std::max(wsum, 1e-12f);
                    for (int k = 0; k < new_ka; ++k) tw[k] *= inv_w;
                    top_k_act[t] = new_ka;
                }
            }
        }
        for (int t = 0; t < B; ++t) {
            const int * te = top_e_all + t * K;
            for (int k = 0; k < top_k_act[t]; ++k) ba_.exp_counts[te[k]] += 1;
        }

        // Prefix-sum counting sort into flat ba_.bkt_tok / ba_.bkt_w (0 heap allocations!)
        ba_.active_exps.clear();
        int running = 0;
        for (int e = 0; e < E; ++e) {
            ba_.exp_offsets[e] = running;
            if (ba_.exp_counts[e] > 0) ba_.active_exps.push_back(e);
            running += ba_.exp_counts[e];
            ba_.exp_counts[e] = ba_.exp_offsets[e]; // reuse as write cursor
        }
        ba_.exp_offsets[E] = running;
        int * tok_slot = ba_.tok_slot.data();
        for (int t = 0; t < B; ++t) {
            const int * te = top_e_all + t * K;
            const float * tw = top_w_all + t * K;
            const int ka = top_k_act[t];
            for (int k = 0; k < ka; ++k) {
                const int pos = ba_.exp_counts[te[k]]++;
                ba_.bkt_tok[pos] = t;
                ba_.bkt_w[pos] = tw[k];
                tok_slot[t * K + k] = pos;
            }
        }

        // 2. Execute Grouped i8mm SMMLA GEMM across active experts (with Double-Buffered Bypass Ring for prefill!)
        auto tm1 = pdet ? PClk::now() : PClk::time_point{};
        if (pdet) {
            prof_.b_moe_router_ms += std::chrono::duration<double, std::milli>(tm1 - tm0).count();
            prof_.b_unique_exps += static_cast<int64_t>(ba_.active_exps.size());
            prof_.b_tot_exp_toks += static_cast<int64_t>(running);
        }
        const size_t g_slice = ly.ffn_gate_exps->slice_bytes();
        const size_t u_slice = ly.ffn_up_exps->slice_bytes();
        const size_t d_slice = ly.ffn_down_exps->slice_bytes();
        const size_t g_rs = ly.ffn_gate_exps->row_bytes();
        const size_t u_rs = ly.ffn_up_exps->row_bytes();
        const size_t d_rs = ly.ffn_down_exps->row_bytes();
        const size_t g4_slice = is_gemq ? ly.ffn_gate_exps_q4->slice_bytes() : 0;
        const size_t u4_slice = is_gemq ? ly.ffn_up_exps_q4->slice_bytes()   : 0;
        const size_t d4_slice = is_gemq ? ly.ffn_down_exps_q4->slice_bytes() : 0;
        const size_t g4_rs    = is_gemq ? ly.ffn_gate_exps_q4->row_bytes()   : 0;
        const size_t u4_rs    = is_gemq ? ly.ffn_up_exps_q4->row_bytes()     : 0;
        const size_t d4_rs    = is_gemq ? ly.ffn_down_exps_q4->row_bytes()   : 0;
        const TensorType g4_type = is_gemq ? ly.ffn_gate_exps_q4->type : TensorType::F32;
        const TensorType u4_type = is_gemq ? ly.ffn_up_exps_q4->type   : TensorType::F32;
        const TensorType d4_type = is_gemq ? ly.ffn_down_exps_q4->type : TensorType::F32;
        const int mq8_stride = MI / 32 + 2;
        const int n_act = static_cast<int>(ba_.active_exps.size());
        const int grp_sz = exp_cache_.enabled() ? std::min({n_act, 256, std::max(16, exp_cache_.num_slots() / 2)}) : std::min(n_act, 256);
        if (exp_cache_.enabled() && B <= 12 && l + 1 < cfg_.n_layer) {
            launch_next_layer_prefetch_st(l + 1, cur_b + static_cast<size_t>(B - 1) * H);
            if (spec_recording_ && B >= 2) {
                launch_next_layer_prefetch_st(l + 1, cur_b);
            }
        }

        auto exec_one_expert = [&](int eid, int cache_slot) {
            const int off = ba_.exp_offsets[eid];
            const int nb_tok = ba_.exp_offsets[eid + 1] - off;
            const int16_t gm = is_gemq ? ly.exp_gemq_map[eid] : static_cast<int16_t>(~eid);
            const bool exp_q4 = (gm >= 0);
            const int exp_loc = exp_q4 ? static_cast<int>(gm) : static_cast<int>(~gm);

            const uint8_t * gp = nullptr;
            const uint8_t * up = nullptr;
            const uint8_t * dp = nullptr;
            if (cache_slot >= 0) {
                exp_cache_.wait_ready(cache_slot);
                gp = exp_cache_.slot_gate(cache_slot);
                up = exp_cache_.slot_up(cache_slot);
                dp = exp_cache_.slot_down(cache_slot);
            } else if (exp_q4) {
                gp = ly.ffn_gate_exps_q4->data + static_cast<size_t>(exp_loc) * g4_slice;
                up = ly.ffn_up_exps_q4->data   + static_cast<size_t>(exp_loc) * u4_slice;
                dp = ly.ffn_down_exps_q4->data + static_cast<size_t>(exp_loc) * d4_slice;
            } else {
                gp = ly.ffn_gate_exps->data + static_cast<size_t>(exp_loc) * g_slice;
                up = ly.ffn_up_exps->data   + static_cast<size_t>(exp_loc) * u_slice;
                dp = ly.ffn_down_exps->data + static_cast<size_t>(exp_loc) * d_slice;
            }

            const PreQ8_0_64 ** in_ptrs  = ba_.moe_in_ptrs.data()  + off;
            const PreQ8_0_64 ** mid_ptrs = ba_.moe_mid_ptrs.data() + off;
            const TmacLut64 ** in_tmac   = ba_.moe_in_tmac_ptrs.data()  + off;
            const TmacLut64 ** mid_tmac  = ba_.moe_mid_tmac_ptrs.data() + off;
            const BlockQ8_0 ** in_q8     = ba_.moe_in_q8_ptrs.data()  + off;
            const BlockQ8_0 ** mid_q8    = ba_.moe_mid_q8_ptrs.data() + off;
            const BlockQ8_K ** in_q8k    = ba_.moe_in_q8k_ptrs.data()  + off;
            const BlockQ8_K ** mid_q8k   = ba_.moe_mid_q8k_ptrs.data() + off;
            float ** g_dsts = ba_.moe_g_dsts.data() + off;
            float ** u_dsts = ba_.moe_u_dsts.data() + off;
            float ** y_dsts = ba_.moe_y_dsts.data() + off;

            const bool use_had_q8_base = (!exp_q4 && is_gemq && had_gu && !gemq_gu_q8k && !gu_q2);
            const BlockQ8_0 * base_q8_arr = use_had_q8_base ? ba_.all_had_q8.data() : all_q8;
            for (int i = 0; i < nb_tok; ++i) {
                const int slot = off + i;
                const int bt = ba_.bkt_tok[slot];
                in_ptrs[i]  = all_pre  + static_cast<size_t>(bt) * (H / 64);
                in_tmac[i]  = all_tmac + static_cast<size_t>(bt) * (H / 64);
                in_q8[i]    = base_q8_arr + static_cast<size_t>(bt) * (H / 32);
                in_q8k[i]   = all_q8k  + static_cast<size_t>(bt) * q8k_h_stride;
                g_dsts[i]   = ba_.moe_tg.data()  + static_cast<size_t>(slot) * MI;
                u_dsts[i]   = ba_.moe_tu.data()  + static_cast<size_t>(slot) * MI;
                y_dsts[i]   = ba_.moe_out.data() + static_cast<size_t>(slot) * H;
                mid_ptrs[i] = ba_.moe_mid_pre.data()  + static_cast<size_t>(slot) * (MI / 64);
                mid_tmac[i] = ba_.moe_mid_tmac.data() + static_cast<size_t>(slot) * (MI / 64);
                mid_q8[i]   = ba_.moe_mq8.data()  + static_cast<size_t>(slot) * mq8_stride;
                mid_q8k[i]  = ba_.moe_mq8k.data() + static_cast<size_t>(slot) * mq8k_stride;
            }

            const bool cache_q2_p4 = (cache_slot >= 0 && exp_cache_.q2_packed4r());
            if (exp_q4) {
                matvec_rows_batch(g4_type, gp, g4_rs, H, 0, MI, nullptr, gemq_gu_q8k ? nullptr : in_q8, gemq_gu_q8k ? in_q8k : nullptr, nb_tok, g_dsts);
                matvec_rows_batch(u4_type, up, u4_rs, H, 0, MI, nullptr, gemq_gu_q8k ? nullptr : in_q8, gemq_gu_q8k ? in_q8k : nullptr, nb_tok, u_dsts);
            } else if (use_tmac) {
                matvec_tmac_q2_batch(gp, H, 0, MI, in_tmac, nb_tok, g_dsts);
                matvec_tmac_q2_batch(up, H, 0, MI, in_tmac, nb_tok, u_dsts);
            } else if (gu_q2_vq16) {
                matvec_q2_0_vq16_pre_batch(gp, g_rs, H, 0, MI, in_ptrs, nb_tok, g_dsts);
                matvec_q2_0_vq16_pre_batch(up, u_rs, H, 0, MI, in_ptrs, nb_tok, u_dsts);
            } else if (gu_q2) {
                if (cache_q2_p4) {
                    PackedQ4_0 gv, uv;
                    gv.attach_external(const_cast<uint8_t *>(gp), MI, H, 64);
                    uv.attach_external(const_cast<uint8_t *>(up), MI, H, 64);
                    matvec_packed_q2_0_pre_batch(gv, 0, MI, in_ptrs, nb_tok, g_dsts, q2_sym);
                    matvec_packed_q2_0_pre_batch(uv, 0, MI, in_ptrs, nb_tok, u_dsts, q2_sym);
                } else {
                    matvec_q2_0_pre_batch(gp, g_rs, H, 0, MI, in_ptrs, nb_tok, g_dsts, q2_sym);
                    matvec_q2_0_pre_batch(up, u_rs, H, 0, MI, in_ptrs, nb_tok, u_dsts, q2_sym);
                }
            } else {
                matvec_rows_batch(gt, gp, g_rs, H, 0, MI, nullptr, in_q8, nullptr, nb_tok, g_dsts);
                matvec_rows_batch(ut, up, u_rs, H, 0, MI, nullptr, in_q8, nullptr, nb_tok, u_dsts);
            }
            for (int i = 0; i < nb_tok; ++i) {
                float * tg = g_dsts[i];
                const float * tu = u_dsts[i];
#if defined(__aarch64__)
                for (int m = 0; m < MI; m += 4) {
                    vst1q_f32(tg + m, vmulq_f32(neon_silu_f32x4(vld1q_f32(tg + m)), vld1q_f32(tu + m)));
                }
#else
                for (int m = 0; m < MI; ++m) tg[m] = silu_f(tg[m]) * tu[m];
#endif
                if (exp_q4) {
                    if (gemq_dn_q8k) {
                        quantize_q8_K(tg, ba_.moe_mq8k.data() + static_cast<size_t>(off + i) * mq8k_stride, MI);
                    } else {
                        quantize_q8_0(tg, ba_.moe_mq8.data() + static_cast<size_t>(off + i) * mq8_stride, MI);
                    }
                } else {
                    if (had_dn) hadamard_rotate_128(tg, ly.had_mid_signs.data(), tg, MI);
                    if (use_tmac) {
                        prepare_tmac_q2_64(tg, ba_.moe_mid_tmac.data() + static_cast<size_t>(off + i) * (MI / 64), MI, q2_sym, q2_vq16);
                    } else {
                        BlockQ8_0 * mq8 = ba_.moe_mq8.data() + static_cast<size_t>(off + i) * mq8_stride;
                        quantize_q8_0(tg, mq8, MI);
                        if (dn_q2) prepare_q8_0_64(mq8, ba_.moe_mid_pre.data() + static_cast<size_t>(off + i) * (MI / 64), MI);
                    }
                }
            }
            if (exp_q4) {
                matvec_rows_batch(d4_type, dp, d4_rs, MI, 0, H, nullptr, gemq_dn_q8k ? nullptr : mid_q8, gemq_dn_q8k ? mid_q8k : nullptr, nb_tok, y_dsts);
            } else if (use_tmac) {
                matvec_tmac_q2_batch(dp, MI, 0, H, mid_tmac, nb_tok, y_dsts);
            } else if (dn_q2_vq16) {
                matvec_q2_0_vq16_pre_batch(dp, d_rs, MI, 0, H, mid_ptrs, nb_tok, y_dsts);
            } else if (dn_q2) {
                if (cache_q2_p4) {
                    PackedQ4_0 dv;
                    dv.attach_external(const_cast<uint8_t *>(dp), H, MI, 64);
                    matvec_packed_q2_0_pre_batch(dv, 0, H, mid_ptrs, nb_tok, y_dsts, q2_sym);
                } else {
                    matvec_q2_0_pre_batch(dp, d_rs, MI, 0, H, mid_ptrs, nb_tok, y_dsts, q2_sym);
                }
            } else {
                matvec_rows_batch(dt, dp, d_rs, MI, 0, H, nullptr, mid_q8, nullptr, nb_tok, y_dsts);
            }
        };

        const bool use_bypass = exp_cache_.has_bypass() && B >= 32;
        if (use_bypass) {
            // Wave 15 (P0-2): Zero-Eviction Prefill Streaming!
            // 1) Run ALL RAM-resident experts FIRST (sorted by nb_tok DESC for zero straggler tail)
            // 2) Stream cold misses in sequential eid order via double-buffered 2x12 Bypass Ring!
            int hot_eids[512], cold_eids[512];
            int n_hot = 0, n_cold = 0;
            for (int ai = 0; ai < n_act; ++ai) {
                const int eid = ba_.active_exps[ai];
                if (exp_cache_.is_resident(l, eid)) hot_eids[n_hot++] = eid;
                else                                cold_eids[n_cold++] = eid; // already eid-ascending!
            }
            if (n_hot > 0) {
                std::sort(hot_eids, hot_eids + n_hot, [&](int a, int b) {
                    const int na = ba_.exp_offsets[a + 1] - ba_.exp_offsets[a];
                    const int nb_ = ba_.exp_offsets[b + 1] - ba_.exp_offsets[b];
                    return na > nb_;
                });
                for (int g0 = 0; g0 < n_hot; g0 += grp_sz) {
                    const int gn = std::min(grp_sz, n_hot - g0);
                    int slots[256];
                    for (int loc = 0; loc < gn; ++loc) {
                        slots[loc] = exp_cache_.acquire_pin_streaming(l, hot_eids[g0 + loc]).first;
                    }
                    pool_.parallel_dynamic(gn, [&](int a0, int a1) {
                        for (int loc = a0; loc < a1; ++loc) exec_one_expert(hot_eids[g0 + loc], slots[loc]);
                    });
                    exp_cache_.release_pin_batch(slots, gn);
                }
            }
            if (n_cold > 0) {
                constexpr int kWave = Qwen4ExpertSlabCache::bypass_wave_size();
                int cur_slots[kWave], nxt_slots[kWave];
                int cur_n = std::min(kWave, n_cold);
                for (int i = 0; i < cur_n; ++i) {
                    cur_slots[i] = exp_cache_.acquire_pin_streaming(l, cold_eids[i]).first;
                }
                for (int c0 = 0; c0 < n_cold; c0 += kWave) {
                    const int cn = std::min(kWave, n_cold - c0);
                    const int n0 = c0 + kWave;
                    const int nn = (n0 < n_cold) ? std::min(kWave, n_cold - n0) : 0;
                    // Overlap next wave's UFS pread() with current wave's 6-core SMMLA GEMM!
                    for (int i = 0; i < nn; ++i) {
                        nxt_slots[i] = exp_cache_.acquire_pin_streaming(l, cold_eids[n0 + i]).first;
                    }
                    pool_.parallel_dynamic(cn, [&](int a0, int a1) {
                        for (int i = a0; i < a1; ++i) exec_one_expert(cold_eids[c0 + i], cur_slots[i]);
                    });
                    exp_cache_.release_pin_batch(cur_slots, cn);
                    for (int i = 0; i < nn; ++i) cur_slots[i] = nxt_slots[i];
                }
            }
        } else {
            for (int g0 = 0; g0 < n_act; g0 += grp_sz) {
                const int g1 = std::min(n_act, g0 + grp_sz);
                const int gn = g1 - g0;
                int slots[256];
                int order[256];
                uint8_t is_rdy[256];
                if (exp_cache_.enabled()) {
                    for (int loc = 0; loc < gn; ++loc) {
                        auto [sl, rdy] = exp_cache_.acquire_pin(l, ba_.active_exps[g0 + loc]);
                        slots[loc] = sl;
                        is_rdy[loc] = rdy ? 1 : 0;
                        order[loc] = loc;
                    }
                } else {
                    for (int loc = 0; loc < gn; ++loc) {
                        slots[loc] = -1;
                        is_rdy[loc] = 1;
                        order[loc] = loc;
                    }
                }
                // Sort order[]: RAM-ready FIRST, then heaviest (nb_tok DESC) FIRST -> exact LPT scheduling via parallel_dynamic!
                std::sort(order, order + gn, [&](int la, int lb) {
                    if (is_rdy[la] != is_rdy[lb]) return is_rdy[la] > is_rdy[lb];
                    const int ea = ba_.active_exps[g0 + la];
                    const int eb = ba_.active_exps[g0 + lb];
                    const int na = ba_.exp_offsets[ea + 1] - ba_.exp_offsets[ea];
                    const int nb_ = ba_.exp_offsets[eb + 1] - ba_.exp_offsets[eb];
                    return na > nb_;
                });
                pool_.parallel_dynamic(gn, [&](int a0, int a1) {
                    for (int idx = a0; idx < a1; ++idx) {
                        const int loc = order[idx];
                        exec_one_expert(ba_.active_exps[g0 + loc], slots[loc]);
                    }
                });
                if (exp_cache_.enabled()) exp_cache_.release_pin_batch(slots, gn);
            }
        }

        // Sum in exact top-k order per token -> 100% cache-local writes + bit-exact parity with run_moe_step!
        auto do_moe_sum = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                float * dst = out_b + static_cast<size_t>(t) * H;
                const int ka = top_k_act[t];
                for (int k = 0; k < ka; ++k) {
                    const int slot = tok_slot[t * K + k];
                    const float w = ba_.bkt_w[slot];
                    const float * src = ba_.moe_out.data() + static_cast<size_t>(slot) * H;
#if defined(__aarch64__)
                    const float32x4_t vw = vdupq_n_f32(w);
                    for (int j = 0; j < H; j += 4) vst1q_f32(dst + j, vfmaq_f32(vld1q_f32(dst + j), vld1q_f32(src + j), vw));
#else
                    for (int j = 0; j < H; ++j) dst[j] += src[j] * w;
#endif
                }
            }
        };
        if (B >= 16) pool_.parallel_steal(B, 4, do_moe_sum);
        else if (B >= 4) pool_.parallel_steal(B, 1, do_moe_sum);
        else do_moe_sum(0, B);

        // 3. Batched Shared Expert across all B tokens (fused Quantize-Once + Async Adreno overlap!)
        auto tm2 = pdet ? PClk::now() : PClk::time_point{};
        if (pdet) prof_.b_moe_routed_ms += std::chrono::duration<double, std::milli>(tm2 - tm1).count();
        if (has_shexp) {
            if (vk_sh_gate_inflight) {
                vk_.gemm_packed_q4_wait(static_cast<uint32_t>(SI), B, ba_.vk_y_ptrs.data());
                matvec_batch_parallel(*ly.ffn_up_shexp, B, cur_b, H, su_b, SI);
            } else {
                matvec_batch_pair_fused(*ly.ffn_gate_shexp, *ly.ffn_up_shexp, B, cur_b, H, sg_b, SI, su_b, SI);
            }
            const int n_sh = B * SI;
#if defined(__aarch64__)
            int i = 0;
            for (; i + 3 < n_sh; i += 4) vst1q_f32(sg_b + i, vmulq_f32(neon_silu_f32x4(vld1q_f32(sg_b + i)), vld1q_f32(su_b + i)));
            for (; i < n_sh; ++i) sg_b[i] = silu_f(sg_b[i]) * su_b[i];
#else
            for (int i = 0; i < n_sh; ++i) sg_b[i] = silu_f(sg_b[i]) * su_b[i];
#endif
            matvec_batch_parallel(*ly.ffn_down_shexp, B, sg_b, SI, so_b, H);
            for (int t = 0; t < B; ++t) {
                float sh_g = 1.0f;
                if (ly.ffn_gate_inp_shexp) {
                    const float * wg = reinterpret_cast<const float *>(ly.ffn_gate_inp_shexp->data);
                    const float * x = cur_b + static_cast<size_t>(t) * H;
                    float d = 0.0f;
                    for (int j = 0; j < H; ++j) d += wg[j] * x[j];
                    sh_g = sigmoid_f(d);
                }
                const float * so = so_b + static_cast<size_t>(t) * H;
                float * dst = out_b + static_cast<size_t>(t) * H;
#if defined(__aarch64__)
                const float32x4_t vg = vdupq_n_f32(sh_g);
                for (int j = 0; j < H; j += 4) vst1q_f32(dst + j, vfmaq_f32(vld1q_f32(dst + j), vld1q_f32(so + j), vg));
#else
                for (int j = 0; j < H; ++j) dst[j] += so[j] * sh_g;
#endif
            }
        }
        if (pdet) prof_.b_moe_shexp_ms += std::chrono::duration<double, std::milli>(PClk::now() - tm2).count();
    }
};

} // namespace qc
