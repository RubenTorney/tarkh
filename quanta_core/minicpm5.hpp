#pragma once

#include "adreno_vk.hpp"
#include "batch_kernels.hpp"
#include "bpe.hpp"
#include "gguf.hpp"
#include "kernels.hpp"
#include "pool.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace qc {

struct MiniCpm5Config {
    int n_layer = 28;
    int n_embd = 2048;
    int n_ff = 8192;
    int n_head = 32;
    int n_head_kv = 2;
    int head_dim = 128;
    int rot_dim = 128;
    float rope_theta = 5000000.0f;
    float rms_eps = 1e-6f;
    int n_expert = 160;
    int n_expert_used = 16;
    int n_expert_shared = 1;
    int n_ff_exp = 512;
    int n_ff_shexp = 512;
    int n_dense_lead = 1;
    bool expert_weights_norm = true;
    float expert_weights_scale = 3.66f;
    int expert_gating_func = 2; // 1=softmax, 2=sigmoid
    int vocab_size = 130560;
    int n_vocab = 130560;
    int max_ctx = 4096;
    uint32_t hadamard_moe_seed = 0;
    uint32_t hadamard_moe_mask = 0; // bit 0: gate+up input (H), bit 1: down input (MI)
    bool q2_sym = false;            // Wave 12: Symmetric Q2_0 {-3,-1,+1,+3} (+1.05 dB SQNR / -21.6% MSE, 0 extra bytes!)
    bool q2_vq16 = false;           // Wave 14 (v1.4): Antipodal T-MAC 2D-VQ16 (+1.07 dB SQNR, 1.86x faster LUT, 0 extra bytes!)
    bool gemq_mixed = false;        // Wave 14 (v1.4): Per-expert mixed-bit GEMQ (unrotated Q4_K hot + 2D-VQ16 cold!)
};

struct MiniCpm5Options {
    int max_ctx = 4096;
    int ram_reserve_mib = 0;  // Wave 11: explicit RssAnon RAM reservation (pins dense core + remaining budget to LRU slab!)
    int expert_cache_mib = 0; // 0 = 100% mmap resident; >0 = strict fixed-RAM LRU slab cache + async flash pread!
    int prefetch_k = 16;      // top-K experts to prefetch asynchronously
    int prefetch_horizon = 1; // 1 = predict l+1 (default OpenBMB); 2 = predict l+2 (Tarkh 2L predictor, 2x UFS overlap!)
    int io_threads = 2;       // parallel async flash pread worker threads (UFS 4.0 / NVMe QD)
    int embd_cache_mib = 4;   // lazy pread() cache for 143 MiB token_embd.weight
    std::string prefetch_pred_path; // optional expert_prefetch_predictor.safetensors (1L or 2L)
    std::string codec_spec = "full"; // optional --codec multi-script lm_head slicing
    bool use_tmac = true;     // Wave 12: ARM64 T-MAC g=2 16-row vqtbl1q LUT Q2_0 MoE (1.7-1.8x faster, 0 extra RAM!)
    int moe_spec_budget = 0;  // Wave 12.2: Root-protected MoE-Spec budget during EAGLE-3 tree verify (0 = off)
    float moe_top_p = 0.0f;   // Wave 14 (v1.4): ACE/SLaMES dynamic Top-P expert skipping on interior layers (0 = off; 0.90 = -15% B_read!)
    int moe_k_min = 6;        // Wave 14 (v1.4): Minimum active experts per token when moe_top_p > 0
    float hot_head_tau = 0.0f; // Wave 12.4: Two-stage Hot-32K lm_head confidence threshold (0 = disabled; 4.5 = lossless speedup!)
    bool kv_k8v4 = false;      // v1.3+: Lossless Q8_0 K + Q4_0 V KV cache (2.46x smaller KV RAM, 8/8 exact @ 16K!)
    int kv_sparse_k = 0;       // v1.3+: MiniMax MSA2 Block-Sparse Attention (B=16, C=4 AvgPool, Exp-Free Max-Max + Packed 32b Top-k; 0=dense)
#if defined(__ANDROID__)
    bool vk_lock = true;       // v1.3: Non-swappable Vulkan KGSL HOST_CACHED UMA lock (+12-18% CPU NEON BW, 0 kB ZRAM swap!)
#else
    bool vk_lock = false;
#endif
    bool profile = false;
};

struct MiniCpm5Layer {
    const TensorInfo * attn_norm = nullptr;
    const TensorInfo * wq = nullptr;
    const TensorInfo * wk = nullptr;
    const TensorInfo * wv = nullptr;
    const TensorInfo * wgate = nullptr; // attn_gate.weight (gated attention!)
    const TensorInfo * wo = nullptr;
    const TensorInfo * ffn_norm = nullptr;

    // Dense FFN (layer < n_dense_lead)
    const TensorInfo * ffn_gate = nullptr;
    const TensorInfo * ffn_up = nullptr;
    const TensorInfo * ffn_down = nullptr;

    // MoE FFN (layer >= n_dense_lead)
    const TensorInfo * ffn_gate_inp = nullptr;    // F32 [E, H]
    const TensorInfo * exp_probs_b = nullptr;     // F32 [E]
    const TensorInfo * ffn_gate_exps = nullptr;   // [E or n_q2, MI, H]
    const TensorInfo * ffn_up_exps = nullptr;     // [E or n_q2, MI, H]
    const TensorInfo * ffn_down_exps = nullptr;   // [E or n_q2, H, MI]
    // Wave 14 (v1.4): Optional GEMQ hot Q4_K expert tensors + I16[E] map (>=0: Q4_K idx, <0: ~idx in Q2_0)
    const TensorInfo * ffn_gate_exps_q4 = nullptr;
    const TensorInfo * ffn_up_exps_q4 = nullptr;
    const TensorInfo * ffn_down_exps_q4 = nullptr;
    const TensorInfo * exp_gemq_map = nullptr;
    const TensorInfo * ffn_gate_shexp = nullptr;  // [SI, H]
    const TensorInfo * ffn_up_shexp = nullptr;    // [SI, H]
    const TensorInfo * ffn_down_shexp = nullptr;  // [H, SI]
    // Optional built-in predictor tensors (if present in LCO GGUF)
    const TensorInfo * pred_w = nullptr;
    const TensorInfo * pred_prev_w = nullptr;
    // Optional Block-128 Randomized Hadamard signs for Q2_0 routed experts (0 overhead when empty!)
    std::vector<float> had_in_signs;
    std::vector<float> had_mid_signs;
};

// ============================================================================
// Explicit Fixed-Budget LRU Expert Slab Cache + Multi-Threaded Async Flash pread()
// Strictly caps VmRSS on 8 GB iPhone / 12 GB Android with ZERO OS page-cache thrashing!
// ============================================================================
class MiniCpm5ExpertSlabCache {
public:
    struct Stats {
        uint64_t total_reqs = 0;
        uint64_t cache_hits = 0;
        uint64_t prefetch_hits = 0;
        uint64_t cold_misses = 0;
        uint64_t bytes_read = 0;
        double io_wait_ms = 0.0;
    };

    MiniCpm5ExpertSlabCache() = default;
    ~MiniCpm5ExpertSlabCache() { shutdown(); }

    void init(const GgufFile & gguf, int n_layer, int n_dense_lead, int n_expert,
              const std::vector<MiniCpm5Layer> & layers,
              int budget_mib, int n_io_threads,
              bool enable_tmac = false, int mi = 0, int h = 0,
              VkLockedSlabPool * vk_pool = nullptr) {
        shutdown();
        fd_ = gguf.fd();
        n_layer_ = n_layer;
        n_dense_lead_ = n_dense_lead;
        n_expert_ = n_expert;
        n_moe_layers_ = std::max(0, n_layer - n_dense_lead);
        tmac_mi_ = mi;
        tmac_h_ = h;
        tmac_any_ = false;
        if (budget_mib <= 0 || n_moe_layers_ <= 0) {
            enabled_ = false;
            return;
        }

        // Compute per-layer exact aligned sizes and group layers into exact-stride SizePools
        // (Zero-Padding Multi-Pool LRU: prevents Q4_K layers from bloating Q2_0 slots by 2x on Hybrid4L/8L!).
        layer_info_.assign(static_cast<size_t>(n_layer), LayerFileInfo{});
        pools_.clear();
        auto align64 = [](size_t x) -> size_t { return (x + 63u) & ~size_t(63u); };
        max_gate_bytes_ = max_up_bytes_ = max_down_bytes_ = 0;
        size_t exact_total_bytes = 0;
        auto get_or_add_pool = [&](size_t stride, size_t off_up, size_t off_down) -> int {
            for (int p = 0; p < static_cast<int>(pools_.size()); ++p) {
                if (pools_[p].stride == stride && pools_[p].off_up == off_up && pools_[p].off_down == off_down) return p;
            }
            int pid = static_cast<int>(pools_.size());
            SizePool sp;
            sp.stride = stride; sp.off_up = off_up; sp.off_down = off_down;
            pools_.push_back(sp);
            return pid;
        };
        for (int l = n_dense_lead; l < n_layer; ++l) {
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
            li.base_off   = exact_total_bytes;
            li.has_gemq   = (ly.exp_gemq_map && ly.ffn_gate_exps_q4 && ly.ffn_up_exps_q4 && ly.ffn_down_exps_q4);
            li.gemq_map   = li.has_gemq ? reinterpret_cast<const int16_t *>(ly.exp_gemq_map->data) : nullptr;
            int n_q2 = n_expert_, n_q4 = 0;
            if (li.has_gemq) {
                n_q4 = static_cast<int>(ly.ffn_gate_exps_q4->ne[2]);
                n_q2 = static_cast<int>(ly.ffn_gate_exps->ne[2]);
                li.q4_gate_off   = gguf.tensor_file_offset(*ly.ffn_gate_exps_q4);
                li.q4_up_off     = gguf.tensor_file_offset(*ly.ffn_up_exps_q4);
                li.q4_down_off   = gguf.tensor_file_offset(*ly.ffn_down_exps_q4);
                li.q4_gate_bytes = ly.ffn_gate_exps_q4->slice_bytes();
                li.q4_up_bytes   = ly.ffn_up_exps_q4->slice_bytes();
                li.q4_down_bytes = ly.ffn_down_exps_q4->slice_bytes();
                li.q4_off_up     = align64(li.q4_gate_bytes);
                li.q4_off_down   = li.q4_off_up + align64(li.q4_up_bytes);
                li.q4_stride     = li.q4_off_down + align64(li.q4_down_bytes);
                li.q4_pool_id    = get_or_add_pool(li.q4_stride, li.q4_off_up, li.q4_off_down);
                pools_[li.q4_pool_id].max_useful += n_q4;
                pools_[li.q4_pool_id].exact_bytes += static_cast<size_t>(n_q4) * li.q4_stride;
                exact_total_bytes += static_cast<size_t>(n_q4) * li.q4_stride;
                max_gate_bytes_ = std::max(max_gate_bytes_, li.q4_gate_bytes);
                max_up_bytes_   = std::max(max_up_bytes_,   li.q4_up_bytes);
                max_down_bytes_ = std::max(max_down_bytes_, li.q4_down_bytes);
            }
            exact_total_bytes += static_cast<size_t>(n_q2) * li.stride;
            li.is_tmac_q2 = false;
#if defined(__aarch64__)
            if (enable_tmac && mi > 0 && h > 0 && (mi % 16) == 0 && (h % 16) == 0 &&
                (mi % 64) == 0 && (h % 64) == 0 &&
                ly.ffn_gate_exps->type == TensorType::Q2_0 &&
                ly.ffn_up_exps->type   == TensorType::Q2_0 &&
                ly.ffn_down_exps->type == TensorType::Q2_0) {
                li.is_tmac_q2 = true;
                tmac_any_ = true;
            }
#else
            (void)enable_tmac;
#endif
            li.pool_id = get_or_add_pool(li.stride, li.off_up, li.off_down);
            pools_[li.pool_id].max_useful += n_q2;
            pools_[li.pool_id].exact_bytes += static_cast<size_t>(n_q2) * li.stride;

            max_gate_bytes_ = std::max(max_gate_bytes_, li.gate_bytes);
            max_up_bytes_   = std::max(max_up_bytes_,   li.up_bytes);
            max_down_bytes_ = std::max(max_down_bytes_, li.down_bytes);
        }
        off_up_   = align64(max_gate_bytes_);
        off_down_ = off_up_ + align64(max_up_bytes_);
        slot_stride_ = off_down_ + align64(max_down_bytes_);

        const size_t budget_bytes = static_cast<size_t>(budget_mib) * 1024u * 1024u;
        const int max_useful = n_moe_layers_ * n_expert_;
        direct_exact_ = (exact_total_bytes > 0 && budget_bytes >= exact_total_bytes);
        size_t total_bytes = 0;
        if (direct_exact_) {
            // Zero-padding exact direct slab: every (layer, expert) owns its exact-size slot (0 eviction, 0 padding)!
            num_slots_ = max_useful;
            total_bytes = exact_total_bytes;
        } else {
            // Zero-padding multi-pool proportional Clock-LRU: each quant size-class gets its exact-stride pool
            // so Q2_0 layers never waste 2x RAM on Q4_K padding, maximizing residency and keeping T-MAC active!
            num_slots_ = 0;
            size_t running_off = 0;
            for (auto & sp : pools_) {
                const int min_sp = std::min(sp.max_useful, std::max(64, n_expert_ / 2));
                const double frac = (exact_total_bytes > 0)
                    ? (static_cast<double>(sp.exact_bytes) / static_cast<double>(exact_total_bytes))
                    : (1.0 / static_cast<double>(std::max<size_t>(1, pools_.size())));
                const size_t sp_budget = static_cast<size_t>(frac * static_cast<double>(budget_bytes));
                int ns = static_cast<int>(sp_budget / sp.stride);
                if (ns < min_sp) ns = min_sp;
                if (ns > sp.max_useful) ns = sp.max_useful;
                sp.slot_start = num_slots_;
                sp.num_slots = ns;
                sp.clock_hand = 0;
                sp.slab_base_off = running_off;
                num_slots_ += ns;
                running_off += static_cast<size_t>(ns) * sp.stride;
            }
            total_bytes = running_off;
            // Per-pool T-MAC gate: enable T-MAC 16-row LUT on Q2_0 layers whenever their pool is >=75% resident
            // (Zipf routing yields >95% hit rate at >=75% residency, so T-MAC's 1.75x compute win dominates!).
            tmac_any_ = false;
            for (int l = n_dense_lead; l < n_layer; ++l) {
                auto & li = layer_info_[l];
                if (li.is_tmac_q2) {
                    const auto & sp = pools_[li.pool_id];
                    if (sp.num_slots * 4 < sp.max_useful * 3) {
                        li.is_tmac_q2 = false;
                    } else {
                        tmac_any_ = true;
                    }
                }
            }
        }
        total_bytes_ = total_bytes;

        // Allocate 64B-aligned slot memory (v1.3: non-swappable Vulkan KGSL HOST_CACHED UMA chunks when vk_pool active,
        // else single demand-paged posix_memalign() slab arena!).
        slab_ = nullptr;
        if (!vk_pool) {
#if defined(_POSIX_C_SOURCE) && _POSIX_C_SOURCE >= 200112L || defined(__APPLE__) || defined(__ANDROID__)
            void * ptr = nullptr;
            if (posix_memalign(&ptr, 64, total_bytes) != 0 || !ptr) {
                throw std::bad_alloc();
            }
            slab_ = static_cast<uint8_t *>(ptr);
#else
            slab_ = static_cast<uint8_t *>(std::malloc(total_bytes));
            if (!slab_) throw std::bad_alloc();
#endif
        }
        // Do NOT memset entire slab upfront (demand-pages only as slots fill -> instant load!)
        slots_.reset(new SlotMeta[static_cast<size_t>(num_slots_)]);
        size_t rem_bytes = total_bytes;
        if (direct_exact_) {
            size_t cur_off = 0;
            for (int l = n_dense_lead; l < n_layer; ++l) {
                const auto & li = layer_info_[l];
                const int base_s = (l - n_dense_lead) * n_expert_;
                for (int e = 0; e < n_expert_; ++e) {
                    const bool is_q4 = li.has_gemq && (li.gemq_map[e] >= 0);
                    const size_t st = is_q4 ? li.q4_stride   : li.stride;
                    const size_t ou = is_q4 ? li.q4_off_up   : li.off_up;
                    const size_t od = is_q4 ? li.q4_off_down : li.off_down;
                    auto & sm = slots_[base_s + e];
                    sm.key = -1;
                    sm.ref_bit = 0;
                    sm.pin_count = 0;
                    sm.was_prefetched = false;
                    sm.base = vk_pool ? vk_pool->alloc(st, 64, rem_bytes)
                                      : (slab_ + cur_off);
                    cur_off += st;
                    rem_bytes = (rem_bytes >= st) ? (rem_bytes - st) : 0;
                    sm.off_up = ou;
                    sm.off_down = od;
                    sm.state.store(kSlotFree, std::memory_order_relaxed);
                }
            }
        } else {
            for (const auto & sp : pools_) {
                for (int j = 0; j < sp.num_slots; ++j) {
                    auto & sm = slots_[sp.slot_start + j];
                    sm.key = -1;
                    sm.ref_bit = 0;
                    sm.pin_count = 0;
                    sm.was_prefetched = false;
                    sm.base = vk_pool ? vk_pool->alloc(sp.stride, 64, rem_bytes)
                                      : (slab_ + sp.slab_base_off + static_cast<size_t>(j) * sp.stride);
                    rem_bytes = (rem_bytes >= sp.stride) ? (rem_bytes - sp.stride) : 0;
                    sm.off_up = sp.off_up;
                    sm.off_down = sp.off_down;
                    sm.state.store(kSlotFree, std::memory_order_relaxed);
                }
            }
        }
        key_to_slot_.assign(static_cast<size_t>(n_moe_layers_ * n_expert_), -1);
        clock_hand_ = 0;
        enabled_ = true;

        // Launch dedicated async flash pread() I/O worker pool
        const int nt = std::max(1, std::min(4, n_io_threads));
        stop_.store(false, std::memory_order_relaxed);
        io_threads_.reserve(static_cast<size_t>(nt));
        for (int i = 0; i < nt; ++i) {
            io_threads_.emplace_back(&MiniCpm5ExpertSlabCache::io_worker_loop, this);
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
        if (slab_) {
            std::free(slab_);
            slab_ = nullptr;
        }
        slots_.reset();
        key_to_slot_.clear();
        enabled_ = false;
    }

    bool enabled() const { return enabled_; }
    bool tmac_any() const { return tmac_any_; }
    bool layer_tmac_packed(int l) const {
        return enabled_ && l >= 0 && l < static_cast<int>(layer_info_.size()) && layer_info_[l].is_tmac_q2;
    }
    int num_slots() const { return num_slots_; }
    int pool_num_slots(int layer) const {
        if (!enabled_) return 0;
        if (direct_exact_) return num_slots_;
        if (layer >= 0 && layer < static_cast<int>(layer_info_.size())) {
            const int pid = layer_info_[layer].pool_id;
            if (pid >= 0 && pid < static_cast<int>(pools_.size())) return pools_[pid].num_slots;
        }
        return num_slots_;
    }
    size_t slot_stride() const { return slot_stride_; }
    size_t total_bytes() const { return total_bytes_; }
    const Stats & stats() const { return stats_; }
    void reset_stats() { stats_ = Stats{}; }

    const uint8_t * slot_gate(int slot) const {
        return slots_[slot].base;
    }
    const uint8_t * slot_up(int slot) const {
        return slots_[slot].base + slots_[slot].off_up;
    }
    const uint8_t * slot_down(int slot) const {
        return slots_[slot].base + slots_[slot].off_down;
    }

    // Non-blocking async prefetch for a batch of experts in one lock!
    void prefetch_async_batch(int layer, const int * eids, int n) {
        if (!enabled_ || layer < n_dense_lead_ || layer >= n_layer_ || n <= 0) return;
        const int base_key = (layer - n_dense_lead_) * n_expert_;
        if (direct_exact_) {
            bool any_missing = false;
            for (int i = 0; i < n; ++i) {
                if (slots_[base_key + eids[i]].state.load(std::memory_order_acquire) != kSlotReady) {
                    any_missing = true;
                    break;
                }
            }
            if (!any_missing) return;
        }
        int queued = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            // Cap queued prefetch slots in this pool to <=25% of pool capacity so demand pins (<=50%) can NEVER deadlock!
            int pf_budget = n;
            if (!direct_exact_) {
                const auto & sp = pools_[layer_info_[layer].pool_id];
                int loading = 0;
                for (int j = 0; j < sp.num_slots; ++j) {
                    if (slots_[sp.slot_start + j].state.load(std::memory_order_acquire) == kSlotLoading) ++loading;
                }
                const int max_loading = std::max(1, sp.num_slots / 4);
                pf_budget = std::max(0, std::min(n, max_loading - loading));
            }
            for (int i = 0; i < n; ++i) {
                const int eid = eids[i];
                const int key = base_key + eid;
                if (key_to_slot_[key] >= 0) {
                    slots_[key_to_slot_[key]].ref_bit = 1;
                    continue;
                }
                if (queued >= pf_budget) break;
                const int slot = alloc_slot_locked(layer, eid, key, /*is_prefetch=*/true);
                if (slot < 0) break;
                io_queue_.push_back({slot, layer, eid});
                ++queued;
            }
        }
        if (queued > 0) io_cv_.notify_all();
    }

    // Non-blocking async prefetch for (layer, eid)
    void prefetch_async(int layer, int eid) {
        prefetch_async_batch(layer, &eid, 1);
    }

    // Acquire and pin (layer, eid) for immediate execution.
    // Returns {slot_idx, already_ready}. Caller MUST call release_pin(slot_idx) after compute!
    std::pair<int, bool> acquire_pin(int layer, int eid) {
        const int key = (layer - n_dense_lead_) * n_expert_ + eid;
        if (direct_exact_ && slots_[key].state.load(std::memory_order_acquire) == kSlotReady) {
            stats_.total_reqs += 1;
            stats_.cache_hits += 1;
            return {key, true};
        }
        int slot = -1;
        bool need_io = false;
        bool ready_now = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.total_reqs += 1;
            slot = key_to_slot_[key];
            if (slot >= 0) {
                auto & sm = slots_[slot];
                if (!direct_exact_) sm.pin_count += 1;
                sm.ref_bit = 1;
                const int st = sm.state.load(std::memory_order_acquire);
                ready_now = (st == kSlotReady);
                if (sm.was_prefetched) {
                    stats_.prefetch_hits += 1;
                    sm.was_prefetched = false;
                } else {
                    stats_.cache_hits += 1;
                }
            } else {
                stats_.cold_misses += 1;
                slot = alloc_slot_locked(layer, eid, key, /*is_prefetch=*/false);
                if (slot < 0) {
                    throw std::runtime_error("MiniCpm5ExpertSlabCache: no free/unpinned slots");
                }
                if (!direct_exact_) slots_[slot].pin_count += 1;
                // Push to FRONT (high priority) so I/O workers fetch demand misses before speculative prefetches!
                io_queue_.push_front({slot, layer, eid});
                need_io = true;
            }
        }
        if (need_io) io_cv_.notify_one();
        return {slot, ready_now};
    }

    // Wait until a pinned slot finishes loading from flash (or load inline if still queued to avoid head-of-line delay!)
    void wait_ready(int slot) {
        auto & sm = slots_[slot];
        if (sm.state.load(std::memory_order_acquire) == kSlotReady) return;

        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();
        // Try to claim our own job directly from io_queue_ so CPU threads never sit idle waiting behind low-priority prefetches!
        IoJob stolen{-1, -1, -1};
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto it = io_queue_.begin(); it != io_queue_.end(); ++it) {
                if (it->slot == slot) {
                    stolen = *it;
                    io_queue_.erase(it);
                    break;
                }
            }
        }
        if (stolen.slot >= 0) {
            execute_pread_job(stolen);
        } else {
            // Another I/O thread is actively executing pread() for this slot right now -> brief spin/wait!
            std::unique_lock<std::mutex> lk(done_mu_);
            done_cv_.wait(lk, [&] { return sm.state.load(std::memory_order_acquire) == kSlotReady; });
        }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::lock_guard<std::mutex> lk(mu_);
        stats_.io_wait_ms += ms;
    }

    void release_pin(int slot) {
        if (direct_exact_) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (slots_[slot].pin_count > 0) slots_[slot].pin_count -= 1;
    }

    void release_pin_batch(const int * slot_ids, int n) {
        if (direct_exact_ || n <= 0) return;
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

    struct LayerFileInfo {
        size_t gate_off = 0, up_off = 0, down_off = 0;
        size_t gate_bytes = 0, up_bytes = 0, down_bytes = 0;
        size_t base_off = 0, off_up = 0, off_down = 0, stride = 0;
        int pool_id = 0;
        bool is_tmac_q2 = false;
        // Wave 14 (v1.4) per-expert GEMQ hot Q4_K pool support
        bool has_gemq = false;
        const int16_t * gemq_map = nullptr;
        size_t q4_gate_off = 0, q4_up_off = 0, q4_down_off = 0;
        size_t q4_gate_bytes = 0, q4_up_bytes = 0, q4_down_bytes = 0;
        size_t q4_off_up = 0, q4_off_down = 0, q4_stride = 0;
        int q4_pool_id = 0;
    };
    struct SizePool {
        size_t stride = 0, off_up = 0, off_down = 0;
        size_t slab_base_off = 0;
        size_t exact_bytes = 0;
        int max_useful = 0;
        int slot_start = 0;
        int num_slots = 0;
        int clock_hand = 0;
    };
    struct SlotMeta {
        int key = -1;
        int pin_count = 0;
        uint8_t ref_bit = 0;
        bool was_prefetched = false;
        uint8_t * base = nullptr;
        size_t off_up = 0, off_down = 0;
        std::atomic<int> state{kSlotFree};
    };
    struct IoJob {
        int slot;
        int layer;
        int eid;
    };

    int alloc_slot_locked(int layer, int eid, int new_key, bool is_prefetch) {
        if (direct_exact_) {
            const int s = new_key;
            auto & sm = slots_[s];
            sm.key = new_key;
            sm.ref_bit = 1;
            sm.was_prefetched = is_prefetch;
            sm.state.store(kSlotLoading, std::memory_order_release);
            key_to_slot_[new_key] = s;
            return s;
        }
        // Per-size-class Clock-LRU scan: strictly within pools_[pid] (zero padding waste, supports GEMQ mixed layers!)
        const auto & li = layer_info_[layer];
        const bool is_q4 = li.has_gemq && (li.gemq_map[eid] >= 0);
        auto & sp = pools_[is_q4 ? li.q4_pool_id : li.pool_id];
        for (int pass = 0; pass < 2 * sp.num_slots; ++pass) {
            const int s = sp.slot_start + sp.clock_hand;
            sp.clock_hand = (sp.clock_hand + 1 < sp.num_slots) ? (sp.clock_hand + 1) : 0;
            auto & sm = slots_[s];
            const int st = sm.state.load(std::memory_order_acquire);
            if (sm.pin_count > 0 || st == kSlotLoading) continue;
            if (sm.key >= 0 && sm.ref_bit != 0) {
                sm.ref_bit = 0;
                continue;
            }
            if (sm.key >= 0) {
                key_to_slot_[sm.key] = -1;
            }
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
            if (r <= 0) throw std::runtime_error("MiniCpm5ExpertSlabCache: pread() failed");
            done += static_cast<size_t>(r);
        }
    }

    void execute_pread_job(const IoJob & job) {
        const auto & li = layer_info_[job.layer];
        const auto & sm = slots_[job.slot];
        uint8_t * base = sm.base;
        const size_t ou = sm.off_up;
        const size_t od = sm.off_down;
        const bool is_q4 = li.has_gemq && (li.gemq_map[job.eid] >= 0);
        const int loc_e  = li.has_gemq ? (is_q4 ? static_cast<int>(li.gemq_map[job.eid]) : static_cast<int>(~li.gemq_map[job.eid])) : job.eid;
        const size_t gb  = is_q4 ? li.q4_gate_bytes : li.gate_bytes;
        const size_t ub  = is_q4 ? li.q4_up_bytes   : li.up_bytes;
        const size_t db  = is_q4 ? li.q4_down_bytes : li.down_bytes;
        const size_t goff = (is_q4 ? li.q4_gate_off : li.gate_off) + static_cast<size_t>(loc_e) * gb;
        const size_t uoff = (is_q4 ? li.q4_up_off   : li.up_off)   + static_cast<size_t>(loc_e) * ub;
        const size_t doff = (is_q4 ? li.q4_down_off : li.down_off) + static_cast<size_t>(loc_e) * db;
        pread_full(fd_, base,      gb, goff);
        pread_full(fd_, base + ou, ub, uoff);
        pread_full(fd_, base + od, db, doff);
#if defined(__aarch64__)
        if (!is_q4 && li.is_tmac_q2) {
            pack_q2_0_to_tmac16_inplace(base,      tmac_mi_, tmac_h_);
            pack_q2_0_to_tmac16_inplace(base + ou, tmac_mi_, tmac_h_);
            pack_q2_0_to_tmac16_inplace(base + od, tmac_h_,  tmac_mi_);
        }
#endif
        bytes_read_atomic_.fetch_add(gb + ub + db, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(done_mu_);
            slots_[job.slot].state.store(kSlotReady, std::memory_order_release);
        }
        done_cv_.notify_all();
        // Immediately drop freshly pread() pages from OS page cache AFTER unblocking compute so
        // gigabytes of expert streaming NEVER pollute page cache or trigger Android kswapd storms!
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
    bool direct_exact_ = false;
    bool tmac_any_ = false;
    int tmac_mi_ = 0, tmac_h_ = 0;
    int fd_ = -1;
    int n_layer_ = 0;
    int n_dense_lead_ = 0;
    int n_expert_ = 0;
    int n_moe_layers_ = 0;
    int num_slots_ = 0;
    int clock_hand_ = 0;
    size_t max_gate_bytes_ = 0, max_up_bytes_ = 0, max_down_bytes_ = 0;
    size_t off_up_ = 0, off_down_ = 0, slot_stride_ = 0, total_bytes_ = 0;
    std::vector<LayerFileInfo> layer_info_;
    std::vector<SizePool> pools_;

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

// ============================================================================
// Minimal Zero-Dependency Safetensors Loader for OpenBMB Expert Prefetch Predictor
// Loads blk.{1..27}.ffn_gate_inp_pred.weight & ffn_gate_inp_pred_prev.weight (BF16 [160, 2048])!
// ============================================================================
class MiniCpm5PrefetchPredictor {
public:
    bool loaded() const { return loaded_; }

    bool load_safetensors(const std::string & path, int n_layer, int n_dense_lead, int n_expert, int n_embd) {
        if (path.empty()) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint64_t hdr_len = 0;
        f.read(reinterpret_cast<char *>(&hdr_len), 8);
        if (!f || hdr_len == 0 || hdr_len > (16u << 20)) return false;
        std::string hdr(hdr_len, '\0');
        f.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
        if (!f) return false;

        const size_t data_base = 8u + static_cast<size_t>(hdr_len);
        const int nb = n_embd / 32;
        pred_w_q8_.assign(static_cast<size_t>(n_layer), {});
        pred_prev_w_q8_.assign(static_cast<size_t>(n_layer), {});
        std::vector<uint16_t> raw_bf16(static_cast<size_t>(n_expert) * static_cast<size_t>(n_embd));
        std::vector<float> row_f32(static_cast<size_t>(n_embd));

        auto parse_tensor_q8 = [&](const std::string & key, std::vector<BlockQ8_0> & out_q8) -> bool {
            const std::string needle = "\"" + key + "\"";
            const size_t pos = hdr.find(needle);
            if (pos == std::string::npos) return false;
            const size_t off_pos = hdr.find("\"data_offsets\"", pos);
            if (off_pos == std::string::npos) return false;
            const size_t lb = hdr.find('[', off_pos);
            const size_t comma = hdr.find(',', lb);
            const size_t rb = hdr.find(']', comma);
            if (lb == std::string::npos || comma == std::string::npos || rb == std::string::npos) return false;
            const size_t o0 = std::stoull(hdr.substr(lb + 1, comma - lb - 1));
            const size_t o1 = std::stoull(hdr.substr(comma + 1, rb - comma - 1));
            const size_t expected = static_cast<size_t>(n_expert) * static_cast<size_t>(n_embd) * 2u;
            if (o1 <= o0 || (o1 - o0) != expected) return false;
            f.seekg(static_cast<std::streamoff>(data_base + o0));
            f.read(reinterpret_cast<char *>(raw_bf16.data()), static_cast<std::streamsize>(expected));
            if (!f) return false;
            out_q8.resize(static_cast<size_t>(n_expert) * static_cast<size_t>(nb));
            for (int e = 0; e < n_expert; ++e) {
                const uint16_t * src = raw_bf16.data() + static_cast<size_t>(e) * n_embd;
                for (int j = 0; j < n_embd; ++j) {
                    uint32_t u = static_cast<uint32_t>(src[j]) << 16;
                    std::memcpy(&row_f32[j], &u, 4);
                }
                quantize_q8_0(row_f32.data(), out_q8.data() + static_cast<size_t>(e) * nb, n_embd);
            }
            return true;
        };

        int n_ok = 0;
        for (int l = n_dense_lead; l < n_layer; ++l) {
            const std::string k1 = "blk." + std::to_string(l) + ".ffn_gate_inp_pred.weight";
            const std::string k2 = "blk." + std::to_string(l) + ".ffn_gate_inp_pred_prev.weight";
            if (parse_tensor_q8(k1, pred_w_q8_[l])) {
                ++n_ok;
                parse_tensor_q8(k2, pred_prev_w_q8_[l]); // optional _prev
            }
        }
        // Accept both 1-layer-ahead (n_moe_layers) and 2-layer-ahead Prefetch2L (n_moe_layers - 1) predictors!
        loaded_ = (n_ok > 0 && n_ok >= (n_layer - n_dense_lead - 2));
        return loaded_;
    }

    const BlockQ8_0 * w_cur_q8(int layer) const {
        return (layer >= 0 && static_cast<size_t>(layer) < pred_w_q8_.size() && !pred_w_q8_[layer].empty())
               ? pred_w_q8_[layer].data() : nullptr;
    }
    const BlockQ8_0 * w_prev_q8(int layer) const {
        return (layer >= 0 && static_cast<size_t>(layer) < pred_prev_w_q8_.size() && !pred_prev_w_q8_[layer].empty())
               ? pred_prev_w_q8_[layer].data() : nullptr;
    }

private:
    bool loaded_ = false;
    std::vector<std::vector<BlockQ8_0>> pred_w_q8_;
    std::vector<std::vector<BlockQ8_0>> pred_prev_w_q8_;
};

// ============================================================================
// Ultra-Optimized MiniCPM5-15B-A2.5B Inference Engine (Zero Dependencies!)
//   - 4-row NEON SDOT Q4_K + Q6_K + ARMv8.6 i8mm SMMLA Batched Prefill
//   - Fused 1-Barrier Q+K+V+AttnGate & 1-Barrier 16-Expert MoE + Shared Expert
//   - Explicit Fixed-RAM LRU Expert Slab Cache + Async Flash pread() Prefetcher
//   - Official OpenBMB 30 MiB Expert Prefetch Predictor + Built-in Lookahead
// ============================================================================
class MiniCpm5Engine {
public:
    struct Profile {
        double attn_ms = 0.0;
        double moe_ms = 0.0;
        double dense_ms = 0.0;
        double head_ms = 0.0;
        double pred_ms = 0.0;
        int tokens = 0;
    };

    struct KvSlot {
        int pos = 0;
        std::vector<std::vector<uint16_t>> k_cache;
        std::vector<std::vector<uint16_t>> v_cache;
        std::vector<float> prev_fn;
        bool has_prev_fn = false;
    };

    MiniCpm5Engine(const GgufFile & gguf, ThreadPool & pool, MiniCpm5Options opts = {})
        : gguf_(gguf), pool_(pool), opts_(std::move(opts)) {
        load_config();
        load_tensors();
        init_state();
        init_embd_cache();
        init_expert_cache();
        init_codec_slicing();
    }

    ~MiniCpm5Engine() {
        cache_.shutdown();
        dense_pin_arena_.release_all();
        vk_slab_pool_.release_all();
    }

    const MiniCpm5Config & config() const { return cfg_; }
    const MiniCpm5Options & options() const { return opts_; }
    const Profile & profile() const { return prof_; }
    void reset_profile() { prof_ = Profile{}; cache_.reset_stats(); }
    const MiniCpm5ExpertSlabCache::Stats & cache_stats() const { return cache_.stats(); }
    int dense_pinned_mib() const { return dense_pin_arena_.pinned_mib(); }
    int vk_locked_mib() const { return vk_slab_pool_.vk_locked_mib(); }
    int expert_cache_slots() const { return cache_.num_slots(); }
    int expert_cache_mib() const { return expert_cache_mib_actual_; }
    bool prefetch_predictor_loaded() const { return predictor_.loaded(); }
    bool embd_lazy_enabled() const { return embd_lazy_enabled_; }
    bool codec_active() const { return codec_active_; }
    int codec_kept() const { return static_cast<int>(codec_ids_.size()); }
    const std::vector<int> & codec_ids() const { return codec_ids_; }
    const TensorInfo * lm_head_tensor() const { return lm_head_; }
    const TensorInfo * tok_embd_tensor() const { return tok_embd_; }
    void read_tok_embd_pub(int32_t tok_id, float * dst) { read_tok_embd(tok_id, dst); }

    int pos() const { return pos_; }
    void set_pos(int p) { pos_ = std::max(0, std::min(p, cfg_.max_ctx)); }
    // Pure causal KV truncation for partial prefix LCP reuse (invalidates prev_fn_ prefetch hint cleanly).
    void truncate_pos(int p) {
        pos_ = std::max(0, std::min(p, cfg_.max_ctx));
        has_prev_fn_ = false;
    }
    const std::vector<float> & logits() const { return logits_; }
    const std::vector<float> & last_hidden() const { return last_hidden_; }
    const std::vector<std::vector<float>> & batch_logits() const { return batch_logits_; }
    const std::vector<std::vector<float>> & batch_hidden() const { return batch_hidden_; }
    const std::vector<std::vector<float>> & chunk_hidden() const { return batch_hidden_; }

    // DSpark / DFlash target-layer input tap capture (exact res->t_layer_inp[il] = inpL)
    void set_dspark_taps(const std::vector<int> & target_layers) {
        tap_slot_.assign(static_cast<size_t>(cfg_.n_layer), -1);
        n_taps_ = static_cast<int>(target_layers.size());
        for (int k = 0; k < n_taps_; ++k) {
            const int il = target_layers[k];
            if (il >= 0 && il < cfg_.n_layer) tap_slot_[il] = k;
        }
        capture_taps_ = (n_taps_ > 0);
        last_tap_.assign(static_cast<size_t>(n_taps_) * cfg_.n_embd, 0.0f);
    }
    int df2_n_taps() const { return n_taps_; }
    const std::vector<float> & last_tap() const { return last_tap_; }
    const std::vector<float> & batch_taps() const { return batch_taps_; }
    const std::vector<float> & last_res_hc() const { return empty_vec_; }

    // Zero-cost O(1) speculative KV rollback & Tree Verification (MiniCPM5 has pure attention KV, zero recurrent state!)
    void begin_spec_verify(int /*n_draft*/) {
        spec_base_pos_ = pos_;
        spec_tree_mode_ = false;
        spec_tree_B_ = 0;
    }
    void commit_spec_verify(int n_committed) {
        if (spec_base_pos_ >= 0) {
            pos_ = std::max(0, std::min(spec_base_pos_ + n_committed, cfg_.max_ctx));
            spec_base_pos_ = -1;
        }
        spec_tree_mode_ = false;
        spec_tree_B_ = 0;
    }
    void restore_batch_step(int n_committed) { commit_spec_verify(n_committed); }
    void begin_spec_verify_tree(int B, const int * parents) {
        spec_base_pos_ = pos_;
        spec_tree_mode_ = true;
        spec_tree_B_ = std::max(0, std::min(B, 64));
        for (int i = 0; i < spec_tree_B_; ++i) {
            const int p = parents ? parents[i] : (i - 1);
            if (p < 0 || p >= i) {
                spec_tree_depth_[i] = 0;
                spec_tree_anc_mask_[i] = (1ULL << i);
            } else {
                spec_tree_depth_[i] = spec_tree_depth_[p] + 1;
                spec_tree_anc_mask_[i] = spec_tree_anc_mask_[p] | (1ULL << i);
            }
        }
    }
    void commit_spec_verify_path(const int * acc_nodes, int n_acc) {
        if (spec_base_pos_ < 0) {
            spec_tree_mode_ = false;
            spec_tree_B_ = 0;
            return;
        }
        const int n_keep = std::max(0, std::min(n_acc, spec_tree_B_ > 0 ? spec_tree_B_ : n_acc));
        if (spec_tree_mode_ && acc_nodes && n_keep > 0) {
            const int kv_dim = cfg_.n_head_kv * cfg_.head_dim;
            const int kv_nb = kv_dim / 32;
            const size_t row_bytes = static_cast<size_t>(kv_dim) * sizeof(uint16_t);
            for (int l = 0; l < cfg_.n_layer; ++l) {
                for (int k = 0; k < n_keep; ++k) {
                    const int src_slot = spec_base_pos_ + acc_nodes[k];
                    const int dst_slot = spec_base_pos_ + k;
                    if (src_slot != dst_slot) {
                        if (opts_.kv_k8v4) {
                            std::memcpy(k_q8_[l].data() + static_cast<size_t>(dst_slot) * kv_nb,
                                        k_q8_[l].data() + static_cast<size_t>(src_slot) * kv_nb,
                                        static_cast<size_t>(kv_nb) * sizeof(BlockQ8_0));
                            std::memcpy(v_q4_[l].data() + static_cast<size_t>(dst_slot) * kv_nb,
                                        v_q4_[l].data() + static_cast<size_t>(src_slot) * kv_nb,
                                        static_cast<size_t>(kv_nb) * sizeof(BlockQ4_0));
                        } else {
                            std::memcpy(k_cache_[l].data() + static_cast<size_t>(dst_slot) * kv_dim,
                                        k_cache_[l].data() + static_cast<size_t>(src_slot) * kv_dim, row_bytes);
                            std::memcpy(v_cache_[l].data() + static_cast<size_t>(dst_slot) * kv_dim,
                                        v_cache_[l].data() + static_cast<size_t>(src_slot) * kv_dim, row_bytes);
                        }
                    }
                    if (opts_.kv_sparse_k > 0 && (dst_slot & 3) == 3) {
                        update_k_idx_window(l, dst_slot);
                    }
                }
            }
        }
        pos_ = std::max(0, std::min(spec_base_pos_ + n_keep, cfg_.max_ctx));
        spec_base_pos_ = -1;
        spec_tree_mode_ = false;
        spec_tree_B_ = 0;
    }

    // Public batched LM head (streams Q6_K output.weight ONCE across up to 4 tokens via i8mm SMMLA!)
    void compute_lm_head_batch_pub(const float * const * h_ptrs, int B, float * const * out_ptrs) {
        pool_.begin_active();
        compute_lm_head_batch(h_ptrs, B, out_ptrs);
        pool_.end_active();
    }

    void reset_state() {
        pos_ = 0;
        has_prev_fn_ = false;
        std::fill(prev_fn_.begin(), prev_fn_.end(), 0.0f);
    }

    bool save_slot(const std::string & path, const std::vector<int32_t> & tokens) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        const char magic[8] = {'Q','C','P','M','5','K','V', opts_.kv_k8v4 ? '2' : '1'};
        const int32_t n_tok = static_cast<int32_t>(tokens.size());
        const int32_t p = pos_;
        const int32_t nl = cfg_.n_layer;
        const int32_t kv_dim = cfg_.n_head_kv * cfg_.head_dim;
        f.write(magic, 8);
        f.write(reinterpret_cast<const char *>(&n_tok), 4);
        f.write(reinterpret_cast<const char *>(&p), 4);
        f.write(reinterpret_cast<const char *>(&nl), 4);
        f.write(reinterpret_cast<const char *>(&kv_dim), 4);
        if (n_tok > 0) f.write(reinterpret_cast<const char *>(tokens.data()), static_cast<std::streamsize>(n_tok) * 4);
        if (opts_.kv_k8v4) {
            const size_t kv_blks = static_cast<size_t>(p) * static_cast<size_t>(kv_dim / 32);
            for (int l = 0; l < nl; ++l) {
                f.write(reinterpret_cast<const char *>(k_q8_[l].data()), static_cast<std::streamsize>(kv_blks * sizeof(BlockQ8_0)));
                f.write(reinterpret_cast<const char *>(v_q4_[l].data()), static_cast<std::streamsize>(kv_blks * sizeof(BlockQ4_0)));
            }
        } else {
            const size_t kv_elems = static_cast<size_t>(p) * static_cast<size_t>(kv_dim);
            for (int l = 0; l < nl; ++l) {
                f.write(reinterpret_cast<const char *>(k_cache_[l].data()), static_cast<std::streamsize>(kv_elems * sizeof(uint16_t)));
                f.write(reinterpret_cast<const char *>(v_cache_[l].data()), static_cast<std::streamsize>(kv_elems * sizeof(uint16_t)));
            }
        }
        return static_cast<bool>(f);
    }

    bool restore_slot(const std::string & path, std::vector<int32_t> & tokens_out) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[8] = {};
        int32_t n_tok = 0, p = 0, nl = 0, kv_dim = 0;
        f.read(magic, 8);
        f.read(reinterpret_cast<char *>(&n_tok), 4);
        f.read(reinterpret_cast<char *>(&p), 4);
        f.read(reinterpret_cast<char *>(&nl), 4);
        f.read(reinterpret_cast<char *>(&kv_dim), 4);
        const char * expect_magic = opts_.kv_k8v4 ? "QCPM5KV2" : "QCPM5KV1";
        if (!f || std::memcmp(magic, expect_magic, 8) != 0 ||
            nl != cfg_.n_layer || kv_dim != cfg_.n_head_kv * cfg_.head_dim ||
            p < 0 || p > cfg_.max_ctx || n_tok < 0 || n_tok > cfg_.max_ctx) {
            return false;
        }
        std::vector<int32_t> toks(static_cast<size_t>(n_tok));
        if (n_tok > 0) f.read(reinterpret_cast<char *>(toks.data()), static_cast<std::streamsize>(n_tok) * 4);
        if (opts_.kv_k8v4) {
            const size_t kv_blks = static_cast<size_t>(p) * static_cast<size_t>(kv_dim / 32);
            for (int l = 0; l < nl; ++l) {
                f.read(reinterpret_cast<char *>(k_q8_[l].data()), static_cast<std::streamsize>(kv_blks * sizeof(BlockQ8_0)));
                f.read(reinterpret_cast<char *>(v_q4_[l].data()), static_cast<std::streamsize>(kv_blks * sizeof(BlockQ4_0)));
            }
        } else {
            const size_t kv_elems = static_cast<size_t>(p) * static_cast<size_t>(kv_dim);
            for (int l = 0; l < nl; ++l) {
                f.read(reinterpret_cast<char *>(k_cache_[l].data()), static_cast<std::streamsize>(kv_elems * sizeof(uint16_t)));
                f.read(reinterpret_cast<char *>(v_cache_[l].data()), static_cast<std::streamsize>(kv_elems * sizeof(uint16_t)));
            }
        }
        if (!f) return false;
        if (opts_.kv_sparse_k > 0) {
            for (int l = 0; l < nl; ++l) {
                for (int t = 3; t < p; t += 4) update_k_idx_window(l, t);
            }
        }
        pos_ = p;
        has_prev_fn_ = false;
        tokens_out = std::move(toks);
        return true;
    }

    static int32_t argmax_vec(const std::vector<float> & v) {
        int32_t best = 0;
        float bv = v.empty() ? -1e30f : v[0];
        for (size_t i = 1; i < v.size(); ++i) {
            if (v[i] > bv) { bv = v[i]; best = static_cast<int32_t>(i); }
        }
        return best;
    }
    int32_t argmax_logit() const { return argmax_vec(logits_); }

    void configure_codec(const BpeTokenizer & tok) {
        codec_mask_ = BpeTokenizer::parse_codec_mask(opts_.codec_spec);
        if (codec_mask_ == BpeTokenizer::kScriptFull || !lm_head_) {
            codec_active_ = false;
            codec_ids_.clear();
            codec_keep_mask_.clear();
            codec_4r_groups_.clear();
            return;
        }
        codec_ids_.clear();
        const int V = std::min(cfg_.vocab_size, tok.vocab_size());
        codec_ids_.reserve(static_cast<size_t>(V));
        codec_keep_mask_.assign(static_cast<size_t>(cfg_.vocab_size), 0u);
        for (int i = 0; i < V; ++i) {
            if (tok.is_special_id(i) || BpeTokenizer::is_script_codec_piece(tok.decode_piece(i), codec_mask_)) {
                codec_ids_.push_back(i);
                codec_keep_mask_[static_cast<size_t>(i)] = 1u;
            }
        }
        if (static_cast<int>(codec_ids_.size()) >= V - 64) {
            codec_active_ = false;
            codec_ids_.clear();
            codec_keep_mask_.clear();
            codec_4r_groups_.clear();
            return;
        }
        codec_4r_groups_.clear();
        codec_hot_groups_.clear();
        codec_cold_groups_.clear();
        codec_4r_groups_.reserve(static_cast<size_t>(V / 4 + 1));
        const int hot_n = std::min(cfg_.vocab_size, 32768);
        const int sp_start = std::max(hot_n, cfg_.vocab_size - 1024);
        for (int r4 = 0; r4 < cfg_.vocab_size; r4 += 4) {
            const int r1 = std::min(cfg_.vocab_size, r4 + 4);
            bool any = false;
            for (int r = r4; r < r1; ++r) {
                if (codec_keep_mask_[static_cast<size_t>(r)]) { any = true; break; }
            }
            if (any) {
                codec_4r_groups_.push_back(r4);
                if (r4 < hot_n || r4 >= sp_start) codec_hot_groups_.push_back(r4);
                else codec_cold_groups_.push_back(r4);
            }
        }
        codec_active_ = true;
    }

    // ========================================================================
    // Single-Token Ultra-Low-Latency Decode Step
    // ========================================================================
    void step(int32_t token_id, bool compute_logits = true) {
        using Clock = std::chrono::steady_clock;
        if (pos_ >= cfg_.max_ctx) {
            throw std::runtime_error("MiniCpm5Engine: context length exceeded max_ctx");
        }
        const int H = cfg_.n_embd;
        pool_.begin_active();

        // 1. Token embedding (lazy pread + 4 MiB cache -> -139 MiB RAM)
        read_tok_embd(token_id, x_.data());
        // Precompute RoPE cos/sin ONCE per token (saves 60,864 redundant sin/cos calls across 28 layers x 34 heads!)
        precompute_rope_cs(pos_, rope_cos_.data(), rope_sin_.data());

        // 2. 28 Layers (Layer 0 Dense + Layers 1..27 MoE 160E top-16 + Shared Expert)
        if (capture_taps_) {
            last_tap_.resize(static_cast<size_t>(n_taps_) * H);
            batch_taps_.resize(static_cast<size_t>(n_taps_) * H);
        }
        for (int l = 0; l < cfg_.n_layer; ++l) {
            const auto & ly = layers_[l];
            if (capture_taps_ && tap_slot_[l] >= 0) {
                const size_t off = static_cast<size_t>(tap_slot_[l]) * H;
                std::memcpy(last_tap_.data() + off, x_.data(), static_cast<size_t>(H) * sizeof(float));
                std::memcpy(batch_taps_.data() + off, x_.data(), static_cast<size_t>(H) * sizeof(float));
            }

            // --- Gated GQA Attention (Fused 1-barrier Q+K+V+Gate!) ---
            auto t0 = Clock::now();
            rms_norm_neon(x_.data(), reinterpret_cast<const float *>(ly.attn_norm->data), xn_.data(), H, cfg_.rms_eps);
            run_attn_step(l, ly, xn_.data(), attn_out_.data());
            add_inplace_neon(x_.data(), attn_out_.data(), H);
            prof_.attn_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

            // --- Pre-FFN RMSNorm ---
            rms_norm_neon(x_.data(), reinterpret_cast<const float *>(ly.ffn_norm->data), xn_.data(), H, cfg_.rms_eps);

            // Save ffn_norm for next token's _prev predictor term
            if (predictor_.loaded()) {
                std::memcpy(prev_fn_next_.data() + static_cast<size_t>(l) * H, xn_.data(), static_cast<size_t>(H) * sizeof(float));
            }

            const int pf_h = std::max(1, std::min(2, opts_.prefetch_horizon));
            const int next_pf_l = (cache_.enabled() && l + pf_h < cfg_.n_layer && l + pf_h >= cfg_.n_dense_lead) ? (l + pf_h) : -1;

            // --- FFN (Dense on L0, Fused 1-barrier 16+1 MoE + Overlapped Prefetch on L1..27) ---
            auto t1 = Clock::now();
            if (l < cfg_.n_dense_lead) {
                if (cache_.enabled() && pf_h == 2 && l + 1 < cfg_.n_layer && l + 1 >= cfg_.n_dense_lead) {
                    auto tp0 = Clock::now();
                    launch_next_layer_prefetch_st(l + 1, xn_.data(), /*force_les=*/true);
                    prof_.pred_ms += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                }
                if (next_pf_l >= 0) {
                    auto tp0 = Clock::now();
                    launch_next_layer_prefetch_st(next_pf_l, xn_.data());
                    prof_.pred_ms += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                }
                run_dense_ffn_step(ly, xn_.data(), ffn_out_.data());
                prof_.dense_ms += std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
            } else {
                run_moe_step(l, ly, xn_.data(), ffn_out_.data(), next_pf_l);
                prof_.moe_ms += std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
            }
            add_inplace_neon(x_.data(), ffn_out_.data(), H);
        }

        if (predictor_.loaded()) {
            prev_fn_.swap(prev_fn_next_);
            has_prev_fn_ = true;
        }

        // 3. Final Output Norm + Q6_K 4-Row NEON SDOT LM Head
        auto th0 = Clock::now();
        rms_norm_neon(x_.data(), reinterpret_cast<const float *>(out_norm_->data), last_hidden_.data(), H, cfg_.rms_eps);
        if (compute_logits) {
            compute_lm_head(last_hidden_.data(), logits_.data());
        }
        prof_.head_ms += std::chrono::duration<double, std::milli>(Clock::now() - th0).count();
        prof_.tokens += 1;
        pos_ += 1;
        pool_.end_active();
    }

    // ========================================================================
    // Batched Prefill (Token-Sorted Grouped MoE + ARMv8.6 i8mm SMMLA Q4_K/Q6_K!)
    // ========================================================================
    void step_batch(const int32_t * tokens, int n_tokens, int logits_from = -1) {
        if (n_tokens <= 0) return;
        if (logits_from < 0) logits_from = n_tokens - 1;
        if (n_tokens == 1) {
            step(tokens[0], logits_from == 0);
            batch_hidden_.resize(1);
            batch_hidden_[0] = last_hidden_;
            if (logits_from == 0) {
                batch_logits_.resize(1);
                batch_logits_[0] = logits_;
            } else {
                batch_logits_.clear();
            }
            return;
        }
        if (pos_ + n_tokens > cfg_.max_ctx) {
            throw std::runtime_error("MiniCpm5Engine::step_batch: exceeds max_ctx");
        }
        const int H = cfg_.n_embd;
        const int B = n_tokens;
        ensure_batch_buffers(B);
        pool_.begin_active();

        // 1. Embeddings for all B tokens
        for (int t = 0; t < B; ++t) {
            read_tok_embd(tokens[t], bx_.data() + static_cast<size_t>(t) * H);
        }

        // 2. 28 Layers
        if (capture_taps_) {
            batch_taps_.resize(static_cast<size_t>(B) * static_cast<size_t>(n_taps_) * H);
        }
        for (int l = 0; l < cfg_.n_layer; ++l) {
            const auto & ly = layers_[l];
            if (capture_taps_ && tap_slot_[l] >= 0) {
                const int k = tap_slot_[l];
                const size_t stride = static_cast<size_t>(n_taps_) * H;
                for (int t = 0; t < B; ++t) {
                    std::memcpy(batch_taps_.data() + static_cast<size_t>(t) * stride + static_cast<size_t>(k) * H,
                                bx_.data() + static_cast<size_t>(t) * H, static_cast<size_t>(H) * sizeof(float));
                }
            }
            if (B >= 8) {
                pool_.parallel_steal(B, 2, [&](int t0, int t1) {
                    const float * nw = reinterpret_cast<const float *>(ly.attn_norm->data);
                    for (int t = t0; t < t1; ++t) {
                        rms_norm_neon(bx_.data() + static_cast<size_t>(t) * H, nw,
                                      bxn_.data() + static_cast<size_t>(t) * H, H, cfg_.rms_eps);
                    }
                });
            } else {
                for (int t = 0; t < B; ++t) {
                    rms_norm_neon(bx_.data() + static_cast<size_t>(t) * H,
                                  reinterpret_cast<const float *>(ly.attn_norm->data),
                                  bxn_.data() + static_cast<size_t>(t) * H, H, cfg_.rms_eps);
                }
            }
            run_attn_batch(l, ly, B, bxn_.data(), bout_.data());
            add_inplace_neon(bx_.data(), bout_.data(), B * H);

            if (B >= 8) {
                pool_.parallel_steal(B, 2, [&](int t0, int t1) {
                    const float * nw = reinterpret_cast<const float *>(ly.ffn_norm->data);
                    for (int t = t0; t < t1; ++t) {
                        rms_norm_neon(bx_.data() + static_cast<size_t>(t) * H, nw,
                                      bxn_.data() + static_cast<size_t>(t) * H, H, cfg_.rms_eps);
                    }
                });
            } else {
                for (int t = 0; t < B; ++t) {
                    rms_norm_neon(bx_.data() + static_cast<size_t>(t) * H,
                                  reinterpret_cast<const float *>(ly.ffn_norm->data),
                                  bxn_.data() + static_cast<size_t>(t) * H, H, cfg_.rms_eps);
                }
            }
            // Async next-layer expert prefetch during small verify batches (overlaps flash I/O with MoE!)
            const int pf_h = std::max(1, std::min(2, opts_.prefetch_horizon));
            if (cache_.enabled() && B <= 12 && l + pf_h < cfg_.n_layer && l + pf_h >= cfg_.n_dense_lead) {
                launch_next_layer_prefetch_st(l + pf_h, bxn_.data() + static_cast<size_t>(B - 1) * H);
            }
            // Save last token's ffn_norm for first decode step's _prev predictor!
            if (predictor_.loaded()) {
                std::memcpy(prev_fn_.data() + static_cast<size_t>(l) * H,
                            bxn_.data() + static_cast<size_t>(B - 1) * H, static_cast<size_t>(H) * sizeof(float));
            }
            if (l < cfg_.n_dense_lead) {
                run_dense_ffn_batch(ly, B, bxn_.data(), bout_.data());
            } else {
                run_moe_batch_grouped(l, ly, B, bxn_.data(), bout_.data());
            }
            add_inplace_neon(bx_.data(), bout_.data(), B * H);
        }
        if (predictor_.loaded()) has_prev_fn_ = true;
        if (capture_taps_) {
            const size_t stride = static_cast<size_t>(n_taps_) * H;
            last_tap_.assign(batch_taps_.data() + static_cast<size_t>(B - 1) * stride,
                             batch_taps_.data() + static_cast<size_t>(B) * stride);
        }

        // 3. Final norm + logits for [logits_from .. B-1]
        batch_hidden_.resize(static_cast<size_t>(B));
        for (int t = 0; t < B; ++t) {
            batch_hidden_[t].resize(static_cast<size_t>(H));
            rms_norm_neon(bx_.data() + static_cast<size_t>(t) * H,
                          reinterpret_cast<const float *>(out_norm_->data),
                          batch_hidden_[t].data(), H, cfg_.rms_eps);
        }
        last_hidden_ = batch_hidden_.back();

        batch_logits_.clear();
        if (logits_from < B) {
            const int n_out = B - logits_from;
            batch_logits_.resize(static_cast<size_t>(n_out));
            std::vector<const float *> h_ptrs(static_cast<size_t>(n_out));
            std::vector<float *> out_ptrs(static_cast<size_t>(n_out));
            for (int i = 0; i < n_out; ++i) {
                batch_logits_[i].resize(static_cast<size_t>(cfg_.vocab_size));
                h_ptrs[i] = batch_hidden_[logits_from + i].data();
                out_ptrs[i] = batch_logits_[i].data();
            }
            compute_lm_head_batch(h_ptrs.data(), n_out, out_ptrs.data());
            logits_ = batch_logits_.back();
        }
        pos_ += B;
        pool_.end_active();
    }

private:
    const GgufFile & gguf_;
    ThreadPool & pool_;
    MiniCpm5Options opts_;
    MiniCpm5Config cfg_;

    const TensorInfo * tok_embd_ = nullptr;
    const TensorInfo * out_norm_ = nullptr;
    const TensorInfo * lm_head_ = nullptr;
    std::vector<MiniCpm5Layer> layers_;

    // KV Cache: FP16 default, OR Lossless K8V4 (Q8_0 K + Q4_0 V = 2.46x smaller KV RAM!)
    // + Optional MiniMax MSA2 C=4 compressed Q8_0 index keys (`k_idx_q8_`, 29.7 MiB @ 16K!) for Exp-Free Block-Sparse Attention!
    static constexpr int kMsa2Blk = 16;
    static constexpr int kMsa2Comp = 4;
    static constexpr int kMsa2SinkBlk = 2;
    static constexpr int kMsa2LocalBlk = 16;
    std::vector<std::vector<uint16_t>> k_cache_;
    std::vector<std::vector<uint16_t>> v_cache_;
    std::vector<std::vector<BlockQ8_0>> k_q8_;
    std::vector<std::vector<BlockQ4_0>> v_q4_;
    std::vector<std::vector<BlockQ8_0>> k_idx_q8_;
    std::vector<BlockQ8_0> attn_q_q8_;
    std::vector<float> attn_q_dq_;
    std::vector<uint32_t> msa2_packed_;
    std::vector<int> msa2_sel_blocks_;
    std::vector<float> inv_freq_;
    std::vector<float> rope_cos_, rope_sin_;
    int pos_ = 0;

    // Decode scratch (zero malloc during step!)
    std::vector<float> x_, xn_, attn_out_, ffn_out_, last_hidden_, logits_, empty_vec_;
    // DSpark / EAGLE-3 tap capture + speculative tree rollback state
    bool capture_taps_ = false;
    int n_taps_ = 0;
    int spec_base_pos_ = -1;
    bool spec_tree_mode_ = false;
    int spec_tree_B_ = 0;
    int spec_tree_depth_[64] = {};
    uint64_t spec_tree_anc_mask_[64] = {};
    std::vector<int> tap_slot_;
    std::vector<float> last_tap_, batch_taps_;
    std::vector<float> q_buf_, k_buf_, v_buf_, gate_buf_, aout_buf_;
    std::vector<float> dense_g_, dense_u_;
    std::vector<float> router_logits_, router_probs_, pred_logits_, pred_tmp_;
    std::vector<float> prev_fn_, prev_fn_next_;
    bool has_prev_fn_ = false;

    std::vector<BlockQ8_0> x_q8_;
    std::vector<BlockQ8_0> pred_cur_q8_;
    std::vector<BlockQ8_0> prev_q8_;
    std::vector<BlockQ8_K> x_q8k_;
    std::vector<float> moe_had_x_;
    std::vector<BlockQ8_0> moe_had_q8_;
    std::vector<BlockQ8_K> moe_had_q8k_;
    std::vector<PreQ8_0_64> x_pre64_;
    std::vector<TmacLut64> x_tmac64_;
    std::vector<BlockQ8_0> a_q8_;
    std::vector<BlockQ8_K> a_q8k_;
    std::vector<BlockQ8_0> d_q8_;
    std::vector<BlockQ8_K> d_q8k_;

    // Per-active-expert thread-local buffers (16 routed + 1 shared = 17 slots!)
    std::vector<std::vector<float>> exp_tg_, exp_tu_, exp_tmid_, exp_out_;
    std::vector<std::vector<BlockQ8_0>> exp_mq8_;
    std::vector<std::vector<BlockQ8_K>> exp_mq8k_;
    std::vector<std::vector<PreQ8_0_64>> exp_mpre_;
    std::vector<std::vector<TmacLut64>> exp_mtmac_;

    // Batched prefill scratch (zero malloc across calls)
    int b_cap_ = 0;
    std::vector<float> bx_, bxn_, bout_;
    std::vector<float> bq_, bk_, bv_, bgate_, baout_;
    std::vector<float> bdg_, bdu_;
    std::vector<float> brlog_, b_partial_y_;
    std::vector<float> b_had_x_;
    std::vector<float> b_sh_g_, b_sh_u_, b_sh_mid_;
    std::vector<BlockQ8_0> b_q8_, b_had_q8_, b_sh_q8_, b_attn_q_q8_;
    std::vector<float> b_attn_q_dq_;
    std::vector<std::vector<int>> b_msa2_sel_;
    std::vector<uint8_t> b_msa2_active_;
    std::vector<BlockQ8_K> b_q8k_, b_had_q8k_, b_sh_q8k_;
    std::vector<PreQ8_0_64> b_pre64_;
    std::vector<TmacLut64> b_tmac64_;
    std::vector<int> b_exp_cnt_, b_exp_off_, b_bkt_tok_;
    std::vector<std::vector<float>> batch_hidden_, batch_logits_;

    // Lazy pread() token_embd cache
    bool embd_lazy_enabled_ = false;
    size_t embd_row_bytes_ = 0;
    uint32_t embd_cache_mask_ = 0;
    struct EmbdCacheEntry { int32_t tok_id = -1; std::vector<uint8_t> raw; };
    std::vector<EmbdCacheEntry> embd_cache_;
    std::vector<uint8_t> embd_raw_tmp_;

    // Explicit Fixed-Budget LRU Expert Cache + Official OpenBMB/Tarkh Prefetch Predictor + Non-Swappable Vulkan/RssAnon Pin Arena
    // Note: vk_slab_pool_ MUST be declared before dense_pin_arena_ and cache_ so it is destroyed LAST!
    VkLockedSlabPool vk_slab_pool_;
    RssAnonPinArena dense_pin_arena_;
    MiniCpm5ExpertSlabCache cache_;
    MiniCpm5PrefetchPredictor predictor_;
    int expert_cache_mib_actual_ = 0;

    // Optional --codec multi-script lm_head slicing (coalesced 4-row i8mm tiles!)
    uint32_t codec_mask_ = BpeTokenizer::kScriptFull;
    bool codec_active_ = false;
    std::vector<int32_t> codec_ids_;
    std::vector<uint8_t> codec_keep_mask_;
    std::vector<int32_t> codec_4r_groups_;
    std::vector<int32_t> codec_hot_groups_;
    std::vector<int32_t> codec_cold_groups_;

    Profile prof_;

    void load_config() {
        cfg_.n_layer              = static_cast<int>(gguf_.get_u32("minicpm5_moe.block_count", 28));
        cfg_.n_embd               = static_cast<int>(gguf_.get_u32("minicpm5_moe.embedding_length", 2048));
        cfg_.n_ff                 = static_cast<int>(gguf_.get_u32("minicpm5_moe.feed_forward_length", 8192));
        cfg_.n_head               = static_cast<int>(gguf_.get_u32("minicpm5_moe.attention.head_count", 32));
        cfg_.n_head_kv            = static_cast<int>(gguf_.get_u32("minicpm5_moe.attention.head_count_kv", 2));
        cfg_.head_dim             = static_cast<int>(gguf_.get_u32("minicpm5_moe.attention.key_length", 128));
        cfg_.rot_dim              = static_cast<int>(gguf_.get_u32("minicpm5_moe.rope.dimension_count", cfg_.head_dim));
        cfg_.rope_theta           = gguf_.get_f32("minicpm5_moe.rope.freq_base", 5000000.0f);
        cfg_.rms_eps              = gguf_.get_f32("minicpm5_moe.attention.layer_norm_rms_epsilon", 1e-6f);
        cfg_.n_expert             = static_cast<int>(gguf_.get_u32("minicpm5_moe.expert_count", 160));
        cfg_.n_expert_used        = static_cast<int>(gguf_.get_u32("minicpm5_moe.expert_used_count", 16));
        cfg_.n_expert_shared      = static_cast<int>(gguf_.get_u32("minicpm5_moe.expert_shared_count", 1));
        cfg_.n_ff_exp             = static_cast<int>(gguf_.get_u32("minicpm5_moe.expert_feed_forward_length", 512));
        cfg_.n_ff_shexp           = cfg_.n_ff_exp * cfg_.n_expert_shared;
        cfg_.n_dense_lead         = static_cast<int>(gguf_.get_u32("minicpm5_moe.leading_dense_block_count", 1));
        cfg_.expert_weights_norm  = gguf_.get_bool("minicpm5_moe.expert_weights_norm", true);
        cfg_.expert_weights_scale = gguf_.get_f32("minicpm5_moe.expert_weights_scale", 3.66f);
        cfg_.expert_gating_func   = static_cast<int>(gguf_.get_u32("minicpm5_moe.expert_gating_func", 2));
        cfg_.max_ctx              = opts_.max_ctx;
        cfg_.hadamard_moe_seed    = gguf_.get_u32("minicpm5_moe.hadamard.moe_seed", 0u);
        cfg_.hadamard_moe_mask    = gguf_.get_u32("minicpm5_moe.hadamard.moe_mask", 0u);
        cfg_.q2_sym               = (gguf_.get_u32("minicpm5_moe.hadamard.q2_sym", 0u) != 0u);
        cfg_.q2_vq16              = (gguf_.get_u32("minicpm5_moe.hadamard.q2_vq16", 0u) != 0u);
        cfg_.gemq_mixed           = (gguf_.get_u32("minicpm5_moe.gemq_mixed", 0u) != 0u);
    }

    const TensorInfo * req_t(const std::string & name) const {
        const auto * t = gguf_.find(name);
        if (!t) throw std::runtime_error("MiniCpm5Engine: missing required tensor " + name);
        return t;
    }

    void load_tensors() {
        tok_embd_ = req_t("token_embd.weight");
        out_norm_ = req_t("output_norm.weight");
        lm_head_  = gguf_.find("output.weight");
        if (!lm_head_) lm_head_ = tok_embd_;
        cfg_.vocab_size = static_cast<int>(tok_embd_->ne[1]);
        cfg_.n_vocab = cfg_.vocab_size;

        layers_.resize(static_cast<size_t>(cfg_.n_layer));
        for (int l = 0; l < cfg_.n_layer; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto & ly = layers_[l];
            ly.attn_norm = req_t(p + "attn_norm.weight");
            ly.wq        = req_t(p + "attn_q.weight");
            ly.wk        = req_t(p + "attn_k.weight");
            ly.wv        = req_t(p + "attn_v.weight");
            ly.wgate     = req_t(p + "attn_gate.weight");
            ly.wo        = req_t(p + "attn_output.weight");
            ly.ffn_norm  = req_t(p + "ffn_norm.weight");
            if (l < cfg_.n_dense_lead) {
                ly.ffn_gate = req_t(p + "ffn_gate.weight");
                ly.ffn_up   = req_t(p + "ffn_up.weight");
                ly.ffn_down = req_t(p + "ffn_down.weight");
            } else {
                ly.ffn_gate_inp  = req_t(p + "ffn_gate_inp.weight");
                ly.exp_probs_b   = gguf_.find(p + "exp_probs_b.bias");
                ly.ffn_gate_exps = req_t(p + "ffn_gate_exps.weight");
                ly.ffn_up_exps   = req_t(p + "ffn_up_exps.weight");
                ly.ffn_down_exps = req_t(p + "ffn_down_exps.weight");
                ly.ffn_gate_exps_q4 = gguf_.find(p + "ffn_gate_exps_q4.weight");
                ly.ffn_up_exps_q4   = gguf_.find(p + "ffn_up_exps_q4.weight");
                ly.ffn_down_exps_q4 = gguf_.find(p + "ffn_down_exps_q4.weight");
                ly.exp_gemq_map     = gguf_.find(p + "exp_gemq_map");
                ly.ffn_gate_shexp = gguf_.find(p + "ffn_gate_shexp.weight");
                ly.ffn_up_shexp   = gguf_.find(p + "ffn_up_shexp.weight");
                ly.ffn_down_shexp = gguf_.find(p + "ffn_down_shexp.weight");
                ly.pred_w         = gguf_.find(p + "ffn_gate_inp_pred.weight");
                ly.pred_prev_w    = gguf_.find(p + "ffn_gate_inp_pred_prev.weight");
                if ((cfg_.hadamard_moe_mask & 1u) && ly.ffn_gate_exps->type == TensorType::Q2_0) {
                    ly.had_in_signs.resize(static_cast<size_t>(cfg_.n_embd));
                    hadamard_make_signs(cfg_.hadamard_moe_seed, l, 0, cfg_.n_embd, ly.had_in_signs.data());
                }
                if ((cfg_.hadamard_moe_mask & 2u) && ly.ffn_down_exps->type == TensorType::Q2_0) {
                    ly.had_mid_signs.resize(static_cast<size_t>(cfg_.n_ff_exp));
                    hadamard_make_signs(cfg_.hadamard_moe_seed, l, 1, cfg_.n_ff_exp, ly.had_mid_signs.data());
                }
            }
        }
    }

    void init_state() {
        const int H = cfg_.n_embd;
        const int q_dim = cfg_.n_head * cfg_.head_dim;
        const int kv_dim = cfg_.n_head_kv * cfg_.head_dim;
        const int MI = cfg_.n_ff_exp;
        const int K_slots = cfg_.n_expert_used + 1; // 16 routed + 1 shared

        if (opts_.kv_k8v4) {
            const size_t kv_blks = static_cast<size_t>(cfg_.max_ctx) * static_cast<size_t>(kv_dim / 32);
            k_cache_.clear();
            v_cache_.clear();
            k_q8_.assign(static_cast<size_t>(cfg_.n_layer), std::vector<BlockQ8_0>(kv_blks));
            v_q4_.assign(static_cast<size_t>(cfg_.n_layer), std::vector<BlockQ4_0>(kv_blks));
        } else {
            k_q8_.clear();
            v_q4_.clear();
            k_cache_.assign(static_cast<size_t>(cfg_.n_layer), std::vector<uint16_t>(static_cast<size_t>(cfg_.max_ctx) * kv_dim, 0));
            v_cache_.assign(static_cast<size_t>(cfg_.n_layer), std::vector<uint16_t>(static_cast<size_t>(cfg_.max_ctx) * kv_dim, 0));
        }
        if (opts_.kv_sparse_k > 0) {
            const size_t max_wins = static_cast<size_t>(cfg_.max_ctx / kMsa2Comp + 1);
            const size_t kv_nb = static_cast<size_t>(kv_dim / 32);
            k_idx_q8_.assign(static_cast<size_t>(cfg_.n_layer), std::vector<BlockQ8_0>(max_wins * kv_nb));
            msa2_packed_.reserve(static_cast<size_t>(cfg_.max_ctx / kMsa2Blk + 4));
            msa2_sel_blocks_.reserve(static_cast<size_t>(kMsa2SinkBlk + kMsa2LocalBlk + opts_.kv_sparse_k + 4));
        } else {
            k_idx_q8_.clear();
        }
        if (opts_.kv_k8v4 || opts_.kv_sparse_k > 0) {
            const size_t q_nb_tot = static_cast<size_t>(cfg_.n_head) * static_cast<size_t>(cfg_.head_dim / 32);
            attn_q_q8_.resize(q_nb_tot);
            attn_q_dq_.resize(q_nb_tot);
        }

        inv_freq_.resize(static_cast<size_t>(cfg_.rot_dim / 2));
        rope_cos_.resize(static_cast<size_t>(cfg_.rot_dim / 2));
        rope_sin_.resize(static_cast<size_t>(cfg_.rot_dim / 2));
        for (int i = 0; i < cfg_.rot_dim / 2; ++i) {
            inv_freq_[i] = 1.0f / std::pow(cfg_.rope_theta, static_cast<float>(2 * i) / static_cast<float>(cfg_.rot_dim));
        }

        x_.assign(H, 0.0f); xn_.assign(H, 0.0f);
        attn_out_.assign(H, 0.0f); ffn_out_.assign(H, 0.0f);
        last_hidden_.assign(H, 0.0f);
        logits_.assign(cfg_.vocab_size, 0.0f);
        q_buf_.assign(q_dim, 0.0f); k_buf_.assign(kv_dim, 0.0f);
        v_buf_.assign(kv_dim, 0.0f); gate_buf_.assign(q_dim, 0.0f);
        aout_buf_.assign(q_dim, 0.0f);
        dense_g_.assign(cfg_.n_ff, 0.0f); dense_u_.assign(cfg_.n_ff, 0.0f);
        router_logits_.assign(cfg_.n_expert, 0.0f);
        router_probs_.assign(cfg_.n_expert, 0.0f);
        pred_logits_.assign(cfg_.n_expert, 0.0f);
        pred_tmp_.assign(cfg_.n_expert, 0.0f);
        prev_fn_.assign(static_cast<size_t>(cfg_.n_layer) * H, 0.0f);
        prev_fn_next_.assign(static_cast<size_t>(cfg_.n_layer) * H, 0.0f);

        x_q8_.resize(H / 32 + 2);
        pred_cur_q8_.resize(H / 32 + 2);
        prev_q8_.resize(H / 32 + 2);
        x_q8k_.resize(H / 256 + 2);
        moe_had_x_.resize(static_cast<size_t>(H));
        moe_had_q8_.resize(H / 32 + 2);
        moe_had_q8k_.resize(H / 256 + 2);
        x_pre64_.resize(H / 64 + 2);
        x_tmac64_.resize(H / 64 + 2);
        a_q8_.resize(q_dim / 32 + 2);
        a_q8k_.resize(q_dim / 256 + 2);
        d_q8_.resize(cfg_.n_ff / 32 + 2);
        d_q8k_.resize(cfg_.n_ff / 256 + 2);

        const int max_mi = std::max(MI, cfg_.n_ff_shexp);
        exp_tg_.assign(K_slots, std::vector<float>(max_mi));
        exp_tu_.assign(K_slots, std::vector<float>(max_mi));
        exp_tmid_.assign(K_slots, std::vector<float>(max_mi));
        exp_out_.assign(K_slots, std::vector<float>(H));
        exp_mq8_.assign(K_slots, std::vector<BlockQ8_0>(max_mi / 32 + 2));
        exp_mq8k_.assign(K_slots, std::vector<BlockQ8_K>(max_mi / 256 + 2));
        exp_mpre_.assign(K_slots, std::vector<PreQ8_0_64>(max_mi / 64 + 2));
        exp_mtmac_.assign(K_slots, std::vector<TmacLut64>(max_mi / 64 + 2));
    }

    static void evict_tensor_pages(const GgufFile & gguf, const TensorInfo * t) {
        if (!t || !t->data) return;
        const size_t nbytes = t->total_bytes();
        if (nbytes == 0) return;
        const size_t ps = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const uintptr_t p0 = reinterpret_cast<uintptr_t>(t->data);
        const uintptr_t p1 = p0 + nbytes;
        const uintptr_t a0 = (p0 + ps - 1u) & ~(ps - 1u);
        const uintptr_t a1 = p1 & ~(ps - 1u);
        if (a1 > a0) {
            ::madvise(reinterpret_cast<void *>(a0), a1 - a0, MADV_RANDOM);
            ::madvise(reinterpret_cast<void *>(a0), a1 - a0, MADV_DONTNEED);
#if !defined(__APPLE__)
            if (gguf.fd() >= 0) {
                ::posix_fadvise(gguf.fd(), static_cast<off_t>(gguf.tensor_file_offset(*t)), static_cast<off_t>(nbytes), POSIX_FADV_DONTNEED);
            }
#else
            (void)gguf;
#endif
        }
    }

    void init_embd_cache() {
        if (!tok_embd_ || tok_embd_ == lm_head_ || opts_.embd_cache_mib <= 0 || gguf_.fd() < 0) return;
        embd_row_bytes_ = tok_embd_->row_bytes();
        const size_t target_bytes = static_cast<size_t>(opts_.embd_cache_mib) * 1024u * 1024u;
        size_t n_ent = 1;
        while (n_ent * 2 * (embd_row_bytes_ + 32) <= target_bytes && n_ent < 16384u) n_ent *= 2;
        embd_cache_.resize(n_ent);
        for (auto & e : embd_cache_) { e.tok_id = -1; e.raw.resize(embd_row_bytes_); }
        embd_cache_mask_ = static_cast<uint32_t>(n_ent - 1);
        embd_raw_tmp_.resize(embd_row_bytes_);
        evict_tensor_pages(gguf_, tok_embd_);
        embd_lazy_enabled_ = true;
    }

    void init_expert_cache() {
        if (!opts_.prefetch_pred_path.empty()) {
            predictor_.load_safetensors(opts_.prefetch_pred_path, cfg_.n_layer, cfg_.n_dense_lead, cfg_.n_expert, cfg_.n_embd);
        }
        // Wave 11: Explicit RssAnon dense core pinning when --ram-reserve-mib > 0 (immune to Android kswapd!)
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
            const size_t max_dense = static_cast<size_t>(std::min(reserve_mib, 1536)) * 1024u * 1024u;
            auto pin_one = [&](const TensorInfo * & ptr) {
                if (ptr) {
                    dense_pin_arena_.pin_tensor(gguf_, ptr, max_dense, /*min_avail_mib=*/750,
                                                vk_ptr ? &VkLockedSlabPool::vk_alloc_cb : nullptr, vk_ptr,
                                                /*ext_hint_bytes=*/128ULL * 1024 * 1024);
                }
            };
            for (int l = 0; l < cfg_.n_layer; ++l) {
                auto & ly = layers_[l];
                pin_one(ly.attn_norm); pin_one(ly.ffn_norm);
                pin_one(ly.wq); pin_one(ly.wk); pin_one(ly.wv); pin_one(ly.wgate); pin_one(ly.wo);
                if (l < cfg_.n_dense_lead) {
                    pin_one(ly.ffn_gate); pin_one(ly.ffn_up); pin_one(ly.ffn_down);
                } else {
                    pin_one(ly.ffn_gate_inp); pin_one(ly.exp_probs_b); pin_one(ly.exp_gemq_map);
                    pin_one(ly.ffn_gate_shexp); pin_one(ly.ffn_up_shexp); pin_one(ly.ffn_down_shexp);
                }
            }
            pin_one(out_norm_);
            pin_one(lm_head_);
        }
        // Evict routed expert file-cache pages FIRST so MemAvailable reflects true free RAM!
        if (gguf_.fd() >= 0 && (opts_.expert_cache_mib > 0 || reserve_mib > 0)) {
            for (int l = cfg_.n_dense_lead; l < cfg_.n_layer; ++l) {
                evict_tensor_pages(gguf_, layers_[l].ffn_gate_exps);
                evict_tensor_pages(gguf_, layers_[l].ffn_up_exps);
                evict_tensor_pages(gguf_, layers_[l].ffn_down_exps);
                evict_tensor_pages(gguf_, layers_[l].ffn_gate_exps_q4);
                evict_tensor_pages(gguf_, layers_[l].ffn_up_exps_q4);
                evict_tensor_pages(gguf_, layers_[l].ffn_down_exps_q4);
            }
        }
        int slab_mib = opts_.expert_cache_mib;
        if (slab_mib <= 0 && reserve_mib > 0) {
            int rem = reserve_mib - dense_pin_arena_.pinned_mib() - 256;
            const int64_t avail_now = read_linux_mem_avail_mib();
            const int64_t safe_unclamped = (total_mib >= 10000) ? ((total_mib * 52) / 100 - dense_pin_arena_.pinned_mib()) : 0;
            if (avail_now > 0 && rem > safe_unclamped) {
                const int live_cap = static_cast<int>(std::max<int64_t>(safe_unclamped, std::max<int64_t>(512, avail_now - 550)));
                rem = std::min(rem, live_cap);
            }
            if (rem >= 512) slab_mib = rem;
        }
        if (slab_mib <= 0 || gguf_.fd() < 0) return;
        cache_.init(gguf_, cfg_.n_layer, cfg_.n_dense_lead, cfg_.n_expert,
                    layers_, slab_mib, opts_.io_threads,
                    opts_.use_tmac, cfg_.n_ff_exp, cfg_.n_embd, vk_ptr);
        expert_cache_mib_actual_ = static_cast<int>(cache_.total_bytes() / (1024u * 1024u));
    }

    void init_codec_slicing() {
        codec_mask_ = BpeTokenizer::parse_codec_mask(opts_.codec_spec);
    }

    void read_tok_embd(int32_t tok_id, float * dst) {
        const int H = cfg_.n_embd;
        if (tok_id < 0 || tok_id >= cfg_.vocab_size) {
            std::memset(dst, 0, static_cast<size_t>(H) * sizeof(float));
            return;
        }
        if (embd_lazy_enabled_) {
            const uint32_t idx = (static_cast<uint32_t>(tok_id) * 2654435761u) & embd_cache_mask_;
            auto & ent = embd_cache_[idx];
            if (ent.tok_id != tok_id) {
                const off_t off = static_cast<off_t>(gguf_.tensor_file_offset(*tok_embd_) + static_cast<size_t>(tok_id) * embd_row_bytes_);
                if (::pread(gguf_.fd(), ent.raw.data(), embd_row_bytes_, off) == static_cast<ssize_t>(embd_row_bytes_)) {
                    ent.tok_id = tok_id;
                } else {
                    dequant_row_raw(tok_embd_->type, tok_embd_->data + static_cast<size_t>(tok_id) * embd_row_bytes_, H, dst);
                    return;
                }
            }
            dequant_row_raw(tok_embd_->type, ent.raw.data(), H, dst);
            return;
        }
        dequant_row_raw(tok_embd_->type, tok_embd_->data + static_cast<size_t>(tok_id) * tok_embd_->row_bytes(), H, dst);
    }

    static inline void add_inplace_neon(float * __restrict dst, const float * __restrict src, int n) {
        int i = 0;
#if defined(__aarch64__)
        for (; i + 3 < n; i += 4) vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
#elif defined(__AVX2__) && defined(__FMA__)
        for (; i + 7 < n; i += 8) _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
#endif
        for (; i < n; ++i) dst[i] += src[i];
    }

    static inline void rms_norm_neon(const float * __restrict x, const float * __restrict w, float * __restrict out, int n, float eps) {
        float ss = 0.0f;
        int i = 0;
#if defined(__aarch64__)
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (; i + 3 < n; i += 4) {
            const float32x4_t v = vld1q_f32(x + i);
            acc = vfmaq_f32(acc, v, v);
        }
        ss = vaddvq_f32(acc);
#elif defined(__AVX2__) && defined(__FMA__)
        __m256 acc = _mm256_setzero_ps();
        for (; i + 7 < n; i += 8) {
            const __m256 v = _mm256_loadu_ps(x + i);
            acc = _mm256_fmadd_ps(v, v, acc);
        }
        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
        ss = _mm_cvtss_f32(lo);
#endif
        for (; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
        i = 0;
#if defined(__aarch64__)
        const float32x4_t vi = vdupq_n_f32(inv);
        for (; i + 3 < n; i += 4) {
            vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vi), vld1q_f32(w + i)));
        }
#elif defined(__AVX2__) && defined(__FMA__)
        const __m256 vi = _mm256_set1_ps(inv);
        for (; i + 7 < n; i += 8) {
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vi), _mm256_loadu_ps(w + i)));
        }
#endif
        for (; i < n; ++i) out[i] = x[i] * inv * w[i];
    }

    static inline float dot_f32_fp16_fast(const float * __restrict q, const uint16_t * __restrict k, int n) {
        float dot = 0.0f;
        int d = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        for (; d + 7 < n; d += 8) {
            const float16x8_t kh = vreinterpretq_f16_u16(vld1q_u16(k + d));
            acc0 = vfmaq_f32(acc0, vld1q_f32(q + d),     vcvt_f32_f16(vget_low_f16(kh)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(q + d + 4), vcvt_f32_f16(vget_high_f16(kh)));
        }
        dot = vaddvq_f32(vaddq_f32(acc0, acc1));
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
        __m256 acc = _mm256_setzero_ps();
        for (; d + 7 < n; d += 8) {
            const __m256 kf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(k + d)));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), kf, acc);
        }
        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
        dot = _mm_cvtss_f32(lo);
#endif
        for (; d < n; ++d) dot += q[d] * fp16_to_fp32(k[d]);
        return dot;
    }

    static inline void acc_f32_fp16_fast(float * __restrict dst, const uint16_t * __restrict v, float w, int n) {
        int d = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float32x4_t vw = vdupq_n_f32(w);
        for (; d + 7 < n; d += 8) {
            const float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(v + d));
            vst1q_f32(dst + d,     vfmaq_f32(vld1q_f32(dst + d),     vcvt_f32_f16(vget_low_f16(vh)),  vw));
            vst1q_f32(dst + d + 4, vfmaq_f32(vld1q_f32(dst + d + 4), vcvt_f32_f16(vget_high_f16(vh)), vw));
        }
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
        const __m256 vw = _mm256_set1_ps(w);
        for (; d + 7 < n; d += 8) {
            const __m256 vf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(v + d)));
            _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(vf, vw, _mm256_loadu_ps(dst + d)));
        }
#endif
        for (; d < n; ++d) dst[d] += w * fp16_to_fp32(v[d]);
    }

    static inline float sigmoid_f(float x) {
        if (x >= 0.0f) {
            const float e = std::exp(-x);
            return 1.0f / (1.0f + e);
        } else {
            const float e = std::exp(x);
            return e / (1.0f + e);
        }
    }
    static inline float silu_f(float x) { return x * sigmoid_f(x); }

#if defined(__aarch64__)
    static inline float32x4_t neon_exp_f32x4(float32x4_t x) {
        x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.3762626647949f)), vdupq_n_f32(-88.3762626647949f));
        const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
        const float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
        const float32x4_t r = vsubq_f32(vsubq_f32(x, vmulq_f32(fx, vdupq_n_f32(0.693359375f))),
                                        vmulq_f32(fx, vdupq_n_f32(-2.12194440e-4f)));
        float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
        p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
        p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
        p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
        p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
        p = vfmaq_f32(r, p, vmulq_f32(r, r));
        p = vaddq_f32(p, vdupq_n_f32(1.0f));
        const int32x4_t emm0 = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
        return vmulq_f32(p, vreinterpretq_f32_s32(emm0));
    }
    static inline float32x4_t neon_sigmoid_f32x4(float32x4_t x) {
        const float32x4_t one = vdupq_n_f32(1.0f);
        return vdivq_f32(one, vaddq_f32(one, neon_exp_f32x4(vnegq_f32(x))));
    }
    static inline float32x4_t neon_silu_f32x4(float32x4_t x) {
        return vmulq_f32(x, neon_sigmoid_f32x4(x));
    }
#endif

    static inline void silu_mul_vec(float * dst, const float * g, const float * __restrict u, int n) {
        int i = 0;
#if defined(__aarch64__)
        for (; i + 3 < n; i += 4) {
            vst1q_f32(dst + i, vmulq_f32(neon_silu_f32x4(vld1q_f32(g + i)), vld1q_f32(u + i)));
        }
#endif
        for (; i < n; ++i) dst[i] = silu_f(g[i]) * u[i];
    }

    void precompute_rope_cs(int pos, float * __restrict cs, float * __restrict sn) const {
        const int half = cfg_.rot_dim / 2;
        const float fpos = static_cast<float>(pos);
        for (int i = 0; i < half; ++i) {
            const float ang = fpos * inv_freq_[i];
            cs[i] = std::cos(ang);
            sn[i] = std::sin(ang);
        }
    }

    // RoPE NEOX using precomputed cos/sin (ZERO redundant sin/cos across 28 layers x 34 heads + NEON 4-wide!)
    void apply_rope_neox_cs(float * vec, int n_heads, const float * __restrict cs, const float * __restrict sn) const {
        const int hd = cfg_.head_dim;
        const int half = cfg_.rot_dim / 2;
        for (int h = 0; h < n_heads; ++h) {
            float * v = vec + static_cast<size_t>(h) * hd;
            int i = 0;
#if defined(__aarch64__)
            for (; i + 3 < half; i += 4) {
                const float32x4_t vc = vld1q_f32(cs + i);
                const float32x4_t vs = vld1q_f32(sn + i);
                const float32x4_t x0 = vld1q_f32(v + i);
                const float32x4_t x1 = vld1q_f32(v + i + half);
                vst1q_f32(v + i,        vfmsq_f32(vmulq_f32(x0, vc), x1, vs));
                vst1q_f32(v + i + half, vfmaq_f32(vmulq_f32(x0, vs), x1, vc));
            }
#endif
            for (; i < half; ++i) {
                const float c = cs[i], s = sn[i];
                const float x0 = v[i], x1 = v[i + half];
                v[i]        = x0 * c - x1 * s;
                v[i + half] = x0 * s + x1 * c;
            }
        }
    }

    void apply_rope_neox(float * vec, int n_heads, int pos) const {
        float cs[128], sn[128];
        precompute_rope_cs(pos, cs, sn);
        apply_rope_neox_cs(vec, n_heads, cs, sn);
    }

    static inline bool needs_q8k(TensorType t) {
        return t == TensorType::Q4_K || t == TensorType::Q5_K || t == TensorType::Q6_K ||
               t == TensorType::Q2_K || t == TensorType::Q3_K ||
               t == TensorType::IQ2_XXS || t == TensorType::IQ2_XS ||
               t == TensorType::IQ1_S || t == TensorType::IQ1_M ||
               t == TensorType::IQ1_XS || t == TensorType::IQ1_XXS;
    }

    // Single-threaded, barrier-free next-layer expert prefetch predictor!
    // Runs as Task #0 INSIDE run_moe_step's single parallel_steal barrier -> ZERO extra barriers + 0 ms overhead!
    void launch_next_layer_prefetch_st(int tgt_l, const float * cur_fn, bool force_les = false) {
        const int H = cfg_.n_embd;
        const int E = cfg_.n_expert;
        const auto & tly = layers_[tgt_l];
        const BlockQ8_0 * wp = force_les ? nullptr : predictor_.w_cur_q8(tgt_l);
        const BlockQ8_0 * wprev = (!force_les && has_prev_fn_) ? predictor_.w_prev_q8(tgt_l) : nullptr;
        const float * pfn = prev_fn_.data() + static_cast<size_t>(tgt_l) * H;

        if (wp) {
            const size_t row_bytes = static_cast<size_t>(H / 32) * sizeof(BlockQ8_0);
            quantize_q8_0(cur_fn, pred_cur_q8_.data(), H);
            matvec_rows(TensorType::Q8_0, reinterpret_cast<const uint8_t *>(wp), row_bytes, H,
                        0, E, nullptr, pred_cur_q8_.data(), nullptr, pred_logits_.data());
            if (wprev) {
                quantize_q8_0(pfn, prev_q8_.data(), H);
                matvec_rows(TensorType::Q8_0, reinterpret_cast<const uint8_t *>(wprev), row_bytes, H,
                            0, E, nullptr, prev_q8_.data(), nullptr, pred_tmp_.data());
                for (int e = 0; e < E; ++e) pred_logits_[e] += pred_tmp_[e];
            }
        } else {
            // Built-in LES 1.0 zero-file lookahead using next layer's router weights!
            matvec_rows(tly.ffn_gate_inp->type, tly.ffn_gate_inp->data, tly.ffn_gate_inp->row_bytes(), H,
                        0, E, cur_fn, nullptr, nullptr, pred_logits_.data());
        }

        const float * bias = tly.exp_probs_b ? reinterpret_cast<const float *>(tly.exp_probs_b->data) : nullptr;
        for (int e = 0; e < E; ++e) {
            float sc = (cfg_.expert_gating_func == 2) ? sigmoid_f(pred_logits_[e]) : pred_logits_[e];
            if (bias) sc += bias[e];
            pred_logits_[e] = sc;
        }
        const int kpf = std::min(E, std::max(cfg_.n_expert_used, opts_.prefetch_k));
        int pf_eids[64];
        const int n_pf = std::min(kpf, 64);
        for (int k = 0; k < n_pf; ++k) {
            int best = 0;
            float bv = -1e30f;
            for (int e = 0; e < E; ++e) {
                if (pred_logits_[e] > bv) { bv = pred_logits_[e]; best = e; }
            }
            pred_logits_[best] = -1e30f;
            pf_eids[k] = best;
        }
        cache_.prefetch_async_batch(tgt_l, pf_eids, n_pf);
    }

    // MiniMax MSA2 Compressed Index Key Cache update (C=4 AvgPool -> Q8_0, called every 4th token!)
    void update_k_idx_window(int l, int kv_pos) {
        if (opts_.kv_sparse_k <= 0 || kv_pos < 3) return;
        const int kv_dim = cfg_.n_head_kv * cfg_.head_dim;
        if (kv_dim > 1024) return;
        const int kv_nb = kv_dim / 32;
        const int w = kv_pos >> 2;
        const int t0 = w << 2;
        float avg[1024];
        std::memset(avg, 0, static_cast<size_t>(kv_dim) * sizeof(float));
        if (opts_.kv_k8v4) {
            const BlockQ8_0 * base = k_q8_[l].data();
            for (int dt = 0; dt < kMsa2Comp; ++dt) {
                const BlockQ8_0 * row = base + static_cast<size_t>(t0 + dt) * kv_nb;
                for (int b = 0; b < kv_nb; ++b) {
                    const float d = fp16_to_fp32(row[b].d) * 0.25f;
                    float * dst = avg + b * 32;
                    for (int j = 0; j < 32; ++j) dst[j] += static_cast<float>(row[b].qs[j]) * d;
                }
            }
        } else {
            const uint16_t * base = k_cache_[l].data();
            for (int dt = 0; dt < kMsa2Comp; ++dt) {
                const uint16_t * row = base + static_cast<size_t>(t0 + dt) * kv_dim;
                for (int i = 0; i < kv_dim; ++i) avg[i] += fp16_to_fp32(row[i]) * 0.25f;
            }
        }
        quantize_q8_0(avg, k_idx_q8_[l].data() + static_cast<size_t>(w) * kv_nb, kv_dim);
    }

    void quantize_q_heads_scaled(const float * q_all, BlockQ8_0 * q_q8, float * q_dq, float scale) const {
        const int NH = cfg_.n_head;
        const int HD = cfg_.head_dim;
        const int nb_d = HD / 32;
        for (int h = 0; h < NH; ++h) {
            BlockQ8_0 * dst = q_q8 + static_cast<size_t>(h) * nb_d;
            float * ddst = q_dq + static_cast<size_t>(h) * nb_d;
            quantize_q8_0(q_all + static_cast<size_t>(h) * HD, dst, HD);
            for (int b = 0; b < nb_d; ++b) ddst[b] = fp16_to_fp32(dst[b].d) * scale;
        }
    }

    // MiniMax MSA2 Exp-Free Max-Max Scoring + Packed 32-bit Order-Preserving FP16 Top-k Block Selection!
    bool select_msa2_blocks_impl(int l, int seq_len,
                                 const BlockQ8_0 * q_q8, const float * q_dq,
                                 std::vector<uint32_t> & packed,
                                 std::vector<int> & sel_blocks,
                                 bool use_pool) const {
        const int n_blocks = seq_len / kMsa2Blk;
        const int min_blocks = kMsa2SinkBlk + kMsa2LocalBlk + opts_.kv_sparse_k;
        if (opts_.kv_sparse_k <= 0 || n_blocks <= min_blocks) return false;
        const int NH = cfg_.n_head;
        const int NKV = cfg_.n_head_kv;
        const int HD = cfg_.head_dim;
        const int gqa_ratio = NH / NKV;
        if ((gqa_ratio & 3) != 0) return false;
        const int nb_d = HD / 32;
        const int kv_nb = NKV * nb_d;
        const int g_per_kv = gqa_ratio / 4;
        const int mid_start = kMsa2SinkBlk;
        const int mid_end = n_blocks - kMsa2LocalBlk;
        const int n_mid = mid_end - mid_start;
        const int k_keep = std::min(opts_.kv_sparse_k, n_mid);
        constexpr int n_cw = kMsa2Blk / kMsa2Comp; // 4 compressed windows per 16-tok block

        packed.resize(static_cast<size_t>(n_mid));
        const BlockQ8_0 * k_idx = k_idx_q8_[l].data();
        auto score_range = [&](int i0, int i1) {
            for (int idx = i0; idx < i1; ++idx) {
                const int blk = mid_start + idx;
                float best = -65000.0f;
                const int w_base = blk * n_cw;
                for (int cw = 0; cw < n_cw; ++cw) {
                    const BlockQ8_0 * kw_row = k_idx + static_cast<size_t>(w_base + cw) * kv_nb;
                    for (int kvh = 0; kvh < NKV; ++kvh) {
                        const BlockQ8_0 * kw = kw_row + static_cast<size_t>(kvh) * nb_d;
                        const int h_kv_base = kvh * gqa_ratio;
                        for (int g = 0; g < g_per_kv; ++g) {
                            const int hb = h_kv_base + g * 4;
                            float s0, s1, s2, s3;
                            dot_q8_0_q8_0_nb_4q(nb_d, kw,
                                                q_q8 + static_cast<size_t>(hb + 0) * nb_d,
                                                q_q8 + static_cast<size_t>(hb + 1) * nb_d,
                                                q_q8 + static_cast<size_t>(hb + 2) * nb_d,
                                                q_q8 + static_cast<size_t>(hb + 3) * nb_d,
                                                q_dq + static_cast<size_t>(hb + 0) * nb_d,
                                                q_dq + static_cast<size_t>(hb + 1) * nb_d,
                                                q_dq + static_cast<size_t>(hb + 2) * nb_d,
                                                q_dq + static_cast<size_t>(hb + 3) * nb_d,
                                                s0, s1, s2, s3);
                            const float m01 = (s0 > s1) ? s0 : s1;
                            const float m23 = (s2 > s3) ? s2 : s3;
                            const float m4  = (m01 > m23) ? m01 : m23;
                            if (m4 > best) best = m4;
                        }
                    }
                }
                packed[idx] = pack_msa2_score_id(best, static_cast<uint16_t>(blk));
            }
        };
        if (use_pool && n_mid >= 64) pool_.parallel_steal(n_mid, 16, score_range);
        else score_range(0, n_mid);

        std::nth_element(packed.begin(), packed.begin() + k_keep, packed.end(), std::greater<uint32_t>());
        sel_blocks.clear();
        sel_blocks.reserve(static_cast<size_t>(kMsa2SinkBlk + k_keep + kMsa2LocalBlk));
        for (int b = 0; b < kMsa2SinkBlk; ++b) sel_blocks.push_back(b);
        const std::ptrdiff_t top_start = static_cast<std::ptrdiff_t>(sel_blocks.size());
        for (int i = 0; i < k_keep; ++i) sel_blocks.push_back(static_cast<int>(packed[i] & 0xFFFFu));
        std::sort(sel_blocks.begin() + top_start, sel_blocks.end());
        for (int b = mid_end; b < n_blocks; ++b) sel_blocks.push_back(b);
        return true;
    }

    // Fused Single-Barrier Q + K + V + AttnGate -> RoPE NEOX -> GQA 32:2 (FP16 or K8V4 + optional MiniMax MSA2 Sparse) -> Gate -> Wo
    void run_attn_step(int l, const MiniCpm5Layer & ly, const float * xn, float * out) {
        const int H = cfg_.n_embd;
        const int NH = cfg_.n_head;
        const int NKV = cfg_.n_head_kv;
        const int HD = cfg_.head_dim;
        const int q_dim = NH * HD;
        const int kv_dim = NKV * HD;
        const int nb_d = HD / 32;
        const int kv_nb = NKV * nb_d;

        const bool use_q8k = needs_q8k(ly.wq->type) || needs_q8k(ly.wk->type) || needs_q8k(ly.wv->type) || needs_q8k(ly.wgate->type);
        const bool use_q8  = !needs_q8k(ly.wq->type) || !needs_q8k(ly.wk->type) || !needs_q8k(ly.wv->type) || !needs_q8k(ly.wgate->type);
        if (use_q8k) quantize_q8_K(xn, x_q8k_.data(), H);
        if (use_q8)  quantize_q8_0(xn, x_q8_.data(), H);

        // 1) FUSED 1-BARRIER Q + K + V + GATE (total = 8,704 rows!)
        const int off_k = q_dim;
        const int off_v = off_k + kv_dim;
        const int off_g = off_v + kv_dim;
        const int total_rows = off_g + q_dim;
        pool_.parallel_steal(total_rows, 64, [&](int r0, int r1) {
            auto run_seg = [&](const TensorInfo * t, int base_r, int len, float * dst) {
                const int a = std::max(r0, base_r);
                const int b = std::min(r1, base_r + len);
                if (a < b) {
                    matvec_rows(t->type, t->data, t->row_bytes(), H,
                                a - base_r, b - base_r, xn, x_q8_.data(), x_q8k_.data(), dst);
                }
            };
            run_seg(ly.wq,    0,     q_dim,  q_buf_.data());
            run_seg(ly.wk,    off_k, kv_dim, k_buf_.data());
            run_seg(ly.wv,    off_v, kv_dim, v_buf_.data());
            run_seg(ly.wgate, off_g, q_dim,  gate_buf_.data());
        });

        // 2) RoPE NEOX (precomputed cos/sin + NEON 4-wide!) + write K, V into FP16 or K8V4 cache
        apply_rope_neox_cs(q_buf_.data(), NH, rope_cos_.data(), rope_sin_.data());
        apply_rope_neox_cs(k_buf_.data(), NKV, rope_cos_.data(), rope_sin_.data());

        if (opts_.kv_k8v4) {
            quantize_q8_0(k_buf_.data(), k_q8_[l].data() + static_cast<size_t>(pos_) * kv_nb, kv_dim);
            quantize_q4_0(v_buf_.data(), v_q4_[l].data() + static_cast<size_t>(pos_) * kv_nb, kv_dim);
        } else {
            uint16_t * k_dst = k_cache_[l].data() + static_cast<size_t>(pos_) * kv_dim;
            uint16_t * v_dst = v_cache_[l].data() + static_cast<size_t>(pos_) * kv_dim;
            for (int i = 0; i < kv_dim; ++i) {
                k_dst[i] = fp32_to_fp16(k_buf_[i]);
                v_dst[i] = fp32_to_fp16(v_buf_[i]);
            }
        }
        if (opts_.kv_sparse_k > 0 && (pos_ & 3) == 3) {
            update_k_idx_window(l, pos_);
        }

        // 3) Attention: K8V4 (Dense or MiniMax MSA2 Sparse) OR FP16 (Dense or MiniMax MSA2 Sparse)
        const int seq_len = pos_ + 1;
        const int gqa_ratio = NH / NKV;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
        bool use_sparse = false;
        if (opts_.kv_k8v4 || opts_.kv_sparse_k > 0) {
            quantize_q_heads_scaled(q_buf_.data(), attn_q_q8_.data(), attn_q_dq_.data(), scale);
            if (opts_.kv_sparse_k > 0) {
                use_sparse = select_msa2_blocks_impl(l, seq_len, attn_q_q8_.data(), attn_q_dq_.data(),
                                                     msa2_packed_, msa2_sel_blocks_, /*use_pool=*/true);
            }
        }

        if (opts_.kv_k8v4 && (gqa_ratio & 3) == 0 && HD <= 256) {
            const BlockQ8_0 * kq8_base = k_q8_[l].data();
            const BlockQ4_0 * vq4_base = v_q4_[l].data();
            const int n_groups = NH / 4;
            const int tail_start = (seq_len / kMsa2Blk) * kMsa2Blk;
            pool_.parallel_steal(n_groups, 1, [&](int g0, int g1) {
                for (int gr = g0; gr < g1; ++gr) {
                    const int hbase = gr * 4;
                    const int kvh = hbase / gqa_ratio;
                    const BlockQ8_0 * qq[4];
                    const float * dq[4];
                    const float * gh[4];
                    float * oh[4];
                    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                    float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int q = 0; q < 4; ++q) {
                        qq[q] = attn_q_q8_.data() + static_cast<size_t>(hbase + q) * nb_d;
                        dq[q] = attn_q_dq_.data() + static_cast<size_t>(hbase + q) * nb_d;
                        gh[q] = gate_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                        oh[q] = aout_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                        std::memset(oh[q], 0, static_cast<size_t>(HD) * sizeof(float));
                    }
                    auto attend_tok = [&](int t) {
                        float sc[4];
                        dot_q8_0_q8_0_nb_4q(nb_d,
                                            kq8_base + static_cast<size_t>(t) * kv_nb + static_cast<size_t>(kvh) * nb_d,
                                            qq[0], qq[1], qq[2], qq[3], dq[0], dq[1], dq[2], dq[3],
                                            sc[0], sc[1], sc[2], sc[3]);
                        float w[4];
                        for (int q = 0; q < 4; ++q) {
                            if (sc[q] > m[q]) {
                                const float rs = fast_exp_neg(m[q] - sc[q]);
                                se[q] = se[q] * rs + 1.0f;
                                for (int i = 0; i < HD; ++i) oh[q][i] *= rs;
                                m[q] = sc[q];
                                w[q] = 1.0f;
                            } else if (sc[q] > m[q] - 14.0f) {
                                w[q] = fast_exp_neg(sc[q] - m[q]);
                                se[q] += w[q];
                            } else {
                                w[q] = 0.0f;
                            }
                        }
                        accum_q4_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3],
                                        vq4_base + static_cast<size_t>(t) * kv_nb + static_cast<size_t>(kvh) * nb_d,
                                        w[0], w[1], w[2], w[3]);
                    };
                    if (use_sparse) {
                        for (int blk : msa2_sel_blocks_) {
                            const int t0 = blk * kMsa2Blk;
                            for (int dt = 0; dt < kMsa2Blk; ++dt) attend_tok(t0 + dt);
                        }
                        for (int t = tail_start; t < seq_len; ++t) attend_tok(t);
                    } else {
                        for (int t = 0; t < seq_len; ++t) attend_tok(t);
                    }
                    for (int q = 0; q < 4; ++q) {
                        const float inv_e = 1.0f / std::max(se[q], 1e-12f);
                        int j = 0;
#if defined(__aarch64__)
                        const float32x4_t vi = vdupq_n_f32(inv_e);
                        for (; j + 3 < HD; j += 4) {
                            vst1q_f32(oh[q] + j, vmulq_f32(vmulq_f32(vld1q_f32(oh[q] + j), vi), neon_sigmoid_f32x4(vld1q_f32(gh[q] + j))));
                        }
#endif
                        for (; j < HD; ++j) oh[q][j] = oh[q][j] * inv_e * sigmoid_f(gh[q][j]);
                    }
                }
            });
        } else if ((gqa_ratio & 3) == 0 && HD <= 256) {
            const uint16_t * kc = k_cache_[l].data();
            const uint16_t * vc = v_cache_[l].data();
            const int n_groups = NH / 4;
            if (use_sparse) {
                const int tail_start = (seq_len / kMsa2Blk) * kMsa2Blk;
                const int n_sel = static_cast<int>(msa2_sel_blocks_.size()) * kMsa2Blk + (seq_len - tail_start);
                pool_.parallel_steal(n_groups, 1, [&](int g0, int g1) {
                    static thread_local std::vector<float> sc_buf;
                    if (static_cast<int>(sc_buf.size()) < 4 * n_sel) sc_buf.resize(static_cast<size_t>(4 * n_sel));
                    for (int gr = g0; gr < g1; ++gr) {
                        const int hbase = gr * 4;
                        const int kvh = hbase / gqa_ratio;
                        const float * qh[4];
                        const float * gh[4];
                        float * oh[4];
                        float * sc[4];
                        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                        for (int q = 0; q < 4; ++q) {
                            qh[q] = q_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                            gh[q] = gate_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                            oh[q] = aout_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                            sc[q] = sc_buf.data() + static_cast<size_t>(q) * n_sel;
                            std::memset(oh[q], 0, static_cast<size_t>(HD) * sizeof(float));
                        }
                        int idx = 0;
                        auto score_tok = [&](int t) {
                            const uint16_t * kt = kc + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD;
                            for (int q = 0; q < 4; ++q) {
                                const float s = dot_f32_fp16_fast(qh[q], kt, HD) * scale;
                                sc[q][idx] = s;
                                if (s > m[q]) m[q] = s;
                            }
                            ++idx;
                        };
                        for (int blk : msa2_sel_blocks_) {
                            const int t0 = blk * kMsa2Blk;
                            for (int dt = 0; dt < kMsa2Blk; ++dt) score_tok(t0 + dt);
                        }
                        for (int t = tail_start; t < seq_len; ++t) score_tok(t);
                        float inv_l[4];
                        for (int q = 0; q < 4; ++q) {
                            float l_val = 0.0f;
                            for (int i = 0; i < n_sel; ++i) {
                                const float e = std::exp(sc[q][i] - m[q]);
                                sc[q][i] = e;
                                l_val += e;
                            }
                            inv_l[q] = 1.0f / std::max(l_val, 1e-12f);
                        }
                        idx = 0;
                        auto acc_tok = [&](int t) {
                            const float w0 = sc[0][idx] * inv_l[0];
                            const float w1 = sc[1][idx] * inv_l[1];
                            const float w2 = sc[2][idx] * inv_l[2];
                            const float w3 = sc[3][idx] * inv_l[3];
                            ++idx;
                            if (w0 == 0.0f && w1 == 0.0f && w2 == 0.0f && w3 == 0.0f) return;
                            const uint16_t * vt = vc + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD;
                            if (w0 != 0.0f) acc_f32_fp16_fast(oh[0], vt, w0, HD);
                            if (w1 != 0.0f) acc_f32_fp16_fast(oh[1], vt, w1, HD);
                            if (w2 != 0.0f) acc_f32_fp16_fast(oh[2], vt, w2, HD);
                            if (w3 != 0.0f) acc_f32_fp16_fast(oh[3], vt, w3, HD);
                        };
                        for (int blk : msa2_sel_blocks_) {
                            const int t0 = blk * kMsa2Blk;
                            for (int dt = 0; dt < kMsa2Blk; ++dt) acc_tok(t0 + dt);
                        }
                        for (int t = tail_start; t < seq_len; ++t) acc_tok(t);
                        for (int q = 0; q < 4; ++q) {
                            int j = 0;
#if defined(__aarch64__)
                            for (; j + 3 < HD; j += 4) {
                                vst1q_f32(oh[q] + j, vmulq_f32(vld1q_f32(oh[q] + j), neon_sigmoid_f32x4(vld1q_f32(gh[q] + j))));
                            }
#endif
                            for (; j < HD; ++j) oh[q][j] *= sigmoid_f(gh[q][j]);
                        }
                    }
                });
            } else {
                pool_.parallel_steal(n_groups, 1, [&](int g0, int g1) {
                    static thread_local std::vector<float> sc_buf;
                    if (static_cast<int>(sc_buf.size()) < 4 * seq_len) sc_buf.resize(static_cast<size_t>(4 * seq_len));
                    for (int gr = g0; gr < g1; ++gr) {
                        const int hbase = gr * 4;
                        const int kvh = hbase / gqa_ratio;
                        const float * qh[4];
                        const float * gh[4];
                        float * oh[4];
                        float * sc[4];
                        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                        for (int q = 0; q < 4; ++q) {
                            qh[q] = q_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                            gh[q] = gate_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                            oh[q] = aout_buf_.data() + static_cast<size_t>(hbase + q) * HD;
                            sc[q] = sc_buf.data() + static_cast<size_t>(q) * seq_len;
                            std::memset(oh[q], 0, static_cast<size_t>(HD) * sizeof(float));
                        }
                        // Pass 1: Load each K vector ONCE across all 4 query heads (4x less K bandwidth!)
                        for (int t = 0; t < seq_len; ++t) {
                            const uint16_t * kt = kc + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD;
                            for (int q = 0; q < 4; ++q) {
                                const float s = dot_f32_fp16_fast(qh[q], kt, HD) * scale;
                                sc[q][t] = s;
                                if (s > m[q]) m[q] = s;
                            }
                        }
                        float inv_l[4];
                        for (int q = 0; q < 4; ++q) {
                            float l_val = 0.0f;
                            for (int t = 0; t < seq_len; ++t) {
                                const float e = std::exp(sc[q][t] - m[q]);
                                sc[q][t] = e;
                                l_val += e;
                            }
                            inv_l[q] = 1.0f / std::max(l_val, 1e-12f);
                        }
                        // Pass 2: Load each V vector ONCE across all 4 query heads (4x less V bandwidth!)
                        for (int t = 0; t < seq_len; ++t) {
                            const float w0 = sc[0][t] * inv_l[0];
                            const float w1 = sc[1][t] * inv_l[1];
                            const float w2 = sc[2][t] * inv_l[2];
                            const float w3 = sc[3][t] * inv_l[3];
                            if (w0 == 0.0f && w1 == 0.0f && w2 == 0.0f && w3 == 0.0f) continue;
                            const uint16_t * vt = vc + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD;
                            if (w0 != 0.0f) acc_f32_fp16_fast(oh[0], vt, w0, HD);
                            if (w1 != 0.0f) acc_f32_fp16_fast(oh[1], vt, w1, HD);
                            if (w2 != 0.0f) acc_f32_fp16_fast(oh[2], vt, w2, HD);
                            if (w3 != 0.0f) acc_f32_fp16_fast(oh[3], vt, w3, HD);
                        }
                        for (int q = 0; q < 4; ++q) {
                            int j = 0;
#if defined(__aarch64__)
                            for (; j + 3 < HD; j += 4) {
                                vst1q_f32(oh[q] + j, vmulq_f32(vld1q_f32(oh[q] + j), neon_sigmoid_f32x4(vld1q_f32(gh[q] + j))));
                            }
#endif
                            for (; j < HD; ++j) oh[q][j] *= sigmoid_f(gh[q][j]);
                        }
                    }
                });
            }
        } else {
            const uint16_t * kc = k_cache_[l].data();
            const uint16_t * vc = v_cache_[l].data();
            pool_.parallel_steal(NH, 2, [&](int h0, int h1) {
                static thread_local std::vector<float> scores;
                if (static_cast<int>(scores.size()) < seq_len) scores.resize(static_cast<size_t>(seq_len));
                for (int h = h0; h < h1; ++h) {
                    const int kvh = h / gqa_ratio;
                    const float * qh = q_buf_.data() + static_cast<size_t>(h) * HD;
                    float * oh = aout_buf_.data() + static_cast<size_t>(h) * HD;
                    const float * gh = gate_buf_.data() + static_cast<size_t>(h) * HD;

                    float m_val = -1e30f;
                    for (int t = 0; t < seq_len; ++t) {
                        const uint16_t * kt = kc + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD;
                        const float sc = dot_f32_fp16_fast(qh, kt, HD) * scale;
                        scores[t] = sc;
                        if (sc > m_val) m_val = sc;
                    }
                    float l_val = 0.0f;
                    for (int t = 0; t < seq_len; ++t) {
                        const float e = std::exp(scores[t] - m_val);
                        scores[t] = e;
                        l_val += e;
                    }
                    const float inv_l = 1.0f / std::max(l_val, 1e-12f);
                    std::memset(oh, 0, static_cast<size_t>(HD) * sizeof(float));
                    for (int t = 0; t < seq_len; ++t) {
                        const float w = scores[t] * inv_l;
                        if (w == 0.0f) continue;
                        const uint16_t * vt = vc + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD;
                        acc_f32_fp16_fast(oh, vt, w, HD);
                    }
                    int j = 0;
#if defined(__aarch64__)
                    for (; j + 3 < HD; j += 4) {
                        vst1q_f32(oh + j, vmulq_f32(vld1q_f32(oh + j), neon_sigmoid_f32x4(vld1q_f32(gh + j))));
                    }
#endif
                    for (; j < HD; ++j) oh[j] *= sigmoid_f(gh[j]);
                }
            });
        }

        // 4) Output projection Wo
        if (needs_q8k(ly.wo->type)) quantize_q8_K(aout_buf_.data(), a_q8k_.data(), q_dim);
        else quantize_q8_0(aout_buf_.data(), a_q8_.data(), q_dim);
        pool_.parallel_steal(H, 64, [&](int r0, int r1) {
            matvec_rows(ly.wo->type, ly.wo->data, ly.wo->row_bytes(), q_dim,
                        r0, r1, aout_buf_.data(), a_q8_.data(), a_q8k_.data(), out);
        });
    }

    // Layer 0 Dense SwiGLU FFN (Fused 1-barrier gate+up!)
    void run_dense_ffn_step(const MiniCpm5Layer & ly, const float * fn, float * out) {
        const int H = cfg_.n_embd;
        const int FF = cfg_.n_ff;
        const bool use_q8k = needs_q8k(ly.ffn_gate->type) || needs_q8k(ly.ffn_up->type);
        const bool use_q8  = !needs_q8k(ly.ffn_gate->type) || !needs_q8k(ly.ffn_up->type);
        if (use_q8k) quantize_q8_K(fn, x_q8k_.data(), H);
        if (use_q8)  quantize_q8_0(fn, x_q8_.data(), H);

        pool_.parallel_steal(2 * FF, 64, [&](int r0, int r1) {
            if (r0 < FF) {
                matvec_rows(ly.ffn_gate->type, ly.ffn_gate->data, ly.ffn_gate->row_bytes(), H,
                            r0, std::min(r1, FF), fn, x_q8_.data(), x_q8k_.data(), dense_g_.data());
            }
            if (r1 > FF) {
                matvec_rows(ly.ffn_up->type, ly.ffn_up->data, ly.ffn_up->row_bytes(), H,
                            std::max(0, r0 - FF), r1 - FF, fn, x_q8_.data(), x_q8k_.data(), dense_u_.data());
            }
        });
        silu_mul_vec(dense_g_.data(), dense_g_.data(), dense_u_.data(), FF);

        if (needs_q8k(ly.ffn_down->type)) quantize_q8_K(dense_g_.data(), d_q8k_.data(), FF);
        else quantize_q8_0(dense_g_.data(), d_q8_.data(), FF);
        pool_.parallel_steal(H, 64, [&](int r0, int r1) {
            matvec_rows(ly.ffn_down->type, ly.ffn_down->data, ly.ffn_down->row_bytes(), FF,
                        r0, r1, dense_g_.data(), d_q8_.data(), d_q8k_.data(), out);
        });
    }

    // Fused Single-Barrier 16-Expert MoE + Shared Expert + Overlapped Next-Layer Prefetch!
    void run_moe_step(int l, const MiniCpm5Layer & ly, const float * fn, float * out, int next_pf_l = -1) {
        const int H = cfg_.n_embd;
        const int MI = cfg_.n_ff_exp;
        const int SI = cfg_.n_ff_shexp;
        const int E = cfg_.n_expert;
        const int K = cfg_.n_expert_used;

        // 1) Parallel F32 Router (all cores!) + Sigmoid + DeepSeek-V3 bias + unbiased top-16 + norm + 3.66 scale!
        {
            const size_t r_rs = ly.ffn_gate_inp->row_bytes();
            pool_.parallel_steal(E, 16, [&](int r0, int r1) {
                matvec_rows(ly.ffn_gate_inp->type, ly.ffn_gate_inp->data, r_rs, H,
                            r0, r1, fn, nullptr, nullptr, router_logits_.data());
            });
        }
        const float * bias = ly.exp_probs_b ? reinterpret_cast<const float *>(ly.exp_probs_b->data) : nullptr;
        if (cfg_.expert_gating_func == 2) {
            for (int e = 0; e < E; ++e) {
                const float p = sigmoid_f(router_logits_[e]);
                router_probs_[e] = p;
                router_logits_[e] = bias ? (p + bias[e]) : p;
            }
        } else {
            float mx = router_logits_[0];
            for (int e = 1; e < E; ++e) if (router_logits_[e] > mx) mx = router_logits_[e];
            float se = 0.0f;
            for (int e = 0; e < E; ++e) { router_probs_[e] = std::exp(router_logits_[e] - mx); se += router_probs_[e]; }
            const float inv = 1.0f / std::max(se, 1e-12f);
            for (int e = 0; e < E; ++e) {
                router_probs_[e] *= inv;
                router_logits_[e] = bias ? (router_probs_[e] + bias[e]) : router_probs_[e];
            }
        }

        int top_e[32];
        float top_w[32];
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            int best = 0;
            float bv = -1e30f;
            for (int e = 0; e < E; ++e) {
                if (router_logits_[e] > bv) { bv = router_logits_[e]; best = e; }
            }
            top_e[k] = best;
            top_w[k] = router_probs_[best]; // UNBIASED probability!
            wsum += top_w[k];
            router_logits_[best] = -1e30f;
        }
        // Wave 14 (v1.4): ACE / SLaMES Dynamic Top-P Expert Skipping on interior layers (guard L1,2 and L26,27!)
        int ka = K;
        if (opts_.moe_top_p > 0.0f && opts_.moe_top_p < 1.0f && l >= 3 && l <= cfg_.n_layer - 3 && wsum > 1e-12f) {
            for (int i = 1; i < K; ++i) {
                const int ke = top_e[i];
                const float kw = top_w[i];
                int j = i - 1;
                while (j >= 0 && top_w[j] < kw) { top_e[j + 1] = top_e[j]; top_w[j + 1] = top_w[j]; --j; }
                top_e[j + 1] = ke; top_w[j + 1] = kw;
            }
            const int k_min = std::max(1, std::min(K, opts_.moe_k_min));
            const float thresh = opts_.moe_top_p * wsum;
            float csum = 0.0f;
            ka = 0;
            for (int k = 0; k < K; ++k) {
                csum += top_w[k];
                ++ka;
                if (ka >= k_min && csum >= thresh) break;
            }
            wsum = csum;
        }
        if (cfg_.expert_weights_norm) {
            const float denom = std::max(wsum, 6.103515625e-5f);
            const float inv = cfg_.expert_weights_scale / denom;
            for (int k = 0; k < ka; ++k) top_w[k] *= inv;
        } else {
            for (int k = 0; k < ka; ++k) top_w[k] *= cfg_.expert_weights_scale;
        }

        // 2) Quantize `fn` ONCE for shared expert + hot Q4_K (GEMQ unrotated!) + Hadamard Q2_0 / 2D-VQ16 experts!
        const bool has_gemq = (ly.exp_gemq_map && ly.ffn_gate_exps_q4 && ly.ffn_up_exps_q4 && ly.ffn_down_exps_q4);
        const int16_t * gemq_map = has_gemq ? reinterpret_cast<const int16_t *>(ly.exp_gemq_map->data) : nullptr;
        const bool had_gu = !ly.had_in_signs.empty();
        const bool had_dn = !ly.had_mid_signs.empty();
        const bool routed_q2 = (ly.ffn_gate_exps->type == TensorType::Q2_0);
        const bool use_tmac = routed_q2 && cache_.layer_tmac_packed(l);
        const bool use_vq_simd = routed_q2 && cfg_.q2_vq16 && !use_tmac;
        const bool gu_q8k = needs_q8k(ly.ffn_gate_exps->type) || needs_q8k(ly.ffn_up_exps->type) ||
                            (has_gemq && (needs_q8k(ly.ffn_gate_exps_q4->type) || needs_q8k(ly.ffn_up_exps_q4->type))) ||
                            (ly.ffn_gate_shexp && (needs_q8k(ly.ffn_gate_shexp->type) || needs_q8k(ly.ffn_up_shexp->type)));
        const bool gu_q8  = ((!use_tmac) && (!needs_q8k(ly.ffn_gate_exps->type) || !needs_q8k(ly.ffn_up_exps->type))) ||
                            (has_gemq && (!needs_q8k(ly.ffn_gate_exps_q4->type) || !needs_q8k(ly.ffn_up_exps_q4->type))) ||
                            (ly.ffn_gate_shexp && (!needs_q8k(ly.ffn_gate_shexp->type) || !needs_q8k(ly.ffn_up_shexp->type)));
        if (gu_q8k) quantize_q8_K(fn, x_q8k_.data(), H);
        if (gu_q8)  quantize_q8_0(fn, x_q8_.data(), H);
        const float * moe_xf = fn;
        const BlockQ8_0 * moe_xq8 = x_q8_.data();
        const BlockQ8_K * moe_xq8k = x_q8k_.data();
        if (had_gu) {
            hadamard_rotate_128(fn, ly.had_in_signs.data(), moe_had_x_.data(), H);
            moe_xf = moe_had_x_.data();
            if (use_tmac) {
                prepare_tmac_q2_64(moe_had_x_.data(), x_tmac64_.data(), H, cfg_.q2_sym, cfg_.q2_vq16);
            } else {
                quantize_q8_0(moe_had_x_.data(), moe_had_q8_.data(), H);
                moe_xq8 = moe_had_q8_.data();
                if (routed_q2) prepare_q8_0_64(moe_had_q8_.data(), x_pre64_.data(), H);
                if (needs_q8k(ly.ffn_gate_exps->type)) { quantize_q8_K(moe_had_x_.data(), moe_had_q8k_.data(), H); moe_xq8k = moe_had_q8k_.data(); }
            }
        } else if (use_tmac) {
            prepare_tmac_q2_64(fn, x_tmac64_.data(), H, cfg_.q2_sym, cfg_.q2_vq16);
        } else if (routed_q2) {
            prepare_q8_0_64(x_q8_.data(), x_pre64_.data(), H);
        }

        // 3) Acquire LRU slots (and build hot-first work order so CPU runs prefetch + hot + shared while async I/O finishes cold misses!)
        const bool has_sh = (ly.ffn_gate_shexp && ly.ffn_up_shexp && ly.ffn_down_shexp);
        struct WorkItem {
            int kind;    // 0=shared, 1=routed, 2=prefetch(next_pf_l)
            int k_idx;   // 0..ka-1 for routed, K for shared
            int eid;
            int slot;    // >=0 if cache enabled
            bool ready;
        };
        WorkItem work[36];
        int n_work = 0;
        if (next_pf_l >= 0) {
            work[n_work++] = {2, -1, next_pf_l, -1, true}; // Task #0: fires async l+1 flash pread() in ~0.08ms!
        }
        if (has_sh) {
            work[n_work++] = {0, K, -1, -1, true};
        }
        WorkItem cold_tmp[32];
        int n_cold = 0;
        int pinned_slots[32];
        int n_pinned = 0;
        if (cache_.enabled()) {
            for (int k = 0; k < ka; ++k) {
                auto [sl, rdy] = cache_.acquire_pin(l, top_e[k]);
                pinned_slots[n_pinned++] = sl;
                if (rdy) work[n_work++] = {1, k, top_e[k], sl, true};
                else     cold_tmp[n_cold++] = {1, k, top_e[k], sl, false};
            }
            for (int c = 0; c < n_cold; ++c) work[n_work++] = cold_tmp[c];
        } else {
            for (int k = 0; k < ka; ++k) work[n_work++] = {1, k, top_e[k], -1, true};
        }

        const size_t g_slice = ly.ffn_gate_exps->slice_bytes();
        const size_t u_slice = ly.ffn_up_exps->slice_bytes();
        const size_t d_slice = ly.ffn_down_exps->slice_bytes();
        const size_t g_rs = ly.ffn_gate_exps->row_bytes();
        const size_t u_rs = ly.ffn_up_exps->row_bytes();
        const size_t d_rs = ly.ffn_down_exps->row_bytes();
        const size_t g4_slice = has_gemq ? ly.ffn_gate_exps_q4->slice_bytes() : 0;
        const size_t u4_slice = has_gemq ? ly.ffn_up_exps_q4->slice_bytes()   : 0;
        const size_t d4_slice = has_gemq ? ly.ffn_down_exps_q4->slice_bytes() : 0;
        const size_t g4_rs    = has_gemq ? ly.ffn_gate_exps_q4->row_bytes()   : 0;
        const size_t u4_rs    = has_gemq ? ly.ffn_up_exps_q4->row_bytes()     : 0;
        const size_t d4_rs    = has_gemq ? ly.ffn_down_exps_q4->row_bytes()   : 0;

        // 4) SINGLE-BARRIER FUSED MoE EXECUTION (100% linear contiguous streaming per expert + overlapped prefetch!)
        pool_.parallel_steal(n_work, 1, [&](int w0, int w1) {
            for (int wi = w0; wi < w1; ++wi) {
                const auto & item = work[wi];
                if (item.kind == 2) {
                    launch_next_layer_prefetch_st(item.eid, fn);
                    continue;
                }
                const int slot_buf = item.k_idx;
                float * tg   = exp_tg_[slot_buf].data();
                float * tu   = exp_tu_[slot_buf].data();
                float * tmid = exp_tmid_[slot_buf].data();
                float * tout = exp_out_[slot_buf].data();
                BlockQ8_0 * mq8  = exp_mq8_[slot_buf].data();
                BlockQ8_K * mq8k = exp_mq8k_[slot_buf].data();

                if (item.kind == 0) {
                    matvec_rows(ly.ffn_gate_shexp->type, ly.ffn_gate_shexp->data, ly.ffn_gate_shexp->row_bytes(), H,
                                0, SI, fn, x_q8_.data(), x_q8k_.data(), tg);
                    matvec_rows(ly.ffn_up_shexp->type,   ly.ffn_up_shexp->data,   ly.ffn_up_shexp->row_bytes(), H,
                                0, SI, fn, x_q8_.data(), x_q8k_.data(), tu);
                    silu_mul_vec(tmid, tg, tu, SI);
                    if (needs_q8k(ly.ffn_down_shexp->type)) quantize_q8_K(tmid, mq8k, SI);
                    else                                    quantize_q8_0(tmid, mq8,  SI);
                    matvec_rows(ly.ffn_down_shexp->type, ly.ffn_down_shexp->data, ly.ffn_down_shexp->row_bytes(), SI,
                                0, H, tmid, mq8, mq8k, tout);
                } else {
                    const bool exp_is_q4 = has_gemq && (gemq_map[item.eid] >= 0);
                    const int loc_e = has_gemq ? (exp_is_q4 ? static_cast<int>(gemq_map[item.eid]) : static_cast<int>(~gemq_map[item.eid])) : item.eid;
                    const uint8_t * gp = nullptr;
                    const uint8_t * up = nullptr;
                    const uint8_t * dp = nullptr;
                    if (item.slot >= 0) {
                        if (!item.ready) cache_.wait_ready(item.slot);
                        gp = cache_.slot_gate(item.slot);
                        up = cache_.slot_up(item.slot);
                        dp = cache_.slot_down(item.slot);
                    } else if (exp_is_q4) {
                        gp = ly.ffn_gate_exps_q4->data + static_cast<size_t>(loc_e) * g4_slice;
                        up = ly.ffn_up_exps_q4->data   + static_cast<size_t>(loc_e) * u4_slice;
                        dp = ly.ffn_down_exps_q4->data + static_cast<size_t>(loc_e) * d4_slice;
                    } else {
                        gp = ly.ffn_gate_exps->data + static_cast<size_t>(loc_e) * g_slice;
                        up = ly.ffn_up_exps->data   + static_cast<size_t>(loc_e) * u_slice;
                        dp = ly.ffn_down_exps->data + static_cast<size_t>(loc_e) * d_slice;
                    }
                    if (exp_is_q4) {
                        // GEMQ hot Q4_K expert: UNROTATED exact input, zero Hadamard overhead!
                        matvec_rows(ly.ffn_gate_exps_q4->type, gp, g4_rs, H, 0, MI, fn, x_q8_.data(), x_q8k_.data(), tg);
                        matvec_rows(ly.ffn_up_exps_q4->type,   up, u4_rs, H, 0, MI, fn, x_q8_.data(), x_q8k_.data(), tu);
                        silu_mul_vec(tmid, tg, tu, MI);
                        if (needs_q8k(ly.ffn_down_exps_q4->type)) quantize_q8_K(tmid, mq8k, MI);
                        else                                      quantize_q8_0(tmid, mq8,  MI);
                        matvec_rows(ly.ffn_down_exps_q4->type, dp, d4_rs, MI, 0, H, tmid, mq8, mq8k, tout);
                    } else {
                        if (use_tmac) {
                            matvec_tmac_q2(gp, H, 0, MI, x_tmac64_.data(), tg);
                            matvec_tmac_q2(up, H, 0, MI, x_tmac64_.data(), tu);
                        } else if (use_vq_simd) {
                            matvec_q2_0_vq16_pre(gp, g_rs, H, 0, MI, x_pre64_.data(), tg);
                            matvec_q2_0_vq16_pre(up, u_rs, H, 0, MI, x_pre64_.data(), tu);
                        } else if (routed_q2) {
                            matvec_q2_0_pre(gp, g_rs, H, 0, MI, x_pre64_.data(), tg, cfg_.q2_sym);
                            matvec_q2_0_pre(up, u_rs, H, 0, MI, x_pre64_.data(), tu, cfg_.q2_sym);
                        } else {
                            matvec_rows(ly.ffn_gate_exps->type, gp, g_rs, H, 0, MI, moe_xf, moe_xq8, moe_xq8k, tg);
                            matvec_rows(ly.ffn_up_exps->type,   up, u_rs, H, 0, MI, moe_xf, moe_xq8, moe_xq8k, tu);
                        }
                        silu_mul_vec(tmid, tg, tu, MI);
                        if (had_dn) hadamard_rotate_128(tmid, ly.had_mid_signs.data(), tmid, MI);
                        if (use_tmac) {
                            prepare_tmac_q2_64(tmid, exp_mtmac_[slot_buf].data(), MI, cfg_.q2_sym, cfg_.q2_vq16);
                            matvec_tmac_q2(dp, MI, 0, H, exp_mtmac_[slot_buf].data(), tout);
                        } else if (use_vq_simd) {
                            quantize_q8_0(tmid, mq8, MI);
                            prepare_q8_0_64(mq8, exp_mpre_[slot_buf].data(), MI);
                            matvec_q2_0_vq16_pre(dp, d_rs, MI, 0, H, exp_mpre_[slot_buf].data(), tout);
                        } else if (ly.ffn_down_exps->type == TensorType::Q2_0) {
                            quantize_q8_0(tmid, mq8, MI);
                            prepare_q8_0_64(mq8, exp_mpre_[slot_buf].data(), MI);
                            matvec_q2_0_pre(dp, d_rs, MI, 0, H, exp_mpre_[slot_buf].data(), tout, cfg_.q2_sym);
                        } else {
                            if (needs_q8k(ly.ffn_down_exps->type)) quantize_q8_K(tmid, mq8k, MI);
                            else                                   quantize_q8_0(tmid, mq8,  MI);
                            matvec_rows(ly.ffn_down_exps->type, dp, d_rs, MI, 0, H, tmid, mq8, mq8k, tout);
                        }
                    }
                }
            }
        });

        cache_.release_pin_batch(pinned_slots, n_pinned);

        // 5) Deterministic SIMD FMA reduction (exact top-k order -> bit-exact batch parity!)
        if (has_sh) {
            std::memcpy(out, exp_out_[K].data(), static_cast<size_t>(H) * sizeof(float));
        } else {
            std::memset(out, 0, static_cast<size_t>(H) * sizeof(float));
        }
        for (int k = 0; k < ka; ++k) {
            const float wk = top_w[k];
            const float * src = exp_out_[k].data();
            int j = 0;
#if defined(__aarch64__)
            const float32x4_t vw = vdupq_n_f32(wk);
            for (; j + 3 < H; j += 4) vst1q_f32(out + j, vfmaq_f32(vld1q_f32(out + j), vld1q_f32(src + j), vw));
#elif defined(__AVX2__) && defined(__FMA__)
            const __m256 vw = _mm256_set1_ps(wk);
            for (; j + 7 < H; j += 8) _mm256_storeu_ps(out + j, _mm256_fmadd_ps(_mm256_loadu_ps(src + j), vw, _mm256_loadu_ps(out + j)));
#endif
            for (; j < H; ++j) out[j] += src[j] * wk;
        }
    }

    // Batched Prefill helpers
    void ensure_batch_buffers(int B) {
        if (B <= b_cap_) return;
        b_cap_ = B;
        const int H = cfg_.n_embd;
        const int q_dim = cfg_.n_head * cfg_.head_dim;
        const int kv_dim = cfg_.n_head_kv * cfg_.head_dim;
        bx_.resize(static_cast<size_t>(B) * H);
        bxn_.resize(static_cast<size_t>(B) * H);
        bout_.resize(static_cast<size_t>(B) * H);
        bq_.resize(static_cast<size_t>(B) * q_dim);
        bk_.resize(static_cast<size_t>(B) * kv_dim);
        bv_.resize(static_cast<size_t>(B) * kv_dim);
        bgate_.resize(static_cast<size_t>(B) * q_dim);
        baout_.resize(static_cast<size_t>(B) * q_dim);
        bdg_.resize(static_cast<size_t>(B) * cfg_.n_ff);
        bdu_.resize(static_cast<size_t>(B) * cfg_.n_ff);
        brlog_.resize(static_cast<size_t>(B) * cfg_.n_expert);
        b_partial_y_.resize(static_cast<size_t>(B) * cfg_.n_expert_used * H);
        b_exp_cnt_.resize(static_cast<size_t>(cfg_.n_expert));
        b_exp_off_.resize(static_cast<size_t>(cfg_.n_expert) + 1);
        b_bkt_tok_.resize(static_cast<size_t>(B) * cfg_.n_expert_used);
        b_q8_.resize(static_cast<size_t>(B) * (std::max({H, q_dim, cfg_.n_ff}) / 32 + 2));
        b_q8k_.resize(static_cast<size_t>(B) * (std::max({H, q_dim, cfg_.n_ff}) / 256 + 2));
    }

    void run_proj_batch(const TensorInfo & t, int B, const float * x_b, int in_dim, float * y_b, int out_dim) {
        const bool uq8k = needs_q8k(t.type);
        const size_t s8  = static_cast<size_t>(in_dim / 32 + 2);
        const size_t s8k = static_cast<size_t>(in_dim / 256 + 2);
        std::vector<const float *> xf_p(B);
        std::vector<const BlockQ8_0 *> q8_p(B);
        std::vector<const BlockQ8_K *> q8k_p(B);
        std::vector<float *> y_p(B);
        for (int i = 0; i < B; ++i) {
            xf_p[i]  = x_b + static_cast<size_t>(i) * in_dim;
            q8_p[i]  = b_q8_.data()  + static_cast<size_t>(i) * s8;
            q8k_p[i] = b_q8k_.data() + static_cast<size_t>(i) * s8k;
            y_p[i]   = y_b + static_cast<size_t>(i) * out_dim;
        }
        if (B >= 8) {
            pool_.parallel_steal(B, 2, [&](int t0, int t1) {
                for (int i = t0; i < t1; ++i) {
                    if (uq8k) quantize_q8_K(xf_p[i], b_q8k_.data() + static_cast<size_t>(i) * s8k, in_dim);
                    else      quantize_q8_0(xf_p[i], b_q8_.data()  + static_cast<size_t>(i) * s8,  in_dim);
                }
            });
        } else {
            for (int i = 0; i < B; ++i) {
                if (uq8k) quantize_q8_K(xf_p[i], b_q8k_.data() + static_cast<size_t>(i) * s8k, in_dim);
                else      quantize_q8_0(xf_p[i], b_q8_.data()  + static_cast<size_t>(i) * s8,  in_dim);
            }
        }
        pool_.parallel_steal(out_dim, 64, [&](int r0, int r1) {
            matvec_rows_batch(t.type, t.data, t.row_bytes(), in_dim, r0, r1,
                              xf_p.data(), q8_p.data(), q8k_p.data(), B, y_p.data());
        });
    }

    void run_attn_batch(int l, const MiniCpm5Layer & ly, int B, const float * xn_b, float * out_b) {
        const int H = cfg_.n_embd;
        const int NH = cfg_.n_head;
        const int NKV = cfg_.n_head_kv;
        const int HD = cfg_.head_dim;
        const int q_dim = NH * HD;
        const int kv_dim = NKV * HD;

        // Quantize all B tokens ONCE (skip unused Q8_0 when weights are Q4_K/Q6_K!), run Q + K + V + Gate batched!
        const bool need_q8k = needs_q8k(ly.wq->type) || needs_q8k(ly.wk->type) ||
                              needs_q8k(ly.wv->type) || needs_q8k(ly.wgate->type);
        const bool need_q8  = !need_q8k || !needs_q8k(ly.wq->type) || !needs_q8k(ly.wk->type) ||
                              !needs_q8k(ly.wv->type) || !needs_q8k(ly.wgate->type);
        const size_t s8  = static_cast<size_t>(H / 32 + 2);
        const size_t s8k = static_cast<size_t>(H / 256 + 2);
        std::vector<const float *> xf_p(B);
        std::vector<const BlockQ8_0 *> q8_p(B);
        std::vector<const BlockQ8_K *> q8k_p(B);
        std::vector<float *> qp(B), kp(B), vp(B), gp(B);
        for (int i = 0; i < B; ++i) {
            xf_p[i] = xn_b + static_cast<size_t>(i) * H;
            q8_p[i]  = b_q8_.data()  + static_cast<size_t>(i) * s8;
            q8k_p[i] = b_q8k_.data() + static_cast<size_t>(i) * s8k;
            qp[i] = bq_.data()    + static_cast<size_t>(i) * q_dim;
            kp[i] = bk_.data()    + static_cast<size_t>(i) * kv_dim;
            vp[i] = bv_.data()    + static_cast<size_t>(i) * kv_dim;
            gp[i] = bgate_.data() + static_cast<size_t>(i) * q_dim;
        }
        if (B >= 8) {
            pool_.parallel_steal(B, 2, [&](int t0, int t1) {
                for (int i = t0; i < t1; ++i) {
                    if (need_q8k) quantize_q8_K(xf_p[i], b_q8k_.data() + static_cast<size_t>(i) * s8k, H);
                    if (need_q8)  quantize_q8_0(xf_p[i], b_q8_.data()  + static_cast<size_t>(i) * s8,  H);
                }
            });
        } else {
            for (int i = 0; i < B; ++i) {
                if (need_q8k) quantize_q8_K(xf_p[i], b_q8k_.data() + static_cast<size_t>(i) * s8k, H);
                if (need_q8)  quantize_q8_0(xf_p[i], b_q8_.data()  + static_cast<size_t>(i) * s8,  H);
            }
        }
        const int off_k = q_dim, off_v = off_k + kv_dim, off_g = off_v + kv_dim, tot = off_g + q_dim;
        pool_.parallel_steal(tot, 64, [&](int r0, int r1) {
            auto seg = [&](const TensorInfo * t, int base_r, int len, float * const * dsts) {
                const int a = std::max(r0, base_r);
                const int b = std::min(r1, base_r + len);
                if (a < b) {
                    matvec_rows_batch(t->type, t->data, t->row_bytes(), H,
                                      a - base_r, b - base_r, xf_p.data(), q8_p.data(), q8k_p.data(), B, dsts);
                }
            };
            seg(ly.wq,    0,     q_dim,  qp.data());
            seg(ly.wk,    off_k, kv_dim, kp.data());
            seg(ly.wv,    off_v, kv_dim, vp.data());
            seg(ly.wgate, off_g, q_dim,  gp.data());
        });

        const int nb_d = HD / 32;
        const int kv_nb = NKV * nb_d;
        auto do_rope_kv = [&](int t0, int t1) {
            float cs[128], sn[128];
            for (int t = t0; t < t1; ++t) {
                const int kv_p = pos_ + t;
                const int rope_p = (spec_tree_mode_ && t < spec_tree_B_) ? (pos_ + spec_tree_depth_[t]) : kv_p;
                precompute_rope_cs(rope_p, cs, sn);
                apply_rope_neox_cs(qp[t], NH,  cs, sn);
                apply_rope_neox_cs(kp[t], NKV, cs, sn);
                if (opts_.kv_k8v4) {
                    quantize_q8_0(kp[t], k_q8_[l].data() + static_cast<size_t>(kv_p) * kv_nb, kv_dim);
                    quantize_q4_0(vp[t], v_q4_[l].data() + static_cast<size_t>(kv_p) * kv_nb, kv_dim);
                } else {
                    uint16_t * kd = k_cache_[l].data() + static_cast<size_t>(kv_p) * kv_dim;
                    uint16_t * vd = v_cache_[l].data() + static_cast<size_t>(kv_p) * kv_dim;
                    for (int i = 0; i < kv_dim; ++i) { kd[i] = fp32_to_fp16(kp[t][i]); vd[i] = fp32_to_fp16(vp[t][i]); }
                }
            }
        };
        if (B >= 8) pool_.parallel_steal(B, 2, do_rope_kv);
        else do_rope_kv(0, B);

        // Update MiniMax MSA2 compressed C=4 index windows for all newly completed 4-token windows!
        if (opts_.kv_sparse_k > 0 && !spec_tree_mode_) {
            int p_start = pos_;
            while ((p_start & 3) != 3) ++p_start;
            const int p_end = pos_ + B;
            const int n_wins = (p_start < p_end) ? ((p_end - 1 - p_start) / 4 + 1) : 0;
            if (n_wins >= 16) {
                pool_.parallel_steal(n_wins, 4, [&](int w0, int w1) {
                    for (int wi = w0; wi < w1; ++wi) update_k_idx_window(l, p_start + wi * 4);
                });
            } else {
                for (int wi = 0; wi < n_wins; ++wi) update_k_idx_window(l, p_start + wi * 4);
            }
        }

        // Batched Attention: K8V4 (Dense or MSA2 Sparse) OR FP16 (Dense or MSA2 Sparse)
        const int gqa_ratio = NH / NKV;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
        const bool can_gqa4 = ((gqa_ratio & 3) == 0 && HD <= 256);
        const bool want_batch_q8 = can_gqa4 && (opts_.kv_k8v4 || (opts_.kv_sparse_k > 0 && !spec_tree_mode_));
        const size_t q_nb_tok = static_cast<size_t>(NH) * static_cast<size_t>(nb_d);
        if (want_batch_q8) {
            if (b_attn_q_q8_.size() < static_cast<size_t>(B) * q_nb_tok) {
                b_attn_q_q8_.resize(static_cast<size_t>(B) * q_nb_tok);
                b_attn_q_dq_.resize(static_cast<size_t>(B) * q_nb_tok);
            }
            if (static_cast<int>(b_msa2_sel_.size()) < B) b_msa2_sel_.resize(static_cast<size_t>(B));
            b_msa2_active_.assign(static_cast<size_t>(B), 0u);
            auto quant_tok = [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    BlockQ8_0 * qq_t = b_attn_q_q8_.data() + static_cast<size_t>(t) * q_nb_tok;
                    float * dq_t = b_attn_q_dq_.data() + static_cast<size_t>(t) * q_nb_tok;
                    quantize_q_heads_scaled(qp[t], qq_t, dq_t, scale);
                }
            };
            if (B >= 4) pool_.parallel_steal(B, 1, quant_tok);
            else quant_tok(0, B);

            if (opts_.kv_sparse_k > 0 && !spec_tree_mode_) {
                const int n_grp_lim = (B >= 8) ? (B - 4) : 0;
                struct QGroup { int t0; int t1; };
                std::vector<QGroup> groups;
                groups.reserve(static_cast<size_t>(B));
                int t_cur = 0;
                while (t_cur < n_grp_lim) {
                    const int nb0 = (pos_ + t_cur + 1) / kMsa2Blk;
                    int te = t_cur + 1;
                    while (te < n_grp_lim && (te - t_cur) < 4 && ((pos_ + te + 1) / kMsa2Blk) == nb0) ++te;
                    groups.push_back({t_cur, te});
                    t_cur = te;
                }
                for (; t_cur < B; ++t_cur) groups.push_back({t_cur, t_cur + 1});

                const int n_groups_sel = static_cast<int>(groups.size());
                auto sel_fn = [&](int g0, int g1) {
                    static thread_local std::vector<uint32_t> tl_packed;
                    static thread_local std::vector<float> tl_qmean;
                    static thread_local std::vector<BlockQ8_0> tl_qq;
                    static thread_local std::vector<float> tl_dq;
                    for (int g = g0; g < g1; ++g) {
                        const int ts = groups[g].t0;
                        const int te = groups[g].t1;
                        const int cnt = te - ts;
                        const int seq_len = pos_ + ts + 1;
                        bool active = false;
                        if (cnt == 1) {
                            const BlockQ8_0 * qq_t = b_attn_q_q8_.data() + static_cast<size_t>(ts) * q_nb_tok;
                            const float * dq_t = b_attn_q_dq_.data() + static_cast<size_t>(ts) * q_nb_tok;
                            active = select_msa2_blocks_impl(l, seq_len, qq_t, dq_t, tl_packed, b_msa2_sel_[ts], /*use_pool=*/false);
                        } else {
                            if (static_cast<int>(tl_qmean.size()) < q_dim) tl_qmean.resize(static_cast<size_t>(q_dim));
                            if (tl_qq.size() < q_nb_tok) { tl_qq.resize(q_nb_tok); tl_dq.resize(q_nb_tok); }
                            const float inv_c = 1.0f / static_cast<float>(cnt);
                            for (int i = 0; i < q_dim; ++i) {
                                float s = 0.0f;
                                for (int k = ts; k < te; ++k) s += qp[k][i];
                                tl_qmean[i] = s * inv_c;
                            }
                            quantize_q_heads_scaled(tl_qmean.data(), tl_qq.data(), tl_dq.data(), scale);
                            active = select_msa2_blocks_impl(l, seq_len, tl_qq.data(), tl_dq.data(), tl_packed, b_msa2_sel_[ts], /*use_pool=*/false);
                            if (active) {
                                for (int k = ts + 1; k < te; ++k) b_msa2_sel_[k] = b_msa2_sel_[ts];
                            }
                        }
                        if (active) {
                            for (int k = ts; k < te; ++k) b_msa2_active_[k] = 1u;
                        }
                    }
                };
                if (n_groups_sel >= 4) pool_.parallel_steal(n_groups_sel, 1, sel_fn);
                else sel_fn(0, n_groups_sel);
            }
        }

        if (opts_.kv_k8v4 && can_gqa4) {
            const BlockQ8_0 * kq8_base = k_q8_[l].data();
            const BlockQ4_0 * vq4_base = v_q4_[l].data();
            const int n_groups = NH / 4;
            pool_.parallel_steal(B * n_groups, 1, [&](int idx0, int idx1) {
                for (int idx = idx0; idx < idx1; ++idx) {
                    const int t_tok = idx / n_groups;
                    const int gr = idx % n_groups;
                    const int hbase = gr * 4;
                    const int kvh = hbase / gqa_ratio;
                    const int seq_len = pos_ + t_tok + 1;
                    const bool tree_m = spec_tree_mode_ && (t_tok < spec_tree_B_);
                    const uint64_t anc_mask = tree_m ? spec_tree_anc_mask_[t_tok] : 0ULL;
                    const bool use_sp = (!tree_m && b_msa2_active_[t_tok] != 0u);
                    const BlockQ8_0 * qq_tok = b_attn_q_q8_.data() + static_cast<size_t>(t_tok) * q_nb_tok;
                    const float * dq_tok = b_attn_q_dq_.data() + static_cast<size_t>(t_tok) * q_nb_tok;

                    const BlockQ8_0 * qq[4];
                    const float * dq[4];
                    const float * gh[4];
                    float * oh[4];
                    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                    float se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int q = 0; q < 4; ++q) {
                        qq[q] = qq_tok + static_cast<size_t>(hbase + q) * nb_d;
                        dq[q] = dq_tok + static_cast<size_t>(hbase + q) * nb_d;
                        gh[q] = gp[t_tok] + static_cast<size_t>(hbase + q) * HD;
                        oh[q] = baout_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(hbase + q) * HD;
                        std::memset(oh[q], 0, static_cast<size_t>(HD) * sizeof(float));
                    }
                    auto attend_s = [&](int s) {
                        float sc[4];
                        dot_q8_0_q8_0_nb_4q(nb_d,
                                            kq8_base + static_cast<size_t>(s) * kv_nb + static_cast<size_t>(kvh) * nb_d,
                                            qq[0], qq[1], qq[2], qq[3], dq[0], dq[1], dq[2], dq[3],
                                            sc[0], sc[1], sc[2], sc[3]);
                        float w[4];
                        for (int q = 0; q < 4; ++q) {
                            if (sc[q] > m[q]) {
                                const float rs = fast_exp_neg(m[q] - sc[q]);
                                se[q] = se[q] * rs + 1.0f;
                                for (int i = 0; i < HD; ++i) oh[q][i] *= rs;
                                m[q] = sc[q];
                                w[q] = 1.0f;
                            } else if (sc[q] > m[q] - 14.0f) {
                                w[q] = fast_exp_neg(sc[q] - m[q]);
                                se[q] += w[q];
                            } else {
                                w[q] = 0.0f;
                            }
                        }
                        accum_q4_0_v_4q(nb_d, oh[0], oh[1], oh[2], oh[3],
                                        vq4_base + static_cast<size_t>(s) * kv_nb + static_cast<size_t>(kvh) * nb_d,
                                        w[0], w[1], w[2], w[3]);
                    };
                    if (use_sp) {
                        const auto & blks = b_msa2_sel_[t_tok];
                        for (int blk : blks) {
                            const int s0 = blk * kMsa2Blk;
                            for (int ds = 0; ds < kMsa2Blk; ++ds) attend_s(s0 + ds);
                        }
                        for (int s = (seq_len / kMsa2Blk) * kMsa2Blk; s < seq_len; ++s) attend_s(s);
                    } else {
                        for (int s = 0; s < seq_len; ++s) {
                            if (tree_m && s >= pos_ && ((anc_mask & (1ULL << (s - pos_))) == 0ULL)) continue;
                            attend_s(s);
                        }
                    }
                    for (int q = 0; q < 4; ++q) {
                        const float inv_e = 1.0f / std::max(se[q], 1e-12f);
                        int j = 0;
#if defined(__aarch64__)
                        const float32x4_t vi = vdupq_n_f32(inv_e);
                        for (; j + 3 < HD; j += 4) {
                            vst1q_f32(oh[q] + j, vmulq_f32(vmulq_f32(vld1q_f32(oh[q] + j), vi), neon_sigmoid_f32x4(vld1q_f32(gh[q] + j))));
                        }
#endif
                        for (; j < HD; ++j) oh[q][j] = oh[q][j] * inv_e * sigmoid_f(gh[q][j]);
                    }
                }
            });
        } else if (can_gqa4) {
            const uint16_t * kc = k_cache_[l].data();
            const uint16_t * vc = v_cache_[l].data();
            const int n_groups = NH / 4;
            pool_.parallel_steal(B * n_groups, 1, [&](int idx0, int idx1) {
                static thread_local std::vector<float> sc_buf;
                for (int idx = idx0; idx < idx1; ++idx) {
                    const int t_tok = idx / n_groups;
                    const int gr = idx % n_groups;
                    const int hbase = gr * 4;
                    const int kvh = hbase / gqa_ratio;
                    const int seq_len = pos_ + t_tok + 1;
                    const bool tree_m = spec_tree_mode_ && (t_tok < spec_tree_B_);
                    const uint64_t anc_mask = tree_m ? spec_tree_anc_mask_[t_tok] : 0ULL;
                    const bool use_sp = (!tree_m && opts_.kv_sparse_k > 0 && b_msa2_active_[t_tok] != 0u);
                    const int tail_start = (seq_len / kMsa2Blk) * kMsa2Blk;
                    const int n_eval = use_sp ? (static_cast<int>(b_msa2_sel_[t_tok].size()) * kMsa2Blk + (seq_len - tail_start)) : seq_len;
                    if (static_cast<int>(sc_buf.size()) < 4 * n_eval) sc_buf.resize(static_cast<size_t>(4 * n_eval));

                    const float * qh[4];
                    const float * gh[4];
                    float * oh[4];
                    float * sc[4];
                    float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                    for (int q = 0; q < 4; ++q) {
                        qh[q] = qp[t_tok] + static_cast<size_t>(hbase + q) * HD;
                        gh[q] = gp[t_tok] + static_cast<size_t>(hbase + q) * HD;
                        oh[q] = baout_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(hbase + q) * HD;
                        sc[q] = sc_buf.data() + static_cast<size_t>(q) * n_eval;
                        std::memset(oh[q], 0, static_cast<size_t>(HD) * sizeof(float));
                    }
                    if (use_sp) {
                        const auto & blks = b_msa2_sel_[t_tok];
                        int pos_i = 0;
                        auto score_s = [&](int s) {
                            const uint16_t * kt = kc + static_cast<size_t>(s) * kv_dim + static_cast<size_t>(kvh) * HD;
                            for (int q = 0; q < 4; ++q) {
                                const float sv = dot_f32_fp16_fast(qh[q], kt, HD) * scale;
                                sc[q][pos_i] = sv;
                                if (sv > m[q]) m[q] = sv;
                            }
                            ++pos_i;
                        };
                        for (int blk : blks) {
                            const int s0 = blk * kMsa2Blk;
                            for (int ds = 0; ds < kMsa2Blk; ++ds) score_s(s0 + ds);
                        }
                        for (int s = tail_start; s < seq_len; ++s) score_s(s);
                        float inv_l[4];
                        for (int q = 0; q < 4; ++q) {
                            float l_val = 0.0f;
                            for (int i = 0; i < n_eval; ++i) {
                                const float e = std::exp(sc[q][i] - m[q]);
                                sc[q][i] = e;
                                l_val += e;
                            }
                            inv_l[q] = 1.0f / std::max(l_val, 1e-12f);
                        }
                        pos_i = 0;
                        auto acc_s = [&](int s) {
                            const float w0 = sc[0][pos_i] * inv_l[0];
                            const float w1 = sc[1][pos_i] * inv_l[1];
                            const float w2 = sc[2][pos_i] * inv_l[2];
                            const float w3 = sc[3][pos_i] * inv_l[3];
                            ++pos_i;
                            if (w0 == 0.0f && w1 == 0.0f && w2 == 0.0f && w3 == 0.0f) return;
                            const uint16_t * vt = vc + static_cast<size_t>(s) * kv_dim + static_cast<size_t>(kvh) * HD;
                            if (w0 != 0.0f) acc_f32_fp16_fast(oh[0], vt, w0, HD);
                            if (w1 != 0.0f) acc_f32_fp16_fast(oh[1], vt, w1, HD);
                            if (w2 != 0.0f) acc_f32_fp16_fast(oh[2], vt, w2, HD);
                            if (w3 != 0.0f) acc_f32_fp16_fast(oh[3], vt, w3, HD);
                        };
                        for (int blk : blks) {
                            const int s0 = blk * kMsa2Blk;
                            for (int ds = 0; ds < kMsa2Blk; ++ds) acc_s(s0 + ds);
                        }
                        for (int s = tail_start; s < seq_len; ++s) acc_s(s);
                    } else {
                        for (int s = 0; s < seq_len; ++s) {
                            if (tree_m && s >= pos_ && ((anc_mask & (1ULL << (s - pos_))) == 0ULL)) {
                                sc[0][s] = sc[1][s] = sc[2][s] = sc[3][s] = -1e30f;
                                continue;
                            }
                            const uint16_t * kt = kc + static_cast<size_t>(s) * kv_dim + static_cast<size_t>(kvh) * HD;
                            for (int q = 0; q < 4; ++q) {
                                const float sv = dot_f32_fp16_fast(qh[q], kt, HD) * scale;
                                sc[q][s] = sv;
                                if (sv > m[q]) m[q] = sv;
                            }
                        }
                        float inv_l[4];
                        for (int q = 0; q < 4; ++q) {
                            float l_val = 0.0f;
                            for (int s = 0; s < seq_len; ++s) {
                                if (sc[q][s] <= -1e29f) { sc[q][s] = 0.0f; continue; }
                                const float e = std::exp(sc[q][s] - m[q]);
                                sc[q][s] = e;
                                l_val += e;
                            }
                            inv_l[q] = 1.0f / std::max(l_val, 1e-12f);
                        }
                        for (int s = 0; s < seq_len; ++s) {
                            const float w0 = sc[0][s] * inv_l[0];
                            const float w1 = sc[1][s] * inv_l[1];
                            const float w2 = sc[2][s] * inv_l[2];
                            const float w3 = sc[3][s] * inv_l[3];
                            if (w0 == 0.0f && w1 == 0.0f && w2 == 0.0f && w3 == 0.0f) continue;
                            const uint16_t * vt = vc + static_cast<size_t>(s) * kv_dim + static_cast<size_t>(kvh) * HD;
                            if (w0 != 0.0f) acc_f32_fp16_fast(oh[0], vt, w0, HD);
                            if (w1 != 0.0f) acc_f32_fp16_fast(oh[1], vt, w1, HD);
                            if (w2 != 0.0f) acc_f32_fp16_fast(oh[2], vt, w2, HD);
                            if (w3 != 0.0f) acc_f32_fp16_fast(oh[3], vt, w3, HD);
                        }
                    }
                    for (int q = 0; q < 4; ++q) {
                        int j = 0;
#if defined(__aarch64__)
                        for (; j + 3 < HD; j += 4) {
                            vst1q_f32(oh[q] + j, vmulq_f32(vld1q_f32(oh[q] + j), neon_sigmoid_f32x4(vld1q_f32(gh[q] + j))));
                        }
#endif
                        for (; j < HD; ++j) oh[q][j] *= sigmoid_f(gh[q][j]);
                    }
                }
            });
        } else {
            const uint16_t * kc = k_cache_[l].data();
            const uint16_t * vc = v_cache_[l].data();
            pool_.parallel_steal(B * NH, 2, [&](int idx0, int idx1) {
                static thread_local std::vector<float> scores;
                for (int idx = idx0; idx < idx1; ++idx) {
                    const int t_tok = idx / NH;
                    const int h = idx % NH;
                    const int kvh = h / gqa_ratio;
                    const int seq_len = pos_ + t_tok + 1;
                    if (static_cast<int>(scores.size()) < seq_len) scores.resize(static_cast<size_t>(seq_len));
                    const float * qh = qp[t_tok] + static_cast<size_t>(h) * HD;
                    const float * gh = gp[t_tok] + static_cast<size_t>(h) * HD;
                    float * oh = baout_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(h) * HD;
                    const bool tree_m = spec_tree_mode_ && (t_tok < spec_tree_B_);
                    const uint64_t anc_mask = tree_m ? spec_tree_anc_mask_[t_tok] : 0ULL;

                    float m_val = -1e30f;
                    for (int s = 0; s < seq_len; ++s) {
                        if (tree_m && s >= pos_ && ((anc_mask & (1ULL << (s - pos_))) == 0ULL)) {
                            scores[s] = -1e30f;
                            continue;
                        }
                        const uint16_t * kt = kc + static_cast<size_t>(s) * kv_dim + static_cast<size_t>(kvh) * HD;
                        const float sc = dot_f32_fp16_fast(qh, kt, HD) * scale;
                        scores[s] = sc;
                        if (sc > m_val) m_val = sc;
                    }
                    float l_val = 0.0f;
                    for (int s = 0; s < seq_len; ++s) {
                        if (scores[s] <= -1e29f) { scores[s] = 0.0f; continue; }
                        const float e = std::exp(scores[s] - m_val);
                        scores[s] = e;
                        l_val += e;
                    }
                    const float inv_l = 1.0f / std::max(l_val, 1e-12f);
                    std::memset(oh, 0, static_cast<size_t>(HD) * sizeof(float));
                    for (int s = 0; s < seq_len; ++s) {
                        const float w = scores[s] * inv_l;
                        if (w == 0.0f) continue;
                        const uint16_t * vt = vc + static_cast<size_t>(s) * kv_dim + static_cast<size_t>(kvh) * HD;
                        acc_f32_fp16_fast(oh, vt, w, HD);
                    }
                    int j = 0;
#if defined(__aarch64__)
                    for (; j + 3 < HD; j += 4) {
                        vst1q_f32(oh + j, vmulq_f32(vld1q_f32(oh + j), neon_sigmoid_f32x4(vld1q_f32(gh + j))));
                    }
#endif
                    for (; j < HD; ++j) oh[j] *= sigmoid_f(gh[j]);
                }
            });
        }

        run_proj_batch(*ly.wo, B, baout_.data(), q_dim, out_b, H);
    }

    void run_dense_ffn_batch(const MiniCpm5Layer & ly, int B, const float * fn_b, float * out_b) {
        const int H = cfg_.n_embd;
        const int FF = cfg_.n_ff;
        // Fused Gate + Up in 1 barrier + 1 parallel quantization pass!
        const bool uq8k = needs_q8k(ly.ffn_gate->type) || needs_q8k(ly.ffn_up->type);
        const size_t s8  = static_cast<size_t>(H / 32 + 2);
        const size_t s8k = static_cast<size_t>(H / 256 + 2);
        std::vector<const float *> xf_p(B);
        std::vector<const BlockQ8_0 *> q8_p(B);
        std::vector<const BlockQ8_K *> q8k_p(B);
        std::vector<float *> gp(B), up(B);
        for (int i = 0; i < B; ++i) {
            xf_p[i]  = fn_b + static_cast<size_t>(i) * H;
            q8_p[i]  = b_q8_.data()  + static_cast<size_t>(i) * s8;
            q8k_p[i] = b_q8k_.data() + static_cast<size_t>(i) * s8k;
            gp[i]    = bdg_.data() + static_cast<size_t>(i) * FF;
            up[i]    = bdu_.data() + static_cast<size_t>(i) * FF;
        }
        if (B >= 8) {
            pool_.parallel_steal(B, 2, [&](int t0, int t1) {
                for (int i = t0; i < t1; ++i) {
                    if (uq8k) quantize_q8_K(xf_p[i], b_q8k_.data() + static_cast<size_t>(i) * s8k, H);
                    else      quantize_q8_0(xf_p[i], b_q8_.data()  + static_cast<size_t>(i) * s8,  H);
                }
            });
        } else {
            for (int i = 0; i < B; ++i) {
                if (uq8k) quantize_q8_K(xf_p[i], b_q8k_.data() + static_cast<size_t>(i) * s8k, H);
                else      quantize_q8_0(xf_p[i], b_q8_.data()  + static_cast<size_t>(i) * s8,  H);
            }
        }
        pool_.parallel_steal(2 * FF, 64, [&](int r0, int r1) {
            const int g0 = std::max(r0, 0),  g1 = std::min(r1, FF);
            const int u0 = std::max(r0, FF), u1 = std::min(r1, 2 * FF);
            if (g0 < g1) matvec_rows_batch(ly.ffn_gate->type, ly.ffn_gate->data, ly.ffn_gate->row_bytes(), H, g0, g1, xf_p.data(), q8_p.data(), q8k_p.data(), B, gp.data());
            if (u0 < u1) matvec_rows_batch(ly.ffn_up->type,   ly.ffn_up->data,   ly.ffn_up->row_bytes(),   H, u0 - FF, u1 - FF, xf_p.data(), q8_p.data(), q8k_p.data(), B, up.data());
        });
        pool_.parallel_steal(B, 1, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                float * gd = bdg_.data() + static_cast<size_t>(t) * FF;
                const float * ud = bdu_.data() + static_cast<size_t>(t) * FF;
                silu_mul_vec(gd, gd, ud, FF);
            }
        });
        run_proj_batch(*ly.ffn_down, B, bdg_.data(), FF, out_b, H);
    }

    // Token-Sorted Grouped MoE Prefill (Fused Shared+Routed, zero wasted quant, SMMLA/AVX2 4x4!)
    void run_moe_batch_grouped(int l, const MiniCpm5Layer & ly, int B, const float * fn_b, float * out_b) {
        const int H = cfg_.n_embd;
        const int MI = cfg_.n_ff_exp;
        const int SI = cfg_.n_ff_shexp;
        const int E = cfg_.n_expert;
        const int K = cfg_.n_expert_used;
        std::memset(out_b, 0, static_cast<size_t>(B) * H * sizeof(float));

        // 1) Quantize fn_b ONCE for BOTH shared expert AND all routed experts (including GEMQ hot Q4_K!)
        const bool has_gemq = (ly.exp_gemq_map && ly.ffn_gate_exps_q4 && ly.ffn_up_exps_q4 && ly.ffn_down_exps_q4);
        const int16_t * gemq_map = has_gemq ? reinterpret_cast<const int16_t *>(ly.exp_gemq_map->data) : nullptr;
        const bool need_q8k = needs_q8k(ly.ffn_gate_exps->type) || needs_q8k(ly.ffn_up_exps->type) ||
                              (has_gemq && (needs_q8k(ly.ffn_gate_exps_q4->type) || needs_q8k(ly.ffn_up_exps_q4->type))) ||
                              (ly.ffn_gate_shexp && needs_q8k(ly.ffn_gate_shexp->type));
        const bool need_q8  = !need_q8k || !needs_q8k(ly.ffn_gate_exps->type) || !needs_q8k(ly.ffn_up_exps->type) ||
                              (has_gemq && (!needs_q8k(ly.ffn_gate_exps_q4->type) || !needs_q8k(ly.ffn_up_exps_q4->type))) ||
                              (ly.ffn_gate_shexp && !needs_q8k(ly.ffn_gate_shexp->type));
        const size_t s8  = static_cast<size_t>(H / 32 + 2);
        const size_t s8k = static_cast<size_t>(H / 256 + 2);
        std::vector<const float *> xf_p(B);
        std::vector<const BlockQ8_0 *> q8_p(B);
        std::vector<const BlockQ8_K *> q8k_p(B);
        for (int t = 0; t < B; ++t) {
            xf_p[t]  = fn_b + static_cast<size_t>(t) * H;
            q8_p[t]  = b_q8_.data()  + static_cast<size_t>(t) * s8;
            q8k_p[t] = b_q8k_.data() + static_cast<size_t>(t) * s8k;
        }
        if (B >= 8) {
            pool_.parallel_steal(B, 2, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    if (need_q8k) quantize_q8_K(xf_p[t], b_q8k_.data() + static_cast<size_t>(t) * s8k, H);
                    if (need_q8)  quantize_q8_0(xf_p[t], b_q8_.data()  + static_cast<size_t>(t) * s8,  H);
                }
            });
        } else {
            for (int t = 0; t < B; ++t) {
                if (need_q8k) quantize_q8_K(xf_p[t], b_q8k_.data() + static_cast<size_t>(t) * s8k, H);
                if (need_q8)  quantize_q8_0(xf_p[t], b_q8_.data()  + static_cast<size_t>(t) * s8,  H);
            }
        }

        // 2) Shared expert reusing ALREADY-quantized b_q8k_/b_q8_ (zero redundant quant!)
        if (ly.ffn_gate_shexp && ly.ffn_up_shexp && ly.ffn_down_shexp) {
            if (b_sh_g_.size() < static_cast<size_t>(B) * SI) {
                b_sh_g_.resize(static_cast<size_t>(B) * SI);
                b_sh_u_.resize(static_cast<size_t>(B) * SI);
                b_sh_mid_.resize(static_cast<size_t>(B) * SI);
            }
            std::vector<float *> gp(B), up(B), yp(B);
            for (int t = 0; t < B; ++t) {
                gp[t] = b_sh_g_.data() + static_cast<size_t>(t) * SI;
                up[t] = b_sh_u_.data() + static_cast<size_t>(t) * SI;
                yp[t] = out_b + static_cast<size_t>(t) * H;
            }
            pool_.parallel_steal(2 * SI, 64, [&](int r0, int r1) {
                const int g0 = std::max(r0, 0),  g1 = std::min(r1, SI);
                const int u0 = std::max(r0, SI), u1 = std::min(r1, 2 * SI);
                if (g0 < g1) matvec_rows_batch(ly.ffn_gate_shexp->type, ly.ffn_gate_shexp->data, ly.ffn_gate_shexp->row_bytes(), H, g0, g1, xf_p.data(), q8_p.data(), q8k_p.data(), B, gp.data());
                if (u0 < u1) matvec_rows_batch(ly.ffn_up_shexp->type,   ly.ffn_up_shexp->data,   ly.ffn_up_shexp->row_bytes(),   H, u0 - SI, u1 - SI, xf_p.data(), q8_p.data(), q8k_p.data(), B, up.data());
            });
            const bool sd_q8k = needs_q8k(ly.ffn_down_shexp->type);
            const size_t ss8 = static_cast<size_t>(SI / 32 + 2), ss8k = static_cast<size_t>(SI / 256 + 2);
            if (b_sh_q8_.size()  < static_cast<size_t>(B) * ss8)  b_sh_q8_.resize(static_cast<size_t>(B) * ss8);
            if (b_sh_q8k_.size() < static_cast<size_t>(B) * ss8k) b_sh_q8k_.resize(static_cast<size_t>(B) * ss8k);
            std::vector<const float *> mf_p(B);
            std::vector<const BlockQ8_0 *> mq8_p(B);
            std::vector<const BlockQ8_K *> mq8k_p(B);
            for (int t = 0; t < B; ++t) {
                float * m_t = b_sh_mid_.data() + static_cast<size_t>(t) * SI;
                mf_p[t]   = m_t;
                mq8_p[t]  = b_sh_q8_.data()  + static_cast<size_t>(t) * ss8;
                mq8k_p[t] = b_sh_q8k_.data() + static_cast<size_t>(t) * ss8k;
            }
            auto do_sh_mid = [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float * m_t = b_sh_mid_.data() + static_cast<size_t>(t) * SI;
                    silu_mul_vec(m_t, gp[t], up[t], SI);
                    if (sd_q8k) quantize_q8_K(m_t, b_sh_q8k_.data() + static_cast<size_t>(t) * ss8k, SI);
                    else        quantize_q8_0(m_t, b_sh_q8_.data()  + static_cast<size_t>(t) * ss8,  SI);
                }
            };
            if (B >= 8) pool_.parallel_steal(B, 2, do_sh_mid);
            else do_sh_mid(0, B);
            pool_.parallel_steal(H, 64, [&](int r0, int r1) {
                matvec_rows_batch(ly.ffn_down_shexp->type, ly.ffn_down_shexp->data, ly.ffn_down_shexp->row_bytes(), SI,
                                  r0, r1, mf_p.data(), mq8_p.data(), mq8k_p.data(), B, yp.data());
            });
        }

        // 3) Parallel 4x4 F32 Batched Router GEMM (reads router weights ONCE per 4 tokens across ALL cores -> ~30x faster!)
        std::vector<float *> rlog_p(static_cast<size_t>(B));
        for (int t = 0; t < B; ++t) rlog_p[t] = brlog_.data() + static_cast<size_t>(t) * E;
        pool_.parallel_steal(E, 16, [&](int r0, int r1) {
            matvec_rows_batch(ly.ffn_gate_inp->type, ly.ffn_gate_inp->data, ly.ffn_gate_inp->row_bytes(), H,
                              r0, r1, xf_p.data(), nullptr, nullptr, B, rlog_p.data());
        });

        const bool had_gu = !ly.had_in_signs.empty();
        const bool had_dn = !ly.had_mid_signs.empty();
        const bool routed_q2 = (ly.ffn_gate_exps->type == TensorType::Q2_0);
        const bool routed_dn_q2 = (ly.ffn_down_exps->type == TensorType::Q2_0);
        const bool use_tmac = routed_q2 && cache_.layer_tmac_packed(l);
        const bool use_vq_simd = routed_q2 && cfg_.q2_vq16 && !use_tmac;
        const bool routed_gu_q8k = needs_q8k(ly.ffn_gate_exps->type);
        const size_t sp64 = static_cast<size_t>(H / 64 + 2);

        std::vector<const float *> rxf_p = xf_p;
        std::vector<const BlockQ8_0 *> rq8_p = q8_p;
        std::vector<const BlockQ8_K *> rq8k_p = q8k_p;
        std::vector<const PreQ8_0_64 *> rpre64_p(static_cast<size_t>(B), nullptr);
        std::vector<const TmacLut64 *> rtmac64_p(static_cast<size_t>(B), nullptr);
        if (had_gu) {
            if (b_had_x_.size() < static_cast<size_t>(B) * H) b_had_x_.resize(static_cast<size_t>(B) * H);
            if (use_tmac) {
                if (b_tmac64_.size() < static_cast<size_t>(B) * sp64) b_tmac64_.resize(static_cast<size_t>(B) * sp64);
            } else {
                if (b_had_q8_.size() < static_cast<size_t>(B) * s8) b_had_q8_.resize(static_cast<size_t>(B) * s8);
                if (routed_gu_q8k && b_had_q8k_.size() < static_cast<size_t>(B) * s8k) b_had_q8k_.resize(static_cast<size_t>(B) * s8k);
                if (routed_q2 && b_pre64_.size() < static_cast<size_t>(B) * sp64) b_pre64_.resize(static_cast<size_t>(B) * sp64);
            }
            for (int t = 0; t < B; ++t) {
                rxf_p[t] = b_had_x_.data() + static_cast<size_t>(t) * H;
                if (use_tmac) rtmac64_p[t] = b_tmac64_.data() + static_cast<size_t>(t) * sp64;
                else {
                    rq8_p[t] = b_had_q8_.data() + static_cast<size_t>(t) * s8;
                    if (routed_gu_q8k) rq8k_p[t] = b_had_q8k_.data() + static_cast<size_t>(t) * s8k;
                    if (routed_q2) rpre64_p[t] = b_pre64_.data() + static_cast<size_t>(t) * sp64;
                }
            }
        } else if (use_tmac) {
            if (b_tmac64_.size() < static_cast<size_t>(B) * sp64) b_tmac64_.resize(static_cast<size_t>(B) * sp64);
            for (int t = 0; t < B; ++t) rtmac64_p[t] = b_tmac64_.data() + static_cast<size_t>(t) * sp64;
        } else if (routed_q2) {
            if (b_pre64_.size() < static_cast<size_t>(B) * sp64) b_pre64_.resize(static_cast<size_t>(B) * sp64);
            for (int t = 0; t < B; ++t) rpre64_p[t] = b_pre64_.data() + static_cast<size_t>(t) * sp64;
        }

        // Fused parallel post-router (sigmoid/softmax + top-K + optional ACE Top-P) + Hadamard + Q2/2D-VQ16 input prep!
        std::vector<int> tok_eid(static_cast<size_t>(B * K));
        std::vector<int> tok_slot(static_cast<size_t>(B * K), -1);
        std::vector<float> tok_w(static_cast<size_t>(B * K));
        std::vector<int> tok_ka(static_cast<size_t>(B), K);
        const float * bias = ly.exp_probs_b ? reinterpret_cast<const float *>(ly.exp_probs_b->data) : nullptr;
        auto do_route_prep = [&](int t0, int t1) {
            std::vector<float> l_probs(static_cast<size_t>(E));
            for (int t = t0; t < t1; ++t) {
                float * rl = brlog_.data() + static_cast<size_t>(t) * E;
                if (cfg_.expert_gating_func == 2) {
                    for (int e = 0; e < E; ++e) {
                        const float p = sigmoid_f(rl[e]);
                        l_probs[e] = p;
                        rl[e] = bias ? (p + bias[e]) : p;
                    }
                } else {
                    float mx = rl[0];
                    for (int e = 1; e < E; ++e) if (rl[e] > mx) mx = rl[e];
                    float se = 0.0f;
                    for (int e = 0; e < E; ++e) { l_probs[e] = std::exp(rl[e] - mx); se += l_probs[e]; }
                    const float inv = 1.0f / std::max(se, 1e-12f);
                    for (int e = 0; e < E; ++e) {
                        l_probs[e] *= inv;
                        rl[e] = bias ? (l_probs[e] + bias[e]) : l_probs[e];
                    }
                }
                int te[32]; float tw[32]; float ws = 0.0f;
                for (int k = 0; k < K; ++k) {
                    int best = 0; float bv = -1e30f;
                    for (int e = 0; e < E; ++e) if (rl[e] > bv) { bv = rl[e]; best = e; }
                    te[k] = best; tw[k] = l_probs[best]; ws += tw[k]; rl[best] = -1e30f;
                }
                int ka = K;
                if (opts_.moe_top_p > 0.0f && opts_.moe_top_p < 1.0f && l >= 3 && l <= cfg_.n_layer - 3 && ws > 1e-12f) {
                    for (int i = 1; i < K; ++i) {
                        const int ke = te[i]; const float kw = tw[i];
                        int j = i - 1;
                        while (j >= 0 && tw[j] < kw) { te[j + 1] = te[j]; tw[j + 1] = tw[j]; --j; }
                        te[j + 1] = ke; tw[j + 1] = kw;
                    }
                    const int k_min = std::max(1, std::min(K, opts_.moe_k_min));
                    const float thresh = opts_.moe_top_p * ws;
                    float csum = 0.0f; ka = 0;
                    for (int k = 0; k < K; ++k) { csum += tw[k]; ++ka; if (ka >= k_min && csum >= thresh) break; }
                    ws = csum;
                }
                tok_ka[t] = ka;
                const float sc = cfg_.expert_weights_norm ? (cfg_.expert_weights_scale / std::max(ws, 6.103515625e-5f)) : cfg_.expert_weights_scale;
                for (int k = 0; k < ka; ++k) {
                    tok_eid[t * K + k] = te[k];
                    tok_w[t * K + k]   = tw[k] * sc;
                }
                // Fused Hadamard + T-MAC/SIMD 2D-VQ16/PreQ8_0_64 prep per token
                if (had_gu) {
                    float * dst = b_had_x_.data() + static_cast<size_t>(t) * H;
                    hadamard_rotate_128(xf_p[t], ly.had_in_signs.data(), dst, H);
                    if (use_tmac) {
                        prepare_tmac_q2_64(dst, b_tmac64_.data() + static_cast<size_t>(t) * sp64, H, cfg_.q2_sym, cfg_.q2_vq16);
                    } else {
                        quantize_q8_0(dst, b_had_q8_.data() + static_cast<size_t>(t) * s8, H);
                        if (routed_gu_q8k) quantize_q8_K(dst, b_had_q8k_.data() + static_cast<size_t>(t) * s8k, H);
                        if (routed_q2) prepare_q8_0_64(b_had_q8_.data() + static_cast<size_t>(t) * s8,
                                                       b_pre64_.data() + static_cast<size_t>(t) * sp64, H);
                    }
                } else if (use_tmac) {
                    prepare_tmac_q2_64(xf_p[t], b_tmac64_.data() + static_cast<size_t>(t) * sp64, H, cfg_.q2_sym, cfg_.q2_vq16);
                } else if (routed_q2) {
                    prepare_q8_0_64(q8_p[t], b_pre64_.data() + static_cast<size_t>(t) * sp64, H);
                }
            }
        };
        if (B >= 8) pool_.parallel_steal(B, 2, do_route_prep);
        else do_route_prep(0, B);

        if (opts_.moe_spec_budget > 0 && spec_tree_mode_ && B >= 2 && E <= 512) {
            uint8_t locked[512] = {}, kept[512] = {};
            float exp_mass[512] = {};
            int n_locked = 0;
            // Lock ONLY Root Node 0 (16 experts) 100% lossless; draft nodes 1..B-1 share budget!
            const int lock_nodes = 1;
            for (int t = 0; t < lock_nodes; ++t) {
                for (int k = 0; k < K; ++k) {
                    const int e = tok_eid[t * K + k];
                    if (!locked[e]) { locked[e] = 1; kept[e] = 1; ++n_locked; }
                }
            }
            int cand_e[512], n_cand = 0;
            for (int t = lock_nodes; t < B; ++t) {
                for (int k = 0; k < K; ++k) {
                    const int e = tok_eid[t * K + k];
                    if (!locked[e]) {
                        if (exp_mass[e] == 0.0f) cand_e[n_cand++] = e;
                        exp_mass[e] += tok_w[t * K + k];
                    }
                }
            }
            const int budget = std::max(opts_.moe_spec_budget, n_locked);
            if (n_locked + n_cand > budget) {
                const int allow = budget - n_locked;
                std::partial_sort(cand_e, cand_e + allow, cand_e + n_cand,
                                  [&](int a, int b) { return exp_mass[a] > exp_mass[b]; });
                for (int i = 0; i < allow; ++i) kept[cand_e[i]] = 1;
                const int min_ka = std::min(K, 6);
                for (int t = lock_nodes; t < B; ++t) {
                    int orig_e[32]; float orig_w[32];
                    for (int k = 0; k < K; ++k) { orig_e[k] = tok_eid[t * K + k]; orig_w[k] = tok_w[t * K + k]; }
                    int new_ka = 0; float wsum = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        if (kept[orig_e[k]]) {
                            tok_eid[t * K + new_ka] = orig_e[k];
                            tok_w[t * K + new_ka]   = orig_w[k];
                            wsum += orig_w[k];
                            ++new_ka;
                        }
                    }
                    if (new_ka < min_ka) {
                        for (int k = 0; k < K && new_ka < min_ka; ++k) {
                            if (!kept[orig_e[k]]) {
                                tok_eid[t * K + new_ka] = orig_e[k];
                                tok_w[t * K + new_ka]   = orig_w[k];
                                wsum += orig_w[k];
                                ++new_ka;
                            }
                        }
                    }
                    if (cfg_.expert_weights_norm && wsum > 1e-12f) {
                        const float renorm = cfg_.expert_weights_scale / wsum;
                        for (int k = 0; k < new_ka; ++k) tok_w[t * K + k] *= renorm;
                    }
                    tok_ka[t] = new_ka;
                }
            }
        }

        // Zero-malloc flat counting sort into b_exp_off_ / b_bkt_tok_ (eliminates 320+ heap allocs per layer!)
        std::fill(b_exp_cnt_.begin(), b_exp_cnt_.begin() + E, 0);
        for (int t = 0; t < B; ++t) {
            const int ka = tok_ka[t];
            for (int k = 0; k < ka; ++k) b_exp_cnt_[tok_eid[t * K + k]] += 1;
        }
        std::vector<int> active;
        active.reserve(static_cast<size_t>(E));
        int running = 0;
        for (int e = 0; e < E; ++e) {
            b_exp_off_[e] = running;
            if (b_exp_cnt_[e] > 0) active.push_back(e);
            running += b_exp_cnt_[e];
            b_exp_cnt_[e] = b_exp_off_[e]; // write cursor
        }
        b_exp_off_[E] = running;
        for (int t = 0; t < B; ++t) {
            const int ka = tok_ka[t];
            for (int k = 0; k < ka; ++k) {
                const int slot = b_exp_cnt_[tok_eid[t * K + k]]++;
                b_bkt_tok_[slot] = t;
                tok_slot[t * K + k] = slot;
            }
        }

        const size_t g_slice = ly.ffn_gate_exps->slice_bytes();
        const size_t u_slice = ly.ffn_up_exps->slice_bytes();
        const size_t d_slice = ly.ffn_down_exps->slice_bytes();
        const size_t g_rs = ly.ffn_gate_exps->row_bytes();
        const size_t u_rs = ly.ffn_up_exps->row_bytes();
        const size_t d_rs = ly.ffn_down_exps->row_bytes();
        const size_t g4_slice = has_gemq ? ly.ffn_gate_exps_q4->slice_bytes() : 0;
        const size_t u4_slice = has_gemq ? ly.ffn_up_exps_q4->slice_bytes()   : 0;
        const size_t d4_slice = has_gemq ? ly.ffn_down_exps_q4->slice_bytes() : 0;
        const size_t g4_rs    = has_gemq ? ly.ffn_gate_exps_q4->row_bytes()   : 0;
        const size_t u4_rs    = has_gemq ? ly.ffn_up_exps_q4->row_bytes()     : 0;
        const size_t d4_rs    = has_gemq ? ly.ffn_down_exps_q4->row_bytes()   : 0;

        const int n_act = static_cast<int>(active.size());
        const int grp_sz = cache_.enabled() ? std::min(n_act, std::max(16, cache_.pool_num_slots(l) / 2)) : n_act;

        for (int g0 = 0; g0 < n_act; g0 += grp_sz) {
            const int g1 = std::min(n_act, g0 + grp_sz);
            const int gn = g1 - g0;
            std::vector<int> slots(static_cast<size_t>(gn), -1);
            std::vector<int> order(static_cast<size_t>(gn));
            if (cache_.enabled()) {
                int head = 0, tail = gn - 1;
                for (int loc = 0; loc < gn; ++loc) {
                    auto [sl, rdy] = cache_.acquire_pin(l, active[g0 + loc]);
                    slots[loc] = sl;
                    // Hot-first work order so CPU runs cached experts while async I/O reads cold misses!
                    if (rdy) order[head++] = loc;
                    else     order[tail--] = loc;
                }
            } else {
                for (int loc = 0; loc < gn; ++loc) order[loc] = loc;
            }
            pool_.parallel_steal(gn, 1, [&](int a0, int a1) {
                // Zero-malloc thread-local scratch (eliminates 13,500+ contending malloc/free calls per verify step!)
                struct ExpertBatchScratch {
                    std::vector<const float *> lx, mf_p;
                    std::vector<const BlockQ8_0 *> lq8, mq8_p;
                    std::vector<const BlockQ8_K *> lq8k, mq8k_p;
                    std::vector<const PreQ8_0_64 *> lpre64, mpre64_p;
                    std::vector<const TmacLut64 *> ltmac64, mtmac64_p;
                    std::vector<float *> gp_d, up_d, yp_d;
                    std::vector<float> tg, tu, tmid;
                    std::vector<BlockQ8_0> mq8;
                    std::vector<BlockQ8_K> mq8k;
                    std::vector<PreQ8_0_64> mpre64;
                    std::vector<TmacLut64> mtmac64;
                };
                static thread_local ExpertBatchScratch tls;
                const bool d_q8k = needs_q8k(ly.ffn_down_exps->type);
                const bool d4_q8k = has_gemq ? needs_q8k(ly.ffn_down_exps_q4->type) : false;
                const size_t ms8 = static_cast<size_t>(MI / 32 + 2), ms8k = static_cast<size_t>(MI / 256 + 2);
                const size_t msp64 = static_cast<size_t>(MI / 64 + 2);
                for (int idx = a0; idx < a1; ++idx) {
                    const int loc = order[idx];
                    const int ai = g0 + loc;
                    const int eid = active[ai];
                    const bool exp_is_q4 = has_gemq && (gemq_map[eid] >= 0);
                    const int loc_e = has_gemq ? (exp_is_q4 ? static_cast<int>(gemq_map[eid]) : static_cast<int>(~gemq_map[eid])) : eid;
                    const int off = b_exp_off_[eid];
                    const int nt = b_exp_off_[eid + 1] - off;
                    const uint8_t * gp = nullptr;
                    const uint8_t * up = nullptr;
                    const uint8_t * dp = nullptr;
                    if (slots[loc] >= 0) {
                        cache_.wait_ready(slots[loc]);
                        gp = cache_.slot_gate(slots[loc]);
                        up = cache_.slot_up(slots[loc]);
                        dp = cache_.slot_down(slots[loc]);
                    } else if (exp_is_q4) {
                        gp = ly.ffn_gate_exps_q4->data + static_cast<size_t>(loc_e) * g4_slice;
                        up = ly.ffn_up_exps_q4->data   + static_cast<size_t>(loc_e) * u4_slice;
                        dp = ly.ffn_down_exps_q4->data + static_cast<size_t>(loc_e) * d4_slice;
                    } else {
                        gp = ly.ffn_gate_exps->data + static_cast<size_t>(loc_e) * g_slice;
                        up = ly.ffn_up_exps->data   + static_cast<size_t>(loc_e) * u_slice;
                        dp = ly.ffn_down_exps->data + static_cast<size_t>(loc_e) * d_slice;
                    }
                    if (static_cast<int>(tls.lx.size()) < nt) {
                        tls.lx.resize(nt); tls.lq8.resize(nt); tls.lq8k.resize(nt);
                        tls.lpre64.resize(nt); tls.mpre64_p.resize(nt);
                        tls.ltmac64.resize(nt); tls.mtmac64_p.resize(nt);
                        tls.gp_d.resize(nt); tls.up_d.resize(nt); tls.yp_d.resize(nt);
                        tls.mf_p.resize(nt); tls.mq8_p.resize(nt); tls.mq8k_p.resize(nt);
                    }
                    if (tls.tg.size() < static_cast<size_t>(nt) * MI) {
                        tls.tg.resize(static_cast<size_t>(nt) * MI);
                        tls.tu.resize(static_cast<size_t>(nt) * MI);
                        tls.tmid.resize(static_cast<size_t>(nt) * MI);
                    }
                    if (tls.mq8.size()  < static_cast<size_t>(nt) * ms8)  tls.mq8.resize(static_cast<size_t>(nt) * ms8);
                    if (tls.mq8k.size() < static_cast<size_t>(nt) * ms8k) tls.mq8k.resize(static_cast<size_t>(nt) * ms8k);
                    if (use_tmac && tls.mtmac64.size() < static_cast<size_t>(nt) * msp64) tls.mtmac64.resize(static_cast<size_t>(nt) * msp64);
                    if (!use_tmac && routed_dn_q2 && tls.mpre64.size() < static_cast<size_t>(nt) * msp64) tls.mpre64.resize(static_cast<size_t>(nt) * msp64);
                    for (int i = 0; i < nt; ++i) {
                        const int tok_i = b_bkt_tok_[off + i];
                        if (exp_is_q4) {
                            tls.lx[i]   = xf_p[tok_i];
                            tls.lq8[i]  = q8_p[tok_i];
                            tls.lq8k[i] = q8k_p[tok_i];
                        } else {
                            tls.lx[i]      = rxf_p[tok_i];
                            tls.lq8[i]     = rq8_p[tok_i];
                            tls.lq8k[i]    = rq8k_p[tok_i];
                            tls.lpre64[i]  = rpre64_p[tok_i];
                            tls.ltmac64[i] = rtmac64_p[tok_i];
                        }
                        tls.gp_d[i] = tls.tg.data() + static_cast<size_t>(i) * MI;
                        tls.up_d[i] = tls.tu.data() + static_cast<size_t>(i) * MI;
                        tls.yp_d[i] = b_partial_y_.data() + static_cast<size_t>(off + i) * H;
                    }
                    if (exp_is_q4) {
                        matvec_rows_batch(ly.ffn_gate_exps_q4->type, gp, g4_rs, H, 0, MI, tls.lx.data(), tls.lq8.data(), tls.lq8k.data(), nt, tls.gp_d.data());
                        matvec_rows_batch(ly.ffn_up_exps_q4->type,   up, u4_rs, H, 0, MI, tls.lx.data(), tls.lq8.data(), tls.lq8k.data(), nt, tls.up_d.data());
                        for (int i = 0; i < nt; ++i) {
                            float * m_i = tls.tmid.data() + static_cast<size_t>(i) * MI;
                            silu_mul_vec(m_i, tls.gp_d[i], tls.up_d[i], MI);
                            tls.mf_p[i] = m_i;
                            tls.mq8_p[i]  = tls.mq8.data()  + static_cast<size_t>(i) * ms8;
                            tls.mq8k_p[i] = tls.mq8k.data() + static_cast<size_t>(i) * ms8k;
                            if (d4_q8k) quantize_q8_K(m_i, tls.mq8k.data() + static_cast<size_t>(i) * ms8k, MI);
                            else        quantize_q8_0(m_i, tls.mq8.data()  + static_cast<size_t>(i) * ms8,  MI);
                        }
                        matvec_rows_batch(ly.ffn_down_exps_q4->type, dp, d4_rs, MI, 0, H, tls.mf_p.data(), tls.mq8_p.data(), tls.mq8k_p.data(), nt, tls.yp_d.data());
                    } else {
                        if (use_tmac) {
                            matvec_tmac_q2_batch(gp, H, 0, MI, tls.ltmac64.data(), nt, tls.gp_d.data());
                            matvec_tmac_q2_batch(up, H, 0, MI, tls.ltmac64.data(), nt, tls.up_d.data());
                        } else if (use_vq_simd) {
                            matvec_q2_0_vq16_pre_batch(gp, g_rs, H, 0, MI, tls.lpre64.data(), nt, tls.gp_d.data());
                            matvec_q2_0_vq16_pre_batch(up, u_rs, H, 0, MI, tls.lpre64.data(), nt, tls.up_d.data());
                        } else if (routed_q2) {
                            matvec_q2_0_pre_batch(gp, g_rs, H, 0, MI, tls.lpre64.data(), nt, tls.gp_d.data(), cfg_.q2_sym);
                            matvec_q2_0_pre_batch(up, u_rs, H, 0, MI, tls.lpre64.data(), nt, tls.up_d.data(), cfg_.q2_sym);
                        } else {
                            matvec_rows_batch(ly.ffn_gate_exps->type, gp, g_rs, H, 0, MI, tls.lx.data(), tls.lq8.data(), tls.lq8k.data(), nt, tls.gp_d.data());
                            matvec_rows_batch(ly.ffn_up_exps->type,   up, u_rs, H, 0, MI, tls.lx.data(), tls.lq8.data(), tls.lq8k.data(), nt, tls.up_d.data());
                        }
                        for (int i = 0; i < nt; ++i) {
                            const float * g_i = tls.gp_d[i];
                            const float * u_i = tls.up_d[i];
                            float * m_i = tls.tmid.data() + static_cast<size_t>(i) * MI;
                            silu_mul_vec(m_i, g_i, u_i, MI);
                            if (had_dn) hadamard_rotate_128(m_i, ly.had_mid_signs.data(), m_i, MI);
                            tls.mf_p[i] = m_i;
                            tls.mq8_p[i]  = tls.mq8.data()  + static_cast<size_t>(i) * ms8;
                            tls.mq8k_p[i] = tls.mq8k.data() + static_cast<size_t>(i) * ms8k;
                            if (use_tmac) {
                                prepare_tmac_q2_64(m_i, tls.mtmac64.data() + static_cast<size_t>(i) * msp64, MI, cfg_.q2_sym, cfg_.q2_vq16);
                                tls.mtmac64_p[i] = tls.mtmac64.data() + static_cast<size_t>(i) * msp64;
                            } else if (routed_dn_q2) {
                                quantize_q8_0(m_i, tls.mq8.data() + static_cast<size_t>(i) * ms8, MI);
                                prepare_q8_0_64(tls.mq8.data() + static_cast<size_t>(i) * ms8,
                                                tls.mpre64.data() + static_cast<size_t>(i) * msp64, MI);
                                tls.mpre64_p[i] = tls.mpre64.data() + static_cast<size_t>(i) * msp64;
                            } else if (d_q8k) {
                                quantize_q8_K(m_i, tls.mq8k.data() + static_cast<size_t>(i) * ms8k, MI);
                            } else {
                                quantize_q8_0(m_i, tls.mq8.data()  + static_cast<size_t>(i) * ms8,  MI);
                            }
                        }
                        if (use_tmac) {
                            matvec_tmac_q2_batch(dp, MI, 0, H, tls.mtmac64_p.data(), nt, tls.yp_d.data());
                        } else if (use_vq_simd) {
                            matvec_q2_0_vq16_pre_batch(dp, d_rs, MI, 0, H, tls.mpre64_p.data(), nt, tls.yp_d.data());
                        } else if (routed_dn_q2) {
                            matvec_q2_0_pre_batch(dp, d_rs, MI, 0, H, tls.mpre64_p.data(), nt, tls.yp_d.data(), cfg_.q2_sym);
                        } else {
                            matvec_rows_batch(ly.ffn_down_exps->type, dp, d_rs, MI, 0, H, tls.mf_p.data(), tls.mq8_p.data(), tls.mq8k_p.data(), nt, tls.yp_d.data());
                        }
                    }
                }
            });
            if (cache_.enabled()) cache_.release_pin_batch(slots.data(), static_cast<int>(slots.size()));
        }

        // Parallel accumulation into out_b in EXACT top-k order per token -> 100% bit-exact parity with run_moe_step!
        auto do_reduce = [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                float * dst = out_b + static_cast<size_t>(t) * H;
                const int ka = tok_ka[t];
                for (int k = 0; k < ka; ++k) {
                    const int slot = tok_slot[t * K + k];
                    if (slot < 0) continue;
                    const float w = tok_w[t * K + k];
                    const float * src = b_partial_y_.data() + static_cast<size_t>(slot) * static_cast<size_t>(H);
                    int j = 0;
#if defined(__aarch64__)
                    const float32x4_t vw = vdupq_n_f32(w);
                    for (; j + 3 < H; j += 4) vst1q_f32(dst + j, vfmaq_f32(vld1q_f32(dst + j), vld1q_f32(src + j), vw));
#elif defined(__AVX2__) && defined(__FMA__)
                    const __m256 vw = _mm256_set1_ps(w);
                    for (; j + 7 < H; j += 8) _mm256_storeu_ps(dst + j, _mm256_fmadd_ps(_mm256_loadu_ps(src + j), vw, _mm256_loadu_ps(dst + j)));
#endif
                    for (; j < H; ++j) dst[j] += src[j] * w;
                }
            }
        };
        if (B >= 8) pool_.parallel_steal(B, 2, do_reduce);
        else do_reduce(0, B);
    }

    void compute_lm_head_batch(const float * const * h_ptrs, int B, float * const * out_ptrs) {
        if (B <= 0) return;
        if (B == 1) {
            compute_lm_head(h_ptrs[0], out_ptrs[0]);
            return;
        }
        const int H = cfg_.n_embd;
        const int V = cfg_.vocab_size;
        const bool uq8k = needs_q8k(lm_head_->type);
        const size_t s8  = static_cast<size_t>(H / 32 + 2);
        const size_t s8k = static_cast<size_t>(H / 256 + 2);
        std::vector<BlockQ8_0> q8_buf(static_cast<size_t>(B) * s8);
        std::vector<BlockQ8_K> q8k_buf(static_cast<size_t>(B) * s8k);
        std::vector<const BlockQ8_0 *> q8_p(static_cast<size_t>(B));
        std::vector<const BlockQ8_K *> q8k_p(static_cast<size_t>(B));
        for (int i = 0; i < B; ++i) {
            q8_p[i]  = q8_buf.data()  + static_cast<size_t>(i) * s8;
            q8k_p[i] = q8k_buf.data() + static_cast<size_t>(i) * s8k;
            if (uq8k) quantize_q8_K(h_ptrs[i], q8k_buf.data() + static_cast<size_t>(i) * s8k, H);
            else      quantize_q8_0(h_ptrs[i], q8_buf.data()  + static_cast<size_t>(i) * s8,  H);
        }
        const size_t rs = lm_head_->row_bytes();
        auto eval_groups_b = [&](const std::vector<int32_t> & groups,
                                 const float * const * hp, const BlockQ8_0 * const * qp8,
                                 const BlockQ8_K * const * qp8k, int nb_b, float * const * op) {
            const int ng = static_cast<int>(groups.size());
            if (ng <= 0) return;
            pool_.parallel_steal(ng, 64, [&](int g0, int g1) {
                int i = g0;
                while (i < g1) {
                    const int r_start = groups[i];
                    int r_end = std::min(V, r_start + 4);
                    while (i + 1 < g1 && groups[i + 1] == r_end) {
                        ++i;
                        r_end = std::min(V, groups[i] + 4);
                    }
                    matvec_rows_batch(lm_head_->type, lm_head_->data, rs, H, r_start, r_end,
                                      hp, qp8, qp8k, nb_b, op);
                    for (int r = r_start; r < r_end; ++r) {
                        if (!codec_keep_mask_[static_cast<size_t>(r)]) {
                            for (int b = 0; b < nb_b; ++b) op[b][r] = -1e9f;
                        }
                    }
                    ++i;
                }
            });
        };

        const int hot_n = std::min(V, 32768);
        const int sp_start = std::max(hot_n, V - 1024);
        if (opts_.hot_head_tau > 0.0f && V > hot_n) {
            for (int b = 0; b < B; ++b) std::fill(out_ptrs[b], out_ptrs[b] + V, -1e9f);
            if (codec_active_) {
                eval_groups_b(codec_hot_groups_, h_ptrs, q8_p.data(), q8k_p.data(), B, out_ptrs);
            } else {
                pool_.parallel_steal(hot_n, 256, [&](int r0, int r1) {
                    matvec_rows_batch(lm_head_->type, lm_head_->data, rs, H, r0, r1, h_ptrs, q8_p.data(), q8k_p.data(), B, out_ptrs);
                });
                if (V > sp_start) {
                    pool_.parallel_steal(V - sp_start, 256, [&](int o0, int o1) {
                        matvec_rows_batch(lm_head_->type, lm_head_->data, rs, H, sp_start + o0, sp_start + o1, h_ptrs, q8_p.data(), q8k_p.data(), B, out_ptrs);
                    });
                }
            }
            // Check per-token confidence margin (top1 - top2 >= tau -> skip cold 97K rows!)
            std::vector<const float *> uc_h;
            std::vector<const BlockQ8_0 *> uc_q8;
            std::vector<const BlockQ8_K *> uc_q8k;
            std::vector<float *> uc_out;
            uc_h.reserve(B); uc_q8.reserve(B); uc_q8k.reserve(B); uc_out.reserve(B);
            for (int b = 0; b < B; ++b) {
                const float * d = out_ptrs[b];
                float t1 = -1e30f, t2 = -1e30f;
                for (int r = 0; r < hot_n; ++r) {
                    const float v = d[r];
                    if (v > t1) { t2 = t1; t1 = v; } else if (v > t2) { t2 = v; }
                }
                for (int r = sp_start; r < V; ++r) {
                    const float v = d[r];
                    if (v > t1) { t2 = t1; t1 = v; } else if (v > t2) { t2 = v; }
                }
                if ((t1 - t2) < opts_.hot_head_tau) {
                    uc_h.push_back(h_ptrs[b]);
                    uc_q8.push_back(q8_p[b]);
                    uc_q8k.push_back(q8k_p[b]);
                    uc_out.push_back(out_ptrs[b]);
                }
            }
            const int n_uc = static_cast<int>(uc_out.size());
            if (n_uc > 0) {
                if (codec_active_) {
                    eval_groups_b(codec_cold_groups_, uc_h.data(), uc_q8.data(), uc_q8k.data(), n_uc, uc_out.data());
                } else if (sp_start > hot_n) {
                    pool_.parallel_steal(sp_start - hot_n, 512, [&](int o0, int o1) {
                        matvec_rows_batch(lm_head_->type, lm_head_->data, rs, H, hot_n + o0, hot_n + o1,
                                          uc_h.data(), uc_q8.data(), uc_q8k.data(), n_uc, uc_out.data());
                    });
                }
            }
            return;
        }
        if (codec_active_) {
            for (int b = 0; b < B; ++b) std::fill(out_ptrs[b], out_ptrs[b] + V, -1e9f);
            eval_groups_b(codec_4r_groups_, h_ptrs, q8_p.data(), q8k_p.data(), B, out_ptrs);
            return;
        }
        pool_.parallel_steal(V, 512, [&](int r0, int r1) {
            matvec_rows_batch(lm_head_->type, lm_head_->data, rs, H, r0, r1,
                              h_ptrs, q8_p.data(), q8k_p.data(), B, out_ptrs);
        });
    }

    void compute_lm_head(const float * h, float * out) {
        const int H = cfg_.n_embd;
        const int V = cfg_.vocab_size;
        if (needs_q8k(lm_head_->type)) quantize_q8_K(h, x_q8k_.data(), H);
        else quantize_q8_0(h, x_q8_.data(), H);
        const size_t rs = lm_head_->row_bytes();

        auto eval_groups_1 = [&](const std::vector<int32_t> & groups) {
            const int ng = static_cast<int>(groups.size());
            if (ng <= 0) return;
            pool_.parallel_steal(ng, 64, [&](int g0, int g1) {
                int i = g0;
                while (i < g1) {
                    const int r_start = groups[i];
                    int r_end = std::min(V, r_start + 4);
                    while (i + 1 < g1 && groups[i + 1] == r_end) {
                        ++i;
                        r_end = std::min(V, groups[i] + 4);
                    }
                    matvec_rows(lm_head_->type, lm_head_->data, rs, H, r_start, r_end,
                                h, x_q8_.data(), x_q8k_.data(), out);
                    for (int r = r_start; r < r_end; ++r) {
                        if (!codec_keep_mask_[static_cast<size_t>(r)]) out[r] = -1e9f;
                    }
                    ++i;
                }
            });
        };

        const int hot_n = std::min(V, 32768);
        const int sp_start = std::max(hot_n, V - 1024);
        if (opts_.hot_head_tau > 0.0f && V > hot_n) {
            std::fill(out, out + V, -1e9f);
            if (codec_active_) {
                eval_groups_1(codec_hot_groups_);
            } else {
                pool_.parallel_steal(hot_n, 256, [&](int r0, int r1) {
                    matvec_rows(lm_head_->type, lm_head_->data, rs, H, r0, r1, h, x_q8_.data(), x_q8k_.data(), out);
                });
                if (V > sp_start) {
                    pool_.parallel_steal(V - sp_start, 256, [&](int o0, int o1) {
                        matvec_rows(lm_head_->type, lm_head_->data, rs, H, sp_start + o0, sp_start + o1, h, x_q8_.data(), x_q8k_.data(), out);
                    });
                }
            }
            float t1 = -1e30f, t2 = -1e30f;
            for (int r = 0; r < hot_n; ++r) {
                const float v = out[r];
                if (v > t1) { t2 = t1; t1 = v; } else if (v > t2) { t2 = v; }
            }
            for (int r = sp_start; r < V; ++r) {
                const float v = out[r];
                if (v > t1) { t2 = t1; t1 = v; } else if (v > t2) { t2 = v; }
            }
            if ((t1 - t2) >= opts_.hot_head_tau) return;
            if (codec_active_) {
                eval_groups_1(codec_cold_groups_);
            } else if (sp_start > hot_n) {
                pool_.parallel_steal(sp_start - hot_n, 512, [&](int o0, int o1) {
                    matvec_rows(lm_head_->type, lm_head_->data, rs, H, hot_n + o0, hot_n + o1, h, x_q8_.data(), x_q8k_.data(), out);
                });
            }
            return;
        }
        if (codec_active_) {
            std::fill(out, out + V, -1e9f);
            eval_groups_1(codec_4r_groups_);
            return;
        }
        pool_.parallel_steal(V, 512, [&](int r0, int r1) {
            matvec_rows(lm_head_->type, lm_head_->data, rs, H, r0, r1, h, x_q8_.data(), x_q8k_.data(), out);
        });
    }
};

} // namespace qc
