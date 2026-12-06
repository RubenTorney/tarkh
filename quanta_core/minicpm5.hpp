#pragma once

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
};

struct MiniCpm5Options {
    int max_ctx = 4096;
    int expert_cache_mib = 0; // 0 = 100% mmap resident; >0 = strict fixed-RAM LRU slab cache + async flash pread!
    int prefetch_k = 16;      // top-K experts to prefetch asynchronously for layer l+1
    int io_threads = 2;       // parallel async flash pread worker threads (UFS 4.0 / NVMe QD)
    int embd_cache_mib = 4;   // lazy pread() cache for 143 MiB token_embd.weight
    std::string prefetch_pred_path; // optional MiniCPM5-15B-A2_5B-expert_prefetch_predictor.safetensors
    std::string codec_spec = "full"; // optional --codec multi-script lm_head slicing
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
    const TensorInfo * ffn_gate_exps = nullptr;   // [E, MI, H]
    const TensorInfo * ffn_up_exps = nullptr;     // [E, MI, H]
    const TensorInfo * ffn_down_exps = nullptr;   // [E, H, MI]
    const TensorInfo * ffn_gate_shexp = nullptr;  // [SI, H]
    const TensorInfo * ffn_up_shexp = nullptr;    // [SI, H]
    const TensorInfo * ffn_down_shexp = nullptr;  // [H, SI]
    // Optional built-in predictor tensors (if present in LCO GGUF)
    const TensorInfo * pred_w = nullptr;
    const TensorInfo * pred_prev_w = nullptr;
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
              int budget_mib, int n_io_threads) {
        shutdown();
        fd_ = gguf.fd();
        n_layer_ = n_layer;
        n_dense_lead_ = n_dense_lead;
        n_expert_ = n_expert;
        n_moe_layers_ = std::max(0, n_layer - n_dense_lead);
        if (budget_mib <= 0 || n_moe_layers_ <= 0) {
            enabled_ = false;
            return;
        }

        // Compute uniform aligned per-expert slot size across all MoE layers
        layer_info_.resize(static_cast<size_t>(n_layer));
        max_gate_bytes_ = max_up_bytes_ = max_down_bytes_ = 0;
        for (int l = n_dense_lead; l < n_layer; ++l) {
            const auto & ly = layers[l];
            auto & li = layer_info_[l];
            li.gate_off   = gguf.tensor_file_offset(*ly.ffn_gate_exps);
            li.up_off     = gguf.tensor_file_offset(*ly.ffn_up_exps);
            li.down_off   = gguf.tensor_file_offset(*ly.ffn_down_exps);
            li.gate_bytes = ly.ffn_gate_exps->slice_bytes();
            li.up_bytes   = ly.ffn_up_exps->slice_bytes();
            li.down_bytes = ly.ffn_down_exps->slice_bytes();
            max_gate_bytes_ = std::max(max_gate_bytes_, li.gate_bytes);
            max_up_bytes_   = std::max(max_up_bytes_,   li.up_bytes);
            max_down_bytes_ = std::max(max_down_bytes_, li.down_bytes);
        }
        auto align64 = [](size_t x) -> size_t { return (x + 63u) & ~size_t(63u); };
        off_up_   = align64(max_gate_bytes_);
        off_down_ = off_up_ + align64(max_up_bytes_);
        slot_stride_ = off_down_ + align64(max_down_bytes_);

        const size_t budget_bytes = static_cast<size_t>(budget_mib) * 1024u * 1024u;
        const int min_slots = std::max(64, n_expert_ / 2); // always >= 64 slots so active+prefetch never deadlock
        num_slots_ = static_cast<int>(std::max<size_t>(static_cast<size_t>(min_slots), budget_bytes / slot_stride_));
        const int max_useful = n_moe_layers_ * n_expert_;
        if (num_slots_ > max_useful) num_slots_ = max_useful;

        // Allocate 64B-aligned flat slab arena
        const size_t total_bytes = static_cast<size_t>(num_slots_) * slot_stride_;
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
        // Do NOT memset entire 2.4 GiB upfront (demand-pages only as slots fill -> instant load!)
        slots_.reset(new SlotMeta[static_cast<size_t>(num_slots_)]);
        for (int s = 0; s < num_slots_; ++s) {
            slots_[s].key = -1;
            slots_[s].ref_bit = 0;
            slots_[s].pin_count = 0;
            slots_[s].was_prefetched = false;
            slots_[s].state.store(kSlotFree, std::memory_order_relaxed);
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
    int num_slots() const { return num_slots_; }
    size_t slot_stride() const { return slot_stride_; }
    const Stats & stats() const { return stats_; }
    void reset_stats() { stats_ = Stats{}; }

    const uint8_t * slot_gate(int slot) const { return slab_ + static_cast<size_t>(slot) * slot_stride_; }
    const uint8_t * slot_up(int slot)   const { return slab_ + static_cast<size_t>(slot) * slot_stride_ + off_up_; }
    const uint8_t * slot_down(int slot) const { return slab_ + static_cast<size_t>(slot) * slot_stride_ + off_down_; }

    // Non-blocking async prefetch for a batch of experts in one lock!
    void prefetch_async_batch(int layer, const int * eids, int n) {
        if (!enabled_ || layer < n_dense_lead_ || layer >= n_layer_ || n <= 0) return;
        int queued = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const int base_key = (layer - n_dense_lead_) * n_expert_;
            for (int i = 0; i < n; ++i) {
                const int eid = eids[i];
                const int key = base_key + eid;
                if (key_to_slot_[key] >= 0) {
                    slots_[key_to_slot_[key]].ref_bit = 1;
                    continue;
                }
                const int slot = alloc_slot_locked(key, /*is_prefetch=*/true);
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
                slot = alloc_slot_locked(key, /*is_prefetch=*/false);
                if (slot < 0) {
                    throw std::runtime_error("MiniCpm5ExpertSlabCache: no free/unpinned slots");
                }
                slots_[slot].pin_count += 1;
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
        std::lock_guard<std::mutex> lk(mu_);
        if (slots_[slot].pin_count > 0) slots_[slot].pin_count -= 1;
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

    struct LayerFileInfo {
        size_t gate_off = 0, up_off = 0, down_off = 0;
        size_t gate_bytes = 0, up_bytes = 0, down_bytes = 0;
    };
    struct SlotMeta {
        int key = -1;
        int pin_count = 0;
        uint8_t ref_bit = 0;
        bool was_prefetched = false;
        std::atomic<int> state{kSlotFree};
    };
    struct IoJob {
        int slot;
        int layer;
        int eid;
    };

    int alloc_slot_locked(int new_key, bool is_prefetch) {
        // Clock-LRU scan: skip pinned or currently-loading slots
        for (int pass = 0; pass < 2 * num_slots_; ++pass) {
            const int s = clock_hand_;
            clock_hand_ = (clock_hand_ + 1 < num_slots_) ? (clock_hand_ + 1) : 0;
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
        uint8_t * base = slab_ + static_cast<size_t>(job.slot) * slot_stride_;
        pread_full(fd_, base,            li.gate_bytes, li.gate_off + static_cast<size_t>(job.eid) * li.gate_bytes);
        pread_full(fd_, base + off_up_,  li.up_bytes,   li.up_off   + static_cast<size_t>(job.eid) * li.up_bytes);
        pread_full(fd_, base + off_down_,li.down_bytes, li.down_off + static_cast<size_t>(job.eid) * li.down_bytes);
        bytes_read_atomic_.fetch_add(li.gate_bytes + li.up_bytes + li.down_bytes, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(done_mu_);
            slots_[job.slot].state.store(kSlotReady, std::memory_order_release);
        }
        done_cv_.notify_all();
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
    int fd_ = -1;
    int n_layer_ = 0;
    int n_dense_lead_ = 0;
    int n_expert_ = 0;
    int n_moe_layers_ = 0;
    int num_slots_ = 0;
    int clock_hand_ = 0;
    size_t max_gate_bytes_ = 0, max_up_bytes_ = 0, max_down_bytes_ = 0;
    size_t off_up_ = 0, off_down_ = 0, slot_stride_ = 0;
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
        loaded_ = (n_ok == (n_layer - n_dense_lead));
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

    const MiniCpm5Config & config() const { return cfg_; }
    const MiniCpm5Options & options() const { return opts_; }
    const Profile & profile() const { return prof_; }
    void reset_profile() { prof_ = Profile{}; cache_.reset_stats(); }
    const MiniCpm5ExpertSlabCache::Stats & cache_stats() const { return cache_.stats(); }
    int expert_cache_slots() const { return cache_.num_slots(); }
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

    // Zero-cost O(1) speculative KV rollback (MiniCPM5 has pure attention KV, zero recurrent state!)
    void begin_spec_verify(int /*n_draft*/) { spec_base_pos_ = pos_; }
    void commit_spec_verify(int n_committed) {
        if (spec_base_pos_ >= 0) {
            pos_ = std::max(0, std::min(spec_base_pos_ + n_committed, cfg_.max_ctx));
            spec_base_pos_ = -1;
        }
    }
    void restore_batch_step(int n_committed) { commit_spec_verify(n_committed); }
    void begin_spec_verify_tree(int, const int *) {}
    void commit_spec_verify_path(const int *, int) {}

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
        const char magic[8] = {'Q','C','P','M','5','K','V','1'};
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
        const size_t kv_elems = static_cast<size_t>(p) * static_cast<size_t>(kv_dim);
        for (int l = 0; l < nl; ++l) {
            f.write(reinterpret_cast<const char *>(k_cache_[l].data()), static_cast<std::streamsize>(kv_elems * sizeof(uint16_t)));
            f.write(reinterpret_cast<const char *>(v_cache_[l].data()), static_cast<std::streamsize>(kv_elems * sizeof(uint16_t)));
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
        if (!f || std::memcmp(magic, "QCPM5KV1", 8) != 0 ||
            nl != cfg_.n_layer || kv_dim != cfg_.n_head_kv * cfg_.head_dim ||
            p < 0 || p > cfg_.max_ctx || n_tok < 0 || n_tok > cfg_.max_ctx) {
            return false;
        }
        std::vector<int32_t> toks(static_cast<size_t>(n_tok));
        if (n_tok > 0) f.read(reinterpret_cast<char *>(toks.data()), static_cast<std::streamsize>(n_tok) * 4);
        const size_t kv_elems = static_cast<size_t>(p) * static_cast<size_t>(kv_dim);
        for (int l = 0; l < nl; ++l) {
            f.read(reinterpret_cast<char *>(k_cache_[l].data()), static_cast<std::streamsize>(kv_elems * sizeof(uint16_t)));
            f.read(reinterpret_cast<char *>(v_cache_[l].data()), static_cast<std::streamsize>(kv_elems * sizeof(uint16_t)));
        }
        if (!f) return false;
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
            return;
        }
        codec_ids_.clear();
        const int V = std::min(cfg_.vocab_size, tok.vocab_size());
        codec_ids_.reserve(static_cast<size_t>(V));
        for (int i = 0; i < V; ++i) {
            if (tok.is_special_id(i) || BpeTokenizer::is_script_codec_piece(tok.decode_piece(i), codec_mask_)) {
                codec_ids_.push_back(i);
            }
        }
        if (static_cast<int>(codec_ids_.size()) >= V - 64) {
            codec_active_ = false;
            codec_ids_.clear();
            return;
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

            // --- Async Next-Layer Expert Prefetch (overlaps flash I/O with layer l's FFN/MoE!) ---
            if (cache_.enabled() && l + 1 < cfg_.n_layer && l + 1 >= cfg_.n_dense_lead) {
                auto tp0 = Clock::now();
                launch_next_layer_prefetch(l + 1, xn_.data());
                prof_.pred_ms += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
            }

            // Save ffn_norm for next token's _prev predictor term
            if (predictor_.loaded()) {
                std::memcpy(prev_fn_next_.data() + static_cast<size_t>(l) * H, xn_.data(), static_cast<size_t>(H) * sizeof(float));
            }

            // --- FFN (Dense on L0, Fused 1-barrier 16+1 MoE on L1..27) ---
            auto t1 = Clock::now();
            if (l < cfg_.n_dense_lead) {
                run_dense_ffn_step(ly, xn_.data(), ffn_out_.data());
                prof_.dense_ms += std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
            } else {
                run_moe_step(l, ly, xn_.data(), ffn_out_.data());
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
            for (int t = 0; t < B; ++t) {
                rms_norm_neon(bx_.data() + static_cast<size_t>(t) * H,
                              reinterpret_cast<const float *>(ly.attn_norm->data),
                              bxn_.data() + static_cast<size_t>(t) * H, H, cfg_.rms_eps);
            }
            run_attn_batch(l, ly, B, bxn_.data(), bout_.data());
            add_inplace_neon(bx_.data(), bout_.data(), B * H);

            for (int t = 0; t < B; ++t) {
                rms_norm_neon(bx_.data() + static_cast<size_t>(t) * H,
                              reinterpret_cast<const float *>(ly.ffn_norm->data),
                              bxn_.data() + static_cast<size_t>(t) * H, H, cfg_.rms_eps);
            }
            // Async next-layer expert prefetch during small verify batches (overlaps flash I/O with MoE!)
            if (cache_.enabled() && B <= 8 && l + 1 < cfg_.n_layer && l + 1 >= cfg_.n_dense_lead) {
                launch_next_layer_prefetch(l + 1, bxn_.data() + static_cast<size_t>(B - 1) * H);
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

    // KV Cache (FP16: only 2 KV heads x 128 = 512 B/tok/layer = 14 KB/tok across 28 layers!)
    std::vector<std::vector<uint16_t>> k_cache_;
    std::vector<std::vector<uint16_t>> v_cache_;
    std::vector<float> inv_freq_;
    std::vector<float> rope_cos_, rope_sin_;
    int pos_ = 0;

    // Decode scratch (zero malloc during step!)
    std::vector<float> x_, xn_, attn_out_, ffn_out_, last_hidden_, logits_, empty_vec_;
    // DSpark tap capture + speculative rollback state
    bool capture_taps_ = false;
    int n_taps_ = 0;
    int spec_base_pos_ = -1;
    std::vector<int> tap_slot_;
    std::vector<float> last_tap_, batch_taps_;
    std::vector<float> q_buf_, k_buf_, v_buf_, gate_buf_, aout_buf_;
    std::vector<float> dense_g_, dense_u_;
    std::vector<float> router_logits_, router_probs_, pred_logits_, pred_tmp_;
    std::vector<float> prev_fn_, prev_fn_next_;
    bool has_prev_fn_ = false;

    std::vector<BlockQ8_0> x_q8_;
    std::vector<BlockQ8_0> prev_q8_;
    std::vector<BlockQ8_K> x_q8k_;
    std::vector<BlockQ8_0> a_q8_;
    std::vector<BlockQ8_K> a_q8k_;
    std::vector<BlockQ8_0> d_q8_;
    std::vector<BlockQ8_K> d_q8k_;

    // Per-active-expert thread-local buffers (16 routed + 1 shared = 17 slots!)
    std::vector<std::vector<float>> exp_tg_, exp_tu_, exp_tmid_, exp_out_;
    std::vector<std::vector<BlockQ8_0>> exp_mq8_;
    std::vector<std::vector<BlockQ8_K>> exp_mq8k_;

    // Batched prefill scratch (zero malloc across calls)
    int b_cap_ = 0;
    std::vector<float> bx_, bxn_, bout_;
    std::vector<float> bq_, bk_, bv_, bgate_, baout_;
    std::vector<float> bdg_, bdu_;
    std::vector<BlockQ8_0> b_q8_;
    std::vector<BlockQ8_K> b_q8k_;
    std::vector<std::vector<float>> batch_hidden_, batch_logits_;

    // Lazy pread() token_embd cache
    bool embd_lazy_enabled_ = false;
    size_t embd_row_bytes_ = 0;
    uint32_t embd_cache_mask_ = 0;
    struct EmbdCacheEntry { int32_t tok_id = -1; std::vector<uint8_t> raw; };
    std::vector<EmbdCacheEntry> embd_cache_;
    std::vector<uint8_t> embd_raw_tmp_;

    // Explicit Fixed-Budget LRU Expert Cache + Official OpenBMB Prefetch Predictor
    MiniCpm5ExpertSlabCache cache_;
    MiniCpm5PrefetchPredictor predictor_;

    // Optional --codec multi-script lm_head slicing
    uint32_t codec_mask_ = BpeTokenizer::kScriptFull;
    bool codec_active_ = false;
    std::vector<int32_t> codec_ids_;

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
                ly.ffn_gate_shexp = gguf_.find(p + "ffn_gate_shexp.weight");
                ly.ffn_up_shexp   = gguf_.find(p + "ffn_up_shexp.weight");
                ly.ffn_down_shexp = gguf_.find(p + "ffn_down_shexp.weight");
                ly.pred_w         = gguf_.find(p + "ffn_gate_inp_pred.weight");
                ly.pred_prev_w    = gguf_.find(p + "ffn_gate_inp_pred_prev.weight");
            }
        }
    }

    void init_state() {
        const int H = cfg_.n_embd;
        const int q_dim = cfg_.n_head * cfg_.head_dim;
        const int kv_dim = cfg_.n_head_kv * cfg_.head_dim;
        const int MI = cfg_.n_ff_exp;
        const int K_slots = cfg_.n_expert_used + 1; // 16 routed + 1 shared

        k_cache_.assign(static_cast<size_t>(cfg_.n_layer), std::vector<uint16_t>(static_cast<size_t>(cfg_.max_ctx) * kv_dim, 0));
        v_cache_.assign(static_cast<size_t>(cfg_.n_layer), std::vector<uint16_t>(static_cast<size_t>(cfg_.max_ctx) * kv_dim, 0));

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
        prev_q8_.resize(H / 32 + 2);
        x_q8k_.resize(H / 256 + 2);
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
        if (opts_.expert_cache_mib <= 0 || gguf_.fd() < 0) return;
        // Evict ALL 7.67 GiB of routed expert tensors from OS page cache so VmRSS stays strictly bounded!
        for (int l = cfg_.n_dense_lead; l < cfg_.n_layer; ++l) {
            evict_tensor_pages(gguf_, layers_[l].ffn_gate_exps);
            evict_tensor_pages(gguf_, layers_[l].ffn_up_exps);
            evict_tensor_pages(gguf_, layers_[l].ffn_down_exps);
        }
        cache_.init(gguf_, cfg_.n_layer, cfg_.n_dense_lead, cfg_.n_expert,
                    layers_, opts_.expert_cache_mib, opts_.io_threads);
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
#endif
        for (; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
        i = 0;
#if defined(__aarch64__)
        const float32x4_t vi = vdupq_n_f32(inv);
        for (; i + 3 < n; i += 4) {
            vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vi), vld1q_f32(w + i)));
        }
#endif
        for (; i < n; ++i) out[i] = x[i] * inv * w[i];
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

    static inline void silu_mul_vec(float * __restrict dst, const float * __restrict g, const float * __restrict u, int n) {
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

    // Predict top-K experts for layer `tgt_l` and launch async flash pread() RIGHT NOW!
    // Uses Q8_0 4-row NEON SDOT quantized OpenBMB predictor (18 MiB RAM, <0.8 ms/token on mobile!)
    void launch_next_layer_prefetch(int tgt_l, const float * cur_fn) {
        const int H = cfg_.n_embd;
        const int E = cfg_.n_expert;
        const auto & tly = layers_[tgt_l];
        const BlockQ8_0 * wp = predictor_.w_cur_q8(tgt_l);
        const BlockQ8_0 * wprev = has_prev_fn_ ? predictor_.w_prev_q8(tgt_l) : nullptr;
        const float * pfn = prev_fn_.data() + static_cast<size_t>(tgt_l) * H;

        if (wp) {
            const size_t row_bytes = static_cast<size_t>(H / 32) * sizeof(BlockQ8_0);
            quantize_q8_0(cur_fn, x_q8_.data(), H);
            if (wprev) quantize_q8_0(pfn, prev_q8_.data(), H);
            const BlockQ8_0 * cur_q8_p = x_q8_.data();
            const BlockQ8_0 * prv_q8_p = prev_q8_.data();
            pool_.parallel_steal(E, 8, [&](int e0, int e1) {
                matvec_rows(TensorType::Q8_0, reinterpret_cast<const uint8_t *>(wp), row_bytes, H,
                            e0, e1, nullptr, cur_q8_p, nullptr, pred_logits_.data());
                if (wprev) {
                    matvec_rows(TensorType::Q8_0, reinterpret_cast<const uint8_t *>(wprev), row_bytes, H,
                                e0, e1, nullptr, prv_q8_p, nullptr, pred_tmp_.data());
                    for (int e = e0; e < e1; ++e) pred_logits_[e] += pred_tmp_[e];
                }
            });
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

    // Fused Single-Barrier Q + K + V + AttnGate -> RoPE NEOX -> GQA 32:2 -> Gate -> Wo
    void run_attn_step(int l, const MiniCpm5Layer & ly, const float * xn, float * out) {
        const int H = cfg_.n_embd;
        const int NH = cfg_.n_head;
        const int NKV = cfg_.n_head_kv;
        const int HD = cfg_.head_dim;
        const int q_dim = NH * HD;
        const int kv_dim = NKV * HD;

        const bool use_q8k = needs_q8k(ly.wq->type) || needs_q8k(ly.wk->type) || needs_q8k(ly.wv->type) || needs_q8k(ly.wgate->type);
        if (use_q8k) quantize_q8_K(xn, x_q8k_.data(), H);
        if (!use_q8k || ly.wq->type == TensorType::Q8_0 || ly.wq->type == TensorType::Q4_0) quantize_q8_0(xn, x_q8_.data(), H);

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

        // 2) RoPE NEOX (precomputed cos/sin + NEON 4-wide!) + write K, V into FP16 cache
        apply_rope_neox_cs(q_buf_.data(), NH, rope_cos_.data(), rope_sin_.data());
        apply_rope_neox_cs(k_buf_.data(), NKV, rope_cos_.data(), rope_sin_.data());

        uint16_t * kc = k_cache_[l].data();
        uint16_t * vc = v_cache_[l].data();
        uint16_t * k_dst = kc + static_cast<size_t>(pos_) * kv_dim;
        uint16_t * v_dst = vc + static_cast<size_t>(pos_) * kv_dim;
        for (int i = 0; i < kv_dim; ++i) {
            k_dst[i] = fp32_to_fp16(k_buf_[i]);
            v_dst[i] = fp32_to_fp16(v_buf_[i]);
        }

        // 3) GQA 32:2 Attention + Fused Attention Output Gating (attn_out * sigmoid(gate))
        const int seq_len = pos_ + 1;
        const int gqa_ratio = NH / NKV;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
        pool_.parallel_steal(NH, 2, [&](int h0, int h1) {
            for (int h = h0; h < h1; ++h) {
                const int kvh = h / gqa_ratio;
                const float * qh = q_buf_.data() + static_cast<size_t>(h) * HD;
                float * oh = aout_buf_.data() + static_cast<size_t>(h) * HD;
                const float * gh = gate_buf_.data() + static_cast<size_t>(h) * HD;

                // Online softmax (O(1) stack memory, 0 heap allocs!)
                float m_val = -1e30f;
                float l_val = 0.0f;
                std::memset(oh, 0, static_cast<size_t>(HD) * sizeof(float));

                for (int t = 0; t < seq_len; ++t) {
                    const uint16_t * kt = kc + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD;
                    const uint16_t * vt = vc + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * HD;
                    float dot = 0.0f;
                    int d = 0;
#if defined(__aarch64__)
                    float32x4_t vdot = vdupq_n_f32(0.0f);
                    for (; d + 3 < HD; d += 4) {
                        const float32x4_t kf = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(kt + d)));
                        vdot = vfmaq_f32(vdot, vld1q_f32(qh + d), kf);
                    }
                    dot = vaddvq_f32(vdot);
#endif
                    for (; d < HD; ++d) dot += qh[d] * fp16_to_fp32(kt[d]);
                    const float sc = dot * scale;
                    const float m_new = std::max(m_val, sc);
                    const float alpha = (t == 0) ? 0.0f : std::exp(m_val - m_new);
                    const float beta  = std::exp(sc - m_new);
                    l_val = l_val * alpha + beta;
                    m_val = m_new;
                    int j = 0;
#if defined(__aarch64__)
                    const float32x4_t va = vdupq_n_f32(alpha);
                    const float32x4_t vb = vdupq_n_f32(beta);
                    for (; j + 3 < HD; j += 4) {
                        const float32x4_t vf = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(vt + j)));
                        vst1q_f32(oh + j, vfmaq_f32(vmulq_f32(vld1q_f32(oh + j), va), vf, vb));
                    }
#endif
                    for (; j < HD; ++j) oh[j] = oh[j] * alpha + fp16_to_fp32(vt[j]) * beta;
                }
                const float inv_l = 1.0f / std::max(l_val, 1e-12f);
                int j = 0;
#if defined(__aarch64__)
                const float32x4_t vi = vdupq_n_f32(inv_l);
                for (; j + 3 < HD; j += 4) {
                    vst1q_f32(oh + j, vmulq_f32(vmulq_f32(vld1q_f32(oh + j), vi), neon_sigmoid_f32x4(vld1q_f32(gh + j))));
                }
#endif
                for (; j < HD; ++j) oh[j] = (oh[j] * inv_l) * sigmoid_f(gh[j]);
            }
        });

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
        if (needs_q8k(ly.ffn_gate->type) || needs_q8k(ly.ffn_up->type)) quantize_q8_K(fn, x_q8k_.data(), H);
        else quantize_q8_0(fn, x_q8_.data(), H);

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

    // Fused Single-Barrier 16-Expert MoE + Shared Expert with Overlap Scheduling (Hot first -> Cold last!)
    void run_moe_step(int l, const MiniCpm5Layer & ly, const float * fn, float * out) {
        const int H = cfg_.n_embd;
        const int MI = cfg_.n_ff_exp;
        const int SI = cfg_.n_ff_shexp;
        const int E = cfg_.n_expert;
        const int K = cfg_.n_expert_used;

        // 1) Exact F32 Router + Sigmoid + DeepSeek-V3 bias + unbiased top-16 + norm + 3.66 scale!
        matvec_rows(ly.ffn_gate_inp->type, ly.ffn_gate_inp->data, ly.ffn_gate_inp->row_bytes(), H,
                    0, E, fn, nullptr, nullptr, router_logits_.data());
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
        if (cfg_.expert_weights_norm) {
            const float denom = std::max(wsum, 6.103515625e-5f);
            const float inv = cfg_.expert_weights_scale / denom;
            for (int k = 0; k < K; ++k) top_w[k] *= inv;
        } else {
            for (int k = 0; k < K; ++k) top_w[k] *= cfg_.expert_weights_scale;
        }

        // 2) Quantize `fn` ONCE for ALL 16 routed experts + 1 shared expert!
        const bool gu_q8k = needs_q8k(ly.ffn_gate_exps->type) || needs_q8k(ly.ffn_up_exps->type) ||
                            (ly.ffn_gate_shexp && needs_q8k(ly.ffn_gate_shexp->type));
        if (gu_q8k) quantize_q8_K(fn, x_q8k_.data(), H);
        if (!gu_q8k || ly.ffn_gate_exps->type == TensorType::Q8_0 || ly.ffn_gate_exps->type == TensorType::Q4_0) {
            quantize_q8_0(fn, x_q8_.data(), H);
        }

        // 3) Acquire LRU slots (and build hot-first work order so CPU runs hot+shared while async I/O finishes cold misses!)
        const bool has_sh = (ly.ffn_gate_shexp && ly.ffn_up_shexp && ly.ffn_down_shexp);
        struct WorkItem {
            int kind;    // 0=shared, 1=routed
            int k_idx;   // 0..K-1 for routed, K for shared
            int eid;
            int slot;    // >=0 if cache enabled
            bool ready;
        };
        WorkItem work[34];
        int n_work = 0;
        if (has_sh) {
            work[n_work++] = {0, K, -1, -1, true};
        }
        WorkItem cold_tmp[32];
        int n_cold = 0;
        int pinned_slots[32];
        int n_pinned = 0;
        if (cache_.enabled()) {
            for (int k = 0; k < K; ++k) {
                auto [sl, rdy] = cache_.acquire_pin(l, top_e[k]);
                pinned_slots[n_pinned++] = sl;
                if (rdy) work[n_work++] = {1, k, top_e[k], sl, true};
                else     cold_tmp[n_cold++] = {1, k, top_e[k], sl, false};
            }
            for (int c = 0; c < n_cold; ++c) work[n_work++] = cold_tmp[c];
        } else {
            for (int k = 0; k < K; ++k) work[n_work++] = {1, k, top_e[k], -1, true};
        }

        const size_t g_slice = ly.ffn_gate_exps->slice_bytes();
        const size_t u_slice = ly.ffn_up_exps->slice_bytes();
        const size_t d_slice = ly.ffn_down_exps->slice_bytes();
        const size_t g_rs = ly.ffn_gate_exps->row_bytes();
        const size_t u_rs = ly.ffn_up_exps->row_bytes();
        const size_t d_rs = ly.ffn_down_exps->row_bytes();

        // 4) FUSED SINGLE-BARRIER EXECUTION across all 17 work items (hot + shared first, cold last!)
        pool_.parallel_steal(n_work, 1, [&](int w0, int w1) {
            for (int wi = w0; wi < w1; ++wi) {
                const auto & item = work[wi];
                const int slot_buf = item.k_idx;
                auto & tg   = exp_tg_[slot_buf];
                auto & tu   = exp_tu_[slot_buf];
                auto & tmid = exp_tmid_[slot_buf];
                auto & mq8  = exp_mq8_[slot_buf];
                auto & mq8k = exp_mq8k_[slot_buf];
                float * ydst = exp_out_[slot_buf].data();

                if (item.kind == 0) {
                    matvec_rows(ly.ffn_gate_shexp->type, ly.ffn_gate_shexp->data, ly.ffn_gate_shexp->row_bytes(), H,
                                0, SI, fn, x_q8_.data(), x_q8k_.data(), tg.data());
                    matvec_rows(ly.ffn_up_shexp->type,   ly.ffn_up_shexp->data,   ly.ffn_up_shexp->row_bytes(), H,
                                0, SI, fn, x_q8_.data(), x_q8k_.data(), tu.data());
                    silu_mul_vec(tmid.data(), tg.data(), tu.data(), SI);
                    if (needs_q8k(ly.ffn_down_shexp->type)) quantize_q8_K(tmid.data(), mq8k.data(), SI);
                    else quantize_q8_0(tmid.data(), mq8.data(), SI);
                    matvec_rows(ly.ffn_down_shexp->type, ly.ffn_down_shexp->data, ly.ffn_down_shexp->row_bytes(), SI,
                                0, H, tmid.data(), mq8.data(), mq8k.data(), ydst);
                } else {
                    const uint8_t * gp = nullptr;
                    const uint8_t * up = nullptr;
                    const uint8_t * dp = nullptr;
                    if (item.slot >= 0) {
                        if (!item.ready) cache_.wait_ready(item.slot);
                        gp = cache_.slot_gate(item.slot);
                        up = cache_.slot_up(item.slot);
                        dp = cache_.slot_down(item.slot);
                    } else {
                        gp = ly.ffn_gate_exps->data + static_cast<size_t>(item.eid) * g_slice;
                        up = ly.ffn_up_exps->data   + static_cast<size_t>(item.eid) * u_slice;
                        dp = ly.ffn_down_exps->data + static_cast<size_t>(item.eid) * d_slice;
                    }
                    matvec_rows(ly.ffn_gate_exps->type, gp, g_rs, H, 0, MI, fn, x_q8_.data(), x_q8k_.data(), tg.data());
                    matvec_rows(ly.ffn_up_exps->type,   up, u_rs, H, 0, MI, fn, x_q8_.data(), x_q8k_.data(), tu.data());
                    silu_mul_vec(tmid.data(), tg.data(), tu.data(), MI);
                    if (needs_q8k(ly.ffn_down_exps->type)) quantize_q8_K(tmid.data(), mq8k.data(), MI);
                    else quantize_q8_0(tmid.data(), mq8.data(), MI);
                    matvec_rows(ly.ffn_down_exps->type, dp, d_rs, MI, 0, H, tmid.data(), mq8.data(), mq8k.data(), ydst);
                }
            }
        });

        cache_.release_pin_batch(pinned_slots, n_pinned);

        // 5) Exact deterministic accumulation (shared + weighted sum of 16 routed experts)
        if (has_sh) {
            std::memcpy(out, exp_out_[K].data(), static_cast<size_t>(H) * sizeof(float));
        } else {
            std::memset(out, 0, static_cast<size_t>(H) * sizeof(float));
        }
        for (int k = 0; k < K; ++k) {
            const float wk = top_w[k];
            const float * y = exp_out_[k].data();
            int i = 0;
#if defined(__aarch64__)
            const float32x4_t vw = vdupq_n_f32(wk);
            for (; i + 3 < H; i += 4) vst1q_f32(out + i, vfmaq_f32(vld1q_f32(out + i), vld1q_f32(y + i), vw));
#endif
            for (; i < H; ++i) out[i] += y[i] * wk;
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
            if (uq8k) quantize_q8_K(xf_p[i], b_q8k_.data() + static_cast<size_t>(i) * s8k, in_dim);
            else      quantize_q8_0(xf_p[i], b_q8_.data()  + static_cast<size_t>(i) * s8,  in_dim);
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

        // Quantize all B tokens ONCE, run Q + K + V + Gate batched (SMMLA Q4_K/Q6_K!)
        const size_t s8  = static_cast<size_t>(H / 32 + 2);
        const size_t s8k = static_cast<size_t>(H / 256 + 2);
        std::vector<const float *> xf_p(B);
        std::vector<const BlockQ8_0 *> q8_p(B);
        std::vector<const BlockQ8_K *> q8k_p(B);
        std::vector<float *> qp(B), kp(B), vp(B), gp(B);
        for (int i = 0; i < B; ++i) {
            xf_p[i] = xn_b + static_cast<size_t>(i) * H;
            quantize_q8_K(xf_p[i], b_q8k_.data() + static_cast<size_t>(i) * s8k, H);
            quantize_q8_0(xf_p[i], b_q8_.data()  + static_cast<size_t>(i) * s8,  H);
            q8_p[i]  = b_q8_.data()  + static_cast<size_t>(i) * s8;
            q8k_p[i] = b_q8k_.data() + static_cast<size_t>(i) * s8k;
            qp[i] = bq_.data()    + static_cast<size_t>(i) * q_dim;
            kp[i] = bk_.data()    + static_cast<size_t>(i) * kv_dim;
            vp[i] = bv_.data()    + static_cast<size_t>(i) * kv_dim;
            gp[i] = bgate_.data() + static_cast<size_t>(i) * q_dim;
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

        uint16_t * kc = k_cache_[l].data();
        uint16_t * vc = v_cache_[l].data();
        for (int t = 0; t < B; ++t) {
            const int p = pos_ + t;
            apply_rope_neox(qp[t], NH, p);
            apply_rope_neox(kp[t], NKV, p);
            uint16_t * kd = kc + static_cast<size_t>(p) * kv_dim;
            uint16_t * vd = vc + static_cast<size_t>(p) * kv_dim;
            for (int i = 0; i < kv_dim; ++i) { kd[i] = fp32_to_fp16(kp[t][i]); vd[i] = fp32_to_fp16(vp[t][i]); }
        }

        const int gqa_ratio = NH / NKV;
        const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
        pool_.parallel_steal(B * NH, 2, [&](int idx0, int idx1) {
            for (int idx = idx0; idx < idx1; ++idx) {
                const int t_tok = idx / NH;
                const int h = idx % NH;
                const int kvh = h / gqa_ratio;
                const int seq_len = pos_ + t_tok + 1;
                const float * qh = qp[t_tok] + static_cast<size_t>(h) * HD;
                const float * gh = gp[t_tok] + static_cast<size_t>(h) * HD;
                float * oh = baout_.data() + static_cast<size_t>(t_tok) * q_dim + static_cast<size_t>(h) * HD;
                float m_val = -1e30f, l_val = 0.0f;
                std::memset(oh, 0, static_cast<size_t>(HD) * sizeof(float));
                for (int s = 0; s < seq_len; ++s) {
                    const uint16_t * kt = kc + static_cast<size_t>(s) * kv_dim + static_cast<size_t>(kvh) * HD;
                    const uint16_t * vt = vc + static_cast<size_t>(s) * kv_dim + static_cast<size_t>(kvh) * HD;
                    float dot = 0.0f;
                    int d = 0;
#if defined(__aarch64__)
                    float32x4_t vdot = vdupq_n_f32(0.0f);
                    for (; d + 3 < HD; d += 4) vdot = vfmaq_f32(vdot, vld1q_f32(qh + d), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(kt + d))));
                    dot = vaddvq_f32(vdot);
#endif
                    for (; d < HD; ++d) dot += qh[d] * fp16_to_fp32(kt[d]);
                    const float sc = dot * scale;
                    const float m_new = std::max(m_val, sc);
                    const float alpha = (s == 0) ? 0.0f : std::exp(m_val - m_new);
                    const float beta  = std::exp(sc - m_new);
                    l_val = l_val * alpha + beta;
                    m_val = m_new;
                    for (int j = 0; j < HD; ++j) oh[j] = oh[j] * alpha + fp16_to_fp32(vt[j]) * beta;
                }
                const float inv_l = 1.0f / std::max(l_val, 1e-12f);
                for (int j = 0; j < HD; ++j) oh[j] = (oh[j] * inv_l) * sigmoid_f(gh[j]);
            }
        });

        run_proj_batch(*ly.wo, B, baout_.data(), q_dim, out_b, H);
    }

    void run_dense_ffn_batch(const MiniCpm5Layer & ly, int B, const float * fn_b, float * out_b) {
        const int H = cfg_.n_embd;
        const int FF = cfg_.n_ff;
        run_proj_batch(*ly.ffn_gate, B, fn_b, H, bdg_.data(), FF);
        run_proj_batch(*ly.ffn_up,   B, fn_b, H, bdu_.data(), FF);
        for (int i = 0; i < B * FF; ++i) bdg_[i] = silu_f(bdg_[i]) * bdu_[i];
        run_proj_batch(*ly.ffn_down, B, bdg_.data(), FF, out_b, H);
    }

    // Token-Sorted Grouped MoE Prefill (reads each active expert ONCE across all B tokens + SMMLA Q4_K/Q6_K!)
    void run_moe_batch_grouped(int l, const MiniCpm5Layer & ly, int B, const float * fn_b, float * out_b) {
        const int H = cfg_.n_embd;
        const int MI = cfg_.n_ff_exp;
        const int SI = cfg_.n_ff_shexp;
        const int E = cfg_.n_expert;
        const int K = cfg_.n_expert_used;
        std::memset(out_b, 0, static_cast<size_t>(B) * H * sizeof(float));

        // 1) Shared expert batched FIRST (uses b_q8k_/b_q8_ scratch internally -> MUST run BEFORE caching routed inputs!)
        if (ly.ffn_gate_shexp && ly.ffn_up_shexp && ly.ffn_down_shexp) {
            std::vector<float> sg(static_cast<size_t>(B) * SI), su(static_cast<size_t>(B) * SI);
            run_proj_batch(*ly.ffn_gate_shexp, B, fn_b, H, sg.data(), SI);
            run_proj_batch(*ly.ffn_up_shexp,   B, fn_b, H, su.data(), SI);
            silu_mul_vec(sg.data(), sg.data(), su.data(), B * SI);
            run_proj_batch(*ly.ffn_down_shexp, B, sg.data(), SI, out_b, H);
        }

        // 2) Quantize fn_b ONCE for all routed experts into b_q8k_ / b_q8_
        const size_t s8  = static_cast<size_t>(H / 32 + 2);
        const size_t s8k = static_cast<size_t>(H / 256 + 2);
        std::vector<const float *> xf_p(B);
        std::vector<const BlockQ8_0 *> q8_p(B);
        std::vector<const BlockQ8_K *> q8k_p(B);
        for (int t = 0; t < B; ++t) {
            xf_p[t] = fn_b + static_cast<size_t>(t) * H;
            quantize_q8_K(xf_p[t], b_q8k_.data() + static_cast<size_t>(t) * s8k, H);
            quantize_q8_0(xf_p[t], b_q8_.data()  + static_cast<size_t>(t) * s8,  H);
            q8_p[t]  = b_q8_.data()  + static_cast<size_t>(t) * s8;
            q8k_p[t] = b_q8k_.data() + static_cast<size_t>(t) * s8k;
        }

        // 3) Route all B tokens & group by expert ID (record per-(t,k) bucket index for bit-exact top-k accumulation!)
        std::vector<std::vector<std::pair<int, float>>> buckets(static_cast<size_t>(E));
        std::vector<int> tok_eid(static_cast<size_t>(B * K));
        std::vector<int> tok_bkt_pos(static_cast<size_t>(B * K));
        std::vector<float> tok_w(static_cast<size_t>(B * K));
        const float * bias = ly.exp_probs_b ? reinterpret_cast<const float *>(ly.exp_probs_b->data) : nullptr;
        for (int t = 0; t < B; ++t) {
            matvec_rows(ly.ffn_gate_inp->type, ly.ffn_gate_inp->data, ly.ffn_gate_inp->row_bytes(), H,
                        0, E, xf_p[t], nullptr, nullptr, router_logits_.data());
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
            int te[32]; float tw[32]; float ws = 0.0f;
            for (int k = 0; k < K; ++k) {
                int best = 0; float bv = -1e30f;
                for (int e = 0; e < E; ++e) if (router_logits_[e] > bv) { bv = router_logits_[e]; best = e; }
                te[k] = best; tw[k] = router_probs_[best]; ws += tw[k]; router_logits_[best] = -1e30f;
            }
            const float sc = cfg_.expert_weights_norm ? (cfg_.expert_weights_scale / std::max(ws, 6.103515625e-5f)) : cfg_.expert_weights_scale;
            for (int k = 0; k < K; ++k) {
                const int e = te[k];
                tok_eid[t * K + k] = e;
                tok_bkt_pos[t * K + k] = static_cast<int>(buckets[e].size());
                tok_w[t * K + k] = tw[k] * sc;
                buckets[e].emplace_back(t, tw[k] * sc);
            }
        }

        // Collect active experts & process in cache-friendly groups (prevents slab overflow if B is large!)
        std::vector<int> active;
        std::vector<int> eid_to_ai(static_cast<size_t>(E), -1);
        active.reserve(static_cast<size_t>(E));
        for (int e = 0; e < E; ++e) {
            if (!buckets[e].empty()) {
                eid_to_ai[e] = static_cast<int>(active.size());
                active.push_back(e);
            }
        }

        const size_t g_slice = ly.ffn_gate_exps->slice_bytes();
        const size_t u_slice = ly.ffn_up_exps->slice_bytes();
        const size_t d_slice = ly.ffn_down_exps->slice_bytes();
        const size_t g_rs = ly.ffn_gate_exps->row_bytes();
        const size_t u_rs = ly.ffn_up_exps->row_bytes();
        const size_t d_rs = ly.ffn_down_exps->row_bytes();
        const int n_act = static_cast<int>(active.size());
        const int grp_sz = cache_.enabled() ? std::min(n_act, std::max(16, cache_.num_slots() / 2)) : n_act;

        std::vector<std::vector<float>> partial_y(static_cast<size_t>(n_act));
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
                    std::vector<float *> gp_d, up_d, yp_d;
                    std::vector<float> tg, tu, tmid;
                    std::vector<BlockQ8_0> mq8;
                    std::vector<BlockQ8_K> mq8k;
                };
                static thread_local ExpertBatchScratch tls;
                const bool d_q8k = needs_q8k(ly.ffn_down_exps->type);
                const size_t ms8 = static_cast<size_t>(MI / 32 + 2), ms8k = static_cast<size_t>(MI / 256 + 2);
                for (int idx = a0; idx < a1; ++idx) {
                    const int loc = order[idx];
                    const int ai = g0 + loc;
                    const int eid = active[ai];
                    const auto & bkt = buckets[eid];
                    const int nt = static_cast<int>(bkt.size());
                    const uint8_t * gp = nullptr;
                    const uint8_t * up = nullptr;
                    const uint8_t * dp = nullptr;
                    if (slots[loc] >= 0) {
                        cache_.wait_ready(slots[loc]);
                        gp = cache_.slot_gate(slots[loc]);
                        up = cache_.slot_up(slots[loc]);
                        dp = cache_.slot_down(slots[loc]);
                    } else {
                        gp = ly.ffn_gate_exps->data + static_cast<size_t>(eid) * g_slice;
                        up = ly.ffn_up_exps->data   + static_cast<size_t>(eid) * u_slice;
                        dp = ly.ffn_down_exps->data + static_cast<size_t>(eid) * d_slice;
                    }
                    if (static_cast<int>(tls.lx.size()) < nt) {
                        tls.lx.resize(nt); tls.lq8.resize(nt); tls.lq8k.resize(nt);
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
                    partial_y[ai].resize(static_cast<size_t>(nt) * H);
                    for (int i = 0; i < nt; ++i) {
                        const int tok_i = bkt[i].first;
                        tls.lx[i]   = xf_p[tok_i];
                        tls.lq8[i]  = q8_p[tok_i];
                        tls.lq8k[i] = q8k_p[tok_i];
                        tls.gp_d[i] = tls.tg.data() + static_cast<size_t>(i) * MI;
                        tls.up_d[i] = tls.tu.data() + static_cast<size_t>(i) * MI;
                        tls.yp_d[i] = partial_y[ai].data() + static_cast<size_t>(i) * H;
                    }
                    matvec_rows_batch(ly.ffn_gate_exps->type, gp, g_rs, H, 0, MI, tls.lx.data(), tls.lq8.data(), tls.lq8k.data(), nt, tls.gp_d.data());
                    matvec_rows_batch(ly.ffn_up_exps->type,   up, u_rs, H, 0, MI, tls.lx.data(), tls.lq8.data(), tls.lq8k.data(), nt, tls.up_d.data());
                    for (int i = 0; i < nt; ++i) {
                        const float * g_i = tls.gp_d[i];
                        const float * u_i = tls.up_d[i];
                        float * m_i = tls.tmid.data() + static_cast<size_t>(i) * MI;
                        silu_mul_vec(m_i, g_i, u_i, MI);
                        tls.mf_p[i] = m_i;
                        tls.mq8_p[i]  = tls.mq8.data()  + static_cast<size_t>(i) * ms8;
                        tls.mq8k_p[i] = tls.mq8k.data() + static_cast<size_t>(i) * ms8k;
                        if (d_q8k) quantize_q8_K(m_i, tls.mq8k.data() + static_cast<size_t>(i) * ms8k, MI);
                        else       quantize_q8_0(m_i, tls.mq8.data()  + static_cast<size_t>(i) * ms8,  MI);
                    }
                    matvec_rows_batch(ly.ffn_down_exps->type, dp, d_rs, MI, 0, H, tls.mf_p.data(), tls.mq8_p.data(), tls.mq8k_p.data(), nt, tls.yp_d.data());
                }
            });
            if (cache_.enabled()) cache_.release_pin_batch(slots.data(), static_cast<int>(slots.size()));
        }

        // Accumulate into out_b in EXACT top-k order per token -> 100% bit-exact parity with run_moe_step!
        for (int t = 0; t < B; ++t) {
            float * dst = out_b + static_cast<size_t>(t) * H;
            for (int k = 0; k < K; ++k) {
                const int ai = eid_to_ai[tok_eid[t * K + k]];
                const int bp = tok_bkt_pos[t * K + k];
                const float w = tok_w[t * K + k];
                const float * src = partial_y[ai].data() + static_cast<size_t>(bp) * static_cast<size_t>(H);
                int j = 0;
#if defined(__aarch64__)
                const float32x4_t vw = vdupq_n_f32(w);
                for (; j + 3 < H; j += 4) vst1q_f32(dst + j, vfmaq_f32(vld1q_f32(dst + j), vld1q_f32(src + j), vw));
#endif
                for (; j < H; ++j) dst[j] += src[j] * w;
            }
        }
    }

    void compute_lm_head_batch(const float * const * h_ptrs, int B, float * const * out_ptrs) {
        if (B <= 0) return;
        if (B == 1 || codec_active_) {
            for (int i = 0; i < B; ++i) compute_lm_head(h_ptrs[i], out_ptrs[i]);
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

        if (codec_active_) {
            std::fill(out, out + V, -1e9f);
            const int n_kept = static_cast<int>(codec_ids_.size());
            pool_.parallel_steal(n_kept, 256, [&](int c0, int c1) {
                for (int i = c0; i < c1; ++i) {
                    const int r = codec_ids_[i];
                    float tmp;
                    matvec_rows(lm_head_->type, lm_head_->data + static_cast<size_t>(r) * rs, rs, H,
                                0, 1, h, x_q8_.data(), x_q8k_.data(), &tmp);
                    out[r] = tmp;
                }
            });
            return;
        }
        pool_.parallel_steal(V, 512, [&](int r0, int r1) {
            matvec_rows(lm_head_->type, lm_head_->data, rs, H, r0, r1, h, x_q8_.data(), x_q8k_.data(), out);
        });
    }
};

} // namespace qc
