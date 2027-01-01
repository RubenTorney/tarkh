// SPDX-License-Identifier: Apache-2.0
// Standalone 0-ULP bit-exact unit test suite for qc::MFlashKvStore (TARKH-MFlashKV-Edge).

#include "mflash_kv.hpp"
#include "tarkh_binkv.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

uint64_t splitmix64(uint64_t & x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void gen_kv_vec(int layer, int tok, int hk, int dh, uint64_t salt, float * k_out, float * v_out) {
    uint64_t s = static_cast<uint64_t>(layer + 1) * 0x100000001b3ULL ^
                 static_cast<uint64_t>(tok + 1) * 0x9e3779b97f4a7c15ULL ^
                 static_cast<uint64_t>(hk + 1) * 0xbf58476d1ce4e5b9ULL ^
                 salt;
    for (int d = 0; d < dh; ++d) {
        const uint64_t r = splitmix64(s);
        const float kf = (static_cast<float>(static_cast<int32_t>(r & 0xFFFFu) - 32768) / 32768.0f) * 1.5f;
        const float vf = (static_cast<float>(static_cast<int32_t>((r >> 16) & 0xFFFFu) - 32768) / 32768.0f) * 0.75f;
        k_out[d] = kf;
        v_out[d] = vf;
    }
}

int count_dir_entries(const std::string & dir) {
    DIR * dp = ::opendir(dir.c_str());
    if (!dp) return -1;
    int cnt = 0;
    while (struct dirent * ent = ::readdir(dp)) {
        if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0) continue;
        ++cnt;
    }
    ::closedir(dp);
    return cnt;
}

void require(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void test_geometry_and_zero_io_hot_path() {
    std::printf("[test 1] Geometry, 4K alignment & zero-I/O hot path (ctx <= 8K)...\n");

    const size_t stride_k8v4 = qc::MFlashKvStore::compute_block_stride_bytes(2, 256, true);
    const size_t stride_q8   = qc::MFlashKvStore::compute_block_stride_bytes(2, 256, false);
    require(stride_k8v4 == 16384u, "Qwen4 K8V4 16-tok block stride must be 16,384 B (4 x 4 KiB)");
    require(stride_q8   == 20480u, "Qwen4 Q8_0 16-tok block stride must be 20,480 B (5 x 4 KiB)");
    require((stride_k8v4 % 4096u) == 0u && (stride_q8 % 4096u) == 0u, "block stride must be 4 KiB aligned");

    qc::MFlashKvStore st;
    st.init(/*n_layer=*/2, /*max_ctx=*/32768, /*n_head_kv=*/2, /*head_dim=*/256,
            /*k8v4=*/true, /*hot_blocks=*/512);
    require(st.hot_blocks() == 512, "hot_blocks must be 512");
    require(st.sink_blocks() == 4 && st.recent_blocks() == 32, "default sink=4 recent=32");
    require(!st.spill_file_open(), "spill_fd must stay lazy-unopened before eviction");

    constexpr int kN = 8192;
    constexpr int kDh = 256;
    constexpr int kNb = kDh / 32;
    std::vector<float> kf(kDh), vf(kDh);
    std::vector<qc::BlockQ8_0> ref_k(static_cast<size_t>(2) * kN * 2 * kNb);
    std::vector<qc::BlockQ4_0> ref_v4(static_cast<size_t>(2) * kN * 2 * kNb);

    for (int l = 0; l < 2; ++l) {
        for (int t = 0; t < kN; ++t) {
            const int32_t slot = st.prepare_write_token(l, t);
            for (int hk = 0; hk < 2; ++hk) {
                gen_kv_vec(l, t, hk, kDh, 0x1111ULL, kf.data(), vf.data());
                st.write_kv_in_slot(l, slot, t, hk, kf.data(), vf.data());
                const size_t idx = ((static_cast<size_t>(l) * kN + static_cast<size_t>(t)) * 2u + static_cast<size_t>(hk)) * kNb;
                qc::quantize_q8_0(kf.data(), ref_k.data() + idx, kDh);
                qc::quantize_q4_0(vf.data(), ref_v4.data() + idx, kDh);
            }
        }
    }

    require(!st.spill_file_open(), "8,192 tokens <= 512 blocks must NEVER open spill file!");
    require(st.stats().pwrite_bytes == 0 && st.stats().pread_bytes == 0, "0 disk I/O for ctx <= 8K");

    for (int l = 0; l < 2; ++l) {
        st.prefetch_block_range(l, 0, kN / 16, nullptr);
        for (int t = 0; t < kN; ++t) {
            for (int hk = 0; hk < 2; ++hk) {
                const size_t idx = ((static_cast<size_t>(l) * kN + static_cast<size_t>(t)) * 2u + static_cast<size_t>(hk)) * kNb;
                require(std::memcmp(st.k_ptr_resident(l, t, hk), ref_k.data() + idx, kNb * sizeof(qc::BlockQ8_0)) == 0,
                        "hot-path K mismatch");
                require(std::memcmp(st.v4_ptr_resident(l, t, hk), ref_v4.data() + idx, kNb * sizeof(qc::BlockQ4_0)) == 0,
                        "hot-path V4 mismatch");
            }
        }
    }
    require(!st.spill_file_open() && st.stats().misses == 0, "0 misses & 0 spill fd on hot-path read");
    std::printf("  PASS (stride=%zu B, 0 syscalls, 0-ULP exact across %d tokens)\n", stride_k8v4, kN);
}

void test_heavy_eviction_and_roundtrip(bool k8v4, qc::ThreadPool & pool) {
    constexpr int kLayers = 3;
    constexpr int kN      = 20007; // non-multiple of 16 -> tests partial tail block too!
    constexpr int kMaxCtx = 32768;
    constexpr int kHkv    = 2;
    constexpr int kDh     = 256;
    constexpr int kNb     = kDh / 32;
    constexpr int kHotBlk = 64;    // 1,024 tokens hot out of 20,007 -> ~95% spilled to disk!

    std::printf("[test 2/%s] Heavy eviction 0..%d tokens (hot_blocks=%d -> 95%% disk spill)...\n",
                k8v4 ? "K8V4" : "Q8_0", kN, kHotBlk);

    const std::string spill_dir = qc::qc_temp_dir() + "/test_mflash_spill_" + std::to_string(::getpid()) + (k8v4 ? "_k8v4" : "_q8");
    ::mkdir(spill_dir.c_str(), 0700);

    {
    qc::MFlashKvStore st;
    st.init(kLayers, kMaxCtx, kHkv, kDh, k8v4, kHotBlk, spill_dir);

    std::vector<float> kf(kDh), vf(kDh);
    std::vector<qc::BlockQ8_0> ref_k(static_cast<size_t>(kLayers) * kN * kHkv * kNb);
    std::vector<qc::BlockQ4_0> ref_v4(k8v4 ? (static_cast<size_t>(kLayers) * kN * kHkv * kNb) : 0u);
    std::vector<qc::BlockQ8_0> ref_v8(!k8v4 ? (static_cast<size_t>(kLayers) * kN * kHkv * kNb) : 0u);

    auto ref_off = [&](int l, int t, int hk) -> size_t {
        return ((static_cast<size_t>(l) * kN + static_cast<size_t>(t)) * kHkv + static_cast<size_t>(hk)) * kNb;
    };

    for (int l = 0; l < kLayers; ++l) {
        for (int t = 0; t < kN; ++t) {
            const int32_t slot = st.prepare_write_token(l, t);
            for (int hk = 0; hk < kHkv; ++hk) {
                gen_kv_vec(l, t, hk, kDh, k8v4 ? 0x2222ULL : 0x3333ULL, kf.data(), vf.data());
                st.write_kv_in_slot(l, slot, t, hk, kf.data(), vf.data());
                const size_t idx = ref_off(l, t, hk);
                qc::quantize_q8_0(kf.data(), ref_k.data() + idx, kDh);
                if (k8v4) qc::quantize_q4_0(vf.data(), ref_v4.data() + idx, kDh);
                else      qc::quantize_q8_0(vf.data(), ref_v8.data() + idx, kDh);
            }
        }
    }

    require(st.spill_file_open(), "spill_fd must be open after heavy eviction");
#if !defined(_WIN32)
    // On POSIX, unlink() removes the directory entry immediately while spill_fd_ stays open.
    // On Windows NTFS, FILE_FLAG_DELETE_ON_CLOSE removes the entry when the handle closes
    // (verified right after st.cleanup() below).
    require(count_dir_entries(spill_dir) == 0, "unlinked spill file must leave ZERO visible files in spill_dir!");
#endif
    require(st.stats().evicts_written > 3000, "expected heavy dirty evictions across 3 layers");

    // Verify pin protection: sink blocks [0..sink_blocks) and recent blocks must still be resident!
    const int last_blk = (kN - 1) >> 4;
    for (int l = 0; l < kLayers; ++l) {
        for (int b = 0; b < st.sink_blocks(); ++b) {
            require(st.is_block_resident(l, b), "sink block was prematurely evicted!");
        }
        for (int b = last_blk - st.recent_blocks() + 1; b <= last_blk; ++b) {
            require(st.is_block_resident(l, b), "recent frontier block was prematurely evicted!");
        }
    }

    // Random sparse Top-K parallel prefetch stress test (50 rounds)
    uint64_t rng = 0xDEADBEEFCAFEBABEULL ^ (k8v4 ? 1ULL : 2ULL);
    const int n_blks = (kN + 15) >> 4;
    std::vector<int> req_blks;
    for (int rd = 0; rd < 50; ++rd) {
        const int l = rd % kLayers;
        req_blks.clear();
        // Mix sink + random historical cold + recent + duplicates!
        req_blks.push_back(0);
        req_blks.push_back(1);
        req_blks.push_back(last_blk);
        for (int i = 0; i < 40; ++i) {
            req_blks.push_back(static_cast<int>(splitmix64(rng) % static_cast<uint64_t>(n_blks)));
        }
        st.prefetch_blocks(l, req_blks.data(), static_cast<int>(req_blks.size()), &pool);
        for (int b : req_blks) {
            require(st.is_block_resident(l, b), "prefetched block must be resident!");
            const int t0 = b << 4;
            const int t1 = std::min(kN, t0 + 16);
            for (int t = t0; t < t1; ++t) {
                for (int hk = 0; hk < kHkv; ++hk) {
                    const size_t idx = ref_off(l, t, hk);
                    require(std::memcmp(st.k_ptr_resident(l, t, hk), ref_k.data() + idx, kNb * sizeof(qc::BlockQ8_0)) == 0,
                            "sparse prefetch K bit-exact mismatch");
                    if (k8v4) {
                        require(std::memcmp(st.v4_ptr_resident(l, t, hk), ref_v4.data() + idx, kNb * sizeof(qc::BlockQ4_0)) == 0,
                                "sparse prefetch V4 bit-exact mismatch");
                    } else {
                        require(std::memcmp(st.v8_ptr_resident(l, t, hk), ref_v8.data() + idx, kNb * sizeof(qc::BlockQ8_0)) == 0,
                                "sparse prefetch V8 bit-exact mismatch");
                    }
                }
            }
        }
    }

    // Out-of-order overwrite on a cold evicted block (at off=0 and off=7) + copy_slot cold->hot
    {
        const int l = 1;
        const int cold_t0 = 400 * 16 + 0;  // off == 0
        const int cold_t7 = 400 * 16 + 7;  // off == 7
        for (int ct : {cold_t0, cold_t7}) {
            const int32_t s = st.prepare_write_token(l, ct);
            for (int hk = 0; hk < kHkv; ++hk) {
                gen_kv_vec(l, ct, hk, kDh, 0x9999ULL, kf.data(), vf.data());
                st.write_kv_in_slot(l, s, ct, hk, kf.data(), vf.data());
                const size_t idx = ref_off(l, ct, hk);
                qc::quantize_q8_0(kf.data(), ref_k.data() + idx, kDh);
                if (k8v4) qc::quantize_q4_0(vf.data(), ref_v4.data() + idx, kDh);
                else      qc::quantize_q8_0(vf.data(), ref_v8.data() + idx, kDh);
            }
        }
        // copy_slot from cold block 250 -> hot block last_blk
        const int src_p = 250 * 16 + 5;
        const int dst_p = kN - 2;
        st.copy_slot(l, dst_p, src_p);
        for (int hk = 0; hk < kHkv; ++hk) {
            std::memcpy(ref_k.data() + ref_off(l, dst_p, hk), ref_k.data() + ref_off(l, src_p, hk), kNb * sizeof(qc::BlockQ8_0));
            if (k8v4) std::memcpy(ref_v4.data() + ref_off(l, dst_p, hk), ref_v4.data() + ref_off(l, src_p, hk), kNb * sizeof(qc::BlockQ4_0));
            else      std::memcpy(ref_v8.data() + ref_off(l, dst_p, hk), ref_v8.data() + ref_off(l, src_p, hk), kNb * sizeof(qc::BlockQ8_0));
        }
    }

    // Exhaustive BIT-EXACT check of EVERY single token (0..kN-1) across ALL layers & heads!
    for (int l = 0; l < kLayers; ++l) {
        for (int b0 = 0; b0 < n_blks; b0 += kHotBlk) {
            const int b1 = std::min(n_blks, b0 + kHotBlk);
            st.prefetch_block_range(l, b0, b1, &pool);
            const int t0 = b0 << 4;
            const int t1 = std::min(kN, b1 << 4);
            for (int t = t0; t < t1; ++t) {
                for (int hk = 0; hk < kHkv; ++hk) {
                    const size_t idx = ref_off(l, t, hk);
                    require(std::memcmp(st.k_ptr_resident(l, t, hk), ref_k.data() + idx, kNb * sizeof(qc::BlockQ8_0)) == 0,
                            "exhaustive scan K bit-exact mismatch");
                    if (k8v4) {
                        require(std::memcmp(st.v4_ptr_resident(l, t, hk), ref_v4.data() + idx, kNb * sizeof(qc::BlockQ4_0)) == 0,
                                "exhaustive scan V4 bit-exact mismatch");
                    } else {
                        require(std::memcmp(st.v8_ptr_resident(l, t, hk), ref_v8.data() + idx, kNb * sizeof(qc::BlockQ8_0)) == 0,
                                "exhaustive scan V8 bit-exact mismatch");
                    }
                }
            }
        }
    }

    // Test bit-exact .kvcache token-major save/restore interoperability!
    const std::string snap_path = qc::qc_temp_dir() + "/test_mflash_snap_" + std::to_string(::getpid()) + ".bin";
    {
        FILE * fp = std::fopen(snap_path.c_str(), "wb");
        require(fp != nullptr, "open snap for write");
        const uint64_t magic_pre = 0x123456789ABCDEF0ULL;
        const uint64_t magic_post = 0xFEDCBA9876543210ULL;
        require(std::fwrite(&magic_pre, sizeof(magic_pre), 1, fp) == 1, "write pre-magic");
        require(st.save_active_token_major(fp, kN), "save_active_token_major failed");
        require(std::fwrite(&magic_post, sizeof(magic_post), 1, fp) == 1, "write post-magic");
        std::fclose(fp);
    }

    // Verify saved token-major bytes match flat RAM reference byte-for-byte!
    {
        FILE * fp = std::fopen(snap_path.c_str(), "rb");
        require(fp != nullptr, "open snap for verify");
        uint64_t magic_pre = 0, magic_post = 0;
        require(std::fread(&magic_pre, sizeof(magic_pre), 1, fp) == 1 && magic_pre == 0x123456789ABCDEF0ULL, "pre-magic");
        const size_t layer_blks = static_cast<size_t>(kN) * kHkv * kNb;
        std::vector<qc::BlockQ8_0> rd_k(layer_blks);
        std::vector<qc::BlockQ4_0> rd_v4(k8v4 ? layer_blks : 0u);
        std::vector<qc::BlockQ8_0> rd_v8(!k8v4 ? layer_blks : 0u);
        for (int l = 0; l < kLayers; ++l) {
            require(std::fread(rd_k.data(), sizeof(qc::BlockQ8_0), layer_blks, fp) == layer_blks, "read saved K");
            require(std::memcmp(rd_k.data(), ref_k.data() + static_cast<size_t>(l) * layer_blks,
                                layer_blks * sizeof(qc::BlockQ8_0)) == 0,
                    "saved K token-major byte mismatch vs flat RAM!");
            if (k8v4) {
                require(std::fread(rd_v4.data(), sizeof(qc::BlockQ4_0), layer_blks, fp) == layer_blks, "read saved V4");
                require(std::memcmp(rd_v4.data(), ref_v4.data() + static_cast<size_t>(l) * layer_blks,
                                    layer_blks * sizeof(qc::BlockQ4_0)) == 0,
                        "saved V4 token-major byte mismatch vs flat RAM!");
            } else {
                require(std::fread(rd_v8.data(), sizeof(qc::BlockQ8_0), layer_blks, fp) == layer_blks, "read saved V8");
                require(std::memcmp(rd_v8.data(), ref_v8.data() + static_cast<size_t>(l) * layer_blks,
                                    layer_blks * sizeof(qc::BlockQ8_0)) == 0,
                        "saved V8 token-major byte mismatch vs flat RAM!");
            }
        }
        require(std::fread(&magic_post, sizeof(magic_post), 1, fp) == 1 && magic_post == 0xFEDCBA9876543210ULL, "post-magic");
        std::fclose(fp);
    }

    // Restore into a fresh MFlashKvStore (with stdio 4 MiB buffer just like restore_kv_disk_file!)
    {
        qc::MFlashKvStore st2;
        st2.init(kLayers, kMaxCtx, kHkv, kDh, k8v4, kHotBlk, spill_dir);
        FILE * fp = std::fopen(snap_path.c_str(), "rb");
        require(fp != nullptr, "open snap for restore");
        std::vector<char> io_buf(4u << 20);
        std::setvbuf(fp, io_buf.data(), _IOFBF, io_buf.size());
        uint64_t magic_pre = 0, magic_post = 0;
        require(std::fread(&magic_pre, sizeof(magic_pre), 1, fp) == 1 && magic_pre == 0x123456789ABCDEF0ULL, "restore pre-magic");
        require(st2.restore_active_token_major(fp, kN), "restore_active_token_major failed");
        require(std::fread(&magic_post, sizeof(magic_post), 1, fp) == 1 && magic_post == 0xFEDCBA9876543210ULL, "restore post-magic");
        std::fclose(fp);

        for (int l = 0; l < kLayers; ++l) {
            for (int b = 0; b < st2.sink_blocks(); ++b) {
                require(st2.is_block_resident(l, b), "restored sink block must be resident!");
            }
            require(st2.is_block_resident(l, last_blk), "restored tail block must be resident!");
            for (int b0 = 0; b0 < n_blks; b0 += kHotBlk) {
                const int b1 = std::min(n_blks, b0 + kHotBlk);
                st2.prefetch_block_range(l, b0, b1, &pool);
                const int t0 = b0 << 4;
                const int t1 = std::min(kN, b1 << 4);
                for (int t = t0; t < t1; ++t) {
                    for (int hk = 0; hk < kHkv; ++hk) {
                        const size_t idx = ref_off(l, t, hk);
                        require(std::memcmp(st2.k_ptr_resident(l, t, hk), ref_k.data() + idx, kNb * sizeof(qc::BlockQ8_0)) == 0,
                                "restored K bit-exact mismatch");
                        if (k8v4) {
                            require(std::memcmp(st2.v4_ptr_resident(l, t, hk), ref_v4.data() + idx, kNb * sizeof(qc::BlockQ4_0)) == 0,
                                    "restored V4 bit-exact mismatch");
                        } else {
                            require(std::memcmp(st2.v8_ptr_resident(l, t, hk), ref_v8.data() + idx, kNb * sizeof(qc::BlockQ8_0)) == 0,
                                    "restored V8 bit-exact mismatch");
                        }
                    }
                }
            }
        }
    }
    ::unlink(snap_path.c_str());

    // Test reset() without reallocating hot arena
    st.print_summary(true);
    st.reset(true);
    require(st.spill_bytes() == 0 && st.stats().misses == 0, "reset() must clear spill_bytes and stats");
    for (int t = 0; t < 2500; ++t) {
        const int32_t s = st.prepare_write_token(0, t);
        for (int hk = 0; hk < kHkv; ++hk) {
            gen_kv_vec(0, t, hk, kDh, 0x5555ULL, kf.data(), vf.data());
            st.write_kv_in_slot(0, s, t, hk, kf.data(), vf.data());
            const size_t idx = ref_off(0, t, hk);
            qc::quantize_q8_0(kf.data(), ref_k.data() + idx, kDh);
            if (k8v4) qc::quantize_q4_0(vf.data(), ref_v4.data() + idx, kDh);
            else      qc::quantize_q8_0(vf.data(), ref_v8.data() + idx, kDh);
        }
    }
    for (int b0 = 0; b0 < (2500 + 15) / 16; b0 += kHotBlk) {
        const int b1 = std::min((2500 + 15) / 16, b0 + kHotBlk);
        st.prefetch_block_range(0, b0, b1, &pool);
        for (int t = b0 << 4; t < std::min(2500, b1 << 4); ++t) {
            for (int hk = 0; hk < kHkv; ++hk) {
                const size_t idx = ref_off(0, t, hk);
                require(std::memcmp(st.k_ptr_resident(0, t, hk), ref_k.data() + idx, kNb * sizeof(qc::BlockQ8_0)) == 0,
                        "post-reset K mismatch");
                if (k8v4) {
                    require(std::memcmp(st.v4_ptr_resident(0, t, hk), ref_v4.data() + idx, kNb * sizeof(qc::BlockQ4_0)) == 0,
                            "post-reset V4 mismatch");
                } else {
                    require(std::memcmp(st.v8_ptr_resident(0, t, hk), ref_v8.data() + idx, kNb * sizeof(qc::BlockQ8_0)) == 0,
                            "post-reset V8 mismatch");
                }
            }
        }
    }

    } // closes st (on Windows, triggers FILE_FLAG_DELETE_ON_CLOSE before zero-orphan check)
    require(count_dir_entries(spill_dir) == 0, "spill_dir must still have 0 orphan files!");
    ::rmdir(spill_dir.c_str());
    std::printf("  PASS (0-ULP bit-exact across all %d tokens x %dL x %dH + save/restore + reset + 0 orphans)\n",
                kN, kLayers, kHkv);
}

void test_binkv_block16_needle_and_parallel(qc::ThreadPool & pool) {
    std::printf("[test 3] Block-16 BinKV-Q4 128K needle recall, block-count bound & parallel parity...\n");
    constexpr int kSeqLen = 131072;
    constexpr int kDh     = 256;
    constexpr int kBudget = 256; // -> 16 historical 16-tok blocks!
    constexpr int kNw     = qc::binkv_n_words(kDh);

    qc::BinKvIndex idx;
    idx.init(kSeqLen, kSeqLen, /*n_kv=*/1, kDh);

    uint64_t rng = 0x13579BDF2468ACE0ULL;
    auto rand_unit = [&](float * dst) {
        float ss = 0.0f;
        for (int i = 0; i < kDh; ++i) {
            const uint64_t r = splitmix64(rng);
            const float x = (static_cast<float>(static_cast<int32_t>(r & 0xFFFFu) - 32768) / 32768.0f);
            dst[i] = x;
            ss += x * x;
        }
        const float inv = 1.0f / std::sqrt(ss + 1e-6f);
        for (int i = 0; i < kDh; ++i) dst[i] *= inv;
    };

    // Build 4 distinct query vectors (4 GQA Q-heads) + 4 planted needles across 128K!
    float q_vecs[4][kDh];
    qc::BinKvQueryQ8 q_bk[4];
    for (int q = 0; q < 4; ++q) {
        rand_unit(q_vecs[q]);
        qc::binkv_encode_query_q8(q_vecs[q], kDh, q_bk[q], /*q4_mode=*/true);
    }

    const int needle_pos[4] = {1234, 40961, 88888, 120015};
    float k_tmp[kDh];
    for (int t = 0; t < kSeqLen; ++t) {
        rand_unit(k_tmp);
        idx.encode_and_store(t, 0, k_tmp);
    }
    // Plant each needle aligned with one of the 4 Q-heads (scaled 2.5x like real attention peaks)
    for (int q = 0; q < 4; ++q) {
        for (int i = 0; i < kDh; ++i) k_tmp[i] = q_vecs[q][i] * 2.5f;
        idx.encode_and_store(needle_pos[q], 0, k_tmp);
    }

    // 1. Single-head Block-16 selection
    std::vector<int> sel1;
    require(qc::binkv_select_topk_blocks16(idx.head_bits(0), idx.head_meta(0), q_bk[0],
                                           kNw, kSeqLen, kBudget, sel1),
            "binkv_select_topk_blocks16 must activate at 128K");
    bool found0 = false;
    for (size_t i = 0; i < sel1.size(); ++i) {
        if (i > 0) require(sel1[i] > sel1[i - 1], "sel1 must be strictly ascending");
        require(sel1[i] >= 0 && sel1[i] < kSeqLen, "sel1 token out of range");
        if (sel1[i] == needle_pos[0]) found0 = true;
    }
    require(found0, "Block-16 single-head failed to recall 128K needle!");

    // 2. Group-4 Block-16 selection vs Parallel Stripe variant (0-ULP identical!)
    std::vector<int> sel_g, sel_gp;
    require(qc::binkv_select_topk_blocks16_group(idx.head_bits(0), idx.head_meta(0), q_bk, 4,
                                                 kDh, kNw, kSeqLen, kBudget, sel_g),
            "binkv_select_topk_blocks16_group must activate at 128K");
    pool.begin_active();
    require(qc::binkv_select_topk_blocks16_group_parallel(idx.head_bits(0), idx.head_meta(0), q_bk, 4,
                                                          kDh, kNw, kSeqLen, kBudget, sel_gp, &pool),
            "binkv_select_topk_blocks16_group_parallel must activate at 128K");
    pool.end_active();
    require(sel_g == sel_gp, "Block-16 parallel stripe selection must be 100% bit-identical to serial!");

    // Verify all 4 needles recalled AND exact historical block count == 16!
    int needles_hit = 0;
    int unique_blks = 0;
    int prev_b = -1;
    for (size_t i = 0; i < sel_g.size(); ++i) {
        if (i > 0) require(sel_g[i] > sel_g[i - 1], "sel_g must be strictly ascending");
        const int b = sel_g[i] >> 4;
        if (b != prev_b) { ++unique_blks; prev_b = b; }
        for (int q = 0; q < 4; ++q) {
            if (sel_g[i] == needle_pos[q]) ++needles_hit;
        }
    }
    require(needles_hit == 4, "Block-16 group selection must recall 4/4 needles at 128K!");
    // 4 sink + 16 top-B historical + 16 local = 36 unique 16-tok blocks TOTAL (vs ~230 scattered!)
    require(unique_blks == 36, "expected exactly 36 unique 16-tok blocks (4 sink + 16 top-B + 16 local)");
    std::printf("  PASS (128K needle recall=4/4, unique_blks=%d [16 hist vs ~214 scattered], parallel==serial exact)\n",
                unique_blks);
}

void test_truncate_and_partial_restore(qc::ThreadPool & pool) {
    std::printf("[4/5] Testing MFlashKvStore::truncate() & partial-prefix restore...\n");
    constexpr int n_layer   = 2;
    constexpr int max_ctx   = 1024;
    constexpr int n_head_kv = 2;
    constexpr int head_dim  = 128;
    constexpr int hot_blks  = 12; // 192 hot tokens/layer -> forces spill for 512 tokens
    constexpr int n_tok     = 512;
    constexpr int nb        = head_dim / 32;

    qc::MFlashKvStore mf;
    mf.init(n_layer, max_ctx, n_head_kv, head_dim, /*k8v4=*/true, hot_blks);

    std::vector<qc::BlockQ8_0> ref_k(static_cast<size_t>(n_layer) * n_tok * n_head_kv * nb);
    std::vector<qc::BlockQ4_0> ref_v(static_cast<size_t>(n_layer) * n_tok * n_head_kv * nb);
    std::vector<float> kf(head_dim), vf(head_dim);

    auto fill_tok = [&](int il, int t, uint32_t salt) {
        const int32_t s = mf.prepare_write_token(il, t);
        for (int hk = 0; hk < n_head_kv; ++hk) {
            for (int d = 0; d < head_dim; ++d) {
                const uint32_t x = static_cast<uint32_t>(il * 100003 + t * 977 + hk * 31 + d * 7 + salt);
                kf[static_cast<size_t>(d)] = std::sin(static_cast<float>(x) * 0.013f) * 1.5f;
                vf[static_cast<size_t>(d)] = std::cos(static_cast<float>(x) * 0.017f) * 1.2f;
            }
            mf.write_kv_in_slot(il, s, t, hk, kf.data(), vf.data());
            const size_t base = ((static_cast<size_t>(il) * n_tok + static_cast<size_t>(t)) * n_head_kv +
                                 static_cast<size_t>(hk)) * nb;
            qc::quantize_q8_0(kf.data(), ref_k.data() + base, head_dim);
            qc::quantize_q4_0(vf.data(), ref_v.data() + base, head_dim);
        }
    };

    for (int il = 0; il < n_layer; ++il) {
        for (int t = 0; t < n_tok; ++t) fill_tok(il, t, 0u);
    }
    const size_t spill_before = mf.spill_bytes();
    require(spill_before > 0, "expected spilled blocks before truncate");

    // 1) Partial boundary block truncate: keep 263 tokens -> block 16 (256..262) stays intact, blocks 17..31 dead.
    constexpr int keep_partial = 263;
    mf.truncate(keep_partial);
    for (int il = 0; il < n_layer; ++il) {
        for (int b = 17; b < 32; ++b) {
            require(!mf.is_block_resident(il, b), "dead tail block must not remain resident after truncate");
        }
    }
    require(mf.spill_bytes() < spill_before, "truncate must release dead tail spill accounting");

    // Verify all kept tokens [0..262] (including partial block 16!) are bit-exact!
    for (int il = 0; il < n_layer; ++il) {
        for (int b0 = 0; b0 < 17; b0 += hot_blks) {
            const int b1 = std::min(17, b0 + hot_blks);
            mf.prefetch_block_range(il, b0, b1, &pool);
            const int t0 = b0 * 16;
            const int t1 = std::min(keep_partial, b1 * 16);
            for (int t = t0; t < t1; ++t) {
                for (int hk = 0; hk < n_head_kv; ++hk) {
                    const size_t base = ((static_cast<size_t>(il) * n_tok + static_cast<size_t>(t)) * n_head_kv +
                                         static_cast<size_t>(hk)) * nb;
                    require(std::memcmp(mf.k_ptr_resident(il, t, hk), ref_k.data() + base, nb * sizeof(qc::BlockQ8_0)) == 0,
                            "K mismatch in kept prefix after partial truncate");
                    require(std::memcmp(mf.v4_ptr_resident(il, t, hk), ref_v.data() + base, nb * sizeof(qc::BlockQ4_0)) == 0,
                            "V mismatch in kept prefix after partial truncate");
                }
            }
        }
    }

    // Rewrite tokens 263..319 (extending boundary block 16 + fresh blocks 17..19 -> zero stale preads on 17..19!)
    const uint64_t pread_before_ext = mf.stats().pread_bytes;
    for (int il = 0; il < n_layer; ++il) {
        // Ensure block 16 is already resident so rewriting 263..271 does 0 pread, and blocks 17..19 do 0 pread too!
        const int b16[1] = {16};
        mf.prefetch_blocks(il, b16, 1, &pool);
    }
    const uint64_t pread_after_b16 = mf.stats().pread_bytes;
    for (int il = 0; il < n_layer; ++il) {
        for (int t = keep_partial; t < 320; ++t) fill_tok(il, t, 777u);
    }
    require(mf.stats().pread_bytes == pread_after_b16,
            "rewriting beyond truncated boundary must trigger ZERO stale preads!");
    (void)pread_before_ext;

    // 2) Exact block boundary truncate (256 -> block 16 dead) + rewrite 256..271 triggers 0 pread!
    mf.truncate(256);
    for (int il = 0; il < n_layer; ++il) {
        require(!mf.is_block_resident(il, 16), "block 16 must be invalidated on exact-256 truncate");
    }
    const uint64_t pread_exact = mf.stats().pread_bytes;
    for (int il = 0; il < n_layer; ++il) {
        for (int t = 256; t < 320; ++t) fill_tok(il, t, 999u);
    }
    require(mf.stats().pread_bytes == pread_exact,
            "rewriting after exact-boundary truncate must trigger ZERO stale preads!");

    // 3) Save 320 tokens and partial-prefix restore keep_n = 135 (with sentinel marker right after KV!)
    FILE * fp = std::tmpfile();
    require(fp != nullptr, "tmpfile() failed");
    require(mf.save_active_token_major(fp, 320), "save_active_token_major(320) failed");
    const uint32_t sentinel = 0xCAFEBABEu;
    require(std::fwrite(&sentinel, sizeof(sentinel), 1, fp) == 1, "write sentinel failed");
    require(::fseeko(fp, 0, SEEK_SET) == 0, "fseeko(0) failed");

    qc::MFlashKvStore mf2;
    mf2.init(n_layer, max_ctx, n_head_kv, head_dim, /*k8v4=*/true, hot_blks);
    require(mf2.restore_active_token_major(fp, 320, /*keep_n=*/135), "partial restore_active_token_major failed");
    uint32_t read_sentinel = 0;
    require(std::fread(&read_sentinel, sizeof(read_sentinel), 1, fp) == 1 && read_sentinel == sentinel,
            "partial restore_active_token_major must advance fp cleanly past full saved_n payload!");
    std::fclose(fp);

    for (int il = 0; il < n_layer; ++il) {
        for (int b = 9; b < 20; ++b) {
            require(!mf2.is_block_resident(il, b), "discarded tail block must not be loaded on partial restore");
        }
        mf2.prefetch_block_range(il, 0, 9, &pool);
        for (int t = 0; t < 135; ++t) {
            for (int hk = 0; hk < n_head_kv; ++hk) {
                const size_t base = ((static_cast<size_t>(il) * n_tok + static_cast<size_t>(t)) * n_head_kv +
                                     static_cast<size_t>(hk)) * nb;
                require(std::memcmp(mf2.k_ptr_resident(il, t, hk), ref_k.data() + base, nb * sizeof(qc::BlockQ8_0)) == 0,
                        "K mismatch after partial-prefix restore");
                require(std::memcmp(mf2.v4_ptr_resident(il, t, hk), ref_v.data() + base, nb * sizeof(qc::BlockQ4_0)) == 0,
                        "V mismatch after partial-prefix restore");
            }
        }
    }
    std::printf("  PASS (partial/exact truncate 0-ULP + 0 stale preads + partial restore sentinel exact)\n");
}

void test_e1_prerope_parity_and_latency() {
    std::printf("[5/7] Testing E1 Pre-RoPE K_pre + R(pos) parity (0..256K) & rotation latency...\n");
    constexpr int kDh    = 256;
    constexpr int kNrot  = 64;
    constexpr int kNb    = kDh / 32;
    constexpr float kTheta = 10000000.0f;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDh));

    qc::PreRopeFrameRotator rot;
    rot.init(kNrot, kTheta, /*cached_frame_len=*/4608);

    // Reference scalar NeoX partial RoPE (matches qwen4exp.hpp verbatim)
    auto apply_rope_ref = [&](const float * src, float * dst, int pos) {
        const int half = kNrot / 2;
        for (int i = 0; i < half; ++i) {
            const float inv_f = 1.0f / std::pow(kTheta, (2.0f * i) / kNrot);
            const float ang = static_cast<float>(pos) * inv_f;
            const float c = std::cos(ang), s = std::sin(ang);
            const float x0 = src[i], x1 = src[i + half];
            dst[i]        = x0 * c - x1 * s;
            dst[i + half] = x0 * s + x1 * c;
        }
        std::memcpy(dst + kNrot, src + kNrot, static_cast<size_t>(kDh - kNrot) * sizeof(float));
    };

    uint64_t rng = 0xE1E12026CAFEULL;
    auto rand_vec = [&](float * dst) {
        float ss = 0.0f;
        for (int d = 0; d < kDh; ++d) {
            const uint64_t r = splitmix64(rng);
            dst[d] = (static_cast<float>(static_cast<int32_t>(r & 0xFFFFu) - 32768) / 32768.0f);
            ss += dst[d] * dst[d];
        }
        const float inv = 1.0f / std::sqrt(ss + 1e-6f);
        for (int d = 0; d < kDh; ++d) dst[d] *= inv * 4.0f;
    };

    const int test_pos[] = {0, 1, 17, 127, 511, 2048, 4608, 16384, 65536, 131072, 200000, 262143};
    constexpr int kNumPos = static_cast<int>(sizeof(test_pos) / sizeof(test_pos[0]));

    alignas(64) float q_pre[4][kDh], q_rot[4][kDh];
    alignas(64) qc::BlockQ8_0 qq[4][kNb];
    float dq[4][kNb];
    const int q_pos = 262143;
    for (int q = 0; q < 4; ++q) {
        rand_vec(q_pre[q]);
        apply_rope_ref(q_pre[q], q_rot[q], q_pos);
        qc::quantize_q8_0(q_rot[q], qq[q], kDh);
        for (int b = 0; b < kNb; ++b) dq[q][b] = qc::fp16_to_fp32(qq[q][b].d) * scale;
    }

    double max_f32_abs = 0.0;
    uint32_t max_f32_ulp = 0;
    double max_q8_abs = 0.0;
    double sum_q8_se = 0.0;
    int cnt_q8 = 0;

    for (int pi = 0; pi < kNumPos; ++pi) {
        const int p = test_pos[pi];
        alignas(64) float k_pre[kDh], k_post_ref[kDh], k_post_simd[kDh];
        alignas(64) float c_tab[32], s_tab[32];
        rand_vec(k_pre);
        apply_rope_ref(k_pre, k_post_ref, p);
        rot.get_cs(p, c_tab, s_tab);
        rot.rotate_neox_f32(k_pre, k_post_simd, kDh, c_tab, s_tab);

        // 1) FP32 Pre-RoPE + R(pos) vs scalar Post-RoPE reference (0-ULP / <= 2 ULP from FMA!)
        for (int d = 0; d < kDh; ++d) {
            const double diff = std::abs(static_cast<double>(k_post_simd[d]) - static_cast<double>(k_post_ref[d]));
            if (diff > max_f32_abs) max_f32_abs = diff;
            uint32_t ua, ub;
            std::memcpy(&ua, &k_post_simd[d], 4);
            std::memcpy(&ub, &k_post_ref[d], 4);
            const uint32_t ulp = (ua > ub) ? (ua - ub) : (ub - ua);
            if (ulp < 10000u && ulp > max_f32_ulp) max_f32_ulp = ulp;
        }

        // 2) Q8_0 Pre-RoPE + read-time hybrid 4Q scorer vs Q8_0 Post-RoPE dot_q8_0_q8_0_nb_4q
        alignas(64) qc::BlockQ8_0 k_pre_q8[kNb], k_post_q8[kNb];
        qc::quantize_q8_0(k_pre, k_pre_q8, kDh);
        qc::quantize_q8_0(k_post_ref, k_post_q8, kDh);

        float sc_post[4], sc_pre[4];
        qc::dot_q8_0_q8_0_nb_4q(kNb, k_post_q8, qq[0], qq[1], qq[2], qq[3],
                                dq[0], dq[1], dq[2], dq[3],
                                sc_post[0], sc_post[1], sc_post[2], sc_post[3]);
        rot.dot_q_prerope_k_q8_4q(kDh, k_pre_q8, p,
                                  q_rot[0], q_rot[1], q_rot[2], q_rot[3],
                                  qq[0], qq[1], qq[2], qq[3],
                                  dq[0], dq[1], dq[2], dq[3],
                                  scale, sc_pre[0], sc_pre[1], sc_pre[2], sc_pre[3]);
        for (int q = 0; q < 4; ++q) {
            const double e = std::abs(static_cast<double>(sc_pre[q]) - static_cast<double>(sc_post[q]));
            if (e > max_q8_abs) max_q8_abs = e;
            sum_q8_se += e * e;
            ++cnt_q8;
        }
    }
    const double q8_rms = std::sqrt(sum_q8_se / std::max(1, cnt_q8));
    require(max_f32_abs < 1e-5, "E1 FP32 Pre-RoPE rotation must match reference within 1e-5!");
    require(max_q8_abs < 2e-2 && q8_rms < 5e-3, "E1 Q8_0 Pre-RoPE vs Post-RoPE score parity drifted!");

    // 3) Microbenchmark latency of rotating 256 and 1,024 recalled Qwen4 keys (cached frame L1 LUT)
    constexpr int kMaxBench = 1024;
    std::vector<qc::BlockQ8_0> keys_pre(static_cast<size_t>(kMaxBench) * kNb);
    std::vector<qc::BlockQ8_0> keys_rot(static_cast<size_t>(kMaxBench) * kNb);
    for (int i = 0; i < kMaxBench; ++i) {
        alignas(64) float kf[kDh];
        rand_vec(kf);
        qc::quantize_q8_0(kf, keys_pre.data() + static_cast<size_t>(i) * kNb, kDh);
    }

    auto bench_n = [&](int N, double & us_rot_key, double & us_fused_4q, double & us_post_4q) {
        constexpr int kIters = 400;
        volatile float sink = 0.0f;
        // Bench A: rotate_prerope_q8_key (re-pack 64 rot dims + memcpy 192 pass dims)
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            for (int i = 0; i < N; ++i) {
                rot.rotate_prerope_q8_key(keys_pre.data() + static_cast<size_t>(i) * kNb, kDh,
                                          512 + i, keys_rot.data() + static_cast<size_t>(i) * kNb);
            }
            sink += static_cast<float>(keys_rot[0].qs[0]);
        }
        auto t1 = std::chrono::steady_clock::now();
        us_rot_key = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;

        // Bench B: fused zero-requant dot_q_prerope_k_q8_4q (4 GQA Q heads simultaneously!)
        auto t2 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            float acc = 0.0f;
            for (int i = 0; i < N; ++i) {
                float s0, s1, s2, s3;
                rot.dot_q_prerope_k_q8_4q(kDh, keys_pre.data() + static_cast<size_t>(i) * kNb, 512 + i,
                                          q_rot[0], q_rot[1], q_rot[2], q_rot[3],
                                          qq[0], qq[1], qq[2], qq[3], dq[0], dq[1], dq[2], dq[3],
                                          scale, s0, s1, s2, s3);
                acc += s0 + s1 + s2 + s3;
            }
            sink += acc;
        }
        auto t3 = std::chrono::steady_clock::now();
        us_fused_4q = std::chrono::duration<double, std::micro>(t3 - t2).count() / kIters;

        // Bench C: baseline Post-RoPE dot_q8_0_q8_0_nb_4q (no rotation)
        auto t4 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            float acc = 0.0f;
            for (int i = 0; i < N; ++i) {
                float s0, s1, s2, s3;
                qc::dot_q8_0_q8_0_nb_4q(kNb, keys_rot.data() + static_cast<size_t>(i) * kNb,
                                        qq[0], qq[1], qq[2], qq[3], dq[0], dq[1], dq[2], dq[3],
                                        s0, s1, s2, s3);
                acc += s0 + s1 + s2 + s3;
            }
            sink += acc;
        }
        auto t5 = std::chrono::steady_clock::now();
        us_post_4q = std::chrono::duration<double, std::micro>(t5 - t4).count() / kIters;
        (void)sink;
    };

    double r256, f256, p256, r1024, f1024, p1024;
    bench_n(256,  r256,  f256,  p256);
    bench_n(1024, r1024, f1024, p1024);
    std::printf("  PASS (FP32 max_abs=%.2e max_ulp=%u | Q8 score max_abs=%.4e rms=%.4e)\n",
                max_f32_abs, max_f32_ulp, max_q8_abs, q8_rms);
    std::printf("  BENCH E1 (Qwen4 dh=256 n_rot=64): 256 keys: rot_q8=%.2f us, fused_4q=%.2f us (post_4q=%.2f us, delta=+%.2f us)\n",
                r256, f256, p256, f256 - p256);
    std::printf("  BENCH E1 (Qwen4 dh=256 n_rot=64): 1024 keys: rot_q8=%.2f us, fused_4q=%.2f us (post_4q=%.2f us, delta=+%.2f us)\n",
                r1024, f1024, p1024, f1024 - p1024);
}

void test_e1_bounded_frame_512k_1m() {
    std::printf("[6/7] Testing E1 Bounded-Frame RoPE attention at 512K & 1M (monotonicity + recency + needle)...\n");
    constexpr int kDh    = 256;
    constexpr int kNrot  = 64;
    constexpr int kNb    = kDh / 32;
    const float scale    = 1.0f / std::sqrt(static_cast<float>(kDh));

    qc::BoundedFrameLayout layout;
    layout.exact_ctx_cap = 262144;
    qc::PreRopeFrameRotator rot;
    rot.init(kNrot, 10000000.0f, layout.total_slots());

    // Identity check <= 256K
    require(!layout.is_bounded(262144), "256K must stay in Tier-1 exact identity mode!");
    require(layout.map_token_pos(123456, 262144) == 123456, "identity map mismatch <= 256K");
    require(layout.is_bounded(524288) && layout.is_bounded(1048576), "512K & 1M must enter bounded frame!");

    const int64_t ctx_lens[2]   = {524288, 1048576};
    const int64_t needle_pos[2] = {123456, 777777};

    for (int ci = 0; ci < 2; ++ci) {
        const int64_t L = ctx_lens[ci];
        const int64_t npos = needle_pos[ci];
        const int q_fpos = layout.map_token_pos(L - 1, L);
        require(q_fpos == layout.total_slots() - 1, "query frame pos must equal total_slots - 1");

        // Verify strict monotonicity & exact unit-spaced recent window recency
        const int64_t recent_beg = L - layout.n_recent;
        int prev_fp = -1;
        std::vector<int64_t> probes = {0, 1, 511, 512, 10000, npos, L / 2, recent_beg - 1, recent_beg, recent_beg + 1, L - 2, L - 1};
        std::sort(probes.begin(), probes.end());
        for (int64_t t : probes) {
            const int fp = layout.map_token_pos(t, L);
            require(fp >= 0 && fp <= q_fpos, "bounded frame pos out of [0, q_fpos]");
            require(fp >= prev_fp, "bounded frame pos must be monotonically non-decreasing");
            prev_fp = fp;
        }
        // Recent window exact relative distance preservation!
        for (int dt = 0; dt < 64; ++dt) {
            const int64_t t = L - 1 - dt;
            require(q_fpos - layout.map_token_pos(t, L) == dt, "recent window relative distance must be exact!");
        }

        // Build 4,608 resident Pre-RoPE keys representing anchor + recalled/gist (incl. needle!) + recent
        const int N = layout.total_slots();
        std::vector<qc::BlockQ8_0> keys_q8(static_cast<size_t>(N) * kNb);
        std::vector<qc::BlockQ4_0> vals_q4(static_cast<size_t>(N) * kNb);
        std::vector<int> frame_pos(static_cast<size_t>(N));

        uint64_t rng = 0x512F1048ULL + static_cast<uint64_t>(ci);
        auto rand_unit = [&](float * dst) {
            float ss = 0.0f;
            for (int d = 0; d < kDh; ++d) {
                const uint64_t r = splitmix64(rng);
                dst[d] = (static_cast<float>(static_cast<int32_t>(r & 0xFFFFu) - 32768) / 32768.0f);
                ss += dst[d] * dst[d];
            }
            const float inv = 1.0f / std::sqrt(ss + 1e-6f);
            for (int d = 0; d < kDh; ++d) dst[d] *= inv;
        };

        alignas(64) float q_pre[kDh], q_rot[kDh], v_needle[kDh], kf[kDh], vf[kDh];
        rand_unit(q_pre);
        rand_unit(v_needle);
        // Realistic sharp retrieval-head Q norm (||q||=16 -> logit ~ 18 > ln(4608*99)=13.0)
        for (int d = 0; d < kDh; ++d) { q_pre[d] *= 16.0f; v_needle[d] *= 2.0f; }

        alignas(64) float cq[32], sq[32];
        rot.get_cs(q_fpos, cq, sq);
        rot.rotate_neox_f32(q_pre, q_rot, kDh, cq, sq);

        const int needle_idx = 1600; // sits in recalled slot inside bounded frame
        const int needle_fp  = layout.map_token_pos(npos, L);
        for (int i = 0; i < N; ++i) {
            rand_unit(kf);
            rand_unit(vf);
            frame_pos[static_cast<size_t>(i)] = i;
            if (i == needle_idx) {
                // Plant semantic needle in Pre-RoPE space (RoPE-invariant 192/256 dims carry exact semantic peak!)
                for (int d = 0; d < kDh; ++d) kf[d] = q_pre[d] * 1.5f;
                std::memcpy(vf, v_needle, sizeof(vf));
                frame_pos[static_cast<size_t>(i)] = needle_fp;
            }
            qc::quantize_q8_0(kf, keys_q8.data() + static_cast<size_t>(i) * kNb, kDh);
            qc::quantize_q4_0(vf, vals_q4.data() + static_cast<size_t>(i) * kNb, kDh);
        }

        // Run online softmax attention over bounded frame
        alignas(64) float acc[kDh] = {};
        float m = -1e30f, se = 0.0f;
        int argmax_i = -1;
        float max_sc = -1e30f;
        float needle_sc = -1e30f;
        for (int i = 0; i < N; ++i) {
            const float sc = rot.dot_q_prerope_k_q8_1q(kDh, keys_q8.data() + static_cast<size_t>(i) * kNb,
                                                       frame_pos[static_cast<size_t>(i)], q_rot, scale);
            require(std::isfinite(sc), "E1 bounded-frame score must be finite (0 NaN/Inf)!");
            if (sc > max_sc) { max_sc = sc; argmax_i = i; }
            if (i == needle_idx) needle_sc = sc;
            float w = 0.0f;
            if (sc > m) {
                const float rs = std::exp(m - sc);
                se = se * rs + 1.0f;
                for (int d = 0; d < kDh; ++d) acc[d] *= rs;
                m = sc; w = 1.0f;
            } else if (sc > m - 20.0f) {
                w = std::exp(sc - m);
                se += w;
            }
            if (w > 0.0f) qc::accum_q4_0_v(acc, vals_q4.data() + static_cast<size_t>(i) * kNb, kDh, w);
        }
        for (int d = 0; d < kDh; ++d) {
            acc[d] /= std::max(se, 1e-12f);
            require(std::isfinite(acc[d]), "E1 bounded-frame output must be finite!");
        }
        double dot_v = 0, na = 0, nv = 0;
        for (int d = 0; d < kDh; ++d) { dot_v += acc[d] * v_needle[d]; na += acc[d] * acc[d]; nv += v_needle[d] * v_needle[d]; }
        const double v_cos = dot_v / std::sqrt(na * nv);
        const double needle_prob = std::exp(needle_sc - m) / se;
        require(argmax_i == needle_idx, "E1 bounded-frame failed to peak at needle!");
        require(needle_prob > 0.99 && v_cos > 0.99, "E1 bounded-frame needle value reconstruction degraded!");
        std::printf("  PASS @%lldK (needle_logical=%lld -> frame_pos=%d/%d, top1=EXACT, prob=%.5f, v_cos=%.5f, NaN=0)\n",
                    static_cast<long long>(L / 1024), static_cast<long long>(npos),
                    needle_fp, q_fpos, needle_prob, v_cos);
    }
}

void test_e3_asymkv_4m_fixed_ram_and_mass_conservation() {
    std::printf("[7/7] Testing E3 AsymKV Gist Pool (softmax +log(M) conservation + 4M-token fixed-RAM stream)...\n");
    constexpr int kLayers = 10; // Exact Qwen4-35B-A3B full-attention layer count
    constexpr int kHkv    = 2;
    constexpr int kDh     = 256;
    constexpr int kNrot   = 64;

    // 7a. Exact +log(M) Softmax Mass Conservation Test
    {
        qc::PreRopeFrameRotator rot;
        rot.init(kNrot, 10000000.0f, 512);
        // Zero-position test (R(0) = I) isolates pure AsymKV centroid + log(M) mass conservation!
        // Build N_dup = 16 identical copies of (k_a, v_a) + 16 distinct background tokens (k_b, v_b).
        // Merging the 16 identical copies into 1 centroid with mass M=16 and bias +log(16) MUST
        // reproduce the EXACT softmax output of all 32 unmerged tokens!
        constexpr int kDup = 16;
        constexpr int kBg  = 16;
        uint64_t rng = 0xA5741025ULL;
        auto fill_vec = [&](float * dst, float mag) {
            float ss = 0.0f;
            for (int d = 0; d < kDh; ++d) {
                const uint64_t r = splitmix64(rng);
                dst[d] = (static_cast<float>(static_cast<int32_t>(r & 0xFFFFu) - 32768) / 32768.0f);
                ss += dst[d] * dst[d];
            }
            const float inv = mag / std::sqrt(ss + 1e-6f);
            for (int d = 0; d < kDh; ++d) dst[d] *= inv;
        };

        alignas(64) float q_vec[kDh], k_dup[kDh], v_dup[kDh];
        fill_vec(q_vec, 4.0f);
        fill_vec(k_dup, 4.0f);
        fill_vec(v_dup, 1.5f);
        std::vector<std::vector<float>> k_bg(kBg, std::vector<float>(kDh));
        std::vector<std::vector<float>> v_bg(kBg, std::vector<float>(kDh));
        for (int i = 0; i < kBg; ++i) { fill_vec(k_bg[i].data(), 4.0f); fill_vec(v_bg[i].data(), 1.5f); }

        const float scale = 1.0f / std::sqrt(static_cast<float>(kDh));
        auto dot_f = [](const float * a, const float * b) -> float {
            float s = 0.0f; for (int d = 0; d < kDh; ++d) s += a[d] * b[d]; return s;
        };

        // Exact unmerged FP32 softmax over (kDup copies + kBg background)
        float max_s = dot_f(q_vec, k_dup) * scale;
        std::vector<float> bg_sc(kBg);
        for (int i = 0; i < kBg; ++i) {
            bg_sc[i] = dot_f(q_vec, k_bg[i].data()) * scale;
            if (bg_sc[i] > max_s) max_s = bg_sc[i];
        }
        float out_exact[kDh] = {};
        float z_exact = static_cast<float>(kDup) * std::exp(dot_f(q_vec, k_dup) * scale - max_s);
        for (int d = 0; d < kDh; ++d) out_exact[d] = z_exact * v_dup[d];
        for (int i = 0; i < kBg; ++i) {
            const float w = std::exp(bg_sc[i] - max_s);
            z_exact += w;
            for (int d = 0; d < kDh; ++d) out_exact[d] += w * v_bg[i][d];
        }
        for (int d = 0; d < kDh; ++d) out_exact[d] /= z_exact;

        // Merged AsymKV centroid WITH +log(16) vs WITHOUT +log(16)
        auto eval_merged = [&](bool with_log_m, float * out_m) {
            const float s_dup = dot_f(q_vec, k_dup) * scale + (with_log_m ? std::log(static_cast<float>(kDup)) : 0.0f);
            float ms = s_dup;
            for (int i = 0; i < kBg; ++i) if (bg_sc[i] > ms) ms = bg_sc[i];
            float zm = std::exp(s_dup - ms);
            for (int d = 0; d < kDh; ++d) out_m[d] = zm * v_dup[d];
            for (int i = 0; i < kBg; ++i) {
                const float w = std::exp(bg_sc[i] - ms);
                zm += w;
                for (int d = 0; d < kDh; ++d) out_m[d] += w * v_bg[i][d];
            }
            for (int d = 0; d < kDh; ++d) out_m[d] /= zm;
        };
        float out_with_logm[kDh], out_no_logm[kDh];
        eval_merged(true, out_with_logm);
        eval_merged(false, out_no_logm);
        double err_with = 0.0, err_no = 0.0;
        for (int d = 0; d < kDh; ++d) {
            err_with = std::max(err_with, std::abs(static_cast<double>(out_with_logm[d]) - out_exact[d]));
            err_no   = std::max(err_no,   std::abs(static_cast<double>(out_no_logm[d])   - out_exact[d]));
        }
        require(err_with < 1e-6, "AsymKV +log(M) bias must give exact softmax mass conservation!");
        require(err_no > 0.05,   "Omitting +log(M) bias must fail mass conservation (sanity check)!");

        // Also test pool.merge_entries_into() directly in Q8/Q4 K8V4!
        qc::AsymKvGistPool pool_m;
        pool_m.init(/*n_layer=*/1, /*n_head_kv=*/1, kDh, /*k8v4=*/true,
                    /*n_anchor=*/0, /*n_gist=*/16, /*n_recalled=*/0, /*n_recent=*/1);
        for (int i = 0; i < kDup; ++i) pool_m.append_token(0, i, k_dup, v_dup);
        pool_m.append_token(0, kDup, k_bg[0].data(), v_bg[0].data());
        require(std::abs(pool_m.total_conserved_mass(0) - static_cast<double>(kDup + 1)) < 1e-6,
                "AsymKvGistPool mass conservation failed on small merge!");
        std::printf("  [7a] PASS (+log(M=16) softmax conservation max_err=%.2e vs no_bias=%.4f)\n",
                    err_with, err_no);
    }

    // 7b. Full 10-Layer Qwen4-35B-A3B Fixed-RAM Pool + 4,000,000-Token Continuous Stream!
    {
        qc::AsymKvGistPool pool4m;
        pool4m.init(kLayers, kHkv, kDh, /*k8v4=*/true,
                    qc::AsymKvGistPool::kDefaultAnchor,   // 512
                    qc::AsymKvGistPool::kDefaultGist,     // 1,024
                    qc::AsymKvGistPool::kDefaultRecalled, // 1,024
                    qc::AsymKvGistPool::kDefaultRecent);  // 2,048 -> 4,608 total/layer!

        const size_t ram_init = pool4m.ram_bytes();
        const double kv_mib   = static_cast<double>(pool4m.kv_payload_bytes()) / 1048576.0;
        const double tot_mib  = static_cast<double>(ram_init) / 1048576.0;
        require(pool4m.total_slots() == 4608, "expected 4,608 fixed slots/layer");
        require(tot_mib <= 40.0, "10-layer Qwen4 AsymKV resident RAM must be <= 40 MiB!");

        // Pre-build a 64-pattern ring of realistic quantized Pre-RoPE K8V4 tokens so 4M stream
        // measures PURE pool ingestion + adjacent-pair compaction overhead without RNG noise!
        constexpr int kPat = 64;
        constexpr int kNb  = kDh / 32;
        std::vector<qc::BlockQ8_0> pat_k(static_cast<size_t>(kPat) * kHkv * kNb);
        std::vector<qc::BlockQ4_0> pat_v(static_cast<size_t>(kPat) * kHkv * kNb);
        alignas(64) float kf[kDh], vf[kDh];
        uint64_t rng = 0x4000000ULL;
        for (int p = 0; p < kPat; ++p) {
            for (int hk = 0; hk < kHkv; ++hk) {
                float ss = 0.0f;
                for (int d = 0; d < kDh; ++d) {
                    const uint64_t r = splitmix64(rng);
                    kf[d] = (static_cast<float>(static_cast<int32_t>(r & 0xFFFFu) - 32768) / 32768.0f);
                    vf[d] = (static_cast<float>(static_cast<int32_t>((r >> 16) & 0xFFFFu) - 32768) / 32768.0f) * 0.5f;
                    ss += kf[d] * kf[d];
                }
                const float inv = 1.0f / std::sqrt(ss + 1e-6f);
                for (int d = 0; d < kDh; ++d) kf[d] *= inv;
                const size_t off = (static_cast<size_t>(p) * kHkv + static_cast<size_t>(hk)) * kNb;
                qc::quantize_q8_0(kf, pat_k.data() + off, kDh);
                qc::quantize_q4_0(vf, pat_v.data() + off, kDh);
            }
        }

        constexpr int64_t kStreamTokens = 4000000;
        const auto t0 = std::chrono::steady_clock::now();
        for (int64_t t = 0; t < kStreamTokens; ++t) {
            const int pat = static_cast<int>((t >> 2) & (kPat - 1)); // topic clusters of 4 tokens
            const size_t off = static_cast<size_t>(pat) * kHkv * kNb;
            pool4m.append_token_q(0, t, pat_k.data() + off, pat_v.data() + off);
        }
        const double stream_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const double us_per_tok = (stream_ms * 1000.0) / static_cast<double>(kStreamTokens);

        const auto st = pool4m.stats();
        const double mass_sum = pool4m.total_conserved_mass(0);
        require(pool4m.ram_bytes() == ram_init, "AsymKV resident RAM MUST remain 100% flat across 4M tokens!");
        require(std::abs(mass_sum - static_cast<double>(kStreamTokens)) < 1.0,
                "AsymKV total token mass MUST equal 4,000,000 exactly!");
        require(pool4m.anchor_count(0) == 512 && pool4m.recent_count(0) == 2048 &&
                pool4m.gist_count(0) <= 1024 && pool4m.gist_count(0) >= 768,
                "unexpected resident bucket counts after 4M stream!");

        // Verify strict chronological ordering across all surviving gist centroids!
        int64_t prev_pos = -1;
        float max_mass = 0.0f;
        for (int i = 0; i < pool4m.gist_count(0); ++i) {
            const auto & gm = pool4m.gist_meta(0, i);
            require(gm.logical_pos >= prev_pos, "gist centroids lost chronological ordering!");
            require(gm.mass >= 1.0f && std::isfinite(gm.log_mass), "invalid gist mass/log_mass!");
            prev_pos = gm.logical_pos;
            if (gm.mass > max_mass) max_mass = gm.mass;
        }

        // Inject a recalled episodic needle at 4M tokens (sharp retrieval logit > log(4M) ~ 15.2!)
        // Note: gist centroids carry +log(M) mass bias (total mass ~ 4M -> log_sum_exp ~ 15.2),
        // so a strong semantic match needs score > 22 to dominate the 4M-token background!
        alignas(64) float q_pre[kDh], k_rec[kHkv * kDh], v_rec[kHkv * kDh], attn_out[kDh];
        for (int d = 0; d < kDh; ++d) {
            q_pre[d] = std::sin(static_cast<float>(d) * 0.17f) * 1.4f;
            v_rec[d] = std::cos(static_cast<float>(d) * 0.11f) * 1.5f;
            k_rec[d] = q_pre[d] * 1.6f;
            k_rec[kDh + d] = k_rec[d];
            v_rec[kDh + d] = v_rec[d];
        }
        require(pool4m.push_recalled(0, 1234567, k_rec, v_rec, 1.0f), "push_recalled failed");

        qc::PreRopeFrameRotator rot;
        rot.init(kNrot, 10000000.0f, pool4m.total_slots());
        const auto ta0 = std::chrono::steady_clock::now();
        pool4m.attend_bounded_frame_1q(0, 0, q_pre, rot, attn_out);
        const double attn_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ta0).count();
        for (int d = 0; d < kDh; ++d) require(std::isfinite(attn_out[d]), "4M attend_bounded_frame produced NaN/Inf!");
        double dot_r = 0, na = 0, nr = 0;
        for (int d = 0; d < kDh; ++d) { dot_r += attn_out[d] * v_rec[d]; na += attn_out[d] * attn_out[d]; nr += v_rec[d] * v_rec[d]; }
        const double rec_cos = dot_r / std::sqrt(na * nr);
        require(rec_cos > 0.95, "4M bounded-frame recalled needle attention recovery failed!");
        pool4m.clear_recalled(0);

        std::printf("  [7b] PASS (4M stream -> FLAT RAM=%.2f MiB [KV=%.2f MiB + meta=%.2f MiB] for 10L Qwen4 K8V4)\n",
                    tot_mib, kv_mib, static_cast<double>(st.meta_bytes) / 1048576.0);
        std::printf("       mass=%.0f/4000000 (exact!), compactions=%llu, merges=%llu, gist=%d/1024 (max_M=%.0f)\n",
                    mass_sum, static_cast<unsigned long long>(st.compactions),
                    static_cast<unsigned long long>(st.pairs_merged), pool4m.gist_count(0), max_mass);
        std::printf("       amortized ingest+compact=%.3f us/tok (4M in %.1f ms), attend_4608_1q=%.1f us, rec_cos=%.4f\n",
                    us_per_tok, stream_ms, attn_us, rec_cos);
    }
}

void test_v32_elastic_hot_pool_rebalancer(qc::ThreadPool & pool) {
    std::printf("[test 8] MFlashKV v3.2 Closed-Loop Online Elastic Hot-Pool Rebalancer (0-ULP + 0 extra RAM)...\n");
    constexpr int kLayers = 4;
    constexpr int kN      = 2560; // 160 blocks/layer
    constexpr int kMaxCtx = 4096;
    constexpr int kHkv    = 2;
    constexpr int kDh     = 256;
    constexpr int kNb     = kDh / 32;
    constexpr int kHotBlk = 48;   // 192 total slots across 4 layers (floor = 26, ceil = 96)

    const std::string spill_dir = qc::qc_temp_dir() + "/test_mflash_elastic_" + std::to_string(::getpid());
    ::mkdir(spill_dir.c_str(), 0700);

    {
    qc::MFlashKvStore st;
    st.init(kLayers, kMaxCtx, kHkv, kDh, /*k8v4=*/true, kHotBlk, spill_dir, "", /*k_q4=*/false, /*elastic_hint=*/true);
    const size_t max_ram_init = st.max_ram_bytes();

    std::vector<float> kf(kDh), vf(kDh);
    std::vector<qc::BlockQ8_0> ref_k(static_cast<size_t>(kLayers) * kN * kHkv * kNb);
    std::vector<qc::BlockQ4_0> ref_v4(static_cast<size_t>(kLayers) * kN * kHkv * kNb);
    auto ref_off = [&](int l, int t, int hk) -> size_t {
        return ((static_cast<size_t>(l) * kN + static_cast<size_t>(t)) * kHkv + static_cast<size_t>(hk)) * kNb;
    };

    for (int l = 0; l < kLayers; ++l) {
        for (int t = 0; t < kN; ++t) {
            const int32_t s = st.prepare_write_token(l, t);
            for (int hk = 0; hk < kHkv; ++hk) {
                gen_kv_vec(l, t, hk, kDh, 0xCAFE1234ULL, kf.data(), vf.data());
                st.write_kv_in_slot(l, s, t, hk, kf.data(), vf.data());
                const size_t idx = ref_off(l, t, hk);
                qc::quantize_q8_0(kf.data(), ref_k.data() + idx, kDh);
                qc::quantize_q4_0(vf.data(), ref_v4.data() + idx, kDh);
            }
        }
    }

    // Skewed workload: L0/L1 are sharp (only 12 hot blocks -> 0 misses!), while L2/L3 are diffuse
    // retrieval layers cycling across 56 distinct historical blocks (causes heavy misses at hot=48!).
    std::vector<int> req;
    for (int step = 0; step < 96; ++step) {
        for (int l = 0; l < kLayers; ++l) {
            req.clear();
            req.push_back(0);
            req.push_back(1);
            if (l < 2) {
                for (int b = 4; b < 14; ++b) req.push_back(b);
            } else {
                // Rotating window of 24 blocks over a 58-block working set -> misses until hot_blocks grows >= 60!
                const int base = 10 + ((step * 7) % 34);
                for (int i = 0; i < 24; ++i) req.push_back(base + i);
            }
            st.prefetch_blocks(l, req.data(), static_cast<int>(req.size()), &pool);
        }
        st.maybe_rebalance(/*stride_steps=*/4);
    }

    const auto stats = st.stats();
    require(stats.rebalance_transfers > 0, "Elastic rebalancer must transfer slots under skewed layer entropy!");
    require(st.max_ram_bytes() == max_ram_init, "Elastic rebalancer must use ZERO extra RAM!");
    const int sum_hot = st.hot_blocks_for_layer(0) + st.hot_blocks_for_layer(1) +
                        st.hot_blocks_for_layer(2) + st.hot_blocks_for_layer(3);
    require(sum_hot == kLayers * kHotBlk, "Total hot slots across layers must be strictly conserved!");
    require(st.hot_blocks_for_layer(2) > kHotBlk || st.hot_blocks_for_layer(3) > kHotBlk,
            "Diffuse retrieval layers L2/L3 must gain slots!");
    require(st.hot_blocks_for_layer(0) >= 26 && st.hot_blocks_for_layer(1) >= 26,
            "Anti-starvation floor must protect sharp layers L0/L1!");

    // Exhaustive 0-ULP bit-exact verification across ALL 4 layers x 2,560 tokens after slot migration!
    const int n_blks = (kN + 15) >> 4;
    for (int l = 0; l < kLayers; ++l) {
        const int step_b = std::max(1, st.hot_blocks_for_layer(l));
        for (int b0 = 0; b0 < n_blks; b0 += step_b) {
            const int b1 = std::min(n_blks, b0 + step_b);
            st.prefetch_block_range(l, b0, b1, &pool);
            const int t0 = b0 << 4;
            const int t1 = std::min(kN, b1 << 4);
            for (int t = t0; t < t1; ++t) {
                for (int hk = 0; hk < kHkv; ++hk) {
                    const size_t idx = ref_off(l, t, hk);
                    require(std::memcmp(st.k_ptr_resident(l, t, hk), ref_k.data() + idx, kNb * sizeof(qc::BlockQ8_0)) == 0,
                            "elastic post-migration K bit-exact mismatch");
                    require(std::memcmp(st.v4_ptr_resident(l, t, hk), ref_v4.data() + idx, kNb * sizeof(qc::BlockQ4_0)) == 0,
                            "elastic post-migration V4 bit-exact mismatch");
                }
            }
        }
    }
    std::printf("  PASS (transfers=%llu, hot=[%d,%d,%d,%d], sum=%d exact, 0 extra RAM, 0-ULP bit-exact)\n",
                static_cast<unsigned long long>(stats.rebalance_transfers),
                st.hot_blocks_for_layer(0), st.hot_blocks_for_layer(1),
                st.hot_blocks_for_layer(2), st.hot_blocks_for_layer(3), sum_hot);
    }
    ::rmdir(spill_dir.c_str());
}

void test_k4v4_stride_simd_and_eviction(qc::ThreadPool & pool) {
    std::printf("[9/9] Testing Native K4V4 (12 KiB 3x4KiB stride, dot_q4_0_q8_0_nb_4q SIMD parity, 0-ULP eviction)...\n");
    constexpr int kLayers = 2, kHkv = 2, kDh = 256, kNb = kDh / 32;
    constexpr int kToks = 1024, kHot = 24;
    const size_t stride_k4v4 = qc::MFlashKvStore::compute_block_stride_bytes(kHkv, kDh, /*k8v4=*/true, /*k_q4=*/true);
    const size_t stride_k8v4 = qc::MFlashKvStore::compute_block_stride_bytes(kHkv, kDh, /*k8v4=*/true, /*k_q4=*/false);
    require(stride_k4v4 == 12288u, "K4V4 stride on Qwen4 geometry must be 12288 B (3x4KiB)");
    require(stride_k8v4 == 16384u, "K8V4 stride on Qwen4 geometry must be 16384 B (4x4KiB)");

    const std::string spill_dir = qc::qc_temp_dir() + "/test_mflash_k4v4_" + std::to_string(::getpid());
    ::mkdir(spill_dir.c_str(), 0700);
    {
    qc::MFlashKvStore st;
    st.init(kLayers, 2048, kHkv, kDh, /*k8v4=*/true, kHot, spill_dir, "", /*k_q4=*/true);
    require(st.k4v4() && st.block_stride_bytes() == 12288u, "MFlashKvStore K4V4 init mismatch");

    std::vector<qc::BlockQ4_0> ref_k4(static_cast<size_t>(kLayers) * kToks * kHkv * kNb);
    std::vector<qc::BlockQ4_0> ref_v4(static_cast<size_t>(kLayers) * kToks * kHkv * kNb);
    auto ref_off = [&](int l, int t, int hk) -> size_t {
        return ((static_cast<size_t>(l) * kToks + static_cast<size_t>(t)) * kHkv + static_cast<size_t>(hk)) * kNb;
    };
    uint64_t rng = 0x4B345634ULL;
    float kf[kDh], vf[kDh];
    for (int t = 0; t < kToks; ++t) {
        for (int l = 0; l < kLayers; ++l) {
            const int32_t s = st.prepare_write_token(l, t);
            for (int hk = 0; hk < kHkv; ++hk) {
                for (int d = 0; d < kDh; ++d) {
                    kf[d] = (static_cast<float>(static_cast<int32_t>(splitmix64(rng) & 0xFFFFu) - 32768) / 8192.0f);
                    vf[d] = (static_cast<float>(static_cast<int32_t>(splitmix64(rng) & 0xFFFFu) - 32768) / 8192.0f);
                }
                st.write_kv_in_slot(l, s, t, hk, kf, vf);
                qc::quantize_q4_0(kf, ref_k4.data() + ref_off(l, t, hk), kDh);
                qc::quantize_q4_0(vf, ref_v4.data() + ref_off(l, t, hk), kDh);
            }
        }
    }
    // Reload early evicted blocks and verify 0-ULP K4 & V4 + SIMD dot_q4_0_q8_0_nb_4q vs exact scalar!
    alignas(64) float qf[4][kDh];
    alignas(64) qc::BlockQ8_0 qq[4][kNb];
    float dq[4][kNb];
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDh));
    for (int q = 0; q < 4; ++q) {
        for (int d = 0; d < kDh; ++d) qf[q][d] = static_cast<float>(static_cast<int32_t>(splitmix64(rng) & 0xFFFFu) - 32768) / 16384.0f;
        qc::quantize_q8_0(qf[q], qq[q], kDh);
        for (int b = 0; b < kNb; ++b) dq[q][b] = qc::fp16_to_fp32(qq[q][b].d) * scale;
    }
    int blks[4] = {0, 1, 15, 31};
    double max_err = 0.0;
    for (int l = 0; l < kLayers; ++l) {
        st.prefetch_blocks(l, blks, 4, &pool);
        for (int bi = 0; bi < 4; ++bi) {
            for (int dt = 0; dt < 16; ++dt) {
                const int t = blks[bi] * 16 + dt;
                for (int hk = 0; hk < kHkv; ++hk) {
                    const size_t idx = ref_off(l, t, hk);
                    require(std::memcmp(st.k4_ptr_resident(l, t, hk), ref_k4.data() + idx, kNb * sizeof(qc::BlockQ4_0)) == 0,
                            "K4V4 post-eviction K4 bit-exact mismatch");
                    require(std::memcmp(st.v4_ptr_resident(l, t, hk), ref_v4.data() + idx, kNb * sizeof(qc::BlockQ4_0)) == 0,
                            "K4V4 post-eviction V4 bit-exact mismatch");
                    float sc[4];
                    st.dot_k_resident_4q(l, t, hk, kNb, qq[0], qq[1], qq[2], qq[3], dq[0], dq[1], dq[2], dq[3],
                                         sc[0], sc[1], sc[2], sc[3]);
                    for (int q = 0; q < 4; ++q) {
                        double ref_s = 0.0;
                        const qc::BlockQ4_0 * k4p = ref_k4.data() + idx;
                        for (int b = 0; b < kNb; ++b) {
                            const double dk = static_cast<double>(qc::fp16_to_fp32(k4p[b].d));
                            int32_t acc = 0;
                            for (int j = 0; j < 16; ++j) {
                                acc += (static_cast<int32_t>(k4p[b].qs[j] & 0xF) - 8) * qq[q][b].qs[j] +
                                       (static_cast<int32_t>(k4p[b].qs[j] >> 4) - 8) * qq[q][b].qs[j + 16];
                            }
                            ref_s += static_cast<double>(acc) * dk * static_cast<double>(dq[q][b]);
                        }
                        max_err = std::max(max_err, std::fabs(static_cast<double>(sc[q]) - ref_s));
                    }
                }
            }
        }
    }
    require(max_err < 1e-5, "dot_q4_0_q8_0_nb_4q SIMD vs scalar mismatch!");
    std::printf("  PASS (stride=12288 B [-25%% vs K8V4], 0-ULP eviction reload, dot_q4_4q max_err=%.2e)\n", max_err);
    }
    ::rmdir(spill_dir.c_str());
}

void test_ram_aware_hot_pool_auto_sizing() {
    std::printf("[test 10] Tarkh v2.5 RAM-aware zero-write SSD hot-pool auto-sizer...\n");
    constexpr uint64_t kGiB = 1ULL << 30;
    const size_t q4_stride  = qc::MFlashKvStore::compute_block_stride_bytes(2, 256, /*k8v4=*/true, /*k_q4=*/true);
    const size_t mc5_stride = qc::MFlashKvStore::compute_block_stride_bytes(2, 128, /*k8v4=*/true, /*k_q4=*/true);
    require(q4_stride == 12288u, "Qwen4 K4V4 stride must be 12,288 B");
    require(mc5_stride == 8192u, "MiniCPM5 K4V4 stride must be 8,192 B");

    // 1. 12 GB Android/iOS phone stays strictly lean (512 blocks = 60 MiB) to guard kswapd/Jetsam.
    const int s24u = qc::MFlashKvStore::compute_ram_aware_hot_blocks(
        10, 131072, q4_stride, 512, 12ULL * kGiB, 7ULL * kGiB, 8ULL * kGiB, /*is_mobile_os=*/true);
    require(s24u == 512, "12 GB mobile must stay at base 512 hot blocks");

    // 2. 8 GB Raspberry Pi 5 stays strictly lean (512 blocks).
    const int pi5_8g = qc::MFlashKvStore::compute_ram_aware_hot_blocks(
        10, 131072, q4_stride, 512, 8ULL * kGiB, 6ULL * kGiB, 4ULL * kGiB, /*is_mobile_os=*/false);
    require(pi5_8g == 512, "8 GB SBC must stay at base 512 hot blocks");

    // 3. 16 GB flagship phone scales gently up to 256 MiB cap (2,176 blks/L = 34.8K zero-write).
    const int mob_16g = qc::MFlashKvStore::compute_ram_aware_hot_blocks(
        10, 131072, q4_stride, 512, 16ULL * kGiB, 10ULL * kGiB, 8ULL * kGiB, /*is_mobile_os=*/true);
    require(mob_16g == 2176, "16 GB mobile flagship must scale to 2,176 blks/L (~255 MiB)");

    // 4. 16 GB Raspberry Pi 5 / 16 GB Mac scales up to 512 MiB cap:
    //    - Qwen4 K4V4: 4,352 blks/L = 69,632 tok (>64K 0-write SSD!)
    //    - MiniCPM5 K4V4: 2,304 blks/L = 36,864 tok (>32K 0-write SSD!)
    const int pi5_16g_q4 = qc::MFlashKvStore::compute_ram_aware_hot_blocks(
        10, 131072, q4_stride, 512, 16ULL * kGiB, 12ULL * kGiB, 8ULL * kGiB, /*is_mobile_os=*/false);
    require(pi5_16g_q4 == 4352, "16 GB Pi 5 Qwen4 K4V4 must scale to 4,352 blks/L (>64K 0-write)");
    const int pi5_16g_mc5 = qc::MFlashKvStore::compute_ram_aware_hot_blocks(
        28, 131072, mc5_stride, 512, 16ULL * kGiB, 12ULL * kGiB, 4ULL * kGiB, /*is_mobile_os=*/false);
    require(pi5_16g_mc5 == 2304, "16 GB Pi 5 MiniCPM5 K4V4 must scale to 2,304 blks/L (>32K 0-write)");

    // 5. 32 GB Desktop / Workstation scales up to 1024 MiB cap (8,704 blks/L = 139.2K >128K 0-write).
    const int pc_32g_q4 = qc::MFlashKvStore::compute_ram_aware_hot_blocks(
        10, 262144, q4_stride, 512, 32ULL * kGiB, 24ULL * kGiB, 8ULL * kGiB, /*is_mobile_os=*/false);
    require(pc_32g_q4 == 8704, "32 GB Desktop Qwen4 K4V4 must scale to 8,704 blks/L (>128K 0-write)");

    // 6. Heavy RAM pressure on 16 GB host (safe_usable <= 3.5 GiB) falls back cleanly to base.
    const int pressured = qc::MFlashKvStore::compute_ram_aware_hot_blocks(
        10, 131072, q4_stride, 512, 16ULL * kGiB, 3ULL * kGiB, 8ULL * kGiB, /*is_mobile_os=*/false);
    require(pressured == 512, "RAM-pressured host must fall back to base 512 blocks");

    // 7. Short max_ctx clamps cleanly below base without over-reserving virtual slots.
    const int short_ctx = qc::MFlashKvStore::compute_ram_aware_hot_blocks(
        10, 4096, q4_stride, 512, 32ULL * kGiB, 24ULL * kGiB, 8ULL * kGiB, /*is_mobile_os=*/false);
    require(short_ctx == 256, "Short 4K max_ctx must clamp to 256 blocks");

    std::printf("  PASS (12G mob=%d, 8G Pi=%d, 16G mob=%d, 16G Pi Q4=%d [69.6K] / MC5=%d [36.8K], 32G PC Q4=%d [139.2K])\n",
                s24u, pi5_8g, mob_16g, pi5_16g_q4, pi5_16g_mc5, pc_32g_q4);
}

} // namespace

int main() {
    qc::ThreadPool pool(4);
    test_geometry_and_zero_io_hot_path();
    test_heavy_eviction_and_roundtrip(/*k8v4=*/true, pool);
    test_heavy_eviction_and_roundtrip(/*k8v4=*/false, pool);
    test_binkv_block16_needle_and_parallel(pool);
    test_truncate_and_partial_restore(pool);
    test_e1_prerope_parity_and_latency();
    test_e1_bounded_frame_512k_1m();
    test_e3_asymkv_4m_fixed_ram_and_mass_conservation();
    test_v32_elastic_hot_pool_rebalancer(pool);
    test_k4v4_stride_simd_and_eviction(pool);
    test_ram_aware_hot_pool_auto_sizing();
    std::printf("\nALL MFlashKvStore + Block-16 BinKV + MFlashKV-Edge v3.2 (E1/E3/Elastic/K4V4/RAM-Aware) TESTS PASSED!\n");
    return 0;
}
