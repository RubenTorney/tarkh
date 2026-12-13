// SPDX-License-Identifier: Apache-2.0
// Standalone 0-ULP bit-exact unit test suite for qc::MFlashKvStore (TARKH-MFlashKV-Edge).

#include "mflash_kv.hpp"
#include "tarkh_binkv.hpp"

#include <cassert>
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

    const std::string spill_dir = "/tmp/test_mflash_spill_" + std::to_string(::getpid()) + (k8v4 ? "_k8v4" : "_q8");
    ::mkdir(spill_dir.c_str(), 0700);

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
    require(count_dir_entries(spill_dir) == 0, "unlinked spill file must leave ZERO visible files in spill_dir!");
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
    const std::string snap_path = "/tmp/test_mflash_snap_" + std::to_string(::getpid()) + ".bin";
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

} // namespace

int main() {
    qc::ThreadPool pool(4);
    test_geometry_and_zero_io_hot_path();
    test_heavy_eviction_and_roundtrip(/*k8v4=*/true, pool);
    test_heavy_eviction_and_roundtrip(/*k8v4=*/false, pool);
    test_binkv_block16_needle_and_parallel(pool);
    test_truncate_and_partial_restore(pool);
    std::printf("\nALL MFlashKvStore + Block-16 BinKV TESTS PASSED!\n");
    return 0;
}
