#include "batch_kernels.hpp"
#include "bpe.hpp"
#include "http_server.hpp"
#include "inkling2_selfspec.hpp"
#include "kernels.hpp"
#include "kv_store.hpp"
#include "minicpm5.hpp"
#include "speculate.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static bool near(float a, float b, float tol = 1e-3f) {
    return std::fabs(a - b) <= tol + tol * std::fabs(b);
}

int main() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    // 1) Test quantize_q8_0 + dot_q8_0_f32_1r + accum_q8_0_v
    constexpr int D = 128;
    float q[D], k[D], v[D];
    for (int i = 0; i < D; ++i) { q[i] = dist(rng); k[i] = dist(rng); v[i] = dist(rng); }
    qc::BlockQ8_0 kq[D / 32], vq[D / 32];
    qc::quantize_q8_0(k, kq, D);
    qc::quantize_q8_0(v, vq, D);
    float ref_qk = 0.0f;
    for (int b = 0; b < D / 32; ++b) {
        float dk = qc::fp16_to_fp32(kq[b].d);
        for (int j = 0; j < 32; ++j) ref_qk += kq[b].qs[j] * dk * q[b * 32 + j];
    }
    float got_qk = qc::dot_q8_0_f32_1r(D, kq, q);
    assert(near(got_qk, ref_qk, 1e-4f));

    float acc[D] = {}, acc_ref[D] = {};
    qc::accum_q8_0_v(acc, vq, D, 0.75f);
    for (int b = 0; b < D / 32; ++b) {
        float dv = 0.75f * qc::fp16_to_fp32(vq[b].d);
        for (int j = 0; j < 32; ++j) acc_ref[b * 32 + j] += vq[b].qs[j] * dv;
    }
    for (int i = 0; i < D; ++i) assert(near(acc[i], acc_ref[i], 1e-5f));

    // 2) Test Q2_0 4-row kernel exactness vs scalar reference
    constexpr int N = 256;
    float x[N];
    for (int i = 0; i < N; ++i) x[i] = dist(rng);
    qc::BlockQ8_0 xq8[N / 32];
    qc::quantize_q8_0(x, xq8, N);

    qc::BlockQ2_0 wq2[4][N / 64];
    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < N / 64; ++i) {
            wq2[r][i].d = qc::fp32_to_fp16(0.25f * (r + 1));
            for (int b = 0; b < 16; ++b) wq2[r][i].qs[b] = static_cast<uint8_t>(rng() & 0xFF);
        }
    }
    float got_q2[4];
    qc::dot_q2_0_q8_0_4r(N, got_q2, wq2[0], wq2[1], wq2[2], wq2[3], xq8);
    qc::PreQ8_0_64 pre_x[N / 64];
    qc::prepare_q8_0_64(xq8, pre_x, N);
    float got_q2_pre[4];
    qc::dot_q2_0_pre_4r(N, got_q2_pre, wq2[0], wq2[1], wq2[2], wq2[3], pre_x);
    qc::TensorInfo ti_q2;
    ti_q2.ne[0] = N; ti_q2.ne[1] = 4; ti_q2.type = qc::TensorType::Q2_0;
    ti_q2.data = reinterpret_cast<const uint8_t *>(wq2);
    qc::PackedQ4_0 pq2;
    pq2.allocate(4, N, 64);
    pq2.pack_row_group(ti_q2, 0);
    float got_q2_pack[4];
    qc::matvec_packed_q2_0_pre(pq2, 0, 4, pre_x, got_q2_pack);
    for (int r = 0; r < 4; ++r) {
        float ref = 0.0f;
        for (int i = 0; i < N / 64; ++i) {
            float dx = qc::fp16_to_fp32(wq2[r][i].d);
            for (int k2 = 0; k2 < 2; ++k2) {
                int si = 0;
                for (int b = 0; b < 8; ++b) {
                    uint8_t qv = wq2[r][i].qs[k2 * 8 + b];
                    for (int t = 0; t < 4; ++t) {
                        si += (int((qv >> (2 * t)) & 3) - 1) * xq8[2 * i + k2].qs[b * 4 + t];
                    }
                }
                ref += si * dx * qc::fp16_to_fp32(xq8[2 * i + k2].d);
            }
        }
        if (!near(got_q2[r], ref, 1e-4f) || !near(got_q2_pre[r], ref, 1e-4f) || !near(got_q2_pack[r], ref, 1e-4f)) {
            std::fprintf(stderr, "Q2_0 mismatch row %d: got=%f pre=%f pack=%f ref=%f\n", r, got_q2[r], got_q2_pre[r], got_q2_pack[r], ref);
            return 1;
        }
    }

    // 3) Test PackedQ4_0 exactness vs raw Q4_0
    qc::BlockQ4_0 wq4[4][N / 32];
    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < N / 32; ++i) {
            wq4[r][i].d = qc::fp32_to_fp16(0.15f * (r + 1));
            for (int b = 0; b < 16; ++b) wq4[r][i].qs[b] = static_cast<uint8_t>(rng() & 0xFF);
        }
    }
    qc::TensorInfo ti;
    ti.ne[0] = N; ti.ne[1] = 4; ti.type = qc::TensorType::Q4_0;
    ti.data = reinterpret_cast<const uint8_t *>(wq4);
    qc::PackedQ4_0 packed;
    packed.allocate(4, N);
    packed.pack_row_group(ti, 0);
    float raw_out[4], pack_out[4];
    qc::dot_q4_0_q8_0_4r(N, raw_out, wq4[0], wq4[1], wq4[2], wq4[3], xq8);
    qc::matvec_packed_q4_0(packed, 0, 4, xq8, pack_out);
    for (int r = 0; r < 4; ++r) {
        if (!near(raw_out[r], pack_out[r], 1e-4f)) {
            std::fprintf(stderr, "PackedQ4_0 mismatch row %d: raw=%f pack=%f\n", r, raw_out[r], pack_out[r]);
            return 1;
        }
    }

    // 4) Test IQ1_XS and IQ1_XXS 4-row vs 1-row scalar reference
    qc::BlockQ8_K xq8k[N / 256];
    qc::quantize_q8_K(x, xq8k, N);
    qc::BlockIQ1_XS wxs[4][N / 256];
    qc::BlockIQ1_XXS wxxs[4][N / 256];
    for (int r = 0; r < 4; ++r) {
        wxs[r][0].d = qc::fp32_to_fp16(0.3f * (r + 1));
        wxxs[r][0].d = qc::fp32_to_fp16(0.3f * (r + 1));
        for (int b = 0; b < 32; ++b) { wxs[r][0].qs[b] = rng() & 0xFF; wxxs[r][0].qs[b] = rng() & 0xFF; }
        for (int b = 0; b < 8; ++b) { wxs[r][0].qh[b] = rng() & 0xFF; wxxs[r][0].qh[b] = rng() & 0xFF; }
        for (int b = 0; b < 4; ++b) wxs[r][0].sc[b] = rng() & 0xFF;
    }
    float out_xs[4], out_xs2[2], out_xxs[4];
    qc::dot_iq1_xs_q8_K_4r(N, out_xs, wxs[0], wxs[1], wxs[2], wxs[3], xq8k);
    qc::dot_iq1_xs_q8_K_2r(N, out_xs2, wxs[0], wxs[1], xq8k);
    qc::dot_iq1_xxs_q8_K_4r(N, out_xxs, wxxs[0], wxxs[1], wxxs[2], wxxs[3], xq8k);
    for (int r = 0; r < 4; ++r) {
        assert(near(out_xs[r], qc::dot_iq1_xs_q8_K_1r(N, wxs[r], xq8k), 1e-4f));
        assert(near(out_xxs[r], qc::dot_iq1_xxs_q8_K_1r(N, wxxs[r], xq8k), 1e-4f));
    }
    assert(near(out_xs2[0], out_xs[0], 1e-4f) && near(out_xs2[1], out_xs[1], 1e-4f));

    // 4b) Test specialized matvec_q8_0_k64 & matvec_q4_0_k64 vs scalar reference
    qc::BlockQ8_0 wq8_64[8][2];
    qc::BlockQ4_0 wq4_64[8][2];
    for (int r = 0; r < 8; ++r) {
        for (int b = 0; b < 2; ++b) {
            wq8_64[r][b].d = qc::fp32_to_fp16(0.1f * (r + 1));
            wq4_64[r][b].d = qc::fp32_to_fp16(0.1f * (r + 1));
            for (int j = 0; j < 32; ++j) wq8_64[r][b].qs[j] = static_cast<int8_t>((rng() % 255) - 127);
            for (int j = 0; j < 16; ++j) wq4_64[r][b].qs[j] = static_cast<uint8_t>(rng() & 0xFF);
        }
    }
    float out_q8_64[8] = {}, out_q4_64[8] = {};
    qc::matvec_q8_0_k64(reinterpret_cast<const uint8_t *>(wq8_64), sizeof(wq8_64[0]), 0, 8, xq8, out_q8_64);
    qc::matvec_q4_0_k64(reinterpret_cast<const uint8_t *>(wq4_64), sizeof(wq4_64[0]), 0, 8, xq8, out_q4_64);
    for (int r = 0; r < 8; ++r) {
        float ref8 = qc::dot_q8_0_q8_0_1r(64, wq8_64[r], xq8);
        float ref4 = qc::dot_q4_0_q8_0_1r(64, wq4_64[r], xq8);
        if (!near(out_q8_64[r], ref8, 1e-4f) || !near(out_q4_64[r], ref4, 1e-4f)) {
            std::fprintf(stderr, "matvec_k64 mismatch row %d\n", r);
            return 1;
        }
    }

    // 5) Test JSON parser + UTF-8 escaping
    qc::Json j;
    qc::JsonParser jp(R"({"stream":true,"temperature":0.5,"messages":[{"role":"user","content":"Caf\u00e9 \ud83d\ude80"}]})");
    assert(jp.parse(j));
    assert(j.get("stream")->as_bool() == true);
    assert(std::fabs(j.get("temperature")->as_num() - 0.5) < 1e-6);
    assert(j.get("messages")->arr[0].get("content")->as_str() == "Café 🚀");

    // 6) Test PagedKvStore lazy allocation + NAND spill + save/restore roundtrip
    {
#if defined(__ANDROID__)
        const char * spill_dir = "/data/local/tmp/qc_test_spill";
        const char * kv_bin    = "/data/local/tmp/qc_test_kv.bin";
#else
        const char * spill_dir = "/tmp/qc_test_spill";
        const char * kv_bin    = "/tmp/qc_test_kv.bin";
#endif
        qc::PagedKvStore kv1, kv2;
        std::vector<bool> swa = {true, false}; // 1 SWA (cap 1024), 1 FULL (cap 4096)
        kv1.init(2, swa, 4096, 1024, 8, 128, spill_dir, /*ram_hot_tokens=*/512);
        assert(kv1.ram_bytes() == 0 && kv1.spill_bytes() == 0); // 100% lazy at startup!
        // Write 1200 tokens -> layer 0 wraps SWA 1024 (RAM), layer 1 uses 1 RAM page + 2 spill pages!
        for (int pos = 0; pos < 1200; ++pos) {
            for (int il = 0; il < 2; ++il) {
                int slot = pos % kv1.cap(il);
                kv1.ensure_slot(il, slot);
                auto * kp = kv1.k_ptr(il, slot, pos & 7);
                auto * vp = kv1.v_ptr(il, slot, pos & 7);
                kp[0].d = static_cast<uint16_t>(pos + il * 10000);
                vp[0].d = static_cast<uint16_t>(pos ^ 0x5A5A);
            }
        }
        assert(kv1.ram_bytes() > 0 && kv1.spill_bytes() > 0);
        FILE * fp = std::fopen(kv_bin, "wb");
        assert(fp && kv1.save_active(fp, 1200));
        std::fclose(fp);

        kv2.init(2, swa, 4096, 1024, 8, 128, spill_dir, 512);
        fp = std::fopen(kv_bin, "rb");
        assert(fp && kv2.restore_active(fp, 1200));
        std::fclose(fp);
        std::remove(kv_bin);
        // Verify bit-exact restoration on both wrapped SWA and spilled FULL pages!
        assert(kv2.k_ptr(0, 1199 % 1024, 1199 & 7)[0].d == static_cast<uint16_t>(1199));
        assert(kv2.v_ptr(1, 1199, 1199 & 7)[0].d == static_cast<uint16_t>(1199 ^ 0x5A5A));
        assert(kv2.k_ptr(1, 600, 600 & 7)[0].d == static_cast<uint16_t>(10600));
    }

    // 7) Test multi-token batched GEMM kernels (PackedQ4_0, PackedQ2_0, Q2_0) vs single-token
    {
        float xb[4][N];
        qc::BlockQ8_0 xbq8[4][N / 32];
        qc::PreQ8_0_64 xbpre[4][N / 64];
        const qc::BlockQ8_0 * q8_ptrs[4];
        const qc::PreQ8_0_64 * pre_ptrs[4];
        float out_q4[4][4], out_q2[4][4], out_pq2[4][4];
        float * d_q4[4], * d_q2[4], * d_pq2[4];
        for (int b = 0; b < 4; ++b) {
            for (int i = 0; i < N; ++i) xb[b][i] = dist(rng);
            qc::quantize_q8_0(xb[b], xbq8[b], N);
            qc::prepare_q8_0_64(xbq8[b], xbpre[b], N);
            q8_ptrs[b] = xbq8[b];
            pre_ptrs[b] = xbpre[b];
            d_q4[b] = out_q4[b];
            d_q2[b] = out_q2[b];
            d_pq2[b] = out_pq2[b];
        }
        for (int Btest : {1, 2, 3, 4}) {
            qc::matvec_packed_q4_0_batch(packed, 0, 4, q8_ptrs, Btest, d_q4);
            qc::matvec_q2_0_pre_batch(reinterpret_cast<const uint8_t *>(wq2), sizeof(wq2[0]), N, 0, 4, pre_ptrs, Btest, d_q2);
            qc::matvec_packed_q2_0_pre_batch(pq2, 0, 4, pre_ptrs, Btest, d_pq2);
            for (int b = 0; b < Btest; ++b) {
                float ref4[4], ref2[4], refp2[4];
                qc::matvec_packed_q4_0(packed, 0, 4, xbq8[b], ref4);
                qc::matvec_q2_0_pre(reinterpret_cast<const uint8_t *>(wq2), sizeof(wq2[0]), N, 0, 4, xbpre[b], ref2);
                qc::matvec_packed_q2_0_pre(pq2, 0, 4, xbpre[b], refp2);
                for (int r = 0; r < 4; ++r) {
                    assert(near(out_q4[b][r], ref4[r], 1e-4f));
                    assert(near(out_q2[b][r], ref2[r], 1e-4f));
                    assert(near(out_pq2[b][r], refp2[r], 1e-4f));
                }
            }
        }
    }

    // 8) Test PackedQ4_0::pack_indexed_row_group (Two-Stage Hot-16k lm_head exact parity)
    {
        constexpr int n_full = 12;
        std::vector<qc::BlockQ4_0> full_q4(n_full * (N / 32));
        for (int r = 0; r < n_full; ++r) {
            for (int i = 0; i < N / 32; ++i) {
                full_q4[r * (N / 32) + i].d = qc::fp32_to_fp16(0.05f * (r + 1));
                for (int b = 0; b < 16; ++b) full_q4[r * (N / 32) + i].qs[b] = static_cast<uint8_t>(rng() & 0xFF);
            }
        }
        qc::TensorInfo ti_full;
        ti_full.ne[0] = N; ti_full.ne[1] = n_full; ti_full.type = qc::TensorType::Q4_0;
        ti_full.data = reinterpret_cast<const uint8_t *>(full_q4.data());

        const int32_t hot_ids[6] = {11, 2, 7, 0, 9, 4};
        qc::PackedQ4_0 p_hot;
        p_hot.allocate(6, N, 32);
        p_hot.pack_indexed_row_group(ti_full, 0, hot_ids, 6);
        p_hot.pack_indexed_row_group(ti_full, 1, hot_ids, 6);

        float full_out[n_full] = {};
        qc::matvec_rows(qc::TensorType::Q4_0, ti_full.data, ti_full.row_bytes(), N, 0, n_full, nullptr, xq8, nullptr, full_out);
        float hot_out[6] = {};
        qc::matvec_packed_q4_0(p_hot, 0, 6, xq8, hot_out);
        for (int i = 0; i < 6; ++i) {
            if (!near(hot_out[i], full_out[hot_ids[i]], 1e-4f)) {
                std::fprintf(stderr, "Hot-head mismatch idx %d (row %d): got=%f ref=%f\n", i, hot_ids[i], hot_out[i], full_out[hot_ids[i]]);
                return 1;
            }
        }
    }

    // 9) Test ThreadPool spin-wait grace rapid burst + idle
    {
        qc::ThreadPool pool(4);
        std::atomic<int> sum{0};
        for (int iter = 0; iter < 50; ++iter) {
            pool.begin_active();
            pool.parallel_steal(64, 8, [&](int a, int b) {
                int local = 0;
                for (int i = a; i < b; ++i) local += i;
                sum.fetch_add(local, std::memory_order_relaxed);
            });
            pool.end_active();
        }
        assert(sum.load() == 50 * (63 * 64 / 2));
    }

    // 10) Wave 8: Test Qwen4 GQA-4 SDOT FlashAttention kernels (D=256, Q8_0 K + Q8_0/Q4_0 V)
    {
        constexpr int D4 = 256;
        constexpr int NB4 = D4 / 32;
        float qf[4][D4], kf[D4], vf[D4];
        for (int i = 0; i < D4; ++i) {
            kf[i] = dist(rng);
            vf[i] = dist(rng);
            for (int h = 0; h < 4; ++h) qf[h][i] = dist(rng);
        }
        qc::BlockQ8_0 qq[4][NB4], kq4[NB4], vq8[NB4];
        qc::BlockQ4_0 vq4[NB4];
        float dq[4][NB4];
        for (int h = 0; h < 4; ++h) {
            qc::quantize_q8_0(qf[h], qq[h], D4);
            for (int b = 0; b < NB4; ++b) dq[h][b] = qc::fp16_to_fp32(qq[h][b].d);
        }
        qc::quantize_q8_0(kf, kq4, D4);
        qc::quantize_q8_0(vf, vq8, D4);
        qc::quantize_q4_0(vf, vq4, D4);

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        qc::dot_q8_0_q8_0_nb_4q(NB4, kq4, qq[0], qq[1], qq[2], qq[3],
                                dq[0], dq[1], dq[2], dq[3], s0, s1, s2, s3);
        const float s4[4] = {s0, s1, s2, s3};
        for (int h = 0; h < 4; ++h) {
            float ref = qc::dot_q8_0_q8_0_1r(D4, reinterpret_cast<const uint8_t *>(kq4), qq[h]);
            if (!near(s4[h], ref, 1e-4f)) {
                std::fprintf(stderr, "dot_q8_0_q8_0_nb_4q mismatch head %d: got=%f ref=%f\n", h, s4[h], ref);
                return 1;
            }
        }

        float w4[4] = {0.15f, 0.42f, 0.77f, 0.31f};
        float o8[4][D4] = {}, ref8[4][D4] = {};
        qc::accum_q8_0_v_4q(NB4, o8[0], o8[1], o8[2], o8[3], vq8, w4[0], w4[1], w4[2], w4[3]);
        for (int h = 0; h < 4; ++h) {
            qc::accum_q8_0_v(ref8[h], vq8, D4, w4[h]);
            for (int i = 0; i < D4; ++i) {
                if (!near(o8[h][i], ref8[h][i], 1e-5f)) {
                    std::fprintf(stderr, "accum_q8_0_v_4q mismatch h=%d i=%d: got=%f ref=%f\n", h, i, o8[h][i], ref8[h][i]);
                    return 1;
                }
            }
        }

        float o4[4][D4] = {}, ref4[4][D4] = {};
        qc::accum_q4_0_v_4q(NB4, o4[0], o4[1], o4[2], o4[3], vq4, w4[0], w4[1], w4[2], w4[3]);
        for (int h = 0; h < 4; ++h) {
            qc::accum_q4_0_v(ref4[h], vq4, D4, w4[h]);
            for (int i = 0; i < D4; ++i) {
                if (!near(o4[h][i], ref4[h][i], 1e-5f)) {
                    std::fprintf(stderr, "accum_q4_0_v_4q mismatch h=%d i=%d: got=%f ref=%f\n", h, i, o4[h][i], ref4[h][i]);
                    return 1;
                }
            }
        }
    }

    // 11) Wave 8: Test Strata-style O(1) SuffixDrafterV5 (Wide-32, adaptive depth, 2-gram fallback, reset)
    {
        qc::SuffixDrafterV5 suf;
        std::vector<int32_t> hist;
        // Build a 100-token block then repeat its first 8 tokens at the end -> expect Wide-32 continuation!
        for (int i = 0; i < 100; ++i) hist.push_back(1000 + i);
        for (int i = 0; i < 7; ++i) hist.push_back(1000 + i); // last_token will be 1007 -> 8-token suffix match!
        int32_t draft[32] = {};
        int mlen = 0;
        int k = suf.propose(hist, 1007, 32, draft, &mlen);
        assert(mlen >= 8);
        assert(k == 32);
        for (int i = 0; i < 32; ++i) assert(draft[i] == 1008 + i);

        // 2-gram fallback test
        suf.reset();
        std::vector<int32_t> hist2 = {10, 20, 30, 40, 50, 60, 11, 20};
        k = suf.propose(hist2, 30, 16, draft, &mlen);
        assert(mlen == 2);
        assert(k == 3); // adaptive cap for 2-gram is 3
        assert(draft[0] == 40 && draft[1] == 50 && draft[2] == 60);
    }

    // 12) Wave 9: Test bijective in-place TileQ4_0_4r pre-pack / unpack + zero-copy attach_external parity
    {
        constexpr int R = 8, C = 128, NB = C / 32;
        std::vector<qc::BlockQ4_0> orig(R * NB);
        for (int r = 0; r < R; ++r) {
            float row[C];
            for (int i = 0; i < C; ++i) row[i] = dist(rng);
            qc::quantize_q4_0(row, orig.data() + r * NB, C);
        }
        float x[C];
        for (int i = 0; i < C; ++i) x[i] = dist(rng);
        qc::BlockQ8_0 xq[NB];
        qc::PreQ8_0_32 xpre[NB];
        qc::quantize_q8_0(x, xq, C);
        qc::prepare_q8_0_32(xq, xpre, C);

        float ref[R] = {};
        const size_t rs = NB * sizeof(qc::BlockQ4_0);
        qc::matvec_rows(qc::TensorType::Q4_0, reinterpret_cast<const uint8_t *>(orig.data()), rs, C, 0, R, nullptr, xq, nullptr, ref);

        std::vector<uint8_t> mem(R * rs);
        std::memcpy(mem.data(), orig.data(), mem.size());
        std::vector<qc::TileQ4_0_4r> tp;
        for (int r = 0; r < R; r += 4) qc::PackedQ4_0::pack_4rows_inplace(mem.data() + r * rs, C, tp);

        qc::PackedQ4_0 ext;
        ext.attach_external(mem.data(), R, C, 32);
        float got[R] = {};
        qc::matvec_packed_q4_0_pre(ext, 0, R, xpre, got);
        for (int r = 0; r < R; ++r) {
            if (!near(got[r], ref[r], 1e-4f)) {
                std::fprintf(stderr, "Prepack TileQ4_0_4r parity mismatch row %d: got=%f ref=%f\n", r, got[r], ref[r]);
                return 1;
            }
        }

        // Verify bijective unpack restores exact original bytes!
        std::vector<uint8_t> tu;
        for (int r = 0; r < R; r += 4) qc::PackedQ4_0::unpack_4rows_inplace(mem.data() + r * rs, C, tu);
        assert(std::memcmp(mem.data(), orig.data(), mem.size()) == 0);
    }

    // 13) Wave 10: Test bit-exact Multi-Script `--codec` UTF-8 piece classifier (Latin, Russian/Cyrillic, Chinese/CJK, Japanese, Korean, Arabic, Indic, Code)
    {
        using T = qc::BpeTokenizer;
        // Latin (FR/EN/ES/DE/EU + Code + Greek math + Arrows)
        assert(T::is_latin_codec_piece("def fibonacci(n):"));
        assert(T::is_latin_codec_piece("éléphant café œuvre naïve déjà €"));
        assert(T::is_latin_codec_piece("Español ñ ¿¡ Deutsch ß ü ö"));
        assert(T::is_latin_codec_piece("O(n log n) → ∑ λ ≥ 0 ✅"));
        assert(T::is_latin_codec_piece("\xC3"));          // single-byte fallback
        assert(T::is_latin_codec_piece("a\xC3"));         // trailing Latin lead byte
        assert(T::is_latin_codec_piece(" \xE2\x82"));     // trailing Euro/Punct prefix
        assert(!T::is_latin_codec_piece(""));
        assert(!T::is_latin_codec_piece("中文"));
        assert(!T::is_latin_codec_piece("日本語"));
        assert(!T::is_latin_codec_piece("한국어"));
        assert(!T::is_latin_codec_piece("Привет"));
        assert(!T::is_latin_codec_piece("مرحبا"));
        assert(!T::is_latin_codec_piece("hello世界"));
        assert(!T::is_latin_codec_piece("\xE4\xB8"));     // partial CJK lead sequence
        assert(!T::is_latin_codec_piece("\xB8\xAD"));     // leading UTF-8 continuation fragment

        // Russian / Cyrillic
        const uint32_t m_ru = T::parse_codec_mask("cyrillic");
        assert(T::is_script_codec_piece("Привет мир", m_ru));
        assert(T::is_script_codec_piece("def foo(): # код", m_ru));
        assert(!T::is_script_codec_piece("中文", m_ru));
        assert(!T::is_script_codec_piece("日本語", m_ru));

        // Chinese / CJK
        const uint32_t m_zh = T::parse_codec_mask("chinese");
        assert(T::is_script_codec_piece("中文模型优化", m_zh));
        assert(T::is_script_codec_piece("return 42; // 注释", m_zh));
        assert(!T::is_script_codec_piece("Привет", m_zh));
        assert(!T::is_script_codec_piece("한국어", m_zh));

        // Japanese (Hiragana + Katakana + Kanji + ASCII/Code)
        const uint32_t m_ja = T::parse_codec_mask("japanese");
        assert(T::is_script_codec_piece("こんにちはカタカナ日本語", m_ja));
        assert(!T::is_script_codec_piece("Привет", m_ja));
        assert(!T::is_script_codec_piece("한국어", m_ja));

        // Korean + Arabic + Multi-script combo (latin,cyrillic,japanese)
        assert(T::is_script_codec_piece("한국어 테스트", T::parse_codec_mask("korean")));
        assert(T::is_script_codec_piece("مرحبا بالعالم", T::parse_codec_mask("arabic")));
        const uint32_t m_mix = T::parse_codec_mask("latin,cyrillic,japanese");
        assert(T::is_script_codec_piece("café", m_mix));
        assert(T::is_script_codec_piece("Привет", m_mix));
        assert(T::is_script_codec_piece("こんにちは", m_mix));
        assert(!T::is_script_codec_piece("한국어", m_mix));
        assert(!T::is_script_codec_piece("مرحبا", m_mix));
        assert(T::parse_codec_mask("full") == T::kScriptFull);
    }

    // 14) Wave 10: Test Block-128 Randomized Walsh-Hadamard (FWHT) involution & exact inner-product invariance
    {
        constexpr int N = 512;
        float x[N], w[N], signs[N], xr[N], wr[N], xback[N];
        for (int i = 0; i < N; ++i) { x[i] = dist(rng); w[i] = dist(rng); }
        qc::hadamard_make_signs(0x5441524Bu, 7, 1, N, signs);
        // Inner-product invariance: <H_128(D w), H_128(D x)> == <w, x>
        qc::hadamard_rotate_128(x, signs, xr, N);
        qc::hadamard_rotate_128(w, signs, wr, N);
        float dot_ref = 0.0f, dot_rot = 0.0f;
        for (int i = 0; i < N; ++i) { dot_ref += w[i] * x[i]; dot_rot += wr[i] * xr[i]; }
        if (!near(dot_rot, dot_ref, 1e-4f)) {
            std::fprintf(stderr, "FWHT128 inner-product invariance fail: got=%f ref=%f\n", dot_rot, dot_ref);
            return 1;
        }
        // Involution: D * H_128(H_128(D * x)) == x
        qc::hadamard_rotate_128(xr, nullptr, xback, N);
        for (int i = 0; i < N; ++i) {
            if (!near(xback[i] * signs[i], x[i], 1e-5f)) {
                std::fprintf(stderr, "FWHT128 involution fail at %d: got=%f ref=%f\n", i, xback[i] * signs[i], x[i]);
                return 1;
            }
        }
    }

    // 15) Q4_K & Q6_K NEON SDOT 1r / 4r / i8mm SMMLA batched parity against exact scalar reference!
    {
        constexpr int K = 512;
        constexpr int NB = K / 256;
        constexpr int M = 8;
        constexpr int B = 4;
        std::uniform_int_distribution<int> byte_dist(0, 255);

        std::vector<qc::BlockQ4_K> w4(M * NB);
        std::vector<qc::BlockQ6_K> w6(M * NB);
        for (int i = 0; i < M * NB; ++i) {
            w4[i].d = qc::fp32_to_fp16(0.03f + 0.01f * (i % 5));
            w4[i].dmin = qc::fp32_to_fp16(0.02f + 0.005f * (i % 3));
            for (int j = 0; j < 12; ++j) w4[i].scales[j] = static_cast<uint8_t>(byte_dist(rng));
            for (int j = 0; j < 128; ++j) w4[i].qs[j] = static_cast<uint8_t>(byte_dist(rng));

            w6[i].d = qc::fp32_to_fp16(0.025f + 0.008f * (i % 7));
            for (int j = 0; j < 128; ++j) w6[i].ql[j] = static_cast<uint8_t>(byte_dist(rng));
            for (int j = 0; j < 64; ++j) w6[i].qh[j] = static_cast<uint8_t>(byte_dist(rng));
            for (int j = 0; j < 16; ++j) w6[i].scales[j] = static_cast<int8_t>((byte_dist(rng) % 63) - 31);
        }

        std::vector<float> xf(B * K);
        std::vector<qc::BlockQ8_K> xq8k(B * NB);
        const qc::BlockQ8_K * xq8k_ptrs[B];
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < K; ++j) xf[b * K + j] = dist(rng);
            qc::quantize_q8_K(xf.data() + b * K, xq8k.data() + b * NB, K);
            xq8k_ptrs[b] = xq8k.data() + b * NB;
        }

        // Exact scalar Q6_K reference (independent of NEON path)
        auto scalar_q6k = [&](const qc::BlockQ6_K * x, const qc::BlockQ8_K * y) -> float {
            float sumf = 0.0f;
            for (int i = 0; i < NB; ++i) {
                const float d = qc::fp16_to_fp32(x[i].d) * y[i].d;
                const uint8_t * ql = x[i].ql;
                const uint8_t * qh = x[i].qh;
                const int8_t  * sc = x[i].scales;
                const int8_t  * q8 = y[i].qs;
                int32_t isum = 0;
                for (int n128 = 0; n128 < 2; ++n128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        int8_t q3 = static_cast<int8_t>((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        int8_t q4 = static_cast<int8_t>((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        isum += sc[is + 0] * q1 * q8[l +  0]
                              + sc[is + 2] * q2 * q8[l + 32]
                              + sc[is + 4] * q3 * q8[l + 64]
                              + sc[is + 6] * q4 * q8[l + 96];
                    }
                    ql += 64; qh += 32; sc += 8; q8 += 128;
                }
                sumf += d * static_cast<float>(isum);
            }
            return sumf;
        };

        float y4_1r[B][M], y4_4r[B][M], y4_bn[B][M];
        float y6_ref[B][M], y6_1r[B][M], y6_4r[B][M], y6_bn[B][M];
        float * y4_bn_p[B];
        float * y6_bn_p[B];
        for (int b = 0; b < B; ++b) {
            y4_bn_p[b] = y4_bn[b];
            y6_bn_p[b] = y6_bn[b];
            for (int r = 0; r < M; ++r) {
                y4_1r[b][r]  = qc::dot_q4_K_q8_K_1r(K, &w4[r * NB], xq8k_ptrs[b]);
                y6_ref[b][r] = scalar_q6k(&w6[r * NB], xq8k_ptrs[b]);
                y6_1r[b][r]  = qc::dot_q6_K_q8_K_1r(K, &w6[r * NB], xq8k_ptrs[b]);
            }
            qc::matvec_rows(qc::TensorType::Q4_K, reinterpret_cast<const uint8_t *>(w4.data()), NB * sizeof(qc::BlockQ4_K), K, 0, M, nullptr, nullptr, xq8k_ptrs[b], y4_4r[b]);
            qc::matvec_rows(qc::TensorType::Q6_K, reinterpret_cast<const uint8_t *>(w6.data()), NB * sizeof(qc::BlockQ6_K), K, 0, M, nullptr, nullptr, xq8k_ptrs[b], y6_4r[b]);
        }
        // Test B=2, B=3, and B=4 batched SMMLA/SDOT paths!
        for (int bt : {2, 3, 4}) {
            qc::matvec_rows_batch(qc::TensorType::Q4_K, reinterpret_cast<const uint8_t *>(w4.data()), NB * sizeof(qc::BlockQ4_K), K, 0, M, nullptr, nullptr, xq8k_ptrs, bt, y4_bn_p);
            qc::matvec_rows_batch(qc::TensorType::Q6_K, reinterpret_cast<const uint8_t *>(w6.data()), NB * sizeof(qc::BlockQ6_K), K, 0, M, nullptr, nullptr, xq8k_ptrs, bt, y6_bn_p);
            for (int b = 0; b < bt; ++b) {
                for (int r = 0; r < M; ++r) {
                    if (!near(y4_4r[b][r], y4_1r[b][r], 1e-3f) || !near(y4_bn[b][r], y4_1r[b][r], 1e-3f)) {
                        std::fprintf(stderr, "Q4_K mismatch bt=%d b=%d r=%d: 1r=%f 4r=%f bn=%f\n", bt, b, r, y4_1r[b][r], y4_4r[b][r], y4_bn[b][r]);
                        return 1;
                    }
                    if (!near(y6_1r[b][r], y6_ref[b][r], 1e-3f) || !near(y6_4r[b][r], y6_ref[b][r], 1e-3f) || !near(y6_bn[b][r], y6_ref[b][r], 1e-3f)) {
                        std::fprintf(stderr, "Q6_K mismatch bt=%d b=%d r=%d: ref=%f 1r=%f 4r=%f bn=%f\n", bt, b, r, y6_ref[b][r], y6_1r[b][r], y6_4r[b][r], y6_bn[b][r]);
                        return 1;
                    }
                }
            }
        }
    }

    // 16) Wave 12: Exact parity for Symmetric Q2_0_SYM {-3,-1,+1,+3} (8r/4r/packed/batched B=1..4) + 8-row matvec_q8_0_pre!
    {
        constexpr int M = 16;
        constexpr int K = 256;
        constexpr int NB64 = K / 64;
        constexpr int NB32 = K / 32;
        std::vector<qc::BlockQ2_0> w2(M * NB64);
        std::vector<qc::BlockQ8_0> w8(M * NB32);
        for (int r = 0; r < M; ++r) {
            for (int i = 0; i < NB64; ++i) {
                w2[r * NB64 + i].d = qc::fp32_to_fp16(0.08f + 0.015f * (r % 5));
                for (int b = 0; b < 16; ++b) w2[r * NB64 + i].qs[b] = static_cast<uint8_t>(rng() & 0xFF);
            }
            for (int i = 0; i < NB32; ++i) {
                w8[r * NB32 + i].d = qc::fp32_to_fp16(0.05f + 0.01f * (r % 4));
                for (int b = 0; b < 32; ++b) w8[r * NB32 + i].qs[b] = static_cast<int8_t>((rng() % 255) - 127);
            }
        }
        float xb[4][K];
        qc::BlockQ8_0 xq8_b[4][NB32];
        qc::PreQ8_0_32 xpre32_b[4][NB32];
        qc::PreQ8_0_64 xpre64_b[4][NB64];
        const qc::PreQ8_0_64 * pre64_ptrs[4];
        for (int b = 0; b < 4; ++b) {
            for (int i = 0; i < K; ++i) xb[b][i] = dist(rng);
            qc::quantize_q8_0(xb[b], xq8_b[b], K);
            qc::prepare_q8_0_32(xq8_b[b], xpre32_b[b], K);
            qc::prepare_q8_0_64(xq8_b[b], xpre64_b[b], K);
            pre64_ptrs[b] = xpre64_b[b];
        }

        // Exact scalar Q2_0_SYM reference: w = d * (2*q - 3)
        float ref_sym[4][M] = {};
        for (int b = 0; b < 4; ++b) {
            for (int r = 0; r < M; ++r) {
                float s = 0.0f;
                for (int i = 0; i < NB64; ++i) {
                    const float dx = qc::fp16_to_fp32(w2[r * NB64 + i].d);
                    for (int k2 = 0; k2 < 2; ++k2) {
                        int32_t si = 0;
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t qv = w2[r * NB64 + i].qs[k2 * 8 + j];
                            for (int t = 0; t < 4; ++t) {
                                const int q = int((qv >> (2 * t)) & 3);
                                si += (2 * q - 3) * int(xq8_b[b][2 * i + k2].qs[j * 4 + t]);
                            }
                        }
                        s += static_cast<float>(si) * dx * qc::fp16_to_fp32(xq8_b[b][2 * i + k2].d);
                    }
                }
                ref_sym[b][r] = s;
            }
        }

        const size_t rs2 = NB64 * sizeof(qc::BlockQ2_0);
        float got_1[M] = {};
        qc::matvec_q2_0_pre(reinterpret_cast<const uint8_t *>(w2.data()), rs2, K, 0, M, xpre64_b[0], got_1, /*q2_sym=*/true);
        for (int r = 0; r < M; ++r) {
            if (!near(got_1[r], ref_sym[0][r], 1e-3f)) {
                std::fprintf(stderr, "Q2_0_SYM 1-tok mismatch r=%d: got=%f ref=%f\n", r, got_1[r], ref_sym[0][r]);
                return 1;
            }
        }

        float got_b[4][M] = {};
        float * got_bp[4] = { got_b[0], got_b[1], got_b[2], got_b[3] };
        for (int bt : {1, 2, 3, 4}) {
            qc::matvec_q2_0_pre_batch(reinterpret_cast<const uint8_t *>(w2.data()), rs2, K, 0, M, pre64_ptrs, bt, got_bp, /*q2_sym=*/true);
            for (int b = 0; b < bt; ++b) {
                for (int r = 0; r < M; ++r) {
                    if (!near(got_b[b][r], ref_sym[b][r], 1e-3f)) {
                        std::fprintf(stderr, "Q2_0_SYM batch B=%d mismatch b=%d r=%d: got=%f ref=%f\n", bt, b, r, got_b[b][r], ref_sym[b][r]);
                        return 1;
                    }
                }
            }
        }

        // Verify 8-row matvec_q8_0_pre (nb=8 short-row hc_up size!)
        float got_q8p[M] = {};
        const size_t rs8 = NB32 * sizeof(qc::BlockQ8_0);
        qc::matvec_q8_0_pre(reinterpret_cast<const uint8_t *>(w8.data()), rs8, K, 0, M, xpre32_b[0], got_q8p);
        for (int r = 0; r < M; ++r) {
            const float ref = qc::dot_q8_0_q8_0_1r(K, &w8[r * NB32], xq8_b[0]);
            if (!near(got_q8p[r], ref, 1e-3f)) {
                std::fprintf(stderr, "matvec_q8_0_pre mismatch r=%d: got=%f ref=%f\n", r, got_q8p[r], ref);
                return 1;
            }
        }
    }

    // 17. Wave 12 T-MAC g=2 16-row LUT parity & accuracy test (BOTH asym & sym, B=1..4!)
    {
        constexpr int M = 64, K = 512, NB64 = K / 64;
        std::vector<qc::BlockQ2_0> w2(M * NB64);
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        for (auto & b : w2) {
            b.d = qc::fp32_to_fp16(0.02f + 0.04f * std::abs(dist(rng)));
            for (int i = 0; i < 16; ++i) b.qs[i] = static_cast<uint8_t>(rng() & 0xFFu);
        }
        std::vector<uint8_t> packed(M * NB64 * sizeof(qc::BlockQ2_0));
        std::memcpy(packed.data(), w2.data(), packed.size());
        qc::pack_q2_0_to_tmac16_inplace(packed.data(), M, K);

        float x_f[4][K];
        qc::BlockQ8_0 xq8[4][K / 32];
        qc::PreQ8_0_64 xpre[4][NB64];
        qc::TmacLut64 xlut[4][NB64];
        const qc::TmacLut64 * xlut_p[4] = { xlut[0], xlut[1], xlut[2], xlut[3] };
        for (int b = 0; b < 4; ++b) {
            for (int k = 0; k < K; ++k) x_f[b][k] = dist(rng);
            qc::quantize_q8_0(x_f[b], xq8[b], K);
            qc::prepare_q8_0_64(xq8[b], xpre[b], K);
        }
        const size_t rs2 = NB64 * sizeof(qc::BlockQ2_0);
        for (bool sym : {false, true}) {
            for (int b = 0; b < 4; ++b) qc::prepare_tmac_q2_64(x_f[b], xlut[b], K, sym);
            float ref[4][M] = {}, got1[M] = {}, gotb[4][M] = {};
            float * gotb_p[4] = { gotb[0], gotb[1], gotb[2], gotb[3] };
            for (int b = 0; b < 4; ++b) {
                qc::matvec_q2_0_pre(reinterpret_cast<const uint8_t *>(w2.data()), rs2, K, 0, M, xpre[b], ref[b], sym);
            }
            qc::matvec_tmac_q2(packed.data(), K, 0, M, xlut[0], got1);
            double se = 0.0, ss = 0.0;
            for (int r = 0; r < M; ++r) {
                const double e = static_cast<double>(got1[r]) - static_cast<double>(ref[0][r]);
                se += e * e;
                ss += static_cast<double>(ref[0][r]) * static_cast<double>(ref[0][r]);
            }
            const double rel_rmse = std::sqrt(se / std::max(ss, 1e-12));
            if (rel_rmse > 0.025) {
                std::fprintf(stderr, "T-MAC sym=%d rel_rmse too high: %f\n", int(sym), rel_rmse);
                return 1;
            }
            // Verify batch B=1..4 is bit-exact with B=1!
            for (int bt : {1, 2, 3, 4}) {
                qc::matvec_tmac_q2_batch(packed.data(), K, 0, M, xlut_p, bt, gotb_p);
                for (int b = 0; b < bt; ++b) {
                    float chk[M] = {};
                    qc::matvec_tmac_q2(packed.data(), K, 0, M, xlut[b], chk);
                    for (int r = 0; r < M; ++r) {
                        if (!near(gotb[b][r], chk[r], 1e-5f)) {
                            std::fprintf(stderr, "T-MAC batch B=%d sym=%d parity fail b=%d r=%d: %f vs %f\n",
                                         bt, int(sym), b, r, gotb[b][r], chk[r]);
                            return 1;
                        }
                    }
                }
            }
        }
    }

    // 18. Wave 12.2 Q5_K 4-row batched GEMM (ARMv8.6 i8mm SMMLA / NEON SDOT / scalar) parity test (B=1..5)
    {
        constexpr int M = 11, K = 512, NB = K / 256;
        std::vector<qc::BlockQ5_K> w5(M * NB);
        std::mt19937 rng5(122);
        std::uniform_real_distribution<float> dist5(-0.5f, 0.5f);
        for (auto & blk : w5) {
            blk.d    = qc::fp32_to_fp16(0.01f + 0.03f * std::abs(dist5(rng5)));
            blk.dmin = qc::fp32_to_fp16(0.01f + 0.02f * std::abs(dist5(rng5)));
            for (int i = 0; i < 12;  ++i) blk.scales[i] = static_cast<uint8_t>(rng5() & 0xFFu);
            for (int i = 0; i < 32;  ++i) blk.qh[i]     = static_cast<uint8_t>(rng5() & 0xFFu);
            for (int i = 0; i < 128; ++i) blk.qs[i]     = static_cast<uint8_t>(rng5() & 0xFFu);
        }
        float x_f[5][K];
        qc::BlockQ8_K xq8k[5][NB];
        const float * xf_p[5];
        const qc::BlockQ8_0 * xq8_p[5] = {};
        const qc::BlockQ8_K * xq8k_p[5];
        for (int b = 0; b < 5; ++b) {
            for (int k = 0; k < K; ++k) x_f[b][k] = dist5(rng5);
            qc::quantize_q8_K(x_f[b], xq8k[b], K);
            xf_p[b] = x_f[b];
            xq8k_p[b] = xq8k[b];
        }
        const size_t rs5 = NB * sizeof(qc::BlockQ5_K);
        float ref5[5][M] = {};
        for (int b = 0; b < 5; ++b) {
            qc::matvec_rows(qc::TensorType::Q5_K, reinterpret_cast<const uint8_t *>(w5.data()), rs5, K, 0, M,
                            xf_p[b], nullptr, xq8k_p[b], ref5[b]);
        }
        float got5[5][M] = {};
        float * got5_p[5] = { got5[0], got5[1], got5[2], got5[3], got5[4] };
        for (int bt : {1, 2, 3, 4, 5}) {
            qc::matvec_rows_batch(qc::TensorType::Q5_K, reinterpret_cast<const uint8_t *>(w5.data()), rs5, K, 0, M,
                                  xf_p, xq8_p, xq8k_p, bt, got5_p);
            for (int b = 0; b < bt; ++b) {
                for (int r = 0; r < M; ++r) {
                    if (!near(got5[b][r], ref5[b][r], 1e-3f)) {
                        std::fprintf(stderr, "Q5_K batch B=%d mismatch b=%d r=%d: got=%f ref=%f\n",
                                     bt, b, r, got5[b][r], ref5[b][r]);
                        return 1;
                    }
                }
            }
        }
    }

    // 19. Wave 12.7 BpeTokenizer exact pre-tokenizer parity (code _, <int>, indentation, single-digit qwen4 vs 3-digit minicpm5, ignore_merges)
    {
        // Build a compact GPT-2 byte vocab + key code pieces (using GPT-2 Ġ = \xC4\xA0 for ' ' and Ċ = \xC4\x8A for '\n')
        const std::string G = "\xC4\xA0";
        const std::string NL = "\xC4\x8A";
        std::vector<std::string> toks = {
            "<|im_start|>", "int", G + "sum", "_last", "_k", "(const", G + "std", "::", "vector",
            "<int", ">&", G + "v", ",", G + "size", "_t", G + "k", ")", G + "{" + NL,
            G + G + G, G + "for", G + "(", G + "i", G + "<", ".size", "()", ";",
            "1", "2", "0", "120", G, "i", "s", "t", "_", "<", ">", "{", "}", "a", "b", "c", "n"
        };
        qc::BpeTokenizer tq4, tm5;
        tq4.load_from_memory(toks, {}, "qwen4", {0});
        tm5.load_from_memory(toks, {}, "minicpm5", {0});
        const std::string code = "<|im_start|>int sum_last_k(const std::vector<int>& v, size_t k) {\n    for (size_t i < v.size(); 120";
        auto ids_q4 = tq4.encode(code, true);
        // Expected Qwen4 tokens: <|im_start|>=0, int=1, " sum"=2, "_last"=3, "_k"=4, "(const"=5, " std"=6, "::"=7, "vector"=8,
        // "<int"=9, ">&"=10, " v"=11, ","=12, " size"=13, "_t"=14, " k"=15, ")"=16, " {\n"=17,
        // "   "=18, " for"=19, " ("=20, ... and "120" split into single digits 26,27,28!
        std::vector<int32_t> exp_prefix = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        if (ids_q4.size() < exp_prefix.size() + 3) {
            std::fprintf(stderr, "BPE qwen4 encode too short: %zu\n", ids_q4.size());
            return 1;
        }
        for (size_t i = 0; i < exp_prefix.size(); ++i) {
            if (ids_q4[i] != exp_prefix[i]) {
                std::fprintf(stderr, "BPE qwen4 mismatch at %zu: got=%d (%s) exp=%d (%s)\n",
                             i, ids_q4[i], tq4.decode_piece(ids_q4[i]).c_str(),
                             exp_prefix[i], tq4.decode_piece(exp_prefix[i]).c_str());
                return 1;
            }
        }
        // Check Qwen4 splits 120 into 3 single digits ("1","2","0" = 26,27,28) while MiniCPM5 keeps "120" (= 29)
        const size_t nq = ids_q4.size();
        if (!(ids_q4[nq - 3] == 26 && ids_q4[nq - 2] == 27 && ids_q4[nq - 1] == 28)) {
            std::fprintf(stderr, "BPE qwen4 single-digit check failed: got %d,%d,%d\n", ids_q4[nq - 3], ids_q4[nq - 2], ids_q4[nq - 1]);
            return 1;
        }
        auto ids_m5 = tm5.encode("120", false);
        if (ids_m5.size() != 1 || ids_m5[0] != 29) {
            std::fprintf(stderr, "BPE minicpm5 3-digit check failed: size=%zu first=%d\n", ids_m5.size(), ids_m5.empty() ? -1 : ids_m5[0]);
            return 1;
        }
    }

    // 20. Wave 13 BpeTokenizer atomic USER_DEFINED special tokens (e.g. MiniCPM5 <think> / </think>, token_type == 4)
    {
        const std::string NL = "\xC4\x8A";
        std::vector<std::string> toks = {
            "<|im_start|>", "<|im_end|>", "<think>", "</think>",
            "assistant", NL, NL + NL, "<", "think", ">", "/", "a"
        };
        qc::BpeTokenizer t;
        t.load_from_memory(toks, {}, "minicpm5", {0, 1, 2, 3});
        auto ids = t.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
        std::vector<int32_t> expected = {0, 4, 5, 2, 6, 3, 6};
        if (ids != expected) {
            std::fprintf(stderr, "BPE USER_DEFINED think tags mismatch: got len=%zu (exp %zu)\n", ids.size(), expected.size());
            return 1;
        }
        if (!t.is_special_id(2) || !t.is_special_id(3) || t.decode_piece(2) != "<think>" || t.decode_piece(3) != "</think>") {
            std::fprintf(stderr, "BPE USER_DEFINED special flags/decode check failed\n");
            return 1;
        }
    }

    // 21. Wave 13 F32 4-row x B-token batched GEMM parity (NEON / AVX2 / scalar + odd row & col tails!)
    {
        constexpr int M = 11, K = 131;
        std::mt19937 rngf(131);
        std::uniform_real_distribution<float> distf(-1.0f, 1.0f);
        std::vector<float> W(M * K);
        for (float & v : W) v = distf(rngf);
        float X[5][K];
        const float * xp[5];
        for (int b = 0; b < 5; ++b) {
            for (int k = 0; k < K; ++k) X[b][k] = distf(rngf);
            xp[b] = X[b];
        }
        float ref[5][M] = {};
        for (int b = 0; b < 5; ++b) {
            for (int r = 0; r < M; ++r) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += static_cast<double>(W[r * K + k]) * static_cast<double>(X[b][k]);
                ref[b][r] = static_cast<float>(s);
            }
        }
        float got[5][M] = {};
        float * gp[5] = { got[0], got[1], got[2], got[3], got[4] };
        const size_t rs = static_cast<size_t>(K) * sizeof(float);
        for (int bt : {1, 2, 3, 4, 5}) {
            qc::matvec_rows_batch(qc::TensorType::F32, reinterpret_cast<const uint8_t *>(W.data()), rs, K,
                                  0, M, xp, nullptr, nullptr, bt, gp);
            for (int b = 0; b < bt; ++b) {
                for (int r = 0; r < M; ++r) {
                    if (!near(got[b][r], ref[b][r], 1e-4f)) {
                        std::fprintf(stderr, "F32 batch B=%d mismatch b=%d r=%d: got=%f ref=%f\n",
                                     bt, b, r, got[b][r], ref[b][r]);
                        return 1;
                    }
                }
            }
        }
    }

    // 22. Wave 13 OpenAI/llama.cpp SamplingParams (repeat_penalty, frequency_penalty, presence_penalty, logit_bias, seed)
    {
        std::vector<float> logits = { 1.0f, 4.0f, 3.0f, -2.0f, 2.5f, 3.5f };
        const std::map<int32_t, float> no_bias;
        std::mt19937_64 rng1(42), rng2(42);
        // Repeat penalty on token 1 (4.0 / 2.0 = 2.0 < 3.5 -> picks token 5)
        qc::SamplingParams sp;
        sp.temperature = 0.0f;
        sp.repeat_penalty = 2.0f;
        sp.repeat_last_n = 3;
        std::vector<int32_t> hist = { 5, 0, 1, 2 }; // token 5 is outside repeat_last_n=3!
        int32_t tok = qc::sample_logits(logits.data(), static_cast<int>(logits.size()), sp, no_bias,
                                        hist.data(), static_cast<int>(hist.size()), 4, rng1);
        if (tok != 5) {
            std::fprintf(stderr, "sample_logits repeat_penalty window test failed: got=%d exp=5\n", tok);
            return 1;
        }
        // Frequency + presence penalty applies ONLY to generated tokens (>= gen_start_idx=2)
        qc::SamplingParams sp2;
        sp2.temperature = 0.0f;
        sp2.frequency_penalty = 1.0f;
        sp2.presence_penalty = 0.5f;
        std::vector<int32_t> hist2 = { 5, 5, 1, 1 }; // prompt=[5,5], gen=[1,1] -> tok 1 penalized by 2.5 (4.0->1.5), tok 5 untouched (3.5)!
        int32_t tok2 = qc::sample_logits(logits.data(), static_cast<int>(logits.size()), sp2, no_bias,
                                         hist2.data(), static_cast<int>(hist2.size()), 2, rng1);
        if (tok2 != 5) {
            std::fprintf(stderr, "sample_logits freq/pres penalty test failed: got=%d exp=5\n", tok2);
            return 1;
        }
        // Deterministic seed parity with stochastic temperature > 0 + logit_bias
        qc::SamplingParams sp3;
        sp3.temperature = 0.8f;
        sp3.top_p = 0.9f;
        sp3.top_k = 4;
        std::map<int32_t, float> bias = { {0, 2.5f} };
        for (int s = 0; s < 16; ++s) {
            int32_t a = qc::sample_logits(logits.data(), static_cast<int>(logits.size()), sp3, bias, nullptr, 0, 0, rng1);
            int32_t b = qc::sample_logits(logits.data(), static_cast<int>(logits.size()), sp3, bias, nullptr, 0, 0, rng2);
            if (a != b) {
                std::fprintf(stderr, "sample_logits deterministic seed mismatch at step %d: %d vs %d\n", s, a, b);
                return 1;
            }
        }
    }

    // 23. Wave 13 SuffixDrafterV5 high-confidence code-edit burst gate (mlen>=6, s_n>=6) & LCP reset safety
    {
        qc::SuffixDrafterV5 suf;
        // Build history containing a 12-token code block followed by a 4-token repeat and later a 6-token code prefix
        std::vector<int32_t> hist = {
            10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, // original code block
            90, 91, 92, 10, 11, 12                                   // short 4-token prefix when next=13
        };
        int32_t draft[32] = {};
        int mlen = 0;
        // High-confidence gate (min_suf=6) MUST reject 4-token accidental prose repeat!
        int sn = suf.propose(hist, 13, 24, draft, &mlen, 6);
        if (sn != 0) {
            std::fprintf(stderr, "SuffixDrafterV5 min_suf=6 should reject 4-tok match, got sn=%d mlen=%d\n", sn, mlen);
            return 1;
        }
        // Extend to 6-token exact match (10,11,12,13,14 + next=15) -> MUST propose [16..23] (8 tokens)!
        hist.push_back(13);
        hist.push_back(14);
        sn = suf.propose(hist, 15, 24, draft, &mlen, 6);
        if (sn < 6 || mlen != 6 || draft[0] != 16 || draft[5] != 21) {
            std::fprintf(stderr, "SuffixDrafterV5 code-edit burst failed: sn=%d mlen=%d d0=%d d5=%d\n",
                         sn, mlen, draft[0], draft[5]);
            return 1;
        }
        // Verify reset() after LCP truncation never leaks stale indices from dropped tail
        hist.resize(14);
        suf.reset();
        hist.push_back(99); hist.push_back(98); hist.push_back(97);
        sn = suf.propose(hist, 96, 24, draft, &mlen, 2);
        if (sn != 0) {
            std::fprintf(stderr, "SuffixDrafterV5 leaked stale index after reset: sn=%d\n", sn);
            return 1;
        }
    }

    // 24. Wave 13 Qwen4 PrefixCheckpoint & EAGLE-3 Checkpoint invariants + min_suf=8 adaptive probe gate
    {
        qc::Qwen4ExpEngine::PrefixCheckpoint ck;
        if (ck.valid() || ck.memory_bytes() != 0) {
            std::fprintf(stderr, "PrefixCheckpoint default state should be invalid/empty\n");
            return 1;
        }
        ck.pos = 4;
        ck.tokens = { 100, 101, 102, 103 };
        ck.tok_history = ck.tokens;
        ck.ssm_state.resize(1);
        ck.ssm_state[0].assign(64, static_cast<qc::Qwen4ExpEngine::SsmElem>(0.0f));
        ck.ssm_conv_state.resize(1);
        ck.ssm_conv_state[0].assign(16, 0.0f);
        ck.ple_conv_hist.assign(8, 0.0f);
        if (!ck.valid() || ck.memory_bytes() == 0) {
            std::fprintf(stderr, "PrefixCheckpoint populated state should be valid with >0 bytes\n");
            return 1;
        }
        ck.clear();
        if (ck.valid() || ck.memory_bytes() != 0) {
            std::fprintf(stderr, "PrefixCheckpoint clear() failed\n");
            return 1;
        }

        qc::Qwen4Eagle3Drafter::Checkpoint e3c;
        e3c.kv_pos = 128;
        e3c.has_cur_h = true;
        e3c.cur_fused_h.assign(16, 1.0f);
        e3c.clear();
        if (e3c.has_cur_h || e3c.kv_pos != 0 || !e3c.cur_fused_h.empty()) {
            std::fprintf(stderr, "Qwen4Eagle3Drafter::Checkpoint clear() failed\n");
            return 1;
        }

        // Verify min_suf=8 adaptive probe rejects 6-token accidental repeat and fires on >=8-token code match
        qc::SuffixDrafterV5 suf;
        std::vector<int32_t> h = {
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
            99, 1, 2, 3, 4, 5 // 6-tok repeat when next=6
        };
        int32_t d[32] = {};
        int ml = 0;
        if (suf.propose(h, 6, 8, d, &ml, 8) != 0) {
            std::fprintf(stderr, "min_suf=8 probe must reject 6-tok match\n");
            return 1;
        }
        h.push_back(6); h.push_back(7); // 8-tok match when next=8 -> proposes [9..16] (8 tokens)
        const int sn8 = suf.propose(h, 8, 8, d, &ml, 8);
        if (sn8 != 8 || ml != 8 || d[0] != 9 || d[7] != 16) {
            std::fprintf(stderr, "min_suf=8 probe failed on 8-tok code match: sn=%d ml=%d d0=%d d7=%d\n",
                         sn8, ml, d[0], d[7]);
            return 1;
        }
    }

    // 25. v1.3 Native OpenAI tool_calls parser (Hermes JSON + Qwen4 XML + json_stringify)
    {
        std::string clean;
        const std::string mixed =
            "Let me search for hotel photos.\n"
            "<tool_call>\n{\"name\": \"webfetch\", \"arguments\": {\"url\": \"https://example.com\", \"limit\": 3}}\n</tool_call>\n"
            "<tool_call>\n<function=write>\n<parameter=filePath>\nindex.html\n</parameter>\n"
            "<parameter=content>\n<h1>Maison Tarkh</h1>\n</parameter>\n</function>\n</tool_call>";
        auto calls = qc::parse_tool_calls(mixed, clean);
        if (calls.size() != 2 || clean != "Let me search for hotel photos." ||
            calls[0].name != "webfetch" || calls[0].arguments_json.find("\"limit\":3") == std::string::npos ||
            calls[1].name != "write" || calls[1].arguments_json.find("\"filePath\":\"index.html\"") == std::string::npos ||
            calls[1].arguments_json.find("<h1>Maison Tarkh</h1>") == std::string::npos) {
            std::fprintf(stderr, "parse_tool_calls failed: n=%zu clean=[%s] c0=%s:%s c1=%s:%s\n",
                         calls.size(), clean.c_str(),
                         calls.size() > 0 ? calls[0].name.c_str() : "",
                         calls.size() > 0 ? calls[0].arguments_json.c_str() : "",
                         calls.size() > 1 ? calls[1].name.c_str() : "",
                         calls.size() > 1 ? calls[1].arguments_json.c_str() : "");
            return 1;
        }
        // Also verify MiniCPM5 bare <function name="..."><param name="..."><![CDATA[...]]></param></function>
        // and bare JSON fallback gated by allowed tool names!
        std::string clean2;
        auto calls2 = qc::parse_tool_calls(
            "Fetching photos.\n<function name=\"shell\"><param name=\"command\"><![CDATA[curl -s https://example.com]]></param></function>",
            clean2, {"shell", "write"});
        if (calls2.size() != 1 || calls2[0].name != "shell" ||
            calls2[0].arguments_json.find("curl -s https://example.com") == std::string::npos) {
            std::fprintf(stderr, "parse_tool_calls MiniCPM5 XML failed: n=%zu\n", calls2.size());
            return 1;
        }
        std::string clean3;
        auto calls3 = qc::parse_tool_calls(
            "Running command.\n## Tool Call\n{\"name\": \"shell\", \"arguments\": {\"command\": \"ls -la\"}}",
            clean3, {"shell", "write"});
        if (calls3.size() != 1 || calls3[0].name != "shell" ||
            calls3[0].arguments_json.find("ls -la") == std::string::npos) {
            std::fprintf(stderr, "parse_tool_calls bare JSON fallback failed: n=%zu\n", calls3.size());
            return 1;
        }
    }

    // 26. v1.3 MiniMax MSA2 packed 32-bit order-preserving FP16 score+ID + K8V4 GQA-4x SIMD parity
    {
        const float ordered[] = {
            -1000.0f, -12.5f, -1.25f, -0.01f, -0.0f, 0.0f, 0.01f, 1.25f, 12.5f, 1000.0f
        };
        uint32_t prev = 0;
        for (size_t i = 0; i < sizeof(ordered) / sizeof(ordered[0]); ++i) {
            const uint32_t p = qc::pack_msa2_score_id(ordered[i], static_cast<uint16_t>(100 + i));
            if (i > 0 && p <= prev) {
                std::fprintf(stderr, "pack_msa2_score_id non-monotonic at %zu (%f): prev=0x%08x cur=0x%08x\n",
                             i, ordered[i], prev, p);
                return 1;
            }
            if ((p & 0xFFFFu) != static_cast<uint32_t>(100 + i)) {
                std::fprintf(stderr, "pack_msa2_score_id block ID corrupted at %zu\n", i);
                return 1;
            }
            prev = p;
        }
        // NaN must sort to bottom, never beat a valid negative score
        if (qc::pack_msa2_score_id(std::numeric_limits<float>::quiet_NaN(), 7) >= qc::pack_msa2_score_id(-100.0f, 8)) {
            std::fprintf(stderr, "pack_msa2_score_id NaN should sort below valid scores\n");
            return 1;
        }
        // Verify dot_q8_0_q8_0_nb_4q + accum_q4_0_v_4q AVX2/NEON parity vs scalar reference
        constexpr int HD = 128;
        constexpr int NB = HD / 32;
        std::mt19937 rngm(2026);
        std::uniform_real_distribution<float> dm(-1.5f, 1.5f);
        float kf[HD], vf[HD], qf[4][HD];
        for (int i = 0; i < HD; ++i) {
            kf[i] = dm(rngm); vf[i] = dm(rngm);
            for (int q = 0; q < 4; ++q) qf[q][i] = dm(rngm);
        }
        qc::BlockQ8_0 kq8[NB], qq8[4][NB];
        qc::BlockQ4_0 vq4[NB];
        float dq[4][NB];
        const float sc = 1.0f / std::sqrt(static_cast<float>(HD));
        qc::quantize_q8_0(kf, kq8, HD);
        qc::quantize_q4_0(vf, vq4, HD);
        for (int q = 0; q < 4; ++q) {
            qc::quantize_q8_0(qf[q], qq8[q], HD);
            for (int b = 0; b < NB; ++b) dq[q][b] = qc::fp16_to_fp32(qq8[q][b].d) * sc;
        }
        float got_s[4] = {};
        qc::dot_q8_0_q8_0_nb_4q(NB, kq8, qq8[0], qq8[1], qq8[2], qq8[3],
                                dq[0], dq[1], dq[2], dq[3], got_s[0], got_s[1], got_s[2], got_s[3]);
        for (int q = 0; q < 4; ++q) {
            float ref_s = 0.0f;
            for (int b = 0; b < NB; ++b) {
                int32_t acc_i = 0;
                for (int j = 0; j < 32; ++j) acc_i += static_cast<int32_t>(kq8[b].qs[j]) * static_cast<int32_t>(qq8[q][b].qs[j]);
                ref_s += static_cast<float>(acc_i) * qc::fp16_to_fp32(kq8[b].d) * dq[q][b];
            }
            if (!near(got_s[q], ref_s, 1e-4f)) {
                std::fprintf(stderr, "dot_q8_0_q8_0_nb_4q mismatch q=%d: got=%f ref=%f\n", q, got_s[q], ref_s);
                return 1;
            }
        }
        float acc_got[4][HD] = {}, acc_ref[4][HD] = {};
        const float ws[4] = {0.75f, 0.0f, 0.25f, 0.5f};
        qc::accum_q4_0_v_4q(NB, acc_got[0], acc_got[1], acc_got[2], acc_got[3], vq4, ws[0], ws[1], ws[2], ws[3]);
        for (int b = 0; b < NB; ++b) {
            const float dv = qc::fp16_to_fp32(vq4[b].d);
            for (int j = 0; j < 16; ++j) {
                const float v0 = static_cast<float>((vq4[b].qs[j] & 0xF) - 8) * dv;
                const float v1 = static_cast<float>((vq4[b].qs[j] >> 4) - 8) * dv;
                for (int q = 0; q < 4; ++q) {
                    if (ws[q] > 0.0f) {
                        acc_ref[q][b * 32 + j]      += ws[q] * v0;
                        acc_ref[q][b * 32 + j + 16] += ws[q] * v1;
                    }
                }
            }
        }
        for (int q = 0; q < 4; ++q) {
            for (int i = 0; i < HD; ++i) {
                if (!near(acc_got[q][i], acc_ref[q][i], 1e-4f)) {
                    std::fprintf(stderr, "accum_q4_0_v_4q mismatch q=%d i=%d: got=%f ref=%f\n", q, i, acc_got[q][i], acc_ref[q][i]);
                    return 1;
                }
            }
        }
    }

    // 27. v1.3m MTP Q2_0_SYM & PackedQ4_0 single vs batched parity (B=1..5)
    {
        constexpr int M = 20, K = 256, NB64 = K / 64, NB32 = K / 32;
        std::mt19937 rng27(1337);
        std::uniform_int_distribution<int> d_u8(0, 255);
        std::uniform_real_distribution<float> d_x(-1.2f, 1.2f);
        std::vector<qc::BlockQ2_0> wq2(static_cast<size_t>(M) * NB64);
        for (auto & blk : wq2) {
            blk.d = qc::fp32_to_fp16(0.15f + 0.01f * (d_u8(rng27) % 10));
            for (int j = 0; j < 16; ++j) blk.qs[j] = static_cast<uint8_t>(d_u8(rng27));
        }
        float x[5][K];
        qc::BlockQ8_0 xq8[5][NB32];
        qc::PreQ8_0_64 xpre64[5][NB64];
        const qc::PreQ8_0_64 * pre64_p[5];
        for (int b = 0; b < 5; ++b) {
            for (int i = 0; i < K; ++i) x[b][i] = d_x(rng27);
            qc::quantize_q8_0(x[b], xq8[b], K);
            qc::prepare_q8_0_64(xq8[b], xpre64[b], K);
            pre64_p[b] = xpre64[b];
        }
        const size_t rs2 = NB64 * sizeof(qc::BlockQ2_0);
        for (bool sym : {false, true}) {
            float ref[5][M] = {}, got[5][M] = {};
            float * got_p[5] = { got[0], got[1], got[2], got[3], got[4] };
            for (int b = 0; b < 5; ++b) {
                qc::matvec_q2_0_pre(reinterpret_cast<const uint8_t *>(wq2.data()), rs2, K, 0, M, xpre64[b], ref[b], sym);
            }
            for (int bt : {1, 2, 3, 4, 5}) {
                qc::matvec_q2_0_pre_batch(reinterpret_cast<const uint8_t *>(wq2.data()), rs2, K, 0, M, pre64_p, bt, got_p, sym);
                for (int b = 0; b < bt; ++b) {
                    for (int r = 0; r < M; ++r) {
                        if (!near(got[b][r], ref[b][r], 1e-4f)) {
                            std::fprintf(stderr, "Q2_0 batch sym=%d B=%d mismatch b=%d r=%d: got=%f ref=%f\n",
                                         sym ? 1 : 0, bt, b, r, got[b][r], ref[b][r]);
                            return 1;
                        }
                    }
                }
            }
        }
    }

    // 28. v1.3n Inkling-2 SelfSpecLora (IKSS Q8_0 & Q4_0) single + fused QKV + batched delta parity vs FP32
    {
        qc::ThreadPool pool28(2);
        std::mt19937 rng28(4242);
        std::uniform_real_distribution<float> d_a(-0.04f, 0.04f);
        std::uniform_real_distribution<float> d_b(-0.02f, 0.02f);
        std::uniform_real_distribution<float> d_x(-1.0f, 1.0f);
        constexpr uint32_t NL = 1, R = 64, E = 128, Q = 128, KV = 64, REL = 32;
        const int in_d[5]  = { static_cast<int>(E), static_cast<int>(E), static_cast<int>(E), static_cast<int>(E), static_cast<int>(Q) };
        const int out_d[5] = { static_cast<int>(Q), static_cast<int>(KV), static_cast<int>(KV), static_cast<int>(REL), static_cast<int>(E) };
        const float scale = 2.0f;

        std::vector<float> A_f[5], B_f[5];
        for (int m = 0; m < 5; ++m) {
            A_f[m].resize(static_cast<size_t>(R) * in_d[m]);
            B_f[m].resize(static_cast<size_t>(out_d[m]) * R);
            for (float & v : A_f[m]) v = d_a(rng28);
            for (float & v : B_f[m]) v = d_b(rng28);
        }
        const std::string pack_path = "/tmp/test_ikss_q8.pack";
        {
            FILE * fp = std::fopen(pack_path.c_str(), "wb");
            if (!fp) return 1;
            qc::SelfSpecHeader hdr {};
            std::memcpy(hdr.magic, "IKSS", 4);
            hdr.version = 1; hdr.n_layers = NL; hdr.rank = R;
            hdr.n_embd = E; hdr.n_q_dim = Q; hdr.n_kv_dim = KV; hdr.n_rel_dim = REL;
            hdr.scale = scale; hdr.quant = 0; // Q8_0
            std::fwrite(&hdr, sizeof(hdr), 1, fp);
            for (int m = 0; m < 5; ++m) {
                std::vector<qc::BlockQ8_0> row_q(static_cast<size_t>(in_d[m] / 32));
                for (uint32_t r = 0; r < R; ++r) {
                    qc::quantize_q8_0(&A_f[m][r * in_d[m]], row_q.data(), in_d[m]);
                    std::fwrite(row_q.data(), sizeof(qc::BlockQ8_0), row_q.size(), fp);
                }
                std::vector<qc::BlockQ8_0> row_b(static_cast<size_t>(R / 32));
                for (int r = 0; r < out_d[m]; ++r) {
                    qc::quantize_q8_0(&B_f[m][static_cast<size_t>(r) * R], row_b.data(), static_cast<int>(R));
                    std::fwrite(row_b.data(), sizeof(qc::BlockQ8_0), row_b.size(), fp);
                }
            }
            std::fclose(fp);
        }
        qc::SelfSpecLora lora;
        if (!lora.load(pack_path)) {
            std::fprintf(stderr, "SelfSpecLora failed to load %s\n", pack_path.c_str());
            return 1;
        }
        std::vector<float> x_in[3];
        std::vector<qc::BlockQ8_0> x_q8[3];
        for (int b = 0; b < 3; ++b) {
            x_in[b].resize(E);
            x_q8[b].resize(E / 32);
            for (float & v : x_in[b]) v = d_x(rng28);
            qc::quantize_q8_0(x_in[b].data(), x_q8[b].data(), static_cast<int>(E));
        }
        // Compute FP32 reference for Q, K, V, REL, O on token 0
        auto ref_lora = [&](int m, const std::vector<float> & x) {
            std::vector<float> h(R, 0.0f), y(out_d[m], 0.0f);
            for (uint32_t r = 0; r < R; ++r) {
                double s = 0.0;
                for (int c = 0; c < in_d[m]; ++c) s += A_f[m][r * in_d[m] + c] * x[c];
                h[r] = static_cast<float>(s) * scale;
            }
            for (int r = 0; r < out_d[m]; ++r) {
                double s = 0.0;
                for (uint32_t c = 0; c < R; ++c) s += B_f[m][static_cast<size_t>(r) * R + c] * h[c];
                y[r] = static_cast<float>(s);
            }
            return y;
        };
        std::vector<float> yq(Q, 0.5f), yk(KV, -0.25f), yv(KV, 0.1f), yr(REL, 0.0f), yo(E, 0.3f);
        pool28.begin_active();
        lora.add_qkv_rel_deltas(0, x_q8[0].data(), x_q8[0].data(), x_q8[0].data(),
                                yq.data(), yk.data(), yv.data(), yr.data(), pool28);
        lora.add_delta(0, qc::SelfSpecLora::O, x_q8[0].data(), yo.data(), &pool28);
        pool28.end_active();
        auto rq = ref_lora(0, x_in[0]);
        auto rk = ref_lora(1, x_in[0]);
        auto rv = ref_lora(2, x_in[0]);
        auto rr = ref_lora(3, x_in[0]);
        auto ro = ref_lora(4, x_in[0]);
        for (uint32_t i = 0; i < Q; ++i)   if (!near(yq[i], 0.5f + rq[i], 2e-2f)) { std::fprintf(stderr, "SelfSpec Q mismatch\n"); return 1; }
        for (uint32_t i = 0; i < KV; ++i)  if (!near(yk[i], -0.25f + rk[i], 2e-2f)) { std::fprintf(stderr, "SelfSpec K mismatch\n"); return 1; }
        for (uint32_t i = 0; i < KV; ++i)  if (!near(yv[i], 0.1f + rv[i], 2e-2f)) { std::fprintf(stderr, "SelfSpec V mismatch\n"); return 1; }
        for (uint32_t i = 0; i < REL; ++i) if (!near(yr[i], rr[i], 2e-2f)) { std::fprintf(stderr, "SelfSpec REL mismatch\n"); return 1; }
        for (uint32_t i = 0; i < E; ++i)   if (!near(yo[i], 0.3f + ro[i], 2e-2f)) { std::fprintf(stderr, "SelfSpec O mismatch\n"); return 1; }

        // Batched parity (B=3) vs single-token
        std::vector<float> byq[3] = { std::vector<float>(Q, 0.5f), std::vector<float>(Q, 0.5f), std::vector<float>(Q, 0.5f) };
        const qc::BlockQ8_0 * xp[3] = { x_q8[0].data(), x_q8[1].data(), x_q8[2].data() };
        float * yp[3] = { byq[0].data(), byq[1].data(), byq[2].data() };
        pool28.begin_active();
        lora.add_delta_batch(0, qc::SelfSpecLora::Q, xp, 3, yp, pool28);
        pool28.end_active();
        for (uint32_t i = 0; i < Q; ++i) {
            if (!near(byq[0][i], yq[i], 1e-4f)) {
                std::fprintf(stderr, "SelfSpec batch parity mismatch at %u: got=%f single=%f\n", i, byq[0][i], yq[i]);
                return 1;
            }
        }
        std::remove(pack_path.c_str());
    }

    std::printf("ALL QUANTA_CORE KERNEL & PARSER UNIT TESTS PASSED!\n");
    return 0;
}
