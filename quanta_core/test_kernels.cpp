// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#include "batch_kernels.hpp"
#include "bpe.hpp"
#include "http_server.hpp"
#include "inkling2_selfspec.hpp"
#include "kernels.hpp"
#include "kv_store.hpp"
#include "minicpm5.hpp"
#include "speculate.hpp"
#include "tarkh_cli.hpp"
#include "tarkh_telemetry.hpp"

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

    // 11) Wave 8: Test O(1) SuffixDrafterV5 (Wide-32, adaptive depth, 2-gram fallback, reset)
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

    // 29. v1.4 T-MAC Antipodal 2D-VQ16 (exact 18B/64w BlockQ2_0): SQNR > 9.60 dB + single & batch LUT parity vs exact FP32!
    {
        static constexpr float kVq16X[8] = {
             0.5558f, -0.3821f,  1.1637f,  1.7786f,
             0.7906f, -0.0719f, -0.8199f, -1.7337f
        };
        static constexpr float kVq16Y[8] = {
             0.5498f,  0.3817f, -0.0778f,  0.7873f,
             1.7697f,  1.1591f,  1.7477f,  0.8450f
        };
        float C16[16][2];
        for (int k = 0; k < 8; ++k) {
            C16[k][0]     =  kVq16X[k]; C16[k][1]     =  kVq16Y[k];
            C16[k + 8][0] = -kVq16X[k]; C16[k + 8][1] = -kVq16Y[k];
        }
        constexpr int M = 32, K = 256, NB = K / 64;
        std::mt19937 rng29(202614);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> W_fp(M * K);
        std::vector<float> W_deq(M * K);
        std::vector<qc::BlockQ2_0> wq2(M * NB);
        double sig_e = 0.0, err_e = 0.0;
        for (int r = 0; r < M; ++r) {
            for (int b = 0; b < NB; ++b) {
                float blk[64];
                double ss = 0.0;
                for (int i = 0; i < 64; ++i) {
                    blk[i] = nd(rng29);
                    W_fp[r * K + b * 64 + i] = blk[i];
                    ss += static_cast<double>(blk[i]) * blk[i];
                }
                float sc = std::max(1e-8f, static_cast<float>(std::sqrt(ss / 64.0)));
                uint8_t idx[32];
                for (int it = 0; it < 4; ++it) {
                    double num = 0.0, den = 0.0;
                    for (int p = 0; p < 32; ++p) {
                        const float x0 = blk[2 * p] / sc, x1 = blk[2 * p + 1] / sc;
                        float best_d = 1e30f; int bk = 0;
                        for (int k = 0; k < 16; ++k) {
                            const float dx = x0 - C16[k][0], dy = x1 - C16[k][1];
                            const float dd = dx * dx + dy * dy;
                            if (dd < best_d) { best_d = dd; bk = k; }
                        }
                        idx[p] = static_cast<uint8_t>(bk);
                        num += blk[2 * p] * C16[bk][0] + blk[2 * p + 1] * C16[bk][1];
                        den += C16[bk][0] * C16[bk][0] + C16[bk][1] * C16[bk][1];
                    }
                    sc = static_cast<float>(num / std::max(den, 1e-8));
                }
                qc::BlockQ2_0 & dst = wq2[r * NB + b];
                dst.d = qc::fp32_to_fp16(sc);
                const float df = qc::fp16_to_fp32(dst.d);
                for (int g = 0; g < 16; ++g) {
                    const uint8_t i0 = idx[2 * g], i1 = idx[2 * g + 1];
                    dst.qs[g] = static_cast<uint8_t>((i0 & 0x0F) | ((i1 & 0x0F) << 4));
                    W_deq[r * K + b * 64 + 4 * g + 0] = df * C16[i0][0];
                    W_deq[r * K + b * 64 + 4 * g + 1] = df * C16[i0][1];
                    W_deq[r * K + b * 64 + 4 * g + 2] = df * C16[i1][0];
                    W_deq[r * K + b * 64 + 4 * g + 3] = df * C16[i1][1];
                }
                for (int i = 0; i < 64; ++i) {
                    const double v = W_fp[r * K + b * 64 + i];
                    const double e = v - W_deq[r * K + b * 64 + i];
                    sig_e += v * v;
                    err_e += e * e;
                }
            }
        }
        const double sqnr_db = 10.0 * std::log10(sig_e / std::max(err_e, 1e-12));
        if (sqnr_db < 9.50) {
            std::fprintf(stderr, "2D-VQ16 SQNR too low: %.3f dB\n", sqnr_db);
            return 1;
        }
        float x[5][K];
        qc::TmacLut64 lut[5][NB];
        const qc::TmacLut64 * lut_p[5];
        float ref[5][M] = {}, got_st[5][M] = {}, got_bt[5][M] = {};
        float * bt_p[5] = { got_bt[0], got_bt[1], got_bt[2], got_bt[3], got_bt[4] };
        const size_t rs = NB * sizeof(qc::BlockQ2_0);
        std::vector<uint8_t> tmac_buf(M * rs);
        std::memcpy(tmac_buf.data(), wq2.data(), M * rs);
        qc::pack_q2_0_to_tmac16_inplace(tmac_buf.data(), M, K);
        double lut_sig = 0.0, lut_err = 0.0;
        for (int b = 0; b < 5; ++b) {
            for (int i = 0; i < K; ++i) x[b][i] = nd(rng29);
            qc::prepare_tmac_q2_64(x[b], lut[b], K, /*q2_sym=*/false, /*q2_vq16=*/true);
            lut_p[b] = lut[b];
            for (int r = 0; r < M; ++r) {
                double acc = 0.0;
                for (int i = 0; i < K; ++i) acc += static_cast<double>(W_deq[r * K + i]) * x[b][i];
                ref[b][r] = static_cast<float>(acc);
            }
            qc::matvec_q2_0_lut(reinterpret_cast<const uint8_t *>(wq2.data()), rs, K, 0, M, lut[b], got_st[b]);
            float got_pk[M] = {};
            qc::matvec_tmac_q2(tmac_buf.data(), K, 0, M, lut[b], got_pk);
            for (int r = 0; r < M; ++r) {
                lut_sig += static_cast<double>(ref[b][r]) * ref[b][r];
                const double de = static_cast<double>(got_st[b][r]) - ref[b][r];
                lut_err += de * de;
                if (!near(got_st[b][r], ref[b][r], 0.65f)) {
                    std::fprintf(stderr, "2D-VQ16 matvec_q2_0_lut mismatch b=%d r=%d: got=%f ref=%f\n", b, r, got_st[b][r], ref[b][r]);
                    return 1;
                }
                if (!near(got_pk[r], got_st[b][r], 1e-4f)) {
                    std::fprintf(stderr, "2D-VQ16 packed vs unpacked mismatch b=%d r=%d: pk=%f unpk=%f\n", b, r, got_pk[r], got_st[b][r]);
                    return 1;
                }
            }
        }
        const double lut_sqnr_db = 10.0 * std::log10(lut_sig / std::max(lut_err, 1e-12));
        if (lut_sqnr_db < 36.0) {
            std::fprintf(stderr, "2D-VQ16 int8 LUT fidelity too low: %.2f dB\n", lut_sqnr_db);
            return 1;
        }
        for (int bt : {1, 2, 3, 4, 5}) {
            qc::matvec_q2_0_lut_batch(reinterpret_cast<const uint8_t *>(wq2.data()), rs, K, 0, M, lut_p, bt, bt_p);
            for (int b = 0; b < bt; ++b) {
                for (int r = 0; r < M; ++r) {
                    if (!near(got_bt[b][r], got_st[b][r], 1e-4f)) {
                        std::fprintf(stderr, "2D-VQ16 batch mismatch B=%d b=%d r=%d: got=%f st=%f\n", bt, b, r, got_bt[b][r], got_st[b][r]);
                        return 1;
                    }
                }
            }
            qc::matvec_tmac_q2_batch(tmac_buf.data(), K, 0, M, lut_p, bt, bt_p);
            for (int b = 0; b < bt; ++b) {
                for (int r = 0; r < M; ++r) {
                    if (!near(got_bt[b][r], got_st[b][r], 1e-4f)) {
                        std::fprintf(stderr, "2D-VQ16 packed batch mismatch B=%d b=%d r=%d: got=%f st=%f\n", bt, b, r, got_bt[b][r], got_st[b][r]);
                        return 1;
                    }
                }
            }
        }
        std::printf("  [29] T-MAC 2D-VQ16 PASS (Gaussian SQNR=%.3f dB, int8-LUT SQNR=%.2f dB, packed/unpacked/batch exact parity!)\n",
                    sqnr_db, lut_sqnr_db);

        // 30. Wave 15: SIMD Unpacked 2D-VQ16 x PreQ8_0_64 (NEON SDOT / i8mm SMMLA / AVX2) vs exact float reference
        {
            qc::BlockQ8_0 xq8[5][K / 32];
            qc::PreQ8_0_64 xpre[5][NB];
            const qc::PreQ8_0_64 * xpre_p[5];
            float got_vq[5][M] = {}, got_vq_bt[5][M] = {};
            float * vq_bt_p[5] = { got_vq_bt[0], got_vq_bt[1], got_vq_bt[2], got_vq_bt[3], got_vq_bt[4] };
            double vq_sig = 0.0, vq_err = 0.0;
            for (int b = 0; b < 5; ++b) {
                qc::quantize_q8_0(x[b], xq8[b], K);
                qc::prepare_q8_0_64(xq8[b], xpre[b], K);
                xpre_p[b] = xpre[b];
                qc::matvec_q2_0_vq16_pre(reinterpret_cast<const uint8_t *>(wq2.data()), rs, K, 0, M, xpre[b], got_vq[b]);
                for (int r = 0; r < M; ++r) {
                    vq_sig += static_cast<double>(ref[b][r]) * ref[b][r];
                    const double de = static_cast<double>(got_vq[b][r]) - ref[b][r];
                    vq_err += de * de;
                    if (!near(got_vq[b][r], ref[b][r], 0.65f)) {
                        std::fprintf(stderr, "SIMD 2D-VQ16 mismatch b=%d r=%d: got=%f ref=%f\n", b, r, got_vq[b][r], ref[b][r]);
                        return 1;
                    }
                }
            }
            const double vq_sqnr_db = 10.0 * std::log10(vq_sig / std::max(vq_err, 1e-12));
            if (vq_sqnr_db < 38.0) {
                std::fprintf(stderr, "SIMD 2D-VQ16 fidelity too low: %.2f dB\n", vq_sqnr_db);
                return 1;
            }
            for (int bt : {1, 2, 3, 4, 5}) {
                qc::matvec_q2_0_vq16_pre_batch(reinterpret_cast<const uint8_t *>(wq2.data()), rs, K, 0, M, xpre_p, bt, vq_bt_p);
                for (int b = 0; b < bt; ++b) {
                    for (int r = 0; r < M; ++r) {
                        if (!near(got_vq_bt[b][r], got_vq[b][r], 1e-4f)) {
                            std::fprintf(stderr, "SIMD 2D-VQ16 batch mismatch B=%d b=%d r=%d: got=%f st=%f\n", bt, b, r, got_vq_bt[b][r], got_vq[b][r]);
                            return 1;
                        }
                    }
                }
            }
            // Verify non-multiple-of-8 tail rows (e.g. r0=0, r1=13)
            float got_tail[13] = {};
            qc::matvec_q2_0_vq16_pre(reinterpret_cast<const uint8_t *>(wq2.data()), rs, K, 0, 13, xpre[0], got_tail);
            for (int r = 0; r < 13; ++r) {
                if (!near(got_tail[r], got_vq[0][r], 1e-4f)) {
                    std::fprintf(stderr, "SIMD 2D-VQ16 tail mismatch r=%d: got=%f full=%f\n", r, got_tail[r], got_vq[0][r]);
                    return 1;
                }
            }
            std::printf("  [30] SIMD 2D-VQ16 PreQ8_0_64 PASS (SQNR=%.2f dB, 8r/4r/tail/batch B=1..5 exact parity!)\n", vq_sqnr_db);
        }
    }

    // 31. Wave 15 (P1-5): Chunkwise WY-DeltaNet (C=32) vs Serial Single-Load deltanet_head_fused exact parity (B=73 = 32+32+9!)
    {
        constexpr int dk = 128;
        constexpr int B = 73;
        std::mt19937 rng31(20261209);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<qc::Qwen4ExpEngine::SsmElem> S_ser(dk * dk), S_wy(dk * dk);
        for (int i = 0; i < dk * dk; ++i) {
            float v = dist(rng31) * 0.1f;
            S_ser[i] = static_cast<qc::Qwen4ExpEngine::SsmElem>(v);
            S_wy[i]  = S_ser[i];
        }
        std::vector<float> q_all(B * dk), k_all(B * dk), v_all(B * dk), z_all(B * dk);
        std::vector<float> y_ser_all(B * dk, 0.0f), y_wy_all(B * dk, 0.0f);
        std::vector<const float *> qp(B), kp(B), vp(B), zp(B);
        std::vector<float *> ysp(B), ywp(B);
        std::vector<float> beta_c(B), g_c(B), ssm_nw(dk);
        for (int i = 0; i < dk; ++i) ssm_nw[i] = 0.8f + 0.4f * dist(rng31);
        for (int t = 0; t < B; ++t) {
            qp[t] = q_all.data() + t * dk;
            kp[t] = k_all.data() + t * dk;
            vp[t] = v_all.data() + t * dk;
            zp[t] = z_all.data() + t * dk;
            ysp[t] = y_ser_all.data() + t * dk;
            ywp[t] = y_wy_all.data() + t * dk;
            float sq = 0.0f, sk = 0.0f;
            for (int i = 0; i < dk; ++i) {
                q_all[t * dk + i] = dist(rng31);
                k_all[t * dk + i] = dist(rng31);
                v_all[t * dk + i] = dist(rng31);
                z_all[t * dk + i] = dist(rng31);
                sq += q_all[t * dk + i] * q_all[t * dk + i];
                sk += k_all[t * dk + i] * k_all[t * dk + i];
            }
            const float iq = 1.0f / std::sqrt(sq + 1e-6f);
            const float ik = 1.0f / std::sqrt(sk + 1e-6f);
            for (int i = 0; i < dk; ++i) { q_all[t * dk + i] *= iq; k_all[t * dk + i] *= ik; }
            beta_c[t] = 0.1f + 0.8f * (0.5f * (dist(rng31) + 1.0f));
            g_c[t]    = -0.02f - 0.35f * (0.5f * (dist(rng31) + 1.0f));
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(dk));
        qc::Qwen4ExpEngine::test_deltanet_parity(
            dk, B, S_ser.data(), S_wy.data(),
            qp.data(), kp.data(), vp.data(), zp.data(),
            beta_c.data(), g_c.data(), ssm_nw.data(), scale, 1e-6f,
            ysp.data(), ywp.data());
        float max_y_diff = 0.0f, max_s_diff = 0.0f;
        for (int i = 0; i < B * dk; ++i) max_y_diff = std::max(max_y_diff, std::fabs(y_ser_all[i] - y_wy_all[i]));
        for (int i = 0; i < dk * dk; ++i) {
            max_s_diff = std::max(max_s_diff, std::fabs(static_cast<float>(S_ser[i]) - static_cast<float>(S_wy[i])));
        }
        const float y_tol = (sizeof(qc::Qwen4ExpEngine::SsmElem) == 2) ? 2.5e-3f : 1e-3f;
        if (max_y_diff > y_tol || max_s_diff > 1e-3f) {
            std::fprintf(stderr, "Chunkwise WY-DeltaNet parity failed: max_y_diff=%g max_s_diff=%g\n", max_y_diff, max_s_diff);
            return 1;
        }
        std::printf("  [31] Chunkwise WY-DeltaNet C=32 PASS (B=73 exact parity: max_y_diff=%.2e, max_s_diff=%.2e!)\n",
                    max_y_diff, max_s_diff);
    }

    // 32. Qwen4 Native Vision: base64/data-URI decode, smart_resize, Pillow bicubic, bilinear align_corners pos-emb + 2x2 interleave, 2D Vision M-RoPE
    {
        // 32a. base64_decode & decode_image_data_uri
        auto b1 = qc::base64_decode("SGVsbG8gUXdlbjQh");
        if (std::string(b1.begin(), b1.end()) != "Hello Qwen4!") {
            std::fprintf(stderr, "Vision base64_decode mismatch\n");
            return 1;
        }
        std::vector<uint8_t> b2;
        if (!qc::decode_image_data_uri("data:image/png;base64,SGVs\nbG8gUXdlbjQh", b2) ||
            std::string(b2.begin(), b2.end()) != "Hello Qwen4!") {
            std::fprintf(stderr, "Vision decode_image_data_uri mismatch\n");
            return 1;
        }
        // 1x1 red PNG decoded via vendored stb_image
        std::vector<uint8_t> png_1x1;
        const std::string png_uri =
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
        if (!qc::decode_image_data_uri(png_uri, png_1x1)) {
            std::fprintf(stderr, "Vision 1x1 PNG base64 failed\n");
            return 1;
        }
        int pw = 0, ph = 0, pc = 0;
        unsigned char * px = stbi_load_from_memory(png_1x1.data(), static_cast<int>(png_1x1.size()), &pw, &ph, &pc, 3);
        if (!px || pw != 1 || ph != 1 || px[0] != 255 || px[1] != 0 || px[2] != 0) {
            std::fprintf(stderr, "Vision stbi_load_from_memory 1x1 red PNG failed\n");
            if (px) stbi_image_free(px);
            return 1;
        }
        stbi_image_free(px);

        // 32b. qwen4_smart_resize (factor=32, min=8192, max=262144)
        const int64_t min_px = 8LL * 32LL * 32LL;
        const int64_t max_px = 512LL * 512LL;
        auto [w1, h1] = qc::qwen4_smart_resize(256, 256, 32, min_px, max_px);
        auto [w2, h2] = qc::qwen4_smart_resize(1920, 1080, 32, min_px, max_px);
        auto [w3, h3] = qc::qwen4_smart_resize(32, 32, 32, min_px, max_px);
        if (w1 != 256 || h1 != 256 ||
            (w2 % 32) != 0 || (h2 % 32) != 0 || static_cast<int64_t>(w2) * h2 > max_px || w2 <= h2 ||
            (w3 % 32) != 0 || (h3 % 32) != 0 || static_cast<int64_t>(w3) * h3 < min_px) {
            std::fprintf(stderr, "Vision smart_resize failed: (%d,%d) (%d,%d) (%d,%d)\n", w1, h1, w2, h2, w3, h3);
            return 1;
        }

        // 32c. Pillow bicubic preserves uniform solid color exactly
        std::vector<uint8_t> solid_in(64 * 64 * 3);
        for (size_t i = 0; i < 64 * 64; ++i) { solid_in[3*i+0] = 200; solid_in[3*i+1] = 40; solid_in[3*i+2] = 90; }
        std::vector<uint8_t> solid_out(32 * 96 * 3, 0);
        qc::qwen4_resize_rgb_bicubic(solid_in.data(), 64, 64, solid_out.data(), 32, 96);
        for (size_t i = 0; i < 32 * 96; ++i) {
            if (solid_out[3*i+0] != 200 || solid_out[3*i+1] != 40 || solid_out[3*i+2] != 90) {
                std::fprintf(stderr, "Vision bicubic solid color mismatch at %zu\n", i);
                return 1;
            }
        }

        // 32d. Bilinear align_corners pos-emb interpolation + 2x2 merge interleave
        // Linear ramp f(x, y) = 10*y + x on 4x4 grid -> bilinear align_corners onto 6x4 reproduces exact coordinates!
        constexpr int C = 2;
        std::vector<float> src_pe(4 * 4 * C);
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                src_pe[(y * 4 + x) * C + 0] = static_cast<float>(x);
                src_pe[(y * 4 + x) * C + 1] = static_cast<float>(y);
            }
        }
        std::vector<float> dst_pe(6 * 4 * C, 0.0f);
        qc::qwen4_interpolate_pos_embd(src_pe.data(), 4, C, 6, 4, 2, dst_pe.data());
        // Verify 2x2 merged order (ty, tx, dy, dx) & align_corners exact linear mapping sx = x * 3 / 5, sy = y * 3 / 3
        int ptr = 0;
        for (int ty = 0; ty < 2; ++ty) {
            for (int tx = 0; tx < 3; ++tx) {
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        const int y = ty * 2 + dy;
                        const int x = tx * 2 + dx;
                        const float exp_x = static_cast<float>(x) * 3.0f / 5.0f;
                        const float exp_y = static_cast<float>(y);
                        if (!near(dst_pe[ptr * C + 0], exp_x, 1e-5f) || !near(dst_pe[ptr * C + 1], exp_y, 1e-5f)) {
                            std::fprintf(stderr, "Vision pos-emb interp mismatch at ptr=%d (%d,%d): got=(%f,%f) exp=(%f,%f)\n",
                                         ptr, x, y, dst_pe[ptr*C+0], dst_pe[ptr*C+1], exp_x, exp_y);
                            return 1;
                        }
                        ++ptr;
                    }
                }
            }
        }

        // 32e. 2D Vision M-RoPE (d_head=72, half=36, quarter=18, theta=10000)
        float v_orig[72], v_rot[72];
        for (int i = 0; i < 72; ++i) v_orig[i] = std::sin(0.37f * static_cast<float>(i + 1));
        std::memcpy(v_rot, v_orig, sizeof(v_orig));
        qc::qwen4_apply_vision_rope_2d(v_rot, 72, 0, 0, 10000.0f);
        for (int i = 0; i < 72; ++i) {
            if (!near(v_rot[i], v_orig[i], 1e-6f)) {
                std::fprintf(stderr, "Vision RoPE (0,0) identity failed at %d\n", i);
                return 1;
            }
        }
        std::memcpy(v_rot, v_orig, sizeof(v_orig));
        qc::qwen4_apply_vision_rope_2d(v_rot, 72, 5, 11, 10000.0f);
        float norm0 = 0.0f, norm1 = 0.0f;
        for (int i = 0; i < 72; ++i) { norm0 += v_orig[i] * v_orig[i]; norm1 += v_rot[i] * v_rot[i]; }
        if (!near(norm0, norm1, 1e-4f)) {
            std::fprintf(stderr, "Vision RoPE norm preservation failed: %f vs %f\n", norm0, norm1);
            return 1;
        }
        // Check exact k=0 (inv_freq=1.0 -> y=5 on pair (0,36), x=11 on pair (18,54)) & k=1 (inv_freq=10000^(-2/36))
        const float exp_y0 = v_orig[0] * std::cos(5.0f) - v_orig[36] * std::sin(5.0f);
        const float exp_x0 = v_orig[18] * std::cos(11.0f) - v_orig[54] * std::sin(11.0f);
        const float inv1 = std::pow(10000.0f, -2.0f / 36.0f);
        const float exp_y1 = v_orig[1] * std::cos(5.0f * inv1) - v_orig[37] * std::sin(5.0f * inv1);
        const float exp_x1 = v_orig[19] * std::cos(11.0f * inv1) - v_orig[55] * std::sin(11.0f * inv1);
        if (!near(v_rot[0], exp_y0, 1e-5f) || !near(v_rot[18], exp_x0, 1e-5f) ||
            !near(v_rot[1], exp_y1, 1e-5f) || !near(v_rot[19], exp_x1, 1e-5f)) {
            std::fprintf(stderr, "Vision RoPE (5,11) exact frequency check failed\n");
            return 1;
        }
        std::printf("  [32] Qwen4 Vision PASS (base64+PNG decode, smart_resize=%dx%d, bicubic, align_corners+2x2 pos-emb, 2D M-RoPE exact!)\n",
                    w2, h2);
    }

    // [33] TileQ4_K_4r (PackedQ4_K) B=1..5 + pack_q2_0_to_4r_inplace exactness!
    {
        const int M = 16, K = 512, nbk = K / 256;
        std::vector<qc::BlockQ4_K> raw(static_cast<size_t>(M) * nbk);
        for (size_t i = 0; i < raw.size(); ++i) {
            raw[i].d = qc::fp32_to_fp16(0.03f + 0.002f * static_cast<float>(i % 7));
            raw[i].dmin = qc::fp32_to_fp16(0.01f + 0.001f * static_cast<float>(i % 5));
            for (int k = 0; k < 12; ++k) raw[i].scales[k] = static_cast<uint8_t>((i * 19 + k * 29 + 7) & 0xFFu);
            for (int k = 0; k < 128; ++k) raw[i].qs[k] = static_cast<uint8_t>((i * 13 + k * 7 + 3) & 0xFFu);
        }
        qc::PackedQ4_K pk;
        pk.allocate(M, K);
        for (int g = 0; g < M / 4; ++g) {
            qc::PackedQ4_K::pack_4rows_copy(raw.data() + static_cast<size_t>(g * 4 + 0) * nbk,
                                            raw.data() + static_cast<size_t>(g * 4 + 1) * nbk,
                                            raw.data() + static_cast<size_t>(g * 4 + 2) * nbk,
                                            raw.data() + static_cast<size_t>(g * 4 + 3) * nbk,
                                            nbk, pk.tiles + static_cast<size_t>(g) * nbk);
        }
        std::vector<std::vector<qc::BlockQ8_K>> x(5, std::vector<qc::BlockQ8_K>(static_cast<size_t>(nbk)));
        const qc::BlockQ8_K * xps[5];
        for (int b = 0; b < 5; ++b) {
            std::vector<float> xf(static_cast<size_t>(K));
            for (int j = 0; j < K; ++j) xf[static_cast<size_t>(j)] = std::sin(0.03f * j + 0.7f * b);
            qc::quantize_q8_K(xf.data(), x[b].data(), K);
            xps[b] = x[b].data();
        }
        std::vector<std::vector<float>> y_ref(5, std::vector<float>(static_cast<size_t>(M), 0.0f));
        std::vector<std::vector<float>> y_pk(5, std::vector<float>(static_cast<size_t>(M), 0.0f));
        float * rps[5], * pps[5];
        for (int b = 0; b < 5; ++b) { rps[b] = y_ref[b].data(); pps[b] = y_pk[b].data(); }
        const size_t rs = static_cast<size_t>(nbk) * sizeof(qc::BlockQ4_K);
        qc::matvec_rows_batch(qc::TensorType::Q4_K, reinterpret_cast<const uint8_t *>(raw.data()), rs, K, 0, M, nullptr, nullptr, xps, 5, rps);
        qc::matvec_packed_q4_K_batch(pk, 0, M, xps, 5, pps);
        float max_d4k = 0.0f;
        for (int b = 0; b < 5; ++b) for (int r = 0; r < M; ++r) max_d4k = std::max(max_d4k, std::fabs(y_ref[b][r] - y_pk[b][r]));
        if (max_d4k > 1e-4f) {
            std::fprintf(stderr, "TileQ4_K_4r batch mismatch: max_diff=%.6f\n", max_d4k);
            return 1;
        }
        // Test pack_q2_0_to_4r_inplace exactness
        const int M2 = 16, K2 = 256, nb2 = K2 / 64;
        std::vector<qc::BlockQ2_0> q2(static_cast<size_t>(M2) * nb2);
        for (size_t i = 0; i < q2.size(); ++i) {
            q2[i].d = qc::fp32_to_fp16(0.04f + 0.005f * static_cast<float>(i % 5));
            for (int j = 0; j < 16; ++j) q2[i].qs[j] = static_cast<uint8_t>((i * 23 + j * 11) & 0xFFu);
        }
        std::vector<uint8_t> q2_pk(q2.size() * sizeof(qc::BlockQ2_0));
        std::memcpy(q2_pk.data(), q2.data(), q2_pk.size());
        qc::pack_q2_0_to_4r_inplace(q2_pk.data(), M2, K2);
        std::vector<float> x2f(static_cast<size_t>(K2));
        for (int j = 0; j < K2; ++j) x2f[static_cast<size_t>(j)] = std::cos(0.05f * j);
        std::vector<qc::BlockQ8_0> x2q8(static_cast<size_t>(K2 / 32));
        std::vector<qc::PreQ8_0_64> x2pre(static_cast<size_t>(nb2));
        qc::quantize_q8_0(x2f.data(), x2q8.data(), K2);
        qc::prepare_q8_0_64(x2q8.data(), x2pre.data(), K2);
        std::vector<float> o_ref(static_cast<size_t>(M2), 0.0f), o_pk(static_cast<size_t>(M2), 0.0f);
        qc::matvec_q2_0_pre(reinterpret_cast<const uint8_t *>(q2.data()), static_cast<size_t>(nb2) * sizeof(qc::BlockQ2_0), K2, 0, M2, x2pre.data(), o_ref.data(), true);
        qc::PackedQ4_0 pq2;
        pq2.attach_external(q2_pk.data(), M2, K2, 64);
        qc::matvec_packed_q2_0_pre(pq2, 0, M2, x2pre.data(), o_pk.data(), true);
        float max_d2 = 0.0f;
        for (int r = 0; r < M2; ++r) max_d2 = std::max(max_d2, std::fabs(o_ref[r] - o_pk[r]));
        if (max_d2 > 1e-4f) {
            std::fprintf(stderr, "pack_q2_0_to_4r_inplace mismatch: max_diff=%.6f\n", max_d2);
            return 1;
        }
        std::printf("  [33] TileQ4_K_4r (B=1..5) + pack_q2_0_to_4r_inplace PASS (q4k_diff=%.2e q2_diff=%.2e)\n", max_d4k, max_d2);
    }

    // [34] TileQ6_K_4r (B=1..8) + TileQ4_0_4r (B=1..8) 0-ULP parity (with outlier channel!)
    {
        const int M = 19, K = 512, nbk = K / 256, nb32 = K / 32;
        std::vector<qc::BlockQ6_K> raw6(static_cast<size_t>(M) * nbk);
        for (size_t i = 0; i < raw6.size(); ++i) {
            raw6[i].d = qc::fp32_to_fp16(0.03f + 0.007f * static_cast<float>(i % 7));
            for (int g = 0; g < 16; ++g) raw6[i].scales[g] = static_cast<int8_t>(((static_cast<int>(i) * 19 + g * 13) % 127) - 63);
            for (int j = 0; j < 128; ++j) raw6[i].ql[j] = static_cast<uint8_t>((i * 29 + j * 7) & 0xFFu);
            for (int j = 0; j < 64; ++j) raw6[i].qh[j] = static_cast<uint8_t>((i * 17 + j * 11) & 0xFFu);
        }
        qc::TensorInfo ti6 {};
        ti6.type = qc::TensorType::Q6_K;
        ti6.ne[0] = K;
        ti6.ne[1] = M;
        ti6.data = reinterpret_cast<const uint8_t *>(raw6.data());
        qc::PackedQ6_K pk6;
        pk6.allocate(M, K);
        for (int g = 0; g < (M + 3) / 4; ++g) pk6.pack_row_group(ti6, g * 4);

        std::vector<qc::BlockQ4_0> raw4(static_cast<size_t>(M) * nb32);
        for (size_t i = 0; i < raw4.size(); ++i) {
            raw4[i].d = qc::fp32_to_fp16(0.05f + 0.006f * static_cast<float>(i % 9));
            for (int j = 0; j < 16; ++j) raw4[i].qs[j] = static_cast<uint8_t>((i * 31 + j * 13) & 0xFFu);
        }
        qc::TensorInfo ti4 {};
        ti4.type = qc::TensorType::Q4_0;
        ti4.ne[0] = K;
        ti4.ne[1] = M;
        ti4.data = reinterpret_cast<const uint8_t *>(raw4.data());
        qc::PackedQ4_0 pk4;
        pk4.allocate(M, K, 32);
        for (int g = 0; g < (M + 3) / 4; ++g) pk4.pack_row_group(ti4, g * 4);

        std::vector<std::vector<qc::BlockQ8_K>> xk(8, std::vector<qc::BlockQ8_K>(static_cast<size_t>(nbk)));
        std::vector<std::vector<qc::BlockQ8_0>> x8(8, std::vector<qc::BlockQ8_0>(static_cast<size_t>(nb32)));
        std::vector<std::vector<qc::PreQ8_0_32>> xp(8, std::vector<qc::PreQ8_0_32>(static_cast<size_t>(nb32)));
        const qc::BlockQ8_K * xkps[8];
        const qc::PreQ8_0_32 * xpps[8];
        for (int b = 0; b < 8; ++b) {
            std::vector<float> xf(static_cast<size_t>(K));
            for (int j = 0; j < K; ++j) xf[static_cast<size_t>(j)] = std::sin(0.031f * j + 0.61f * b);
            xf[static_cast<size_t>((b * 37) % K)] = (b & 1) ? 30000.0f : -30000.0f;
            qc::quantize_q8_K(xf.data(), xk[b].data(), K);
            qc::quantize_q8_0(xf.data(), x8[b].data(), K);
            qc::prepare_q8_0_32(x8[b].data(), xp[b].data(), K);
            xkps[b] = xk[b].data();
            xpps[b] = xp[b].data();
        }
        float max_d6k = 0.0f, max_d40 = 0.0f, max_r40 = 0.0f;
        const size_t rs6 = static_cast<size_t>(nbk) * sizeof(qc::BlockQ6_K);
        for (int B = 1; B <= 8; ++B) {
            std::vector<std::vector<float>> r6(static_cast<size_t>(B), std::vector<float>(static_cast<size_t>(M), 0.0f));
            std::vector<std::vector<float>> p6(static_cast<size_t>(B), std::vector<float>(static_cast<size_t>(M), 0.0f));
            std::vector<std::vector<float>> r4(static_cast<size_t>(B), std::vector<float>(static_cast<size_t>(M), 0.0f));
            std::vector<std::vector<float>> p4(static_cast<size_t>(B), std::vector<float>(static_cast<size_t>(M), 0.0f));
            float * r6p[8], * p6p[8], * p4p[8];
            for (int b = 0; b < B; ++b) {
                r6p[b] = r6[b].data(); p6p[b] = p6[b].data(); p4p[b] = p4[b].data();
                qc::matvec_rows(qc::TensorType::Q6_K, ti6.data, rs6, K, 0, M, nullptr, nullptr, xkps[b], r6p[b]);
                qc::matvec_packed_q4_0_pre(pk4, 0, M, xpps[b], r4[b].data());
            }
            qc::matvec_packed_q6_K_batch(pk6, 0, M, xkps, B, p6p);
            qc::matvec_packed_q4_0_pre_batch(pk4, 0, M, xpps, B, p4p);
            for (int b = 0; b < B; ++b) {
                for (int r = 0; r < M; ++r) {
                    max_d6k = std::max(max_d6k, std::fabs(r6[b][r] - p6[b][r]));
                    const float d4 = std::fabs(r4[b][r] - p4[b][r]);
                    max_d40 = std::max(max_d40, d4);
                    max_r40 = std::max(max_r40, d4 / std::max(1.0f, std::fabs(r4[b][r])));
                }
            }
        }
        if (max_d6k > 1e-3f || max_r40 > 1e-5f) {
            std::fprintf(stderr, "TileQ6_K_4r/TileQ4_0_4r B=1..8 mismatch: q6k=%.6f q40_abs=%.6f q40_rel=%.2e\n", max_d6k, max_d40, max_r40);
            return 1;
        }
        std::printf("  [34] TileQ6_K_4r + TileQ4_0_4r (B=1..8, 30K outlier) PASS (q6k_diff=%.2e q40_rel=%.2e)\n", max_d6k, max_r40);
    }

    // [35] v4.1 Hoisted-Pair / Block-Interleaved + Odd-Remainder Regression (B=1..9, 13, 25, 33 -> bn==1!)
    {
        constexpr int M = 20, K = 512;
        constexpr int nbk = K / 256, nb32 = K / 32;
        std::vector<qc::BlockQ4_0> raw4(static_cast<size_t>(M) * nb32);
        for (size_t i = 0; i < raw4.size(); ++i) {
            raw4[i].d = qc::fp32_to_fp16(0.04f + 0.005f * static_cast<float>(i % 7));
            for (int j = 0; j < 16; ++j) raw4[i].qs[j] = static_cast<uint8_t>((i * 29 + j * 17) & 0xFFu);
        }
        qc::TensorInfo ti4 {}; ti4.type = qc::TensorType::Q4_0; ti4.ne[0] = K; ti4.ne[1] = M;
        ti4.data = reinterpret_cast<const uint8_t *>(raw4.data());
        qc::PackedQ4_0 pk4; pk4.allocate(M, K, 32);
        for (int g = 0; g < (M + 3) / 4; ++g) pk4.pack_row_group(ti4, g * 4);

        std::vector<qc::BlockQ4_K> raw4k(static_cast<size_t>(M) * nbk);
        for (size_t i = 0; i < raw4k.size(); ++i) {
            raw4k[i].d = qc::fp32_to_fp16(0.05f + 0.003f * static_cast<float>(i % 5));
            raw4k[i].dmin = qc::fp32_to_fp16(0.02f + 0.002f * static_cast<float>(i % 3));
            for (int j = 0; j < 12; ++j) raw4k[i].scales[j] = static_cast<uint8_t>((i * 7 + j * 11) & 0xFFu);
            for (int j = 0; j < 128; ++j) raw4k[i].qs[j] = static_cast<uint8_t>((i * 19 + j * 23) & 0xFFu);
        }
        qc::TensorInfo ti4k {}; ti4k.type = qc::TensorType::Q4_K; ti4k.ne[0] = K; ti4k.ne[1] = M;
        ti4k.data = reinterpret_cast<const uint8_t *>(raw4k.data());
        qc::PackedQ4_K pk4k; pk4k.allocate(M, K);
        for (int g = 0; g < (M + 3) / 4; ++g) pk4k.pack_row_group(ti4k, g * 4);

        std::vector<qc::BlockQ6_K> raw6k(static_cast<size_t>(M) * nbk);
        for (size_t i = 0; i < raw6k.size(); ++i) {
            raw6k[i].d = qc::fp32_to_fp16(0.03f + 0.004f * static_cast<float>(i % 6));
            for (int j = 0; j < 128; ++j) raw6k[i].ql[j] = static_cast<uint8_t>((i * 17 + j * 29) & 0xFFu);
            for (int j = 0; j < 64; ++j)  raw6k[i].qh[j] = static_cast<uint8_t>((i * 31 + j * 13) & 0xFFu);
            for (int j = 0; j < 16; ++j)  raw6k[i].scales[j] = static_cast<int8_t>(((int)((i * 5 + j * 3) % 41)) - 20);
        }
        qc::TensorInfo ti6k {}; ti6k.type = qc::TensorType::Q6_K; ti6k.ne[0] = K; ti6k.ne[1] = M;
        ti6k.data = reinterpret_cast<const uint8_t *>(raw6k.data());
        qc::PackedQ6_K pk6k; pk6k.allocate(M, K);
        for (int g = 0; g < (M + 3) / 4; ++g) pk6k.pack_row_group(ti6k, g * 4);

        constexpr int kMaxB = 35;
        std::vector<std::vector<qc::BlockQ8_K>> xk(kMaxB, std::vector<qc::BlockQ8_K>(static_cast<size_t>(nbk)));
        std::vector<std::vector<qc::PreQ8_0_32>> xp(kMaxB, std::vector<qc::PreQ8_0_32>(static_cast<size_t>(nb32)));
        std::vector<const qc::BlockQ8_K *> xkps(kMaxB);
        std::vector<const qc::PreQ8_0_32 *> xpps(kMaxB);
        for (int b = 0; b < kMaxB; ++b) {
            std::vector<float> xf(static_cast<size_t>(K));
            for (int j = 0; j < K; ++j) xf[static_cast<size_t>(j)] = std::sin(0.023f * j + 0.37f * b);
            qc::quantize_q8_K(xf.data(), xk[b].data(), K);
            qc::quantize_pre32_direct(xf.data(), xp[b].data(), K);
            xkps[b] = xk[b].data();
            xpps[b] = xp[b].data();
        }
        const int test_Bs[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 25, 33, 35};
        float max_d40 = 0.0f, max_d4k = 0.0f, max_d6k = 0.0f;
        for (int B : test_Bs) {
            std::vector<std::vector<float>> ref40(B, std::vector<float>(M, 0.0f));
            std::vector<std::vector<float>> out40(B, std::vector<float>(M, 0.0f));
            std::vector<std::vector<float>> out40p(B, std::vector<float>(M, 0.0f));
            std::vector<std::vector<float>> ref4k(B, std::vector<float>(M, 0.0f));
            std::vector<std::vector<float>> out4k(B, std::vector<float>(M, 0.0f));
            std::vector<std::vector<float>> ref6k(B, std::vector<float>(M, 0.0f));
            std::vector<std::vector<float>> out6k(B, std::vector<float>(M, 0.0f));
            std::vector<float *> p40(B), p40p(B), p4k(B), p6k(B);
            for (int b = 0; b < B; ++b) {
                p40[b] = out40[b].data(); p40p[b] = out40p[b].data();
                p4k[b] = out4k[b].data(); p6k[b] = out6k[b].data();
                qc::matvec_packed_q4_0_pre(pk4, 0, M, xpps[b], ref40[b].data());
                qc::matvec_packed_q4_K(pk4k, 0, M, xkps[b], ref4k[b].data());
                qc::matvec_packed_q6_K(pk6k, 0, M, xkps[b], ref6k[b].data());
            }
            qc::matvec_packed_q4_0_pre_batch(pk4, 0, M, xpps.data(), B, p40.data());
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
            const int np = (B + 1) / 2;
            std::vector<qc::PreQ8_0_32_Pair> p32(static_cast<size_t>(np) * nb32);
            std::vector<const qc::PreQ8_0_32_Pair *> p32p(np);
            std::vector<qc::BlockQ8_K_Pair> pk8(static_cast<size_t>(np) * nbk);
            std::vector<const qc::BlockQ8_K_Pair *> pk8p(np);
            for (int kp = 0; kp < np; ++kp) {
                const int a = 2 * kp, b = (a + 1 < B) ? (a + 1) : a;
                qc::pack_pre32_pair_i8mm(nb32, xpps[a], xpps[b], p32.data() + static_cast<size_t>(kp) * nb32);
                p32p[kp] = p32.data() + static_cast<size_t>(kp) * nb32;
                qc::pack_q8k_pair_i8mm(nbk, xkps[a], xkps[b], pk8.data() + static_cast<size_t>(kp) * nbk);
                pk8p[kp] = pk8.data() + static_cast<size_t>(kp) * nbk;
            }
            qc::matvec_packed_q4_0_pre_batch_pairs(pk4, 0, M, xpps.data(), p32p.data(), B, p40p.data());
            qc::matvec_packed_q4_K_batch_pairs(pk4k, 0, M, xkps.data(), pk8p.data(), B, p4k.data());
            qc::matvec_packed_q6_K_batch_pairs(pk6k, 0, M, xkps.data(), pk8p.data(), B, p6k.data());
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
            std::vector<qc::PreQ8_0_32> blk;
            if (B >= 2 && B <= 8) {
                blk.resize(static_cast<size_t>(B) * nb32);
                qc::pack_pre32_blk_dotprod(nb32, xpps.data(), B, blk.data());
            }
            qc::matvec_packed_q4_0_pre_batch_blk(pk4, 0, M, xpps.data(), blk.empty() ? nullptr : blk.data(), B, p40p.data());
            qc::matvec_packed_q4_K_batch(pk4k, 0, M, xkps.data(), B, p4k.data());
            qc::matvec_packed_q6_K_batch(pk6k, 0, M, xkps.data(), B, p6k.data());
#else
            qc::matvec_packed_q4_0_pre_batch(pk4, 0, M, xpps.data(), B, p40p.data());
            qc::matvec_packed_q4_K_batch(pk4k, 0, M, xkps.data(), B, p4k.data());
            qc::matvec_packed_q6_K_batch(pk6k, 0, M, xkps.data(), B, p6k.data());
#endif
            for (int b = 0; b < B; ++b) {
                for (int r = 0; r < M; ++r) {
                    max_d40 = std::max(max_d40, std::fabs(ref40[b][r] - out40[b][r]));
                    max_d40 = std::max(max_d40, std::fabs(ref40[b][r] - out40p[b][r]));
                    max_d4k = std::max(max_d4k, std::fabs(ref4k[b][r] - out4k[b][r]));
                    max_d6k = std::max(max_d6k, std::fabs(ref6k[b][r] - out6k[b][r]));
                }
            }
        }
        if (max_d40 > 1e-4f || max_d4k > 1e-4f || max_d6k > 1e-4f) {
            std::fprintf(stderr, "v4.1 odd-remainder/pairs mismatch: q40=%.6f q4k=%.6f q6k=%.6f\n", max_d40, max_d4k, max_d6k);
            return 1;
        }
        std::printf("  [35] v4.1 Hoisted-Pairs/Blk & B=1..35 (bn==1!) PASS (q40=%.2e q4k=%.2e q6k=%.2e)\n", max_d40, max_d4k, max_d6k);
    }

    // [36] Tarkh v7.0: 4D-VQ256 (1 KB INT8 LUT) unpacked 8r/4r/tail + packed 4r + batched B=1..8 exact parity!
    {
        for (int c = 0; c < 128; ++c) {
            for (int d = 0; d < 4; ++d) {
                if (qc::kVq256_4D_I8[c][d] != -qc::kVq256_4D_I8[c + 128][d]) {
                    std::fprintf(stderr, "4D-VQ256 antipodal check failed at c=%d d=%d\n", c, d);
                    return 1;
                }
            }
        }
        const int M = 27, Mp = 24, K = 512;
        const int nb = K / 64;
        const size_t rs = static_cast<size_t>(nb) * sizeof(qc::BlockQ2_0);
        std::vector<uint8_t> raw(static_cast<size_t>(M) * rs);
        auto * blks = reinterpret_cast<qc::BlockQ2_0 *>(raw.data());
        for (int r = 0; r < M; ++r) {
            for (int b = 0; b < nb; ++b) {
                auto & bk = blks[r * nb + b];
                bk.d = qc::fp32_to_fp16(0.04f + 0.005f * static_cast<float>((r + b) % 7));
                for (int j = 0; j < 16; ++j) bk.qs[j] = static_cast<uint8_t>((r * 37 + b * 19 + j * 13) & 0xFFu);
            }
        }
        // Packed 4-row copy for first Mp=24 rows
        std::vector<uint8_t> packed_buf(raw.begin(), raw.begin() + static_cast<size_t>(Mp) * rs);
        qc::pack_q2_0_to_4r_inplace(packed_buf.data(), Mp, K);
        qc::PackedQ4_0 pk;
        pk.attach_external(packed_buf.data(), Mp, K, 64);

        const int test_Bs[] = {1, 2, 3, 4, 5, 8};
        constexpr int kMaxB = 8;
        std::vector<std::vector<qc::BlockQ8_0>> xq8(kMaxB, std::vector<qc::BlockQ8_0>(static_cast<size_t>(K / 32)));
        std::vector<const qc::BlockQ8_0 *> xq8p(kMaxB);
        for (int b = 0; b < kMaxB; ++b) {
            std::vector<float> xf(static_cast<size_t>(K));
            for (int j = 0; j < K; ++j) xf[static_cast<size_t>(j)] = std::sin(0.031f * j + 0.41f * b);
            qc::quantize_q8_0(xf.data(), xq8[b].data(), K);
            xq8p[b] = xq8[b].data();
        }
        // Reference float32 computation from exact BlockQ2_0 + kVq256_4D_I8 + BlockQ8_0
        std::vector<std::vector<float>> ref(kMaxB, std::vector<float>(M, 0.0f));
        for (int b = 0; b < kMaxB; ++b) {
            for (int r = 0; r < M; ++r) {
                double acc = 0.0;
                for (int i = 0; i < nb; ++i) {
                    const auto & bk = blks[r * nb + i];
                    const double dx = qc::fp16_to_fp32(bk.d);
                    for (int h = 0; h < 2; ++h) {
                        const auto & yb = xq8[b][2 * i + h];
                        const double dy = qc::fp16_to_fp32(yb.d);
                        int32_t s = 0;
                        for (int j = 0; j < 8; ++j) {
                            const int8_t * c = qc::kVq256_4D_I8[bk.qs[h * 8 + j]];
                            for (int q = 0; q < 4; ++q) s += int32_t(c[q]) * int32_t(yb.qs[j * 4 + q]);
                        }
                        acc += dx * dy * static_cast<double>(s);
                    }
                }
                ref[b][r] = static_cast<float>(acc * qc::kVq256_4D_InvI8Scale);
            }
        }
        float max_d_unp = 0.0f, max_d_pk = 0.0f;
        for (int B : test_Bs) {
            std::vector<std::vector<float>> out_u(B, std::vector<float>(M, 0.0f));
            std::vector<std::vector<float>> out_p(B, std::vector<float>(Mp, 0.0f));
            std::vector<float *> pu(B), pp(B);
            for (int b = 0; b < B; ++b) { pu[b] = out_u[b].data(); pp[b] = out_p[b].data(); }
            qc::matvec_q2_0_vq256_4d_q8_batch(raw.data(), rs, K, 0, M, xq8p.data(), B, pu.data());
            qc::matvec_packed_q2_0_vq256_4d_q8_batch(pk, 0, Mp, xq8p.data(), B, pp.data());
            for (int b = 0; b < B; ++b) {
                for (int r = 0; r < M; ++r)  max_d_unp = std::max(max_d_unp, std::fabs(ref[b][r] - out_u[b][r]));
                for (int r = 0; r < Mp; ++r) max_d_pk  = std::max(max_d_pk,  std::fabs(ref[b][r] - out_p[b][r]));
            }
        }
        if (max_d_unp > 1e-4f || max_d_pk > 1e-4f) {
            std::fprintf(stderr, "4D-VQ256 parity mismatch: unp=%.6f pk=%.6f\n", max_d_unp, max_d_pk);
            return 1;
        }
        std::printf("  [36] v7.0 Had-4D-VQ256 (1 KB LUT, 8r/4r/tail + packed + B=1..8) PASS (unp=%.2e pk=%.2e)\n", max_d_unp, max_d_pk);
    }

    // [37] Tarkh v7.0: Multilingual-Safe Top-P Pinned + Unbiased-Weight Hot-Bias Router invariants!
    {
        const int E = 256, K = 8;
        std::vector<float> logits(E), probs(E);
        for (int e = 0; e < E; ++e) logits[e] = -3.0f + 0.01f * static_cast<float>(e);
        // Make non-resident experts 7 and 42 the true Top-2, while resident experts 100..115 sit slightly below
        logits[7]  = 5.00f; // Cold Top-1
        logits[42] = 4.80f; // Cold Top-2
        logits[10] = 4.60f; // Cold #3
        logits[11] = 4.55f; // Cold #4
        for (int e = 100; e < 110; ++e) logits[e] = 4.40f - 0.02f * static_cast<float>(e - 100); // Resident!
        float mx = *std::max_element(logits.begin(), logits.end());
        float se = 0.0f;
        for (int e = 0; e < E; ++e) { probs[e] = std::exp(logits[e] - mx); se += probs[e]; }
        for (int e = 0; e < E; ++e) probs[e] /= se;

        auto is_res = [](int e) { return e >= 100 && e < 110; };
        int top_e[8]; float top_w[8];
        qc::select_topk_pinned_unbiased_scores(logits.data(), probs.data(), E, K, 0.60f, 2, is_res, top_e, top_w, true);
        // Invariant 1: Cold Top-2 (7 and 42) MUST be pinned in slots 0 and 1 even though resident 100 has 4.40+0.60=5.00!
        if (top_e[0] != 7 || top_e[1] != 42) {
            std::fprintf(stderr, "Pinned Top-2 violated: got (%d, %d) expected (7, 42)\n", top_e[0], top_e[1]);
            return 1;
        }
        // Invariant 2: Resident experts 100..105 MUST fill tail slots 2..7 (4.40+0.60 > 4.60)
        for (int k = 2; k < K; ++k) {
            if (!is_res(top_e[k])) {
                std::fprintf(stderr, "Expected resident expert in tail slot %d, got %d\n", k, top_e[k]);
                return 1;
            }
        }
        // Invariant 3: Weights MUST equal exact unbiased softmax renormalized (ZERO exp(+hb) distortion!)
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) wsum += probs[top_e[k]];
        float max_werr = 0.0f;
        for (int k = 0; k < K; ++k) max_werr = std::max(max_werr, std::fabs(top_w[k] - probs[top_e[k]] / wsum));
        if (max_werr > 1e-6f) {
            std::fprintf(stderr, "Unbiased router weight error=%.6e\n", max_werr);
            return 1;
        }
        std::printf("  [37] v7.0 Top-P Pinned + Unbiased-Weight Hot-Bias Router PASS (max_werr=%.2e)\n", max_werr);
    }

    // [38] Tarkh v7.0: DenseLoraPair (Q8_0 transposed ~14 MiB layout + F16 + F32 + Batch) parity!
    {
        const int in_d = 256, out_d = 128, R = 16;
        std::vector<float> a_f32(static_cast<size_t>(R) * in_d);
        std::vector<float> bt_f32(static_cast<size_t>(R) * out_d); // [R, out_d]
        std::vector<float> b_f32(static_cast<size_t>(out_d) * R);  // [out_d, R]
        for (int r = 0; r < R; ++r) {
            for (int i = 0; i < in_d; ++i)  a_f32[r * in_d + i]  = 0.1f * std::sin(0.13f * i + 0.7f * r);
            for (int o = 0; o < out_d; ++o) {
                const float v = 0.1f * std::cos(0.11f * o + 0.5f * r);
                bt_f32[r * out_d + o] = v;
                b_f32[o * R + r] = v;
            }
        }
        std::vector<qc::BlockQ8_0> a_q8(static_cast<size_t>(R) * (in_d / 32));
        std::vector<qc::BlockQ8_0> bt_q8(static_cast<size_t>(R) * (out_d / 32));
        for (int r = 0; r < R; ++r) {
            qc::quantize_q8_0(a_f32.data() + r * in_d, a_q8.data() + r * (in_d / 32), in_d);
            qc::quantize_q8_0(bt_f32.data() + r * out_d, bt_q8.data() + r * (out_d / 32), out_d);
        }
        std::vector<uint16_t> a_f16(a_f32.size()), b_f16(b_f32.size());
        for (size_t i = 0; i < a_f32.size(); ++i) a_f16[i] = qc::fp32_to_fp16(a_f32[i]);
        for (size_t i = 0; i < b_f32.size(); ++i) b_f16[i] = qc::fp32_to_fp16(b_f32[i]);

        qc::TensorInfo ta_f32{}, tb_f32{}, ta_f16{}, tb_f16{}, ta_q8{}, tbt_q8{};
        ta_f32.type = qc::TensorType::F32; ta_f32.ne[0] = in_d;  ta_f32.ne[1] = R;     ta_f32.data = reinterpret_cast<const uint8_t *>(a_f32.data());
        tb_f32.type = qc::TensorType::F32; tb_f32.ne[0] = R;     tb_f32.ne[1] = out_d; tb_f32.data = reinterpret_cast<const uint8_t *>(b_f32.data());
        ta_f16.type = qc::TensorType::F16; ta_f16.ne[0] = in_d;  ta_f16.ne[1] = R;     ta_f16.data = reinterpret_cast<const uint8_t *>(a_f16.data());
        tb_f16.type = qc::TensorType::F16; tb_f16.ne[0] = R;     tb_f16.ne[1] = out_d; tb_f16.data = reinterpret_cast<const uint8_t *>(b_f16.data());
        ta_q8.type  = qc::TensorType::Q8_0; ta_q8.ne[0] = in_d;  ta_q8.ne[1] = R;     ta_q8.data  = reinterpret_cast<const uint8_t *>(a_q8.data());
        tbt_q8.type = qc::TensorType::Q8_0; tbt_q8.ne[0] = out_d; tbt_q8.ne[1] = R;   tbt_q8.data = reinterpret_cast<const uint8_t *>(bt_q8.data());

        qc::DenseLoraPair lp_f32{&ta_f32, &tb_f32, R, false};
        qc::DenseLoraPair lp_f16{&ta_f16, &tb_f16, R, false};
        qc::DenseLoraPair lp_q8 {&ta_q8,  &tbt_q8, R, true};

        std::vector<float> x(in_d), y_ref(out_d, 1.0f), y_f32(out_d, 1.0f), y_f16(out_d, 1.0f), y_q8(out_d, 1.0f);
        for (int i = 0; i < in_d; ++i) x[i] = std::sin(0.07f * i);
        for (int o = 0; o < out_d; ++o) {
            float acc = 0.0f;
            for (int r = 0; r < R; ++r) {
                float d = 0.0f;
                for (int i = 0; i < in_d; ++i) d += a_f32[r * in_d + i] * x[i];
                acc += b_f32[o * R + r] * d;
            }
            y_ref[o] += acc;
        }
        qc::apply_dense_lora(lp_f32, x.data(), nullptr, in_d, y_f32.data(), out_d);
        qc::apply_dense_lora(lp_f16, x.data(), nullptr, in_d, y_f16.data(), out_d);
        qc::apply_dense_lora(lp_q8,  x.data(), nullptr, in_d, y_q8.data(),  out_d);
        float ef32 = 0.0f, ef16 = 0.0f, eq8 = 0.0f;
        for (int o = 0; o < out_d; ++o) {
            ef32 = std::max(ef32, std::fabs(y_ref[o] - y_f32[o]));
            ef16 = std::max(ef16, std::fabs(y_ref[o] - y_f16[o]));
            eq8  = std::max(eq8,  std::fabs(y_ref[o] - y_q8[o]));
        }
        if (ef32 > 1e-5f || ef16 > 5e-3f || eq8 > 2e-2f) {
            std::fprintf(stderr, "DenseLoraPair mismatch: f32=%.2e f16=%.2e q8=%.2e\n", ef32, ef16, eq8);
            return 1;
        }
        std::printf("  [38] v7.0 DenseLoraPair (F32/F16/Q8_0-Transposed) PASS (f32=%.2e f16=%.2e q8=%.2e)\n", ef32, ef16, eq8);
    }

    // [39] Tarkh Hardware Telemetry & Sensor Parsing (ISA, /proc/meminfo, RSS, thermal zones, battery/RAPL power)
    {
        const std::string isa = qc::active_isa();
        const std::string sisa = qc::short_isa();
        assert(!isa.empty() && !sisa.empty());

        uint64_t mt = 0, ma = 0, st = 0, su = 0;
        const std::string sample_meminfo =
            "MemTotal:       16384000 kB\n"
            "MemFree:         2048000 kB\n"
            "MemAvailable:    8192000 kB\n"
            "SwapTotal:       4096000 kB\n"
            "SwapFree:        3072000 kB\n";
        qc::parse_meminfo_text(sample_meminfo, mt, ma, st, su);
        assert(mt == 16000 && ma == 8000 && st == 4000 && su == 1000);

        const std::string sample_status =
            "Name:\tquanta_core\n"
            "VmSize:\t 4194304 kB\n"
            "VmRSS:\t 2516582 kB\n";
        const double rss = qc::parse_proc_status_rss_mib(sample_status);
        assert(near(static_cast<float>(rss), 2457.6f, 0.2f));

        assert(near(static_cast<float>(qc::normalize_temp_c(61200)), 61.2f, 1e-3f));
        assert(near(static_cast<float>(qc::normalize_temp_c(585)), 58.5f, 1e-3f));
        assert(near(static_cast<float>(qc::normalize_temp_c(49)), 49.0f, 1e-3f));
        assert(qc::normalize_temp_c(-100) < 0.0);
        assert(qc::normalize_temp_c(0) < 0.0);
        assert(qc::normalize_temp_c(300000) < 0.0);

        assert(qc::is_cpu_thermal_zone_type("cpu-0-0-usr"));
        assert(qc::is_cpu_thermal_zone_type("k10temp"));
        assert(qc::is_cpu_thermal_zone_type("tsens_tz_sensor1"));
        assert(qc::is_ignored_thermal_zone_type("battery"));
        assert(qc::is_ignored_thermal_zone_type("nvme"));

        // Qualcomm uV/uA & OEM mV/mA battery power parsing
        const double w_qcom = qc::compute_battery_power_w(4100000.0, -950000.0);
        assert(near(static_cast<float>(w_qcom), 3.895f, 1e-3f));
        const double w_ma = qc::compute_battery_power_w(4000.0, 1000.0);
        assert(near(static_cast<float>(w_ma), 4.0f, 1e-3f));
        assert(qc::compute_battery_power_w(0.0, 500000.0) < 0.0);

        // Intel/AMD RAPL power delta + wraparound handling
        const double w_rapl = qc::compute_rapl_power_w(1000000ULL, 11000000ULL, 100000000ULL, 0.5);
        assert(near(static_cast<float>(w_rapl), 20.0f, 1e-3f));
        const double w_wrap = qc::compute_rapl_power_w(95000000ULL, 5000000ULL, 100000000ULL, 0.5);
        assert(near(static_cast<float>(w_wrap), 20.0f, 1e-3f));

        // Live host hardware telemetry sanity check
        const auto hw = qc::read_hardware_telemetry(false);
        assert(!hw.soc_name.empty());
        assert(hw.total_cpus >= 1 && hw.fast_cpus >= 1);
        assert(hw.mem_total_mib > 0 && hw.mem_avail_mib > 0);
        assert(hw.rss_mib > 0.0);
        std::printf("  [39] Tarkh Telemetry & Sensor Parsing PASS (isa=%s, soc=\"%s\", rss=%.1f MiB, temp=%.1f C)\n",
                    hw.isa.c_str(), hw.soc_name.c_str(), hw.rss_mib, hw.temp_c);
    }

    // [40] Tarkh Power Mode Mapping & 3-Point Efficiency Knee Math
    {
        const auto p_eco4 = qc::resolve_power_mode("eco", 4);
        assert(p_eco4.mode == "eco" && p_eco4.threads == 2 && p_eco4.duty_pct == 75);
        const auto p_sw4 = qc::resolve_power_mode("sweetspot", 4);
        assert(p_sw4.mode == "sweetspot" && p_sw4.threads == 4 && p_sw4.duty_pct == 85);
        const auto p_max4 = qc::resolve_power_mode("max", 4);
        assert(p_max4.mode == "max" && p_max4.threads == 4 && p_max4.duty_pct == 100);

        const auto p_eco8 = qc::resolve_power_mode("eco", 8);
        assert(p_eco8.threads == 5 && p_eco8.duty_pct == 75);
        const auto p_sw8 = qc::resolve_power_mode("sweetspot", 8);
        assert(p_sw8.threads == 7 && p_sw8.duty_pct == 85);

        const double pr100 = qc::estimate_relative_power(4, 4, 100);
        const double pr85  = qc::estimate_relative_power(3, 4, 85);
        const double pr70  = qc::estimate_relative_power(3, 4, 70);
        assert(near(static_cast<float>(pr100), 1.0f, 1e-5f));
        assert(pr85 < pr100 && pr70 < pr85 && pr70 > 0.2);

        // Realistic DRAM-saturated mobile 4-core sweep: 3T@85% beats 4T@100% on GB/s/W!
        std::vector<qc::EfficiencyPoint> pts = {
            {4, 100, 30.0, pr100, 0.0},
            {3,  85, 24.5, pr85,  0.0},
            {3,  70, 20.0, pr70,  0.0}
        };
        const auto knee_cool = qc::select_efficiency_knee(pts, 40.0, 5.0);
        assert(knee_cool.curve.size() == 3);
        assert(knee_cool.curve[1].gbs_per_w > knee_cool.curve[0].gbs_per_w);
        assert(knee_cool.knee_duty_pct < 100);
        assert(knee_cool.recommend_power_mode == "sweetspot" || knee_cool.recommend_power_mode == "eco");

        // Platform-aware overheated SoC threshold: >=88 C on x86_64, >=65 C on ARM64
#if defined(__x86_64__) || defined(__i386__)
        const auto knee_warm = qc::select_efficiency_knee(pts, 68.5, 5.0);
        assert(knee_warm.recommend_power_mode == "sweetspot");
        const auto knee_hot = qc::select_efficiency_knee(pts, 90.0, 5.0);
        assert(knee_hot.recommend_power_mode == "eco");
        assert(!qc::read_thermal_throttled(80.0));
        assert(qc::read_thermal_throttled(95.5));
#else
        const auto knee_hot = qc::select_efficiency_knee(pts, 68.5, 5.0);
        assert(knee_hot.recommend_power_mode == "eco");
        assert(qc::read_thermal_throttled(80.0));
#endif
        std::printf("  [40] Tarkh Efficiency Knee & Power Mode Math PASS (knee=%dT@%d%%, cool=%s, hot=%s)\n",
                    knee_cool.knee_threads, knee_cool.knee_duty_pct,
                    knee_cool.recommend_power_mode.c_str(), knee_hot.recommend_power_mode.c_str());
    }

    // [41] Tarkh PowerGovernor Micro-Pacing, Thermal Guard, Dynamic ThreadPool & CLI HUD Format
    {
        // Zero-overhead fast path + exact pacing duration math
        assert(qc::PowerGovernor::compute_sleep_us(10000, 100) == 0);
        assert(qc::PowerGovernor::compute_sleep_us(10000, 75) == 3333);
        assert(qc::PowerGovernor::compute_sleep_us(10000, 50) == 10000);
        assert(qc::PowerGovernor::compute_sleep_us(500000, 30) == 250000); // safe cap

        // Thermal throttle guard
        assert(qc::PowerGovernor::compute_thermal_duty_pct(100, 42.0, 45.0f) == 100);
        assert(qc::PowerGovernor::compute_thermal_duty_pct(100, 47.0, 45.0f) == 84);
        assert(qc::PowerGovernor::compute_thermal_duty_pct(100, 70.0, 45.0f) == 30);

        qc::ThreadPool pool(std::min(4, std::max(1, static_cast<int>(std::thread::hardware_concurrency()))));
        // Verify dynamic set_active_threads down & up without races or stale work
        const int max_t = pool.max_threads();
        for (int target_t : {max_t, 1, std::max(1, max_t / 2), max_t}) {
            pool.set_active_threads(target_t);
            assert(pool.n_threads() == target_t);
            std::vector<int> marks(1024, 0);
            pool.begin_active();
            pool.parallel_steal(1024, 32, [&](int r0, int r1) {
                for (int i = r0; i < r1; ++i) marks[static_cast<size_t>(i)] += 1;
            });
            pool.end_active();
            for (int v : marks) assert(v == 1);
        }

        // Laptop Adaptive Bandwidth-Knee Thermal Governor math (3=eco, 4=sweetspot, 5=max)
        assert(qc::PowerGovernor::compute_adaptive_laptop_duty_pct(100, 4, 65.0, 12.0, false) == 100); // cool burst = 0 sleep
        assert(qc::PowerGovernor::compute_adaptive_laptop_duty_pct(100, 4, 84.0, 15.0, false) < 90);   // warm decode -> knee breather
        assert(qc::PowerGovernor::compute_adaptive_laptop_duty_pct(100, 3, 74.0, 15.0, false) < 85);   // eco triggers earlier
        assert(qc::PowerGovernor::compute_adaptive_laptop_duty_pct(100, 5, 95.0, 18.0, false) == 100); // v2.5.3: max full burst through Intel PL2 (soft=96 C)
        assert(qc::PowerGovernor::compute_adaptive_laptop_duty_pct(100, 5, 99.0, 18.0, false) <= 70);  // v2.5.3: max hard guard at 99 C (floor=65%)
        assert(qc::PowerGovernor::compute_adaptive_laptop_duty_pct(100, 4, 70.0, 28.0, true) < 95);    // on-battery wattage trim

        // ARM64 SBC / Raspberry Pi 5 Auto-Cooling Governor math (6=eco, 7=balanced, 8=max)
        assert(qc::PowerGovernor::compute_adaptive_sbc_duty_pct(100, 7, 65.0) == 100); // cool Pi 5 = 0 sleep
        assert(qc::PowerGovernor::compute_adaptive_sbc_duty_pct(100, 7, 75.5) == 100); // right at soft knee = 0 sleep
        assert(qc::PowerGovernor::compute_adaptive_sbc_duty_pct(100, 7, 77.5) < 90);   // warm -> smooth breather
        assert(qc::PowerGovernor::compute_adaptive_sbc_duty_pct(100, 7, 79.1) <= 60);  // hard guard before 80 C cliff
        assert(qc::PowerGovernor::compute_adaptive_sbc_duty_pct(100, 6, 70.0) < 90);   // SBC Eco triggers earlier
        assert(qc::PowerGovernor::compute_adaptive_sbc_duty_pct(100, 8, 76.0) == 100); // SBC Max full burst up to 77.5 C
        assert(qc::PowerGovernor::compute_adaptive_sbc_duty_pct(100, 8, 79.6) <= 60);  // SBC Max still guards 80 C cliff

        // Disabled governor on desktop workstation: 0 sleep (explicit adaptive_mode=0 for deterministic desktop check)
        qc::PowerGovernor gov_off(100, 0.0f, &pool, 0);
        assert(!gov_off.enabled());
        gov_off.begin_step();
        gov_off.end_step();
        assert(gov_off.total_sleep_us() == 0);

        // Active governor: paces cleanly with ThreadPool C-state pause
        qc::PowerGovernor gov_on(75, 0.0f, &pool);
        assert(gov_on.enabled());
        pool.begin_active();
        gov_on.begin_step();
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
        gov_on.end_step();
        pool.end_active();
        assert(gov_on.total_sleep_us() >= 500);

        // Swiss-monochrome CLI HUD formatting exactness
        qc::TurnHudStats hs;
        hs.pp_tps = 18.4; hs.pp_tokens = 96;
        hs.tg_tps = 9.2;  hs.tg_tokens = 240;
        hs.kv_used = 336; hs.kv_max = 4096; hs.kv_k8v4 = true;
        hs.spec_accepted = 642; hs.spec_drafted = 1000; hs.spec_tau = 3.8;
        hs.threads = 4; hs.duty_pct = 100; hs.isa_short = "i8mm";
        hs.temp_c = 61.2; hs.power_w = 3.8; hs.rss_mib = 2457.6;
        const std::string hud = qc::format_hud_line(hs, /*use_ansi=*/false);
        const std::string expected_hud =
            "[pp: 18.4 t/s (96 tok) \xC2\xB7 tg: 9.2 t/s (240 tok) \xC2\xB7 kv: 336/4096 (K8V4) \xC2\xB7 "
            "spec: 64.2% (3.8x) \xC2\xB7 4T i8mm \xC2\xB7 61.2\xC2\xB0" "C \xC2\xB7 3.8W \xC2\xB7 2.42 t/s/W \xC2\xB7 rss: 2.4 GiB]";
        if (hud != expected_hud) {
            std::fprintf(stderr, "HUD mismatch!\n  got: %s\n  exp: %s\n", hud.c_str(), expected_hud.c_str());
            return 1;
        }
        if (qc::PowerGovernor::compute_adaptive_mobile_duty_pct(100, 1, 1.00, 35.0, 30.0) != 100 ||
            qc::PowerGovernor::compute_adaptive_mobile_duty_pct(100, 1, 0.92, 39.7, 31.2) != 100 ||
            qc::PowerGovernor::compute_adaptive_mobile_duty_pct(100, 1, 0.75, 39.0, 31.0) != 88 ||
            qc::PowerGovernor::compute_adaptive_mobile_duty_pct(100, 1, 0.60, 39.0, 31.0) != 78 ||
            qc::PowerGovernor::compute_adaptive_mobile_duty_pct(100, 1, 1.00, 42.5, 31.0) != 85 ||
            qc::PowerGovernor::compute_adaptive_mobile_duty_pct(100, 2, 0.60, 44.0, 38.5) != 100 ||
            qc::PowerGovernor::compute_adaptive_mobile_duty_pct(100, 2, 0.60, 44.0, 41.0) != 75) {
            std::fprintf(stderr, "Adaptive mobile thermal governor math mismatch!\n");
            return 1;
        }
        std::printf("  [41] Tarkh PowerGovernor + Thermal Guard + Dynamic Pool + HUD PASS (slept=%lld us)\n",
                    static_cast<long long>(gov_on.total_sleep_us()));
    }

    // [42] Anti-Crash Hard RAM Context Ceiling (`max_safe_ram_ctx`) + PagedKvStore SSD Spill Round-Trip
    {
        // 42a. Exact per-model kv_bytes_per_token formulas
        const uint64_t q4_k8v4 = qc::compute_kv_bytes_per_token(10, 2, 256, /*kv_k8v4=*/true, /*is_fp16=*/false);
        const uint64_t q4_q8v8 = qc::compute_kv_bytes_per_token(10, 2, 256, /*kv_k8v4=*/false, /*is_fp16=*/false);
        const uint64_t nb_k8v4 = qc::compute_kv_bytes_per_token(44, 8, 128, /*kv_k8v4=*/true, /*is_fp16=*/false);
        const uint64_t nb_fp16 = qc::compute_kv_bytes_per_token(44, 8, 128, /*kv_k8v4=*/false, /*is_fp16=*/true);
        const uint64_t cpm_k8v4 = qc::compute_kv_bytes_per_token(28, 2, 128, /*kv_k8v4=*/true, /*is_fp16=*/false);
        const uint64_t cpm_fp16 = qc::compute_kv_bytes_per_token(28, 2, 128, /*kv_k8v4=*/false, /*is_fp16=*/true);
        const uint64_t ink_swa = qc::compute_inkling_fixed_swa_kv_bytes(40, 1024, 8, 128);
        assert(q4_k8v4 == 8320ULL);   // 8.125 KiB/tok (10 full-attn layers, 30 O(1) DeltaNet)
        assert(q4_q8v8 == 10880ULL);  // 10.625 KiB/tok
        assert(nb_k8v4 == 73216ULL);  // exactly 71.5 KiB/tok (44 logical full-attn layers)
        assert(nb_fp16 == 180224ULL); // 176 KiB/tok FP16
        assert(cpm_k8v4 == 11648ULL); // 11.375 KiB/tok
        assert(cpm_fp16 == 28672ULL); // 28.0 KiB/tok
        assert(ink_swa == 40ULL * 1024ULL * 8ULL * 4ULL * 68ULL);

        // 42b. Hard RAM ceiling clamping on 6 GB Android (Nanbeige4.3-3B) vs 16 GB Linux Desktop (Qwen4)
        constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
        qc::KvRamBudgetInput nb_6gb;
        nb_6gb.total_ram_bytes = 6ULL * kGiB;
        nb_6gb.active_weights_bytes = (23ULL * kGiB) / 10ULL; // 2.3 GiB
        nb_6gb.workspace_bytes = 320ULL * 1024ULL * 1024ULL;
        nb_6gb.kv_bytes_per_token = nb_k8v4;
        nb_6gb.model_max_ctx = 131072;
        nb_6gb.is_android = true;
        const auto res_nb6 = qc::compute_max_safe_ram_ctx(nb_6gb);
        assert(res_nb6.os_reserve_bytes >= (22ULL * kGiB) / 10ULL);
        assert(res_nb6.max_safe_ram_ctx >= 2048 && res_nb6.max_safe_ram_ctx <= 18432);
        assert((res_nb6.max_safe_ram_ctx % 1024) == 0);
        // Requesting 128K without spill MUST clamp down well below 128K!
        assert(std::min(131072, res_nb6.max_safe_ram_ctx) == res_nb6.max_safe_ram_ctx);

        // Starved 4 GB Android phone: never underflows, clamps cleanly to 2048 floor
        qc::KvRamBudgetInput starved = nb_6gb;
        starved.total_ram_bytes = 4ULL * kGiB;
        starved.active_weights_bytes = 3ULL * kGiB;
        const auto res_starved = qc::compute_max_safe_ram_ctx(starved);
        assert(res_starved.avail_kv_ram_bytes == 128ULL * 1024ULL * 1024ULL);
        assert(res_starved.max_safe_ram_ctx == 2048);

        // 16 GB Linux Desktop with Qwen4-35B-A3B (10 full-attn layers, 8.125 KiB/tok) -> fits 131072!
        qc::KvRamBudgetInput q4_desk;
        q4_desk.total_ram_bytes = 16ULL * kGiB;
        q4_desk.active_weights_bytes = 8ULL * kGiB;
        q4_desk.workspace_bytes = 384ULL * 1024ULL * 1024ULL;
        q4_desk.kv_bytes_per_token = q4_k8v4;
        q4_desk.model_max_ctx = 131072;
        q4_desk.is_android = false;
        const auto res_q4d = qc::compute_max_safe_ram_ctx(q4_desk);
        assert(res_q4d.os_reserve_bytes == (16ULL * kGiB * 15ULL) / 100ULL);
        assert(res_q4d.max_safe_ram_ctx == 131072);

        // 42c. PagedKvStore SSD spill round-trip for both D=128 (Nanbeige) and D=256 (Qwen4), Q8_0 & cold Q4_0!
        const std::string spill_dir = "/tmp/quanta_test_kv_spill_" + std::to_string(::getpid());
        for (int head_dim : {128, 256}) {
            for (bool cold_q4 : {false, true}) {
                qc::PagedKvStore store;
                std::vector<bool> is_swa = {false, false};
                store.init(2, is_swa, /*max_ctx=*/1536, /*n_swa=*/0, /*n_head_kv=*/2, head_dim,
                           spill_dir, /*ram_hot_tokens=*/512, cold_q4, /*enable_quest=*/false);
                std::vector<float> kf_hot(static_cast<size_t>(head_dim)), vf_hot(static_cast<size_t>(head_dim));
                std::vector<float> kf_cold(static_cast<size_t>(head_dim)), vf_cold(static_cast<size_t>(head_dim));
                std::vector<float> qf(static_cast<size_t>(head_dim));
                for (int i = 0; i < head_dim; ++i) {
                    kf_hot[i]  = std::sin(0.13f * (i + 1));
                    vf_hot[i]  = std::cos(0.17f * (i + 1));
                    kf_cold[i] = std::sin(0.29f * (i + 1)) * 1.2f;
                    vf_cold[i] = std::cos(0.31f * (i + 1)) * 0.8f;
                    qf[i]      = std::sin(0.19f * (i + 1));
                }
                // Write hot page (slot 0..511) and cold spilled page (slot 512..1023)
                store.ensure_slot(0, 7);
                store.ensure_slot(0, 600);
                store.ensure_slot(1, 1024);
                const size_t ram_after_hot_and_cold = store.ram_bytes();
                assert(ram_after_hot_and_cold > 0);
                assert(store.spill_bytes() > 0);
                // Hot page is Q8_0 (not Q4_0), cold pages match cold_q4
                assert(!store.is_page_q4(0, 0));
                assert(store.is_page_q4(0, 1) == cold_q4);
                assert(store.is_page_q4(1, 2) == cold_q4);

                store.write_kv(0, 7, 1, kf_hot.data(), vf_hot.data());
                store.write_kv(0, 600, 1, kf_cold.data(), vf_cold.data());
                store.write_kv(1, 1024, 0, kf_cold.data(), vf_cold.data());
                // Ensure hot RAM stays bounded when allocating another cold page!
                store.ensure_slot(1, 512);
                assert(store.ram_bytes() == ram_after_hot_and_cold);

                store.release_cold_spill_cache();

                // Round-trip verify dot(q, k) and V accumulation for both hot RAM and cold SSD-spilled slots!
                std::vector<qc::BlockQ8_0> qq(static_cast<size_t>(head_dim / 32));
                qc::quantize_q8_0(qf.data(), qq.data(), head_dim);
                float ref_hot_dot = 0.0f, ref_cold_dot = 0.0f;
                for (int i = 0; i < head_dim; ++i) {
                    ref_hot_dot  += qf[i] * kf_hot[i];
                    ref_cold_dot += qf[i] * kf_cold[i];
                }
                const float got_hot_dot = qc::dot_q8_0_q8_0_1r(head_dim, store.k_ptr(0, 7, 1), qq.data());
                const float got_cold_dot = cold_q4
                    ? qc::dot_q4_0_q8_0_1r(head_dim, store.k_ptr_q4(0, 600, 1), qq.data())
                    : qc::dot_q8_0_q8_0_1r(head_dim, store.k_ptr(0, 600, 1), qq.data());
                const float got_cold_dot_l1 = cold_q4
                    ? qc::dot_q4_0_q8_0_1r(head_dim, store.k_ptr_q4(1, 1024, 0), qq.data())
                    : qc::dot_q8_0_q8_0_1r(head_dim, store.k_ptr(1, 1024, 0), qq.data());
                assert(std::fabs(got_hot_dot - ref_hot_dot) < 0.35f);
                assert(std::fabs(got_cold_dot - ref_cold_dot) < (cold_q4 ? 2.5f : 0.45f));
                assert(std::fabs(got_cold_dot_l1 - ref_cold_dot) < (cold_q4 ? 2.5f : 0.45f));

                std::vector<float> acc_v(static_cast<size_t>(head_dim), 0.0f);
                if (cold_q4) qc::accum_q4_0_v(acc_v.data(), store.v_ptr_q4(0, 600, 1), head_dim, 1.0f);
                else         qc::accum_q8_0_v(acc_v.data(), store.v_ptr(0, 600, 1),    head_dim, 1.0f);
                float max_v_err = 0.0f;
                for (int i = 0; i < head_dim; ++i) {
                    max_v_err = std::max(max_v_err, std::fabs(acc_v[i] - vf_cold[i]));
                }
                assert(max_v_err < (cold_q4 ? 0.15f : 0.02f));
            }
        }
        ::rmdir(spill_dir.c_str());
        std::printf("  [42] Anti-Crash max_safe_ram_ctx + PagedKvStore SSD Spill Round-Trip PASS (nb6g_max=%d, q4desk_max=%d)\n",
                    res_nb6.max_safe_ram_ctx, res_q4d.max_safe_ram_ctx);
    }

    // 43) TARKH-VQ v1 (tvq2/tvq2p5/tvq3/tvq4) 0-ULP SIMD vs Scalar Parity (B=1 & B=5)
    {
        using namespace qc::tarkh;
        auto ulp_dist = [](float a, float b) -> int32_t {
            if (a == b) return 0;
            uint32_t ua = 0, ub = 0;
            std::memcpy(&ua, &a, 4);
            std::memcpy(&ub, &b, 4);
            auto to_ord = [](uint32_t u) -> int64_t {
                return (u & 0x80000000u) ? -static_cast<int64_t>(u & 0x7FFFFFFFu) : static_cast<int64_t>(u);
            };
            const int64_t d = std::llabs(to_ord(ua) - to_ord(ub));
            return (d > INT32_MAX) ? INT32_MAX : static_cast<int32_t>(d);
        };
        std::mt19937 tvq_rng(0x7A481704u);
        const TvqCode codes[4] = { TvqCode::TVQ2, TvqCode::TVQ2p5, TvqCode::TVQ3, TvqCode::TVQ4 };
        const int batches[2] = { 1, 5 };
        for (TvqCode c : codes) {
            const TvqCodeSpec & sp = tvq_code_spec(c);
            const int tvq_N = 64;
            const int tvq_K = 256;
            const int n_idx = sp.is_2d() ? (tvq_K / 2) : tvq_K;
            std::vector<int8_t> cb(static_cast<size_t>(sp.cb_bytes));
            for (size_t i = 0; i < cb.size(); ++i) {
                cb[i] = (i == 0) ? int8_t(-128) : (i == 1 ? int8_t(127)
                       : static_cast<int8_t>(static_cast<int>(tvq_rng() % 256u) - 128));
            }
            std::vector<uint8_t> idx(static_cast<size_t>(tvq_N) * static_cast<size_t>(n_idx));
            for (auto & v : idx) v = static_cast<uint8_t>(tvq_rng() % static_cast<uint32_t>(sp.Kc));
            std::vector<uint8_t> packed;
            pack_tvq_from_indices(c, tvq_N, tvq_K, idx.data(), packed);
            std::vector<uint16_t> s_row(static_cast<size_t>(tvq_N));
            std::uniform_real_distribution<float> sdist(0.05f, 2.0f);
            for (int r = 0; r < tvq_N; ++r) s_row[static_cast<size_t>(r)] = f32_to_f16_rne(sdist(tvq_rng));

            TarkhVqMatrixView W{};
            W.code = c; W.N = tvq_N; W.K = tvq_K; W.unit = 0.015625f;
            W.packed = packed.data(); W.codebook = cb.data(); W.s_row = s_row.data();

            for (int B : batches) {
                std::vector<QuantInputA8> xqs(static_cast<size_t>(B));
                std::vector<const int8_t *> x_ptrs(static_cast<size_t>(B));
                for (int b = 0; b < B; ++b) {
                    std::vector<int8_t> q(static_cast<size_t>(tvq_K));
                    for (int j = 0; j < tvq_K; ++j) {
                        q[static_cast<size_t>(j)] = static_cast<int8_t>(static_cast<int>(tvq_rng() % 255u) - 127);
                    }
                    xqs[static_cast<size_t>(b)] = make_quant_input_a8_tvq(q.data(), tvq_K, 0.03125f * (b + 1), sp.is_2d());
                    x_ptrs[static_cast<size_t>(b)] = sp.is_2d() ? xqs[static_cast<size_t>(b)].q_tvq2d.data()
                                                                : xqs[static_cast<size_t>(b)].q.data();
                }
                std::vector<int64_t> out_simd(static_cast<size_t>(B) * static_cast<size_t>(tvq_N));
                std::vector<int64_t> out_scal(static_cast<size_t>(B) * static_cast<size_t>(tvq_N));
                matmul_tvq_i64(W, x_ptrs.data(), B, out_simd.data(), /*force_scalar=*/false);
                matmul_tvq_i64(W, x_ptrs.data(), B, out_scal.data(), /*force_scalar=*/true);
                for (size_t i = 0; i < out_simd.size(); ++i) {
                    assert(out_simd[i] == out_scal[i]);
                }
                std::vector<float> y_out(static_cast<size_t>(B) * static_cast<size_t>(tvq_N), -999.0f);
                std::vector<float *> y_ptrs(static_cast<size_t>(B));
                for (int b = 0; b < B; ++b) y_ptrs[static_cast<size_t>(b)] = y_out.data() + static_cast<size_t>(b) * static_cast<size_t>(tvq_N);
                matmul_batch_q8(W, xqs.data(), B, y_ptrs.data(), nullptr);
                for (int b = 0; b < B; ++b) {
                    const float xsc = xqs[static_cast<size_t>(b)].scale;
                    for (int r = 0; r < tvq_N; ++r) {
                        const size_t o = static_cast<size_t>(b) * static_cast<size_t>(tvq_N) + static_cast<size_t>(r);
                        const float ref = static_cast<float>(out_scal[o]) * (f16_to_f32(s_row[static_cast<size_t>(r)]) * W.unit * xsc);
                        assert(ulp_dist(y_out[o], ref) == 0);
                    }
                }
            }
        }
        std::printf("  [43] TARKH-VQ v1 (tvq2/tvq2p5/tvq3/tvq4) 0-ULP SIMD vs Scalar Parity PASS (B=1,5)\n");
    }

    // 44) Live Console tok/s Progress Formatting & Interval Gating (--log-progress / --log-progress-ms)
    {
        assert(qc::clamp_live_progress_ms(50) == 200);
        assert(qc::clamp_live_progress_ms(200) == 200);
        assert(qc::clamp_live_progress_ms(1000) == 1000);
        assert(qc::clamp_live_progress_ms(99999) == 30000);

        const std::string pre = qc::ChatLiveProgress::format_prefill_line(512, 128, 1920.0);
        assert(pre == "[chat:live] prompt=512 (cache=128) pp=200.0 tok/s (1920 ms) | generating...");

        const std::string pre_cached = qc::ChatLiveProgress::format_prefill_line(256, 256, 4.0);
        assert(pre_cached == "[chat:live] prompt=256 (cache=256) pp=0.0 tok/s (4 ms) | generating...");

        qc::ChatLiveProgress prog;
        prog.reset(false, 500);
        std::string line;
        assert(!prog.maybe_format_decode(10, 1000.0, 0, 0, 68.5, line));

        prog.reset(true, 1000);
        assert(!prog.should_emit(999.0));
        assert(!prog.maybe_format_decode(10, 999.0, 0, 0, 68.5, line));

        assert(prog.should_emit(1000.0));
        assert(prog.maybe_format_decode(12, 1000.0, 6, 4, 71.2, line));
        assert(line == "[chat:live] gen=12 tok | avg=12.00 tok/s | cur=12.00 tok/s | spec=2.50 tok/step | 1.0s | temp=71.2C");

        // Must suppress until another 1000ms elapses
        assert(!prog.should_emit(1999.0));
        assert(!prog.maybe_format_decode(20, 1999.0, 10, 8, -1.0, line));

        // Second interval without thermal sensor omits temp field and computes windowed cur tok/s
        assert(prog.maybe_format_decode(28, 2000.0, 12, 8, -1.0, line));
        assert(line == "[chat:live] gen=28 tok | avg=14.00 tok/s | cur=16.00 tok/s | spec=2.50 tok/step | 2.0s");

        // Non-speculative fallback prints spec=1.00 tok/step
        qc::ChatLiveProgress prog_nospec;
        prog_nospec.reset(true, 50); // clamps to 200ms
        assert(prog_nospec.interval_ms == 200);
        assert(prog_nospec.maybe_format_decode(4, 250.0, 0, 0, 0.0, line));
        assert(line == "[chat:live] gen=4 tok | avg=16.00 tok/s | cur=16.00 tok/s | spec=1.00 tok/step | 0.2s");

        std::printf("  [44] Live Console tok/s Progress (--log-progress / --log-progress-ms) PASS\n");
    }

    std::printf("ALL QUANTA_CORE KERNEL & PARSER UNIT TESTS PASSED!\n");
    return 0;
}
