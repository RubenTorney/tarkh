#include "batch_kernels.hpp"
#include "bpe.hpp"
#include "http_server.hpp"
#include "kernels.hpp"
#include "kv_store.hpp"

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
        qc::PagedKvStore kv1, kv2;
        std::vector<bool> swa = {true, false}; // 1 SWA (cap 1024), 1 FULL (cap 4096)
        kv1.init(2, swa, 4096, 1024, 8, 128, "/tmp/qc_test_spill", /*ram_hot_tokens=*/512);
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
        FILE * fp = std::fopen("/tmp/qc_test_kv.bin", "wb");
        assert(fp && kv1.save_active(fp, 1200));
        std::fclose(fp);

        kv2.init(2, swa, 4096, 1024, 8, 128, "/tmp/qc_test_spill", 512);
        fp = std::fopen("/tmp/qc_test_kv.bin", "rb");
        assert(fp && kv2.restore_active(fp, 1200));
        std::fclose(fp);
        std::remove("/tmp/qc_test_kv.bin");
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

    std::printf("ALL QUANTA_CORE KERNEL & PARSER UNIT TESTS PASSED!\n");
    return 0;
}
