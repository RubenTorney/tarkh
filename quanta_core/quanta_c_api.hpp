// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define QUANTA_API __attribute__((visibility("default")))
#else
#define QUANTA_API
#endif

// Tarkh-Turbo v17.4 In-Process C-ABI for Apple iOS (arm64 / Simulator) & macOS Apple Silicon (Dart FFI / Swift).
// Supports TARKH-VQ v1 (.tarkh) & legacy GGUF across Qwen4-35B, MiniCPM5-15B, Inkling-2-Mini, Nanbeige4.3-3B.
// Runs QuantaHttpServer on an internal std::thread listening on 127.0.0.1:<port> — ZERO fork()/exec()!
typedef struct QuantaEmbeddedConfig {
    const char * model_path;      // required: path to .tarkh/.gguf file or directory containing model.tarkh
    const char * draft_path;      // optional: DF2P DFLASH-2 .pack, QE3Q4001 EAGLE-3 .pack, QE3M0001 .bin, or MTP/DSpark .gguf
    const char * codec_spec;      // optional: "full" (default), "latin", "cyrillic", "chinese", "japanese", "korean", "arabic", "code", or comma-list
    const char * alias;           // optional: model alias (default "tarkh-local")
    const char * api_key;         // optional: Bearer token (empty = no auth)
    int32_t port;                 // 0 = OS assigns free ephemeral loopback port
    int32_t threads;              // 0 = auto-detect Apple P-cores
    int32_t max_ctx;              // default 2048 (capped safely by iOS Jetsam anti-crash RAM guard)
    int32_t ple_cache_mib;        // default 16
    int32_t embd_cache_mib;       // default 4
    int32_t spec_k;               // default 5 (0 = disable speculative decoding)
    int32_t kv_k8v4;              // 1 = hybrid INT8 K + Q4_0 V KV cache (default 1)
    int32_t spec_tree;            // 1 = read-only hybrid beam-tree verification
    float hot_head_tau;           // default 2.5f (0 = full head; <0 = per-model Tarkh-Turbo auto tau)

    // Tarkh-Turbo v17.4 / TARKH-VQ v1 appended fields (keep in 1:1 lockstep with Dart FFI _QuantaEmbeddedConfigC)
    const char * ple_path;        // optional: external PLE table path (e.g. qwen4_ple.tarkh)
    const char * hot_head_path;   // optional: HotVocabHead shortlist (.pack / .bin)
    int32_t df2_vocab;            // DFLASH-2 shortlist vocab (0 = auto: 8192 Qwen4/Nanbeige, 12288 MiniCPM5/Inkling2)
    int32_t moe_spec_budget;      // MoE-Spec verify expert cap (0 = auto: 14 Qwen4/Inkling2 .tarkh, ALWAYS 0 EXACT MiniCPM5; <0 = force 0)
    float draft_conf;             // DFLASH-2 draft confidence threshold (default 0.35f; <=0 = auto)
    int32_t kv_sparse_k;          // block-sparse KV top-k (e.g. 64 for MiniCPM5 long context; 0 = auto, <0 = off)
} QuantaEmbeddedConfig;

// Starts the embedded HTTP server on a background thread and blocks until listening (or load error).
// Returns the bound loopback port (> 0) on success, or -1 on error (inspect quanta_last_error()).
QUANTA_API int32_t quanta_start_server_embedded(const QuantaEmbeddedConfig * cfg);

// Cleanly stops the running embedded server and joins its background thread.
QUANTA_API void quanta_stop_server_embedded(void);

// Returns 1 if the embedded server is currently running, 0 otherwise.
QUANTA_API int32_t quanta_server_is_running(void);

// Returns the bound loopback port (> 0) when running, or 0 otherwise.
QUANTA_API int32_t quanta_server_port(void);

// Returns the last error string (empty string if no error). Valid until next call.
QUANTA_API const char * quanta_last_error(void);

// Returns engine version banner string ("quanta_core/tarkh-v2.5.5-apple").
QUANTA_API const char * quanta_engine_version(void);

#ifdef __cplusplus
} // extern "C"
#endif
