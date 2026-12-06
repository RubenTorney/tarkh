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

// Wave 10: In-process C-ABI for Apple iOS (arm64 / Simulator) & macOS Apple Silicon (Dart FFI / Swift).
// Runs QuantaHttpServer on an internal std::thread listening on 127.0.0.1:<port> — ZERO fork()/exec()!
typedef struct QuantaEmbeddedConfig {
    const char * model_path;      // required: path to Qwen4 or Inkling2 GGUF
    const char * draft_path;      // optional: QE3Q4001 EAGLE-3 .pack, DF2P DFlash2 .pack, or MTP .gguf
    const char * codec_spec;      // optional: "full" (default), "latin", "cyrillic", "chinese", "japanese", "korean", "arabic", "code", or comma-list
    const char * alias;           // optional: model alias (default "tarkh-local")
    const char * api_key;         // optional: Bearer token (empty = no auth)
    int32_t port;                 // 0 = OS assigns free ephemeral loopback port
    int32_t threads;              // 0 = auto-detect Apple P-cores
    int32_t max_ctx;              // default 2048
    int32_t ple_cache_mib;        // default 16
    int32_t embd_cache_mib;       // default 4
    int32_t spec_k;               // default 5 (0 = disable speculative decoding)
    int32_t kv_k8v4;              // 1 = hybrid INT8 K + Q4_0 V KV cache (default 1)
    int32_t spec_tree;            // 1 = read-only hybrid beam-tree verification
    float hot_head_tau;           // default 2.5f (0 = full head)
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

// Returns engine version banner string (e.g. "quanta_core/wave10-apple").
QUANTA_API const char * quanta_engine_version(void);

#ifdef __cplusplus
} // extern "C"
#endif
