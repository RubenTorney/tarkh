import 'dart:convert';
import 'dart:ffi';
import 'dart:io' show Platform;

import 'apple_engine_ffi.dart';

// Exact C-ABI struct layout matching `quanta_core/quanta_c_api.hpp`:
// typedef struct QuantaEmbeddedConfig {
//   const char * model_path;
//   const char * draft_path;
//   const char * codec_spec;
//   const char * alias;
//   const char * api_key;
//   int32_t port, threads, max_ctx, ple_cache_mib, embd_cache_mib, spec_k, kv_k8v4, spec_tree;
//   float hot_head_tau;
// } QuantaEmbeddedConfig;
final class _QuantaEmbeddedConfigC extends Struct {
  external Pointer<Uint8> modelPath;
  external Pointer<Uint8> draftPath;
  external Pointer<Uint8> codecSpec;
  external Pointer<Uint8> alias;
  external Pointer<Uint8> apiKey;

  @Int32()
  external int port;

  @Int32()
  external int threads;

  @Int32()
  external int maxCtx;

  @Int32()
  external int pleCacheMib;

  @Int32()
  external int embdCacheMib;

  @Int32()
  external int specK;

  @Int32()
  external int kvK8v4;

  @Int32()
  external int specTree;

  @Float()
  external double hotHeadTau;
}

typedef _MallocNative = Pointer<Void> Function(IntPtr size);
typedef _MallocDart = Pointer<Void> Function(int size);
typedef _FreeNative = Void Function(Pointer<Void> ptr);
typedef _FreeDart = void Function(Pointer<Void> ptr);

typedef _StartNative = Int32 Function(Pointer<_QuantaEmbeddedConfigC> cfg);
typedef _StartDart = int Function(Pointer<_QuantaEmbeddedConfigC> cfg);
typedef _StopNative = Void Function();
typedef _StopDart = void Function();
typedef _Int0Native = Int32 Function();
typedef _Int0Dart = int Function();
typedef _Str0Native = Pointer<Uint8> Function();
typedef _Str0Dart = Pointer<Uint8> Function();

class _NativeBindings {
  _NativeBindings(this.lib, DynamicLibrary libc)
    : malloc = libc.lookupFunction<_MallocNative, _MallocDart>('malloc'),
      free = libc.lookupFunction<_FreeNative, _FreeDart>('free'),
      start = lib.lookupFunction<_StartNative, _StartDart>(
        'quanta_start_server_embedded',
      ),
      stop = lib.lookupFunction<_StopNative, _StopDart>(
        'quanta_stop_server_embedded',
      ),
      isRunning = lib.lookupFunction<_Int0Native, _Int0Dart>(
        'quanta_server_is_running',
      ),
      port = lib.lookupFunction<_Int0Native, _Int0Dart>('quanta_server_port'),
      lastError = lib.lookupFunction<_Str0Native, _Str0Dart>(
        'quanta_last_error',
      ),
      version = lib.lookupFunction<_Str0Native, _Str0Dart>(
        'quanta_engine_version',
      );

  final DynamicLibrary lib;
  final _MallocDart malloc;
  final _FreeDart free;
  final _StartDart start;
  final _StopDart stop;
  final _Int0Dart isRunning;
  final _Int0Dart port;
  final _Str0Dart lastError;
  final _Str0Dart version;

  Pointer<Uint8> allocUtf8(String value, List<Pointer<Void>> pool) {
    final bytes = utf8.encode(value);
    final mem = malloc(bytes.length + 1);
    if (mem == nullptr) {
      throw StateError('malloc failed allocating ${bytes.length + 1} bytes');
    }
    pool.add(mem);
    final out = mem.cast<Uint8>().asTypedList(bytes.length + 1);
    out.setAll(0, bytes);
    out[bytes.length] = 0;
    return mem.cast<Uint8>();
  }

  String readCString(Pointer<Uint8> ptr) {
    if (ptr == nullptr) return '';
    var len = 0;
    while (ptr[len] != 0) {
      len++;
    }
    return utf8.decode(ptr.asTypedList(len), allowMalformed: true);
  }
}

_NativeBindings? _cached;
bool _probed = false;

_NativeBindings? _bindings() {
  if (_probed) return _cached;
  _probed = true;
  if (!(Platform.isIOS || Platform.isMacOS)) return null;
  final proc = DynamicLibrary.process();
  try {
    _cached = _NativeBindings(proc, proc);
    return _cached;
  } catch (_) {
    if (Platform.isMacOS) {
      for (final candidate in const [
        'libquanta_core.dylib',
        '@rpath/libquanta_core.dylib',
      ]) {
        try {
          _cached = _NativeBindings(DynamicLibrary.open(candidate), proc);
          return _cached;
        } catch (_) {
          // Try next search path.
        }
      }
    }
  }
  return null;
}

bool isAppleFfiSupported() => _bindings() != null;

String engineVersion() {
  final b = _bindings();
  return b == null ? '' : b.readCString(b.version());
}

bool isRunning() {
  final b = _bindings();
  return b != null && b.isRunning() != 0;
}

int boundPort() {
  final b = _bindings();
  return b == null ? 0 : b.port();
}

String lastError() {
  final b = _bindings();
  return b == null
      ? 'quanta_core Apple C-ABI library not linked.'
      : b.readCString(b.lastError());
}

int startEmbedded(AppleEmbeddedConfig config) {
  final b = _bindings();
  if (b == null) {
    throw StateError('quanta_core Apple C-ABI library is not available.');
  }
  final pool = <Pointer<Void>>[];
  try {
    final cfgMem = b.malloc(sizeOf<_QuantaEmbeddedConfigC>());
    if (cfgMem == nullptr) {
      throw StateError('malloc failed for QuantaEmbeddedConfig');
    }
    pool.add(cfgMem);
    final cfgPtr = cfgMem.cast<_QuantaEmbeddedConfigC>();
    final cfg = cfgPtr.ref;
    cfg.modelPath = b.allocUtf8(config.modelPath, pool);
    cfg.draftPath = config.draftPath.isEmpty
        ? nullptr
        : b.allocUtf8(config.draftPath, pool);
    cfg.codecSpec = b.allocUtf8(
      CodecProfile.normalizeSpec(config.codecSpec),
      pool,
    );
    cfg.alias = b.allocUtf8(config.alias, pool);
    cfg.apiKey = config.apiKey.isEmpty
        ? nullptr
        : b.allocUtf8(config.apiKey, pool);
    cfg.port = config.port;
    cfg.threads = config.threads;
    cfg.maxCtx = config.maxCtx;
    cfg.pleCacheMib = config.pleCacheMib;
    cfg.embdCacheMib = config.embdCacheMib;
    cfg.specK = config.specK;
    cfg.kvK8v4 = config.kvK8v4 ? 1 : 0;
    cfg.specTree = config.specTree ? 1 : 0;
    cfg.hotHeadTau = config.hotHeadTau;

    final bound = b.start(cfgPtr);
    if (bound <= 0) {
      final err = b.readCString(b.lastError());
      throw StateError(
        err.isEmpty ? 'Failed to start embedded quanta_core server.' : err,
      );
    }
    return bound;
  } finally {
    for (final p in pool) {
      b.free(p);
    }
  }
}

void stopEmbedded() {
  _bindings()?.stop();
}
