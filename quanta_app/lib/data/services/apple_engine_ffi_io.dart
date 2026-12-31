import 'dart:convert';
import 'dart:ffi';
import 'dart:io' show Directory, File, FileSystemEntity, Platform;

import 'apple_engine_ffi.dart';

// Exact C-ABI struct layout matching `quanta_core/quanta_c_api.hpp` (Tarkh-Turbo v17.4):
// typedef struct QuantaEmbeddedConfig {
//   const char * model_path;
//   const char * draft_path;
//   const char * codec_spec;
//   const char * alias;
//   const char * api_key;
//   int32_t port, threads, max_ctx, ple_cache_mib, embd_cache_mib, spec_k, kv_k8v4, spec_tree;
//   float hot_head_tau;
//   const char * ple_path;
//   const char * hot_head_path;
//   int32_t df2_vocab, moe_spec_budget;
//   float draft_conf;
//   int32_t kv_sparse_k;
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

  external Pointer<Uint8> plePath;
  external Pointer<Uint8> hotHeadPath;

  @Int32()
  external int df2Vocab;

  @Int32()
  external int moeSpecBudget;

  @Float()
  external double draftConf;

  @Int32()
  external int kvSparseK;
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

int nativeConfigStructSize() => sizeOf<_QuantaEmbeddedConfigC>();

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

String _baseName(String path) {
  final cleaned = path.replaceAll('\\', '/');
  final parts = cleaned.split('/').where((s) => s.isNotEmpty).toList();
  return parts.isEmpty ? cleaned : parts.last;
}

bool _isSameDir(String filePath, String dirPath) {
  return File(filePath).parent.path == dirPath;
}

List<File> _collectCompanionFiles(
  String modelDirPath,
  List<String> extraSearchDirs,
) {
  final dirs = <String>[];
  final seenDirs = <String>{};
  void addDir(Directory d) {
    final p = d.path;
    if (p.isEmpty || !seenDirs.add(p)) return;
    try {
      if (d.existsSync()) dirs.add(p);
    } catch (_) {}
  }

  final modelDir = Directory(modelDirPath);
  addDir(modelDir);
  final parent = modelDir.parent;
  if (parent.path != modelDir.path) {
    addDir(parent);
    try {
      if (parent.existsSync()) {
        for (final ent in parent.listSync(followLinks: false)) {
          if (ent is Directory && !_baseName(ent.path).startsWith('.')) {
            addDir(ent);
          }
        }
      }
    } catch (_) {}
  }
  for (final extra in extraSearchDirs) {
    if (extra.isNotEmpty) addDir(Directory(extra));
  }

  final files = <File>[];
  final seenFiles = <String>{};
  for (final d in dirs) {
    try {
      for (final ent in Directory(d).listSync(followLinks: false)) {
        if (ent is File && seenFiles.add(ent.path)) {
          files.add(ent);
        }
      }
    } catch (_) {}
  }
  return files;
}

File? _pickBest(
  Iterable<File> candidates,
  List<int> Function(File f) scoreFn,
) {
  File? best;
  List<int>? bestScore;
  for (final f in candidates) {
    final sc = scoreFn(f);
    if (best == null) {
      best = f;
      bestScore = sc;
      continue;
    }
    var better = false;
    for (var i = 0; i < sc.length && i < bestScore!.length; i++) {
      if (sc[i] != bestScore[i]) {
        better = sc[i] > bestScore[i];
        break;
      }
    }
    if (better) {
      best = f;
      bestScore = sc;
    }
  }
  return best;
}

int _mtimeMs(File f) {
  try {
    return f.lastModifiedSync().millisecondsSinceEpoch;
  } catch (_) {
    return 0;
  }
}

/// Auto-discovers `qwen4_ple.tarkh`, `.tarkh` drafters (`DFLASH-2` / `EAGLE-3`),
/// and `HotVocabHead` companions on iOS/macOS and applies Tarkh-Turbo v17.4
/// per-model defaults without clobbering explicitly supplied caller paths.
AppleEmbeddedConfig resolveEmbeddedConfig(
  AppleEmbeddedConfig config, {
  List<String> extraSearchDirs = const [],
}) {
  final rawPath = config.modelPath.trim();
  if (rawPath.isEmpty) return config;

  // Resolve directory path to its model.tarkh if passed as folder.
  var resolvedModelPath = rawPath;
  var modelDirPath = File(rawPath).parent.path;
  try {
    if (FileSystemEntity.isDirectorySync(rawPath)) {
      modelDirPath = Directory(rawPath).path;
      final prefTarkh = File('$modelDirPath/model.tarkh');
      if (prefTarkh.existsSync()) {
        resolvedModelPath = prefTarkh.path;
      } else {
        for (final ent in Directory(modelDirPath).listSync(followLinks: false)) {
          if (ent is! File) continue;
          final low = _baseName(ent.path).toLowerCase();
          if (low.endsWith('.tarkh') && !low.contains('ple')) {
            resolvedModelPath = ent.path;
            break;
          }
        }
      }
    }
  } catch (_) {}

  final fileName = _baseName(resolvedModelPath).toLowerCase();
  final parentName = _baseName(modelDirPath).toLowerCase();
  final modelLower = '$parentName/$fileName ${config.alias.toLowerCase()}';
  final isTarkh =
      fileName.endsWith('.tarkh') ||
      modelLower.contains('tarkh-v1');
  final isQwen4 =
      modelLower.contains('qwen4') ||
      modelLower.contains('qwen-4') ||
      modelLower.contains('qwen_4');
  final isMiniCpmO =
      modelLower.contains('minicpm-o') ||
      modelLower.contains('minicpm_o') ||
      modelLower.contains('minicpmo');
  final isMiniCpm5 =
      !isMiniCpmO &&
      (modelLower.contains('minicpm5') ||
          modelLower.contains('minicpm-5') ||
          modelLower.contains('minicpm_5'));
  final isInkling = modelLower.contains('inkling');
  final isNanbeige = modelLower.contains('nanbeige');

  final companions = _collectCompanionFiles(modelDirPath, extraSearchDirs);
  final parentDirPath = Directory(modelDirPath).parent.path;

  var plePath = config.plePath;
  var draftPath = config.draftPath;
  var hotHeadPath = config.hotHeadPath;
  var df2Vocab = config.df2Vocab;
  var moeSpecBudget = config.moeSpecBudget;
  var draftConf = config.draftConf;
  var kvSparseK = config.kvSparseK;
  var hotHeadTau = config.hotHeadTau;
  var specK = config.specK;

  if (isTarkh && isQwen4) {
    if (plePath.isEmpty) {
      final pleCand = _pickBest(
        companions.where((f) {
          final n = _baseName(f.path).toLowerCase();
          return n.contains('qwen4') && n.contains('ple') && n.endsWith('.tarkh');
        }),
        (f) => [
          _isSameDir(f.path, modelDirPath) ? 2 : (_isSameDir(f.path, parentDirPath) ? 1 : 0),
          _mtimeMs(f),
        ],
      );
      if (pleCand != null) plePath = pleCand.path;
    }
    if (draftPath.isEmpty && specK > 0) {
      final df2Cand = _pickBest(
        companions.where((f) {
          final n = _baseName(f.path).toLowerCase();
          return n.contains('dflash2') && n.contains('qwen4') && n.endsWith('.pack');
        }),
        (f) {
          final n = _baseName(f.path).toLowerCase();
          return [
            (n.contains('prexon-v9') || n.contains('tarkh-sel') || n.contains('v2.6'))
                ? 5
                : (n.contains('v2.5.pack') || n.contains('v25.pack'))
                    ? 4
                    : (n.contains('v2.5') || n.contains('v25'))
                        ? 3
                        : (n.contains('v2.1') || n.contains('v21') || n.contains('onpolicy'))
                            ? 2
                            : (n.contains('tarkh-v2') ? 1 : 0),
            _isSameDir(f.path, modelDirPath) ? 1 : 0,
            (modelLower.contains('turbo20') && n.contains('turbo20') && n.contains('b8')) ? 1 : 0,
            (modelLower.contains('apex20') && n.contains('apex20') && n.contains('5l')) ? 1 : 0,
            (!n.contains('block12') && !n.contains('slim')) ? 1 : 0,
            n.contains('aligned') ? 1 : 0,
            _mtimeMs(f),
          ];
        },
      );
      final e3Cand = df2Cand ??
          _pickBest(
            companions.where((f) {
              final n = _baseName(f.path).toLowerCase();
              return n.contains('eagle3') && n.contains('qwen4') && n.endsWith('.pack');
            }),
            (f) {
              final n = _baseName(f.path).toLowerCase();
              return [
                _isSameDir(f.path, modelDirPath) ? 1 : 0,
                (modelLower.contains('256e') && n.contains('256e')) ? 1 : 0,
                (n.contains('chat') || n.contains('v5')) ? 1 : 0,
                n.contains('s12k') ? 1 : 0,
                _mtimeMs(f),
              ];
            },
          );
      if (e3Cand != null) draftPath = e3Cand.path;
    }
    if (hotHeadPath.isEmpty) {
      final hotCand = _pickBest(
        companions.where((f) {
          final n = _baseName(f.path).toLowerCase();
          final isE3 = n.contains('eagle3') && n.contains('qwen4') && n.endsWith('.pack');
          final isBin = n.contains('qwen4') && n.contains('hot') && n.endsWith('.bin');
          return isE3 || isBin;
        }),
        (f) {
          final n = _baseName(f.path).toLowerCase();
          return [
            _isSameDir(f.path, modelDirPath) ? 1 : 0,
            (n.contains('s8k') || n.contains('v7')) ? 1 : 0,
            n.contains('slim') ? 1 : 0,
            _mtimeMs(f),
          ];
        },
      );
      if (hotCand != null) hotHeadPath = hotCand.path;
    }
    if (df2Vocab <= 0) df2Vocab = 32768;
    // Tarkh-Spec v3.2 lossless defaults matching EngineProcess.kt & quanta_core:
    // exact 0-ULP full-vocab (hotHeadTau=0.0), exact verify (moeSpecBudget=0), specK=7 under Hazard-K*, draftConf=0.35.
    if (moeSpecBudget < 0) moeSpecBudget = 0;
    if (specK <= 0 || specK == 5) specK = 7;
    if (draftConf <= 0) draftConf = 0.35;
    if (hotHeadTau == 2.5 || hotHeadTau < 0) {
      hotHeadTau = 0.0;
    }
  } else if (isTarkh && isMiniCpmO) {
    final dsparkCand = _pickBest(
      companions.where((f) {
        final n = _baseName(f.path).toLowerCase();
        return n.contains('dspark') &&
            (n.contains('minicpm-o') || n.contains('minicpm_o') || n.contains('minicpmo')) &&
            n.endsWith('.dspk');
      }),
      (f) {
        final n = _baseName(f.path).toLowerCase();
        return [
          n.contains('hot24k') ? 2 : (n.contains('hot16k') ? 1 : 0),
          _isSameDir(f.path, modelDirPath) ? 1 : 0,
          _mtimeMs(f),
        ];
      },
    );
    if (draftPath.isEmpty && specK > 0) {
      if (dsparkCand != null) {
        draftPath = dsparkCand.path;
        specK = 3;
        draftConf = 0.55;
      } else {
        final df2Cand = _pickBest(
          companions.where((f) {
            final n = _baseName(f.path).toLowerCase();
            return n.contains('dflash2') &&
                (n.contains('minicpm-o') || n.contains('minicpm_o') || n.contains('minicpmo')) &&
                n.endsWith('.pack');
          }),
          (f) => [_isSameDir(f.path, modelDirPath) ? 1 : 0, _mtimeMs(f)],
        );
        if (df2Cand != null) {
          draftPath = df2Cand.path;
        }
      }
    }
    moeSpecBudget = 0;
    if (hotHeadTau == 2.5 || hotHeadTau < 0) {
      hotHeadTau = 0.0;
    }
  } else if (isTarkh && isMiniCpm5) {
    final dsparkCand = _pickBest(
      companions.where((f) {
        final n = _baseName(f.path).toLowerCase();
        return n.contains('dspark') &&
            n.endsWith('.dspk') &&
            !n.contains('minicpm-o') &&
            !n.contains('minicpm_o') &&
            !n.contains('minicpmo');
      }),
      (f) {
        final n = _baseName(f.path).toLowerCase();
        return [
          n.contains('hot16k') ? 1 : 0,
          n.contains('d2t12k') ? 1 : 0,
          _isSameDir(f.path, modelDirPath) ? 1 : 0,
          _mtimeMs(f),
        ];
      },
    );
    final e3Cand = _pickBest(
      companions.where((f) {
        final n = _baseName(f.path).toLowerCase();
        return n.contains('eagle3') && n.contains('minicpm5') && n.endsWith('.pack');
      }),
      (f) {
        final n = _baseName(f.path).toLowerCase();
        return [
          (n.contains('v2.1') || n.contains('v21') || n.contains('v22')) ? 1 : 0,
          _isSameDir(f.path, modelDirPath) ? 1 : 0,
          n.contains('tarkh-v2') ? 1 : 0,
          n.contains('apex20pro') ? 1 : 0,
          n.contains('v14') ? 1 : 0,
          (n.contains('chat') || n.contains('v4')) ? 1 : 0,
          n.contains('s12k') ? 1 : 0,
          _mtimeMs(f),
        ];
      },
    );
    if (draftPath.isEmpty && specK > 0) {
      if (dsparkCand != null) {
        draftPath = dsparkCand.path;
        specK = 4;
        draftConf = 0.40;
      } else {
        final df2Cand = _pickBest(
          companions.where((f) {
            final n = _baseName(f.path).toLowerCase();
            return n.contains('dflash2') && n.contains('minicpm5') && n.endsWith('.pack');
          }),
          (f) {
            final n = _baseName(f.path).toLowerCase();
            return [
              _isSameDir(f.path, modelDirPath) ? 1 : 0,
              n.contains('3l') ? 1 : 0,
              _mtimeMs(f),
            ];
          },
        );
        if (df2Cand != null) {
          draftPath = df2Cand.path;
        } else if (e3Cand != null) {
          draftPath = e3Cand.path;
          if (specK == 5) specK = 4;
        }
      }
    }
    if (hotHeadPath.isEmpty) {
      final hotBin = _pickBest(
        companions.where((f) {
          final n = _baseName(f.path).toLowerCase();
          return n.contains('minicpm5') && n.contains('hot') && n.endsWith('.bin');
        }),
        (f) => [_isSameDir(f.path, modelDirPath) ? 1 : 0, _mtimeMs(f)],
      );
      if (e3Cand != null) {
        hotHeadPath = e3Cand.path;
      } else if (hotBin != null) {
        hotHeadPath = hotBin.path;
      }
    }
    if (df2Vocab <= 0) df2Vocab = 12288;
    // STRICTLY 0 EXACT on MiniCPM5 top-16 MoE — NEVER moe_spec_budget=20!
    moeSpecBudget = 0;
    if (kvSparseK == 0 && config.maxCtx >= 8192) kvSparseK = 64;
    if (hotHeadTau == 2.5 || hotHeadTau < 0) {
      hotHeadTau = 0.0;
    }
  } else if (isTarkh && isInkling) {
    if (draftPath.isEmpty && specK > 0) {
      final df2Cand = _pickBest(
        companions.where((f) {
          final n = _baseName(f.path).toLowerCase();
          return n.contains('dflash2') && n.contains('inkling') && n.endsWith('.pack');
        }),
        (f) {
          final n = _baseName(f.path).toLowerCase();
          return [
            (n.contains('v2.1') || n.contains('v21')) ? 1 : 0,
            _isSameDir(f.path, modelDirPath) ? 1 : 0,
            n.contains('aligned') ? 1 : 0,
            _mtimeMs(f),
          ];
        },
      );
      if (df2Cand != null) draftPath = df2Cand.path;
    }
    if (hotHeadPath.isEmpty) {
      final hotCand = _pickBest(
        companions.where((f) {
          final n = _baseName(f.path).toLowerCase();
          final isE3 =
              n.contains('eagle3') &&
              n.contains('inkling') &&
              (n.endsWith('.bin') || n.endsWith('.pack'));
          final isBin = n.contains('inkling') && n.contains('hot') && n.endsWith('.bin');
          return isE3 || isBin;
        }),
        (f) {
          final n = _baseName(f.path).toLowerCase();
          return [
            _isSameDir(f.path, modelDirPath) ? 1 : 0,
            (n.contains('s12k') || n.contains('v7')) ? 1 : 0,
            _mtimeMs(f),
          ];
        },
      );
      if (hotCand != null) hotHeadPath = hotCand.path;
    }
    if (df2Vocab <= 0 && hotHeadPath.isNotEmpty) df2Vocab = 12288;
    if (moeSpecBudget == 0) moeSpecBudget = 14;
    if (hotHeadTau == 2.5 || hotHeadTau < 0) {
      hotHeadTau = 0.0;
    }
  } else if (isTarkh && isNanbeige) {
    if (draftPath.isEmpty && specK > 0) {
      final df2Cand = _pickBest(
        companions.where((f) {
          final n = _baseName(f.path).toLowerCase();
          return n.contains('dflash2') && n.contains('nanbeige') && n.endsWith('.pack');
        }),
        (f) {
          final n = _baseName(f.path).toLowerCase();
          return [
            _isSameDir(f.path, modelDirPath) ? 1 : 0,
            (!n.contains('block16') && !n.contains('block12')) ? 1 : 0,
            n.contains('ultra20bnd-aligned-5l-q4') ? 1 : 0,
            n.contains('b8kd') ? 1 : 0,
            n.contains('aligned') ? 1 : 0,
            _mtimeMs(f),
          ];
        },
      );
      if (df2Cand != null) {
        draftPath = df2Cand.path;
        if (specK == 5) specK = 7;
        if (draftConf == 0.35 || draftConf <= 0) draftConf = 0.55;
      }
    }
    if (hotHeadPath.isEmpty) {
      final hotCand = _pickBest(
        companions.where((f) {
          final n = _baseName(f.path).toLowerCase();
          final isE3 = n.contains('eagle3') && n.contains('nanbeige') && n.endsWith('.pack');
          final isBin = n.contains('nanbeige') && n.contains('hot') && n.endsWith('.bin');
          return isE3 || isBin;
        }),
        (f) {
          final n = _baseName(f.path).toLowerCase();
          return [
            _isSameDir(f.path, modelDirPath) ? 1 : 0,
            (n.contains('freqs8k') || n.contains('v5')) ? 1 : 0,
            _mtimeMs(f),
          ];
        },
      );
      if (hotCand != null) hotHeadPath = hotCand.path;
    }
    if (df2Vocab <= 0) df2Vocab = 8192;
    moeSpecBudget = 0;
    if (hotHeadTau == 2.5 || hotHeadTau < 0) {
      hotHeadTau = 0.0;
    }
  }

  return config.copyWith(
    modelPath: resolvedModelPath,
    draftPath: draftPath,
    plePath: plePath,
    hotHeadPath: hotHeadPath,
    df2Vocab: df2Vocab,
    moeSpecBudget: moeSpecBudget,
    draftConf: draftConf,
    kvSparseK: kvSparseK,
    hotHeadTau: hotHeadTau,
    specK: specK,
  );
}

int startEmbedded(AppleEmbeddedConfig config) {
  final b = _bindings();
  if (b == null) {
    throw StateError('quanta_core Apple C-ABI library is not available.');
  }
  final resolved = resolveEmbeddedConfig(config);
  final pool = <Pointer<Void>>[];
  try {
    final cfgMem = b.malloc(sizeOf<_QuantaEmbeddedConfigC>());
    if (cfgMem == nullptr) {
      throw StateError('malloc failed for QuantaEmbeddedConfig');
    }
    pool.add(cfgMem);
    final cfgPtr = cfgMem.cast<_QuantaEmbeddedConfigC>();
    final cfg = cfgPtr.ref;
    cfg.modelPath = b.allocUtf8(resolved.modelPath, pool);
    cfg.draftPath = resolved.draftPath.isEmpty
        ? nullptr
        : b.allocUtf8(resolved.draftPath, pool);
    cfg.codecSpec = b.allocUtf8(
      CodecProfile.normalizeSpec(resolved.codecSpec),
      pool,
    );
    cfg.alias = b.allocUtf8(resolved.alias, pool);
    cfg.apiKey = resolved.apiKey.isEmpty
        ? nullptr
        : b.allocUtf8(resolved.apiKey, pool);
    cfg.port = resolved.port;
    cfg.threads = resolved.threads;
    cfg.maxCtx = resolved.maxCtx;
    cfg.pleCacheMib = resolved.pleCacheMib;
    cfg.embdCacheMib = resolved.embdCacheMib;
    cfg.specK = resolved.specK;
    cfg.kvK8v4 = resolved.kvK8v4 ? 1 : 0;
    cfg.specTree = resolved.specTree ? 1 : 0;
    cfg.hotHeadTau = resolved.hotHeadTau;
    cfg.plePath = resolved.plePath.isEmpty
        ? nullptr
        : b.allocUtf8(resolved.plePath, pool);
    cfg.hotHeadPath = resolved.hotHeadPath.isEmpty
        ? nullptr
        : b.allocUtf8(resolved.hotHeadPath, pool);
    cfg.df2Vocab = resolved.df2Vocab;
    cfg.moeSpecBudget = resolved.moeSpecBudget;
    cfg.draftConf = resolved.draftConf;
    cfg.kvSparseK = resolved.kvSparseK;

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
