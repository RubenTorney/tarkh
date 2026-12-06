import 'apple_engine_ffi_stub.dart'
    if (dart.library.ffi) 'apple_engine_ffi_io.dart'
    as impl;

/// Multi-script output-head codec profiles supported by `quanta_core --codec`.
///
/// Users worldwide can choose their script/alphabet (or combine several with commas,
/// e.g. `"latin,cyrillic"`) on ONE single GGUF file to evict unused token rows from RAM
/// with 100% bit-exact parity for their language + code.
class CodecProfile {
  const CodecProfile({
    required this.spec,
    required this.labelEn,
    required this.labelFr,
  });

  final String spec;
  final String labelEn;
  final String labelFr;

  static const List<CodecProfile> presets = [
    CodecProfile(spec: 'full', labelEn: 'All languages (Full)', labelFr: 'Toutes langues (Complet)'),
    CodecProfile(spec: 'latin', labelEn: 'Latin / EU (FR, EN, ES, DE)', labelFr: 'Latin / EU (FR, EN, ES, DE)'),
    CodecProfile(spec: 'cyrillic', labelEn: 'Russian / Cyrillic', labelFr: 'Russe / Cyrillique'),
    CodecProfile(spec: 'chinese', labelEn: 'Chinese (CJK)', labelFr: 'Chinois (CJK)'),
    CodecProfile(spec: 'japanese', labelEn: 'Japanese (Kana + Kanji)', labelFr: 'Japonais (Kana + Kanji)'),
    CodecProfile(spec: 'korean', labelEn: 'Korean (Hangul)', labelFr: 'Coréen (Hangul)'),
    CodecProfile(spec: 'arabic', labelEn: 'Arabic', labelFr: 'Arabe'),
    CodecProfile(spec: 'indic', labelEn: 'Indic (Devanagari)', labelFr: 'Indien (Devanagari)'),
    CodecProfile(spec: 'code', labelEn: 'Code / ASCII only', labelFr: 'Code / ASCII seul'),
    CodecProfile(spec: 'latin,cyrillic', labelEn: 'Latin + Russian', labelFr: 'Latin + Russe'),
  ];

  static String normalizeSpec(String raw) {
    final cleaned = raw
        .split(',')
        .map((s) => s.trim().toLowerCase())
        .where((s) => s.isNotEmpty)
        .toList();
    return cleaned.isEmpty ? 'full' : cleaned.join(',');
  }
}

/// Configuration for the in-process Apple (iOS/macOS) C-ABI embedded HTTP server.
class AppleEmbeddedConfig {
  const AppleEmbeddedConfig({
    required this.modelPath,
    this.draftPath = '',
    this.codecSpec = 'full',
    this.alias = 'tarkh-local',
    this.apiKey = '',
    this.port = 0,
    this.threads = 0,
    this.maxCtx = 2048,
    this.pleCacheMib = 16,
    this.embdCacheMib = 4,
    this.specK = 5,
    this.kvK8v4 = true,
    this.specTree = true,
    this.hotHeadTau = 2.5,
  });

  final String modelPath;
  final String draftPath;
  final String codecSpec;
  final String alias;
  final String apiKey;
  final int port;
  final int threads;
  final int maxCtx;
  final int pleCacheMib;
  final int embdCacheMib;
  final int specK;
  final bool kvK8v4;
  final bool specTree;
  final double hotHeadTau;
}

/// Cross-platform facade over the `quanta_c_api.hpp` in-process C-ABI.
///
/// Active on Apple iOS (`DynamicLibrary.process()` linking `libquanta_core.a`)
/// and macOS (`libquanta_core.dylib`); compiles to a safe no-op stub on Web.
class AppleEngineFfi {
  const AppleEngineFfi();

  bool get isSupported => impl.isAppleFfiSupported();

  String engineVersion() => impl.engineVersion();

  bool isRunning() => impl.isRunning();

  int boundPort() => impl.boundPort();

  String lastError() => impl.lastError();

  /// Starts `QuantaHttpServer` on an internal C++ `std::thread` (zero `fork`/`exec`).
  /// Returns the bound loopback port (> 0), or throws [StateError] on load error.
  int startEmbedded(AppleEmbeddedConfig config) => impl.startEmbedded(config);

  void stopEmbedded() => impl.stopEmbedded();
}
