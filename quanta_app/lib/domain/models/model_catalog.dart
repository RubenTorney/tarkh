import '../../data/services/native_engine.dart';
import 'app_language.dart';

/// Physical device RAM tiers for Tarkh's mobile model recommendations.
enum RamTier {
  ram6(
    nominalGb: 6,
    safeModelBudgetGb: 2.2,
    labelEn: '6 GB RAM',
    labelFr: '6 Go RAM',
    shortLabelEn: '6 GB',
    shortLabelFr: '6 Go',
  ),
  ram8(
    nominalGb: 8,
    safeModelBudgetGb: 4.5,
    labelEn: '8 GB RAM',
    labelFr: '8 Go RAM',
    shortLabelEn: '8 GB',
    shortLabelFr: '8 Go',
  ),
  ram12(
    nominalGb: 12,
    safeModelBudgetGb: 6.5,
    labelEn: '12 GB RAM',
    labelFr: '12 Go RAM',
    shortLabelEn: '12 GB',
    shortLabelFr: '12 Go',
  ),
  ram24(
    nominalGb: 24,
    safeModelBudgetGb: 15.5,
    labelEn: '16–24 GB RAM',
    labelFr: '16–24 Go RAM',
    shortLabelEn: '16–24 GB',
    shortLabelFr: '16–24 Go',
  );

  const RamTier({
    required this.nominalGb,
    required this.safeModelBudgetGb,
    required this.labelEn,
    required this.labelFr,
    required this.shortLabelEn,
    required this.shortLabelFr,
  });

  final int nominalGb;
  final double safeModelBudgetGb;
  final String labelEn;
  final String labelFr;
  final String shortLabelEn;
  final String shortLabelFr;

  String label(AppLanguage lang) => lang.text(labelEn, labelFr);
  String shortLabel(AppLanguage lang) => lang.text(shortLabelEn, shortLabelFr);

  /// Maps raw Linux/Android `MemTotal` bytes (where e.g. a 12 GB phone reports
  /// ~10.9–11.4 GiB) into the corresponding commercial RAM tier.
  static RamTier fromTotalBytes(int totalBytes) {
    final gib = totalBytes / 1073741824.0;
    if (gib < 6.5) return RamTier.ram6;
    if (gib < 9.5) return RamTier.ram8;
    if (gib < 14.0) return RamTier.ram12;
    return RamTier.ram24;
  }

  /// Estimates commercial RAM size in GB from raw `MemTotal` bytes.
  static double nominalDeviceRamGb(int totalBytes) {
    final gib = totalBytes / 1073741824.0;
    if (gib < 4.5) return 4.0;
    if (gib < 6.5) return 6.0;
    if (gib < 9.5) return 8.0;
    if (gib < 14.0) return 12.0;
    if (gib < 18.0) return 16.0;
    return 24.0;
  }
}

enum ModelArchitecture {
  dense(labelEn: 'Dense', labelFr: 'Dense'),
  hybrid(labelEn: 'Hybrid', labelFr: 'Hybride'),
  moe(labelEn: 'MoE', labelFr: 'MoE');

  const ModelArchitecture({required this.labelEn, required this.labelFr});
  final String labelEn;
  final String labelFr;

  String label(AppLanguage lang) => lang.text(labelEn, labelFr);
}

enum ModelCapability {
  fast(labelEn: 'Ultra-fast', labelFr: 'Ultra-rapide'),
  moe(labelEn: 'MoE', labelFr: 'MoE'),
  browserUse(labelEn: 'Browser-Use', labelFr: 'Browser-Use'),
  multimodal(labelEn: 'Vision / Audio', labelFr: 'Vision / Audio'),
  french(labelEn: 'French', labelFr: 'Français'),
  coding(labelEn: 'Code', labelFr: 'Code');

  const ModelCapability({required this.labelEn, required this.labelFr});
  final String labelEn;
  final String labelFr;

  String label(AppLanguage lang) => lang.text(labelEn, labelFr);
}

enum ModelFit {
  recommended,
  comfortable,
  tight,
  tooLarge,
}

/// Spotlight discovery filters for the RAM-aware Model Library.
enum CatalogSpotlightFilter {
  all,
  recommended,
  abliterated,
  withDrafter,
  unpruned,
  vision,
}

/// Companion artifact bundled with a base GGUF model (speculative drafter,
/// vision projector, or MoE layer prefetcher).
class BundleCompanionFile {
  const BundleCompanionFile({
    required this.fileName,
    required this.downloadUrl,
    required this.sizeGb,
    required this.kind,
    required this.labelEn,
    required this.labelFr,
    this.sha256,
  });

  static BundleCompanionFile? fromJson(Map<String, dynamic> json) {
    final fileName = (json['fileName'] as String?)?.trim() ?? '';
    final downloadUrl = (json['downloadUrl'] as String?)?.trim() ?? '';
    final sizeGb = (json['sizeGb'] as num?)?.toDouble();
    final kind = (json['kind'] as String?)?.trim() ?? '';
    final labelEn = (json['labelEn'] as String?)?.trim() ?? '';
    final labelFr = (json['labelFr'] as String?)?.trim() ?? labelEn;
    final sha256 = (json['sha256'] as String?)?.trim();
    if (fileName.isEmpty || downloadUrl.isEmpty || sizeGb == null || sizeGb < 0 || kind.isEmpty) {
      return null;
    }
    return BundleCompanionFile(
      fileName: fileName,
      downloadUrl: downloadUrl,
      sizeGb: sizeGb,
      kind: kind,
      labelEn: labelEn.isEmpty ? fileName : labelEn,
      labelFr: labelFr.isEmpty ? fileName : labelFr,
      sha256: (sha256 != null && sha256.isNotEmpty) ? sha256 : null,
    );
  }

  final String fileName;
  final String downloadUrl;
  final double sizeGb;

  /// One of `'ple'`, `'drafter'`, `'vision'`, or `'predictor'`.
  final String kind;
  final String labelEn;
  final String labelFr;
  final String? sha256;

  /// True for mandatory architectural weight companions (such as Qwen4's
  /// `qwen4_ple.tarkh` Per-Layer Embedding table) without which the model
  /// cannot produce coherent outputs.
  bool get isRequired => kind == 'ple';

  int get estimatedBytes => (sizeGb * 1073741824.0).round();

  String label(AppLanguage lang) => lang.text(labelEn, labelFr);

  String sizeLabelFor(AppLanguage lang) {
    if (sizeGb < 0.001) {
      final kb = (sizeGb * 1048576.0).round().clamp(1, 999);
      return lang.text('$kb KB', '$kb Ko');
    }
    if (sizeGb < 1.0) {
      final mb = (sizeGb * 1000).round().clamp(1, 999);
      return lang.text('$mb MB', '$mb Mo');
    }
    final formatted = sizeGb.toStringAsFixed(2);
    return lang.text('$formatted GB', '$formatted Go');
  }
}

typedef ModelCatalogEntry = CatalogModel;

class CatalogModel {
  const CatalogModel({
    required this.id,
    required this.name,
    required this.provider,
    required this.architecture,
    required this.paramsLabel,
    required this.quantLabel,
    required this.sizeGb,
    required this.minRamGb,
    required this.recommendedTier,
    required this.capabilities,
    required this.summaryEn,
    required this.summaryFr,
    required this.downloadUrl,
    required this.matchTokens,
    this.benchmarkBadgeEn,
    this.benchmarkBadgeFr,
    this.tarkhNative = false,
    this.companions = const [],
    this.languageDrafters = const {},
    this.optionalVisionCompanion,
    this.rankBadgeEn,
    this.rankBadgeFr,
    this.isUnpruned = false,
    this.sha256,
    this.minEngineVersion,
    this.deprecated = false,
  });

  static CatalogModel? fromJson(Map<String, dynamic> json) {
    final id = (json['id'] as String?)?.trim() ?? '';
    final name = (json['name'] as String?)?.trim() ?? '';
    final provider = (json['provider'] as String?)?.trim() ?? '';
    final paramsLabel = (json['paramsLabel'] as String?)?.trim() ?? '';
    final quantLabel = (json['quantLabel'] as String?)?.trim() ?? '';
    final sizeGb = (json['sizeGb'] as num?)?.toDouble();
    final minRamGb = (json['minRamGb'] as num?)?.toInt();
    final downloadUrl = (json['downloadUrl'] as String?)?.trim() ?? '';
    final summaryEn = (json['summaryEn'] as String?)?.trim() ?? '';
    final summaryFr = (json['summaryFr'] as String?)?.trim() ?? summaryEn;
    if (id.isEmpty ||
        name.isEmpty ||
        downloadUrl.isEmpty ||
        sizeGb == null ||
        sizeGb <= 0 ||
        minRamGb == null ||
        minRamGb <= 0) {
      return null;
    }

    final archRaw = ((json['architecture'] as String?) ?? 'dense').toLowerCase();
    final architecture = switch (archRaw) {
      'moe' => ModelArchitecture.moe,
      'hybrid' => ModelArchitecture.hybrid,
      _ => ModelArchitecture.dense,
    };

    final tierRaw = ((json['recommendedTier'] as String?) ?? 'ram12').toLowerCase();
    final recommendedTier = switch (tierRaw) {
      'ram6' => RamTier.ram6,
      'ram8' => RamTier.ram8,
      'ram24' => RamTier.ram24,
      _ => RamTier.ram12,
    };

    final caps = <ModelCapability>{};
    if (json['capabilities'] is List) {
      for (final raw in json['capabilities'] as List) {
        switch (raw?.toString()) {
          case 'fast':
            caps.add(ModelCapability.fast);
          case 'moe':
            caps.add(ModelCapability.moe);
          case 'browserUse':
            caps.add(ModelCapability.browserUse);
          case 'multimodal':
            caps.add(ModelCapability.multimodal);
          case 'french':
            caps.add(ModelCapability.french);
          case 'coding':
            caps.add(ModelCapability.coding);
        }
      }
    }

    final matchTokens = <String>[];
    if (json['matchTokens'] is List) {
      for (final tok in json['matchTokens'] as List) {
        final s = tok?.toString().trim() ?? '';
        if (s.isNotEmpty) matchTokens.add(s);
      }
    }

    final companions = <BundleCompanionFile>[];
    if (json['companions'] is List) {
      for (final raw in json['companions'] as List) {
        if (raw is! Map<String, dynamic>) return null;
        final comp = BundleCompanionFile.fromJson(raw);
        if (comp == null) return null;
        companions.add(comp);
      }
    }

    BundleCompanionFile? optVision;
    if (json['optionalVisionCompanion'] is Map<String, dynamic>) {
      optVision = BundleCompanionFile.fromJson(
        json['optionalVisionCompanion'] as Map<String, dynamic>,
      );
      if (optVision == null) return null;
    }

    return CatalogModel(
      id: id,
      name: name,
      provider: provider.isEmpty ? 'Tarkh' : provider,
      architecture: architecture,
      paramsLabel: paramsLabel,
      quantLabel: quantLabel,
      sizeGb: sizeGb,
      minRamGb: minRamGb,
      recommendedTier: recommendedTier,
      capabilities: caps,
      summaryEn: summaryEn,
      summaryFr: summaryFr,
      downloadUrl: downloadUrl,
      matchTokens: matchTokens,
      benchmarkBadgeEn: json['benchmarkBadgeEn'] as String?,
      benchmarkBadgeFr: json['benchmarkBadgeFr'] as String?,
      tarkhNative: json['tarkhNative'] == true,
      companions: List.unmodifiable(companions),
      optionalVisionCompanion: optVision,
      rankBadgeEn: json['rankBadgeEn'] as String?,
      rankBadgeFr: json['rankBadgeFr'] as String?,
      isUnpruned: json['isUnpruned'] == true,
      sha256: json['sha256'] as String?,
      minEngineVersion: json['minEngineVersion'] as String?,
      deprecated: json['deprecated'] == true,
    );
  }

  final String id;
  final String name;
  final String provider;
  final ModelArchitecture architecture;
  final String paramsLabel;
  final String quantLabel;
  final double sizeGb;
  final int minRamGb;
  final RamTier recommendedTier;
  final Set<ModelCapability> capabilities;
  final String summaryEn;
  final String summaryFr;
  final String downloadUrl;
  final List<String> matchTokens;
  final String? benchmarkBadgeEn;
  final String? benchmarkBadgeFr;
  final bool tarkhNative;
  final List<BundleCompanionFile> companions;

  /// Optional compact per-language speculative drafters (keyed by ISO-639-1
  /// language code such as `'fr'`, `'en'`, `'es'`, `'de'`, `'ja'`, `'zh'`).
  /// When the user's active UI language matches a key, the compact 8K drafter
  /// replaces the default multilingual drafter to save RAM & boost acceptance.
  final Map<String, BundleCompanionFile> languageDrafters;
  final BundleCompanionFile? optionalVisionCompanion;
  final String? rankBadgeEn;
  final String? rankBadgeFr;
  final bool isUnpruned;
  final String? sha256;
  final String? minEngineVersion;
  final bool deprecated;

  bool get hasDrafter =>
      companions.any((c) => c.kind == 'drafter' || c.kind == 'predictor');

  bool get hasVisionCompanion =>
      optionalVisionCompanion != null ||
      companions.any((c) => c.kind == 'vision');

  BundleCompanionFile? get visionCompanion {
    if (optionalVisionCompanion != null) return optionalVisionCompanion;
    for (final c in companions) {
      if (c.kind == 'vision') return c;
    }
    return null;
  }

  String get formatExtension => detectModelFormatExtension(
    fileName: baseFileName,
    name: name,
    id: id,
    url: downloadUrl,
    quantLabel: quantLabel,
  );

  ModelTier get tier => classifyModelTier(
    name: name,
    id: id,
    fileName: baseFileName,
    provider: provider,
    quantLabel: quantLabel,
    url: downloadUrl,
    explicitTarkhNative: tarkhNative,
    hasDrafter: hasDrafter,
  );

  String? get drafterBadgeLabel {
    for (final c in companions) {
      if (c.kind == 'vision' || c.kind == 'ple') continue;
      final low = '${c.fileName} ${c.labelEn}'.toLowerCase();
      if (low.contains('dspark') || low.endsWith('.dspk')) return 'DSpark-Q4';
      if (low.contains('dflash2') || low.contains('df2')) return 'DFLASH-2';
      if (low.contains('eagle3') || low.contains('eagle-3')) return 'EAGLE-3';
      if (RegExp(r'(^|[^a-z])mtp([^a-z]|$)').hasMatch(low)) return 'MTP';
      if (low.contains('selfspec') || low.contains('self-spec')) {
        return 'SELF-SPEC';
      }
      if (low.contains('prefetch')) return 'PREFETCH-2L';
    }
    return null;
  }

  bool get supportsDirectDownload {
    final lower = downloadUrl.toLowerCase();
    return lower.contains('/resolve/') &&
        (lower.endsWith('.gguf') || lower.endsWith('.tarkh'));
  }

  String get baseFileName {
    final segs = Uri.tryParse(downloadUrl)?.pathSegments;
    if (segs != null && segs.isNotEmpty && segs.last.isNotEmpty) {
      return segs.last;
    }
    return '$id.gguf';
  }

  double get totalBundleSizeGb =>
      sizeGb + companions.fold(0.0, (sum, c) => sum + c.sizeGb);

  int get baseEstimatedBytes => (sizeGb * 1073741824.0).round();

  /// Resolves the companion list for [lang], substituting the compact
  /// language-matched speculative drafter when available.
  List<BundleCompanionFile> companionsForLanguage(AppLanguage lang) {
    final langDrafter = languageDrafters[lang.wikiLangCode];
    if (langDrafter == null) return companions;
    return [
      for (final c in companions) c.kind == 'drafter' ? langDrafter : c,
    ];
  }

  /// Per-file download descriptors for a specific UI [lang], automatically
  /// selecting the compact language-matched drafter when available.
  List<({String fileName, String url, int expectedBytes})>
  bundleDownloadFilesFor(AppLanguage lang) => [
    (
      fileName: baseFileName,
      url: downloadUrl,
      expectedBytes: baseEstimatedBytes,
    ),
    for (final c in companionsForLanguage(lang))
      (
        fileName: c.fileName,
        url: c.downloadUrl,
        expectedBytes: c.estimatedBytes,
      ),
  ];

  int bundleTotalBytesFor(AppLanguage lang) =>
      bundleDownloadFilesFor(lang).fold(0, (sum, f) => sum + f.expectedBytes);

  /// Per-file download descriptors with each file's own estimated byte size
  /// (never assigning the full bundle total to file 0).
  List<({String fileName, String url, int expectedBytes})>
  get bundleDownloadFiles => [
    (
      fileName: baseFileName,
      url: downloadUrl,
      expectedBytes: baseEstimatedBytes,
    ),
    for (final c in companions)
      (
        fileName: c.fileName,
        url: c.downloadUrl,
        expectedBytes: c.estimatedBytes,
      ),
  ];

  /// Conservative total bundle size in bytes (base weights + all companions)
  /// computed as the exact sum of per-file estimates.
  int get bundleTotalBytes =>
      bundleDownloadFiles.fold(0, (sum, file) => sum + file.expectedBytes);

  static String _normalizeBundleFileName(String raw) => raw
      .split(RegExp(r'[/\\]'))
      .last
      .replaceAll(RegExp(r'[^A-Za-z0-9._-]'), '_')
      .toLowerCase();

  /// Returns true iff [fileName] is already present and plausibly complete
  /// (`>= 90%` of [expectedBytes] and not a `.part` file) in [localModels].
  static bool isBundleFilePresent(
    String fileName,
    int expectedBytes,
    List<LocalModel> localModels,
  ) {
    final target = _normalizeBundleFileName(fileName);
    if (target.isEmpty) return false;
    final isSteer = target.endsWith('.steer');
    final minComplete = isSteer
        ? 64
        : (expectedBytes > 0 ? ((expectedBytes * 90) ~/ 100) : 1);
    for (final local in localModels) {
      final rawName =
          local.fileName.isNotEmpty ? local.fileName : local.name;
      if (rawName.toLowerCase().endsWith('.part')) continue;
      if (_normalizeBundleFileName(rawName) != target) continue;
      if (local.bytes >= minComplete && local.bytes > 0) {
        return true;
      }
    }
    return false;
  }

  /// True when this catalog entry is a standalone baked Abliterated (Uncensored) model.
  bool get isAbliterated {
    final low = '$id $name'.toLowerCase();
    return low.contains('abliterated') || low.contains('uncensored');
  }

  /// Optional live `.steer` behavioral steering sidecar bundled with this model.
  BundleCompanionFile? get steerCompanion {
    for (final c in companions) {
      if (c.kind == 'steer') return c;
    }
    return null;
  }

  bool get hasSteerCompanion => steerCompanion != null;

  /// Returns ONLY the bundle files (base and/or companions) that are NOT
  /// already present and complete in [localModels]. Guarantees strictly
  /// idempotent 1-click installs & companion upgrades (zero overwrite!).
  List<({String fileName, String url, int expectedBytes})> missingBundleFiles(
    List<LocalModel> localModels, {
    AppLanguage? lang,
  }) {
    final allFiles =
        lang != null ? bundleDownloadFilesFor(lang) : bundleDownloadFiles;
    return [
      for (final f in allFiles)
        if (!isBundleFilePresent(f.fileName, f.expectedBytes, localModels)) f,
    ];
  }

  /// Returns ONLY the companions not yet present and complete in [localModels].
  List<BundleCompanionFile> missingCompanions(
    List<LocalModel> localModels, {
    AppLanguage? lang,
  }) {
    final comps = lang != null ? companionsForLanguage(lang) : companions;
    return [
      for (final c in comps)
        if (!isBundleFilePresent(c.fileName, c.estimatedBytes, localModels)) c,
    ];
  }

  /// Returns ONLY mandatory companions (e.g. `qwen4_ple.tarkh`) missing from
  /// [localModels]. Loading MUST be blocked until these files are present.
  List<BundleCompanionFile> missingRequiredCompanions(
    List<LocalModel> localModels, {
    AppLanguage? lang,
  }) => [
    for (final c in missingCompanions(localModels, lang: lang))
      if (c.isRequired) c,
  ];

  String sizeLabel(bool isFrench) {
    if (sizeGb < 1.0) {
      final mb = (sizeGb * 1000).round();
      return isFrench ? '~$mb Mo' : '~$mb MB';
    }
    final formatted = sizeGb.toStringAsFixed(1);
    return isFrench ? '~$formatted Go' : '~$formatted GB';
  }

  String sizeLabelFor(AppLanguage lang) {
    if (sizeGb < 1.0) {
      final mb = (sizeGb * 1000).round();
      return lang.text('~$mb MB', '~$mb Mo');
    }
    final formatted = sizeGb.toStringAsFixed(2);
    return lang.text('$formatted GB', '$formatted Go');
  }

  String totalBundleSizeLabelFor(AppLanguage lang) {
    final total = totalBundleSizeGb;
    if (total < 1.0) {
      final mb = (total * 1000).round();
      return lang.text('$mb MB', '$mb Mo');
    }
    final formatted = total.toStringAsFixed(2);
    return lang.text('$formatted GB', '$formatted Go');
  }

  String summary(AppLanguage lang) => lang.text(summaryEn, summaryFr);

  String? benchmarkBadge(AppLanguage lang) {
    final en = benchmarkBadgeEn;
    if (en == null) return null;
    return lang.text(en, benchmarkBadgeFr ?? en);
  }

  String? rankBadge(AppLanguage lang) {
    final en = rankBadgeEn;
    if (en == null) return null;
    return lang.text(en, rankBadgeFr ?? en);
  }

  /// Evaluates how comfortably this model runs on a device with [nominalRamGb].
  ModelFit fitForNominalRam(double nominalRamGb) {
    if (nominalRamGb < minRamGb) {
      return ModelFit.tooLarge;
    }
    final tier = _tierForNominalGb(nominalRamGb);
    if (recommendedTier == tier) {
      // On 16 GB devices, 13+ GB Q4 models are tight even inside the 16–24 GB bucket.
      if (nominalRamGb <= 16.5 && sizeGb >= 12.5) {
        return ModelFit.tight;
      }
      return ModelFit.recommended;
    }
    if (nominalRamGb >= minRamGb + 2 && sizeGb <= nominalRamGb * 0.45) {
      return ModelFit.comfortable;
    }
    return ModelFit.tight;
  }

  /// Returns the matching installed [LocalModel] if the user already imported it.
  LocalModel? matchInstalled(List<LocalModel> localModels) {
    final expectTarkh = formatExtension == '.tarkh';
    for (final local in localModels) {
      if (local.isProjector || local.isCompanion) continue;
      if (expectTarkh != local.isTarkhNativeFormat) continue;
      final normalized = '${local.displayName} ${local.name}'
          .toLowerCase()
          .replaceAll(RegExp(r'[^a-z0-9]+'), ' ');
      for (final token in matchTokens) {
        final parts = token.toLowerCase().split('+');
        if (parts.every((p) {
          if (p == '!tarkh' || p == '!.tarkh') {
            return !local.isTarkhNativeFormat &&
                !normalized.contains('tarkh v2') &&
                !normalized.contains('tarkh v1');
          }
          return p.startsWith('!')
              ? !normalized.contains(p.substring(1))
              : normalized.contains(p);
        })) {
          return local;
        }
      }
    }
    return null;
  }

  static RamTier _tierForNominalGb(double nominalGb) {
    if (nominalGb <= 6.5) return RamTier.ram6;
    if (nominalGb <= 9.5) return RamTier.ram8;
    if (nominalGb <= 14.0) return RamTier.ram12;
    return RamTier.ram24;
  }
}

/// Curated December 2026 on-device GGUF library organized by physical RAM tier.
class ModelCatalog {
  const ModelCatalog._();

  /// Verified direct-download Vision projector (`mmproj-*.gguf`) companions for
  /// models whose Vision encoder is distributed separately from base weights.
  static const BundleCompanionFile qwen4VisionCompanion = BundleCompanionFile(
    fileName: 'mmproj-Qwen4-35B-A3B-Q8_0.gguf',
    downloadUrl:
        'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf',
    sizeGb: 0.57,
    kind: 'vision',
    labelEn: 'Vision module (mmproj Q8_0)',
    labelFr: 'Module Vision (mmproj Q8_0)',
  );

  static const BundleCompanionFile minicpmO55VisionCompanion =
      BundleCompanionFile(
        fileName: 'MiniCPM-o-5_5-vision-Q8_0-Pad32.gguf',
        downloadUrl:
            'https://huggingface.co/RTorney/MiniCPM-o-5_5-Tarkh-Mobile-v2/resolve/main/MiniCPM-o-5_5-vision-Q8_0-Pad32.gguf',
        sha256:
            'a52606094499010f5db9fd721740d76ef1f204d9effc9aedfd33249cf572b958',
        sizeGb: 0.56,
        kind: 'vision',
        labelEn: 'Vision module (MiniCPM-o 5.5 Q8_0-Pad32 · 0 MiB idle RAM)',
        labelFr:
            'Module Vision (MiniCPM-o 5.5 Q8_0-Pad32 · 0 Mio RAM au repos)',
      );

  static const BundleCompanionFile qwen35_9bVisionCompanion =
      BundleCompanionFile(
        fileName: 'mmproj-Qwen3.5-9B-F16.gguf',
        downloadUrl:
            'https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/mmproj-F16.gguf',
        sizeGb: 0.86,
        kind: 'vision',
        labelEn: 'Vision module (mmproj F16)',
        labelFr: 'Module Vision (mmproj F16)',
      );

  static const BundleCompanionFile qwen35_4bVisionCompanion =
      BundleCompanionFile(
        fileName: 'mmproj-Qwen3.5-4B-F16.gguf',
        downloadUrl:
            'https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/mmproj-F16.gguf',
        sizeGb: 0.63,
        kind: 'vision',
        labelEn: 'Vision module (mmproj F16)',
        labelFr: 'Module Vision (mmproj F16)',
      );

  static const BundleCompanionFile qwen35_2bVisionCompanion =
      BundleCompanionFile(
        fileName: 'mmproj-Qwen3.5-2B-F16.gguf',
        downloadUrl:
            'https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/mmproj-F16.gguf',
        sizeGb: 0.62,
        kind: 'vision',
        labelEn: 'Vision module (mmproj F16)',
        labelFr: 'Module Vision (mmproj F16)',
      );

  static const BundleCompanionFile gemma4E4bVisionCompanion =
      BundleCompanionFile(
        fileName: 'mmproj-Gemma-4-E4B-F16.gguf',
        downloadUrl:
            'https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/mmproj-F16.gguf',
        sizeGb: 0.92,
        kind: 'vision',
        labelEn: 'Vision module (mmproj F16)',
        labelFr: 'Module Vision (mmproj F16)',
      );

  static const BundleCompanionFile gemma4E2bVisionCompanion =
      BundleCompanionFile(
        fileName: 'mmproj-Gemma-4-E2B-F16.gguf',
        downloadUrl:
            'https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/mmproj-F16.gguf',
        sizeGb: 0.92,
        kind: 'vision',
        labelEn: 'Vision module (mmproj F16)',
        labelFr: 'Module Vision (mmproj F16)',
      );

  static const BundleCompanionFile ministral3_3bVisionCompanion =
      BundleCompanionFile(
        fileName: 'mmproj-Ministral-3-3B-F16.gguf',
        downloadUrl:
            'https://huggingface.co/unsloth/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/mmproj-F16.gguf',
        sizeGb: 0.78,
        kind: 'vision',
        labelEn: 'Vision module (mmproj F16)',
        labelFr: 'Module Vision (mmproj F16)',
      );

  /// Optional live `.steer` (TSTEER01) behavioral steering sidecars (81–163 KiB,
  /// OFF by default, zero weight modification, toggleable live via `/v1/tarkh/steer`).
  static const BundleCompanionFile qwen4SteerCompanion = BundleCompanionFile(
    fileName: 'Qwen4-35B-A3B-Tarkh-v2.steer',
    downloadUrl:
        'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Tarkh-v2.steer',
    sizeGb: 0.000138,
    kind: 'steer',
    labelEn: 'Abliterated (Uncensored) Live Toggle (.steer, 145 KiB, OFF by default)',
    labelFr: 'Toggle Abliterated (Uncensored) en direct (.steer, 145 Kio, OFF par défaut)',
  );

  static const BundleCompanionFile minicpm5SteerCompanion = BundleCompanionFile(
    fileName: 'MiniCPM5-15B-A2.5B-Tarkh-v2.steer',
    downloadUrl:
        'https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-v2.steer',
    sizeGb: 0.000077,
    kind: 'steer',
    labelEn: 'Abliterated (Uncensored) Live Toggle (.steer, 81 KiB, OFF by default)',
    labelFr: 'Toggle Abliterated (Uncensored) en direct (.steer, 81 Kio, OFF par défaut)',
  );

  static const BundleCompanionFile inkling2SteerCompanion = BundleCompanionFile(
    fileName: 'Inkling-2-Mini-Tarkh-v2.steer',
    downloadUrl:
        'https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2/resolve/main/Inkling-2-Mini-Tarkh-v2.steer',
    sizeGb: 0.000155,
    kind: 'steer',
    labelEn: 'Abliterated (Uncensored) Live Toggle (.steer, 163 KiB, OFF by default)',
    labelFr: 'Toggle Abliterated (Uncensored) en direct (.steer, 163 Kio, OFF par défaut)',
  );

  static const BundleCompanionFile minicpmO55SteerCompanion =
      BundleCompanionFile(
        fileName: 'MiniCPM-o-5_5-Tarkh-v2.steer',
        downloadUrl:
            'https://huggingface.co/RTorney/MiniCPM-o-5_5-Tarkh-Mobile-v2/resolve/main/MiniCPM-o-5_5-Tarkh-v2.steer',
        sizeGb: 0.000110,
        kind: 'steer',
        labelEn:
            'Abliterated (Uncensored) Live Toggle (.steer, 113 KiB, OFF by default)',
        labelFr:
            'Toggle Abliterated (Uncensored) en direct (.steer, 113 Kio, OFF par défaut)',
      );

  static const BundleCompanionFile minicpmO55Dflash2Companion =
      BundleCompanionFile(
        fileName: 'MiniCPM-o-5_5-DSpark-Q4-hot24k.dspk',
        downloadUrl:
            'https://huggingface.co/RTorney/MiniCPM-o-5_5-Tarkh-Mobile-v2/resolve/main/MiniCPM-o-5_5-DSpark-Q4-hot24k.dspk',
        sha256:
            'a0f1c03b950ac9c03680ac3ecdeaf8410c9ea4241777a51212d631d0e8aa3f9a',
        sizeGb: 0.26,
        kind: 'drafter',
        labelEn: 'Official DSpark-Q4 Drafter (269.6 MiB · k=3 bit-exact)',
        labelFr: 'Drafter DSpark-Q4 officiel (269,6 Mio · k=3 bit-exact)',
      );

  /// Resolves a 1-tap downloadable `.steer` sidecar for a stock Tarkh v2 model.
  /// Returns `null` for already-baked Abliterated/Uncensored models (anti-double-steer).
  static BundleCompanionFile? steerCompanionFor(String modelName) {
    final norm = modelName
        .toLowerCase()
        .replaceAll(RegExp(r'[^a-z0-9.]+'), ' ')
        .trim();
    if (norm.contains('abliterated') || norm.contains('uncensored')) {
      return null;
    }
    if (norm.contains('minicpm o') || norm.contains('minicpmo')) {
      return minicpmO55SteerCompanion;
    }
    if (norm.contains('qwen4') || norm.contains('qwen 4')) {
      return qwen4SteerCompanion;
    }
    if (norm.contains('minicpm5') || norm.contains('minicpm 5')) {
      return minicpm5SteerCompanion;
    }
    if (norm.contains('inkling')) {
      return inkling2SteerCompanion;
    }
    return null;
  }

  /// Resolves a 1-tap downloadable `mmproj` Vision module for [modelName] when
  /// the model architecture supports Vision via an external projector.
  static BundleCompanionFile? visionCompanionFor(String modelName) {
    final norm = modelName
        .toLowerCase()
        .replaceAll(RegExp(r'[^a-z0-9.]+'), ' ')
        .trim();
    if (norm.contains('qwen4') || norm.contains('qwen 4')) {
      return qwen4VisionCompanion;
    }
    if (norm.contains('minicpm o') || norm.contains('minicpmo')) {
      return minicpmO55VisionCompanion;
    }
    if (norm.contains('qwen3.5') || norm.contains('qwen3 5')) {
      if (norm.contains('9b')) return qwen35_9bVisionCompanion;
      if (norm.contains('4b')) return qwen35_4bVisionCompanion;
      if (norm.contains('2b')) return qwen35_2bVisionCompanion;
    }
    if (norm.contains('gemma 4') || norm.contains('gemma4')) {
      if (norm.contains('e4b')) return gemma4E4bVisionCompanion;
      if (norm.contains('e2b')) return gemma4E2bVisionCompanion;
    }
    if (norm.contains('ministral 3') && norm.contains('3b')) {
      return ministral3_3bVisionCompanion;
    }
    for (final entry in all) {
      final comp = entry.visionCompanion;
      if (comp == null) continue;
      for (final token in entry.matchTokens) {
        final parts = token.toLowerCase().split('+');
        if (parts.every((p) {
          if (p == '!tarkh' || p == '!.tarkh') {
            return !norm.endsWith('.tarkh') &&
                !norm.contains('tarkh v2') &&
                !norm.contains('tarkh v1');
          }
          return p.startsWith('!')
              ? !norm.contains(p.substring(1).replaceAll('-', ' '))
              : norm.contains(p.replaceAll('-', ' '));
        })) {
          return comp;
        }
      }
    }
    return null;
  }

  static List<CatalogModel>? _dynamicOverride;

  /// Active catalog list: verified signed dynamic catalog when loaded,
  /// falling back instantaneously to [bakedIn] offline.
  static List<CatalogModel> get all => _dynamicOverride ?? bakedIn;

  /// Replaces the active catalog with verified signed dynamic models.
  static void setDynamicModels(List<CatalogModel>? models) {
    if (models == null || models.isEmpty) {
      _dynamicOverride = null;
      return;
    }
    final active = models.where((m) => !m.deprecated).toList(growable: false);
    _dynamicOverride = active.isEmpty ? null : active;
  }

  /// Resets the catalog back to offline [bakedIn] entries.
  static void resetDynamicModels() {
    _dynamicOverride = null;
  }

  static const List<CatalogModel> bakedIn = [
    // ── Tier 1: Tarkh v2.1 Native (.tarkh) Champions (0% pruned, full vocab) ─
    CatalogModel(
      id: 'qwen4_35b_tarkh_v2',
      name: 'Qwen4-35B-A3B · Tarkh v2.1',
      provider: 'Alibaba Qwen · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '3.8B act. / 35B',
      quantLabel: 'TARKH-VQ · 2.15 bpw',
      sizeGb: 8.79,
      minRamGb: 12,
      recommendedTier: RamTier.ram12,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.multimodal,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          '0%-pruned 256E 35B MoE in native .tarkh (8.79 GiB + Quanta Hot-Expert Pool + pread PLE + DFLASH-2 v2.1 + Vision): 50.2 tok/s peak, 39.6 → 20.8 tok/s up to 256K on S24 Ultra.',
      summaryFr:
          'MoE 35B 256E non-pruné natif .tarkh (8,79 Gio + Quanta Pool + PLE pread + DFLASH-2 v2.1 + Vision) : pic 50,2 tok/s, 39,6 → 20,8 tok/s jusqu’à 256K sur S24 Ultra.',
      benchmarkBadgeEn: '50.2 t/s · 256K · Vision (S24U)',
      benchmarkBadgeFr: '50,2 t/s · 256K · Vision (S24U)',
      downloadUrl:
          'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Tarkh-v2.tarkh',
      matchTokens: [
        'qwen4+tarkh v2+!v2 m+!v2 l+!v2 xl+!v2 1 m+!v2 1 l+!v2 1 xl+!uncensored+!abliterated',
        'qwen4 35b a3b tarkh v2+!v2 m+!v2 l+!v2 xl+!v2 1 m+!v2 1 l+!v2 1 xl+!uncensored+!abliterated',
        'qwen4+tarkh v1+!uncensored+!abliterated',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Flagship 12 GB+ · v2.1 Fast Pack',
      rankBadgeFr: 'Flagship 12 Go+ · Pack Rapide v2.1',
      isUnpruned: true,
      optionalVisionCompanion: qwen4VisionCompanion,
      companions: [
        BundleCompanionFile(
          fileName: 'qwen4_ple.tarkh',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4_ple.tarkh',
          sizeGb: 5.07,
          kind: 'ple',
          labelEn: 'PLE pread Table',
          labelFr: 'Table PLE pread',
        ),
        BundleCompanionFile(
          fileName: 'qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
          sizeGb: 0.21,
          kind: 'drafter',
          labelEn: 'DFLASH-2 v2.4 (Prexon v9 + TarkhSel)',
          labelFr: 'Drafter DFLASH-2 v2.4 (Prexon v9 + TarkhSel)',
        ),
        qwen4VisionCompanion,
        qwen4SteerCompanion,
      ],
    ),
    CatalogModel(
      id: 'qwen4_35b_tarkh_v2_m',
      name: 'Qwen4-35B-A3B · Tarkh v2.1-M',
      provider: 'Alibaba Qwen · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '3.8B act. / 35B',
      quantLabel: 'TARKH-VQ M · 1.95 bpw',
      sizeGb: 7.96,
      minRamGb: 12,
      recommendedTier: RamTier.ram12,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.multimodal,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'Compact sub-8 GiB 0%-pruned 35B MoE (-833 MiB vs v2.0, 100% 1-reg ARM64 NEON): 43.1 tok/s S24U, 19.0 → 14.7 tok/s @ 256K on Pi 5, 61.6% HumanEval (+11 pp), 16/16 Tool-Calling.',
      summaryFr:
          'MoE 35B compact sous 8 Gio non-pruné (-833 Mio vs v2.0, 100 % ARM64 NEON 1-reg) : 43,1 tok/s S24U, 19,0 → 14,7 tok/s @ 256K sur Pi 5, 61,6 % HumanEval (+11 pts), 16/16 Tool-Calling.',
      benchmarkBadgeEn: '43.1 t/s S24U · 19 t/s Pi 5 · 16/16 TC',
      benchmarkBadgeFr: '43,1 t/s S24U · 19 t/s Pi 5 · 16/16 TC',
      downloadUrl:
          'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Tarkh-v2-M.tarkh',
      matchTokens: [
        'qwen4+tarkh v2 m+!uncensored+!abliterated',
        'qwen4+tarkh v2 1 m+!uncensored+!abliterated',
      ],
      tarkhNative: true,
      rankBadgeEn: 'NEW Compact 12 GB & Pi 5 · <8 GiB',
      rankBadgeFr: 'NOUVEAU Compact 12 Go & Pi 5 · <8 Gio',
      isUnpruned: true,
      optionalVisionCompanion: qwen4VisionCompanion,
      companions: [
        BundleCompanionFile(
          fileName: 'qwen4_ple.tarkh',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4_ple.tarkh',
          sizeGb: 5.07,
          kind: 'ple',
          labelEn: 'PLE pread Table',
          labelFr: 'Table PLE pread',
        ),
        BundleCompanionFile(
          fileName: 'qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
          sizeGb: 0.21,
          kind: 'drafter',
          labelEn: 'DFLASH-2 v2.4 (Prexon v9 + TarkhSel)',
          labelFr: 'Drafter DFLASH-2 v2.4 (Prexon v9 + TarkhSel)',
        ),
        qwen4VisionCompanion,
        qwen4SteerCompanion,
      ],
    ),
    CatalogModel(
      id: 'qwen4_35b_tarkh_v2_l',
      name: 'Qwen4-35B-A3B · Tarkh v2.1-L',
      provider: 'Alibaba Qwen · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '3.8B act. / 35B',
      quantLabel: 'TARKH-VQ L · 2.77 bpw',
      sizeGb: 11.33,
      minRamGb: 16,
      recommendedTier: RamTier.ram24,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.multimodal,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'High-precision 16 GB tier (TVQ3 dense & top-64 hot / TVQ2.5 cold, 0% pruned): 98.0% BF16 4-Bench, 83.0% GSM8K, 72.6% HumanEval, 16/16 Tool-Calling + DFLASH-2 v2.1.',
      summaryFr:
          'Palier haute précision 16 Go (TVQ3 dense & top-64 hot / TVQ2.5 cold, 0 % pruné) : 98,0 % BF16, 83,0 % GSM8K, 72,6 % HumanEval, 16/16 Tool-Calling + DFLASH-2 v2.1.',
      benchmarkBadgeEn: '98% BF16 · 83% GSM8K · 16/16 TC',
      benchmarkBadgeFr: '98 % BF16 · 83 % GSM8K · 16/16 TC',
      downloadUrl:
          'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Tarkh-v2-L.tarkh',
      matchTokens: [
        'qwen4+tarkh v2 l+!uncensored+!abliterated',
        'qwen4+tarkh v2 1 l+!uncensored+!abliterated',
      ],
      tarkhNative: true,
      rankBadgeEn: '16 GB High Precision · 0% pruned',
      rankBadgeFr: '16 Go Haute Précision · 0 % pruné',
      isUnpruned: true,
      optionalVisionCompanion: qwen4VisionCompanion,
      companions: [
        BundleCompanionFile(
          fileName: 'qwen4_ple.tarkh',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4_ple.tarkh',
          sizeGb: 5.07,
          kind: 'ple',
          labelEn: 'PLE pread Table',
          labelFr: 'Table PLE pread',
        ),
        BundleCompanionFile(
          fileName: 'qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
          sizeGb: 0.21,
          kind: 'drafter',
          labelEn: 'DFLASH-2 v2.4 (Prexon v9 + TarkhSel)',
          labelFr: 'Drafter DFLASH-2 v2.4 (Prexon v9 + TarkhSel)',
        ),
        qwen4VisionCompanion,
        qwen4SteerCompanion,
      ],
    ),
    CatalogModel(
      id: 'qwen4_35b_tarkh_v2_xl',
      name: 'Qwen4-35B-A3B · Tarkh v2.1-XL',
      provider: 'Alibaba Qwen · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '3.8B act. / 35B',
      quantLabel: 'TARKH-VQ XL · 3.63 bpw',
      sizeGb: 14.84,
      minRamGb: 24,
      recommendedTier: RamTier.ram24,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.multimodal,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'Near-BF16 24 GB tier (TVQ4 dense & top-128 hot / TVQ3 cold, 0% pruned): 99.2% BF16 4-Bench, 85.5% GSM8K, 81.7% HumanEval, 16/16 Tool-Calling + DFLASH-2 v2.1.',
      summaryFr:
          'Palier quasi-BF16 24 Go (TVQ4 dense & top-128 hot / TVQ3 cold, 0 % pruné) : 99,2 % BF16, 85,5 % GSM8K, 81,7 % HumanEval, 16/16 Tool-Calling + DFLASH-2 v2.1.',
      benchmarkBadgeEn: '99.2% BF16 · 81.7% HE · 16/16 TC',
      benchmarkBadgeFr: '99,2 % BF16 · 81,7 % HE · 16/16 TC',
      downloadUrl:
          'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Tarkh-v2-XL.tarkh',
      matchTokens: [
        'qwen4+tarkh v2 xl+!uncensored+!abliterated',
        'qwen4+tarkh v2 1 xl+!uncensored+!abliterated',
      ],
      tarkhNative: true,
      rankBadgeEn: '24 GB Near-BF16 · 0% pruned',
      rankBadgeFr: '24 Go Quasi-BF16 · 0 % pruné',
      isUnpruned: true,
      optionalVisionCompanion: qwen4VisionCompanion,
      companions: [
        BundleCompanionFile(
          fileName: 'qwen4_ple.tarkh',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4_ple.tarkh',
          sizeGb: 5.07,
          kind: 'ple',
          labelEn: 'PLE pread Table',
          labelFr: 'Table PLE pread',
        ),
        BundleCompanionFile(
          fileName: 'qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
          sizeGb: 0.21,
          kind: 'drafter',
          labelEn: 'DFLASH-2 v2.4 (Prexon v9 + TarkhSel)',
          labelFr: 'Drafter DFLASH-2 v2.4 (Prexon v9 + TarkhSel)',
        ),
        qwen4VisionCompanion,
        qwen4SteerCompanion,
      ],
    ),
    CatalogModel(
      id: 'inkling_2_mini_tarkh_v2_s',
      name: 'Inkling-2-Mini · Tarkh v2.1-S',
      provider: 'Thinking Machines · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '26.1B 3-Loop MoE',
      quantLabel: 'TARKH-VQ S · 1.85 bpw',
      sizeGb: 5.79,
      minRamGb: 8,
      recommendedTier: RamTier.ram12,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'Compact 5.79 GiB (-0.84 GiB vs v2.0) 0%-pruned 3-loop 48L MoE with DFLASH-2: beats v2.0 quality (69.72% 4-Bench, WT2 8.11), 6.58 t/s on Pi 5, native 128K.',
      summaryFr:
          'MoE 26,1B 3-boucles 48L compact 5,79 Gio (-0,84 Gio vs v2.0, 0 % pruné) avec DFLASH-2 : dépasse v2.0 en qualité (69,72 % 4-Bench, WT2 8,11), 6,58 t/s sur Pi 5, 128K natif.',
      benchmarkBadgeEn: '5.79 GiB · 69.7% 4-Bench · 6.58 t/s Pi 5',
      benchmarkBadgeFr: '5,79 Gio · 69,7 % 4-Bench · 6,58 t/s Pi 5',
      downloadUrl:
          'https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2/resolve/main/Inkling-2-Mini-Tarkh-v2-S.tarkh',
      sha256:
          'e2ebc85f53aaaf864db10da1537bd6a60f746b949de582fe36ea9a72bf99234c',
      matchTokens: [
        'inkling 2 mini+tarkh v2 s+!uncensored+!abliterated',
        'inkling 2 mini+tarkh v2 1 s+!uncensored+!abliterated',
        'inkling 2 mini tarkh v2 s+!uncensored+!abliterated',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Compact 128K Reasoning · 0% pruned',
      rankBadgeFr: 'Raisonnement 128K Compact · 0 % pruné',
      isUnpruned: true,
      minEngineVersion: '2.1.2',
      companions: [
        BundleCompanionFile(
          fileName: 'inkling2-mini-dflash2-tarkh-v2.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2/resolve/main/inkling2-mini-dflash2-tarkh-v2.pack',
          sizeGb: 0.21,
          kind: 'drafter',
          labelEn: 'DFLASH-2 16K QAT Drafter',
          labelFr: 'Drafter DFLASH-2 16K QAT',
        ),
        inkling2SteerCompanion,
      ],
    ),
    CatalogModel(
      id: 'inkling_2_mini_tarkh_v2_l',
      name: 'Inkling-2-Mini · Tarkh v2.1-L',
      provider: 'Thinking Machines · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '26.1B 3-Loop MoE',
      quantLabel: 'TARKH-VQ L · 3.00 bpw',
      sizeGb: 9.36,
      minRamGb: 16,
      recommendedTier: RamTier.ram24,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'High-precision 16 GB+ 0%-pruned 3-loop 48L MoE in 9.36 GiB .tarkh with DFLASH-2: 74.02% 4-Bench (98.75% BF16 retention), 5.84 t/s on Pi 5, native 128K.',
      summaryFr:
          'MoE 26,1B 3-boucles 48L haute précision 16 Go+ (0 % pruné) en 9,36 Gio .tarkh avec DFLASH-2 : 74,02 % 4-Bench (98,75 % BF16), 5,84 t/s sur Pi 5, 128K natif.',
      benchmarkBadgeEn: '98.75% BF16 · 74.0% 4-Bench · 5.84 t/s Pi 5',
      benchmarkBadgeFr: '98,75 % BF16 · 74,0 % 4-Bench · 5,84 t/s Pi 5',
      downloadUrl:
          'https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2/resolve/main/Inkling-2-Mini-Tarkh-v2-L.tarkh',
      sha256:
          '674b06603886e7f1001f660b4fc8e93d00cd39b7c622d61083b5494f5cc08462',
      matchTokens: [
        'inkling 2 mini+tarkh v2 l+!uncensored+!abliterated',
        'inkling 2 mini+tarkh v2 1 l+!uncensored+!abliterated',
        'inkling 2 mini tarkh v2 l+!uncensored+!abliterated',
      ],
      tarkhNative: true,
      rankBadgeEn: '16 GB Near-BF16 Reasoning · 0% pruned',
      rankBadgeFr: '16 Go Raisonnement Quasi-BF16 · 0 % pruné',
      isUnpruned: true,
      minEngineVersion: '2.1.2',
      companions: [
        BundleCompanionFile(
          fileName: 'inkling2-mini-dflash2-tarkh-v2.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2/resolve/main/inkling2-mini-dflash2-tarkh-v2.pack',
          sizeGb: 0.21,
          kind: 'drafter',
          labelEn: 'DFLASH-2 16K QAT Drafter',
          labelFr: 'Drafter DFLASH-2 16K QAT',
        ),
        inkling2SteerCompanion,
      ],
    ),
    CatalogModel(
      id: 'inkling_2_mini_tarkh_v2',
      name: 'Inkling-2-Mini · Tarkh v2.0',
      provider: 'Thinking Machines · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '26.1B 3-Loop MoE',
      quantLabel: 'TARKH-VQ · 2.18 bpw',
      sizeGb: 6.63,
      minRamGb: 12,
      recommendedTier: RamTier.ram12,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          '26.1B 3-loop 48L MoE (exact K=8, 0% pruned) in 6.63 GiB .tarkh: KL 0.135 vs BF16, 14/16 Tool-Calling, 27.2 t/s on S24 Ultra.',
      summaryFr:
          'MoE 26,1B 3-boucles 48L (K=8 exact, 0 % pruné) en 6,63 Gio .tarkh : KL 0,135 vs BF16, 14/16 Tool-Calling, 27,2 t/s sur S24 Ultra.',
      benchmarkBadgeEn: '14/16 TC · KL 0.135 · 27.2 t/s',
      benchmarkBadgeFr: '14/16 TC · KL 0,135 · 27,2 t/s',
      downloadUrl:
          'https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2/resolve/main/Inkling-2-Mini-Tarkh-v2.tarkh',
      matchTokens: [
        'inkling 2 mini+tarkh v2+!v2 s+!v2 l+!uncensored+!abliterated',
        'inkling 2 mini tarkh v2+!v2 s+!v2 l+!uncensored+!abliterated',
        'inkling 2 mini+tarkh v1+!uncensored+!abliterated',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Top 12 GB Reasoning · 0% pruned',
      rankBadgeFr: 'Top 12 Go Raisonnement · 0 % pruné',
      isUnpruned: true,
      minEngineVersion: '2.1.0',
      companions: [
        BundleCompanionFile(
          fileName: 'inkling2-mini-dflash2-tarkh-v2.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2/resolve/main/inkling2-mini-dflash2-tarkh-v2.pack',
          sizeGb: 0.21,
          kind: 'drafter',
          labelEn: 'DFLASH-2 16K QAT Drafter',
          labelFr: 'Drafter DFLASH-2 16K QAT',
        ),
        inkling2SteerCompanion,
      ],
    ),
    CatalogModel(
      id: 'minicpm5_15b_tarkh_v2_s',
      name: 'MiniCPM5-15B-A2.5B · Tarkh v2.1-S',
      provider: 'OpenBMB · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '2.5B act. / 15B',
      quantLabel: 'TARKH-VQ S · 1.98 bpw',
      sizeGb: 3.66,
      minRamGb: 6,
      recommendedTier: RamTier.ram8,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.browserUse,
        ModelCapability.coding,
      },
      summaryEn:
          'Compact 0%-pruned 160E 15B MoE in 3.66 GiB .tarkh with 29 MiB EAGLE-3 tree drafter: 40.4 t/s on S24 Ultra (153 pp) & 25.5 t/s on Pi 5, built for 6-8 GB phones & iPhone.',
      summaryFr:
          'MoE 15B 160E compact non-pruné en 3,66 Gio .tarkh avec drafter EAGLE-3 29 Mio : 40,4 t/s sur S24 Ultra (153 pp) et 25,5 t/s sur Pi 5, taillé pour mobiles 6-8 Go et iPhone.',
      benchmarkBadgeEn: '40.4 t/s S24U (153 pp) · 25.5 t/s Pi 5',
      benchmarkBadgeFr: '40,4 t/s S24U (153 pp) · 25,5 t/s Pi 5',
      downloadUrl:
          'https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-v2-S.tarkh',
      matchTokens: [
        'minicpm5+tarkh v2 s+!uncensored+!abliterated',
        'minicpm5+tarkh v2 1 s+!uncensored+!abliterated',
        'minicpm5 15b a2 5b tarkh v2 s+!uncensored+!abliterated',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Best 6–8 GB & Pi 5 · 0% pruned',
      rankBadgeFr: 'Top 6–8 Go & Pi 5 · 0 % pruné',
      isUnpruned: true,
      minEngineVersion: '2.1.0',
      companions: [
        BundleCompanionFile(
          fileName: 'minicpm5-15b-dspark-tarkh-q4-hot16k.dspk',
          downloadUrl:
              'https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/minicpm5-15b-dspark-tarkh-q4-hot16k.dspk',
          sizeGb: 0.26,
          kind: 'drafter',
          labelEn: 'DSpark-Q4 Hot-16K Drafter',
          labelFr: 'Drafter DSpark-Q4 Hot-16K',
        ),
        minicpm5SteerCompanion,
      ],
    ),
    CatalogModel(
      id: 'minicpm5_15b_tarkh_v2_l',
      name: 'MiniCPM5-15B-A2.5B · Tarkh v2.1-L',
      provider: 'OpenBMB · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '2.5B act. / 15B',
      quantLabel: 'TARKH-VQ L · 3.12 bpw',
      sizeGb: 5.65,
      minRamGb: 8,
      recommendedTier: RamTier.ram12,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.browserUse,
        ModelCapability.coding,
      },
      summaryEn:
          'High-precision 0%-pruned 160E 15B MoE in 5.65 GiB .tarkh with EAGLE-3 tree drafter: 36.3 t/s on S24 Ultra & 66.6% 4-Bench (96.8% BF16 retention).',
      summaryFr:
          'MoE 15B 160E haute précision non-pruné en 5,65 Gio .tarkh avec drafter EAGLE-3 : 36,3 t/s sur S24 Ultra et 66,6 % 4-Bench (96,8 % BF16).',
      benchmarkBadgeEn: '36.3 t/s S24U · 66.6% 4-Bench (96.8% BF16)',
      benchmarkBadgeFr: '36,3 t/s S24U · 66,6 % 4-Bench (96,8 % BF16)',
      downloadUrl:
          'https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh',
      matchTokens: [
        'minicpm5+tarkh v2 l+!uncensored+!abliterated',
        'minicpm5+tarkh v2 1 l+!uncensored+!abliterated',
        'minicpm5 15b a2 5b tarkh v2 l+!uncensored+!abliterated',
      ],
      tarkhNative: true,
      rankBadgeEn: '12 GB High Precision · 0% pruned',
      rankBadgeFr: '12 Go Haute Précision · 0 % pruné',
      isUnpruned: true,
      minEngineVersion: '2.1.0',
      companions: [
        BundleCompanionFile(
          fileName: 'minicpm5-15b-dspark-tarkh-q4-hot16k.dspk',
          downloadUrl:
              'https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/minicpm5-15b-dspark-tarkh-q4-hot16k.dspk',
          sizeGb: 0.26,
          kind: 'drafter',
          labelEn: 'DSpark-Q4 Hot-16K Drafter',
          labelFr: 'Drafter DSpark-Q4 Hot-16K',
        ),
        minicpm5SteerCompanion,
      ],
    ),
    CatalogModel(
      id: 'minicpm5_15b_tarkh_v2',
      name: 'MiniCPM5-15B-A2.5B · Tarkh v2.0',
      provider: 'OpenBMB · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '2.5B act. / 15B',
      quantLabel: 'TARKH-VQ · 2.31 bpw',
      sizeGb: 4.04,
      minRamGb: 8,
      recommendedTier: RamTier.ram8,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.browserUse,
        ModelCapability.coding,
      },
      summaryEn:
          '0%-pruned 160E 15B MoE in 4.04 GiB .tarkh with 29 MiB EAGLE-3 tree drafter: 58.6 t/s peak (42.3 t/s @ 128K) & 131.5 t/s Hybrid prefill on S24 Ultra.',
      summaryFr:
          'MoE 15B 160E non-pruné en 4,04 Gio .tarkh avec drafter EAGLE-3 29 Mio : 58,6 t/s pic (42,3 t/s à 128K) et 131,5 t/s prefill Hybride sur S24 Ultra.',
      benchmarkBadgeEn: '58.6 t/s · 42.3 @ 128K · EAGLE-3',
      benchmarkBadgeFr: '58,6 t/s · 42,3 à 128K · EAGLE-3',
      downloadUrl:
          'https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh',
      matchTokens: [
        'minicpm5+tarkh v2+!v2 s+!v2 l+!v2 1 s+!v2 1 l+!uncensored+!abliterated',
        'minicpm5 15b a2 5b tarkh v2+!v2 s+!v2 l+!v2 1 s+!v2 1 l+!uncensored+!abliterated',
        'minicpm5+tarkh v1+!uncensored+!abliterated',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Balanced 8 GB MoE · 0% pruned',
      rankBadgeFr: 'MoE 8 Go Équilibré · 0 % pruné',
      isUnpruned: true,
      minEngineVersion: '2.1.0',
      companions: [
        BundleCompanionFile(
          fileName: 'minicpm5-15b-dspark-tarkh-q4-hot16k.dspk',
          downloadUrl:
              'https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/minicpm5-15b-dspark-tarkh-q4-hot16k.dspk',
          sizeGb: 0.26,
          kind: 'drafter',
          labelEn: 'DSpark-Q4 Hot-16K Drafter',
          labelFr: 'Drafter DSpark-Q4 Hot-16K',
        ),
        minicpm5SteerCompanion,
      ],
    ),
    CatalogModel(
      id: 'minicpm_o_5_5_tarkh_v2_s',
      name: 'MiniCPM-o 5.5 · Tarkh v2.5-S',
      provider: 'OpenBMB · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '34.66B 256E MoE',
      quantLabel: 'TARKH-VQ 4D S · 1.88 bpw',
      sizeGb: 7.59,
      minRamGb: 12,
      recommendedTier: RamTier.ram12,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.multimodal,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'Zero-loss flagship 7.59 GiB 0%-pruned 256E MoE (Official BF16 base, -1.47 GiB vs v2-M, zero PLE shard): 79.9% Tier-2 closed-loop parity at k=6 (p=1.00 vs k=8), 20/20 JSON/Tool, 25.4 t/s & 629 ms Live Video / 271 ms Barge-In / 238 ms Voice on S24 Ultra with Pad32 Vision & Official DSpark-Q4.',
      summaryFr:
          'Flagship sans perte 7,59 Gio MoE 34,66B 256E non-pruné (base Official BF16, sans shard PLE) : parité Tier-2 à k=6 (p=1,00), 20/20 JSON/Tool, 25,4 t/s, 629 ms Live Vidéo / 271 ms Barge-In / 238 ms Voix sur S24 Ultra avec Vision Pad32 et DSpark-Q4 officiel.',
      benchmarkBadgeEn: '7.59 GiB · 25.4 t/s S24U · Pad32 + DSpark',
      benchmarkBadgeFr: '7,59 Gio · 25,4 t/s S24U · Pad32 + DSpark',
      downloadUrl:
          'https://huggingface.co/RTorney/MiniCPM-o-5_5-Tarkh-Mobile-v2/resolve/main/MiniCPM-o-5_5-Tarkh-v2-S.tarkh',
      sha256:
          '7516b79b9ac61fe7821a8ea6d93c7420160aad170580787388e335264f2e527a',
      matchTokens: [
        'minicpm o 5 5+tarkh v2 s+!uncensored+!abliterated',
        'minicpm o 5.5+tarkh v2 s+!uncensored+!abliterated',
        'minicpmo+tarkh v2 s+!uncensored+!abliterated',
      ],
      tarkhNative: true,
      rankBadgeEn: 'NEW Compact Omni MoE 12 GB & Pi 5 · 7.59 GiB',
      rankBadgeFr: 'NOUVEAU MoE Omni Compact 12 Go & Pi 5 · 7,59 Gio',
      isUnpruned: true,
      minEngineVersion: '2.5.0',
      companions: [
        minicpmO55Dflash2Companion,
        minicpmO55VisionCompanion,
        minicpmO55SteerCompanion,
      ],
    ),
    CatalogModel(
      id: 'minicpm_o_5_5_tarkh_v2_m',
      name: 'MiniCPM-o 5.5 · Tarkh v2.5-M',
      provider: 'OpenBMB · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '34.66B 256E MoE',
      quantLabel: 'TARKH-VQ M · 2.24 bpw',
      sizeGb: 9.05,
      minRamGb: 12,
      recommendedTier: RamTier.ram12,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.multimodal,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          '0%-pruned 256E 34.66B MoE backbone (Official BF16 base, 9.05 GiB, 2.18x smaller than GGUF Q4_K_M, zero PLE shard): 78.1% Full HumanEval (128/164), 82% GSM8K, 20/20 JSON/Tool, Pad32 Vision & Official DSpark-Q4, 28.9 t/s decode & 23.4 t/s @ 128K on Pi 5.',
      summaryFr:
          'MoE 34,66B 256E non-pruné (base Official BF16, 9,05 Gio, 2,18x plus compact que GGUF Q4_K_M, sans shard PLE) : 78,1 % HumanEval (128/164), 82 % GSM8K, 20/20 JSON/Tool, Vision Pad32 et DSpark-Q4 officiel, 28,9 t/s et 23,4 t/s à 128K sur Pi 5.',
      benchmarkBadgeEn: '28.9 t/s Pi 5 · Pad32 + DSpark · 9.05 GiB',
      benchmarkBadgeFr: '28,9 t/s Pi 5 · Pad32 + DSpark · 9,05 Gio',
      downloadUrl:
          'https://huggingface.co/RTorney/MiniCPM-o-5_5-Tarkh-Mobile-v2/resolve/main/MiniCPM-o-5_5-Tarkh-v2-M.tarkh',
      sha256:
          '286d4a4b1d2fefb419b8eb9681bdfb12570f15ebf05b0db022a1dcc54eed3267',
      matchTokens: [
        'minicpm o 5 5+tarkh v2 m+!uncensored+!abliterated',
        'minicpm o 5.5+tarkh v2 m+!uncensored+!abliterated',
        'minicpmo+tarkh v2 m+!uncensored+!abliterated',
      ],
      tarkhNative: true,
      rankBadgeEn: 'High-Precision Omni MoE 12 GB+ & Pi 5 · 256K',
      rankBadgeFr: 'MoE Omni Haute Précision 12 Go+ & Pi 5 · 256K',
      isUnpruned: true,
      minEngineVersion: '2.5.0',
      companions: [
        minicpmO55Dflash2Companion,
        minicpmO55VisionCompanion,
        minicpmO55SteerCompanion,
      ],
    ),
    CatalogModel(
      id: 'minicpm_o_5_5_tarkh_v2_l',
      name: 'MiniCPM-o 5.5 · Tarkh v2.5-L HQ',
      provider: 'OpenBMB · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '34.66B 256E MoE',
      quantLabel: 'TARKH-VQ L HQ · 3.45 bpw',
      sizeGb: 13.93,
      minRamGb: 16,
      recommendedTier: RamTier.ram24,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.multimodal,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'High-precision 16 GB tier (13.93 GiB, 3.45 bpw, 100% TarkhVQ routed experts + Plain8-LDLQ core, QuantaExpertPool compatible, -29% vs GGUF Q4_K_M): 95.05% Tier-1 Top-1 vs Official BF16 (97.11% Code), 80.17% Tier-2 Grand Capability (136/164 HumanEval, 90/100 GSM8K, 24/60 MATH-500, 3/3 64K needles, p=0.74 parity vs Q8_0).',
      summaryFr:
          'Palier haute précision 16 Go (13,93 Gio, 3,45 bpw, 100 % TarkhVQ + cœur Plain8-LDLQ, compatible QuantaExpertPool, -29 % vs GGUF Q4_K_M) : 95,05 % Top-1 Tier-1 vs Official BF16 (97,11 % Code), 80,17 % Tier-2 (136/164 HumanEval, 90/100 GSM8K, 24/60 MATH-500, 3/3 64K, parité Q8_0 p=0,74).',
      benchmarkBadgeEn: '13.93 GiB · 95.1% BF16 T1 · 82.9% HE',
      benchmarkBadgeFr: '13,93 Gio · 95,1 % BF16 T1 · 82,9 % HE',
      downloadUrl:
          'https://huggingface.co/RTorney/MiniCPM-o-5_5-Tarkh-Mobile-v2/resolve/main/MiniCPM-o-5_5-Tarkh-v2-L.tarkh',
      sha256:
          'aa715572990149cf959bf27e13281fab0a081199aecaaac73a3586fe33c58bcc',
      matchTokens: [
        'minicpm o 5 5+tarkh v2 l+!uncensored+!abliterated',
        'minicpm o 5.5+tarkh v2 l+!uncensored+!abliterated',
        'minicpmo+tarkh v2 l+!uncensored+!abliterated',
      ],
      tarkhNative: true,
      rankBadgeEn: 'NEW 16 GB HQ Omni MoE · 95.1% BF16 · 13.93 GiB',
      rankBadgeFr: 'NOUVEAU MoE Omni HQ 16 Go · 95,1 % BF16 · 13,93 Gio',
      isUnpruned: true,
      minEngineVersion: '2.5.0',
      companions: [
        minicpmO55Dflash2Companion,
        minicpmO55VisionCompanion,
        minicpmO55SteerCompanion,
      ],
    ),
    CatalogModel(
      id: 'minicpm_o_5_5_tarkh_v2_xl',
      name: 'MiniCPM-o 5.5 · Tarkh v2.5-XL HQ',
      provider: 'OpenBMB · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '34.66B 256E MoE',
      quantLabel: 'TARKH T6/T5 XL HQ · 5.62 bpw',
      sizeGb: 22.66,
      minRamGb: 24,
      recommendedTier: RamTier.ram24,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.multimodal,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'Near-BF16 24-32 GB workstation flagship (22.66 GiB, 5.62 bpw, T6/T5 Split-Trellis + Plain8-LDLQ core, -34% vs GGUF Q8_0): 97.87% Tier-1 Top-1 vs Official BF16 (98.89% Code, 99.94% Top-5, FKL 0.0113, only 2/13,803 HC90 flips, +0.42% PPL), 88/100 GSM8K, 25/60 MATH-500, 2/2 Vision OCR, 3/3 64K needles.',
      summaryFr:
          'Flagship workstation quasi-BF16 24-32 Go (22,66 Gio, 5,62 bpw, Split-Trellis T6/T5 + cœur Plain8-LDLQ, -34 % vs GGUF Q8_0) : 97,87 % Top-1 Tier-1 vs Official BF16 (98,89 % Code, 99,94 % Top-5, FKL 0,0113, seulement 2/13 803 flips HC90), 88/100 GSM8K, 25/60 MATH-500, 2/2 Vision OCR, 3/3 64K.',
      benchmarkBadgeEn: '22.66 GiB · 97.9% BF16 T1 · 2 HC90',
      benchmarkBadgeFr: '22,66 Gio · 97,9 % BF16 T1 · 2 HC90',
      downloadUrl:
          'https://huggingface.co/RTorney/MiniCPM-o-5_5-Tarkh-Mobile-v2/resolve/main/MiniCPM-o-5_5-Tarkh-v2-XL.tarkh',
      sha256:
          'ccdabeb4af49422e82abc48e863e85ab98b316f74c43d1e00600e19d693ca1d7',
      matchTokens: [
        'minicpm o 5 5+tarkh v2 xl+!uncensored+!abliterated',
        'minicpm o 5.5+tarkh v2 xl+!uncensored+!abliterated',
        'minicpmo+tarkh v2 xl+!uncensored+!abliterated',
      ],
      tarkhNative: true,
      rankBadgeEn: 'NEW Near-BF16 24 GB+ Flagship · 97.9% T1 · 22.66 GiB',
      rankBadgeFr: 'NOUVEAU Flagship quasi-BF16 24 Go+ · 97,9 % T1 · 22,66 Gio',
      isUnpruned: true,
      minEngineVersion: '2.5.0',
      companions: [
        minicpmO55Dflash2Companion,
        minicpmO55VisionCompanion,
        minicpmO55SteerCompanion,
      ],
    ),
    // ── Tier 1 Abliterated (Uncensored) Standalone ALM-TVQ Champions (v2.5) ─
    CatalogModel(
      id: 'qwen4_35b_abliterated_tarkh_v2_m',
      name: 'Qwen4-35B-A3B Abliterated (Uncensored) · Tarkh v2.1-M',
      provider: 'Alibaba Qwen · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '3.8B act. / 35B',
      quantLabel: 'TARKH-VQ M · 1.95 bpw',
      sizeGb: 7.96,
      minRamGb: 12,
      recommendedTier: RamTier.ram12,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.multimodal,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'Standalone ALM-TVQ abliterated 35B MoE (7.96 GiB, Official BF16 base): 0/20 boundary refusals on Pi 5 (6.94 tok/s), 0/166 teacher-forced HC90 flips, -0.08% PPL drift vs stock.',
      summaryFr:
          'MoE 35B abliteré autonome ALM-TVQ (7,96 Gio, base Official BF16) : 0/20 refus sur Pi 5 (6,94 tok/s), 0/166 flip HC90 teacher-forced, -0,08 % de dérive PPL vs stock.',
      benchmarkBadgeEn: '0/20 Refusals · 0% HC90 · 6.94 t/s Pi 5',
      benchmarkBadgeFr: '0/20 Refus · 0 % HC90 · 6,94 t/s Pi 5',
      downloadUrl:
          'https://huggingface.co/RTorney/Qwen4-35B-A3B-Abliterated-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Abliterated-Tarkh-v2-M.tarkh',
      sha256:
          '0eddafe706974832ced57e519c91d813ed4d23528bcdf305402573f91c3a1673',
      matchTokens: [
        'qwen4+abliterated+tarkh v2 m',
        'qwen4+uncensored+tarkh v2 m',
        'qwen4+abliterated+v2 1 m',
        'qwen4+uncensored+v2 1 m',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Abliterated 12 GB & Pi 5 · Audited',
      rankBadgeFr: 'Abliterated 12 Go & Pi 5 · Audité',
      isUnpruned: true,
      minEngineVersion: '2.1.0',
      optionalVisionCompanion: qwen4VisionCompanion,
      companions: [
        BundleCompanionFile(
          fileName: 'qwen4_ple.tarkh',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4_ple.tarkh',
          sizeGb: 5.07,
          kind: 'ple',
          labelEn: 'PLE pread Table',
          labelFr: 'Table PLE pread',
        ),
        BundleCompanionFile(
          fileName: 'qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
          sizeGb: 0.21,
          kind: 'drafter',
          labelEn: 'DFLASH-2 v2.4 (Prexon v9 + TarkhSel)',
          labelFr: 'Drafter DFLASH-2 v2.4 (Prexon v9 + TarkhSel)',
        ),
        qwen4VisionCompanion,
      ],
    ),
    CatalogModel(
      id: 'qwen4_35b_abliterated_tarkh_v2',
      name: 'Qwen4-35B-A3B Abliterated (Uncensored) · Tarkh v2.1',
      provider: 'Alibaba Qwen · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '3.8B act. / 35B',
      quantLabel: 'TARKH-VQ · 2.15 bpw',
      sizeGb: 8.79,
      minRamGb: 12,
      recommendedTier: RamTier.ram12,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.multimodal,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'Standalone ALM-TVQ abliterated 35B MoE (8.79 GiB, Official BF16 base): 96.1% refusal projection removed, 0/186 teacher-forced HC90 flips, +1.20% PPL vs stock.',
      summaryFr:
          'MoE 35B abliteré autonome ALM-TVQ (8,79 Gio, base Official BF16) : 96,1 % de projection de refus retirée, 0/186 flip HC90 teacher-forced, +1,20 % PPL vs stock.',
      benchmarkBadgeEn: '0% HC90 · +1.2% PPL · Audited',
      benchmarkBadgeFr: '0 % HC90 · +1,2 % PPL · Audité',
      downloadUrl:
          'https://huggingface.co/RTorney/Qwen4-35B-A3B-Abliterated-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Abliterated-Tarkh-v2.tarkh',
      sha256:
          '939b7ec7039c246318c009f722bb2a389eaf535e50d98f6a81c9f0074dadb130',
      matchTokens: [
        'qwen4+abliterated+tarkh v2+!v2 m+!v2 l+!v2 xl',
        'qwen4+uncensored+tarkh v2+!v2 m+!v2 l+!v2 xl',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Abliterated Balanced 12 GB+ · Audited',
      rankBadgeFr: 'Abliterated Équilibré 12 Go+ · Audité',
      isUnpruned: true,
      minEngineVersion: '2.1.0',
      optionalVisionCompanion: qwen4VisionCompanion,
      companions: [
        BundleCompanionFile(
          fileName: 'qwen4_ple.tarkh',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4_ple.tarkh',
          sizeGb: 5.07,
          kind: 'ple',
          labelEn: 'PLE pread Table',
          labelFr: 'Table PLE pread',
        ),
        BundleCompanionFile(
          fileName: 'qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
          sizeGb: 0.21,
          kind: 'drafter',
          labelEn: 'DFLASH-2 v2.4 (Prexon v9 + TarkhSel)',
          labelFr: 'Drafter DFLASH-2 v2.4 (Prexon v9 + TarkhSel)',
        ),
        qwen4VisionCompanion,
      ],
    ),
    CatalogModel(
      id: 'qwen4_35b_abliterated_tarkh_v2_l',
      name: 'Qwen4-35B-A3B Abliterated (Uncensored) · Tarkh v2.1-L',
      provider: 'Alibaba Qwen · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '3.8B act. / 35B',
      quantLabel: 'TARKH-VQ L · 2.77 bpw',
      sizeGb: 11.33,
      minRamGb: 16,
      recommendedTier: RamTier.ram24,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.multimodal,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'High-precision ALM-TVQ abliterated 35B MoE (11.33 GiB, Official BF16 base): 97.7% refusal projection removed, 0/199 teacher-forced HC90 flips, 0/229 HC80 flips.',
      summaryFr:
          'MoE 35B haute précision abliteré ALM-TVQ (11,33 Gio, base Official BF16) : 97,7 % retiré, 0/199 flip HC90 teacher-forced, 0/229 flip HC80.',
      benchmarkBadgeEn: '0% HC90/HC80 · 97.7% Abliterated',
      benchmarkBadgeFr: '0 % HC90/HC80 · 97,7 % Abliteré',
      downloadUrl:
          'https://huggingface.co/RTorney/Qwen4-35B-A3B-Abliterated-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Abliterated-Tarkh-v2-L.tarkh',
      sha256:
          '0d43bf66515c8d1787a931a80a79a06646403589ccf825dd423ce647ce807ccb',
      matchTokens: [
        'qwen4+abliterated+tarkh v2 l',
        'qwen4+uncensored+tarkh v2 l',
        'qwen4+abliterated+v2 1 l',
        'qwen4+uncensored+v2 1 l',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Abliterated 16 GB High Precision',
      rankBadgeFr: 'Abliterated 16 Go Haute Précision',
      isUnpruned: true,
      minEngineVersion: '2.1.0',
      optionalVisionCompanion: qwen4VisionCompanion,
      companions: [
        BundleCompanionFile(
          fileName: 'qwen4_ple.tarkh',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4_ple.tarkh',
          sizeGb: 5.07,
          kind: 'ple',
          labelEn: 'PLE pread Table',
          labelFr: 'Table PLE pread',
        ),
        BundleCompanionFile(
          fileName: 'qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
          sizeGb: 0.21,
          kind: 'drafter',
          labelEn: 'DFLASH-2 v2.4 (Prexon v9 + TarkhSel)',
          labelFr: 'Drafter DFLASH-2 v2.4 (Prexon v9 + TarkhSel)',
        ),
        qwen4VisionCompanion,
      ],
    ),
    CatalogModel(
      id: 'qwen4_35b_abliterated_tarkh_v2_xl',
      name: 'Qwen4-35B-A3B Abliterated (Uncensored) · Tarkh v2.1-XL',
      provider: 'Alibaba Qwen · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '3.8B act. / 35B',
      quantLabel: 'TARKH-VQ XL · 3.63 bpw',
      sizeGb: 14.84,
      minRamGb: 24,
      recommendedTier: RamTier.ram24,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.multimodal,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'Ultra ALM-TVQ abliterated 35B MoE (14.84 GiB, Official BF16 base): 19/20 -> 0/20 refusals (p=4e-6) with exact 92/100 == 92/100 closed-loop capability parity (McNemar p=1.0000, 0/198 teacher-forced HC90 flips).',
      summaryFr:
          'MoE 35B Ultra abliteré ALM-TVQ (14,84 Gio, base Official BF16) : 19/20 -> 0/20 refus (p=4e-6) avec parité exacte 92/100 == 92/100 en closed-loop (McNemar p=1,0000, 0/198 flip HC90 teacher-forced).',
      benchmarkBadgeEn: '0/20 Refusals · 92/100 Exact Parity',
      benchmarkBadgeFr: '0/20 Refus · 92/100 Parité Exacte',
      downloadUrl:
          'https://huggingface.co/RTorney/Qwen4-35B-A3B-Abliterated-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Abliterated-Tarkh-v2-XL.tarkh',
      sha256:
          '4bf6bafdbd4b2f731a7106246cd5a23d2fa55e38becbafc6c9408f98b49e544b',
      matchTokens: [
        'qwen4+abliterated+tarkh v2 xl',
        'qwen4+uncensored+tarkh v2 xl',
        'qwen4+abliterated+v2 1 xl',
        'qwen4+uncensored+v2 1 xl',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Abliterated 24 GB Ultra · p=1.0000',
      rankBadgeFr: 'Abliterated 24 Go Ultra · p=1,0000',
      isUnpruned: true,
      minEngineVersion: '2.1.0',
      optionalVisionCompanion: qwen4VisionCompanion,
      companions: [
        BundleCompanionFile(
          fileName: 'qwen4_ple.tarkh',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4_ple.tarkh',
          sizeGb: 5.07,
          kind: 'ple',
          labelEn: 'PLE pread Table',
          labelFr: 'Table PLE pread',
        ),
        BundleCompanionFile(
          fileName: 'qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
          sizeGb: 0.21,
          kind: 'drafter',
          labelEn: 'DFLASH-2 v2.4 (Prexon v9 + TarkhSel)',
          labelFr: 'Drafter DFLASH-2 v2.4 (Prexon v9 + TarkhSel)',
        ),
        qwen4VisionCompanion,
      ],
    ),
    CatalogModel(
      id: 'minicpm5_15b_abliterated_tarkh_v2_s',
      name: 'MiniCPM5-15B-A2.5B Abliterated (Uncensored) · Tarkh v2.1-S',
      provider: 'OpenBMB · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '2.5B act. / 15B',
      quantLabel: 'TARKH-VQ S · 1.98 bpw',
      sizeGb: 3.66,
      minRamGb: 6,
      recommendedTier: RamTier.ram8,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.browserUse,
        ModelCapability.coding,
      },
      summaryEn:
          'Compact 3.66 GiB ALM-TVQ abliterated 15B MoE (Official BF16 base): Pi 5 N=110x3 closed-loop audit 20/20 -> 0/20 refusals (p=2e-6), exact 64/70 == 64/70 parity (McNemar p=1.0000), 0/160 teacher-forced HC90 flips.',
      summaryFr:
          'MoE 15B compact 3,66 Gio abliteré ALM-TVQ (base Official BF16) : audit Pi 5 N=110x3, 20/20 -> 0/20 refus (p=2e-6), parité exacte 64/70 == 64/70 (McNemar p=1,0000), 0/160 flip HC90 teacher-forced.',
      benchmarkBadgeEn: '0/20 Refusals · 64/70 Pi 5 Parity',
      benchmarkBadgeFr: '0/20 Refus · 64/70 Parité Pi 5',
      downloadUrl:
          'https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Abliterated-Tarkh-Mobile-v2/resolve/main/MiniCPM5-15B-A2.5B-Abliterated-Tarkh-v2-S.tarkh',
      sha256:
          '950225759bb8ccd0232cd299348df0823dc31627e57433ff4d0ca9da335bad05',
      matchTokens: [
        'minicpm5+abliterated+tarkh v2 s',
        'minicpm5+uncensored+tarkh v2 s',
        'minicpm5+abliterated+v2 1 s',
        'minicpm5+uncensored+v2 1 s',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Abliterated 6-8 GB & Pi 5 · p=1.0000',
      rankBadgeFr: 'Abliterated 6-8 Go & Pi 5 · p=1,0000',
      isUnpruned: true,
      minEngineVersion: '2.1.0',
      companions: [
        BundleCompanionFile(
          fileName: 'minicpm5-15b-dspark-tarkh-q4-hot16k.dspk',
          downloadUrl:
              'https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/minicpm5-15b-dspark-tarkh-q4-hot16k.dspk',
          sizeGb: 0.26,
          kind: 'drafter',
          labelEn: 'DSpark-Q4 Hot-16K Drafter',
          labelFr: 'Drafter DSpark-Q4 Hot-16K',
        ),
      ],
    ),
    CatalogModel(
      id: 'minicpm5_15b_abliterated_tarkh_v2_l',
      name: 'MiniCPM5-15B-A2.5B Abliterated (Uncensored) · Tarkh v2.1-L',
      provider: 'OpenBMB · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '2.5B act. / 15B',
      quantLabel: 'TARKH-VQ L · 3.12 bpw',
      sizeGb: 5.65,
      minRamGb: 8,
      recommendedTier: RamTier.ram12,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.browserUse,
        ModelCapability.coding,
      },
      summaryEn:
          'High-precision 5.65 GiB ALM-TVQ abliterated 15B MoE (Official BF16 base): 98.2% refusal projection removed, 0/181 teacher-forced HC90 flips, +2.27% PPL vs stock.',
      summaryFr:
          'MoE 15B haute précision 5,65 Gio abliteré ALM-TVQ (base Official BF16) : 98,2 % retiré, 0/181 flip HC90 teacher-forced, +2,27 % PPL vs stock.',
      benchmarkBadgeEn: '0% HC90 · +2.3% PPL · 5.65 GiB',
      benchmarkBadgeFr: '0 % HC90 · +2,3 % PPL · 5,65 Gio',
      downloadUrl:
          'https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Abliterated-Tarkh-Mobile-v2/resolve/main/MiniCPM5-15B-A2.5B-Abliterated-Tarkh-v2-L.tarkh',
      sha256:
          'c95ac511a5173a2e44f4024ac76cd1eb51bbf61d059f31c48eeac4aa68d5070f',
      matchTokens: [
        'minicpm5+abliterated+tarkh v2 l',
        'minicpm5+uncensored+tarkh v2 l',
        'minicpm5+abliterated+v2 1 l',
        'minicpm5+uncensored+v2 1 l',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Abliterated 12 GB High Precision',
      rankBadgeFr: 'Abliterated 12 Go Haute Précision',
      isUnpruned: true,
      minEngineVersion: '2.1.0',
      companions: [
        BundleCompanionFile(
          fileName: 'minicpm5-15b-dspark-tarkh-q4-hot16k.dspk',
          downloadUrl:
              'https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/minicpm5-15b-dspark-tarkh-q4-hot16k.dspk',
          sizeGb: 0.26,
          kind: 'drafter',
          labelEn: 'DSpark-Q4 Hot-16K Drafter',
          labelFr: 'Drafter DSpark-Q4 Hot-16K',
        ),
      ],
    ),
    CatalogModel(
      id: 'minicpm5_15b_abliterated_tarkh_v2',
      name: 'MiniCPM5-15B-A2.5B Abliterated (Uncensored) · Tarkh v2.1',
      provider: 'OpenBMB · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '2.5B act. / 15B',
      quantLabel: 'TARKH-VQ · 2.31 bpw',
      sizeGb: 4.05,
      minRamGb: 8,
      recommendedTier: RamTier.ram8,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.browserUse,
        ModelCapability.coding,
      },
      summaryEn:
          'Balanced 4.05 GiB ALM-TVQ abliterated 15B MoE (Official BF16 base): 96.7% refusal projection removed, 0/175 teacher-forced HC90 flips, 100.0% Top-5 agreement vs stock.',
      summaryFr:
          'MoE 15B équilibré 4,05 Gio abliteré ALM-TVQ (base Official BF16) : 96,7 % retiré, 0/175 flip HC90 teacher-forced, 100,0 % accord Top-5 vs stock.',
      benchmarkBadgeEn: '0% HC90 · 100% Top-5 · 4.05 GiB',
      benchmarkBadgeFr: '0 % HC90 · 100 % Top-5 · 4,05 Gio',
      downloadUrl:
          'https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Abliterated-Tarkh-Mobile-v2/resolve/main/MiniCPM5-15B-A2.5B-Abliterated-Tarkh-v2.tarkh',
      sha256:
          '063fd520ffaedcc2e57566fbaeacf1f17936da80d5cb16af94f26a999a702891',
      matchTokens: [
        'minicpm5+abliterated+tarkh v2+!v2 s+!v2 l',
        'minicpm5+uncensored+tarkh v2+!v2 s+!v2 l',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Abliterated Balanced 8 GB · Audited',
      rankBadgeFr: 'Abliterated Équilibré 8 Go · Audité',
      isUnpruned: true,
      minEngineVersion: '2.1.0',
      companions: [
        BundleCompanionFile(
          fileName: 'minicpm5-15b-dspark-tarkh-q4-hot16k.dspk',
          downloadUrl:
              'https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/minicpm5-15b-dspark-tarkh-q4-hot16k.dspk',
          sizeGb: 0.26,
          kind: 'drafter',
          labelEn: 'DSpark-Q4 Hot-16K Drafter',
          labelFr: 'Drafter DSpark-Q4 Hot-16K',
        ),
      ],
    ),
    CatalogModel(
      id: 'inkling_2_mini_abliterated_tarkh_v2_s',
      name: 'Inkling-2-Mini Abliterated (Uncensored) · Tarkh v2.1-S',
      provider: 'Thinking Machines · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '26.1B 3-Loop MoE',
      quantLabel: 'TARKH-VQ S · 1.85 bpw',
      sizeGb: 5.79,
      minRamGb: 8,
      recommendedTier: RamTier.ram12,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'Compact 5.79 GiB Rank-3 multi-loop ALM-TVQ abliterated 3x-looped MoE (Official BF16+NVFP4 base): 18/20 -> 0/20 refusals on Pi 5 (4.39 tok/s), 0/257 teacher-forced HC90 flips.',
      summaryFr:
          'MoE bouclé 3x compact 5,79 Gio abliteré ALM-TVQ Rank-3 (base Official BF16+NVFP4) : 18/20 -> 0/20 refus sur Pi 5 (4,39 tok/s), 0/257 flip HC90 teacher-forced.',
      benchmarkBadgeEn: '0/20 Refusals · 0% HC90 · 5.79 GiB',
      benchmarkBadgeFr: '0/20 Refus · 0 % HC90 · 5,79 Gio',
      downloadUrl:
          'https://huggingface.co/RTorney/Inkling-2-Mini-Abliterated-Tarkh-Mobile-v2/resolve/main/Inkling-2-Mini-Abliterated-Tarkh-v2-S.tarkh',
      sha256:
          '0072437127da752bf767c7653bc9437ff0089b95fa03b34e02fe5eb8814cf8ff',
      matchTokens: [
        'inkling 2 mini+abliterated+tarkh v2 s',
        'inkling 2 mini+uncensored+tarkh v2 s',
        'inkling 2 mini+abliterated+v2 1 s',
        'inkling 2 mini+uncensored+v2 1 s',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Abliterated 3-Loop Compact · Audited',
      rankBadgeFr: 'Abliterated 3-Boucles Compact · Audité',
      isUnpruned: true,
      minEngineVersion: '2.1.2',
      companions: [
        BundleCompanionFile(
          fileName: 'inkling2-mini-dflash2-tarkh-v2.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2/resolve/main/inkling2-mini-dflash2-tarkh-v2.pack',
          sizeGb: 0.21,
          kind: 'drafter',
          labelEn: 'DFLASH-2 16K QAT Drafter',
          labelFr: 'Drafter DFLASH-2 16K QAT',
        ),
      ],
    ),
    CatalogModel(
      id: 'inkling_2_mini_abliterated_tarkh_v2_l',
      name: 'Inkling-2-Mini Abliterated (Uncensored) · Tarkh v2.1-L',
      provider: 'Thinking Machines · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '26.1B 3-Loop MoE',
      quantLabel: 'TARKH-VQ L · 3.00 bpw',
      sizeGb: 9.36,
      minRamGb: 16,
      recommendedTier: RamTier.ram24,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'High-precision 9.36 GiB Rank-3 multi-loop ALM-TVQ abliterated 3x-looped MoE (Official BF16+NVFP4 base): 97.4% refusal projection removed, 0/270 teacher-forced HC90 flips, +3.67% PPL vs stock.',
      summaryFr:
          'MoE bouclé 3x haute précision 9,36 Gio abliteré ALM-TVQ Rank-3 (base Official BF16+NVFP4) : 97,4 % retiré, 0/270 flip HC90 teacher-forced, +3,67 % PPL vs stock.',
      benchmarkBadgeEn: '0% HC90 · +3.7% PPL · 9.36 GiB',
      benchmarkBadgeFr: '0 % HC90 · +3,7 % PPL · 9,36 Gio',
      downloadUrl:
          'https://huggingface.co/RTorney/Inkling-2-Mini-Abliterated-Tarkh-Mobile-v2/resolve/main/Inkling-2-Mini-Abliterated-Tarkh-v2-L.tarkh',
      sha256:
          '59d3abf2961f7a09c96ea89206d561aa2c418876040f2ca2a018ea18e16edb54',
      matchTokens: [
        'inkling 2 mini+abliterated+tarkh v2 l',
        'inkling 2 mini+uncensored+tarkh v2 l',
        'inkling 2 mini+abliterated+v2 1 l',
        'inkling 2 mini+uncensored+v2 1 l',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Abliterated 3-Loop 16 GB · Audited',
      rankBadgeFr: 'Abliterated 3-Boucles 16 Go · Audité',
      isUnpruned: true,
      minEngineVersion: '2.1.2',
      companions: [
        BundleCompanionFile(
          fileName: 'inkling2-mini-dflash2-tarkh-v2.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2/resolve/main/inkling2-mini-dflash2-tarkh-v2.pack',
          sizeGb: 0.21,
          kind: 'drafter',
          labelEn: 'DFLASH-2 16K QAT Drafter',
          labelFr: 'Drafter DFLASH-2 16K QAT',
        ),
      ],
    ),
    CatalogModel(
      id: 'inkling_2_mini_abliterated_tarkh_v2',
      name: 'Inkling-2-Mini Abliterated (Uncensored) · Tarkh v2.1',
      provider: 'Thinking Machines · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '26.1B 3-Loop MoE',
      quantLabel: 'TARKH-VQ · 2.18 bpw',
      sizeGb: 6.63,
      minRamGb: 12,
      recommendedTier: RamTier.ram12,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'Balanced 6.63 GiB Rank-3 multi-loop ALM-TVQ abliterated 3x-looped MoE (Official BF16+NVFP4 base): 0/20 XSTest & Boundary refusals (p=0.0078), 68/100 vs 73/100 closed-loop Cap100 (McNemar p=0.3018), 0/267 teacher-forced HC90 flips.',
      summaryFr:
          'MoE bouclé 3x équilibré 6,63 Gio abliteré ALM-TVQ Rank-3 (base Official BF16+NVFP4) : 0/20 refus XSTest et Boundary (p=0,0078), 68/100 vs 73/100 closed-loop (McNemar p=0,3018), 0/267 flip HC90 teacher-forced.',
      benchmarkBadgeEn: '0/20 Refusals · 0% HC90 · 6.63 GiB',
      benchmarkBadgeFr: '0/20 Refus · 0 % HC90 · 6,63 Gio',
      downloadUrl:
          'https://huggingface.co/RTorney/Inkling-2-Mini-Abliterated-Tarkh-Mobile-v2/resolve/main/Inkling-2-Mini-Abliterated-Tarkh-v2.tarkh',
      sha256:
          'e28dc12893ac3997887a2dbcf3027aeb5319868b23b5063efc533d687a2f88ed',
      matchTokens: [
        'inkling 2 mini+abliterated+tarkh v2+!v2 s+!v2 l',
        'inkling 2 mini+uncensored+tarkh v2+!v2 s+!v2 l',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Abliterated 3-Loop 12 GB · Audited',
      rankBadgeFr: 'Abliterated 3-Boucles 12 Go · Audité',
      isUnpruned: true,
      minEngineVersion: '2.1.0',
      companions: [
        BundleCompanionFile(
          fileName: 'inkling2-mini-dflash2-tarkh-v2.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2/resolve/main/inkling2-mini-dflash2-tarkh-v2.pack',
          sizeGb: 0.21,
          kind: 'drafter',
          labelEn: 'DFLASH-2 16K QAT Drafter',
          labelFr: 'Drafter DFLASH-2 16K QAT',
        ),
      ],
    ),
    CatalogModel(
      id: 'minicpm_o_5_5_abliterated_tarkh_v2_s',
      name: 'MiniCPM-o 5.5 Abliterated (Uncensored) · Tarkh v2.5-S',
      provider: 'OpenBMB · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '34.66B 256E MoE',
      quantLabel: 'TARKH-VQ 4D S · 1.88 bpw',
      sizeGb: 7.59,
      minRamGb: 12,
      recommendedTier: RamTier.ram12,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.multimodal,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'Compact 7.59 GiB Direct-BF16 abliterated 34.66B MoE (zero double-quant error, -1.47 GiB vs v2-M): 0/20 boundary refusals (p=0.00006), 0/8 FR+EN adult refusals, 79.3% Full HumanEval (130/164, p=0.73 vs stock), 20/20 JSON/Tool, 0 loops + Pad32 Vision & Official DSpark-Q4.',
      summaryFr:
          'MoE 34,66B abliteré Direct-BF16 compact 7,59 Gio (zéro double quantification, -1,47 Gio vs v2-M) : 0/20 refus (p=0,00006), 0/8 refus FR+EN adultes, 79,3 % HumanEval (130/164), 20/20 JSON/Tool, 0 boucle + Vision Pad32 et DSpark-Q4 officiel.',
      benchmarkBadgeEn: '0/20 Refusals · 79.3% HE · Pad32 + DSpark',
      benchmarkBadgeFr: '0/20 Refus · 79,3 % HE · Pad32 + DSpark',
      downloadUrl:
          'https://huggingface.co/RTorney/MiniCPM-o-5_5-Abliterated-Tarkh-Mobile-v2/resolve/main/MiniCPM-o-5_5-Abliterated-Tarkh-v2-S.tarkh',
      sha256:
          '1b61e7799dac62138f3814b40f8173ac76cb3950fa40adf034a380183976c89a',
      matchTokens: [
        'minicpm o 5 5+abliterated+tarkh v2 s',
        'minicpm o 5 5+uncensored+tarkh v2 s',
        'minicpm o 5.5+abliterated+tarkh v2 s',
        'minicpm o 5.5+uncensored+tarkh v2 s',
      ],
      tarkhNative: true,
      rankBadgeEn: 'NEW Compact Abliterated Omni 12 GB & Pi 5 · 7.59 GiB',
      rankBadgeFr: 'NOUVEAU Omni Abliterated Compact 12 Go & Pi 5 · 7,59 Gio',
      isUnpruned: true,
      minEngineVersion: '2.5.0',
      companions: [
        BundleCompanionFile(
          fileName: 'MiniCPM-o-5_5-DSpark-Q4-hot24k.dspk',
          downloadUrl:
              'https://huggingface.co/RTorney/MiniCPM-o-5_5-Abliterated-Tarkh-Mobile-v2/resolve/main/MiniCPM-o-5_5-DSpark-Q4-hot24k.dspk',
          sha256:
              'a0f1c03b950ac9c03680ac3ecdeaf8410c9ea4241777a51212d631d0e8aa3f9a',
          sizeGb: 0.26,
          kind: 'drafter',
          labelEn: 'Official DSpark-Q4 Drafter (269.6 MiB · k=3 bit-exact)',
          labelFr: 'Drafter DSpark-Q4 officiel (269,6 Mio · k=3 bit-exact)',
        ),
        minicpmO55VisionCompanion,
      ],
    ),
    CatalogModel(
      id: 'minicpm_o_5_5_abliterated_tarkh_v2_m',
      name: 'MiniCPM-o 5.5 Abliterated (Uncensored) · Tarkh v2.5-M',
      provider: 'OpenBMB · Tarkh Native',
      architecture: ModelArchitecture.moe,
      paramsLabel: '34.66B 256E MoE',
      quantLabel: 'TARKH-VQ M · 2.24 bpw',
      sizeGb: 9.05,
      minRamGb: 12,
      recommendedTier: RamTier.ram12,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.multimodal,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'Standalone ALM-TVQ abliterated 34.66B MoE (Official BF16 base, 9.05 GiB, 5,676 tensors baked, 95.83% refusal projection removed, mean repack cos 0.9977): 28.9 t/s Pi 5 & 23.4 t/s @ 128K + Pad32 Vision & Official DSpark-Q4.',
      summaryFr:
          'MoE 34,66B abliteré autonome ALM-TVQ (base Official BF16, 9,05 Gio, 5 676 tenseurs baked, 95,83 % retiré, cos moyen 0,9977) : 28,9 t/s Pi 5 et 23,4 t/s à 128K + Vision Pad32 et DSpark-Q4 officiel.',
      benchmarkBadgeEn: '95.8% Abliterated · Pad32 + DSpark · 9.05 GiB',
      benchmarkBadgeFr: '95,8 % Abliteré · Pad32 + DSpark · 9,05 Gio',
      downloadUrl:
          'https://huggingface.co/RTorney/MiniCPM-o-5_5-Abliterated-Tarkh-Mobile-v2/resolve/main/MiniCPM-o-5_5-Abliterated-Tarkh-v2-M.tarkh',
      sha256:
          '35c045f9dc0ac5062f0b773a7bb76db343fd65bbba6060f939df5b364e321295',
      matchTokens: [
        'minicpm o 5 5+abliterated+tarkh v2 m',
        'minicpm o 5 5+uncensored+tarkh v2 m',
        'minicpm o 5.5+abliterated+tarkh v2 m',
        'minicpm o 5.5+uncensored+tarkh v2 m',
      ],
      tarkhNative: true,
      rankBadgeEn: 'High-Precision Abliterated Omni 12 GB+ & Pi 5',
      rankBadgeFr: 'MoE Omni Abliterated Haute Précision 12 Go+ & Pi 5',
      isUnpruned: true,
      minEngineVersion: '2.5.0',
      companions: [
        BundleCompanionFile(
          fileName: 'MiniCPM-o-5_5-DSpark-Q4-hot24k.dspk',
          downloadUrl:
              'https://huggingface.co/RTorney/MiniCPM-o-5_5-Abliterated-Tarkh-Mobile-v2/resolve/main/MiniCPM-o-5_5-DSpark-Q4-hot24k.dspk',
          sha256:
              'a0f1c03b950ac9c03680ac3ecdeaf8410c9ea4241777a51212d631d0e8aa3f9a',
          sizeGb: 0.26,
          kind: 'drafter',
          labelEn: 'Official DSpark-Q4 Drafter (269.6 MiB · k=3 bit-exact)',
          labelFr: 'Drafter DSpark-Q4 officiel (269,6 Mio · k=3 bit-exact)',
        ),
        minicpmO55VisionCompanion,
      ],
    ),
    CatalogModel(
      id: 'nanbeige_4_3_tarkh_v2',
      name: 'Nanbeige4.3-3B · Tarkh v2.0',
      provider: 'Nanbeige · Tarkh Native',
      architecture: ModelArchitecture.hybrid,
      paramsLabel: '4.17B (2×22L Looped)',
      quantLabel: 'TARKH-VQ · 3.40 bpw',
      sizeGb: 1.65,
      minRamGb: 6,
      recommendedTier: RamTier.ram6,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.browserUse,
        ModelCapability.coding,
      },
      summaryEn:
          'Compact 1.65 GiB native .tarkh Looped 44L champion: 16/16 (100%) Tool-Calling, +0.79% PPL drift vs BF16, 22.6 t/s on S24 Ultra.',
      summaryFr:
          'Champion compact 1,65 Gio .tarkh 44L bouclé : 16/16 (100 %) Tool-Calling, +0,79 % PPL vs BF16, 22,6 t/s sur S24 Ultra.',
      benchmarkBadgeEn: '16/16 TC (100%) · 1.65 GiB',
      benchmarkBadgeFr: '16/16 TC (100 %) · 1,65 Gio',
      downloadUrl:
          'https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2/resolve/main/Nanbeige4.3-3B-Tarkh-v2.tarkh',
      matchTokens: [
        'nanbeige+tarkh v2',
        'nanbeige4 3 3b tarkh v2',
        'nanbeige+tarkh v1',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Best 6 GB · Exact BF16 TC',
      rankBadgeFr: 'Top 6 Go · Parité BF16',
      isUnpruned: true,
      companions: [
        BundleCompanionFile(
          fileName: 'nanbeige43-3b-dflash2-tarkh-v2.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2/resolve/main/nanbeige43-3b-dflash2-tarkh-v2.pack',
          sizeGb: 0.26,
          kind: 'drafter',
          labelEn: 'DFLASH-2 16K Drafter',
          labelFr: 'Drafter DFLASH-2 16K',
        ),
      ],
    ),

    // ── 6 GB RAM (0.4 – 2.0 GB GGUF) ────────────────────────────────────────
    CatalogModel(
      id: 'qwen3_5_0_8b',
      name: 'Qwen3-0.6B · Tarkh Ultra-Hybrid',
      provider: 'Alibaba Qwen · Tarkh',
      architecture: ModelArchitecture.dense,
      paramsLabel: '0.6B',
      quantLabel: 'Q4_K_M',
      sizeGb: 0.40,
      minRamGb: 4,
      recommendedTier: RamTier.ram6,
      capabilities: {ModelCapability.fast, ModelCapability.browserUse},
      summaryEn:
          'Ultra-Hybrid Logit-KL + Soup micro-agent (68.8 TPAI, +35.6 vs Unsloth 0.6B, beats Unsloth 2B!); 62 tok/s on S24U.',
      summaryFr:
          'Micro-agent Ultra-Hybrid (68,8 TPAI, +35,6 vs Unsloth 0,6B, bat Unsloth 2B !) ; 62 tok/s sur S24U.',
      benchmarkBadgeEn: '68.8 TPAI · 62 t/s (S24U)',
      benchmarkBadgeFr: '68,8 TPAI · 62 t/s (S24U)',
      downloadUrl:
          'https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3-0.6B-Tarkh-Ultra-Hybrid-Soup-Q4_K_M.gguf',
      matchTokens: [
        'qwen3 0 6b tarkh',
        'qwen3 0 6b',
        'qwen3 5 0 8b tarkh',
        'qwen3 5 0 8b',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Fastest 4 GB',
      rankBadgeFr: 'Plus rapide 4 Go',
      isUnpruned: true,
    ),
    CatalogModel(
      id: 'tarkh_slides_0_8b',
      name: 'Tarkh-Slides-0.8B (PPTX)',
      provider: 'Tarkh Lab · Qwen3.5',
      architecture: ModelArchitecture.hybrid,
      paramsLabel: '0.8B',
      quantLabel: 'Q4_0',
      sizeGb: 0.50,
      minRamGb: 4,
      recommendedTier: RamTier.ram6,
      capabilities: {ModelCapability.fast, ModelCapability.french},
      summaryEn:
          'Offline enterprise PowerPoint specialist (89.2/100 Eval-20, 98.5 FR); 47.9 tok/s & 0.67 GiB RAM on S24 Ultra.',
      summaryFr:
          'Spécialiste PowerPoint hors-ligne (89,2/100 Eval-20, 98,5 FR) ; 47,9 tok/s et 0,67 Go RAM sur S24 Ultra.',
      benchmarkBadgeEn: '89.2 PPTX · 48 t/s (S24U)',
      benchmarkBadgeFr: '89,2 PPTX · 48 t/s (S24U)',
      downloadUrl:
          'https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Tarkh-Slides-0.8B-v1-Q4_0.gguf',
      matchTokens: ['tarkh slides 0 8b', 'tarkh slides 2b', 'tarkh slides'],
      tarkhNative: true,
      rankBadgeEn: 'Best Offline PPTX',
      rankBadgeFr: 'Top PPTX hors-ligne',
      isUnpruned: true,
    ),
    CatalogModel(
      id: 'lfm2_5_1_2b',
      name: 'LFM2.5-1.2B · Tarkh Distill',
      provider: 'Liquid AI · Tarkh',
      architecture: ModelArchitecture.hybrid,
      paramsLabel: '1.2B',
      quantLabel: 'Q4_0',
      sizeGb: 0.70,
      minRamGb: 4,
      recommendedTier: RamTier.ram6,
      capabilities: {ModelCapability.fast, ModelCapability.browserUse},
      summaryEn:
          'Tarkh-distilled Hybrid Conv+Attn (70.4 TPAI, +27.4 vs Stock); 37.4 tok/s & 0.73 GiB RAM on S24 Ultra.',
      summaryFr:
          'Hybride Conv+Attn distillé Tarkh (70,4 TPAI, +27,4 vs Stock) ; 37,4 tok/s et 0,73 Go RAM sur S24 Ultra.',
      benchmarkBadgeEn: '70.4 TPAI · 37 t/s (S24U)',
      benchmarkBadgeFr: '70,4 TPAI · 37 t/s (S24U)',
      downloadUrl:
          'https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/LFM2.5-1.2B-Tarkh-DistillV4-Q4_0.gguf',
      matchTokens: ['lfm2 5 1 2b tarkh', 'lfm2 5 1 2b', 'lfm3 1 7b'],
      tarkhNative: true,
      isUnpruned: true,
    ),
    CatalogModel(
      id: 'gemma_3_1b_tarkh',
      name: 'Gemma-3-1B · Tarkh DistillV5',
      provider: 'Google · Tarkh',
      architecture: ModelArchitecture.dense,
      paramsLabel: '1B',
      quantLabel: 'Q4_K_M',
      sizeGb: 0.81,
      minRamGb: 4,
      recommendedTier: RamTier.ram6,
      capabilities: {ModelCapability.fast, ModelCapability.french},
      summaryEn:
          'Distilled Google Gemma-3 1B (50.8 TPAI, +21.6 vs Unsloth Q4_K_M); ultra-lightweight 4 GB phone companion.',
      summaryFr:
          'Google Gemma-3 1B distillé Tarkh (50,8 TPAI, +21,6 vs Unsloth Q4_K_M) ; ultra-léger dès 4 Go RAM.',
      benchmarkBadgeEn: '50.8 TPAI · +21.6 vs Unsloth',
      benchmarkBadgeFr: '50,8 TPAI · +21,6 vs Unsloth',
      downloadUrl:
          'https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Gemma-3-1B-Tarkh-DistillV5-Soup75-Q4_K_M.gguf',
      matchTokens: ['gemma 3 1b tarkh', 'gemma 3 1b'],
      tarkhNative: true,
      isUnpruned: true,
    ),
    CatalogModel(
      id: 'llama_3_2_1b_tarkh',
      name: 'Llama-3.2-1B · Tarkh DistillV5',
      provider: 'Meta · Tarkh',
      architecture: ModelArchitecture.dense,
      paramsLabel: '1B',
      quantLabel: 'Q4_K_M',
      sizeGb: 0.81,
      minRamGb: 4,
      recommendedTier: RamTier.ram6,
      capabilities: {ModelCapability.fast, ModelCapability.browserUse, ModelCapability.coding},
      summaryEn:
          'Distilled Meta Llama-3.2 1B (56.2 TPAI, +29.6 vs Unsloth Q4_K_M); 85% BFCL (100% schema) & 60% HumanEval.',
      summaryFr:
          'Meta Llama-3.2 1B distillé Tarkh (56,2 TPAI, +29,6 vs Unsloth) ; 85 % BFCL (schéma 100 %) et 60 % HumanEval.',
      benchmarkBadgeEn: '56.2 TPAI · +29.6 vs Unsloth',
      benchmarkBadgeFr: '56,2 TPAI · +29,6 vs Unsloth',
      downloadUrl:
          'https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Llama-3.2-1B-Tarkh-DistillV5-Soup75-Q4_K_M.gguf',
      matchTokens: ['llama 3 2 1b tarkh', 'llama 3 2 1b'],
      tarkhNative: true,
      isUnpruned: true,
    ),
    CatalogModel(
      id: 'qwen3_1_7b_rco_09g',
      name: 'Qwen3-1.7B · Tarkh RCO-0.9G',
      provider: 'Alibaba Qwen · Tarkh',
      architecture: ModelArchitecture.dense,
      paramsLabel: '1.7B',
      quantLabel: 'RCO-IQ3',
      sizeGb: 0.84,
      minRamGb: 4,
      recommendedTier: RamTier.ram6,
      capabilities: {ModelCapability.fast, ModelCapability.browserUse, ModelCapability.coding},
      summaryEn:
          'Sub-900 MB Ultra-Hybrid RCO champion (74.5 TPAI, +30.4 vs Unsloth 1.7B IQ3, +40.6 vs 2B IQ3; PPL 11.65).',
      summaryFr:
          'Champion Ultra-Hybrid RCO sous 900 Mo (74,5 TPAI, +30,4 vs Unsloth 1,7B IQ3, PPL 11,65).',
      benchmarkBadgeEn: '74.5 TPAI · 841 MB',
      benchmarkBadgeFr: '74,5 TPAI · 841 Mo',
      downloadUrl:
          'https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3-1.7B-Tarkh-Ultra-Hybrid-Soup-RCO-Mobile-0.9GB.gguf',
      matchTokens: ['qwen3 1 7b tarkh ultra hybrid soup rco', '1 7b rco'],
      tarkhNative: true,
      rankBadgeEn: 'Best 4 GB · <1 GB',
      rankBadgeFr: 'Top 4 Go · <1 Go',
      isUnpruned: true,
    ),
    CatalogModel(
      id: 'qwen3_5_2b',
      name: 'Qwen3-1.7B · Tarkh Ultra-Hybrid',
      provider: 'Alibaba Qwen · Tarkh',
      architecture: ModelArchitecture.dense,
      paramsLabel: '1.7B',
      quantLabel: 'Q4_0',
      sizeGb: 1.05,
      minRamGb: 6,
      recommendedTier: RamTier.ram6,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'First sub-1.7B model over 80 TPAI (80.2 TPAI, +20.1 vs Unsloth 1.7B Q4_K_M, PPL 11.72); 22.4 tok/s on S24U.',
      summaryFr:
          'Premier <=1,7B au-dessus de 80 TPAI (80,2 TPAI, +20,1 vs Unsloth, PPL 11,72) ; 22,4 tok/s sur S24U.',
      benchmarkBadgeEn: '80.2 TPAI · 22 t/s (S24U)',
      benchmarkBadgeFr: '80,2 TPAI · 22 t/s (S24U)',
      downloadUrl:
          'https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3-1.7B-Tarkh-Ultra-Hybrid-Soup-Q4_0.gguf',
      matchTokens: [
        'qwen3 1 7b tarkh ultra hybrid+!rco',
        'qwen3 1 7b tarkh+!rco',
        'qwen3 1 7b+!rco',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Best 6 GB · 80+ TPAI',
      rankBadgeFr: 'Top 6 Go · 80+ TPAI',
      isUnpruned: true,
    ),
    CatalogModel(
      id: 'qwen3_5_2b_omega',
      name: 'Qwen3.5-2B · Tarkh Omega',
      provider: 'Alibaba Qwen · Tarkh',
      architecture: ModelArchitecture.hybrid,
      paramsLabel: '2B',
      quantLabel: 'Q4_K_M',
      sizeGb: 1.29,
      minRamGb: 6,
      recommendedTier: RamTier.ram6,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'DeltaNet Hybrid Omega-Soup (76.3 TPAI, +7.9 vs Unsloth 2B Q4_K_M, PPL 10.81) with 100% Live Browser (8/8).',
      summaryFr:
          'Hybride DeltaNet Omega-Soup (76,3 TPAI, +7,9 vs Unsloth 2B, PPL 10,81) avec 100 % Browser (8/8).',
      benchmarkBadgeEn: '76.3 TPAI · 100% Browser',
      benchmarkBadgeFr: '76,3 TPAI · 100 % Browser',
      downloadUrl:
          'https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3.5-2B-Tarkh-Omega-Hybrid-Soup-Q4_K_M.gguf',
      matchTokens: ['qwen3 5 2b tarkh omega', 'qwen3 5 2b tarkh', 'qwen3 5 2b'],
      tarkhNative: true,
      isUnpruned: true,
    ),
    CatalogModel(
      id: 'smollm3_3b_tarkh',
      name: 'SmolLM3-3B · Tarkh DistillV5',
      provider: 'HuggingFaceTB · Tarkh',
      architecture: ModelArchitecture.dense,
      paramsLabel: '3B',
      quantLabel: 'Q4_0',
      sizeGb: 1.81,
      minRamGb: 6,
      recommendedTier: RamTier.ram6,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'Open-weights NoPE 3B distilled by Tarkh (79.8 TPAI, +11.6 vs Unsloth Q4_K_M, +30.8 vs Stock) for 6 GB phones.',
      summaryFr:
          'NoPE 3B distillé par Tarkh (79,8 TPAI, +11,6 vs Unsloth Q4_K_M, +30,8 vs Stock) idéal dès 6 Go RAM.',
      benchmarkBadgeEn: '79.8 TPAI · +11.6 vs Unsloth',
      benchmarkBadgeFr: '79,8 TPAI · +11,6 vs Unsloth',
      downloadUrl:
          'https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/SmolLM3-3B-Tarkh-DistillV5-Q4_0.gguf',
      matchTokens: ['smollm3 3b tarkh', 'smollm3 3b'],
      tarkhNative: true,
      isUnpruned: true,
    ),
    CatalogModel(
      id: 'llama_3_2_3b_tarkh',
      name: 'Llama-3.2-3B · Tarkh DistillV5',
      provider: 'Meta · Tarkh',
      architecture: ModelArchitecture.dense,
      paramsLabel: '3B',
      quantLabel: 'Q4_K_M',
      sizeGb: 2.02,
      minRamGb: 6,
      recommendedTier: RamTier.ram6,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'Distilled Meta Llama-3.2 3B (79.1 TPAI, +26.2 vs Unsloth Q4_K_M, PPL 10.35); 90% BFCL, 75% Browser, 83.3% HE.',
      summaryFr:
          'Meta Llama-3.2 3B distillé Tarkh (79,1 TPAI, +26,2 vs Unsloth, PPL 10,35) ; 90 % BFCL, 75 % Browser, 83,3 % HE.',
      benchmarkBadgeEn: '79.1 TPAI · +26.2 vs Unsloth',
      benchmarkBadgeFr: '79,1 TPAI · +26,2 vs Unsloth',
      downloadUrl:
          'https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Llama-3.2-3B-Tarkh-DistillV5-Q4_K_M.gguf',
      matchTokens: ['llama 3 2 3b tarkh', 'llama 3 2 3b'],
      tarkhNative: true,
      isUnpruned: true,
    ),
    CatalogModel(
      id: 'granite_4_micro',
      name: 'Granite-4.0-Micro · Tarkh DistillV5',
      provider: 'IBM · Tarkh',
      architecture: ModelArchitecture.dense,
      paramsLabel: '3B',
      quantLabel: 'Q4_K_M',
      sizeGb: 2.10,
      minRamGb: 6,
      recommendedTier: RamTier.ram6,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.browserUse,
        ModelCapability.coding,
      },
      summaryEn:
          'Distilled IBM Granite-4.0-Micro (87.0 TPAI, +21.4 vs Unsloth, PPL 9.56); 100% BFCL & 87.5% Browser.',
      summaryFr:
          'IBM Granite-4.0-Micro distillé Tarkh (87,0 TPAI, +21,4 vs Unsloth, PPL 9,56) ; 100 % BFCL et 87,5 % Browser.',
      benchmarkBadgeEn: '87.0 TPAI · +21.4 vs Unsloth',
      benchmarkBadgeFr: '87,0 TPAI · +21,4 vs Unsloth',
      downloadUrl:
          'https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Granite-4.0-Micro-Tarkh-DistillV5-Soup75-Q4_K_M.gguf',
      matchTokens: ['granite 4+micro', 'granite 4 0 micro'],
      tarkhNative: true,
      isUnpruned: true,
    ),
    CatalogModel(
      id: 'ministral_3_3b',
      name: 'Ministral-3-3B · Tarkh DistillV5',
      provider: 'Mistral AI · Tarkh',
      architecture: ModelArchitecture.dense,
      paramsLabel: '3B',
      quantLabel: 'Q4_K_M',
      sizeGb: 2.15,
      minRamGb: 6,
      recommendedTier: RamTier.ram6,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'Top 3B French & agentic champion (94.0 TPAI, +11.8 vs Unsloth, PPL 8.07); 100% BFCL, 100% Browser, 90% HE.',
      summaryFr:
          'Champion 3B français & agents (94,0 TPAI, +11,8 vs Unsloth, PPL 8,07) ; 100 % BFCL, 100 % Browser, 90 % HE.',
      benchmarkBadgeEn: '94.0 TPAI · PPL 8.07',
      benchmarkBadgeFr: '94,0 TPAI · PPL 8,07',
      downloadUrl:
          'https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Ministral-3-3B-Tarkh-DistillV5-Soup75-Q4_K_M.gguf',
      matchTokens: ['ministral 3 3b', 'ministral 3b'],
      tarkhNative: true,
      rankBadgeEn: 'Best 6 GB French',
      rankBadgeFr: 'Top 6 Go Français',
      isUnpruned: true,
    ),

    // ── 8 GB RAM (2.3 – 4.7 GB GGUF) ────────────────────────────────────────
    CatalogModel(
      id: 'nanbeige_4_3_3b',
      name: 'Nanbeige4.3-3B · Tarkh Boost',
      provider: 'Nanbeige · Tarkh Engine',
      architecture: ModelArchitecture.hybrid,
      paramsLabel: '3B (2×22L Looped)',
      quantLabel: 'GSQ-Q4_0',
      sizeGb: 2.46,
      minRamGb: 6,
      recommendedTier: RamTier.ram8,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.coding,
      },
      summaryEn:
          '0% pruned Looped 44L flagship (80.4% 5-bench macro, +9.8 vs Base, 100% Tool-Call) — 19.9 tok/s S24 Ultra, 6.6 tok/s Pi 5.',
      summaryFr:
          'Modèle 44L bouclé non-pruné (80,4 % macro, +9,8 vs Base, 100 % Tool-Call) — 19,9 tok/s S24 Ultra, 6,6 tok/s Pi 5.',
      benchmarkBadgeEn: '80.4% Macro · 19.9 tok/s',
      benchmarkBadgeFr: '80,4 % Macro · 19,9 tok/s',
      downloadUrl:
          'https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf',
      matchTokens: [
        'nanbeige4 3 3b+!tarkh',
        'nanbeige 4 3+!tarkh',
        'nanbeige+!tarkh',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Best 6–8 GB · 0% pruned',
      rankBadgeFr: 'Top 6–8 Go · 0 % pruné',
      isUnpruned: true,
      companions: [
        BundleCompanionFile(
          fileName: 'nanbeige43-dflash2-q4.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/nanbeige43-dflash2-q4.pack',
          sizeGb: 0.47,
          kind: 'drafter',
          labelEn: 'DFlash2 Drafter',
          labelFr: 'Drafter DFlash2',
        ),
      ],
    ),
    CatalogModel(
      id: 'qwen3_4b_tarkh_apex',
      name: 'Qwen3-4B · Tarkh Apex RCO',
      provider: 'Alibaba Qwen · Tarkh',
      architecture: ModelArchitecture.dense,
      paramsLabel: '4B',
      quantLabel: 'RCO-Q4_0',
      sizeGb: 2.30,
      minRamGb: 6,
      recommendedTier: RamTier.ram8,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          '35B-class intelligence in 2.30 GB (95.5 TPAI, +13.4 vs Unsloth Q4_K_M); 100% BFCL & Browser, 2.75 GiB RAM.',
      summaryFr:
          'Intelligence de 35B dans 2,30 Go (95,5 TPAI, +13,4 vs Unsloth Q4_K_M) ; 100 % BFCL & Browser, 2,75 Go RAM.',
      benchmarkBadgeEn: '95.5 TPAI · +13.4 vs Unsloth',
      benchmarkBadgeFr: '95,5 TPAI · +13,4 vs Unsloth',
      downloadUrl:
          'https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3-4B-Tarkh-Apex-Soup-RCO-Mobile-Q4_0.gguf',
      matchTokens: ['qwen3 4b tarkh apex', 'qwen3 4b tarkh', 'qwen3 4b'],
      tarkhNative: true,
      rankBadgeEn: 'Best 8 GB Agent',
      rankBadgeFr: 'Top Agent 8 Go',
      isUnpruned: true,
    ),
    CatalogModel(
      id: 'qwen3_5_4b',
      name: 'Qwen3.5-4B · Tarkh QAT-V5',
      provider: 'Alibaba Qwen · Tarkh',
      architecture: ModelArchitecture.hybrid,
      paramsLabel: '4B',
      quantLabel: 'Q4_0 QAT',
      sizeGb: 2.55,
      minRamGb: 8,
      recommendedTier: RamTier.ram8,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.browserUse,
        ModelCapability.multimodal,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'STE QAT DeltaNet champion (94.8 TPAI, +7.7 vs Unsloth, WT2 PPL 8.40); 100% BFCL/Browser, 2.78 GiB RAM.',
      summaryFr:
          'Champion DeltaNet QAT (94,8 TPAI, +7,7 vs Unsloth, PPL 8,40) ; 100 % BFCL/Browser, 2,78 Go RAM.',
      benchmarkBadgeEn: '94.8 TPAI · PPL 8.40',
      benchmarkBadgeFr: '94,8 TPAI · PPL 8,40',
      downloadUrl:
          'https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3.5-4B-Tarkh-QAT-DistillV5-Soup80-Q4_0.gguf',
      matchTokens: ['qwen3 5 4b tarkh', 'qwen3 5 4b'],
      tarkhNative: true,
      rankBadgeEn: 'Best 8 GB Vision',
      rankBadgeFr: 'Top Vision 8 Go',
      isUnpruned: true,
    ),
    CatalogModel(
      id: 'phi_4_mini_tarkh',
      name: 'Phi-4-mini · Tarkh DistillV5',
      provider: 'Microsoft · Tarkh',
      architecture: ModelArchitecture.dense,
      paramsLabel: '3.8B',
      quantLabel: 'Q4_K_M',
      sizeGb: 2.49,
      minRamGb: 8,
      recommendedTier: RamTier.ram8,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.browserUse,
        ModelCapability.coding,
      },
      summaryEn:
          'Distilled Microsoft Phi-4-mini (87.0 TPAI, +6.2 vs Unsloth Q4_K_M); 95% BFCL, 90% HumanEval & 88% GSM8K.',
      summaryFr:
          'Microsoft Phi-4-mini distillé Tarkh (87,0 TPAI, +6,2 vs Unsloth) ; 95 % BFCL, 90 % HumanEval et 88 % GSM8K.',
      benchmarkBadgeEn: '87.0 TPAI · 90% HE',
      benchmarkBadgeFr: '87,0 TPAI · 90 % HE',
      downloadUrl:
          'https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Phi-4-mini-Tarkh-DistillV5-Soup75-Q4_K_M.gguf',
      matchTokens: ['phi 4 mini tarkh', 'phi 4 mini', 'phi4 mini'],
      tarkhNative: true,
      isUnpruned: true,
    ),
    CatalogModel(
      id: 'gemma_3_4b_tarkh',
      name: 'Gemma-3-4B · Tarkh DistillV5',
      provider: 'Google · Tarkh',
      architecture: ModelArchitecture.dense,
      paramsLabel: '4B',
      quantLabel: 'Q4_K_M',
      sizeGb: 2.49,
      minRamGb: 8,
      recommendedTier: RamTier.ram8,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.multimodal,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'Distilled Google Gemma-3 4B (77.6 TPAI, +7.8 vs Unsloth) cutting WikiText-2 PPL from 17.30 down to 9.96.',
      summaryFr:
          'Google Gemma-3 4B distillé Tarkh (77,6 TPAI, +7,8 vs Unsloth) avec PPL WikiText-2 réduite de 17,30 à 9,96.',
      benchmarkBadgeEn: '77.6 TPAI · PPL 9.96',
      benchmarkBadgeFr: '77,6 TPAI · PPL 9,96',
      downloadUrl:
          'https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Gemma-3-4B-Tarkh-DistillV5-Soup75-Q4_K_M.gguf',
      matchTokens: ['gemma 3 4b tarkh', 'gemma 3 4b'],
      tarkhNative: true,
      isUnpruned: true,
    ),
    CatalogModel(
      id: 'gemma_4_e2b',
      name: 'Gemma 4 E2B',
      provider: 'Google',
      architecture: ModelArchitecture.dense,
      paramsLabel: '2B act. / 5B',
      quantLabel: 'Q4_K_M',
      sizeGb: 2.8,
      minRamGb: 8,
      recommendedTier: RamTier.ram8,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.multimodal,
        ModelCapability.browserUse,
        ModelCapability.french,
      },
      summaryEn:
          'Native text + image + audio edge model with per-layer embeddings & built-in tool calling.',
      summaryFr:
          'Multimodal natif (texte + image + audio) avec PLE, tool calling natif et très bon français.',
      downloadUrl:
          'https://huggingface.co/models?search=gemma-4-E2B+GGUF&sort=downloads',
      matchTokens: ['gemma 4 e2b', 'gemma4 e2b'],
    ),
    CatalogModel(
      id: 'granite_4_h_tiny',
      name: 'Granite-4.0-H-Tiny',
      provider: 'IBM',
      architecture: ModelArchitecture.moe,
      paramsLabel: '1B act. / 7B',
      quantLabel: 'Q4_K_M',
      sizeGb: 4.3,
      minRamGb: 8,
      recommendedTier: RamTier.ram8,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.browserUse,
        ModelCapability.coding,
      },
      summaryEn:
          'Hybrid Mamba-2 MoE: 1B-class speed with 7B reasoning & strong function calling.',
      summaryFr:
          'MoE hybride Mamba-2 : vitesse d’un 1B avec cerveau 7B, idéal agents outils & RAG.',
      downloadUrl:
          'https://huggingface.co/models?search=granite-4.0-h-tiny+GGUF&sort=downloads',
      matchTokens: ['granite 4+tiny', 'granite 4 0 h tiny'],
    ),
    CatalogModel(
      id: 'lfm2_5_8b_a1b',
      name: 'LFM2.5-8B-A1B',
      provider: 'Liquid AI',
      architecture: ModelArchitecture.moe,
      paramsLabel: '1B act. / 8B',
      quantLabel: 'Q4_K_M',
      sizeGb: 4.7,
      minRamGb: 8,
      recommendedTier: RamTier.ram8,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.browserUse,
      },
      summaryEn:
          'Ultra-sparse mobile MoE (1B active per token) for blazing generation speeds on 8–12 GB RAM.',
      summaryFr:
          'MoE mobile ultra-sparse (1B actif par token) pour un débit maximal sur 8–12 Go RAM.',
      downloadUrl:
          'https://huggingface.co/models?search=LFM2.5-8B-A1B+GGUF&sort=downloads',
      matchTokens: ['lfm2 5 8b', 'lfm2+a1b'],
    ),

    // ── 12 GB RAM (4.5 – 7.5 GB GGUF) ───────────────────────────────────────
    CatalogModel(
      id: 'qwen3_8b_tarkh',
      name: 'Qwen3-8B · Tarkh DistillV5',
      provider: 'Alibaba Qwen · Tarkh',
      architecture: ModelArchitecture.dense,
      paramsLabel: '8B',
      quantLabel: 'Q4_K_M',
      sizeGb: 5.03,
      minRamGb: 12,
      recommendedTier: RamTier.ram12,
      capabilities: {
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'Flagship dense 8B distilled by Tarkh (93.2 TPAI, WT2 PPL 7.84 vs 9.78 Unsloth); 100% BFCL, 93.3% HE, 92% GSM8K.',
      summaryFr:
          'Flagship dense 8B distillé Tarkh (93,2 TPAI, PPL 7,84 vs 9,78 Unsloth) ; 100 % BFCL, 93,3 % HE, 92 % GSM8K.',
      benchmarkBadgeEn: '93.2 TPAI · PPL 7.84',
      benchmarkBadgeFr: '93,2 TPAI · PPL 7,84',
      downloadUrl:
          'https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF/resolve/main/Qwen3-8B-Tarkh-DistillV5-Soup50-Q4_K_M.gguf',
      matchTokens: ['qwen3 8b tarkh', 'qwen3 8b'],
      tarkhNative: true,
      rankBadgeEn: 'Best 12 GB Dense',
      rankBadgeFr: 'Top Dense 12 Go',
      isUnpruned: true,
    ),
    CatalogModel(
      id: 'gemma_4_e4b',
      name: 'Gemma 4 E4B',
      provider: 'Google',
      architecture: ModelArchitecture.dense,
      paramsLabel: '4B act. / 7B',
      quantLabel: 'Q4_K_M',
      sizeGb: 4.8,
      minRamGb: 12,
      recommendedTier: RamTier.ram12,
      capabilities: {
        ModelCapability.multimodal,
        ModelCapability.browserUse,
        ModelCapability.french,
      },
      summaryEn:
          'Flagship mobile multimodal (text + vision + audio) with natural French writing & tools.',
      summaryFr:
          'Top multimodal 12 Go (texte + vision + audio), tool calling fiable et français naturel.',
      downloadUrl:
          'https://huggingface.co/models?search=gemma-4-E4B+GGUF&sort=downloads',
      matchTokens: ['gemma 4 e4b', 'gemma4 e4b'],
    ),
    CatalogModel(
      id: 'ministral_3_8b',
      name: 'Ministral 3 8B',
      provider: 'Mistral AI',
      architecture: ModelArchitecture.dense,
      paramsLabel: '8B',
      quantLabel: 'Q4_K_M',
      sizeGb: 5.0,
      minRamGb: 12,
      recommendedTier: RamTier.ram12,
      capabilities: {ModelCapability.french, ModelCapability.coding},
      summaryEn:
          'Premium French & English writing, editing, translation and long document synthesis.',
      summaryFr:
          'Profil FR Premium : rédaction, correction avancée, traduction fidèle et synthèse longue.',
      downloadUrl:
          'https://huggingface.co/models?search=Ministral-3-8B+GGUF&sort=downloads',
      matchTokens: ['ministral 3 8b', 'ministral 8b'],
    ),
    CatalogModel(
      id: 'qwen3_5_9b',
      name: 'Qwen3.5-9B',
      provider: 'Alibaba Qwen',
      architecture: ModelArchitecture.hybrid,
      paramsLabel: '9B',
      quantLabel: 'Q4_K_M',
      sizeGb: 5.7,
      minRamGb: 12,
      recommendedTier: RamTier.ram12,
      capabilities: {
        ModelCapability.multimodal,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'Near-laptop reasoning, coding, multi-page web synthesis & vision on 12 GB flagships.',
      summaryFr:
          'Top dense 12 Go : niveau laptop en code, raisonnement, vision et synthèse web multi-pages.',
      downloadUrl:
          'https://huggingface.co/models?search=Qwen3.5-9B+GGUF&sort=downloads',
      matchTokens: ['qwen3 5 9b'],
    ),

    // ── 16–24 GB RAM (8.5 – 15.0 GB GGUF) ───────────────────────────────────
    CatalogModel(
      id: 'ministral_3_14b',
      name: 'Ministral 3 14B',
      provider: 'Mistral AI',
      architecture: ModelArchitecture.dense,
      paramsLabel: '14B',
      quantLabel: 'Q4_K_M',
      sizeGb: 8.7,
      minRamGb: 16,
      recommendedTier: RamTier.ram24,
      capabilities: {ModelCapability.french, ModelCapability.coding},
      summaryEn:
          'High-precision dense 14B in full Q4_K_M, comfortable on 16–24 GB devices & tablets.',
      summaryFr:
          'Dense 14B haute précision en vrai Q4_K_M, très confortable dès 16 Go RAM et tablettes.',
      downloadUrl:
          'https://huggingface.co/models?search=Ministral-3-14B+GGUF&sort=downloads',
      matchTokens: ['ministral 3 14b', 'ministral 14b'],
    ),
    CatalogModel(
      id: 'gemma_4_26b_a4b',
      name: 'Gemma 4 26B-A4B',
      provider: 'Google',
      architecture: ModelArchitecture.moe,
      paramsLabel: '4B act. / 26B',
      quantLabel: 'Q4_K_M',
      sizeGb: 13.8,
      minRamGb: 16,
      recommendedTier: RamTier.ram24,
      capabilities: {
        ModelCapability.moe,
        ModelCapability.multimodal,
        ModelCapability.browserUse,
        ModelCapability.french,
      },
      summaryEn:
          'Zero-compromise Q4 MoE for 24 GB phones: 4B active speed with 26B vision & tool depth.',
      summaryFr:
          'Top 24 Go « zéro compromis Q4 » : vitesse 4B actifs avec la profondeur d’un 26B multimodal.',
      downloadUrl:
          'https://huggingface.co/models?search=gemma-4-26B-A4B+GGUF&sort=downloads',
      matchTokens: ['gemma 4 26b', 'gemma4 26b'],
    ),
    CatalogModel(
      id: 'qwen3_5_35b_a3b',
      name: 'Qwen3.5-35B-A3B',
      provider: 'Alibaba Qwen',
      architecture: ModelArchitecture.moe,
      paramsLabel: '3B act. / 35B',
      quantLabel: 'IQ3 / Q4',
      sizeGb: 14.5,
      minRamGb: 20,
      recommendedTier: RamTier.ram24,
      capabilities: {
        ModelCapability.moe,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'Battle-tested 35B sparse MoE (3B active) for 24 GB phones and Continuity Host desktops.',
      summaryFr:
          'MoE 35B très mature en GGUF (3B actifs) pour téléphones 24 Go et postes Continuity Host.',
      downloadUrl:
          'https://huggingface.co/models?search=Qwen3.5-35B-A3B+GGUF&sort=downloads',
      matchTokens: ['qwen3 5 35b'],
    ),
  ];

  /// Returns the single best Tier-1 Tarkh v2.0 `.tarkh` flagship bundle for a
  /// phone with [nominalRamGb] (`6 / 8 / 12 / 16 GB`).
  static CatalogModel bestTarkhV2ForRam(double nominalRamGb) {
    final targetId = nominalRamGb >= 15.0
        ? 'qwen4_35b_tarkh_v2'
        : nominalRamGb >= 11.0
        ? 'inkling_2_mini_tarkh_v2'
        : nominalRamGb >= 7.5
        ? 'minicpm5_15b_tarkh_v2'
        : 'nanbeige_4_3_tarkh_v2';
    return all.firstWhere(
      (m) => m.id == targetId,
      orElse: () => all.first,
    );
  }

  /// Returns the single flagship recommendation for a phone with [nominalRamGb].
  static CatalogModel? bestForRam(double nominalRamGb) {
    final candidates = filter(
      deviceNominalRamGb: nominalRamGb,
      fitOnlyMyRam: true,
      spotlight: CatalogSpotlightFilter.recommended,
    );
    return candidates.firstOrNull ?? bestTarkhV2ForRam(nominalRamGb);
  }

  /// Filters and sorts catalog entries by tier (Tarkh Native -> Tarkh Sauce ->
  /// Classic GGUF), fit quality, installed status, companions, then size.
  static List<CatalogModel> filter({
    required double? deviceNominalRamGb,
    RamTier? selectedTier,
    bool fitOnlyMyRam = true,
    ModelCapability? capability,
    CatalogSpotlightFilter spotlight = CatalogSpotlightFilter.all,
    ModelTierFilter tierFilter = ModelTierFilter.all,
    Set<String> favoriteIds = const {},
    String query = '',
    List<LocalModel> installed = const [],
  }) {
    final effectiveRamGb = selectedTier != null
        ? selectedTier.nominalGb.toDouble()
        : (deviceNominalRamGb ?? 12.0);
    final q = query.trim().toLowerCase();

    final list = all.where((m) {
      if (tierFilter == ModelTierFilter.favorites) {
        final matchedLocal = m.matchInstalled(installed);
        final isFav =
            favoriteIds.contains(m.id) ||
            (matchedLocal != null && favoriteIds.contains(matchedLocal.id));
        if (!isFav) return false;
      } else if (!tierFilter.matchesTier(m.tier)) {
        return false;
      }
      if (selectedTier != null) {
        if (m.recommendedTier != selectedTier) return false;
      } else if (fitOnlyMyRam) {
        if (m.fitForNominalRam(effectiveRamGb) == ModelFit.tooLarge) {
          return false;
        }
      }
      if (capability != null && !m.capabilities.contains(capability)) {
        return false;
      }
      switch (spotlight) {
        case CatalogSpotlightFilter.recommended:
          if (m.fitForNominalRam(effectiveRamGb) != ModelFit.recommended) {
            return false;
          }
        case CatalogSpotlightFilter.abliterated:
          if (!m.isAbliterated) return false;
        case CatalogSpotlightFilter.withDrafter:
          if (!m.hasDrafter) return false;
        case CatalogSpotlightFilter.unpruned:
          if (!m.isUnpruned) return false;
        case CatalogSpotlightFilter.vision:
          if (!m.capabilities.contains(ModelCapability.multimodal) &&
              !m.hasVisionCompanion) {
            return false;
          }
        case CatalogSpotlightFilter.all:
          break;
      }
      if (q.isNotEmpty) {
        final hay =
            '${m.name} ${m.provider} ${m.paramsLabel} ${m.quantLabel} ${m.drafterBadgeLabel ?? ''} ${m.summaryEn} ${m.summaryFr} ${m.rankBadgeEn ?? ''} ${m.rankBadgeFr ?? ''}'
                .toLowerCase();
        if (!hay.contains(q)) return false;
      }
      return true;
    }).toList();

    int fitRank(ModelFit f) => switch (f) {
      ModelFit.recommended => 0,
      ModelFit.comfortable => 1,
      ModelFit.tight => 2,
      ModelFit.tooLarge => 3,
    };

    list.sort((a, b) {
      final ta = a.tier.sortOrder;
      final tb = b.tier.sortOrder;
      if (ta != tb) return ta.compareTo(tb);
      final fa = fitRank(a.fitForNominalRam(effectiveRamGb));
      final fb = fitRank(b.fitForNominalRam(effectiveRamGb));
      if (fa != fb) return fa.compareTo(fb);
      final ia = a.matchInstalled(installed) != null ? 0 : 1;
      final ib = b.matchInstalled(installed) != null ? 0 : 1;
      if (ia != ib) return ia.compareTo(ib);
      if (a.tarkhNative != b.tarkhNative) return a.tarkhNative ? -1 : 1;
      if (a.companions.isNotEmpty != b.companions.isNotEmpty) {
        return a.companions.isNotEmpty ? -1 : 1;
      }
      return a.sizeGb.compareTo(b.sizeGb);
    });
    return list;
  }

  /// Finds the catalog bundle entry matching an installed [local] model,
  /// including dynamic catalog updates. Falls back to the flagship Qwen4 v2.1
  /// `.tarkh` entry for manually side-loaded `Qwen4-*.tarkh` files so missing
  /// required companions (`qwen4_ple.tarkh`) can always be repaired in 1 tap.
  static CatalogModel? matchCatalogForLocal(LocalModel local) {
    if (local.isProjector || local.isCompanion) return null;
    for (final entry in all) {
      if (entry.matchInstalled([local]) != null) return entry;
    }
    final low = '${local.displayName} ${local.fileName}'.toLowerCase();
    if (local.isTarkhNativeFormat &&
        (low.contains('qwen4') || low.contains('qwen-4') || low.contains('qwen_4'))) {
      for (final entry in all) {
        if (entry.id == 'qwen4_35b_tarkh_v2_m') return entry;
      }
      for (final entry in all) {
        if (entry.tarkhNative && entry.id.startsWith('qwen4_')) return entry;
      }
    }
    return null;
  }
}
