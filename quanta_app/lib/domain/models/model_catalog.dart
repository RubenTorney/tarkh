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
  });

  final String fileName;
  final String downloadUrl;
  final double sizeGb;

  /// One of `'drafter'`, `'vision'`, or `'predictor'`.
  final String kind;
  final String labelEn;
  final String labelFr;

  int get estimatedBytes => (sizeGb * 1073741824.0).round();

  String label(AppLanguage lang) => lang.text(labelEn, labelFr);

  String sizeLabelFor(AppLanguage lang) {
    if (sizeGb < 1.0) {
      final mb = (sizeGb * 1000).round();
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
  });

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

  static const List<CatalogModel> all = [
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
          'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-v2/resolve/main/Qwen4-35B-A3B-Tarkh-v2.tarkh',
      matchTokens: [
        'qwen4+tarkh v2+!v2 l+!v2 xl+!v2 1 l+!v2 1 xl',
        'qwen4 35b a3b tarkh v2+!v2 l+!v2 xl+!v2 1 l+!v2 1 xl',
        'qwen4+tarkh v1',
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
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-v2/resolve/main/qwen4_ple.tarkh',
          sizeGb: 5.07,
          kind: 'ple',
          labelEn: 'PLE pread Table',
          labelFr: 'Table PLE pread',
        ),
        BundleCompanionFile(
          fileName: 'qwen4-35b-dflash2-tarkh-v2.1.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-v2/resolve/main/qwen4-35b-dflash2-tarkh-v2.1.pack',
          sizeGb: 0.14,
          kind: 'drafter',
          labelEn: 'DFLASH-2 v2.1 Drafter',
          labelFr: 'Drafter DFLASH-2 v2.1',
        ),
        qwen4VisionCompanion,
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
          'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-v2/resolve/main/Qwen4-35B-A3B-Tarkh-v2-L.tarkh',
      matchTokens: [
        'qwen4+tarkh v2 l',
        'qwen4+tarkh v2 1 l',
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
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-v2/resolve/main/qwen4_ple.tarkh',
          sizeGb: 5.07,
          kind: 'ple',
          labelEn: 'PLE pread Table',
          labelFr: 'Table PLE pread',
        ),
        BundleCompanionFile(
          fileName: 'qwen4-35b-dflash2-tarkh-v2.1.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-v2/resolve/main/qwen4-35b-dflash2-tarkh-v2.1.pack',
          sizeGb: 0.14,
          kind: 'drafter',
          labelEn: 'DFLASH-2 v2.1 Drafter',
          labelFr: 'Drafter DFLASH-2 v2.1',
        ),
        qwen4VisionCompanion,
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
          'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-v2/resolve/main/Qwen4-35B-A3B-Tarkh-v2-XL.tarkh',
      matchTokens: [
        'qwen4+tarkh v2 xl',
        'qwen4+tarkh v2 1 xl',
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
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-v2/resolve/main/qwen4_ple.tarkh',
          sizeGb: 5.07,
          kind: 'ple',
          labelEn: 'PLE pread Table',
          labelFr: 'Table PLE pread',
        ),
        BundleCompanionFile(
          fileName: 'qwen4-35b-dflash2-tarkh-v2.1.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-v2/resolve/main/qwen4-35b-dflash2-tarkh-v2.1.pack',
          sizeGb: 0.14,
          kind: 'drafter',
          labelEn: 'DFLASH-2 v2.1 Drafter',
          labelFr: 'Drafter DFLASH-2 v2.1',
        ),
        qwen4VisionCompanion,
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
          'https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-v2/resolve/main/Inkling-2-Mini-Tarkh-v2.tarkh',
      matchTokens: [
        'inkling 2 mini+tarkh v2',
        'inkling 2 mini tarkh v2',
        'inkling 2 mini+tarkh v1',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Top 12 GB Reasoning · 0% pruned',
      rankBadgeFr: 'Top 12 Go Raisonnement · 0 % pruné',
      isUnpruned: true,
      companions: [
        BundleCompanionFile(
          fileName: 'inkling2-mini-dflash2-tarkh-v2.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-v2/resolve/main/inkling2-mini-dflash2-tarkh-v2.pack',
          sizeGb: 0.21,
          kind: 'drafter',
          labelEn: 'DFLASH-2 16K QAT Drafter',
          labelFr: 'Drafter DFLASH-2 16K QAT',
        ),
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
          'https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-v2/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh',
      matchTokens: [
        'minicpm5+tarkh v2',
        'minicpm5 15b a2 5b tarkh v2',
        'minicpm5+tarkh v1',
      ],
      tarkhNative: true,
      rankBadgeEn: 'Best 8 GB MoE · 0% pruned',
      rankBadgeFr: 'Top MoE 8 Go · 0 % pruné',
      isUnpruned: true,
      companions: [
        BundleCompanionFile(
          fileName: 'minicpm5-15b-eagle3-tarkh-v2.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-v2/resolve/main/minicpm5-15b-eagle3-tarkh-v2.pack',
          sizeGb: 0.03,
          kind: 'drafter',
          labelEn: 'EAGLE-3 Tree Drafter',
          labelFr: 'Drafter EAGLE-3 Tree',
        ),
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
          'https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-v2/resolve/main/Nanbeige4.3-3B-Tarkh-v2.tarkh',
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
              'https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-v2/resolve/main/nanbeige43-3b-dflash2-tarkh-v2.pack',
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
      id: 'minicpm5_15b_a2_5b',
      name: 'MiniCPM5-15B-A2.5B',
      provider: 'OpenBMB · Tarkh',
      architecture: ModelArchitecture.moe,
      paramsLabel: '2.5B act. / 15B',
      quantLabel: 'Hybrid8L · PV',
      sizeGb: 5.74,
      minRamGb: 12,
      recommendedTier: RamTier.ram12,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.browserUse,
        ModelCapability.coding,
      },
      summaryEn:
          'Tarkh-tuned 15B MoE (160E unpruned) running at 2.5B speed (24.1 tok/s short · 15.7 tok/s @ 16K) with native ACE top-p & 2L prefetcher.',
      summaryFr:
          'MoE 15B non-pruné (160E) optimisé Tarkh : 24,1 tok/s court · 15,7 tok/s à 16K avec ACE top-p natif et préchargeur 2L.',
      benchmarkBadgeEn: '160E Unpruned · 24.1 t/s',
      benchmarkBadgeFr: '160E Non-pruné · 24,1 t/s',
      downloadUrl:
          'https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf',
      matchTokens: ['minicpm5+!tarkh', 'minicpm 5+!tarkh'],
      tarkhNative: true,
      rankBadgeEn: 'Best 12 GB · 0% pruned',
      rankBadgeFr: 'Top 12 Go · 0 % pruné',
      isUnpruned: true,
      companions: [
        BundleCompanionFile(
          fileName: 'MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors',
          downloadUrl:
              'https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors',
          sizeGb: 0.03,
          kind: 'predictor',
          labelEn: '2L Prefetcher',
          labelFr: 'Préchargeur 2L',
        ),
      ],
    ),
    CatalogModel(
      id: 'inkling_2_mini',
      name: 'Inkling-2-Mini (128E)',
      provider: 'Tarkh Flagship MoE',
      architecture: ModelArchitecture.moe,
      paramsLabel: '128E Unpruned',
      quantLabel: 'Prism-Max · K6',
      sizeGb: 7.26,
      minRamGb: 12,
      recommendedTier: RamTier.ram12,
      capabilities: {
        ModelCapability.fast,
        ModelCapability.moe,
        ModelCapability.browserUse,
        ModelCapability.coding,
      },
      summaryEn:
          '128E unpruned Tarkh flagship MoE with native looped-K adaptive schedule & PerBlock-PV tuning.',
      summaryFr:
          'Flagship MoE 128E non-pruné Tarkh avec schedule adaptatif looped-K et tuning PerBlock-PV.',
      benchmarkBadgeEn: '128E Unpruned · 89.6% Top-1',
      benchmarkBadgeFr: '128E Non-pruné · 89,6 % Top-1',
      downloadUrl:
          'https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf',
      matchTokens: ['inkling 2 mini+!tarkh', 'inkling2+!tarkh'],
      tarkhNative: true,
      rankBadgeEn: '128E · 0% pruned',
      rankBadgeFr: '128E · 0 % pruné',
      isUnpruned: true,
      companions: [
        BundleCompanionFile(
          fileName: 'inkling-selfspec-p1-q8.pack',
          downloadUrl:
              'https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q8.pack',
          sizeGb: 0.03,
          kind: 'drafter',
          labelEn: 'Self-Spec Drafter',
          labelFr: 'Drafter Self-Spec',
        ),
      ],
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
      id: 'qwen4_35b_a3b',
      name: 'Qwen4-35B-A3B · 256E-Unpruned',
      provider: 'Alibaba Qwen · Tarkh',
      architecture: ModelArchitecture.moe,
      paramsLabel: '3.8B act. / 35B',
      quantLabel: 'IQ4XS · SymQ2',
      sizeGb: 15.42,
      minRamGb: 16,
      recommendedTier: RamTier.ram24,
      capabilities: {
        ModelCapability.moe,
        ModelCapability.multimodal,
        ModelCapability.browserUse,
        ModelCapability.french,
        ModelCapability.coding,
      },
      summaryEn:
          'Frontier 0%-pruned 256E 35B MoE (5.90 GiB active RAM) with native quanta_core Vision (--mmproj), Dec-7 MTP drafting & SSD PLE offload.',
      summaryFr:
          'MoE 35B 256E non-pruné (5,90 Gio RAM active) avec Vision native quanta_core (--mmproj), drafter MTP Dec-7 et PLE SSD.',
      benchmarkBadgeEn: '8.9/10 Live · 17.8 t/s (S24U)',
      benchmarkBadgeFr: '8,9/10 Live · 17,8 t/s (S24U)',
      downloadUrl:
          'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf',
      matchTokens: ['qwen4+!tarkh', 'qwen 4+!tarkh', 'flash next+!tarkh'],
      tarkhNative: true,
      rankBadgeEn: 'Best 16–24 GB · 0% pruned',
      rankBadgeFr: 'Top 16–24 Go · 0 % pruné',
      isUnpruned: true,
      companions: [
        BundleCompanionFile(
          fileName: 'mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf',
          sizeGb: 0.46,
          kind: 'drafter',
          labelEn: 'MTP Drafter',
          labelFr: 'Drafter MTP',
        ),
        BundleCompanionFile(
          fileName: 'mmproj-Qwen4-35B-A3B-Q8_0.gguf',
          downloadUrl:
              'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf',
          sizeGb: 0.59,
          kind: 'vision',
          labelEn: 'Vision mmproj',
          labelFr: 'Vision mmproj',
        ),
      ],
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
}
