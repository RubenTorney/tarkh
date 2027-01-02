import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import '../../domain/models/app_language.dart';
import '../../domain/models/app_update_info.dart';
import '../../domain/models/chat_settings.dart';
import '../../domain/models/download_source.dart';

/// Deterministic anti-crash per-model KV RAM budget & ceiling calculator.
/// Mirrors `quanta_core/tarkh_telemetry.hpp` and `EngineProcess.kt` so UI and
/// native launcher enforce identical OOM/LMKD ceilings.
class KvRamBudget {
  const KvRamBudget({
    required this.maxSafeRamCtx,
    required this.kvBytesPerTok,
    required this.activeWeightsMib,
    required this.osReserveMib,
    required this.availKvMib,
    required this.totalRamMib,
    required this.modelMaxCtx,
    this.supportsUfsSpill = false,
  });

  final int maxSafeRamCtx;
  final int kvBytesPerTok;
  final double activeWeightsMib;
  final double osReserveMib;
  final double availKvMib;
  final int totalRamMib;
  final int modelMaxCtx;
  final bool supportsUfsSpill;

  /// Highest selectable context window (extends up to 256K via UFS KV spill
  /// + BinKV-Q4 on Qwen4 / MiniCPM5 without risking OOM/LMKD kills).
  int get maxAllowedCtx =>
      supportsUfsSpill ? math.max(maxSafeRamCtx, modelMaxCtx) : maxSafeRamCtx;

  bool usesUfsSpill(int ctx) =>
      supportsUfsSpill && (ctx > maxSafeRamCtx || ctx >= 65536);

  double kvMibForContext(int ctx) => (ctx * kvBytesPerTok) / (1024.0 * 1024.0);

  double estimatedSpillGibForContext(int ctx) {
    final spillToks = math.max(0, ctx - maxSafeRamCtx);
    return (spillToks * kvBytesPerTok) / (1024.0 * 1024.0 * 1024.0);
  }

  static KvRamBudget compute({
    required int deviceTotalRamMb,
    required String modelName,
    required int modelFileBytes,
    required KvCacheFormat kvCacheFormat,
    int ramReserveGib = -1,
    bool isAndroid = true,
    bool? isTarkhNative,
  }) {
    const kMib = 1024 * 1024;
    final totalMib = deviceTotalRamMb > 0 ? deviceTotalRamMb : 8192;
    final totalBytes = totalMib * kMib;
    final lower = modelName.toLowerCase();
    final isQwen4 =
        lower.contains('qwen4') ||
        lower.contains('qwen-4') ||
        lower.contains('qwen_4');
    final isMiniCpmO =
        lower.contains('minicpm-o') ||
        lower.contains('minicpm_o') ||
        lower.contains('minicpmo');
    final isNanbeige = lower.contains('nanbeige');
    final isMiniCpm5 =
        !isMiniCpmO &&
        (lower.contains('minicpm5') ||
            lower.contains('minicpm-5') ||
            lower.contains('minicpm_5'));
    final isInkling = lower.contains('inkling');
    final isTarkh = isTarkhNative ?? lower.contains('.tarkh');
    final useK8v4 = kvCacheFormat != KvCacheFormat.f16;

    int kvBytesPerTok;
    int workspaceBytes;
    int defaultWeightsBytes;
    int modelMaxCtx = 131072;
    var supportsUfsSpill = false;

    if (isQwen4 || isMiniCpmO) {
      // 10 full-attention layers (30 O(1) DeltaNet): 8320 B/tok K8V4 (5760 K4V4), 20480 B/tok FP16
      kvBytesPerTok = useK8v4 ? 8320 : 20480;
      workspaceBytes = 384 * kMib;
      defaultWeightsBytes = isMiniCpmO ? 9270 * kMib : 5500 * kMib;
      modelMaxCtx = 262144;
      supportsUfsSpill = true;
    } else if (isNanbeige) {
      // 44 logical full-attention layers: 73216 B/tok (71.5 KiB/tok) K8V4, 180224 FP16
      kvBytesPerTok = useK8v4 ? 73216 : 180224;
      workspaceBytes = 320 * kMib;
      defaultWeightsBytes = 2350 * kMib;
    } else if (isMiniCpm5) {
      // 28 full-attention layers, 2 KV heads, 128D
      kvBytesPerTok = useK8v4 ? 11648 : 28672;
      workspaceBytes = 320 * kMib;
      defaultWeightsBytes = 5200 * kMib;
      modelMaxCtx = 262144;
      supportsUfsSpill = true;
    } else if (isInkling) {
      // 8 global layers + 40 SWA(1024) fixed in workspace
      const swaFixed = 40 * 1024 * 8 * 4 * 68;
      kvBytesPerTok = 8 * 8 * 4 * 68;
      workspaceBytes = 256 * kMib + swaFixed;
      defaultWeightsBytes = 3200 * kMib;
    } else if (isTarkh) {
      kvBytesPerTok = lower.contains('0.6b') ? 114688 : 131072;
      workspaceBytes = 256 * kMib;
      defaultWeightsBytes = 512 * kMib;
      modelMaxCtx = 40960;
    } else {
      kvBytesPerTok = switch (kvCacheFormat) {
        KvCacheFormat.q4 => 24576,
        KvCacheFormat.q8 => 36864,
        KvCacheFormat.f16 => 65536,
      };
      workspaceBytes = 256 * kMib;
      defaultWeightsBytes = 2560 * kMib;
    }

    final rawModelBytes =
        modelFileBytes > 0 ? modelFileBytes : defaultWeightsBytes;
    final drafterOverheadBytes = isTarkh ? 256 * kMib : 0;
    // Monolithic GGUF Qwen4 (>6.5 GB) embeds the ~5.36 GiB lazy pread PLE table;
    // native .tarkh Qwen4 already splits PLE into external qwen4_ple.tarkh, so do
    // NOT subtract 5.4 GB or clamp down to GGUF's ramReserve (mirrors EngineProcess.kt).
    var activeWeightsBytes = (isQwen4 && isTarkh)
        ? (rawModelBytes < 14000000000
              ? rawModelBytes + drafterOverheadBytes
              : 10700000000)
        : (isQwen4 && rawModelBytes > 6500000000
              ? math.max(3000000000, rawModelBytes - 5400000000)
              : rawModelBytes + drafterOverheadBytes);
    if (!isTarkh) {
      if (ramReserveGib > 0) {
        activeWeightsBytes = math.min(
          activeWeightsBytes,
          ramReserveGib * 1024 * kMib,
        );
      } else if (ramReserveGib < 0 &&
          (isQwen4 || isMiniCpmO || isMiniCpm5) &&
          isAndroid) {
        // Adaptive zero-swap RAM reservation law mirroring EngineProcess.kt (6 GB to 24 GB)
        final safeMaxMib = totalMib < 7000
            ? math.max(1024, (totalMib * 52) ~/ 100)
            : totalMib < 10000
            ? math.max(2048, (totalMib * 64) ~/ 100)
            : totalMib < 15000
            ? math.max(4096, (totalMib * 74) ~/ 100)
            : math.max(8192, (totalMib * 80) ~/ 100);
        final safeAutoMib = totalMib < 7000
            ? ((totalMib * 64) ~/ 100 - 1500).clamp(1024, safeMaxMib)
            : totalMib < 15000
            ? ((totalMib * 72) ~/ 100 - 1400).clamp(1536, safeMaxMib)
            : ((totalMib * 78) ~/ 100 - 1600).clamp(4096, safeMaxMib);
        activeWeightsBytes = math.min(activeWeightsBytes, safeAutoMib * kMib);
      }
    }

    // Conservative OS / LMKD guard:
    //   Android: max(2.2 GiB, 25% of RAM)
    //   Desktop: max(1.5 GiB, 15% of RAM)
    final osReserveBytes = isAndroid
        ? math.max((22 * 1024 * kMib) ~/ 10, (totalBytes * 25) ~/ 100)
        : math.max(1536 * kMib, (totalBytes * 15) ~/ 100);

    const minKvBytes = 128 * kMib;
    final nonKv = osReserveBytes + activeWeightsBytes + workspaceBytes;
    final availKvBytes = totalBytes > nonKv + minKvBytes
        ? totalBytes - nonKv
        : minKvBytes;

    final rawTokens = availKvBytes ~/ math.max(1, kvBytesPerTok);
    final aligned = (rawTokens ~/ 1024) * 1024;
    final floorMin = math.min(2048, modelMaxCtx);
    final maxSafeRamCtx = aligned.clamp(floorMin, modelMaxCtx);

    return KvRamBudget(
      maxSafeRamCtx: maxSafeRamCtx,
      kvBytesPerTok: kvBytesPerTok,
      activeWeightsMib: activeWeightsBytes / kMib,
      osReserveMib: osReserveBytes / kMib,
      availKvMib: availKvBytes / kMib,
      totalRamMib: totalMib,
      modelMaxCtx: modelMaxCtx,
      supportsUfsSpill: supportsUfsSpill,
    );
  }
}

/// Unified 3-tier engine classification across local installed models & catalog.
enum ModelTier {
  tarkhNative,
  tarkhSauce,
  ggufStandard;

  int get sortOrder => switch (this) {
    ModelTier.tarkhNative => 0,
    ModelTier.tarkhSauce => 1,
    ModelTier.ggufStandard => 2,
  };

  bool get isTarkh => this != ModelTier.ggufStandard;

  String sectionHeader(AppLanguage lang) => switch (this) {
    ModelTier.tarkhNative => lang.text(
      '⚡ TARKH TURBO · NATIVE (.tarkh)',
      '⚡ TARKH TURBO · NATIF (.tarkh)',
    ),
    ModelTier.tarkhSauce => lang.text(
      '✦ TARKH SAUCE · OPTIMIZED',
      '✦ SAUCE TARKH · OPTIMISÉ',
    ),
    ModelTier.ggufStandard => lang.text(
      '◇ CLASSIC MODELS · GGUF',
      '◇ MODÈLES CLASSIQUES · GGUF',
    ),
  };

  String pillLabel(AppLanguage lang) => switch (this) {
    ModelTier.tarkhNative => lang.text('⚡ TARKH NATIVE', '⚡ TARKH NATIF'),
    ModelTier.tarkhSauce => lang.text('✦ TARKH SAUCE', '✦ SAUCE TARKH'),
    ModelTier.ggufStandard => 'GGUF',
  };
}

/// Quick gallery tier/favorites filter pills.
enum ModelTierFilter {
  all,
  favorites,
  tarkh,
  gguf;

  bool matchesTier(ModelTier tier) => switch (this) {
    ModelTierFilter.all => true,
    ModelTierFilter.favorites => true,
    ModelTierFilter.tarkh => tier.isTarkh,
    ModelTierFilter.gguf => tier == ModelTier.ggufStandard,
  };
}

const Set<String> _kGenericModelParentDirs = {
  'models',
  'gguf',
  'tarkh',
  'tarkh_v1',
  'tarkh-v1',
  'files',
  'download',
  'downloads',
  'tmp',
  'temp',
  'cache',
};

final RegExp _kUuidDirRe = RegExp(
  r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$',
  caseSensitive: false,
);
final RegExp _kTokenRcoRe = RegExp(r'(^|[^a-z])rco([^a-z]|$)', caseSensitive: false);
final RegExp _kTokenGsqRe = RegExp(r'(^|[^a-z])gsq([^a-z]|$)', caseSensitive: false);
final RegExp _kModelExtRe = RegExp(r'\.(tarkh|gguf)$', caseSensitive: false);

bool isGenericModelParentDir(String name) {
  final norm = name.trim().toLowerCase();
  return norm.isEmpty ||
      _kGenericModelParentDirs.contains(norm) ||
      _kUuidDirRe.hasMatch(norm);
}

String stripModelFileExtension(String name) => name.replaceFirst(_kModelExtRe, '');

String detectModelFormatExtension({
  String format = '',
  String fileName = '',
  String name = '',
  String id = '',
  String url = '',
  String quantLabel = '',
}) {
  final fmt = format.trim().toLowerCase();
  if (fmt == 'tarkh' || fmt == '.tarkh') return '.tarkh';
  if (fmt == 'gguf' || fmt == '.gguf') return '.gguf';
  for (final raw in [fileName, name, url, id]) {
    final low = raw.split('?').first.trim().toLowerCase();
    if (low.endsWith('.tarkh')) return '.tarkh';
    if (low.endsWith('.gguf')) return '.gguf';
  }
  final q = quantLabel.toLowerCase();
  if (q.contains('.tarkh') || q.contains('tarkh-vq') || RegExp(r'\btvq[234]\b').hasMatch(q)) {
    return '.tarkh';
  }
  return '.gguf';
}

bool isTarkhSauceModelText(String text) {
  final lower = text.toLowerCase();
  return lower.contains('tarkh') ||
      _kTokenRcoRe.hasMatch(lower) ||
      _kTokenGsqRe.hasMatch(lower) ||
      lower.contains('boost') ||
      lower.contains('apex') ||
      lower.contains('super20') ||
      lower.contains('turbo20') ||
      lower.contains('ultra20') ||
      lower.contains('quanta') ||
      lower.contains('rtorney') ||
      lower.contains('q4core') ||
      lower.contains('q2sym') ||
      lower.contains('prism-max') ||
      lower.contains('distillv') ||
      lower.contains('ultra-hybrid') ||
      lower.contains('omega-hybrid') ||
      lower.contains('hybrid8l') ||
      lower.contains('hybrid4l') ||
      lower.contains('perblockpv') ||
      lower.contains('dflash2') ||
      lower.contains('eagle3');
}

ModelTier classifyModelTier({
  required String name,
  String id = '',
  String fileName = '',
  String parentDir = '',
  String provider = '',
  String quantLabel = '',
  String url = '',
  String format = '',
  bool explicitTarkhNative = false,
  bool hasDrafter = false,
  bool requiresQuantaCore = false,
}) {
  final ext = detectModelFormatExtension(
    format: format,
    fileName: fileName,
    name: name,
    id: id,
    url: url,
    quantLabel: quantLabel,
  );
  if (ext == '.tarkh') {
    return ModelTier.tarkhNative;
  }
  final hay = '$id $name $fileName $parentDir $provider $quantLabel $url';
  if (explicitTarkhNative ||
      hasDrafter ||
      requiresQuantaCore ||
      isTarkhSauceModelText(hay)) {
    return ModelTier.tarkhSauce;
  }
  return ModelTier.ggufStandard;
}

class LocalModel {
  const LocalModel({
    required this.id,
    required this.name,
    required this.bytes,
    required this.isProjector,
    required this.parts,
    this.isCompanion = false,
    this.source = 'imported',
    this.directory = '',
    this.fileName = '',
    this.parentDir = '',
    this.format = '',
  });

  factory LocalModel.fromMap(Map<Object?, Object?> map) => LocalModel(
    id: map['id'] as String,
    name: map['name'] as String,
    bytes: map['bytes'] as int,
    isProjector: map['projector'] as bool,
    parts: map['parts'] as int,
    isCompanion: map['companion'] == true,
    source: (map['source'] as String?) ?? 'imported',
    directory: (map['directory'] as String?) ?? '',
    fileName: (map['fileName'] as String?) ?? '',
    parentDir: (map['parentDir'] as String?) ?? '',
    format: (map['format'] as String?) ?? '',
  );

  final String id;
  final String name;
  final int bytes;
  final bool isProjector;
  final bool isCompanion;
  final int parts;
  final String source;
  final String directory;
  final String fileName;
  final String parentDir;
  final String format;

  bool get isFromFolder => source == 'folder';

  String get formatExtension => detectModelFormatExtension(
    format: format,
    fileName: fileName,
    name: name,
    id: id,
  );

  bool get isTarkhNativeFormat => formatExtension == '.tarkh';

  String get resolvedParentFolder {
    final candidates = <String>[
      if (parentDir.trim().isNotEmpty) parentDir.trim(),
      if (directory.trim().isNotEmpty)
        directory
            .split(RegExp(r'[\\/]+'))
            .where((s) => s.isNotEmpty)
            .lastOrNull ??
            '',
      if (id.contains('/') || id.contains('\\')) ...[
        () {
          final cleaned = id.replaceFirst(
            RegExp(r'^folder:', caseSensitive: false),
            '',
          );
          final segs =
              cleaned.split(RegExp(r'[\\/]+')).where((s) => s.isNotEmpty).toList();
          return segs.length >= 2 ? segs[segs.length - 2] : '';
        }(),
      ],
    ];
    for (final c in candidates) {
      if (c.isNotEmpty && !isGenericModelParentDir(c)) return c;
    }
    return '';
  }

  /// Defensive display name: never displays bare `"model"` when stored as
  /// `.../<ModelFolder>/model.tarkh`.
  String get displayName {
    final rawBase = name
        .split(RegExp(r'[\\/]+'))
        .where((s) => s.isNotEmpty)
        .lastOrNull ??
        name;
    final stem = stripModelFileExtension(rawBase);
    if (stem.trim().toLowerCase() == 'model') {
      final parent = resolvedParentFolder;
      if (parent.isNotEmpty) return parent;
    }
    if (isTarkhNativeFormat &&
        fileName.isNotEmpty &&
        stripModelFileExtension(fileName).toLowerCase() == 'model' &&
        stem.isNotEmpty &&
        stem.trim().toLowerCase() != 'model') {
      return stem;
    }
    return rawBase.isNotEmpty ? rawBase : name;
  }

  /// Optional clean relative path subtitle (e.g. `Qwen4-35B-A3B-Tarkh-v1-Apex20/model.tarkh`)
  /// when the underlying file is named `model.tarkh`.
  String? get pathCaption {
    final rawFile = (fileName.isNotEmpty ? fileName : name)
        .split(RegExp(r'[\\/]+'))
        .where((s) => s.isNotEmpty)
        .lastOrNull ??
        '';
    final fileStem = stripModelFileExtension(rawFile).toLowerCase();
    final parent = resolvedParentFolder;
    if (fileStem == 'model' && rawFile.isNotEmpty) {
      return parent.isNotEmpty ? '$parent/$rawFile' : rawFile;
    }
    return null;
  }

  ModelTier tier({bool hasDrafter = false}) => classifyModelTier(
    name: displayName,
    id: id,
    fileName: fileName.isNotEmpty ? fileName : name,
    parentDir: resolvedParentFolder,
    format: format,
    hasDrafter: hasDrafter,
    requiresQuantaCore: requiresQuantaCore,
  );

  /// True for Qwen4 and MiniCPM-o 5.5 models that support native `--mmproj`
  /// Vision directly inside Tarkh's `quanta_core` engine (`qwen4_vision.hpp`).
  bool get supportsQuantaCoreVision {
    final lower = displayName.toLowerCase();
    return lower.contains('qwen4') ||
        lower.contains('qwen-4') ||
        lower.contains('qwen_4') ||
        lower.contains('minicpm-o') ||
        lower.contains('minicpm_o') ||
        lower.contains('minicpmo');
  }

  /// True for models natively executed by Tarkh's `quanta_core` engine
  /// (TARKH, Qwen4, MiniCPM5, Nanbeige4.3, Tarkh-Mobile Q2/Q4Core), which must never be routed
  /// through legacy llama.cpp.
  bool get requiresQuantaCore {
    final lower = displayName.toLowerCase();
    return isTarkhNativeFormat ||
        supportsQuantaCoreVision ||
        lower.contains('minicpm5') ||
        lower.contains('minicpm-5') ||
        lower.contains('minicpm_5') ||
        lower.contains('nanbeige') ||
        lower.contains('tarkh-mobile') ||
        lower.contains('q4core') ||
        lower.contains('q2sym');
  }

  /// True when this local model supports pairing an `mmproj-*.gguf` Vision
  /// projector (either via llama.cpp/mtmd or natively in `quanta_core` for Qwen4).
  bool get supportsLocalVision => !requiresQuantaCore || supportsQuantaCoreVision;

  String sizeLabel(AppLanguage language) => bytes >= 1024 * 1024 * 1024
      ? '${(bytes / (1024 * 1024 * 1024)).toStringAsFixed(2)} ${language.text('GiB', 'Gio')}'
      : '${(bytes / (1024 * 1024)).toStringAsFixed(0)} ${language.text('MiB', 'Mio')}';
}

typedef EngineSession = ({int port, String key, String? projector});

/// Strictly anonymous memory, thermal, battery, CPU frequency, and hardware snapshot
/// returned by the Android/iOS `memory` MethodChannel.
class MemorySnapshot {
  const MemorySnapshot({
    required this.available,
    required this.total,
    this.model,
    this.kind,
    required this.loaded,
    required this.optimized,
    this.cacheBytes = 0,
    this.cacheLimit = 0,
    this.thermalStatus = 0,
    this.thermalHeadroom,
    this.ignoringBatteryOptimizations = false,
    this.quantaCoreIsa = 'portable',
    this.swapUsed = 0,
    this.vkLockedMib = 0,
    this.batteryWatts,
    this.batteryTempC,
    this.deviceManufacturer,
    this.deviceModel,
    this.socModel,
    this.osVersion,
    this.cpuCores,
    this.batteryPct,
    this.isCharging,
    this.cpuMaxFreqMhz,
    this.cpuCurFreqMhz,
    this.cpuDieTempC,
  });

  factory MemorySnapshot.fromMap(Map<Object?, Object?> map) {
    String? nonEmptyStr(Object? raw) {
      if (raw is! String) return null;
      final t = raw.trim();
      return t.isEmpty ? null : t;
    }

    int? nonNegInt(Object? raw) {
      final v = (raw as num?)?.toInt();
      return (v != null && v >= 0) ? v : null;
    }

    double? finiteDouble(Object? raw) {
      final v = (raw as num?)?.toDouble();
      return (v != null && v.isFinite) ? v : null;
    }

    final rawBatteryPct = (map['batteryPct'] as num?)?.toInt();
    final batteryPct = (rawBatteryPct != null && rawBatteryPct >= 0 && rawBatteryPct <= 100)
        ? rawBatteryPct
        : null;
    final rawCores = (map['cpuCores'] as num?)?.toInt();
    final cpuCores = (rawCores != null && rawCores > 0) ? rawCores : null;
    final rawMaxMhz = (map['cpuMaxFreqMhz'] as num?)?.toInt();
    final cpuMaxFreqMhz = (rawMaxMhz != null && rawMaxMhz > 0) ? rawMaxMhz : null;
    final rawCurMhz = (map['cpuCurFreqMhz'] as num?)?.toInt();
    final cpuCurFreqMhz = (rawCurMhz != null && rawCurMhz > 0) ? rawCurMhz : null;

    return MemorySnapshot(
      available: (map['available'] as num?)?.toInt() ?? 0,
      total: (map['total'] as num?)?.toInt() ?? 0,
      model: nonNegInt(map['model']),
      kind: nonEmptyStr(map['kind']),
      loaded: map['loaded'] == true,
      optimized: map['optimized'] == true,
      cacheBytes: (map['cacheBytes'] as num?)?.toInt() ?? 0,
      cacheLimit: (map['cacheLimit'] as num?)?.toInt() ?? 0,
      thermalStatus: (map['thermalStatus'] as num?)?.toInt() ?? 0,
      thermalHeadroom: finiteDouble(map['thermalHeadroom']),
      ignoringBatteryOptimizations: map['ignoringBatteryOptimizations'] == true,
      quantaCoreIsa: nonEmptyStr(map['quantaCoreIsa']) ?? 'portable',
      swapUsed: (map['swapUsed'] as num?)?.toInt() ?? 0,
      vkLockedMib: (map['vkLockedMib'] as num?)?.toInt() ?? 0,
      batteryWatts: finiteDouble(map['batteryWatts']),
      batteryTempC: finiteDouble(map['batteryTempC']),
      deviceManufacturer: nonEmptyStr(map['deviceManufacturer']),
      deviceModel: nonEmptyStr(map['deviceModel']),
      socModel: nonEmptyStr(map['socModel']),
      osVersion: nonEmptyStr(map['osVersion']),
      cpuCores: cpuCores,
      batteryPct: batteryPct,
      isCharging: map['isCharging'] is bool ? map['isCharging'] as bool : null,
      cpuMaxFreqMhz: cpuMaxFreqMhz,
      cpuCurFreqMhz: cpuCurFreqMhz,
      cpuDieTempC: finiteDouble(map['cpuDieTempC']),
    );
  }

  final int available;
  final int total;
  final int? model;
  final String? kind;
  final bool loaded;
  final bool optimized;
  final int cacheBytes;
  final int cacheLimit;
  final int thermalStatus;
  final double? thermalHeadroom;
  final bool ignoringBatteryOptimizations;
  final String quantaCoreIsa;
  final int swapUsed;
  final int vkLockedMib;
  final double? batteryWatts;
  final double? batteryTempC;
  final String? deviceManufacturer;
  final String? deviceModel;
  final String? socModel;
  final String? osVersion;
  final int? cpuCores;
  final int? batteryPct;
  final bool? isCharging;
  final int? cpuMaxFreqMhz;
  final int? cpuCurFreqMhz;
  final double? cpuDieTempC;
}

typedef EngineMemory = MemorySnapshot;
typedef BundleDeleteResult = ({
  int deletedCount,
  int freedBytes,
  int cacheFreedBytes,
  List<String> deletedNames,
});
typedef BundleSpaceCheckResult = ({
  bool hasEnoughSpace,
  int requiredBytes,
  int remainingBytes,
  int availableBytes,
  int headroomBytes,
});
typedef OrphanCleanupResult = ({
  int removedCount,
  int freedBytes,
  List<String> removedNames,
});
typedef BundleDownloadProgress = ({
  bool active,
  String modelId,
  int fileIndex,
  int fileCount,
  String fileName,
  int fileBytes,
  int fileTotal,
  double overallFraction,
  double? bytesPerSecond,
  int? etaSeconds,
  int resumedBytes,
  String? error,
  String? activeSource,
});
typedef TerminalDownloadState = ({
  String status,
  String modelId,
  String modelName,
  String? error,
  int totalBytes,
  String? activeSource,
});

class StorageStats {
  const StorageStats({
    required this.availableBytes,
    required this.totalBytes,
    this.partBytesByFile = const {},
  });

  final int availableBytes;
  final int totalBytes;
  final Map<String, int> partBytesByFile;

  /// Sum of existing `.part` bytes already on disk for any file in [fileNames].
  int existingPartBytesForFiles(Iterable<String> fileNames) {
    if (partBytesByFile.isEmpty) return 0;
    var sum = 0;
    final seen = <String>{};
    for (final raw in fileNames) {
      final base = raw.split(RegExp(r'[/\\]')).last;
      final safe = base.replaceAll(RegExp(r'[^A-Za-z0-9._-]'), '_');
      if (safe.isEmpty || !seen.add(safe)) continue;
      final bytes = partBytesByFile[safe] ?? partBytesByFile[base] ?? 0;
      if (bytes > 0) sum += bytes;
    }
    return sum;
  }
}

typedef BundleDownloadResult = ({
  bool ok,
  int downloadedCount,
  int totalBytes,
});
typedef RamPurgeResult = ({
  int beforeBytes,
  int afterBytes,
  int freedBytes,
  int killedCount,
  int swapUsedBytes,
});
typedef ModelDirectories = ({String dropFolder, String internalFolder});

class PairedClientInfo {
  const PairedClientInfo({
    required this.id,
    required this.clientName,
    required this.createdAtMs,
    this.lastUsedAtMs = 0,
  });

  factory PairedClientInfo.fromMap(Map<Object?, Object?> map) {
    final created = (map['createdAtMs'] as num?)?.toInt() ?? 0;
    final lastUsed = (map['lastUsedAtMs'] as num?)?.toInt() ?? created;
    final name =
        (map['clientName'] as String?) ??
        (map['label'] as String?) ??
        'Desktop Client';
    return PairedClientInfo(
      id: (map['id'] as String?) ?? '',
      clientName: name,
      createdAtMs: created,
      lastUsedAtMs: lastUsed > 0 ? lastUsed : created,
    );
  }

  final String id;
  final String clientName;
  final int createdAtMs;
  final int lastUsedAtMs;

  String get label => clientName;
  bool get isLanToken => id.startsWith('lan-');
}

class IncomingPairingRequest {
  const IncomingPairingRequest({
    required this.requestId,
    required this.clientName,
    required this.code,
    required this.displayCode,
    required this.expiresAtMs,
    this.expiresInSeconds = 60,
  });

  factory IncomingPairingRequest.fromMap(Map<Object?, Object?> map) {
    final rawCode = (map['code'] as String?) ?? '';
    final disp = (map['displayCode'] as String?) ?? rawCode;
    return IncomingPairingRequest(
      requestId: (map['requestId'] as String?) ?? '',
      clientName: (map['clientName'] as String?) ?? 'Tarkh Desktop',
      code: rawCode,
      displayCode: disp,
      expiresAtMs: (map['expiresAtMs'] as num?)?.toInt() ?? 0,
      expiresInSeconds: (map['expiresInSeconds'] as num?)?.toInt() ?? 60,
    );
  }

  final String requestId;
  final String clientName;
  final String code;
  final String displayCode;
  final int expiresAtMs;
  final int expiresInSeconds;
}

class RemoteBridgeStatus {
  const RemoteBridgeStatus({
    this.enginePort = 8080,
    this.usbPort = 0,
    this.lanIp,
    this.wifiEnabled = false,
    this.wifiHost,
    this.wifiBindHost = '127.0.0.1',
    this.wifiPort = 0,
    this.lanRequestedPort = 8080,
    this.lanAllowlist = '',
    this.wifiClients = 0,
    this.wifiActiveRequests = 0,
    this.wifiRequestsTotal = 0,
    this.wifiBlockedRequests = 0,
    this.lanTokensCount = 0,
    this.lanTokenHint,
    this.generatedLanToken,
    this.generatedLanTokenId,
    this.wifiError,
    this.btSupported = false,
    this.btAdapterOn = false,
    this.btPermissionGranted = false,
    this.btEnabled = false,
    this.btDeviceName,
    this.btPeerName,
    this.btPeerCount = 0,
    this.btUuid = '7a8e4c20-5f11-4b9a-9e21-8c3d4f6a1b90',
    this.btStandardSppUuid = '00001101-0000-1000-8000-00805F9B34FB',
    this.btBlePsm = 0,
    this.btError,
    this.continuityClients = 0,
    this.handoffActive = false,
    this.handoffTargetName,
    this.lastClientName,
    this.handoffSeq = 0,
    this.autoUnloadOnExit = true,
    this.pairedClientsCount = 0,
    this.pairedClients = const [],
  });

  factory RemoteBridgeStatus.fromMap(Map<Object?, Object?> map) {
    final rawPaired = (map['pairedClients'] as List?) ?? const [];
    final paired = rawPaired
        .whereType<Map<Object?, Object?>>()
        .map(PairedClientInfo.fromMap)
        .toList(growable: false);
    final wifiOn = map['wifiEnabled'] == true;
    final reqPort = (map['lanRequestedPort'] as num?)?.toInt() ?? 8080;
    return RemoteBridgeStatus(
      enginePort: (map['enginePort'] as num?)?.toInt() ?? 8080,
      usbPort: (map['usbPort'] as num?)?.toInt() ?? 0,
      lanIp: map['lanIp'] as String?,
      wifiEnabled: wifiOn,
      wifiHost: map['wifiHost'] as String?,
      wifiBindHost:
          (map['wifiBindHost'] as String?) ??
          (wifiOn ? '0.0.0.0' : '127.0.0.1'),
      wifiPort: (map['wifiPort'] as num?)?.toInt() ?? 0,
      lanRequestedPort: reqPort >= 1024 && reqPort <= 65535 ? reqPort : 8080,
      lanAllowlist: (map['lanAllowlist'] as String?) ?? '',
      wifiClients: (map['wifiClients'] as num?)?.toInt() ?? 0,
      wifiActiveRequests: (map['wifiActiveRequests'] as num?)?.toInt() ?? 0,
      wifiRequestsTotal: (map['wifiRequestsTotal'] as num?)?.toInt() ?? 0,
      wifiBlockedRequests: (map['wifiBlockedRequests'] as num?)?.toInt() ?? 0,
      lanTokensCount:
          (map['lanTokensCount'] as num?)?.toInt() ??
          paired.where((p) => p.isLanToken).length,
      lanTokenHint: map['lanTokenHint'] as String?,
      generatedLanToken: map['generatedToken'] as String?,
      generatedLanTokenId: map['generatedTokenId'] as String?,
      wifiError: map['wifiError'] as String?,
      btSupported: map['btSupported'] == true,
      btAdapterOn: map['btAdapterOn'] == true,
      btPermissionGranted: map['btPermissionGranted'] == true,
      btEnabled: map['btEnabled'] == true,
      btDeviceName: map['btDeviceName'] as String?,
      btPeerName: map['btPeerName'] as String?,
      btPeerCount: (map['btPeerCount'] as num?)?.toInt() ?? 0,
      btUuid:
          (map['btUuid'] as String?) ??
          '7a8e4c20-5f11-4b9a-9e21-8c3d4f6a1b90',
      btStandardSppUuid:
          (map['btStandardSppUuid'] as String?) ??
          '00001101-0000-1000-8000-00805F9B34FB',
      btBlePsm: (map['btBlePsm'] as num?)?.toInt() ?? 0,
      btError: map['btError'] as String?,
      continuityClients: (map['continuityClients'] as num?)?.toInt() ?? 0,
      handoffActive: map['handoffActive'] == true,
      handoffTargetName: map['handoffTargetName'] as String?,
      lastClientName: map['lastClientName'] as String?,
      handoffSeq: (map['handoffSeq'] as num?)?.toInt() ?? 0,
      autoUnloadOnExit: map['autoUnloadOnExit'] != false,
      pairedClientsCount:
          (map['pairedClientsCount'] as num?)?.toInt() ?? paired.length,
      pairedClients: paired,
    );
  }

  final int enginePort;
  final int usbPort;
  final String? lanIp;
  final bool wifiEnabled;
  final String? wifiHost;
  final String wifiBindHost;
  final int wifiPort;
  final int lanRequestedPort;
  final String lanAllowlist;
  final int wifiClients;
  final int wifiActiveRequests;
  final int wifiRequestsTotal;
  final int wifiBlockedRequests;
  final int lanTokensCount;
  final String? lanTokenHint;
  final String? generatedLanToken;
  final String? generatedLanTokenId;
  final String? wifiError;
  final bool btSupported;
  final bool btAdapterOn;
  final bool btPermissionGranted;
  final bool btEnabled;
  final String? btDeviceName;
  final String? btPeerName;
  final int btPeerCount;
  final String btUuid;
  final String btStandardSppUuid;
  final int btBlePsm;
  final String? btError;
  final int continuityClients;
  final bool handoffActive;
  final String? handoffTargetName;
  final String? lastClientName;
  final int handoffSeq;
  final bool autoUnloadOnExit;
  final int pairedClientsCount;
  final List<PairedClientInfo> pairedClients;

  bool get isHosting => wifiEnabled || btEnabled;

  int get effectiveUsbPort => usbPort > 0 ? usbPort : 8080;

  int get effectiveLanPort =>
      wifiPort > 0 ? wifiPort : (lanRequestedPort > 0 ? lanRequestedPort : 8080);

  String? get wifiWebUrl {
    final host = wifiHost ?? lanIp;
    if (host == null || host.isEmpty) return null;
    final p = wifiPort > 0 ? wifiPort : effectiveLanPort;
    return 'http://$host:$p/';
  }

  String? get wifiEndpoint {
    final host = wifiHost ?? lanIp;
    if (host == null || host.isEmpty) return null;
    final p = wifiPort > 0 ? wifiPort : effectiveLanPort;
    return 'http://$host:$p/v1';
  }

  String? webHandoffUrl(String apiKey) {
    if (!wifiEnabled || apiKey.isEmpty) return null;
    final host = wifiHost ?? lanIp;
    if (host == null || host.isEmpty) return null;
    final p = wifiPort > 0 ? wifiPort : effectiveLanPort;
    return 'http://$host:$p/?handoff=1#key=${Uri.encodeComponent(apiKey)}';
  }
}

typedef GeneratedLanTokenResult = ({
  String token,
  String id,
  String clientName,
  RemoteBridgeStatus status,
});

class DiscoveredWifiPeer {
  const DiscoveredWifiPeer({
    required this.name,
    required this.host,
    required this.port,
    required this.endpoint,
    this.model = '',
  });

  factory DiscoveredWifiPeer.fromMap(Map<Object?, Object?> map) =>
      DiscoveredWifiPeer(
        name: (map['name'] as String?) ?? 'Tarkh',
        host: (map['host'] as String?) ?? '',
        port: (map['port'] as num?)?.toInt() ?? 8080,
        endpoint: (map['endpoint'] as String?) ?? '',
        model: (map['model'] as String?) ?? '',
      );

  final String name;
  final String host;
  final int port;
  final String endpoint;
  final String model;
}

class PairedBluetoothPeer {
  const PairedBluetoothPeer({
    required this.name,
    required this.address,
    this.paired = true,
    this.transport = 'rfcomm',
    this.tarkhDetected = false,
    this.rssi = 0,
  });

  factory PairedBluetoothPeer.fromMap(Map<Object?, Object?> map) =>
      PairedBluetoothPeer(
        name: (map['name'] as String?) ?? '',
        address: (map['address'] as String?) ?? '',
        paired: map['paired'] == true,
        transport: (map['transport'] as String?) ?? 'rfcomm',
        tarkhDetected: map['tarkhDetected'] == true,
        rssi: (map['rssi'] as num?)?.toInt() ?? 0,
      );

  final String name;
  final String address;
  final bool paired;
  final String transport;
  final bool tarkhDetected;
  final int rssi;
}

class BluetoothPeersListing {
  const BluetoothPeersListing({
    this.supported = false,
    this.adapterOn = false,
    this.permissionGranted = false,
    this.peers = const [],
    this.error,
  });

  factory BluetoothPeersListing.fromMap(Map<Object?, Object?> map) {
    final raw = (map['peers'] as List?) ?? const [];
    return BluetoothPeersListing(
      supported: map['supported'] == true,
      adapterOn: map['adapterOn'] == true,
      permissionGranted: map['permissionGranted'] == true,
      peers: raw
          .whereType<Map<Object?, Object?>>()
          .map(PairedBluetoothPeer.fromMap)
          .toList(growable: false),
      error: map['error'] as String?,
    );
  }

  final bool supported;
  final bool adapterOn;
  final bool permissionGranted;
  final List<PairedBluetoothPeer> peers;
  final String? error;
}

class PeerTunnelStatus {
  const PeerTunnelStatus({
    this.connected = false,
    this.localPort = 0,
    this.endpoint,
    this.peerName,
    this.peerAddress,
    this.transport,
    this.error,
  });

  factory PeerTunnelStatus.fromMap(Map<Object?, Object?> map) =>
      PeerTunnelStatus(
        connected: map['connected'] == true,
        localPort: (map['localPort'] as num?)?.toInt() ?? 0,
        endpoint: map['endpoint'] as String?,
        peerName: map['peerName'] as String?,
        peerAddress: map['peerAddress'] as String?,
        transport: map['transport'] as String?,
        error: map['error'] as String?,
      );

  final bool connected;
  final int localPort;
  final String? endpoint;
  final String? peerName;
  final String? peerAddress;
  final String? transport;
  final String? error;
}
typedef ImportProgress = ({String name, int bytes, int? total});
typedef DeviceCalibration = ({
  int totalCpus,
  int fastCpus,
  int bestThreads,
  double peakCpuGbs,
  String gpuName,
  bool gpuVulkan,
  bool gpuUma,
  double gpuB32Speedup,
  bool recommendGpuPrefill,
  int memTotalMib,
  int memAvailMib,
  int recommendCtx,
  int recommendKvHot,
});
typedef ExportedDeliverable = ({String name, String path, int bytes});

class NativeEngine {
  NativeEngine({MethodChannel? channel})
    : _channel = channel ?? const MethodChannel('dev.quanta/native_engine');

  final MethodChannel _channel;

  static bool get isAndroid =>
      !kIsWeb && defaultTargetPlatform == TargetPlatform.android;

  static bool get isIOS =>
      !kIsWeb && defaultTargetPlatform == TargetPlatform.iOS;

  /// True on both Android and iPhone/iPad where native voice dictation, TTS,
  /// hardware AEC barge-in, and GPU-texture live camera streams are wired.
  static bool get isMobile => isAndroid || isIOS;

  static bool get supportsNativePeerDiscovery =>
      !kIsWeb &&
      (defaultTargetPlatform == TargetPlatform.android ||
          defaultTargetPlatform == TargetPlatform.iOS ||
          defaultTargetPlatform == TargetPlatform.macOS);

  Future<bool> available() async {
    if (!isAndroid) return false;
    try {
      return await _channel.invokeMethod<bool>('available') ?? false;
    } on MissingPluginException {
      return false;
    }
  }

  ValueChanged<ImportProgress>? _importListener;
  ValueChanged<BundleDownloadProgress>? _bundleDownloadListener;
  ValueChanged<AppUpdateDownloadState>? _updateDownloadListener;
  ValueChanged<String>? _remoteShutdownListener;
  ValueChanged<RemoteBridgeStatus>? _bridgeChangedListener;
  ValueChanged<String>? _deepLinkListener;
  ValueChanged<IncomingPairingRequest>? _pairingRequestListener;
  VoidCallback? _appResumedListener;
  static VoidCallback? _confirmStopServerListener;
  static const MethodChannel _controlChannel = MethodChannel(
    'dev.quanta/native_engine',
  );

  static void setConfirmStopServerListener(VoidCallback? listener) {
    _confirmStopServerListener = listener;
  }

  static Future<void> setOledServerLock(bool enabled) async {
    if (!isAndroid) return;
    try {
      await _controlChannel.invokeMethod<void>('setOledServerLock', enabled);
    } on MissingPluginException {
      // Ignored in tests or non-Android hosts.
    }
  }

  static Future<bool> moveToBackground() async {
    if (!isAndroid) return false;
    try {
      return await _controlChannel.invokeMethod<bool>('moveToBackground') ??
          false;
    } on MissingPluginException {
      return false;
    }
  }

  static Future<bool> consumeConfirmStopServer() async {
    if (!isAndroid) return false;
    try {
      return await _controlChannel.invokeMethod<bool>(
            'consumeConfirmStopServer',
          ) ??
          false;
    } on MissingPluginException {
      return false;
    }
  }

  void _syncMethodCallHandler() {
    final hasAny = _importListener != null ||
        _bundleDownloadListener != null ||
        _updateDownloadListener != null ||
        _remoteShutdownListener != null ||
        _bridgeChangedListener != null ||
        _deepLinkListener != null ||
        _pairingRequestListener != null ||
        _appResumedListener != null ||
        _confirmStopServerListener != null;
    _channel.setMethodCallHandler(
      !hasAny
          ? null
          : (call) async {
              switch (call.method) {
                case 'importProgress':
                  final l = _importListener;
                  if (l == null) return;
                  final data = call.arguments as Map;
                  l((
                    name: data['name'] as String,
                    bytes: data['bytes'] as int,
                    total: data['total'] as int?,
                  ));
                case 'bundleDownloadProgress':
                  final l = _bundleDownloadListener;
                  if (l == null) return;
                  final data = call.arguments as Map;
                  l((
                    active: data['active'] == true,
                    modelId: (data['modelId'] as String?) ?? '',
                    fileIndex: (data['fileIndex'] as num?)?.toInt() ?? 1,
                    fileCount: (data['fileCount'] as num?)?.toInt() ?? 1,
                    fileName: (data['fileName'] as String?) ?? '',
                    fileBytes: (data['fileBytes'] as num?)?.toInt() ?? 0,
                    fileTotal: (data['fileTotal'] as num?)?.toInt() ?? 0,
                    overallFraction:
                        (data['overallFraction'] as num?)?.toDouble() ?? 0.0,
                    bytesPerSecond: (data['bytesPerSecond'] as num?)
                        ?.toDouble(),
                    etaSeconds: (data['etaSeconds'] as num?)?.toInt(),
                    resumedBytes: (data['resumedBytes'] as num?)?.toInt() ?? 0,
                    error: data['error'] as String?,
                    activeSource: data['activeSource'] as String?,
                  ));
                case 'remoteShutdown':
                  final reason =
                      (call.arguments as Map?)?['reason'] as String? ??
                      'remote';
                  _remoteShutdownListener?.call(reason);
                case 'bridgeChanged':
                  if (call.arguments is Map) {
                    _bridgeChangedListener?.call(
                      RemoteBridgeStatus.fromMap(
                        call.arguments as Map<Object?, Object?>,
                      ),
                    );
                  }
                case 'deepLink':
                  final uri = call.arguments as String?;
                  if (uri != null && uri.isNotEmpty) {
                    _deepLinkListener?.call(uri);
                  }
                case 'pairingRequest':
                  if (call.arguments is Map) {
                    _pairingRequestListener?.call(
                      IncomingPairingRequest.fromMap(
                        call.arguments as Map<Object?, Object?>,
                      ),
                    );
                  }
                case 'appResumed':
                  _appResumedListener?.call();
                case 'confirmStopServer':
                  _confirmStopServerListener?.call();
                case 'updateDownloadProgress':
                  if (call.arguments is Map) {
                    _updateDownloadListener?.call(
                      AppUpdateDownloadState.fromMap(
                        call.arguments as Map<Object?, Object?>,
                      ),
                    );
                  }
              }
            },
    );
  }

  void onUpdateDownloadProgress(
    ValueChanged<AppUpdateDownloadState>? listener,
  ) {
    _updateDownloadListener = listener;
    _syncMethodCallHandler();
  }

  void onAppResumed(VoidCallback? listener) {
    _appResumedListener = listener;
    _syncMethodCallHandler();
  }

  void onImportProgress(ValueChanged<ImportProgress>? listener) {
    _importListener = listener;
    _syncMethodCallHandler();
  }

  void onBundleDownloadProgress(
    ValueChanged<BundleDownloadProgress>? listener,
  ) {
    _bundleDownloadListener = listener;
    _syncMethodCallHandler();
  }

  void onContinuityEvents({
    ValueChanged<String>? onRemoteShutdown,
    ValueChanged<RemoteBridgeStatus>? onBridgeChanged,
    ValueChanged<String>? onDeepLink,
    ValueChanged<IncomingPairingRequest>? onPairingRequest,
  }) {
    _remoteShutdownListener = onRemoteShutdown;
    _bridgeChangedListener = onBridgeChanged;
    _deepLinkListener = onDeepLink;
    _pairingRequestListener = onPairingRequest;
    _syncMethodCallHandler();
  }

  Future<RemoteBridgeStatus> triggerHandoff({
    required String title,
    required String messagesJson,
    String? targetName,
    bool autoUnload = true,
  }) async {
    if (!isAndroid) return const RemoteBridgeStatus();
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'triggerHandoff',
        {
          'title': title,
          'messagesJson': messagesJson,
          'targetName': targetName,
          'autoUnload': autoUnload,
        },
      );
      if (map == null) return const RemoteBridgeStatus();
      return RemoteBridgeStatus.fromMap(map);
    } on MissingPluginException {
      return const RemoteBridgeStatus();
    }
  }

  Future<RemoteBridgeStatus> reclaimHandoff() async {
    if (!isAndroid) return const RemoteBridgeStatus();
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'reclaimHandoff',
      );
      if (map == null) return const RemoteBridgeStatus();
      return RemoteBridgeStatus.fromMap(map);
    } on MissingPluginException {
      return const RemoteBridgeStatus();
    }
  }

  Future<RemoteBridgeStatus> setAutoUnloadOnExit(bool enabled) async {
    if (!isAndroid) return const RemoteBridgeStatus();
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'setAutoUnloadOnExit',
        {'enabled': enabled},
      );
      if (map == null) return const RemoteBridgeStatus();
      return RemoteBridgeStatus.fromMap(map);
    } on MissingPluginException {
      return const RemoteBridgeStatus();
    }
  }

  Future<String?> getInitialDeepLink() async {
    if (runtimeType != NativeEngine || !isAndroid) return null;
    try {
      return await _channel.invokeMethod<String>('getInitialDeepLink');
    } on MissingPluginException {
      return null;
    }
  }

  Future<List<LocalModel>> list() => _models('list');
  Future<List<LocalModel>> import() => _models('chooseFiles');
  Future<void> setLanguage(AppLanguage language) =>
      _channel.invokeMethod<void>('language', language.name);

  Future<void> setDownloadSource(DownloadSource source) async {
    if (runtimeType != NativeEngine) return;
    try {
      await _channel.invokeMethod<void>('downloadSource', source.code);
    } on MissingPluginException {
      // Desktop/web builds without native Android downloader bridge.
    }
  }

  Future<void> cancelImport() => _channel.invokeMethod<void>('cancelImport');

  Future<List<LocalModel>> _models(String method) async {
    final list = await _channel.invokeListMethod<Map<Object?, Object?>>(method);
    return (list ?? []).map(LocalModel.fromMap).toList();
  }

  Future<void> delete(String id) =>
      _channel.invokeMethod<void>('delete', {'id': id});

  Future<BundleDeleteResult> deleteBundle(String id) async {
    final map = await _channel.invokeMapMethod<String, Object?>(
      'deleteBundle',
      {'id': id},
    );
    final names = ((map?['deletedNames'] as List?) ?? const [])
        .whereType<String>()
        .toList(growable: false);
    return (
      deletedCount: (map?['deletedCount'] as num?)?.toInt() ?? 0,
      freedBytes: (map?['freedBytes'] as num?)?.toInt() ?? 0,
      cacheFreedBytes: (map?['cacheFreedBytes'] as num?)?.toInt() ?? 0,
      deletedNames: names,
    );
  }

  Future<OrphanCleanupResult> cleanupOrphans({bool dryRun = false}) async {
    final map = await _channel.invokeMapMethod<String, Object?>(
      'cleanupOrphans',
      {'dryRun': dryRun},
    );
    final names = ((map?['removedNames'] as List?) ?? const [])
        .whereType<String>()
        .toList(growable: false);
    return (
      removedCount: (map?['removedCount'] as num?)?.toInt() ?? 0,
      freedBytes: (map?['freedBytes'] as num?)?.toInt() ?? 0,
      removedNames: names,
    );
  }

  Future<BundleSpaceCheckResult> hasEnoughSpaceForBundle(
    int totalBytes, {
    List<String> fileNames = const [],
  }) async {
    if (!isAndroid || runtimeType != NativeEngine) {
      return (
        hasEnoughSpace: true,
        requiredBytes: totalBytes + 512 * 1024 * 1024,
        remainingBytes: totalBytes,
        availableBytes: totalBytes + 2 * 1024 * 1024 * 1024,
        headroomBytes: 512 * 1024 * 1024,
      );
    }
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'hasEnoughSpaceForBundle',
        {
          'totalBytes': totalBytes,
          if (fileNames.isNotEmpty) 'fileNames': fileNames,
        },
      );
      if (map == null) {
        return (
          hasEnoughSpace: true,
          requiredBytes: totalBytes + 512 * 1024 * 1024,
          remainingBytes: totalBytes,
          availableBytes: 0,
          headroomBytes: 512 * 1024 * 1024,
        );
      }
      return (
        hasEnoughSpace: map['hasEnoughSpace'] != false,
        requiredBytes: (map['requiredBytes'] as num?)?.toInt() ?? totalBytes,
        remainingBytes: (map['remainingBytes'] as num?)?.toInt() ?? totalBytes,
        availableBytes: (map['availableBytes'] as num?)?.toInt() ?? 0,
        headroomBytes:
            (map['headroomBytes'] as num?)?.toInt() ?? (512 * 1024 * 1024),
      );
    } on MissingPluginException {
      return (
        hasEnoughSpace: true,
        requiredBytes: totalBytes + 512 * 1024 * 1024,
        remainingBytes: totalBytes,
        availableBytes: 0,
        headroomBytes: 512 * 1024 * 1024,
      );
    }
  }

  Future<TerminalDownloadState?> consumeTerminalDownloadState() async {
    if (!isAndroid || runtimeType != NativeEngine) return null;
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'consumeTerminalDownloadState',
      );
      if (map == null) return null;
      final status = (map['status'] as String?) ?? '';
      if (status.isEmpty) return null;
      return (
        status: status,
        modelId: (map['modelId'] as String?) ?? '',
        modelName: (map['modelName'] as String?) ?? '',
        error: map['error'] as String?,
        totalBytes: (map['totalBytes'] as num?)?.toInt() ?? 0,
        activeSource: map['activeSource'] as String?,
      );
    } on MissingPluginException {
      return null;
    }
  }

  Future<BundleDownloadProgress?> activeDownloadProgress() async {
    if (!isAndroid || runtimeType != NativeEngine) return null;
    try {
      final data = await _channel.invokeMapMethod<String, Object?>(
        'activeDownloadProgress',
      );
      if (data == null || data['active'] != true) return null;
      return (
        active: true,
        modelId: (data['modelId'] as String?) ?? '',
        fileIndex: (data['fileIndex'] as num?)?.toInt() ?? 1,
        fileCount: (data['fileCount'] as num?)?.toInt() ?? 1,
        fileName: (data['fileName'] as String?) ?? '',
        fileBytes: (data['fileBytes'] as num?)?.toInt() ?? 0,
        fileTotal: (data['fileTotal'] as num?)?.toInt() ?? 0,
        overallFraction:
            (data['overallFraction'] as num?)?.toDouble() ?? 0.0,
        bytesPerSecond: (data['bytesPerSecond'] as num?)?.toDouble(),
        etaSeconds: (data['etaSeconds'] as num?)?.toInt(),
        resumedBytes: (data['resumedBytes'] as num?)?.toInt() ?? 0,
        error: data['error'] as String?,
        activeSource: data['activeSource'] as String?,
      );
    } on MissingPluginException {
      return null;
    }
  }

  Future<BundleDownloadResult> downloadBundle({
    required String modelId,
    String modelName = '',
    required List<({String fileName, String url, int expectedBytes})> files,
    DownloadSource downloadSource = DownloadSource.auto,
  }) async {
    final map = await _channel.invokeMapMethod<String, Object?>(
      'downloadBundle',
      {
        'modelId': modelId,
        if (modelName.isNotEmpty) 'modelName': modelName,
        'downloadSource': downloadSource.code,
        'files': [
          for (final file in files)
            {
              'fileName': file.fileName,
              'url': file.url,
              if (file.expectedBytes > 0) 'expectedBytes': file.expectedBytes,
            },
        ],
      },
    );
    return (
      ok: map?['ok'] == true,
      downloadedCount: (map?['downloadedCount'] as num?)?.toInt() ?? 0,
      totalBytes: (map?['totalBytes'] as num?)?.toInt() ?? 0,
    );
  }

  Future<bool> cancelBundleDownload() async =>
      await _channel.invokeMethod<bool>('cancelBundleDownload') ?? false;

  Future<bool> respondPairingRequest({
    required String requestId,
    required bool approved,
    String code = '',
  }) async {
    if (!isAndroid || runtimeType != NativeEngine) return false;
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'respondPairingRequest',
        {
          'requestId': requestId,
          'approved': approved,
          if (code.isNotEmpty) 'code': code,
        },
      );
      return map?['ok'] == true;
    } on MissingPluginException {
      return false;
    }
  }

  Future<List<PairedClientInfo>> listPairedClients() async {
    if (!isAndroid || runtimeType != NativeEngine) return const [];
    try {
      final list = await _channel.invokeListMethod<Map<Object?, Object?>>(
        'listPairedClients',
      );
      return (list ?? const [])
          .map(PairedClientInfo.fromMap)
          .toList(growable: false);
    } on MissingPluginException {
      return const [];
    }
  }

  Future<RemoteBridgeStatus> revokePairedClient(String id) async {
    if (!isAndroid) return const RemoteBridgeStatus();
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'revokePairedClient',
        {'id': id},
      );
      if (map == null) return const RemoteBridgeStatus();
      return RemoteBridgeStatus.fromMap(map);
    } on MissingPluginException {
      return const RemoteBridgeStatus();
    }
  }

  Future<RemoteBridgeStatus> revokePairedClients() async {
    if (!isAndroid) return const RemoteBridgeStatus();
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'revokePairedClients',
      );
      if (map == null) return const RemoteBridgeStatus();
      return RemoteBridgeStatus.fromMap(map);
    } on MissingPluginException {
      return const RemoteBridgeStatus();
    }
  }

  Future<EngineSession> start({
    required String id,
    required String? projectorId,
    required int contextSize,
    required int threads,
    required int prefillThreads,
    required KvCacheFormat kvCacheFormat,
    bool useGpuPrefill = false,
    bool useVkDecode = false,
    bool longContextTurbo = false,
    String codecSpec = 'full',
    int ramReserveGib = -1,
    PowerProfile powerProfile = PowerProfile.sweetSpot,
    int cpuCapPercent = 85,
    int gpuCapPercent = 80,
    bool adaptiveSpeculative = true,
    bool adaptiveThermal = true,
  }) async {
    final map = await _channel.invokeMapMethod<String, Object?>('start', {
      'id': id,
      'projector': projectorId,
      'context': contextSize,
      'threads': threads,
      'prefillThreads': prefillThreads,
      'kvCacheFormat': kvCacheFormat.name,
      'useGpuPrefill': useGpuPrefill,
      'useVkDecode': useVkDecode,
      'longContextTurbo': longContextTurbo,
      'codecSpec': codecSpec,
      'ramReserveGib': ramReserveGib,
      'powerProfile': powerProfile.name,
      'cpuCapPercent': cpuCapPercent.clamp(50, 100),
      'gpuCapPercent': gpuCapPercent.clamp(0, 100),
      'adaptiveSpeculative': adaptiveSpeculative,
      'adaptiveThermal': adaptiveThermal,
    });
    return (
      port: map!['port'] as int,
      key: map['key'] as String,
      projector: map['projector'] as String?,
    );
  }

  Future<DeviceCalibration> calibrate() async {
    final map = (await _channel.invokeMapMethod<String, Object?>('calibrate'))!;
    return (
      totalCpus: (map['totalCpus'] as num?)?.toInt() ?? 1,
      fastCpus: (map['fastCpus'] as num?)?.toInt() ?? 1,
      bestThreads: (map['bestThreads'] as num?)?.toInt() ?? 4,
      peakCpuGbs: (map['peakCpuGbs'] as num?)?.toDouble() ?? 0.0,
      gpuName: (map['gpuName'] as String?) ?? 'none',
      gpuVulkan: map['gpuVulkan'] == true,
      gpuUma: map['gpuUma'] == true,
      gpuB32Speedup: (map['gpuB32Speedup'] as num?)?.toDouble() ?? 0.0,
      recommendGpuPrefill: map['recommendGpuPrefill'] == true,
      memTotalMib: (map['memTotalMib'] as num?)?.toInt() ?? 0,
      memAvailMib: (map['memAvailMib'] as num?)?.toInt() ?? 0,
      recommendCtx: (map['recommendCtx'] as num?)?.toInt() ?? 8192,
      recommendKvHot: (map['recommendKvHot'] as num?)?.toInt() ?? 4096,
    );
  }

  Future<ExportedDeliverable> exportDeliverable({
    required String format,
    required String title,
    required String content,
    String? language,
  }) async {
    final map = (await _channel.invokeMapMethod<String, Object?>(
      'exportDeliverable',
      {
        'format': format,
        'title': title,
        'content': content,
        'language': language,
      },
    ))!;
    return (
      name: map['name'] as String,
      path: map['path'] as String,
      bytes: (map['bytes'] as num).toInt(),
    );
  }

  Future<({bool running, String? error})> status() async {
    final map = await _channel.invokeMapMethod<String, Object?>('status');
    return (running: map!['running'] as bool, error: map['error'] as String?);
  }

  Future<void> saveCache(String chat) =>
      _channel.invokeMethod<void>('saveCache', {'chat': chat});

  Future<bool> restoreCache(String chat) async =>
      await _channel.invokeMethod<bool>('restoreCache', {'chat': chat}) ??
      false;

  Future<void> deleteChatCache(String chat) =>
      _channel.invokeMethod<void>('deleteChatCache', {'chat': chat});

  Future<void> purgeCache() => _channel.invokeMethod<void>('purgeCache');

  Future<EngineMemory> memory() async {
    final map = (await _channel.invokeMapMethod<String, Object?>('memory'))!;
    return MemorySnapshot.fromMap(map);
  }

  Future<RamPurgeResult?> purgeRam() async {
    if (!isAndroid) return null;
    try {
      final map = await _channel.invokeMapMethod<String, Object?>('purgeRam');
      if (map == null) return null;
      return (
        beforeBytes: (map['beforeBytes'] as num?)?.toInt() ?? 0,
        afterBytes: (map['afterBytes'] as num?)?.toInt() ?? 0,
        freedBytes: (map['freedBytes'] as num?)?.toInt() ?? 0,
        killedCount: (map['killedCount'] as num?)?.toInt() ?? 0,
        swapUsedBytes: (map['swapUsedBytes'] as num?)?.toInt() ?? 0,
      );
    } on MissingPluginException {
      return null;
    }
  }

  Future<bool> openAirplaneSettings() async {
    if (!isAndroid) return false;
    try {
      return await _channel.invokeMethod<bool>('openAirplaneSettings') ?? false;
    } on MissingPluginException {
      return false;
    }
  }

  Future<ModelDirectories?> modelDirectories() async {
    if (!isAndroid) return null;
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'modelDirectories',
      );
      if (map == null) return null;
      return (
        dropFolder: (map['dropFolder'] as String?) ?? '',
        internalFolder: (map['internalFolder'] as String?) ?? '',
      );
    } on MissingPluginException {
      return null;
    }
  }

  Future<StorageStats?> storageStats() async {
    if (runtimeType != NativeEngine) return null;
    if (!isAndroid) return null;
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'storageStats',
      );
      if (map == null) return null;
      final avail = (map['availableBytes'] as num?)?.toInt() ?? 0;
      final total = (map['totalBytes'] as num?)?.toInt() ?? 0;
      if (avail <= 0 && total <= 0) return null;
      final rawParts = map['partBytesByFile'];
      final partBytes = <String, int>{};
      if (rawParts is Map) {
        for (final entry in rawParts.entries) {
          final k = entry.key;
          final v = entry.value;
          if (k is String && v is num && v.toInt() > 0) {
            partBytes[k] = v.toInt();
          }
        }
      }
      return StorageStats(
        availableBytes: avail,
        totalBytes: total,
        partBytesByFile: Map.unmodifiable(partBytes),
      );
    } on MissingPluginException {
      return null;
    }
  }

  Future<String?> rotateApiKey() async {
    if (!isAndroid) return null;
    try {
      return await _channel.invokeMethod<String>('rotateApiKey');
    } on MissingPluginException {
      return null;
    }
  }

  Future<List<String>> engineLogs({int limit = 400}) async {
    if (!isAndroid) return const [];
    try {
      final raw = await _channel.invokeListMethod<Object?>('engineLogs', {
        'limit': limit,
      });
      if (raw == null) return const [];
      return raw.map((e) => e?.toString() ?? '').where((e) => e.isNotEmpty).toList();
    } on MissingPluginException {
      return const [];
    } on PlatformException {
      return const [];
    }
  }

  Future<RemoteBridgeStatus> bridgeStatus() async {
    if (!isAndroid) return const RemoteBridgeStatus();
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'bridgeStatus',
      );
      if (map == null) return const RemoteBridgeStatus();
      return RemoteBridgeStatus.fromMap(map);
    } on MissingPluginException {
      return const RemoteBridgeStatus();
    }
  }

  Future<RemoteBridgeStatus> setWifiBridge(
    bool enabled, {
    int? port,
    String? allowlist,
  }) async {
    if (!isAndroid) return const RemoteBridgeStatus();
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'setWifiBridge',
        {
          'enabled': enabled,
          'port': ?port,
          'allowlist': ?allowlist,
        },
      );
      if (map == null) return const RemoteBridgeStatus();
      return RemoteBridgeStatus.fromMap(map);
    } on MissingPluginException {
      return const RemoteBridgeStatus();
    }
  }

  Future<RemoteBridgeStatus> updateLanConfig({
    required int port,
    required String allowlist,
  }) async {
    if (!isAndroid) return const RemoteBridgeStatus();
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'updateLanConfig',
        {'port': port, 'allowlist': allowlist},
      );
      if (map == null) return const RemoteBridgeStatus();
      return RemoteBridgeStatus.fromMap(map);
    } on MissingPluginException {
      return const RemoteBridgeStatus();
    }
  }

  Future<GeneratedLanTokenResult?> generateLanToken({
    String label = 'Wi-Fi / LAN API',
    bool rotate = false,
  }) async {
    if (!isAndroid) return null;
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'generateLanToken',
        {'label': label, 'rotate': rotate},
      );
      if (map == null) return null;
      final token = (map['token'] as String?)?.trim() ?? '';
      if (token.isEmpty) return null;
      final statusMap = map['status'];
      final status = statusMap is Map<Object?, Object?>
          ? RemoteBridgeStatus.fromMap(statusMap)
          : const RemoteBridgeStatus();
      return (
        token: token,
        id: (map['id'] as String?) ?? '',
        clientName: (map['clientName'] as String?) ?? label,
        status: status,
      );
    } on MissingPluginException {
      return null;
    }
  }

  Future<RemoteBridgeStatus> revokeLanTokens() async {
    if (!isAndroid) return const RemoteBridgeStatus();
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'revokeLanTokens',
      );
      if (map == null) return const RemoteBridgeStatus();
      return RemoteBridgeStatus.fromMap(map);
    } on MissingPluginException {
      return const RemoteBridgeStatus();
    }
  }

  Future<RemoteBridgeStatus> setBluetoothBridge(bool enabled) async {
    if (!isAndroid) return const RemoteBridgeStatus();
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'setBluetoothBridge',
        {'enabled': enabled},
      );
      if (map == null) return const RemoteBridgeStatus();
      return RemoteBridgeStatus.fromMap(map);
    } on MissingPluginException {
      return const RemoteBridgeStatus();
    }
  }

  Future<bool> openBluetoothSettings() async {
    if (!isAndroid) return false;
    try {
      return await _channel.invokeMethod<bool>('openBluetoothSettings') ??
          false;
    } on MissingPluginException {
      return false;
    }
  }

  Future<bool> requestBluetoothDiscoverable({int durationSeconds = 120}) async {
    if (!isAndroid) return false;
    try {
      return await _channel.invokeMethod<bool>(
            'requestBluetoothDiscoverable',
            {'durationSeconds': durationSeconds},
          ) ??
          false;
    } on MissingPluginException {
      return false;
    }
  }

  Future<bool> requestEnableBluetooth() async {
    if (!isAndroid) return false;
    try {
      return await _channel.invokeMethod<bool>('requestEnableBluetooth') ??
          false;
    } on MissingPluginException {
      return false;
    }
  }

  Future<bool> openUrl(String url) async {
    if (!isAndroid && !isIOS) return false;
    try {
      return await _channel.invokeMethod<bool>('openUrl', {'url': url}) ??
          false;
    } on MissingPluginException {
      return false;
    }
  }

  /// Returns Android `PackageInfo` versionName and versionCode when available.
  Future<({String versionName, int versionCode})?> getAppVersion() async {
    if (!isAndroid || runtimeType != NativeEngine) return null;
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'getAppVersion',
      );
      if (map == null) return null;
      final name = (map['versionName'] as String?)?.trim() ?? '';
      if (name.isEmpty) return null;
      final code = (map['versionCode'] as num?)?.toInt() ?? 0;
      return (versionName: name, versionCode: code);
    } on MissingPluginException {
      return null;
    }
  }

  /// Streams a verified official Tarkh ARM64 APK to `cacheDir/updates/` on
  /// Android and launches the system package installer.
  Future<AppUpdateDownloadState?> downloadAndInstallUpdate({
    required String apkUrl,
    required String fileName,
    String? expectedSha256,
  }) async {
    if (!isAndroid || runtimeType != NativeEngine) return null;
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'downloadAndInstallUpdate',
        {
          'apkUrl': apkUrl,
          'fileName': fileName,
          if (expectedSha256 != null && expectedSha256.trim().isNotEmpty)
            'expectedSha256': expectedSha256.trim(),
        },
      );
      if (map == null) return null;
      return AppUpdateDownloadState.fromMap(map);
    } on MissingPluginException {
      return null;
    }
  }

  /// Reads the latest native APK update download/verification state.
  Future<AppUpdateDownloadState?> getUpdateDownloadState() async {
    if (!isAndroid || runtimeType != NativeEngine) return null;
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'getUpdateDownloadState',
      );
      if (map == null) return null;
      return AppUpdateDownloadState.fromMap(map);
    } on MissingPluginException {
      return null;
    }
  }

  /// Cancels an active native Android APK update download, if any.
  Future<bool> cancelUpdateDownload() async {
    if (!isAndroid || runtimeType != NativeEngine) return false;
    try {
      return await _channel.invokeMethod<bool>('cancelUpdateDownload') ?? false;
    } on MissingPluginException {
      return false;
    }
  }

  /// Opens a web URL inside Tarkh's ergonomic native in-app WebView sheet
  /// (staying inside the app with instant back/forward/close controls),
  /// falling back to the external browser if unavailable.
  Future<bool> openInAppBrowser(
    String url, {
    String? title,
    bool dark = false,
  }) async {
    if (isAndroid) {
      try {
        final opened = await _channel.invokeMethod<bool>(
          'openInAppBrowser',
          {'url': url, 'title': title, 'dark': dark},
        );
        if (opened == true) return true;
      } on MissingPluginException {
        // Fallback below
      }
    }
    return openUrl(url);
  }

  Future<bool> shareText(String text, {String subject = 'Tarkh'}) async {
    if (!isAndroid) return false;
    try {
      return await _channel.invokeMethod<bool>('shareText', {
            'text': text,
            'subject': subject,
          }) ??
          false;
    } on MissingPluginException {
      return false;
    }
  }

  Future<List<DiscoveredWifiPeer>> discoverWifiPeers({
    int durationMs = 2400,
  }) async {
    if (!supportsNativePeerDiscovery) return const [];
    try {
      final list = await _channel.invokeListMethod<Map<Object?, Object?>>(
        'discoverWifiPeers',
        {'durationMs': durationMs},
      );
      return (list ?? const [])
          .map(DiscoveredWifiPeer.fromMap)
          .toList(growable: false);
    } on MissingPluginException {
      return const [];
    }
  }

  Future<BluetoothPeersListing> listBluetoothPeers({
    int scanBleMs = 1600,
  }) async {
    if (!supportsNativePeerDiscovery) return const BluetoothPeersListing();
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'listBluetoothPeers',
        {'scanBleMs': scanBleMs},
      );
      if (map == null) return const BluetoothPeersListing();
      return BluetoothPeersListing.fromMap(map);
    } on MissingPluginException {
      return const BluetoothPeersListing();
    }
  }

  Future<PeerTunnelStatus> connectBluetoothPeer({
    required String address,
    String transport = 'auto',
    int psm = 0,
  }) async {
    if (!supportsNativePeerDiscovery) return const PeerTunnelStatus();
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'connectBluetoothPeer',
        {'address': address, 'transport': transport, 'psm': psm},
      );
      if (map == null) return const PeerTunnelStatus();
      return PeerTunnelStatus.fromMap(map);
    } on MissingPluginException {
      return const PeerTunnelStatus();
    }
  }

  Future<PeerTunnelStatus> disconnectPeerTunnel() async {
    if (!supportsNativePeerDiscovery) return const PeerTunnelStatus();
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'disconnectPeerTunnel',
      );
      if (map == null) return const PeerTunnelStatus();
      return PeerTunnelStatus.fromMap(map);
    } on MissingPluginException {
      return const PeerTunnelStatus();
    }
  }

  Future<PeerTunnelStatus> peerTunnelStatus() async {
    if (!supportsNativePeerDiscovery) return const PeerTunnelStatus();
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'peerTunnelStatus',
      );
      if (map == null) return const PeerTunnelStatus();
      return PeerTunnelStatus.fromMap(map);
    } on MissingPluginException {
      return const PeerTunnelStatus();
    }
  }

  Future<bool> isIgnoringBatteryOptimizations() async {
    if (!isAndroid) return true;
    try {
      return await _channel.invokeMethod<bool>(
            'isIgnoringBatteryOptimizations',
          ) ??
          false;
    } on MissingPluginException {
      return false;
    }
  }

  Future<bool> requestIgnoreBatteryOptimizations() async {
    if (!isAndroid) return false;
    try {
      return await _channel.invokeMethod<bool>(
            'requestIgnoreBatteryOptimizations',
          ) ??
          false;
    } on MissingPluginException {
      return false;
    }
  }

  Future<void> keepAwake(bool enabled) async {
    if (!isAndroid) return;
    try {
      await _channel.invokeMethod<void>('keepAwake', enabled);
    } on MissingPluginException {
      // Ignored in tests or non-Android hosts.
    }
  }

  Future<bool> requestNotificationPermission() async {
    if (!isAndroid) return false;
    try {
      return await _channel.invokeMethod<bool>(
            'requestNotificationPermission',
          ) ??
          false;
    } on MissingPluginException {
      return false;
    }
  }

  Future<bool> showResearchReadyNotification({
    required String title,
    required String body,
  }) async {
    if (!isAndroid) return false;
    try {
      return await _channel.invokeMethod<bool>(
            'showResearchReadyNotification',
            {'title': title, 'body': body},
          ) ??
          false;
    } on MissingPluginException {
      return false;
    }
  }

  Future<void> stop() => _channel.invokeMethod<void>('stop');

  Future<String?> chatDirectory() =>
      _channel.invokeMethod<String>('chatDirectory');

  Future<String> extractDocument(Uint8List bytes, String extension) async {
    final text = await _channel.invokeMethod<String>('extractDocument', {
      'bytes': bytes,
      'extension': extension,
    });
    return text ?? '';
  }

  Future<
    ({
      Uint8List bytes,
      int width,
      int height,
      int originalBytes,
      String mime,
    })
  >
  compressImage(Uint8List bytes, {int maxDim = 1024, int quality = 82}) async {
    if (!isAndroid) {
      return (
        bytes: bytes,
        width: 0,
        height: 0,
        originalBytes: bytes.lengthInBytes,
        mime: 'image/jpeg',
      );
    }
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'compressImage',
        {'bytes': bytes, 'maxDim': maxDim, 'quality': quality},
      );
      if (map != null && map['bytes'] is Uint8List) {
        return (
          bytes: map['bytes'] as Uint8List,
          width: (map['width'] as num?)?.toInt() ?? 0,
          height: (map['height'] as num?)?.toInt() ?? 0,
          originalBytes:
              (map['originalBytes'] as num?)?.toInt() ?? bytes.lengthInBytes,
          mime: (map['mime'] as String?) ?? 'image/jpeg',
        );
      }
    } on MissingPluginException {
      // Graceful fallback in widget tests and non-Android hosts.
    }
    return (
      bytes: bytes,
      width: 0,
      height: 0,
      originalBytes: bytes.lengthInBytes,
      mime: 'image/jpeg',
    );
  }
}
