import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import '../../domain/models/app_language.dart';
import '../../domain/models/chat_settings.dart';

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
  );

  final String id;
  final String name;
  final int bytes;
  final bool isProjector;
  final bool isCompanion;
  final int parts;
  final String source;
  final String directory;

  bool get isFromFolder => source == 'folder';

  /// True for models natively executed by Tarkh's `quanta_core` engine
  /// (Qwen4, MiniCPM5, Tarkh-Mobile Q2/Q4Core), which run in text mode
  /// and should never be routed through legacy llama.cpp for mmproj.
  bool get requiresQuantaCore {
    final lower = name.toLowerCase();
    return lower.contains('qwen4') ||
        lower.contains('qwen-4') ||
        lower.contains('qwen_4') ||
        lower.contains('minicpm5') ||
        lower.contains('minicpm-5') ||
        lower.contains('minicpm_5') ||
        lower.contains('tarkh-mobile') ||
        lower.contains('q4core') ||
        lower.contains('q2sym');
  }

  String sizeLabel(AppLanguage language) => bytes >= 1024 * 1024 * 1024
      ? '${(bytes / (1024 * 1024 * 1024)).toStringAsFixed(2)} ${language.text('GiB', 'Gio')}'
      : '${(bytes / (1024 * 1024)).toStringAsFixed(0)} ${language.text('MiB', 'Mio')}';
}

typedef EngineSession = ({int port, String key, String? projector});
typedef EngineMemory = ({
  int available,
  int total,
  int? model,
  String? kind,
  bool loaded,
  bool optimized,
  int cacheBytes,
  int cacheLimit,
  int thermalStatus,
  double? thermalHeadroom,
  bool ignoringBatteryOptimizations,
  String quantaCoreIsa,
  int swapUsed,
  int vkLockedMib,
});
typedef RamPurgeResult = ({
  int beforeBytes,
  int afterBytes,
  int freedBytes,
  int killedCount,
  int swapUsedBytes,
});
typedef ModelDirectories = ({String dropFolder, String internalFolder});

class RemoteBridgeStatus {
  const RemoteBridgeStatus({
    this.enginePort = 8080,
    this.lanIp,
    this.wifiEnabled = false,
    this.wifiHost,
    this.wifiPort = 0,
    this.wifiClients = 0,
    this.wifiError,
    this.btSupported = false,
    this.btAdapterOn = false,
    this.btPermissionGranted = false,
    this.btEnabled = false,
    this.btDeviceName,
    this.btPeerName,
    this.btUuid = '7a8e4c20-5f11-4b9a-9e21-8c3d4f6a1b90',
    this.btError,
  });

  factory RemoteBridgeStatus.fromMap(Map<Object?, Object?> map) =>
      RemoteBridgeStatus(
        enginePort: (map['enginePort'] as num?)?.toInt() ?? 8080,
        lanIp: map['lanIp'] as String?,
        wifiEnabled: map['wifiEnabled'] == true,
        wifiHost: map['wifiHost'] as String?,
        wifiPort: (map['wifiPort'] as num?)?.toInt() ?? 0,
        wifiClients: (map['wifiClients'] as num?)?.toInt() ?? 0,
        wifiError: map['wifiError'] as String?,
        btSupported: map['btSupported'] == true,
        btAdapterOn: map['btAdapterOn'] == true,
        btPermissionGranted: map['btPermissionGranted'] == true,
        btEnabled: map['btEnabled'] == true,
        btDeviceName: map['btDeviceName'] as String?,
        btPeerName: map['btPeerName'] as String?,
        btUuid:
            (map['btUuid'] as String?) ??
            '7a8e4c20-5f11-4b9a-9e21-8c3d4f6a1b90',
        btError: map['btError'] as String?,
      );

  final int enginePort;
  final String? lanIp;
  final bool wifiEnabled;
  final String? wifiHost;
  final int wifiPort;
  final int wifiClients;
  final String? wifiError;
  final bool btSupported;
  final bool btAdapterOn;
  final bool btPermissionGranted;
  final bool btEnabled;
  final String? btDeviceName;
  final String? btPeerName;
  final String btUuid;
  final String? btError;

  String? get wifiEndpoint {
    final host = wifiHost ?? lanIp;
    if (host == null || host.isEmpty) return null;
    final p = wifiPort > 0 ? wifiPort : enginePort;
    return 'http://$host:$p/v1';
  }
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

  Future<bool> available() async {
    if (!isAndroid) return false;
    try {
      return await _channel.invokeMethod<bool>('available') ?? false;
    } on MissingPluginException {
      return false;
    }
  }

  void onImportProgress(ValueChanged<ImportProgress>? listener) {
    _channel.setMethodCallHandler(
      listener == null
          ? null
          : (call) async {
              if (call.method != 'importProgress') return;
              final data = call.arguments as Map;
              listener((
                name: data['name'] as String,
                bytes: data['bytes'] as int,
                total: data['total'] as int?,
              ));
            },
    );
  }

  Future<List<LocalModel>> list() => _models('list');
  Future<List<LocalModel>> import() => _models('chooseFiles');
  Future<void> setLanguage(AppLanguage language) =>
      _channel.invokeMethod<void>('language', language.name);

  Future<void> cancelImport() => _channel.invokeMethod<void>('cancelImport');

  Future<List<LocalModel>> _models(String method) async {
    final list = await _channel.invokeListMethod<Map<Object?, Object?>>(method);
    return (list ?? []).map(LocalModel.fromMap).toList();
  }

  Future<void> delete(String id) =>
      _channel.invokeMethod<void>('delete', {'id': id});

  Future<EngineSession> start({
    required String id,
    required String? projectorId,
    required int contextSize,
    required int threads,
    required int prefillThreads,
    required KvCacheFormat kvCacheFormat,
    bool useGpuPrefill = false,
    bool longContextTurbo = false,
    String codecSpec = 'full',
    int ramReserveGib = -1,
  }) async {
    final map = await _channel.invokeMapMethod<String, Object?>('start', {
      'id': id,
      'projector': projectorId,
      'context': contextSize,
      'threads': threads,
      'prefillThreads': prefillThreads,
      'kvCacheFormat': kvCacheFormat.name,
      'useGpuPrefill': useGpuPrefill,
      'longContextTurbo': longContextTurbo,
      'codecSpec': codecSpec,
      'ramReserveGib': ramReserveGib,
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
    return (
      available: map['available'] as int,
      total: map['total'] as int,
      model: map['model'] as int?,
      kind: map['kind'] as String?,
      loaded: map['loaded'] as bool,
      optimized: map['optimized'] as bool,
      cacheBytes: map['cacheBytes'] as int? ?? 0,
      cacheLimit: map['cacheLimit'] as int? ?? 0,
      thermalStatus: map['thermalStatus'] as int? ?? 0,
      thermalHeadroom: (map['thermalHeadroom'] as num?)?.toDouble(),
      ignoringBatteryOptimizations: map['ignoringBatteryOptimizations'] == true,
      quantaCoreIsa: (map['quantaCoreIsa'] as String?) ?? 'portable',
      swapUsed: (map['swapUsed'] as num?)?.toInt() ?? 0,
      vkLockedMib: (map['vkLockedMib'] as num?)?.toInt() ?? 0,
    );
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

  Future<String?> rotateApiKey() async {
    if (!isAndroid) return null;
    try {
      return await _channel.invokeMethod<String>('rotateApiKey');
    } on MissingPluginException {
      return null;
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

  Future<RemoteBridgeStatus> setWifiBridge(bool enabled) async {
    if (!isAndroid) return const RemoteBridgeStatus();
    try {
      final map = await _channel.invokeMapMethod<String, Object?>(
        'setWifiBridge',
        {'enabled': enabled},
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
