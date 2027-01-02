import 'package:flutter/services.dart';

typedef SpeechUpdate = ({int id, String? text, String? error, bool finished});

class NeuralSttStatus {
  const NeuralSttStatus({
    this.installed = false,
    this.downloading = false,
    this.progress = 0.0,
    this.status = 'idle',
    this.sizeMb = 215,
    this.languages = const [
      'en', 'zh', 'zh-Hant', 'ja', 'ko', 'fr', 'es', 'pt',
      'ru', 'de', 'it', 'vi', 'id', 'th', 'hi', 'ar',
    ],
    this.modelName = 'Whisper Small Q4/INT8 (All 16 langs)',
    this.tier = 'small',
    this.activeSource,
  });

  static const empty = NeuralSttStatus();

  final bool installed;
  final bool downloading;
  final double progress;
  final String status;
  final int sizeMb;
  final List<String> languages;
  final String modelName;
  final String tier;
  final String? activeSource;

  bool supportsLanguageCode(String code) {
    final cleaned = code.trim().replaceAll('_', '-');
    if (languages.contains(cleaned)) return true;
    final base = cleaned.split('-').first.toLowerCase();
    return languages.any((l) => l.toLowerCase() == base || l.toLowerCase().startsWith('$base-'));
  }

  NeuralSttStatus copyWith({
    bool? installed,
    bool? downloading,
    double? progress,
    String? status,
    int? sizeMb,
    List<String>? languages,
    String? modelName,
    String? tier,
    String? activeSource,
  }) =>
      NeuralSttStatus(
        installed: installed ?? this.installed,
        downloading: downloading ?? this.downloading,
        progress: progress ?? this.progress,
        status: status ?? this.status,
        sizeMb: sizeMb ?? this.sizeMb,
        languages: languages ?? this.languages,
        modelName: modelName ?? this.modelName,
        tier: tier ?? this.tier,
        activeSource: activeSource ?? this.activeSource,
      );

  factory NeuralSttStatus.fromMap(Map<Object?, Object?>? map) {
    if (map == null) return empty;
    final rawLangs = map['languages'];
    final langs = rawLangs is List
        ? rawLangs.map((e) => e.toString()).toList(growable: false)
        : empty.languages;
    return NeuralSttStatus(
      installed: map['installed'] == true,
      downloading: map['downloading'] == true,
      progress: (map['progress'] as num?)?.toDouble() ?? 0.0,
      status: (map['status'] as String?) ?? 'idle',
      sizeMb: (map['sizeMb'] as num?)?.toInt() ?? 215,
      languages: langs,
      modelName:
          (map['modelName'] as String?) ?? 'Whisper Small Q4/INT8 (All 16 langs)',
      tier: (map['tier'] as String?) ?? 'small',
      activeSource: map['activeSource'] as String?,
    );
  }
}

class SpeechInput {
  const SpeechInput();

  static const _channel = MethodChannel('dev.quanta/speech_input');
  static void Function(SpeechUpdate)? _activeCallback;

  void listen(
    void Function(SpeechUpdate)? callback, {
    void Function(SpeechUpdate)? onlyIfCurrent,
    void Function(int id, double level)? onRms,
    void Function(int id, String message)? onNotice,
    void Function(
      double progress,
      String status,
      bool installed,
      String? activeSource,
    )?
    onSttPackProgress,
  }) {
    final clearing = callback == null &&
        onRms == null &&
        onNotice == null &&
        onSttPackProgress == null;
    if (clearing && onlyIfCurrent != null && _activeCallback != onlyIfCurrent) {
      // Another screen (e.g. ChatScreen after VoiceCallScreen pop) already owns
      // the channel listener; do NOT clobber its active callback during dispose()!
      return;
    }
    _activeCallback = clearing ? null : callback;
    _channel.setMethodCallHandler(
      clearing
          ? null
          : (call) async {
              if (call.method == 'rms') {
                if (onRms == null) return;
                final data = call.arguments as Map;
                final id = data['id'] as int? ?? 0;
                final level = (data['level'] as num?)?.toDouble() ?? 0.0;
                onRms(id, level.clamp(0.0, 1.0));
                return;
              }
              if (call.method == 'notice') {
                if (onNotice == null) return;
                final data = call.arguments as Map;
                final id = data['id'] as int? ?? 0;
                final msg = (data['message'] as String?)?.trim() ?? '';
                if (msg.isNotEmpty) onNotice(id, msg);
                return;
              }
              if (call.method == 'sttPackProgress') {
                if (onSttPackProgress == null) return;
                final data = call.arguments as Map;
                onSttPackProgress(
                  (data['progress'] as num?)?.toDouble() ?? 0.0,
                  (data['status'] as String?) ?? 'idle',
                  data['installed'] == true,
                  data['activeSource'] as String?,
                );
                return;
              }
              if (callback == null) return;
              if (call.method != 'partial' && call.method != 'finished') return;
              final data = call.arguments as Map;
              callback((
                id: data['id'] as int,
                text: data['text'] as String?,
                error: data['error'] as String?,
                finished: call.method == 'finished',
              ));
            },
    );
  }

  Future<void> start(int id, String language, {bool autoFinish = false}) =>
      _channel.invokeMethod<void>('start', {
        'id': id,
        'language': language,
        'autoFinish': autoFinish,
      });

  Future<void> stop() => _channel.invokeMethod<void>('stop');

  Future<void> cancel() => _channel.invokeMethod<void>('cancel');

  Future<bool> openAppSettings() async {
    try {
      return await _channel.invokeMethod<bool>('openAppSettings') ?? false;
    } catch (_) {
      return false;
    }
  }

  Future<NeuralSttStatus> getNeuralSttStatus() async {
    try {
      final res =
          await _channel.invokeMapMethod<Object?, Object?>('getNeuralSttStatus');
      return NeuralSttStatus.fromMap(res);
    } catch (_) {
      return NeuralSttStatus.empty;
    }
  }

  Future<NeuralSttStatus> downloadNeuralStt() async {
    try {
      final res =
          await _channel.invokeMapMethod<Object?, Object?>('downloadNeuralStt');
      return NeuralSttStatus.fromMap(res);
    } catch (_) {
      return NeuralSttStatus.empty;
    }
  }

  Future<NeuralSttStatus> cancelNeuralSttDownload() async {
    try {
      final res = await _channel
          .invokeMapMethod<Object?, Object?>('cancelNeuralSttDownload');
      return NeuralSttStatus.fromMap(res);
    } catch (_) {
      return NeuralSttStatus.empty;
    }
  }

  Future<NeuralSttStatus> deleteNeuralStt() async {
    try {
      final res =
          await _channel.invokeMapMethod<Object?, Object?>('deleteNeuralStt');
      return NeuralSttStatus.fromMap(res);
    } catch (_) {
      return NeuralSttStatus.empty;
    }
  }

  Future<void> setNeuralSttKeepWarm(bool warm) async {
    try {
      await _channel
          .invokeMethod<void>('setNeuralSttKeepWarm', {'warm': warm});
    } catch (_) {}
  }
}
