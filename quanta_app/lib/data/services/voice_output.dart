import 'package:flutter/services.dart';

typedef VoiceOutputEvent = ({
  String type, // 'start' | 'done' | 'level' | 'pulse' | 'packProgress' | 'bargeIn' | 'bargeInPartial' | 'duckState'
  String id,
  double level,
  bool error,
  bool cancelled,
  bool preview,
  double progress,
  double downloadedMb,
  double totalMb,
  String status,
  bool installed,
  String mode, // 'audioOnly' | 'interrupt' | 'continuation' (for bargeIn)
  String word,
  String transcript,
  bool ducked,
  String? activeSource,
});

class NeuralVoicePreset {
  const NeuralVoicePreset({
    required this.id,
    required this.name,
    required this.gender,
    required this.style,
  });

  final String id;
  final String name;
  final String gender;
  final String style;

  factory NeuralVoicePreset.fromMap(Map<Object?, Object?> m) => NeuralVoicePreset(
        id: (m['id'] as String?) ?? 'F1',
        name: (m['name'] as String?) ?? 'Clara',
        gender: (m['gender'] as String?) ?? 'female',
        style: (m['style'] as String?) ?? 'Warm & clear',
      );
}

class VoicePackStatus {
  const VoicePackStatus({
    required this.installed,
    required this.downloading,
    required this.progress,
    required this.status,
    required this.sizeMb,
    required this.installedMb,
    required this.voiceId,
    required this.voices,
    this.activeSource,
  });

  final bool installed;
  final bool downloading;
  final double progress;
  final String status;
  final int sizeMb;
  final double installedMb;
  final String voiceId;
  final List<NeuralVoicePreset> voices;
  final String? activeSource;

  static const defaultVoices = <NeuralVoicePreset>[
    NeuralVoicePreset(id: 'F1', name: 'Clara', gender: 'female', style: 'Warm & clear'),
    NeuralVoicePreset(id: 'F2', name: 'Maya', gender: 'female', style: 'Bright & natural'),
    NeuralVoicePreset(id: 'F3', name: 'Elena', gender: 'female', style: 'Calm & studio'),
    NeuralVoicePreset(id: 'F4', name: 'Sofia', gender: 'female', style: 'Expressive'),
    NeuralVoicePreset(id: 'F5', name: 'Nora', gender: 'female', style: 'Soft & crisp'),
    NeuralVoicePreset(id: 'M1', name: 'Lucas', gender: 'male', style: 'Balanced & clear'),
    NeuralVoicePreset(id: 'M2', name: 'Marcus', gender: 'male', style: 'Deep & calm'),
    NeuralVoicePreset(id: 'M3', name: 'Hugo', gender: 'male', style: 'Dynamic'),
    NeuralVoicePreset(id: 'M4', name: 'Leo', gender: 'male', style: 'Conversational'),
    NeuralVoicePreset(id: 'M5', name: 'Adam', gender: 'male', style: 'Studio narrator'),
  ];

  static const empty = VoicePackStatus(
    installed: false,
    downloading: false,
    progress: 0.0,
    status: '',
    sizeMb: 138,
    installedMb: 0.0,
    voiceId: 'F1',
    voices: defaultVoices,
  );

  factory VoicePackStatus.fromMap(Map<Object?, Object?> m) {
    final rawVoices = m['voices'];
    final parsedVoices = rawVoices is List
        ? rawVoices
            .whereType<Map<Object?, Object?>>()
            .map(NeuralVoicePreset.fromMap)
            .toList(growable: false)
        : defaultVoices;
    return VoicePackStatus(
      installed: m['installed'] == true,
      downloading: m['downloading'] == true,
      progress: ((m['progress'] as num?)?.toDouble() ?? 0.0).clamp(0.0, 1.0),
      status: (m['status'] as String?) ?? '',
      sizeMb: (m['sizeMb'] as num?)?.toInt() ?? 138,
      installedMb: (m['installedMb'] as num?)?.toDouble() ?? 0.0,
      voiceId: (m['voiceId'] as String?) ?? 'F1',
      voices: parsedVoices.isEmpty ? defaultVoices : parsedVoices,
      activeSource: m['activeSource'] as String?,
    );
  }

  VoicePackStatus copyWith({
    bool? installed,
    bool? downloading,
    double? progress,
    String? status,
    String? voiceId,
    String? activeSource,
  }) => VoicePackStatus(
        installed: installed ?? this.installed,
        downloading: downloading ?? this.downloading,
        progress: progress ?? this.progress,
        status: status ?? this.status,
        sizeMb: sizeMb,
        installedMb: installedMb,
        voiceId: voiceId ?? this.voiceId,
        voices: voices,
        activeSource: activeSource ?? this.activeSource,
      );

  NeuralVoicePreset get activePreset => voices.firstWhere(
        (v) => v.id.toLowerCase() == voiceId.toLowerCase(),
        orElse: () => voices.first,
      );
}

/// Native speech playback bridge (`dev.quanta/voice_output`):
/// - Offline Supertonic 3 ONNX studio voices (10 voices, 31 languages, 44.1 kHz)
/// - Automatic Android Google Neural TTS fallback
/// - Raw 16-bit PCM AudioTrack streaming (e.g. 24 kHz MiniCPM-o 5.5 Token2Wav)
class VoiceOutput {
  const VoiceOutput();

  static const _channel = MethodChannel('dev.quanta/voice_output');
  static void Function(VoiceOutputEvent)? _activeCallback;

  void listen(
    void Function(VoiceOutputEvent)? callback, {
    void Function(VoiceOutputEvent)? onlyIfCurrent,
  }) {
    if (callback == null &&
        onlyIfCurrent != null &&
        _activeCallback != onlyIfCurrent) {
      return;
    }
    _activeCallback = callback;
    _channel.setMethodCallHandler(
      callback == null
          ? null
          : (call) async {
              final data = call.arguments is Map ? call.arguments as Map : const {};
              callback((
                type: call.method,
                id: (data['id'] as String?) ?? '',
                level: ((data['level'] as num?)?.toDouble() ?? 0.0).clamp(0.0, 1.0),
                error: data['error'] == true,
                cancelled: data['cancelled'] == true,
                preview: data['preview'] == true,
                progress: ((data['progress'] as num?)?.toDouble() ?? 0.0).clamp(0.0, 1.0),
                downloadedMb: (data['downloadedMb'] as num?)?.toDouble() ?? 0.0,
                totalMb: (data['totalMb'] as num?)?.toDouble() ?? 138.0,
                status: (data['status'] as String?) ?? '',
                installed: data['installed'] == true,
                mode: (data['mode'] as String?) ?? '',
                word: (data['word'] as String?) ?? '',
                transcript: (data['transcript'] as String?) ??
                    (data['text'] as String?) ??
                    '',
                ducked: data['ducked'] == true,
                activeSource: data['activeSource'] as String?,
              ));
            },
    );
  }

  Future<bool> init() async {
    try {
      return await _channel.invokeMethod<bool>('init') ?? false;
    } catch (_) {
      return false;
    }
  }

  Future<bool> getSpeakerphone() async {
    try {
      return await _channel.invokeMethod<bool>('getSpeakerphone') ?? true;
    } catch (_) {
      return true;
    }
  }

  Future<bool> setSpeakerphone(bool enabled) async {
    try {
      return await _channel.invokeMethod<bool>('setSpeakerphone', {
            'enabled': enabled,
          }) ??
          enabled;
    } catch (_) {
      return enabled;
    }
  }

  Future<VoicePackStatus> getVoicePackStatus() async {
    try {
      final raw = await _channel.invokeMethod<Object?>('voicePackStatus');
      if (raw is Map<Object?, Object?>) {
        return VoicePackStatus.fromMap(raw);
      }
      return VoicePackStatus.empty;
    } catch (_) {
      return VoicePackStatus.empty;
    }
  }

  Future<VoicePackStatus> setVoice(String voiceId) async {
    try {
      final raw = await _channel.invokeMethod<Object?>('setVoice', {
        'voiceId': voiceId,
      });
      if (raw is Map<Object?, Object?>) {
        return VoicePackStatus.fromMap(raw);
      }
      return VoicePackStatus.empty.copyWith(voiceId: voiceId);
    } catch (_) {
      return VoicePackStatus.empty.copyWith(voiceId: voiceId);
    }
  }

  Future<bool> downloadVoicePack() async {
    try {
      return await _channel.invokeMethod<bool>('downloadVoicePack') ?? false;
    } catch (_) {
      return false;
    }
  }

  Future<void> cancelVoicePackDownload() async {
    try {
      await _channel.invokeMethod<void>('cancelVoicePackDownload');
    } catch (_) {}
  }

  Future<VoicePackStatus> deleteVoicePack() async {
    try {
      final raw = await _channel.invokeMethod<Object?>('deleteVoicePack');
      if (raw is Map<Object?, Object?>) {
        return VoicePackStatus.fromMap(raw);
      }
      return VoicePackStatus.empty;
    } catch (_) {
      return VoicePackStatus.empty;
    }
  }

  Future<bool> previewVoice(String voiceId, {required String language}) async {
    try {
      return await _channel.invokeMethod<bool>('previewVoice', {
            'voiceId': voiceId,
            'language': language,
          }) ??
          false;
    } catch (_) {
      return false;
    }
  }

  Future<bool> speak(
    String text, {
    required String language,
    double rate = 1.04,
    bool flush = false,
    bool allowBargeIn = false,
  }) async {
    final clean = text.trim();
    if (clean.isEmpty) return false;
    try {
      return await _channel.invokeMethod<bool>('speak', {
            'text': clean,
            'language': language,
            'rate': rate,
            'flush': flush,
            'allowBargeIn': allowBargeIn,
          }) ??
          false;
    } catch (_) {
      return false;
    }
  }

  Future<bool> playPcm(Uint8List pcm16, {int sampleRate = 24000}) async {
    if (pcm16.length < 2) return false;
    try {
      return await _channel.invokeMethod<bool>('playPcm', {
            'pcm': pcm16,
            'sampleRate': sampleRate,
          }) ??
          false;
    } catch (_) {
      return false;
    }
  }

  Future<void> startThinkingBargeIn({String? language}) async {
    try {
      await _channel.invokeMethod<void>('startThinkingBargeIn', {
        if (language != null && language.isNotEmpty) 'language': language,
      });
    } catch (_) {}
  }

  Future<void> stopBargeIn() async {
    try {
      await _channel.invokeMethod<void>('stopBargeIn');
    } catch (_) {}
  }

  Future<bool> setDucking(bool ducked) async {
    try {
      return await _channel.invokeMethod<bool>('setDucking', {
            'ducked': ducked,
          }) ??
          ducked;
    } catch (_) {
      return ducked;
    }
  }

  Future<void> stop() async {
    try {
      await _channel.invokeMethod<void>('stop');
    } catch (_) {}
  }

  Future<void> releaseSessions() async {
    try {
      await _channel.invokeMethod<void>('releaseSessions');
    } catch (_) {}
  }
}
