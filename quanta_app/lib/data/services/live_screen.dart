import 'package:flutter/services.dart';

typedef LiveScreenSession = ({
  int width,
  int height,
  bool overlayVisible,
});

/// Native Android live screen-sharing bridge (`dev.quanta/live_screen`) backed by
/// `MediaProjection` + `VirtualDisplay` + `ScreenShareService` (`mediaProjection|microphone`)
/// and the compact vertically draggable Swiss-monochrome floating overlay (<= 20% height).
class LiveScreen {
  const LiveScreen();

  static const _channel = MethodChannel('dev.quanta/live_screen');

  void listen({
    void Function(double sceneDelta)? onSceneChange,
    void Function(double sceneDelta)? onSceneStabilized,
    void Function(String reason)? onStopped,
    VoidCallback? onOverlayReturnToApp,
    VoidCallback? onOverlayMicOrInterrupt,
  }) {
    final hasAny = onSceneChange != null ||
        onSceneStabilized != null ||
        onStopped != null ||
        onOverlayReturnToApp != null ||
        onOverlayMicOrInterrupt != null;
    _channel.setMethodCallHandler(
      !hasAny
          ? null
          : (call) async {
              final data =
                  call.arguments is Map ? call.arguments as Map : const {};
              switch (call.method) {
                case 'sceneStabilized':
                  final delta = ((data['delta'] as num?)?.toDouble() ?? 0.0)
                      .clamp(0.0, 1.0);
                  onSceneStabilized?.call(delta);
                  onSceneChange?.call(delta);
                case 'sceneChange':
                  final delta = ((data['delta'] as num?)?.toDouble() ?? 0.0)
                      .clamp(0.0, 1.0);
                  if (data['stabilized'] == true) {
                    onSceneStabilized?.call(delta);
                  }
                  onSceneChange?.call(delta);
                case 'stopped':
                  final reason = (data['reason'] as String?) ?? 'system';
                  onStopped?.call(reason);
                case 'overlayReturnToApp':
                  onOverlayReturnToApp?.call();
                case 'overlayMicOrInterrupt':
                  onOverlayMicOrInterrupt?.call();
              }
            },
    );
  }

  Future<bool> isSupported() async {
    try {
      return await _channel.invokeMethod<bool>('isSupported') ?? false;
    } catch (_) {
      return false;
    }
  }

  Future<bool> isActive() async {
    try {
      return await _channel.invokeMethod<bool>('isActive') ?? false;
    } catch (_) {
      return false;
    }
  }

  Future<bool> canDrawOverlays() async {
    try {
      return await _channel.invokeMethod<bool>('canDrawOverlays') ?? false;
    } catch (_) {
      return false;
    }
  }

  Future<bool> requestOverlayPermission() async {
    try {
      return await _channel.invokeMethod<bool>('requestOverlayPermission') ??
          false;
    } catch (_) {
      return false;
    }
  }

  Future<LiveScreenSession?> start({
    bool minimizeToBackground = true,
    String language = 'en',
  }) async {
    final raw = await _channel.invokeMethod<Object?>('start', {
      'minimizeToBackground': minimizeToBackground,
      'language': language,
    });
    return _parseSession(raw);
  }

  Future<bool> minimizeApp() async {
    try {
      return await _channel.invokeMethod<bool>('minimizeApp') ?? false;
    } catch (_) {
      return false;
    }
  }

  Future<Uint8List?> captureFrame({int maxDim = 784, int quality = 88}) async {
    try {
      return await _channel.invokeMethod<Uint8List>('captureFrame', {
        'maxDim': maxDim,
        'quality': quality,
      });
    } catch (_) {
      return null;
    }
  }

  Future<void> updateOverlay({
    required String phase,
    required String subtitle,
    required String userTranscript,
    required bool muted,
    required double audioLevel,
    String? language,
    String? searchStatus,
    List<Map<String, String>> sources = const [],
  }) async {
    try {
      await _channel.invokeMethod<void>('updateOverlay', {
        'phase': phase,
        'subtitle': subtitle,
        'userTranscript': userTranscript,
        'muted': muted,
        'audioLevel': audioLevel.clamp(0.0, 1.0),
        'language': ?language,
        'searchStatus': ?searchStatus,
        'sources': sources,
      });
    } catch (_) {}
  }

  Future<void> stop({String reason = 'user'}) async {
    try {
      await _channel.invokeMethod<void>('stop', {'reason': reason});
    } catch (_) {}
  }

  static LiveScreenSession? _parseSession(Object? raw) {
    if (raw is! Map) return null;
    if (raw['active'] != true) return null;
    return (
      width: (raw['width'] as num?)?.toInt() ?? 540,
      height: (raw['height'] as num?)?.toInt() ?? 1024,
      overlayVisible: raw['overlayVisible'] == true,
    );
  }
}
