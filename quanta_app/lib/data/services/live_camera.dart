import 'package:flutter/services.dart';

typedef LiveCameraSession = ({
  int textureId,
  int width,
  int height,
  String facing,
  int sensorOrientation,
  bool mirrorPreview,
});

/// Native Android Camera2 / iOS AVCaptureSession GPU-texture live video stream
/// (`dev.quanta/live_camera`) for Tarkh Voice Live Vision.
class LiveCamera {
  const LiveCamera();

  static const _channel = MethodChannel('dev.quanta/live_camera');

  void listen(
    void Function(double sceneDelta)? onSceneChange, {
    void Function(double sceneDelta)? onSceneStabilized,
  }) {
    _channel.setMethodCallHandler(
      onSceneChange == null && onSceneStabilized == null
          ? null
          : (call) async {
              final data =
                  call.arguments is Map ? call.arguments as Map : const {};
              final delta =
                  ((data['delta'] as num?)?.toDouble() ?? 0.0).clamp(0.0, 1.0);
              if (call.method == 'sceneStabilized') {
                onSceneStabilized?.call(delta);
                onSceneChange?.call(delta);
              } else if (call.method == 'sceneChange') {
                if (data['stabilized'] == true) {
                  onSceneStabilized?.call(delta);
                }
                onSceneChange?.call(delta);
              }
            },
    );
  }

  Future<LiveCameraSession?> start({String facing = 'back'}) async {
    final raw = await _channel.invokeMethod<Object?>('start', {
      'facing': facing,
    });
    return _parseSession(raw);
  }

  Future<LiveCameraSession?> switchCamera() async {
    final raw = await _channel.invokeMethod<Object?>('switchCamera');
    return _parseSession(raw);
  }

  Future<Uint8List?> captureFrame({int maxDim = 336, int quality = 84}) async {
    try {
      return await _channel.invokeMethod<Uint8List>('captureFrame', {
        'maxDim': maxDim,
        'quality': quality,
      });
    } catch (_) {
      return null;
    }
  }

  Future<void> stop() async {
    try {
      await _channel.invokeMethod<void>('stop');
    } catch (_) {}
  }

  static LiveCameraSession? _parseSession(Object? raw) {
    if (raw is! Map) return null;
    final id = (raw['textureId'] as num?)?.toInt();
    if (id == null || id < 0) return null;
    return (
      textureId: id,
      width: (raw['width'] as num?)?.toInt() ?? 480,
      height: (raw['height'] as num?)?.toInt() ?? 640,
      facing: (raw['facing'] as String?) ?? 'back',
      sensorOrientation: (raw['sensorOrientation'] as num?)?.toInt() ?? 0,
      mirrorPreview: raw['mirrorPreview'] == true,
    );
  }
}
