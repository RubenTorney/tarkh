import 'package:flutter/services.dart';

typedef SpeechUpdate = ({int id, String? text, String? error, bool finished});

class SpeechInput {
  const SpeechInput();

  static const _channel = MethodChannel('dev.quanta/speech_input');

  void listen(void Function(SpeechUpdate)? callback) {
    _channel.setMethodCallHandler(
      callback == null
          ? null
          : (call) async {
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

  Future<void> start(int id, String language) =>
      _channel.invokeMethod<void>('start', {'id': id, 'language': language});

  Future<void> stop() => _channel.invokeMethod<void>('stop');

  Future<void> cancel() => _channel.invokeMethod<void>('cancel');
}
