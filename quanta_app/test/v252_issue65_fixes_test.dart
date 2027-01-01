import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/domain/models/app_language.dart';
import 'package:quanta_app/domain/models/attachment.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:quanta_app/domain/models/exposure_policy.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';

class _MemPrefsStore extends PrefsStore {
  _MemPrefsStore([this._stored = const ChatSettings()]);
  ChatSettings _stored;

  @override
  Future<ChatSettings> load() async => _stored;

  @override
  Future<void> save(ChatSettings settings) async {
    _stored = settings;
  }
}

class _StubNativeEngine extends NativeEngine {
  @override
  Future<bool> available() async => false;

  @override
  Future<String?> chatDirectory() async => null;
}

class _RecordingLlamaClient extends LlamaClient {
  _RecordingLlamaClient({
    required this.onStream,
    this.modelId = 'MiniCPM5-15B-A2.5B-Tarkh-v2-L',
  });

  final Stream<ChatStreamEvent> Function(Map<String, dynamic> body, int callIdx)
      onStream;
  final String modelId;
  final List<Map<String, dynamic>> sentBodies = [];
  final List<List<Map<String, dynamic>>> prewarmMessages = [];

  @override
  Future<LlamaCapabilities?> fetchLlamaCapabilities(
    ExposurePolicy policy,
    String apiKey,
  ) async => const LlamaCapabilities(vision: true);

  @override
  Future<List<ServedModel>> fetchModels(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 6),
  }) async => [ServedModel(id: modelId, isLlamaCpp: true, vision: true)];

  @override
  Future<bool> prewarmKv(
    ExposurePolicy policy,
    String apiKey, {
    required List<Map<String, dynamic>> messages,
    bool openMediaPrefix = false,
    Duration? timeout,
  }) async {
    prewarmMessages.add(messages);
    return true;
  }

  @override
  Stream<ChatStreamEvent> streamCompletion({
    required ExposurePolicy policy,
    required String apiKey,
    required Map<String, dynamic> body,
    required http.Client requestClient,
  }) {
    final idx = sentBodies.length;
    sentBodies.add(body);
    return onStream(body, idx);
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('v2.5.2 Issue #65 fixes', () {
    test('Continue after <think> truncation resumes in-place with reasoning_content', () async {
      final client = _RecordingLlamaClient(
        onStream: (body, idx) async* {
          if (idx == 0) {
            yield const ChatStreamEvent(
              reasoningDelta: 'Step 1: design SVG cat chasing laser dot.',
              finishReason: 'length',
              tokens: 4096,
              promptTokens: 173,
            );
          } else {
            yield const ChatStreamEvent(
              contentDelta: '<svg><circle id="laser"/></svg>',
              finishReason: 'stop',
              tokens: 42,
              promptTokens: 4270,
              cachedPromptTokens: 4268,
            );
          }
        },
      );
      final vm = ChatViewModel(
        client: client,
        prefsStore: _MemPrefsStore(
          const ChatSettings(
            host: '127.0.0.1',
            port: 8080,
            think: true,
            maxTokens: 2048,
          ),
        ),
        nativeEngine: _StubNativeEngine(),
      );
      await vm.init();

      await vm.sendMessage('Make an animated HTML cat chasing a laser dot');
      expect(vm.canContinueLast, isTrue);
      expect(vm.messages.last.text, isEmpty);
      expect(vm.messages.last.reasoning, contains('design SVG cat'));

      final continued = await vm.continueLastResponse();
      expect(continued, isTrue);
      expect(client.sentBodies.length, 2);

      final contReq = client.sentBodies[1];
      expect(contReq['continue_final_message'], isTrue);
      expect(contReq['add_generation_prompt'], isFalse);
      final msgs = (contReq['messages'] as List).cast<Map<String, dynamic>>();
      expect(msgs.length, greaterThanOrEqualTo(2));
      expect(msgs[msgs.length - 2]['role'], 'user');
      expect(msgs.last['role'], 'assistant');
      expect(msgs.last['content'], '');
      expect(
        msgs.last['reasoning_content'],
        'Step 1: design SVG cat chasing laser dot.',
      );
      expect(vm.messages.last.text, '<svg><circle id="laser"/></svg>');
      expect(vm.messages.last.reasoning, contains('design SVG cat'));
      expect(vm.messages.last.cachedTokens, 4268);
    });

    test('Photo-started chat keeps pos-0 system prompt invariant across prewarm, captionless send, and text follow-up', () async {
      final client = _RecordingLlamaClient(
        onStream: (body, idx) async* {
          yield ChatStreamEvent(
            contentDelta: 'Answer $idx',
            finishReason: 'stop',
            tokens: 5,
          );
        },
      );
      final vm = ChatViewModel(
        client: client,
        prefsStore: _MemPrefsStore(
          const ChatSettings(
            host: '127.0.0.1',
            port: 8080,
            language: AppLanguage.en,
          ),
        ),
        nativeEngine: _StubNativeEngine(),
      );
      await vm.init();

      final img = QuantaAttachment.fromImageBytes(
        name: 'photo1.jpg',
        mime: 'image/jpeg',
        bytes: Uint8List.fromList([0xff, 0xd8, 0xff, 0xd9]),
      );
      vm.addAttachment(img);
      await Future<void>.delayed(const Duration(milliseconds: 20));
      // Send Turn 1 WITHOUT caption (previously flipped enforceUiLang to true -> cache=0!)
      await vm.sendMessage('');
      // Send Turn 2 text-only follow-up (previously flipped enforceUiLang to true -> cache=0!)
      await vm.sendMessage('What color is the top corner?');

      expect(client.prewarmMessages, isNotEmpty);
      expect(client.sentBodies.length, 2);

      String systemOf(List<Map<String, dynamic>> msgs) =>
          msgs.first['role'] == 'system' ? (msgs.first['content'] as String) : '';

      final prewarmSys = systemOf(client.prewarmMessages.first);
      final turn1Sys = systemOf(
        (client.sentBodies[0]['messages'] as List).cast<Map<String, dynamic>>(),
      );
      final turn2Sys = systemOf(
        (client.sentBodies[1]['messages'] as List).cast<Map<String, dynamic>>(),
      );
      expect(turn1Sys, prewarmSys);
      expect(turn2Sys, prewarmSys);
      expect(turn1Sys, isNot(contains('Always respond in English')));
    });

    test('Qwen4 Auto presence_penalty activates on Qwen4 and stays 0 on MiniCPM', () async {
      final qwenClient = _RecordingLlamaClient(
        modelId: 'Qwen4-35B-A3B-Tarkh-v2.1',
        onStream: (body, idx) async* {
          yield const ChatStreamEvent(contentDelta: 'ok', finishReason: 'stop');
        },
      );
      final qwenVm = ChatViewModel(
        client: qwenClient,
        prefsStore: _MemPrefsStore(
          const ChatSettings(
            host: '127.0.0.1',
            port: 8080,
            think: true,
            temperature: 0.6,
          ),
        ),
        nativeEngine: _StubNativeEngine(),
      );
      await qwenVm.init();
      expect(qwenVm.requestSettings.presencePenalty, 1.0);

      qwenVm.updateSettings(qwenVm.settings.copyWith(think: false));
      expect(qwenVm.requestSettings.presencePenalty, 0.6);

      qwenVm.updateSettings(qwenVm.settings.copyWith(presencePenalty: 0.0));
      expect(qwenVm.requestSettings.presencePenalty, 0.0);

      final cpmClient = _RecordingLlamaClient(
        modelId: 'MiniCPM5-15B-A2.5B-Tarkh-v2-L',
        onStream: (body, idx) async* {
          yield const ChatStreamEvent(contentDelta: 'ok', finishReason: 'stop');
        },
      );
      final cpmVm = ChatViewModel(
        client: cpmClient,
        prefsStore: _MemPrefsStore(
          const ChatSettings(
            host: '127.0.0.1',
            port: 8080,
            think: true,
            temperature: 0.6,
          ),
        ),
        nativeEngine: _StubNativeEngine(),
      );
      await cpmVm.init();
      expect(cpmVm.requestSettings.presencePenalty, 0.0);
    });
  });
}
