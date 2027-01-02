import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:quanta_app/domain/models/exposure_policy.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';
import 'package:shared_preferences/shared_preferences.dart';

class _MemPrefs extends PrefsStore {
  _MemPrefs([this._stored = const ChatSettings()]);
  ChatSettings _stored;

  @override
  Future<ChatSettings> load() async => _stored;

  @override
  Future<void> save(ChatSettings settings) async {
    _stored = settings;
  }
}

class _StubEngine extends NativeEngine {
  @override
  Future<bool> available() async => false;

  @override
  Future<String?> chatDirectory() async => null;
}

class _CaptureClient extends LlamaClient {
  final List<Map<String, dynamic>> bodies = [];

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
  }) async => [
    const ServedModel(id: 'MiniCPM-o-5_5-Tarkh-v2-M', isLlamaCpp: true),
  ];

  @override
  Stream<ChatStreamEvent> streamCompletion({
    required ExposurePolicy policy,
    required String apiKey,
    required Map<String, dynamic> body,
    required http.Client requestClient,
  }) async* {
    bodies.add(body);
    yield const ChatStreamEvent(
      contentDelta: 'OK',
      finishReason: 'stop',
      tokens: 2,
    );
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('v2.5.3 Hard Thinking Budget', () {
    test('Auto thinking budget reserves >= 25% of maxTokens for final answer', () async {
      final client = _CaptureClient();
      final vm = ChatViewModel(
        client: client,
        prefsStore: _MemPrefs(
          const ChatSettings(
            host: '127.0.0.1',
            port: 8080,
            think: true,
            maxTokens: 4096,
            thinkingBudget: -1, // Auto
          ),
        ),
        nativeEngine: _StubEngine(),
      );
      await vm.init();
      await vm.sendMessage('Explain QoS in 3 bullet points');
      expect(client.bodies, hasLength(1));
      expect(client.bodies.first['thinking_budget'], 3072);
    });

    test('Explicit 512 budget sends exact thinking_budget=512; Unlimited (0) omits field', () async {
      final client = _CaptureClient();
      final vm = ChatViewModel(
        client: client,
        prefsStore: _MemPrefs(
          const ChatSettings(
            host: '127.0.0.1',
            port: 8080,
            think: true,
            maxTokens: 4096,
            thinkingBudget: 512,
          ),
        ),
        nativeEngine: _StubEngine(),
      );
      await vm.init();
      await vm.sendMessage('Fast check');
      expect(client.bodies.last['thinking_budget'], 512);

      vm.updateSettings(vm.settings.copyWith(thinkingBudget: 0));
      await vm.sendMessage('Unlimited check');
      expect(client.bodies.last.containsKey('thinking_budget'), isFalse);

      vm.updateSettings(vm.settings.copyWith(think: false, thinkingBudget: 1024));
      await vm.sendMessage('Think OFF check');
      expect(client.bodies.last.containsKey('thinking_budget'), isFalse);
    });

    test('resolveAutoThinkingBudget always reserves >= 25% even for small maxTokens', () {
      expect(ChatSettings.resolveAutoThinkingBudget(256), 192);
      expect(ChatSettings.resolveAutoThinkingBudget(512), 384);
      expect(ChatSettings.resolveAutoThinkingBudget(1024), 768);
      expect(ChatSettings.resolveAutoThinkingBudget(4096), 3072);
      expect(ChatSettings.resolveAutoThinkingBudget(8192), 4096);
    });

    test('buildChatRequest omits thinking_budget on disableThink or effort=none', () {
      const base = ChatSettings(
        host: '127.0.0.1',
        port: 8080,
        think: true,
        effort: 'high',
        maxTokens: 4096,
        thinkingBudget: 1024,
      );
      final normal = buildChatRequest(
        settings: base,
        text: 'Hi',
        stream: true,
      );
      expect(normal['thinking_budget'], 1024);

      final suppressedUtility = buildChatRequest(
        settings: base,
        text: 'Summarize title',
        stream: false,
        disableThink: true,
      );
      expect(suppressedUtility.containsKey('thinking_budget'), isFalse);

      final effortNone = buildChatRequest(
        settings: base.copyWith(effort: 'none'),
        text: 'Hi',
        stream: true,
      );
      expect(effortNone.containsKey('thinking_budget'), isFalse);
    });

    test('PrefsStore persists thinkingBudget round-trip across reloads', () async {
      SharedPreferences.setMockInitialValues({});
      final store = PrefsStore();
      await store.save(const ChatSettings(thinkingBudget: 2048));
      final loaded = await store.load();
      expect(loaded.thinkingBudget, 2048);

      await store.save(const ChatSettings(thinkingBudget: 0));
      final unlimited = await store.load();
      expect(unlimited.thinkingBudget, 0);
    });
  });

  group('v2.5.3 Live Vision Gating & Historical Image Strip', () {
    test('sanitizeHistoryForNewTurn strips image_url when stripHistoricalImages is true (<4 and >=4 turns)', () {
      final shortHist = <Map<String, dynamic>>[
        {
          'role': 'user',
          'content': [
            {'type': 'text', 'text': 'What is drawn here?'},
            {
              'type': 'image_url',
              'image_url': {'url': 'data:image/jpeg;base64,AAAA', 'detail': 'medium'},
            },
          ],
        },
        {'role': 'assistant', 'content': 'A blue triangle.'},
      ];

      final kept = ChatViewModel.sanitizeHistoryForNewTurn(
        shortHist,
        hasNewImage: false,
      );
      expect(kept.first['content'], isA<List>());

      final stripped = ChatViewModel.sanitizeHistoryForNewTurn(
        shortHist,
        hasNewImage: false,
        stripHistoricalImages: true,
      );
      expect(stripped.first['content'], 'What is drawn here?');
      expect(stripped[1]['content'], 'A blue triangle.');

      final captionless = <Map<String, dynamic>>[
        {
          'role': 'user',
          'content': [
            {
              'type': 'image_url',
              'image_url': {'url': 'data:image/jpeg;base64,BBBB', 'detail': 'low'},
            },
          ],
        },
        {'role': 'assistant', 'content': 'Looks like a desk.'},
        {'role': 'user', 'content': 'Thanks'},
        {'role': 'assistant', 'content': 'You are welcome.'},
      ];
      final strippedLong = ChatViewModel.sanitizeHistoryForNewTurn(
        captionless,
        hasNewImage: false,
        stripHistoricalImages: true,
      );
      expect(strippedLong.first['content'], '[Previous image]');
      expect(strippedLong.length, 4);
    });

    test('LocalModel.supportsQuantaCoreVision is true only for native-vision Qwen4 and MiniCPM-o models', () {
      LocalModel mk(String name) => LocalModel(
        id: name,
        name: name,
        bytes: 1024 * 1024,
        isProjector: false,
        parts: 1,
      );
      expect(mk('Qwen4-35B-A3B-Tarkh-v2-M.tarkh').supportsQuantaCoreVision, isTrue);
      expect(mk('MiniCPM-o-5_5-Tarkh-v2-M.tarkh').supportsQuantaCoreVision, isTrue);
      expect(mk('MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh').supportsQuantaCoreVision, isFalse);
      expect(mk('Inkling-2-Mini-Abliterated-Tarkh-v2.tarkh').supportsQuantaCoreVision, isFalse);
      expect(mk('Llama-3.2-Vision-11B-Q4_K_M.gguf').supportsQuantaCoreVision, isFalse);
    });
  });
}
