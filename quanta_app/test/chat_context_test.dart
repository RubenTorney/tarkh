import 'dart:async';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:quanta_app/data/services/chat_archive.dart';
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/data/services/web_search.dart';
import 'package:quanta_app/domain/models/app_language.dart';
import 'package:quanta_app/domain/models/chat_message.dart';
import 'package:quanta_app/domain/models/exposure_policy.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';
import 'package:shared_preferences/shared_preferences.dart';

class _RecordingLlamaClient extends LlamaClient {
  final List<Map<String, dynamic>> sentBodies = [];
  final List<List<ChatStreamEvent>> queuedStreams = [];
  Completer<void>? holdSecondChunk;

  @override
  Future<List<ServedModel>> fetchModels(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 6),
  }) async => const [ServedModel(id: 'test-model', isLlamaCpp: true)];

  @override
  Future<LlamaCapabilities?> fetchLlamaCapabilities(
    ExposurePolicy policy,
    String apiKey,
  ) async => const LlamaCapabilities();

  @override
  Stream<ChatStreamEvent> streamCompletion({
    required ExposurePolicy policy,
    required String apiKey,
    required Map<String, dynamic> body,
    http.Client? requestClient,
  }) async* {
    sentBodies.add(Map<String, dynamic>.from(body));
    final events = queuedStreams.isNotEmpty
        ? queuedStreams.removeAt(0)
        : const [ChatStreamEvent(contentDelta: 'Réponse par défaut.')];
    for (var i = 0; i < events.length; i++) {
      if (i == 1 && holdSecondChunk != null) {
        await holdSecondChunk!.future;
      }
      yield events[i];
    }
  }
}

class _FakeWebSearchService extends WebSearchService {
  final List<String> queries = [];
  List<WebSearchResult> nextResults = const [];

  @override
  Future<List<WebSearchResult>> search(
    String query, {
    AppLanguage language = AppLanguage.fr,
    int limit = 4,
    Duration timeout = const Duration(seconds: 8),
  }) async {
    queries.add(query);
    return nextResults;
  }
}

class _StubNativeEngine extends NativeEngine {
  @override
  Future<bool> available() async => false;
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  Future<ChatViewModel> createViewModel({
    required _RecordingLlamaClient llama,
    required _FakeWebSearchService web,
  }) async {
    SharedPreferences.setMockInitialValues({});
    final vm = ChatViewModel(
      client: llama,
      prefsStore: PrefsStore(),
      nativeEngine: _StubNativeEngine(),
      webSearchService: web,
    );
    await vm.init();
    vm.updateSettings(
      vm.settings.copyWith(
        useEmbedded: false,
        host: '127.0.0.1',
        port: 8080,
        language: AppLanguage.fr,
        webSearch: true,
        think: false,
      ),
    );
    return vm;
  }

  test(
    'preserves Turn-1 web search context in Turn-2 history & KV prefix, enriches follow-up query, and skips meta search',
    () async {
      final llama = _RecordingLlamaClient();
      final web = _FakeWebSearchService()
        ..nextResults = const [
          WebSearchResult(
            title: 'Galaxy S24 Ultra Specs',
            url: 'https://example.com/s24u',
            snippet: 'Snapdragon 8 Gen 3, 12 Go RAM, batterie 5000 mAh.',
            domain: 'example.com',
          ),
        ];

      final vm = await createViewModel(llama: llama, web: web);
      addTearDown(vm.dispose);

      // Turn 1: live web search
      llama.queuedStreams.add(const [
        ChatStreamEvent(
          contentDelta: 'Le Galaxy S24 Ultra embarque un Snapdragon 8 Gen 3 [1].',
        ),
      ]);
      expect(await vm.sendMessage('Specs du Samsung Galaxy S24 Ultra'), isTrue);

      // Visible bubble stays clean while contextText stores the exact wire prompt.
      expect(vm.messages[0].text, 'Specs du Samsung Galaxy S24 Ultra');
      expect(
        vm.messages[0].contextText,
        contains('[1] Galaxy S24 Ultra Specs (example.com)'),
      );
      final turn1SentUserMsg =
          ((llama.sentBodies[0]['messages'] as List).last as Map)['content']
              as String;
      expect(vm.messages[0].contextText, turn1SentUserMsg);

      // Turn 2: referential follow-up with web search STILL ON
      web.nextResults = const [
        WebSearchResult(
          title: 'Autonomie S24 Ultra',
          url: 'https://example.com/s24u-battery',
          snippet: 'Environ 16 heures en lecture vidéo continue.',
          domain: 'example.com',
        ),
      ];
      llama.queuedStreams.add(const [
        ChatStreamEvent(contentDelta: 'Sa batterie 5000 mAh tient 16h [1].'),
      ]);
      expect(await vm.sendMessage('Et la batterie tient combien ?'), isTrue);

      // Follow-up web query was enriched with Turn-1 topic keywords!
      expect(web.queries, hasLength(2));
      expect(web.queries[1], contains('Samsung'));
      expect(web.queries[1], contains('Galaxy'));
      expect(web.queries[1], contains('Et la batterie tient combien ?'));

      // Turn-2 payload MUST keep Turn-1's EXACT web-augmented user message (100% KV prefix hit!)
      final turn2Messages = (llama.sentBodies[1]['messages'] as List)
          .cast<Map<String, dynamic>>();
      final userTurns2 = turn2Messages
          .where((m) => m['role'] == 'user')
          .toList();
      final asstTurns2 = turn2Messages
          .where((m) => m['role'] == 'assistant')
          .toList();
      expect(userTurns2, hasLength(2));
      expect(userTurns2[0]['content'], turn1SentUserMsg);
      expect(
        asstTurns2.single['content'],
        'Le Galaxy S24 Ultra embarque un Snapdragon 8 Gen 3 [1].',
      );
      expect(
        userTurns2[1]['content'] as String,
        contains('historique complet de la conversation'),
      );

      // Turn 3: pure conversational meta follow-up -> skips DuckDuckGo noise, keeps full history!
      llama.queuedStreams.add(const [
        ChatStreamEvent(contentDelta: 'Résumé : Snapdragon 8 Gen 3 + 5000 mAh.'),
      ]);
      expect(await vm.sendMessage('Résume notre conversation'), isTrue);
      expect(web.queries, hasLength(2)); // NO 3rd web search!
      final turn3Messages = (llama.sentBodies[2]['messages'] as List)
          .cast<Map<String, dynamic>>();
      final userTurns3 = turn3Messages
          .where((m) => m['role'] == 'user')
          .toList();
      expect(userTurns3, hasLength(3));
      expect(userTurns3[0]['content'], turn1SentUserMsg);
      expect(userTurns3[2]['content'], 'Résume notre conversation');
    },
  );

  test(
    'stopGeneration preserves partial assistant response and user turn in context',
    () async {
      final llama = _RecordingLlamaClient();
      final web = _FakeWebSearchService();
      final vm = await createViewModel(llama: llama, web: web);
      vm.updateSettings(vm.settings.copyWith(webSearch: false));
      addTearDown(vm.dispose);

      final hold = Completer<void>();
      llama.holdSecondChunk = hold;
      llama.queuedStreams.add(const [
        ChatStreamEvent(contentDelta: 'Début de la réponse importante'),
        ChatStreamEvent(contentDelta: ' suite coupée'),
      ]);

      final sendFuture = vm.sendMessage('Explique Tarkh');
      await Future<void>.delayed(const Duration(milliseconds: 20));
      vm.stopGeneration();
      hold.complete();
      await sendFuture;

      expect(vm.messages.last.inContext, isTrue);
      expect(vm.messages.last.text, 'Début de la réponse importante');

      // Next turn ("Continue") sees BOTH the user turn and the partial answer!
      llama.holdSecondChunk = null;
      llama.queuedStreams.add(const [
        ChatStreamEvent(contentDelta: 'Voici la suite.'),
      ]);
      expect(await vm.sendMessage('Continue'), isTrue);
      final msgs = (llama.sentBodies[1]['messages'] as List)
          .cast<Map<String, dynamic>>();
      expect(
        msgs.any(
          (m) => m['role'] == 'user' && m['content'] == 'Explique Tarkh',
        ),
        isTrue,
      );
      expect(
        msgs.any(
          (m) =>
              m['role'] == 'assistant' &&
              m['content'] == 'Début de la réponse importante',
        ),
        isTrue,
      );
    },
  );

  test('ChatArchive persists and restores web contextText cleanly', () async {
    final dir = await Directory.systemTemp.createTemp('tarkh-webctx-');
    addTearDown(() => dir.delete(recursive: true));
    final archive = ChatArchive(dir.path);

    await archive.save('42', const [
      ChatMessage(
        id: 'u-1',
        role: ChatRole.user,
        text: 'Prix Qwen4 ?',
        contextText: '[Résultats Web]\n[1] Qwen4\nQuestion : Prix Qwen4 ?',
      ),
      ChatMessage(
        id: 'a-2',
        role: ChatRole.assistant,
        text: 'Open-weight gratuit [1].',
        webSources: [
          WebSearchResult(
            title: 'Qwen4',
            url: 'https://example.com/q4',
            snippet: 'Apache 2.0',
            domain: 'example.com',
          ),
        ],
        inContext: true,
      ),
    ]);

    final loaded = await archive.open('42');
    expect(loaded, isNotNull);
    expect(loaded.first.text, 'Prix Qwen4 ?');
    expect(loaded.first.contextText, contains('[Résultats Web]'));
    expect(loaded.last.webSources.single.domain, 'example.com');
  });
}
