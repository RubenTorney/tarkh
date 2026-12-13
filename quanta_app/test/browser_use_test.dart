import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:material_ui/material_ui.dart';
import 'package:quanta_app/data/services/browser_use_agent.dart';
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/domain/models/app_language.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:quanta_app/domain/models/exposure_policy.dart';
import 'package:quanta_app/domain/models/peer_pairing.dart';
import 'package:quanta_app/main.dart';
import 'package:quanta_app/ui/core/quanta_theme.dart';
import 'package:quanta_app/ui/features/browser/browser_use_sheet.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';

class _MemPrefsStore extends PrefsStore {
  _MemPrefsStore({ChatSettings? initial})
    : _settings =
          initial ??
          const ChatSettings(useEmbedded: false, language: AppLanguage.fr);

  ChatSettings _settings;

  @override
  Future<ChatSettings> load() async => _settings;

  @override
  Future<void> save(ChatSettings settings) async => _settings = settings;

  @override
  Future<List<SavedPeer>> loadSavedPeers() async => const [];

  @override
  Future<void> saveSavedPeers(List<SavedPeer> peers) async {}

  @override
  Future<bool> loadAutoUnloadOnExit() async => true;

  @override
  Future<void> saveAutoUnloadOnExit(bool enabled) async {}
}

class _SilentNative extends NativeEngine {
  @override
  Future<bool> available() async => false;

  @override
  Future<String?> chatDirectory() async => null;

  @override
  void onContinuityEvents({
    void Function(String reason)? onRemoteShutdown,
    void Function(RemoteBridgeStatus status)? onBridgeChanged,
    void Function(String uri)? onDeepLink,
    void Function(IncomingPairingRequest request)? onPairingRequest,
  }) {}

  @override
  Future<void> setLanguage(AppLanguage language) async {}

  @override
  Future<List<LocalModel>> list() async => const [];

  @override
  Future<({bool running, String? error})> status() async =>
      (running: false, error: null);

  @override
  Future<EngineMemory> memory() async => const EngineMemory(
    available: 6 * 1024 * 1024 * 1024,
    total: 12 * 1024 * 1024 * 1024,
    model: null,
    kind: null,
    loaded: false,
    optimized: false,
    cacheBytes: 0,
    cacheLimit: 0,
    thermalStatus: 0,
    thermalHeadroom: 1.0,
    ignoringBatteryOptimizations: true,
    quantaCoreIsa: 'i8mm',
    swapUsed: 0,
    vkLockedMib: 0,
    batteryWatts: null,
    batteryTempC: null,
  );

  @override
  Future<RemoteBridgeStatus> bridgeStatus() async => const RemoteBridgeStatus();

  @override
  Future<RemoteBridgeStatus> setAutoUnloadOnExit(bool enabled) async =>
      const RemoteBridgeStatus();

  @override
  Future<void> keepAwake(bool enabled) async {}

  @override
  Future<String?> getInitialDeepLink() async => null;

  @override
  Future<void> stop() async {}
}

class _FakeLlamaClient extends LlamaClient {
  @override
  Future<List<ServedModel>> fetchModels(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 5),
  }) async => const [
    ServedModel(id: 'MiniCPM5-15B-Tarkh', isLlamaCpp: true),
  ];

  @override
  Future<LlamaCapabilities?> fetchLlamaCapabilities(
    ExposurePolicy policy,
    String apiKey,
  ) async => const LlamaCapabilities(vision: false);
}

class _QueuedHttpClient extends http.BaseClient {
  _QueuedHttpClient(this._responses);

  final List<Map<String, dynamic>> _responses;
  final List<Map<String, dynamic>> receivedPayloads = [];
  int calls = 0;

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) async {
    if (request is http.Request && request.body.isNotEmpty) {
      try {
        receivedPayloads.add(jsonDecode(request.body) as Map<String, dynamic>);
      } catch (_) {}
    }
    final idx = calls < _responses.length ? calls : _responses.length - 1;
    calls++;
    final bytes = utf8.encode(jsonEncode(_responses[idx]));
    return http.StreamedResponse(
      Stream.value(bytes),
      200,
      headers: const {'content-type': 'application/json; charset=utf-8'},
    );
  }
}

void main() {
  final testPolicy = ExposurePolicy.evaluate(
    host: '127.0.0.1',
    port: 8080,
    apiKey: '',
  );

  group('BrowserUseGuardrails (safeagents)', () {
    test('allows https/http and blocks unsafe schemes and metadata hosts', () {
      expect(BrowserUseGuardrails.validateUrl('https://en.wikipedia.org'), isNull);
      expect(BrowserUseGuardrails.validateUrl('wikipedia.org/wiki/AI'), isNull);
      expect(BrowserUseGuardrails.validateUrl('file:///etc/passwd'), isNotNull);
      expect(BrowserUseGuardrails.validateUrl('javascript:alert(1)'), isNotNull);
      expect(BrowserUseGuardrails.validateUrl('content://contacts/people'), isNotNull);
      expect(
        BrowserUseGuardrails.validateUrl('http://169.254.169.254/latest/meta-data'),
        isNotNull,
      );
      expect(
        BrowserUseGuardrails.validateUrl('http://metadata.google.internal/computeMetadata'),
        isNotNull,
      );
      expect(BrowserUseGuardrails.validateUrl('http://127.0.0.1:8080/health'), isNotNull);
      expect(BrowserUseGuardrails.validateUrl('http://localhost:3000'), isNotNull);
      expect(
        BrowserUseGuardrails.validateUrl(
          'http://127.0.0.1:8080/demo',
          allowLoopback: true,
        ),
        isNull,
      );
    });

    test('parses native OpenAI tool_calls, <tool_call>, fenced JSON, and rejects unknown tools', () {
      // 1. Native OpenAI tool_calls
      final c1 = BrowserUseGuardrails.parseAssistantMessage({
        'reasoning_content': 'Opening flight demo.',
        'tool_calls': [
          {
            'id': 'call_42',
            'type': 'function',
            'function': {
              'name': 'browser_open',
              'arguments': '{"url":"https://tarkh.local/demo"}',
            },
          },
        ],
      });
      expect(c1, isNotNull);
      expect(c1!.name, 'browser_open');
      expect(c1.arguments['url'], 'https://tarkh.local/demo');
      expect(c1.thought, 'Opening flight demo.');

      // 2. <think> + <tool_call> tag (Qwen4 / MiniCPM5 / Inkling-2-Mini)
      final c2 = BrowserUseGuardrails.parseAssistantMessage({
        'content':
            '<think>Click search button [4]</think>\n<tool_call>{"name":"browser_click","arguments":{"id":4}}</tool_call>',
      });
      expect(c2, isNotNull);
      expect(c2!.name, 'browser_click');
      expect(c2.arguments['id'], 4);
      expect(c2.thought, 'Click search button [4]');

      // 3. Fenced JSON
      final c3 = BrowserUseGuardrails.parseAssistantMessage({
        'content':
            '```json\n{"name":"browser_type","arguments":{"id":2,"text":"Tokyo","submit":true}}\n```',
      });
      expect(c3, isNotNull);
      expect(c3!.name, 'browser_type');
      expect(c3.arguments['text'], 'Tokyo');
      expect(c3.arguments['submit'], true);

      // 4. Rejects disallowed tool name
      final bad = BrowserUseGuardrails.parseAssistantMessage({
        'content': '<tool_call>{"name":"shell_exec","arguments":{"cmd":"rm -rf /"}}</tool_call>',
      });
      expect(bad, isNull);

      // 5. Plain text fallback only when allowPlainAnswerDone is true
      expect(
        BrowserUseGuardrails.parseAssistantMessage(
          {'content': 'Meilleur vol : AF274 à 890 €.'},
          allowPlainAnswerDone: false,
        ),
        isNull,
      );
      final done = BrowserUseGuardrails.parseAssistantMessage(
        {'content': 'Meilleur vol : AF274 à 890 €.'},
        allowPlainAnswerDone: true,
      );
      expect(done, isNotNull);
      expect(done!.name, 'browser_done');
      expect(done.arguments['answer'], 'Meilleur vol : AF274 à 890 €.');

      // 6. Balanced-brace extraction for nested inline JSON + label-to-id rescue
      final inline = BrowserUseGuardrails.parseAssistantMessage({
        'content':
            'Sure, typing now: {"name": "browser_type", "arguments": {"id": "Destination", "text": "Tokyo"}}',
      });
      expect(inline, isNotNull);
      expect(inline!.name, 'browser_type');
      const snap = BrowserSnapshot(
        elements: [
          DomElementNode(id: 1, tag: 'input', label: 'Départ'),
          DomElementNode(id: 2, tag: 'input', label: 'Destination'),
          DomElementNode(id: 4, tag: 'button', label: 'Rechercher'),
        ],
      );
      expect(BrowserUseGuardrails.resolveElementId(2, snap), 2);
      expect(BrowserUseGuardrails.resolveElementId('[4]', snap), 4);
      expect(BrowserUseGuardrails.resolveElementId('Destination', snap), 2);
    });
  });

  group('BrowserUseAgent end-to-end multi-turn loop', () {
    test('completes open -> type -> click -> extract -> done and exports valid AsyncGRPO JSONL', () async {
      final httpClient = _QueuedHttpClient([
        {
          'choices': [
            {
              'message': {
                'role': 'assistant',
                'tool_calls': [
                  {
                    'id': 'c1',
                    'type': 'function',
                    'function': {
                      'name': 'browser_open',
                      'arguments': '{"url":"https://tarkh.local/demo"}',
                    },
                  },
                ],
              },
            },
          ],
          'usage': {'prompt_tokens': 240, 'completion_tokens': 22},
          'timings': {'cache_n': 120},
        },
        {
          'choices': [
            {
              'message': {
                'role': 'assistant',
                'content':
                    '<think>Fill Tokyo in Destination [2]</think><tool_call>{"name":"browser_type","arguments":{"id":2,"text":"Tokyo","submit":false}}</tool_call>',
              },
            },
          ],
          'usage': {'prompt_tokens': 360, 'completion_tokens': 28},
          'timings': {'cache_n': 240},
        },
        {
          'choices': [
            {
              'message': {
                'role': 'assistant',
                'tool_calls': [
                  {
                    'id': 'c3',
                    'type': 'function',
                    'function': {
                      'name': 'browser_click',
                      'arguments': '{"id":4}',
                    },
                  },
                ],
              },
            },
          ],
          'usage': {'prompt_tokens': 410, 'completion_tokens': 16},
          'timings': {'cache_n': 350},
        },
        {
          'choices': [
            {
              'message': {
                'role': 'assistant',
                'tool_calls': [
                  {
                    'id': 'c4',
                    'type': 'function',
                    'function': {
                      'name': 'browser_extract',
                      'arguments': '{"query":"AF274"}',
                    },
                  },
                ],
              },
            },
          ],
          'usage': {'prompt_tokens': 450, 'completion_tokens': 18},
          'timings': {'cache_n': 400},
        },
        {
          'choices': [
            {
              'message': {
                'role': 'assistant',
                'tool_calls': [
                  {
                    'id': 'c5',
                    'type': 'function',
                    'function': {
                      'name': 'browser_done',
                      'arguments':
                          '{"answer":"Vol direct le moins cher : AF274 Paris CDG -> Tokyo HND à 890 € (11h55)."}',
                    },
                  },
                ],
              },
            },
          ],
          'usage': {'prompt_tokens': 480, 'completion_tokens': 32},
          'timings': {'cache_n': 440},
        },
      ]);

      final driver = SimulatedBrowserDriver();
      final agent = BrowserUseAgent(driver: driver, httpClient: httpClient);
      final streamedSteps = <BrowserStepLog>[];

      final res = await agent.run(
        goal: 'Trouve le vol direct Paris → Tokyo le moins cher.',
        policy: testPolicy,
        apiKey: '',
        model: 'MiniCPM5-15B-Tarkh',
        maxSteps: 8,
        onStep: streamedSteps.add,
      );

      expect(res.success, isTrue);
      expect(res.stopReason, 'done');
      expect(res.steps.length, 5);
      expect(streamedSteps.length, 5);
      expect(httpClient.receivedPayloads.length, 5);
      expect(
        (httpClient.receivedPayloads.first['tools'] as List).length,
        6,
      );
      expect(res.finalAnswer, contains('AF274'));
      expect(res.finalAnswer, contains('890 €'));
      expect(res.totalPromptTokens, 240 + 360 + 410 + 450 + 480);
      expect(res.totalCachedTokens, 120 + 240 + 350 + 400 + 440);
      expect(res.totalCompletionTokens, 22 + 28 + 16 + 18 + 32);

      // Verify AsyncGRPO / Harbor JSONL trajectory export
      final decoded = jsonDecode(res.toGrpoTrajectoryJsonl()) as Map<String, dynamic>;
      expect(decoded['harness'], 'tarkh-browser-use-v1');
      expect(decoded['success'], isTrue);
      expect((decoded['trajectory'] as List).length, 5);
      expect((decoded['metrics'] as Map)['cached_tokens'], res.totalCachedTokens);
    });

    test('safeagents loop guard stops after 3 identical tool calls', () async {
      final httpClient = _QueuedHttpClient([
        {
          'choices': [
            {
              'message': {
                'role': 'assistant',
                'content': '<tool_call>{"name":"browser_scroll","arguments":{"direction":"down"}}</tool_call>',
              },
            },
          ],
        },
      ]);

      final agent = BrowserUseAgent(
        driver: SimulatedBrowserDriver(),
        httpClient: httpClient,
      );
      final res = await agent.run(
        goal: 'Infinite scroll test',
        policy: testPolicy,
        apiKey: '',
        model: 'test-model',
        startUrl: 'https://tarkh.local/demo',
        maxSteps: 8,
      );

      expect(res.success, isFalse);
      expect(res.stopReason, 'loop_guard');
      expect(res.steps.length, 3);
      expect(res.steps.last.blocked, isTrue);
    });

    test('human-in-the-loop confirmation blocks denied click and lets agent recover', () async {
      final httpClient = _QueuedHttpClient([
        {
          'choices': [
            {
              'message': {
                'role': 'assistant',
                'content': '<tool_call>{"name":"browser_click","arguments":{"id":4}}</tool_call>',
              },
            },
          ],
        },
        {
          'choices': [
            {
              'message': {
                'role': 'assistant',
                'content': '<tool_call>{"name":"browser_done","arguments":{"answer":"Action annulée par sécurité."}}</tool_call>',
              },
            },
          ],
        },
      ]);

      final confirmedCalls = <String>[];
      final agent = BrowserUseAgent(
        driver: SimulatedBrowserDriver(),
        httpClient: httpClient,
      );
      final res = await agent.run(
        goal: 'Click button 4',
        policy: testPolicy,
        apiKey: '',
        model: 'test-model',
        startUrl: 'https://tarkh.local/demo',
        confirmMutatingActions: true,
        onConfirmAction: (call) async {
          confirmedCalls.add(call.name);
          return false;
        },
      );

      expect(confirmedCalls, ['browser_click']);
      expect(res.success, isTrue);
      expect(res.steps.length, 2);
      expect(res.steps.first.blocked, isTrue);
      expect(res.steps.first.observation, contains('denied'));
    });
  });

  group('BrowserUseSheet & ChatScreen responsive UI', () {
    ChatViewModel makeVm(String endpoint, {ThemeMode themeMode = ThemeMode.light}) {
      return ChatViewModel(
        prefsStore: _MemPrefsStore(
          initial: ChatSettings(
            useEmbedded: false,
            endpoint: endpoint,
            model: 'MiniCPM5-15B-Tarkh',
            language: AppLanguage.fr,
            themeMode: themeMode,
          ),
        ),
        client: _FakeLlamaClient(),
        nativeEngine: _SilentNative(),
      );
    }

    for (final mode in [ThemeMode.light, ThemeMode.dark]) {
      testWidgets('hides Browser-Use release entries and renders 3-tab mobile sheet at 360x800 (${mode.name})', (tester) async {
        tester.view.physicalSize = const Size(360, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);

        final vm = makeVm('http://127.0.0.1:8080/v1', themeMode: mode);
        await vm.init();
        addTearDown(vm.dispose);

        await tester.pumpWidget(QuantaApp(viewModel: vm));
        await tester.pumpAndSettle();

        // Browser-Use is disabled in the release UI (composer chip + overflow menu hidden)
        expect(find.byKey(const Key('composer_browser_use_chip')), findsNothing);
        await tester.tap(find.byIcon(Icons.more_horiz_rounded));
        await tester.pumpAndSettle();
        expect(find.text('Browser-Use'), findsNothing);
        expect(tester.takeException(), isNull);

        // BrowserUseSheet component itself still renders cleanly at 360x800 for future re-enablement
        await tester.pumpWidget(
          MaterialApp(
            theme: mode == ThemeMode.dark ? QuantaTheme.dark() : QuantaTheme.light(),
            locale: const Locale('fr'),
            supportedLocales: const [Locale('en'), Locale('fr')],
            localizationsDelegates: GlobalMaterialLocalizations.delegates,
            home: Scaffold(
              body: BrowserUseSheet(
                viewModel: vm,
                driver: SimulatedBrowserDriver(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('Tarkh Browser-Use'), findsOneWidget);
        expect(find.byKey(const Key('browser_use_mobile_tabs')), findsOneWidget);
        expect(tester.takeException(), isNull);

        // Switch through Page and DOM tabs
        await tester.tap(find.text('Page'));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('browser_use_url_field')), findsOneWidget);

        await tester.tap(find.text('DOM (0)'));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
      });
    }

    testWidgets('renders side-by-side Tablet split view at 1024x768 and runs live agent task', (tester) async {
      tester.view.physicalSize = const Size(1024, 768);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);

      final vm = makeVm('http://127.0.0.1:8080/v1');
      await vm.init();
      addTearDown(vm.dispose);
      String? insertedText;

      final driver = SimulatedBrowserDriver();
      final agent = BrowserUseAgent(
        driver: driver,
        httpClient: _QueuedHttpClient([
          {
            'choices': [
              {
                'message': {
                  'role': 'assistant',
                  'content':
                      '<tool_call>{"name":"browser_done","arguments":{"answer":"AF274 à 890 € vérifié."}}</tool_call>',
                },
              },
            ],
            'usage': {'prompt_tokens': 180, 'completion_tokens': 18},
          },
        ]),
      );

      await tester.pumpWidget(
        MaterialApp(
          theme: QuantaTheme.light(),
          locale: const Locale('fr'),
          supportedLocales: const [Locale('en'), Locale('fr')],
          localizationsDelegates: GlobalMaterialLocalizations.delegates,
          home: Scaffold(
            body: BrowserUseSheet(
              viewModel: vm,
              driver: driver,
              agent: agent,
              initialUrl: 'https://tarkh.local/demo',
              initialGoal: 'Extrais le vol AF274',
              onInsertResult: (summary) => insertedText = summary,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Tablet split view shows BOTH URL bar and Goal input simultaneously (no mobile tab switcher)
      expect(find.byKey(const Key('browser_use_mobile_tabs')), findsNothing);
      expect(find.byKey(const Key('browser_use_url_field')), findsOneWidget);
      expect(find.byKey(const Key('browser_use_goal_field')), findsOneWidget);

      // Run agent and verify result card + Insert into chat callback
      await tester.tap(find.byKey(const Key('browser_use_run_btn')));
      await tester.pumpAndSettle();

      expect(find.textContaining('AF274 à 890 € vérifié.'), findsWidgets);

      await tester.tap(find.text('Insérer dans le chat'));
      await tester.pumpAndSettle();
      expect(insertedText, 'AF274 à 890 € vérifié.');
      expect(tester.takeException(), isNull);
    });
  });
}
