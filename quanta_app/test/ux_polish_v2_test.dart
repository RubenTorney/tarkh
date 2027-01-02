import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:material_ui/material_ui.dart';
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/domain/models/app_language.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:quanta_app/domain/models/exposure_policy.dart';
import 'package:quanta_app/domain/models/model_catalog.dart';
import 'package:quanta_app/main.dart';
import 'package:quanta_app/ui/core/quanta_motion.dart';
import 'package:quanta_app/ui/core/quanta_theme.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';
import 'package:quanta_app/ui/features/models/engine_sheet.dart';
import 'package:shared_preferences/shared_preferences.dart';

class _TestPrefsStore extends PrefsStore {
  _TestPrefsStore({
    ChatSettings? initial,
    this._lastLoadedModelId,
    Map<String, int>? modelLastUsedMs,
  }) : _settings = initial ?? const ChatSettings(),
       _modelLastUsedMs = Map<String, int>.from(modelLastUsedMs ?? const {});

  ChatSettings _settings;
  String? _lastLoadedModelId;
  Map<String, int> _modelLastUsedMs;

  String? get storedLastLoadedModelId => _lastLoadedModelId;
  Map<String, int> get storedModelLastUsedMs => Map.unmodifiable(_modelLastUsedMs);

  @override
  Future<ChatSettings> load() async => _settings;

  @override
  Future<void> save(ChatSettings settings) async {
    _settings = settings;
  }

  @override
  Future<String?> loadLastLoadedModelId() async => _lastLoadedModelId;

  @override
  Future<void> saveLastLoadedModelId(String? modelId) async {
    final trimmed = modelId?.trim();
    _lastLoadedModelId = (trimmed == null || trimmed.isEmpty) ? null : trimmed;
  }

  @override
  Future<Map<String, int>> loadModelLastUsed() async =>
      Map.unmodifiable(_modelLastUsedMs);

  @override
  Future<void> saveModelLastUsed(Map<String, int> timestampsMs) async {
    _modelLastUsedMs = Map<String, int>.from(timestampsMs);
  }
}

class _ScriptedLlamaClient extends LlamaClient {
  _ScriptedLlamaClient({
    required this.turns,
    this.capabilities = const LlamaCapabilities(vision: false, contextSize: 16384),
  });

  final List<List<ChatStreamEvent>> turns;
  final LlamaCapabilities capabilities;
  final List<Map<String, dynamic>> recordedBodies = [];
  int _turnIndex = 0;

  @override
  Future<List<ServedModel>> fetchModels(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 6),
  }) async => const [ServedModel(id: 'quanta-local', isLlamaCpp: true)];

  @override
  Future<LlamaCapabilities?> fetchLlamaCapabilities(
    ExposurePolicy policy,
    String apiKey,
  ) async => capabilities;

  @override
  Stream<ChatStreamEvent> streamCompletion({
    required ExposurePolicy policy,
    required String apiKey,
    required Map<String, dynamic> body,
    required http.Client requestClient,
  }) async* {
    recordedBodies.add(Map<String, dynamic>.from(body));
    final idx = _turnIndex < turns.length ? _turnIndex++ : turns.length - 1;
    for (final event in turns[idx]) {
      yield event;
    }
  }
}

class _FakeUxNativeEngine extends NativeEngine {
  _FakeUxNativeEngine({
    List<LocalModel>? models,
    EngineMemory? memory,
    this.storage,
    this.failStartsRemaining = 0,
  }) : _models = models ?? const [],
       _memory = memory ??
           const EngineMemory(
             available: 7 * 1073741824,
             total: 12 * 1073741824,
             model: null,
             kind: null,
             loaded: false,
             optimized: true,
             cacheBytes: 0,
             cacheLimit: 0,
             thermalStatus: 0,
             thermalHeadroom: 0.92,
             ignoringBatteryOptimizations: true,
             quantaCoreIsa: 'arm64-i8mm',
             swapUsed: 0,
             vkLockedMib: 0,
             batteryWatts: 3.2,
             batteryTempC: 34.0,
           );

  final List<LocalModel> _models;
  final EngineMemory _memory;
  final StorageStats? storage;
  int failStartsRemaining;
  static const String _startErrorMessage =
      'quanta_core exited (code 137)\nOOM killer terminated Vulkan buffer allocation';
  final List<String> startedIds = [];
  int stopCalls = 0;
  ValueChanged<BundleDownloadProgress>? _downloadListener;

  void emitBundleProgress(BundleDownloadProgress progress) {
    _downloadListener?.call(progress);
  }

  @override
  Future<bool> available() async => true;

  @override
  Future<String?> chatDirectory() async => null;

  @override
  Future<void> setLanguage(AppLanguage language) async {}

  @override
  Future<List<LocalModel>> list() async => _models;

  @override
  Future<EngineMemory> memory() async => _memory;

  @override
  Future<StorageStats?> storageStats() async => storage;

  @override
  Future<RemoteBridgeStatus> bridgeStatus() async => const RemoteBridgeStatus();

  @override
  Future<RemoteBridgeStatus> setAutoUnloadOnExit(bool enabled) async =>
      const RemoteBridgeStatus();

  @override
  Future<String?> getInitialDeepLink() async => null;

  @override
  Future<ModelDirectories?> modelDirectories() async => (
    dropFolder: '/storage/emulated/0/Android/media/dev.quanta.quanta_app/models',
    internalFolder: '/data/user/0/dev.quanta.quanta_app/no_backup/gguf',
  );

  @override
  void onImportProgress(ValueChanged<ImportProgress>? listener) {}

  @override
  void onBundleDownloadProgress(
    ValueChanged<BundleDownloadProgress>? listener,
  ) {
    _downloadListener = listener;
  }

  @override
  void onContinuityEvents({
    ValueChanged<String>? onRemoteShutdown,
    ValueChanged<RemoteBridgeStatus>? onBridgeChanged,
    ValueChanged<String>? onDeepLink,
    ValueChanged<IncomingPairingRequest>? onPairingRequest,
  }) {}

  @override
  Future<void> keepAwake(bool enabled) async {}

  @override
  Future<({bool running, String? error})> status() async =>
      (running: true, error: null);

  @override
  Future<EngineSession> start({
    required String id,
    required String? projectorId,
    required int contextSize,
    required int threads,
    required int prefillThreads,
    required KvCacheFormat kvCacheFormat,
    bool useGpuPrefill = false,
    bool useVkDecode = false,
    bool longContextTurbo = false,
    String codecSpec = 'full',
    int ramReserveGib = -1,
    PowerProfile powerProfile = PowerProfile.sweetSpot,
    int cpuCapPercent = 85,
    int gpuCapPercent = 80,
    bool adaptiveSpeculative = true,
    bool adaptiveThermal = true,
  }) async {
    startedIds.add(id);
    if (failStartsRemaining > 0) {
      failStartsRemaining--;
      throw StateError(_startErrorMessage);
    }
    return (port: 18081, key: 'tk-ux-test-key', projector: null);
  }

  @override
  Future<void> stop() async {
    stopCalls++;
  }
}

void main() {
  group('Requirement 1: Auto-reload last model & Inline Engine Error Banner', () {
    test('canSafelyAutoReload enforces RAM safety guard against oversized models', () {
      final vm = ChatViewModel(
        client: _ScriptedLlamaClient(turns: const []),
        prefsStore: _TestPrefsStore(),
        nativeEngine: _FakeUxNativeEngine(),
      );
      addTearDown(vm.dispose);

      const smallNanbeige = LocalModel(
        id: 'folder:models/Nanbeige4.3-3B-Tarkh-v2.tarkh',
        name: 'Nanbeige4.3-3B-Tarkh-v2.tarkh',
        bytes: 2093796556, // ~1.95 GiB
        isProjector: false,
        parts: 1,
        source: 'folder',
      );
      const hugeQwen4 = LocalModel(
        id: 'folder:models/Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf',
        name: 'Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf',
        bytes: 16557098598, // ~15.42 GiB
        isProjector: false,
        parts: 1,
        source: 'folder',
      );
      final ram6Mem = EngineMemory(
        available: 3 * 1073741824,
        total: (5.6 * 1073741824).round(),
        model: null,
        kind: null,
        loaded: false,
        optimized: true,
        cacheBytes: 0,
        cacheLimit: 0,
        thermalStatus: 0,
        thermalHeadroom: 1.0,
        ignoringBatteryOptimizations: true,
        quantaCoreIsa: 'arm64',
        swapUsed: 0,
        vkLockedMib: 0,
        batteryWatts: null,
        batteryTempC: null,
      );
      final ram8Mem = EngineMemory(
        available: 4 * 1073741824,
        total: (7.6 * 1073741824).round(),
        model: null,
        kind: null,
        loaded: false,
        optimized: true,
        cacheBytes: 0,
        cacheLimit: 0,
        thermalStatus: 0,
        thermalHeadroom: 1.0,
        ignoringBatteryOptimizations: true,
        quantaCoreIsa: 'arm64',
        swapUsed: 0,
        vkLockedMib: 0,
        batteryWatts: null,
        batteryTempC: null,
      );

      expect(vm.canSafelyAutoReload(smallNanbeige, ram6Mem), isTrue);
      expect(vm.canSafelyAutoReload(hugeQwen4, ram8Mem), isFalse);
    });

    testWidgets(
      'auto-reloads last loaded model on startup, persists recency, and clears on unload',
      (tester) async {
        const modelA = LocalModel(
          id: 'folder:models/Inkling-2-Mini-Tarkh-v2.tarkh',
          name: 'Inkling-2-Mini-Tarkh-v2.tarkh',
          bytes: 5200 * 1024 * 1024,
          isProjector: false,
          parts: 1,
          source: 'folder',
        );
        final prefs = _TestPrefsStore(
          initial: const ChatSettings(
            useEmbedded: true,
            contextSize: 8192,
            language: AppLanguage.en,
          ),
          lastLoadedModelId: modelA.id,
        );
        final native = _FakeUxNativeEngine(models: const [modelA]);
        final vm = ChatViewModel(
          client: _ScriptedLlamaClient(turns: const []),
          prefsStore: prefs,
          nativeEngine: native,
        );
        addTearDown(vm.dispose);

        await vm.init();
        await tester.pumpWidget(QuantaApp(viewModel: vm));
        await tester.pumpAndSettle();

        expect(native.startedIds, [modelA.id]);
        expect(vm.connectionState, EngineConnectionState.connected);
        expect(prefs.storedLastLoadedModelId, modelA.id);
        expect(prefs.storedModelLastUsedMs[modelA.id], isNotNull);
        expect(
          find.text('Inkling-2-Mini-Tarkh-v2 · 8K'),
          findsOneWidget,
        );

        await vm.unloadModel();
        await tester.pumpAndSettle();
        expect(prefs.storedLastLoadedModelId, isNull);
      },
    );

    testWidgets(
      'shows inline engine error banner with expandable technical details and 1-tap Retry',
      (tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);

        const modelA = LocalModel(
          id: 'folder:models/Nanbeige4.3-3B-Tarkh-v2.tarkh',
          name: 'Nanbeige4.3-3B-Tarkh-v2.tarkh',
          bytes: 2093796556,
          isProjector: false,
          parts: 1,
          source: 'folder',
        );
        final prefs = _TestPrefsStore(
          initial: const ChatSettings(
            useEmbedded: true,
            language: AppLanguage.en,
          ),
          lastLoadedModelId: modelA.id,
        );
        final native = _FakeUxNativeEngine(
          models: const [modelA],
          failStartsRemaining: 1,
        );
        final vm = ChatViewModel(
          client: _ScriptedLlamaClient(turns: const []),
          prefsStore: prefs,
          nativeEngine: native,
        );
        addTearDown(vm.dispose);

        await vm.init();
        await tester.pumpWidget(QuantaApp(viewModel: vm));
        await tester.pumpAndSettle();

        // Startup auto-reload failed -> inline error banner is visible (never silent)
        expect(find.byKey(const Key('chat_engine_error_banner')), findsOneWidget);
        expect(find.text('Engine failed to start'), findsOneWidget);
        expect(find.byKey(const Key('engine_error_retry_btn')), findsOneWidget);
        expect(find.byKey(const Key('engine_error_details_box')), findsNothing);

        // Expand technical details
        await tester.tap(find.byKey(const Key('engine_error_details_toggle')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('engine_error_details_box')), findsOneWidget);
        expect(
          find.textContaining('OOM killer terminated Vulkan buffer allocation'),
          findsOneWidget,
        );

        // Tap Retry -> succeeds on second attempt and clears banner
        await tester.tap(find.byKey(const Key('engine_error_retry_btn')));
        await tester.pumpAndSettle();
        expect(native.startedIds.length, 2);
        expect(vm.connectionState, EngineConnectionState.connected);
        expect(find.byKey(const Key('chat_engine_error_banner')), findsNothing);
        expect(tester.takeException(), isNull);
      },
    );
  });

  group('Requirement 2: Truncated responses, Continue button & default maxTokens', () {
    test('defaults maxTokens to 2048 and auto-boosts to 4096 when Thinking is enabled', () async {
      SharedPreferences.setMockInitialValues({});
      const defaults = ChatSettings();
      expect(defaults.maxTokens, 2048);

      final loaded = await PrefsStore(
        systemLocalesResolver: () => const [Locale('en')],
      ).load();
      expect(loaded.maxTokens, 2048);

      final vmThinkOn = ChatViewModel(
        client: _ScriptedLlamaClient(turns: const []),
        prefsStore: _TestPrefsStore(
          initial: const ChatSettings(
            useEmbedded: false,
            think: true,
            maxTokens: 2048,
          ),
        ),
        nativeEngine: _FakeUxNativeEngine(),
      );
      addTearDown(vmThinkOn.dispose);
      await vmThinkOn.init();
      expect(vmThinkOn.requestSettings.maxTokens, 4096);

      vmThinkOn.updateSettings(vmThinkOn.settings.copyWith(think: false));
      expect(vmThinkOn.requestSettings.maxTokens, 2048);
    });

    test('LlamaClient parses finish_reason in both SSE and non-SSE responses', () async {
      final client = LlamaClient();
      final ssePolicy = ExposurePolicy.evaluate(
        host: '127.0.0.1',
        port: 8080,
        apiKey: '',
      );
      expect(ssePolicy.allowed, isTrue);

      final sseMock = MockClient.streaming((req, bodyStream) async {
        final payload =
            'data: ${jsonEncode({'choices': [{'delta': {'content': 'Half answer'}, 'finish_reason': null}]})}\n\n'
            'data: ${jsonEncode({'choices': [{'delta': {}, 'finish_reason': 'length'}], 'usage': {'prompt_tokens': 120, 'completion_tokens': 2048}})}\n\n'
            'data: [DONE]\n\n';
        return http.StreamedResponse(
          Stream.value(utf8.encode(payload)),
          200,
          headers: {'content-type': 'text/event-stream'},
        );
      });

      final sseEvents = await client
          .streamCompletion(
            policy: ssePolicy,
            apiKey: '',
            body: const {'model': 'local', 'messages': []},
            requestClient: sseMock,
          )
          .toList();
      expect(sseEvents.any((e) => e.finishReason == 'length'), isTrue);
      expect(sseEvents.any((e) => e.tokens == 2048), isTrue);

      final jsonMock = MockClient((req) async {
        return http.Response(
          jsonEncode({
            'choices': [
              {
                'message': {'content': 'Cut off JSON response'},
                'finish_reason': 'length',
              },
            ],
            'usage': {'prompt_tokens': 64, 'completion_tokens': 512},
          }),
          200,
          headers: {'content-type': 'application/json'},
        );
      });

      final jsonEvents = await client
          .streamCompletion(
            policy: ssePolicy,
            apiKey: '',
            body: const {'model': 'local', 'messages': []},
            requestClient: jsonMock,
          )
          .toList();
      expect(jsonEvents.single.finishReason, 'length');
      expect(jsonEvents.single.tokens, 512);
    });

    testWidgets(
      'displays "Response truncated" badge & 1-tap Continue seamlessly appends to the same reply',
      (tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);

        final client = _ScriptedLlamaClient(
          turns: const [
            [
              ChatStreamEvent(
                contentDelta: 'First half of the story',
                promptTokens: 300,
                tokens: 2048,
                finishReason: 'length',
              ),
            ],
            [
              ChatStreamEvent(
                contentDelta: ' and the seamless ending.',
                promptTokens: 2400,
                tokens: 120,
                finishReason: 'stop',
              ),
            ],
          ],
        );
        final vm = ChatViewModel(
          client: client,
          prefsStore: _TestPrefsStore(
            initial: const ChatSettings(
              useEmbedded: false,
              think: false,
              language: AppLanguage.en,
            ),
          ),
          nativeEngine: _FakeUxNativeEngine(),
        );
        addTearDown(vm.dispose);

        await vm.init();
        await tester.pumpWidget(QuantaApp(viewModel: vm));
        await tester.pumpAndSettle();

        await vm.sendMessage('Tell me a long story');
        await tester.pumpAndSettle();

        final assistantMsg = vm.messages.last;
        expect(assistantMsg.isTruncated, isTrue);
        expect(vm.canContinueLast, isTrue);
        expect(
          find.byKey(Key('truncated_badge_${assistantMsg.id}')),
          findsOneWidget,
        );
        expect(find.text('Response truncated'), findsOneWidget);
        expect(find.byKey(const Key('continue_generation_btn')), findsOneWidget);

        // Tap 1-tap Continue
        await tester.tap(find.byKey(const Key('continue_generation_btn')));
        await tester.pumpAndSettle();

        expect(vm.messages.length, 2);
        expect(
          vm.messages.last.text,
          'First half of the story and the seamless ending.',
        );
        expect(vm.messages.last.isTruncated, isFalse);
        expect(find.text('Response truncated'), findsNothing);
        expect(find.byKey(const Key('continue_generation_btn')), findsNothing);
        expect(tester.takeException(), isNull);
      },
    );
  });

  group('Requirement 3 & 4: Quick Model Switcher, Clean Header & Context Usage Bar', () {
    testWidgets(
      'header avoids duplicate theme toggle and model pill opens Quick Switcher sorted by most recently used',
      (tester) async {
        tester.view.physicalSize = const Size(520, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);

        const olderModel = LocalModel(
          id: 'folder:models/Qwen3.5-4B-Q4_0.gguf',
          name: 'Qwen3.5-4B-Q4_0.gguf',
          bytes: 2500 * 1024 * 1024,
          isProjector: false,
          parts: 1,
          source: 'folder',
        );
        const recentChampion = LocalModel(
          id: 'folder:models/MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh',
          name: 'MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh',
          bytes: 4100 * 1024 * 1024,
          isProjector: false,
          parts: 1,
          source: 'folder',
        );
        final prefs = _TestPrefsStore(
          initial: const ChatSettings(
            useEmbedded: true,
            contextSize: 8192,
            themeMode: ThemeMode.light,
            language: AppLanguage.en,
          ),
          modelLastUsedMs: {
            olderModel.id: 1000,
            recentChampion.id: 5000,
          },
        );
        final native = _FakeUxNativeEngine(
          models: const [olderModel, recentChampion],
        );
        final vm = ChatViewModel(
          client: _ScriptedLlamaClient(turns: const []),
          prefsStore: prefs,
          nativeEngine: native,
        );
        addTearDown(vm.dispose);

        await vm.init();
        await tester.pumpWidget(QuantaApp(viewModel: vm));
        await tester.pumpAndSettle();

        // Duplicate theme toggle is hidden from main header (kept in Settings only)
        expect(find.byTooltip('Dark theme'), findsNothing);
        expect(find.byTooltip('Light theme'), findsNothing);
        await tester.tap(find.byTooltip('More options'));
        await tester.pumpAndSettle();
        expect(find.text('Dark theme'), findsNothing);
        // Dismiss popup menu
        await tester.tapAt(const Offset(10, 10));
        await tester.pumpAndSettle();

        // Tap model pill -> opens compact Quick Model Switcher sorted by last used
        await tester.tap(find.byKey(const Key('topbar_model_selector')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('quick_model_switcher_sheet')), findsOneWidget);
        expect(find.text('Switch model'), findsOneWidget);

        final recentY = tester
            .getTopLeft(find.byKey(Key('quick_model_row_${recentChampion.id}')))
            .dy;
        final olderY = tester
            .getTopLeft(find.byKey(Key('quick_model_row_${olderModel.id}')))
            .dy;
        expect(recentY, lessThan(olderY));
        expect(find.text('.TARKH'), findsOneWidget);

        // Tap the Tier-1 champion row -> loads model and shows Model · 8K pill
        await tester.tap(
          find.byKey(Key('quick_model_row_${recentChampion.id}')),
        );
        await tester.pumpAndSettle();
        expect(native.startedIds, [recentChampion.id]);
        expect(find.text('MiniCPM5-15B-A2.5B-Tarkh-v2 · 8K'), findsOneWidget);
      },
    );

    testWidgets(
      'plain-language Context Usage Bar shows localized Context X / Y and turns amber above 80%',
      (tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);

        final client = _ScriptedLlamaClient(
          capabilities: const LlamaCapabilities(vision: false, contextSize: 16384),
          turns: const [
            [
              ChatStreamEvent(
                contentDelta: 'Under limit reply.',
                promptTokens: 3000,
                tokens: 200,
                finishReason: 'stop',
              ),
            ],
            [
              ChatStreamEvent(
                contentDelta: 'Near context limit reply.',
                promptTokens: 13200,
                tokens: 400,
                finishReason: 'stop',
              ),
            ],
          ],
        );
        final vm = ChatViewModel(
          client: client,
          prefsStore: _TestPrefsStore(
            initial: const ChatSettings(
              useEmbedded: false,
              think: false,
              contextSize: 16384,
              language: AppLanguage.en,
            ),
          ),
          nativeEngine: _FakeUxNativeEngine(),
        );
        addTearDown(vm.dispose);

        await vm.init();
        await tester.pumpWidget(QuantaApp(viewModel: vm));
        await tester.pumpAndSettle();

        await vm.sendMessage('Hello');
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('chat_context_usage_bar')), findsOneWidget);
        expect(find.text('Context 3.2K / 16K'), findsOneWidget);
        expect(find.textContaining('MB KV'), findsNothing);
        expect(find.byIcon(Icons.warning_amber_rounded), findsNothing);
        expect(vm.isContextNearLimit, isFalse);

        // Switch to French -> localized with comma decimal
        vm.updateSettings(vm.settings.copyWith(language: AppLanguage.fr));
        await tester.pumpAndSettle();
        expect(find.text('Contexte 3,2K / 16K'), findsOneWidget);

        // Cross 80% threshold -> warning icon + amber state
        await vm.sendMessage('More context');
        await tester.pumpAndSettle();
        expect(vm.isContextNearLimit, isTrue);
        expect(find.text('Contexte 13,6K / 16K'), findsOneWidget);
        expect(find.byIcon(Icons.warning_amber_rounded), findsOneWidget);
      },
    );
  });

  group('Requirement 5: Empty State Install Card, Storage Gauge, Speed/ETA & Starter Prompts', () {
    test('ModelCatalog.bestTarkhV2ForRam maps 6 / 8 / 12 / 16 GB phones cleanly', () {
      expect(ModelCatalog.bestTarkhV2ForRam(6.0).id, 'nanbeige_4_3_tarkh_v2');
      expect(ModelCatalog.bestTarkhV2ForRam(8.0).id, 'minicpm5_15b_tarkh_v2');
      expect(ModelCatalog.bestTarkhV2ForRam(12.0).id, 'inkling_2_mini_tarkh_v2');
      expect(ModelCatalog.bestTarkhV2ForRam(16.0).id, 'qwen4_35b_tarkh_v2');
    });

    testWidgets(
      'empty chat shows 1-tap recommended Tarkh v2.0 card, free storage gauge & live MB/s + ETA + Resumed progress',
      (tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);

        final native = _FakeUxNativeEngine(
          models: const [],
          storage: StorageStats(
            availableBytes: (42.5 * 1073741824).round(),
            totalBytes: (256.0 * 1073741824).round(),
          ),
        );
        final vm = ChatViewModel(
          client: _ScriptedLlamaClient(turns: const []),
          prefsStore: _TestPrefsStore(
            initial: const ChatSettings(
              useEmbedded: true,
              language: AppLanguage.en,
            ),
          ),
          nativeEngine: native,
        );
        addTearDown(vm.dispose);

        await vm.init();
        await tester.pumpWidget(QuantaApp(viewModel: vm));
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('empty_install_best_card')), findsOneWidget);
        expect(find.byKey(const Key('empty_install_best_btn')), findsOneWidget);
        expect(find.byKey(const Key('empty_storage_gauge')), findsOneWidget);
        expect(find.text('42.5 GB free'), findsOneWidget);
        expect(find.text('Inkling-2-Mini · Tarkh v2.0'), findsOneWidget);
        expect(find.textContaining('Install best model'), findsOneWidget);

        // Emit resumed download progress with real speed & ETA
        native.emitBundleProgress((
          active: true,
          modelId: 'inkling_2_mini_tarkh_v2',
          fileIndex: 1,
          fileCount: 2,
          fileName: 'Inkling-2-Mini-Tarkh-v2.tarkh',
          fileBytes: 2 * 1073741824,
          fileTotal: 7 * 1073741824,
          overallFraction: 0.28,
          bytesPerSecond: 24.5 * 1024 * 1024,
          etaSeconds: 205,
          resumedBytes: 512 * 1024 * 1024,
          error: null,
          activeSource: 'huggingface',
        ));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 50));

        expect(find.byKey(const Key('empty_download_progress')), findsOneWidget);
        expect(find.textContaining('24.5 MB/s'), findsOneWidget);
        expect(find.textContaining('3m 25s left'), findsOneWidget);
        expect(find.textContaining('Resumed'), findsOneWidget);
      },
    );

    testWidgets(
      'empty chat starter prompts are general-purpose with zero developer jargon (no Q4_K_M)',
      (tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);

        final vm = ChatViewModel(
          client: _ScriptedLlamaClient(turns: const []),
          prefsStore: _TestPrefsStore(
            initial: const ChatSettings(
              useEmbedded: false,
              language: AppLanguage.en,
            ),
          ),
          nativeEngine: _FakeUxNativeEngine(),
        );
        addTearDown(vm.dispose);

        await vm.init();
        await tester.pumpWidget(QuantaApp(viewModel: vm));
        await tester.pumpAndSettle();

        expect(find.text('Draft a clear email'), findsOneWidget);
        expect(find.text('Explain a topic simply'), findsOneWidget);
        expect(find.text('Plan a weekend trip'), findsOneWidget);
        expect(find.textContaining('Q4_K_M'), findsNothing);
        expect(find.textContaining('JSONL'), findsNothing);
      },
    );
  });

  group('Requirement 6: System Locale Auto-Detection, Localized Think, Simple/Expert & Accessibility', () {
    test('PrefsStore auto-detects device system locale on first launch and falls back to EN', () async {
      SharedPreferences.setMockInitialValues({});

      final fr = await PrefsStore(
        systemLocalesResolver: () => const [Locale('fr', 'FR')],
      ).load();
      expect(fr.language, AppLanguage.fr);

      final zhHant = await PrefsStore(
        systemLocalesResolver: () => const [
          Locale.fromSubtags(languageCode: 'zh', scriptCode: 'Hant', countryCode: 'TW'),
        ],
      ).load();
      expect(zhHant.language, AppLanguage.zhHant);

      final orderedFallback = await PrefsStore(
        systemLocalesResolver: () => const [Locale('eo'), Locale('ja', 'JP')],
      ).load();
      expect(orderedFallback.language, AppLanguage.ja);

      final unsupported = await PrefsStore(
        systemLocalesResolver: () => const [Locale('tlh')],
      ).load();
      expect(unsupported.language, AppLanguage.en);

      // Saved explicit preference overrides system locale
      SharedPreferences.setMockInitialValues({'quanta.language': 'de'});
      final savedOverride = await PrefsStore(
        systemLocalesResolver: () => const [Locale('fr', 'FR')],
      ).load();
      expect(savedOverride.language, AppLanguage.de);
    });

    testWidgets(
      'Think toggle is localized in French & Japanese and composer/header touch targets are >= 44 dp',
      (tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);

        final vm = ChatViewModel(
          client: _ScriptedLlamaClient(turns: const []),
          prefsStore: _TestPrefsStore(
            initial: const ChatSettings(
              useEmbedded: false,
              think: true,
              language: AppLanguage.fr,
            ),
          ),
          nativeEngine: _FakeUxNativeEngine(),
        );
        addTearDown(vm.dispose);

        await vm.init();
        await tester.pumpWidget(QuantaApp(viewModel: vm));
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('composer_think_chip')), findsOneWidget);
        expect(find.byTooltip('Penser : on'), findsOneWidget);
        expect(find.byTooltip('Think : on'), findsNothing);

        // Touch target >= 44 dp checks
        final modelPillSize = tester.getSize(
          find.byKey(const Key('topbar_model_selector')),
        );
        expect(modelPillSize.height, greaterThanOrEqualTo(44.0));

        final thinkBox = tester.getSize(
          find.descendant(
            of: find.byKey(const Key('composer_think_chip')),
            matching: find.byType(QuantaPressScale),
          ).first,
        );
        expect(thinkBox.height, greaterThanOrEqualTo(44.0));

        // Verify QuantaPressScale exposes button semantics
        final semanticsHandle = tester.ensureSemantics();
        final thinkSemantics = tester.getSemantics(
          find.descendant(
            of: find.byKey(const Key('composer_think_chip')),
            matching: find.byType(QuantaPressScale),
          ).first,
        );
        expect(thinkSemantics.flagsCollection.isButton, isTrue);
        semanticsHandle.dispose();

        // Toggle Think off in French
        await tester.tap(find.byKey(const Key('composer_think_chip')));
        await tester.pumpAndSettle();
        expect(find.byTooltip('Penser : off'), findsOneWidget);

        // Switch to Japanese
        vm.updateSettings(
          vm.settings.copyWith(language: AppLanguage.ja, think: true),
        );
        await tester.pumpAndSettle();
        expect(find.byTooltip('思考：オン'), findsOneWidget);
      },
    );

    testWidgets(
      'EngineSheet Advanced tab toggles Simple / Expert, hides SSD offload UI, and shows Thermal Status Banner for thermalStatus >= 2',
      (tester) async {
        debugDefaultTargetPlatformOverride = TargetPlatform.android;
        addTearDown(() => debugDefaultTargetPlatformOverride = null);
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);

        final warmNative = _FakeUxNativeEngine(
          memory: const EngineMemory(
            available: 6 * 1073741824,
            total: 12 * 1073741824,
            model: null,
            kind: null,
            loaded: false,
            optimized: true,
            cacheBytes: 0,
            cacheLimit: 0,
            thermalStatus: 3, // Severe
            thermalHeadroom: 0.42,
            ignoringBatteryOptimizations: true,
            quantaCoreIsa: 'arm64-i8mm',
            swapUsed: 0,
            vkLockedMib: 0,
            batteryWatts: 5.8,
            batteryTempC: 41.2,
          ),
          storage: StorageStats(
            availableBytes: (28.4 * 1073741824).round(),
            totalBytes: (128.0 * 1073741824).round(),
          ),
        );
        final vm = ChatViewModel(
          client: _ScriptedLlamaClient(turns: const []),
          prefsStore: _TestPrefsStore(
            initial: const ChatSettings(
              useEmbedded: true,
              language: AppLanguage.en,
              powerProfile: PowerProfile.max,
            ),
          ),
          nativeEngine: warmNative,
        );
        addTearDown(vm.dispose);

        await vm.init();
        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.light(),
            home: Scaffold(
              body: EngineSheet(
                viewModel: vm,
                initialTab: EngineHubTab.advanced,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Simple mode is default: clean Thermal Status Banner visible with 1-tap Eco
        expect(find.byKey(const Key('advanced_mode_simple')), findsOneWidget);
        expect(find.byKey(const Key('advanced_mode_expert')), findsOneWidget);
        expect(find.byKey(const Key('thermal_status_banner')), findsOneWidget);
        expect(
          find.text('Thermal throttling: severe heat detected'),
          findsOneWidget,
        );
        // 1-tap Switch to Eco button inside thermal banner switches PowerProfile to Eco
        final bannerEcoBtn = find.descendant(
          of: find.byKey(const Key('thermal_status_banner')),
          matching: find.text('Switch to Eco'),
        );
        expect(bannerEcoBtn, findsOneWidget);
        await tester.tap(bannerEcoBtn);
        await tester.pumpAndSettle();
        expect(vm.settings.powerProfile, PowerProfile.eco);

        // Expand Load settings in Simple mode -> plain copy, NO low-level jargon, NO SSD offload toggle
        await tester.ensureVisible(find.byKey(const Key('load_settings_tile')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('load_settings_tile')));
        await tester.pumpAndSettle();
        expect(find.text('Faster reading of long messages'), findsOneWidget);
        expect(find.textContaining('HOST_CACHED'), findsNothing);
        expect(find.byKey(const Key('expert_long_context_turbo_switch')), findsNothing);
        expect(find.textContaining('Storage KV'), findsNothing);
        expect(find.textContaining('SSD'), findsNothing);

        // Switch to Expert mode -> low-level flags appear, still NO SSD offload UI toggle
        await tester.ensureVisible(find.byKey(const Key('advanced_mode_expert')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('advanced_mode_expert')));
        await tester.pumpAndSettle();

        await tester.ensureVisible(find.byKey(const Key('load_settings_tile')));
        await tester.pumpAndSettle();
        expect(find.textContaining('HOST_CACHED UMA'), findsOneWidget);
        expect(find.byKey(const Key('expert_long_context_turbo_switch')), findsOneWidget);
        expect(find.textContaining('Storage KV'), findsNothing);
        expect(find.textContaining('SSD offload'), findsNothing);
        expect(tester.takeException(), isNull);
      },
    );
  });
}
