import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:material_ui/material_ui.dart';
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/domain/models/app_language.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:quanta_app/domain/models/download_source.dart';
import 'package:quanta_app/domain/models/exposure_policy.dart';
import 'package:quanta_app/domain/models/model_catalog.dart';
import 'package:quanta_app/main.dart';
import 'package:quanta_app/ui/core/quanta_theme.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';
import 'package:quanta_app/ui/features/models/engine_sheet.dart';
import 'package:quanta_app/ui/features/models/model_library_sheet.dart';

class _MemPrefs extends PrefsStore {
  _MemPrefs({
    ChatSettings? initial,
    this.lastLoadedModelId,
  }) : _settings = initial ?? const ChatSettings();

  ChatSettings _settings;
  String? lastLoadedModelId;

  @override
  Future<ChatSettings> load() async => _settings;

  @override
  Future<void> save(ChatSettings settings) async {
    _settings = settings;
  }

  @override
  Future<String?> loadLastLoadedModelId() async => lastLoadedModelId;

  @override
  Future<void> saveLastLoadedModelId(String? modelId) async {
    lastLoadedModelId = modelId;
  }
}

class _CapturingLlamaClient extends LlamaClient {
  _CapturingLlamaClient({required this.turns});

  final List<List<ChatStreamEvent>> turns;
  final List<Map<String, dynamic>> bodies = [];
  int _idx = 0;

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
  ) async => const LlamaCapabilities(vision: false, contextSize: 16384);

  @override
  Stream<ChatStreamEvent> streamCompletion({
    required ExposurePolicy policy,
    required String apiKey,
    required Map<String, dynamic> body,
    required http.Client requestClient,
  }) async* {
    bodies.add(Map<String, dynamic>.from(body));
    final i = _idx < turns.length ? _idx++ : turns.length - 1;
    for (final ev in turns[i]) {
      yield ev;
    }
  }
}

class _SecUxNative extends NativeEngine {
  _SecUxNative({
    List<LocalModel>? models,
    this.memoryData,
    this.storage,
    this.failDownload = false,
    this.spaceAllowed = true,
  }) : _models = models ?? const [];

  final List<LocalModel> _models;
  final EngineMemory? memoryData;
  StorageStats? storage;
  bool failDownload;
  bool spaceAllowed;
  int startCalls = 0;
  int downloadCalls = 0;
  int revokeCalls = 0;
  final List<String> revokedIds = [];
  bool failDelete = false;
  bool failCalibrate = false;
  TerminalDownloadState? pendingTerminalDownload;
  List<({String fileName, String url, int expectedBytes})> lastDownloadFiles =
      const [];
  final List<({String requestId, bool approved, String code})>
  pairingResponses = [];
  ValueChanged<IncomingPairingRequest>? _pairingListener;
  VoidCallback? _appResumedListener;
  RemoteBridgeStatus _bridge = const RemoteBridgeStatus(
    enginePort: 18080,
    usbPort: 8080,
    pairedClientsCount: 2,
    pairedClients: [
      PairedClientInfo(
        id: 'pc-1',
        clientName: 'Tarkh Desktop',
        createdAtMs: 1700000000000,
        lastUsedAtMs: 1700000060000,
      ),
      PairedClientInfo(
        id: 'pc-2',
        clientName: 'Linux Workstation',
        createdAtMs: 1700000010000,
        lastUsedAtMs: 1700000010000,
      ),
    ],
  );

  void emitPairing(IncomingPairingRequest req) {
    _pairingListener?.call(req);
  }

  void emitAppResumed() {
    _appResumedListener?.call();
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
  Future<EngineMemory> memory() async {
    if (memoryData == null) {
      throw StateError('memory telemetry unavailable');
    }
    return memoryData!;
  }

  @override
  Future<StorageStats?> storageStats() async => storage;

  @override
  Future<RemoteBridgeStatus> bridgeStatus() async => _bridge;

  @override
  Future<RemoteBridgeStatus> setAutoUnloadOnExit(bool enabled) async => _bridge;

  @override
  Future<String?> getInitialDeepLink() async => null;

  @override
  Future<void> keepAwake(bool enabled) async {}

  @override
  Future<({bool running, String? error})> status() async =>
      (running: true, error: null);

  @override
  void onImportProgress(ValueChanged<ImportProgress>? listener) {}

  @override
  void onBundleDownloadProgress(
    ValueChanged<BundleDownloadProgress>? listener,
  ) {}

  @override
  void onContinuityEvents({
    ValueChanged<String>? onRemoteShutdown,
    ValueChanged<RemoteBridgeStatus>? onBridgeChanged,
    ValueChanged<String>? onDeepLink,
    ValueChanged<IncomingPairingRequest>? onPairingRequest,
  }) {
    _pairingListener = onPairingRequest;
  }

  @override
  void onAppResumed(VoidCallback? listener) {
    _appResumedListener = listener;
  }

  @override
  Future<TerminalDownloadState?> consumeTerminalDownloadState() async {
    final s = pendingTerminalDownload;
    pendingTerminalDownload = null;
    return s;
  }

  @override
  Future<void> delete(String id) async {
    if (failDelete) {
      throw PlatformException(
        code: 'native_engine',
        message: 'Permission denied deleting $id',
      );
    }
  }

  @override
  Future<DeviceCalibration> calibrate() async {
    if (failCalibrate) {
      throw PlatformException(
        code: 'native_engine',
        message: 'Calibration benchmark timed out',
      );
    }
    return super.calibrate();
  }

  @override
  Future<BundleSpaceCheckResult> hasEnoughSpaceForBundle(
    int totalBytes, {
    List<String> fileNames = const [],
  }) async {
    final avail = storage?.availableBytes ?? 256 * 1024 * 1024;
    final headroom = 512 * 1024 * 1024;
    final onDisk = storage?.existingPartBytesForFiles(fileNames) ?? 0;
    final remaining = (totalBytes - onDisk).clamp(0, totalBytes);
    final required = remaining + headroom;
    return (
      hasEnoughSpace: spaceAllowed && avail >= required,
      requiredBytes: required,
      remainingBytes: remaining,
      availableBytes: avail,
      headroomBytes: headroom,
    );
  }

  @override
  Future<BundleDownloadResult> downloadBundle({
    required String modelId,
    String modelName = '',
    required List<({String fileName, String url, int expectedBytes})> files,
    DownloadSource downloadSource = DownloadSource.auto,
  }) async {
    downloadCalls++;
    lastDownloadFiles = files;
    if (failDownload) {
      throw PlatformException(
        code: 'network',
        message: 'Network connection lost while downloading.',
      );
    }
    final total = files.fold(0, (s, f) => s + f.expectedBytes);
    return (ok: true, downloadedCount: files.length, totalBytes: total);
  }

  @override
  Future<bool> respondPairingRequest({
    required String requestId,
    required bool approved,
    String code = '',
  }) async {
    pairingResponses.add((requestId: requestId, approved: approved, code: code));
    if (approved) {
      _bridge = RemoteBridgeStatus(
        enginePort: 18080,
        usbPort: 8080,
        pairedClientsCount: _bridge.pairedClientsCount + 1,
        pairedClients: _bridge.pairedClients,
      );
    }
    return true;
  }

  @override
  Future<RemoteBridgeStatus> revokePairedClient(String id) async {
    revokedIds.add(id);
    final kept = _bridge.pairedClients.where((p) => p.id != id).toList();
    _bridge = RemoteBridgeStatus(
      enginePort: 18080,
      usbPort: 8080,
      pairedClientsCount: kept.length,
      pairedClients: kept,
    );
    return _bridge;
  }

  @override
  Future<RemoteBridgeStatus> revokePairedClients() async {
    revokeCalls++;
    _bridge = const RemoteBridgeStatus(
      enginePort: 18080,
      usbPort: 8080,
      pairedClientsCount: 0,
      pairedClients: [],
    );
    return _bridge;
  }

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
    startCalls++;
    return (port: 18080, key: 'tk-sec-test-key', projector: null);
  }
}

EngineMemory _makeMem({
  required double totalGib,
  required double availGib,
  int thermalStatus = 0,
  int swapUsed = 0,
}) => EngineMemory(
  available: (availGib * 1073741824).round(),
  total: (totalGib * 1073741824).round(),
  model: null,
  kind: null,
  loaded: false,
  optimized: true,
  cacheBytes: 0,
  cacheLimit: 0,
  thermalStatus: thermalStatus,
  thermalHeadroom: thermalStatus >= 2 ? 0.28 : 0.92,
  ignoringBatteryOptimizations: true,
  quantaCoreIsa: 'arm64-i8mm',
  swapUsed: swapUsed,
  vkLockedMib: 0,
  batteryWatts: 3.4,
  batteryTempC: thermalStatus >= 2 ? 43.2 : 33.5,
);

void main() {
  testWidgets(
    '1-Tap USB-C Pairing banner shows 6-digit code with Allow/Deny & triggers native response',
    (tester) async {
      final native = _SecUxNative(memoryData: _makeMem(totalGib: 12, availGib: 7));
      final vm = ChatViewModel(
        client: _CapturingLlamaClient(turns: const []),
        prefsStore: _MemPrefs(initial: const ChatSettings(useEmbedded: true)),
        nativeEngine: native,
      );
      addTearDown(vm.dispose);

      await vm.init();
      await tester.pumpWidget(QuantaApp(viewModel: vm));
      await tester.pumpAndSettle();

      native.emitPairing(
        IncomingPairingRequest(
          requestId: 'req-42',
          clientName: 'Tarkh Desktop',
          code: '123456',
          displayCode: '123-456',
          expiresAtMs: DateTime.now().millisecondsSinceEpoch + 60000,
          expiresInSeconds: 60,
        ),
      );
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('chat_pairing_request_banner')),
        findsOneWidget,
      );
      expect(
        find.text('Allow Tarkh Desktop to connect? Code: 123-456'),
        findsOneWidget,
      );

      await tester.tap(find.byKey(const Key('pairing_allow_btn')));
      await tester.pumpAndSettle();

      expect(native.pairingResponses.length, 1);
      expect(native.pairingResponses.single.requestId, 'req-42');
      expect(native.pairingResponses.single.approved, isTrue);
      expect(find.byKey(const Key('chat_pairing_request_banner')), findsNothing);

      // Verify Deny path as well
      native.emitPairing(
        IncomingPairingRequest(
          requestId: 'req-43',
          clientName: 'Unknown Laptop',
          code: '987654',
          displayCode: '987-654',
          expiresAtMs: DateTime.now().millisecondsSinceEpoch + 60000,
          expiresInSeconds: 60,
        ),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('pairing_deny_btn')));
      await tester.pumpAndSettle();
      expect(native.pairingResponses.last.requestId, 'req-43');
      expect(native.pairingResponses.last.approved, isFalse);
    },
  );

  testWidgets(
    'Separate error channels show accurate title/action & download errors NEVER reload an unrelated model',
    (tester) async {
      const localModel = LocalModel(
        id: 'folder:models/Nanbeige4.3-3B-Tarkh-v2.tarkh',
        name: 'Nanbeige4.3-3B-Tarkh-v2.tarkh',
        bytes: 2093796556,
        isProjector: false,
        parts: 1,
        source: 'folder',
      );
      final native = _SecUxNative(
        models: const [localModel],
        memoryData: _makeMem(totalGib: 12, availGib: 7),
        storage: const StorageStats(
          availableBytes: 30 * 1073741824,
          totalBytes: 128 * 1073741824,
        ),
        failDownload: true,
      );
      final vm = ChatViewModel(
        client: _CapturingLlamaClient(turns: const []),
        prefsStore: _MemPrefs(initial: const ChatSettings(useEmbedded: true)),
        nativeEngine: native,
      );
      addTearDown(vm.dispose);

      await vm.init();
      await tester.pumpWidget(QuantaApp(viewModel: vm));
      await tester.pumpAndSettle();

      final targetBundle = ModelCatalog.all.firstWhere(
        (m) => m.supportsDirectDownload,
      );
      await vm.downloadCatalogBundle(targetBundle);
      await tester.pumpAndSettle();

      expect(vm.uiError?.kind, UiErrorKind.download);
      expect(find.byKey(const Key('chat_engine_error_banner')), findsOneWidget);
      expect(find.text('Download failed'), findsOneWidget);
      expect(find.text('Engine failed to start'), findsNothing);
      expect(find.text('Retry download'), findsOneWidget);

      // Tapping Retry download retries the download, NEVER reloading any model!
      native.failDownload = false;
      final startsBefore = native.startCalls;
      final dlsBefore = native.downloadCalls;
      await tester.tap(find.byKey(const Key('engine_error_retry_btn')));
      await tester.pumpAndSettle();
      expect(native.startCalls, startsBefore);
      expect(native.downloadCalls, dlsBefore + 1);
      expect(vm.uiError, isNull);
    },
  );

  testWidgets(
    'Continue truncated response sends continue_final_message + disableThink without fake user turn or think toggle mutation',
    (tester) async {
      final client = _CapturingLlamaClient(
        turns: const [
          [
            ChatStreamEvent(
              reasoningDelta: 'Initial thought',
              contentDelta: 'Part one of the answer',
              tokens: 50,
              finishReason: 'length',
            ),
          ],
          [
            ChatStreamEvent(
              contentDelta: ' and part two cleanly appended.',
              tokens: 30,
              finishReason: 'stop',
            ),
          ],
        ],
      );
      final vm = ChatViewModel(
        client: client,
        prefsStore: _MemPrefs(
          initial: const ChatSettings(
            useEmbedded: false,
            think: true,
            effort: 'high',
            language: AppLanguage.en,
          ),
        ),
        nativeEngine: _SecUxNative(memoryData: _makeMem(totalGib: 12, availGib: 7)),
      );
      addTearDown(vm.dispose);

      await vm.init();
      await tester.pumpWidget(QuantaApp(viewModel: vm));
      await tester.pumpAndSettle();

      await vm.sendMessage('Write a long explanation');
      await tester.pumpAndSettle();

      expect(vm.settings.think, isTrue);
      expect(vm.canContinueLast, isTrue);
      expect(vm.messages.length, 2);

      // Track whether settings.think ever flickers to false during continue
      var thinkEverFlippedOff = false;
      void spy() {
        if (!vm.settings.think) thinkEverFlippedOff = true;
      }

      vm.addListener(spy);
      await tester.tap(find.byKey(const Key('continue_generation_btn')));
      await tester.pumpAndSettle();
      vm.removeListener(spy);

      expect(thinkEverFlippedOff, isFalse);
      expect(vm.settings.think, isTrue);
      expect(vm.messages.length, 2);
      expect(
        vm.messages.last.text,
        'Part one of the answer and part two cleanly appended.',
      );

      // Verify exact wire payload of the continuation request
      expect(client.bodies.length, 2);
      final contBody = client.bodies[1];
      expect(contBody['continue_final_message'], isTrue);
      expect(contBody['add_generation_prompt'], isFalse);
      expect(contBody['reasoning_effort'], 'none');
      final tplKwargs = contBody['chat_template_kwargs'] as Map;
      expect(tplKwargs['think'], isFalse);
      expect(tplKwargs['effort'], 'none');
      final sentMsgs = contBody['messages'] as List;
      // Must contain ONLY [system (language lock), user, assistant] — NO injected fake user turn!
      final nonSystemMsgs = sentMsgs
          .where((m) => (m as Map)['role'] != 'system')
          .toList();
      expect(nonSystemMsgs.length, 2);
      expect((nonSystemMsgs[0] as Map)['role'], 'user');
      expect((nonSystemMsgs[1] as Map)['role'], 'assistant');
      expect((nonSystemMsgs[1] as Map)['content'], 'Part one of the answer');
    },
  );

  testWidgets(
    'Auto-reload RAM guard checks available RAM, fails safe on null telemetry, and shows tap-to-load banner on ChatScreen',
    (tester) async {
      const model = LocalModel(
        id: 'folder:models/MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh',
        name: 'MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh',
        bytes: 4400 * 1024 * 1024, // ~4.3 GiB
        isProjector: false,
        parts: 1,
        source: 'folder',
      );

      // 1. Fail-safe when memory telemetry is null
      final nullMemNative = _SecUxNative(models: const [model], memoryData: null);
      final vmNull = ChatViewModel(
        client: _CapturingLlamaClient(turns: const []),
        prefsStore: _MemPrefs(
          initial: const ChatSettings(useEmbedded: true),
          lastLoadedModelId: model.id,
        ),
        nativeEngine: nullMemNative,
      );
      addTearDown(vmNull.dispose);
      expect(vmNull.canSafelyAutoReload(model, null), isFalse);

      // 2. Reject when total RAM is 12 GB but available RAM is only 1.8 GiB
      expect(
        vmNull.canSafelyAutoReload(
          model,
          _makeMem(totalGib: 12, availGib: 1.8),
        ),
        isFalse,
      );

      // 3. Startup skips auto-reload and renders friendly tap-to-load banner
      await vmNull.init();
      expect(nullMemNative.startCalls, 0);
      expect(vmNull.skippedAutoReloadModel?.id, model.id);

      await tester.pumpWidget(QuantaApp(viewModel: vmNull));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const Key('chat_skipped_autoreload_banner')),
        findsOneWidget,
      );
      await tester.tap(find.byKey(const Key('skipped_autoreload_load_btn')));
      await tester.pumpAndSettle();
      expect(nullMemNative.startCalls, 1);
      expect(
        find.byKey(const Key('chat_skipped_autoreload_banner')),
        findsNothing,
      );
    },
  );

  testWidgets(
    'Thermal warning banner is visible on main ChatScreen (thermalStatus >= 2) and Switch to Eco applies immediately',
    (tester) async {
      const model = LocalModel(
        id: 'folder:models/Nanbeige4.3-3B-Tarkh-v2.tarkh',
        name: 'Nanbeige4.3-3B-Tarkh-v2.tarkh',
        bytes: 2093796556,
        isProjector: false,
        parts: 1,
        source: 'folder',
      );
      final native = _SecUxNative(
        models: const [model],
        memoryData: _makeMem(totalGib: 12, availGib: 7, thermalStatus: 3),
      );
      final vm = ChatViewModel(
        client: _CapturingLlamaClient(turns: const []),
        prefsStore: _MemPrefs(
          initial: const ChatSettings(
            useEmbedded: true,
            powerProfile: PowerProfile.sweetSpot,
          ),
          lastLoadedModelId: model.id,
        ),
        nativeEngine: native,
      );
      addTearDown(vm.dispose);

      await vm.init();
      await tester.pumpWidget(QuantaApp(viewModel: vm));
      await tester.pumpAndSettle();
      expect(native.startCalls, 1);

      expect(
        find.byKey(const Key('chat_thermal_warning_banner')),
        findsOneWidget,
      );
      expect(find.byKey(const Key('chat_thermal_eco_btn')), findsOneWidget);

      await tester.tap(find.byKey(const Key('chat_thermal_eco_btn')));
      await tester.pumpAndSettle();
      expect(vm.settings.powerProfile, PowerProfile.eco);
      expect(vm.settings.cpuCapPercent, 60);
      expect(vm.settings.gpuCapPercent, 40);
      // Immediately reloaded active model with Eco limits!
      expect(native.startCalls, 2);
    },
  );

  testWidgets(
    'New Chat clears conversation and Undo SnackBar restores all messages',
    (tester) async {
      final client = _CapturingLlamaClient(
        turns: const [
          [
            ChatStreamEvent(
              contentDelta: 'Remembered reply!',
              tokens: 10,
              finishReason: 'stop',
            ),
          ],
        ],
      );
      final vm = ChatViewModel(
        client: client,
        prefsStore: _MemPrefs(initial: const ChatSettings(useEmbedded: false)),
        nativeEngine: _SecUxNative(memoryData: _makeMem(totalGib: 12, availGib: 7)),
      );
      addTearDown(vm.dispose);

      await vm.init();
      await tester.pumpWidget(QuantaApp(viewModel: vm));
      await tester.pumpAndSettle();

      await vm.sendMessage('Keep this chat');
      await tester.pumpAndSettle();
      expect(vm.messages.length, 2);

      await tester.tap(find.byTooltip('New chat'));
      await tester.pumpAndSettle();
      expect(vm.messages, isEmpty);
      expect(find.text('Started a new chat'), findsOneWidget);
      expect(find.text('Undo'), findsOneWidget);

      await tester.tap(find.text('Undo'));
      await tester.pumpAndSettle();
      expect(vm.messages.length, 2);
      expect(vm.messages.first.text, 'Keep this chat');
      expect(vm.messages.last.text, 'Remembered reply!');
    },
  );

  testWidgets(
    'Simple mode hides ZRAM/Sweet-Spot/RAM Library jargon, persists Expert mode & disables Download on low storage',
    (tester) async {
      debugDefaultTargetPlatformOverride = TargetPlatform.android;
      addTearDown(() => debugDefaultTargetPlatformOverride = null);

      final prefs = _MemPrefs(initial: const ChatSettings(useEmbedded: true));
      final native = _SecUxNative(
        memoryData: _makeMem(
          totalGib: 12,
          availGib: 7,
          swapUsed: 256 * 1024 * 1024,
        ),
        storage: const StorageStats(
          availableBytes: 400 * 1024 * 1024, // 400 MiB — not enough for any bundle!
          totalBytes: 64 * 1073741824,
        ),
        spaceAllowed: false,
      );
      final vm = ChatViewModel(
        client: _CapturingLlamaClient(turns: const []),
        prefsStore: prefs,
        nativeEngine: native,
      );
      addTearDown(vm.dispose);
      await vm.init();

      // 1. ModelLibrarySheet disables download with "Not enough storage"
      var downloadInvoked = false;
      await tester.pumpWidget(
        MaterialApp(
          theme: QuantaTheme.light(),
          home: Scaffold(
            body: ModelLibrarySheet(
              memory: vm.memory,
              storageStats: vm.storageStats,
              installedModels: const [],
              onOpenUrl: (_) async {},
              onDownloadBundle: (_) async {
                downloadInvoked = true;
              },
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('Not enough storage'), findsAtLeastNWidgets(1));
      expect(downloadInvoked, isFalse);

      // 2. EngineSheet Simple mode hides ZRAM, Sweet-Spot, RAM Library; persists Expert mode
      await tester.pumpWidget(
        MaterialApp(
          theme: QuantaTheme.light(),
          home: Scaffold(
            body: EngineSheet(
              viewModel: vm,
              initialTab: EngineHubTab.models,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('Catalog'), findsOneWidget);
      expect(find.text('RAM Library'), findsNothing);

      await tester.tap(find.byKey(const Key('hub_tab_advanced')));
      await tester.pumpAndSettle();
      expect(find.textContaining('ZRAM'), findsNothing);
      expect(find.text('Sweet-Spot'), findsNothing);
      expect(find.text('Balanced'), findsOneWidget);

      await tester.tap(find.byKey(const Key('advanced_mode_expert')));
      await tester.pumpAndSettle();
      expect((await prefs.load()).expertMode, isTrue);
      expect(find.textContaining('ZRAM'), findsOneWidget);
      expect(find.text('Sweet-Spot'), findsOneWidget);
    },
  );

  testWidgets(
    'Per-file expectedBytes, .part-aware resume enablement, terminal state reconciliation, pairing conflict guard, per-PC revocation & reclassified errors',
    (tester) async {
      final multiFileModel = ModelCatalog.all.firstWhere(
        (m) => m.supportsDirectDownload && m.companions.isNotEmpty,
      );
      final baseFile = multiFileModel.bundleDownloadFiles.first;
      final compFile = multiFileModel.bundleDownloadFiles[1];
      // 1. Per-file expectedBytes MUST NOT assign bundleTotalBytes to file 0!
      expect(baseFile.expectedBytes, lessThan(multiFileModel.bundleTotalBytes));
      expect(compFile.expectedBytes, greaterThan(0));
      expect(
        multiFileModel.bundleDownloadFiles.fold(
          0,
          (s, f) => s + f.expectedBytes,
        ),
        multiFileModel.bundleTotalBytes,
      );

      // 2. Resume with existing .part occupying 85% of bundle MUST enable button even when freeSpace < bundleTotal!
      final existingPartBytes = (multiFileModel.bundleTotalBytes * 0.85).round();
      final remaining = multiFileModel.bundleTotalBytes - existingPartBytes;
      final tightFree = remaining + 700 * 1024 * 1024; // > remaining + 512 MiB, < bundleTotal
      expect(tightFree, lessThan(multiFileModel.bundleTotalBytes));

      final native = _SecUxNative(
        memoryData: _makeMem(totalGib: 12, availGib: 7),
        storage: StorageStats(
          availableBytes: tightFree,
          totalBytes: 64 * 1073741824,
          partBytesByFile: {baseFile.fileName: existingPartBytes},
        ),
      );
      final vm = ChatViewModel(
        client: _CapturingLlamaClient(turns: const []),
        prefsStore: _MemPrefs(initial: const ChatSettings(useEmbedded: true)),
        nativeEngine: native,
      );
      addTearDown(vm.dispose);
      await vm.init();

      expect(vm.hasEnoughSpaceForCatalogBundle(multiFileModel), isTrue);
      final res = await vm.downloadCatalogBundle(multiFileModel);
      expect(res?.ok, isTrue);
      expect(native.lastDownloadFiles.first.expectedBytes, baseFile.expectedBytes);
      expect(native.lastDownloadFiles[1].expectedBytes, compFile.expectedBytes);

      // 3. Reconciling terminal download failure after backgrounding surfaces download error cleanly
      native.pendingTerminalDownload = (
        status: 'failed',
        modelId: multiFileModel.id,
        modelName: multiFileModel.name,
        error: 'Network timeout during background download.',
        totalBytes: 0,
        activeSource: 'huggingface',
      );
      native.emitAppResumed();
      await tester.pump();
      expect(vm.uiError?.kind, UiErrorKind.download);
      expect(vm.uiError?.message, contains('Network timeout'));

      // 4. Pairing never silently overwrites an active pending request & binds confirmation to requestId + code
      native.emitPairing(
        const IncomingPairingRequest(
          requestId: 'req-first',
          clientName: 'Trusted Laptop',
          code: '123456',
          displayCode: '123-456',
          expiresAtMs: 9999999999999,
        ),
      );
      native.emitPairing(
        const IncomingPairingRequest(
          requestId: 'req-hijack',
          clientName: 'Evil Local App',
          code: '999999',
          displayCode: '999-999',
          expiresAtMs: 9999999999999,
        ),
      );
      expect(vm.pendingPairingRequest?.requestId, 'req-first');
      // Wrong code is rejected locally before even reaching native!
      expect(
        await vm.respondToPairingRequest(
          true,
          requestId: 'req-first',
          code: '000000',
        ),
        isFalse,
      );
      expect(vm.pendingPairingRequest?.requestId, 'req-first');
      // Matching requestId + code succeeds!
      expect(
        await vm.respondToPairingRequest(
          true,
          requestId: 'req-first',
          code: '123-456',
        ),
        isTrue,
      );
      expect(native.pairingResponses.last.requestId, 'req-first');
      expect(native.pairingResponses.last.code, '123456');

      // 5. Per-PC revocation removes ONLY the chosen PC
      await vm.revokePairedClient('pc-1', clientName: 'Tarkh Desktop');
      expect(native.revokedIds, ['pc-1']);
      expect(vm.remoteBridge.pairedClients.map((p) => p.id), ['pc-2']);

      // 6. Reclassified storage/calibration errors NEVER blame UiErrorKind.engineStart!
      native.failDelete = true;
      await vm.deleteModel(
        const LocalModel(
          id: 'folder:test.tarkh',
          name: 'test.tarkh',
          bytes: 1024,
          isProjector: false,
          parts: 1,
          source: 'folder',
        ),
      );
      expect(vm.uiError?.kind, UiErrorKind.storage);

      native.failCalibrate = true;
      await vm.runCalibration();
      expect(vm.uiError?.kind, UiErrorKind.general);
    },
  );
}
