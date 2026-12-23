import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:material_ui/material_ui.dart';
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/domain/models/app_language.dart';
import 'package:quanta_app/domain/models/attachment.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:quanta_app/domain/models/exposure_policy.dart';
import 'package:quanta_app/main.dart';
import 'package:quanta_app/ui/core/quanta_theme.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';
import 'package:quanta_app/ui/widgets/tarkh_toast.dart';
import 'package:shared_preferences/shared_preferences.dart';

class _MemPrefs extends PrefsStore {
  _MemPrefs([this._settings = const ChatSettings()]);
  ChatSettings _settings;

  @override
  Future<ChatSettings> load() async => _settings;

  @override
  Future<void> save(ChatSettings settings) async {
    _settings = settings;
  }
}

class _StubClient extends LlamaClient {
  @override
  Future<LlamaCapabilities?> fetchLlamaCapabilities(
    ExposurePolicy policy,
    String apiKey,
  ) async => const LlamaCapabilities(vision: true, contextSize: 32768);

  @override
  Future<List<ServedModel>> fetchModels(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 6),
  }) async => const [
    ServedModel(
      id: 'quanta-local',
      vision: true,
      isLlamaCpp: true,
    ),
  ];

  @override
  Stream<ChatStreamEvent> streamCompletion({
    required ExposurePolicy policy,
    required String apiKey,
    required Map<String, dynamic> body,
    required http.Client requestClient,
  }) async* {
    yield const ChatStreamEvent(
      contentDelta: 'Réponse rapide locale confirmée.',
      tokens: 42,
      promptTokens: 200,
      cachedPromptTokens: 120,
      tokensPerSecond: 19.4,
      finishReason: 'stop',
    );
  }
}

class _CacheNativeEngine extends NativeEngine {
  _CacheNativeEngine();

  int purgeCalls = 0;

  static const _model = LocalModel(
    id: 'folder:Qwen4-35B-A3B-Tarkh-v2-PV/model.tarkh',
    name: 'Qwen4-35B-A3B-Tarkh-v2-PV.tarkh',
    fileName: 'model.tarkh',
    parentDir: 'Qwen4-35B-A3B-Tarkh-v2-PV',
    format: 'tarkh',
    bytes: 9438519104,
    isProjector: false,
    parts: 1,
    source: 'folder',
  );

  static const _ple = LocalModel(
    id: 'folder:models/qwen4_ple.tarkh',
    name: 'qwen4_ple.tarkh',
    fileName: 'qwen4_ple.tarkh',
    format: 'tarkh',
    bytes: 5444000000,
    isProjector: false,
    isCompanion: true,
    parts: 1,
    source: 'folder',
  );

  @override
  Future<bool> available() async => true;

  @override
  Future<String?> chatDirectory() async => null;

  @override
  Future<void> setLanguage(AppLanguage language) async {}

  @override
  Future<List<LocalModel>> list() async => const [_model, _ple];

  @override
  Future<({bool running, String? error})> status() async =>
      (running: true, error: null);

  @override
  Future<RemoteBridgeStatus> bridgeStatus() async =>
      const RemoteBridgeStatus(enginePort: 18080, usbPort: 8080);

  @override
  Future<RemoteBridgeStatus> setAutoUnloadOnExit(bool enabled) async =>
      const RemoteBridgeStatus(enginePort: 18080, usbPort: 8080);

  @override
  Future<String?> getInitialDeepLink() async => null;

  @override
  Future<void> keepAwake(bool enabled) async {}

  @override
  Future<StorageStats?> storageStats() async => null;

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
  }) {}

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
  }) async => (port: 18080, key: 'test-key', projector: 'mmproj');

  @override
  Future<EngineMemory> memory() async => const EngineMemory(
    available: 7 * 1073741824,
    total: 12 * 1073741824,
    model: 2 * 1073741824,
    kind: 'tarkh',
    loaded: true,
    optimized: true,
    cacheBytes: 32 * 1048576,
    cacheLimit: 256 * 1048576,
    thermalStatus: 0,
    thermalHeadroom: 0.9,
    ignoringBatteryOptimizations: true,
    quantaCoreIsa: 'i8mm',
    swapUsed: 0,
    vkLockedMib: 0,
    batteryWatts: 3.4,
    batteryTempC: 34.2,
  );

  @override
  Future<void> purgeCache() async {
    purgeCalls++;
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUp(() {
    SharedPreferences.setMockInitialValues({});
  });

  tearDown(dismissTarkhToast);

  group('showTarkhToast non-blocking top pill', () {
    testWidgets(
      'anchors at SafeArea top + 56px, respects maxWidth 340, auto-dismisses, and never blocks bottom controls',
      (tester) async {
        tester.view.physicalSize = const Size(360, 780);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        var topBtnTaps = 0;
        var sideBtnTaps = 0;
        var bottomSendTaps = 0;
        final composerCtrl = TextEditingController();
        addTearDown(composerCtrl.dispose);

        late BuildContext capturedCtx;

        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.light(),
            builder: (context, child) => MediaQuery(
              data: MediaQuery.of(
                context,
              ).copyWith(padding: const EdgeInsets.only(top: 32)),
              child: child!,
            ),
            home: Scaffold(
              body: Builder(
                builder: (ctx) {
                  capturedCtx = ctx;
                  return SafeArea(
                    child: Stack(
                      children: [
                        Column(
                          children: [
                            SizedBox(
                              height: 48,
                              child: Row(
                                children: [
                                  TextButton(
                                    key: const Key('header_btn'),
                                    onPressed: () => topBtnTaps++,
                                    child: const Text('Header'),
                                  ),
                                ],
                              ),
                            ),
                            const Spacer(),
                            Padding(
                              padding: const EdgeInsets.all(12),
                              child: Row(
                                children: [
                                  Expanded(
                                    child: TextField(
                                      key: const Key('bottom_composer'),
                                      controller: composerCtrl,
                                    ),
                                  ),
                                  FilledButton(
                                    key: const Key('bottom_send_btn'),
                                    onPressed: () => bottomSendTaps++,
                                    child: const Text('Send'),
                                  ),
                                ],
                              ),
                            ),
                          ],
                        ),
                        // Narrow side target to the left of a compact centered pill
                        Positioned(
                          top: 56,
                          left: 4,
                          child: SizedBox(
                            width: 32,
                            height: 36,
                            child: GestureDetector(
                              key: const Key('side_pass_through_btn'),
                              behavior: HitTestBehavior.opaque,
                              onTap: () => sideBtnTaps++,
                            ),
                          ),
                        ),
                      ],
                    ),
                  );
                },
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        showTarkhToast(capturedCtx, 'Cache du chat purgé');
        await tester.pumpAndSettle();

        final pillFinder = find.byKey(const Key('tarkh_toast_pill'));
        expect(pillFinder, findsOneWidget);
        expect(find.text('Cache du chat purgé'), findsOneWidget);
        expect(find.byType(SnackBar), findsNothing);

        final pillRect = tester.getRect(pillFinder);
        final headerRect = tester.getRect(find.byKey(const Key('header_btn')));
        final composerRect = tester.getRect(
          find.byKey(const Key('bottom_composer')),
        );
        final sendRect = tester.getRect(
          find.byKey(const Key('bottom_send_btn')),
        );

        // Anchored at SafeArea top (32) + 56px = 88px, centered, <= 340px wide
        expect(pillRect.top, closeTo(32.0 + kTarkhToastTopOffset, 0.5));
        expect(pillRect.width, lessThanOrEqualTo(340.0));
        expect(pillRect.center.dx, closeTo(180.0, 1.0));
        // Cleanly below top header and completely clear of bottom composer/send
        expect(pillRect.top, greaterThanOrEqualTo(headerRect.bottom));
        expect(pillRect.overlaps(composerRect), isFalse);
        expect(pillRect.overlaps(sendRect), isFalse);

        // Outer area is strictly non-blocking: header, side margin & bottom composer work!
        await tester.tap(find.byKey(const Key('header_btn')));
        await tester.tap(find.byKey(const Key('side_pass_through_btn')));
        await tester.enterText(
          find.byKey(const Key('bottom_composer')),
          'Bonjour Tarkh',
        );
        await tester.tap(find.byKey(const Key('bottom_send_btn')));
        await tester.pump();

        expect(topBtnTaps, 1);
        expect(sideBtnTaps, 1);
        expect(bottomSendTaps, 1);
        expect(composerCtrl.text, 'Bonjour Tarkh');
        expect(pillFinder, findsOneWidget);

        // Auto-dismisses cleanly after default 2.2s duration
        await tester.pump(const Duration(milliseconds: 2250));
        await tester.pumpAndSettle();
        expect(pillFinder, findsNothing);
      },
    );

    testWidgets(
      'replaces previous toast immediately without stacking, dismisses on tap/swipe-up, and runs inline action',
      (tester) async {
        late BuildContext capturedCtx;
        var undoCalls = 0;

        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.dark(),
            home: Scaffold(
              body: Builder(
                builder: (ctx) {
                  capturedCtx = ctx;
                  return const SizedBox.expand();
                },
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Rapid-fire replacement: never queues or stacks
        showTarkhToast(capturedCtx, 'First notice');
        await tester.pump(const Duration(milliseconds: 50));
        showTarkhToast(capturedCtx, 'Second notice');
        await tester.pump(const Duration(milliseconds: 50));
        showTarkhToast(capturedCtx, 'Cache du chat purgé');
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('tarkh_toast_pill')), findsOneWidget);
        expect(find.text('First notice'), findsNothing);
        expect(find.text('Second notice'), findsNothing);
        expect(find.text('Cache du chat purgé'), findsOneWidget);

        // Tap pill dismisses immediately
        await tester.tap(find.byKey(const Key('tarkh_toast_pill')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('tarkh_toast_pill')), findsNothing);

        // Swipe up dismisses immediately
        showTarkhToast(capturedCtx, 'Swipe me up', isError: true);
        await tester.pumpAndSettle();
        expect(find.text('Swipe me up'), findsOneWidget);
        await tester.fling(
          find.byKey(const Key('tarkh_toast_pill')),
          const Offset(0, -120),
          600,
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('tarkh_toast_pill')), findsNothing);

        // Inline action button triggers callback and dismisses toast
        showTarkhToast(
          capturedCtx,
          'Nouvelle discussion démarrée',
          actionLabel: 'Annuler',
          onAction: () => undoCalls++,
        );
        await tester.pumpAndSettle();
        expect(find.text('Nouvelle discussion démarrée'), findsOneWidget);
        expect(find.byKey(const Key('tarkh_toast_action_btn')), findsOneWidget);
        await tester.tap(find.byKey(const Key('tarkh_toast_action_btn')));
        await tester.pumpAndSettle();
        expect(undoCalls, 1);
        expect(find.byKey(const Key('tarkh_toast_pill')), findsNothing);
      },
    );

    testWidgets(
      'handles narrow 360x780 viewport with French, Chinese, long action messages & 1.3x text scale (Light & Dark)',
      (tester) async {
        tester.view.physicalSize = const Size(360, 780);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final cases = <(String msg, String? action, bool isError)>[
          ('Cache du chat purgé', null, false),
          ('对话缓存已清除', null, false),
          (
            'Ce modèle est texte seul — passez sur Qwen4 + Vision ou un VLM dans Modèles.',
            'Modèles',
            false,
          ),
          (
            'Copiez d’abord un lien tarkh://pair (ou une adresse http://) depuis l’appareil serveur.',
            null,
            true,
          ),
        ];

        for (final theme in [QuantaTheme.light(), QuantaTheme.dark()]) {
          late BuildContext capturedCtx;
          await tester.pumpWidget(
            MaterialApp(
              theme: theme,
              builder: (context, child) => MediaQuery(
                data: MediaQuery.of(
                  context,
                ).copyWith(textScaler: const TextScaler.linear(1.3)),
                child: child!,
              ),
              home: Scaffold(
                body: Builder(
                  builder: (ctx) {
                    capturedCtx = ctx;
                    return const SizedBox.expand();
                  },
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();

          for (final (msg, action, isErr) in cases) {
            showTarkhToast(
              capturedCtx,
              msg,
              actionLabel: action,
              onAction: action != null ? () {} : null,
              isError: isErr,
            );
            await tester.pumpAndSettle();
            expect(tester.takeException(), isNull);
            final rect = tester.getRect(
              find.byKey(const Key('tarkh_toast_pill')),
            );
            expect(rect.width, lessThanOrEqualTo(340.0));
            expect(rect.left, greaterThanOrEqualTo(10.0));
            expect(rect.right, lessThanOrEqualTo(350.0));
            expect(rect.height, lessThan(84.0));
          }
          dismissTarkhToast();
          await tester.pump();
        }
      },
    );
  });

  group('ChatScreen zero-overlap A/B layout QA (360x780 & 412x915)', () {
    testWidgets(
      'Cache cleared toast (FR & ZH) never overlaps header actions, message metrics, vision strip, or bottom composer',
      (tester) async {
        debugDefaultTargetPlatformOverride = TargetPlatform.android;
        addTearDown(() => debugDefaultTargetPlatformOverride = null);

        final tinyPng = Uint8List.fromList(const <int>[
          0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
          0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
          0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
          0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, 0xC4,
          0x89, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41,
          0x54, 0x78, 0x9C, 0x63, 0x00, 0x01, 0x00, 0x00,
          0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00,
          0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE,
          0x42, 0x60, 0x82,
        ]);

        for (final cfg in [
          (
            size: const Size(360, 780),
            lang: AppLanguage.fr,
            expectedToast: 'Cache du chat purgé',
          ),
          (
            size: const Size(412, 915),
            lang: AppLanguage.zh,
            expectedToast: '对话缓存已清除',
          ),
        ]) {
          tester.view.physicalSize = cfg.size;
          tester.view.devicePixelRatio = 1.0;

          final native = _CacheNativeEngine();
          final vm = ChatViewModel(
            client: _StubClient(),
            prefsStore: _MemPrefs(
              ChatSettings(
                useEmbedded: true,
                language: cfg.lang,
                visionEnabled: true,
              ),
            ),
            nativeEngine: native,
          );
          await vm.init();
          await vm.loadModel(_CacheNativeEngine._model);

          await tester.pumpWidget(QuantaApp(viewModel: vm));
          await tester.pumpAndSettle();

          // Send a message so transcript has user bubble, assistant reply,
          // live tok/s pill, KV cache hit % pill, and context usage bar.
          await vm.sendMessage('Test affichage sans chevauchement');
          await tester.pumpAndSettle();

          // Attach a photo so the vision attachment strip is also visible above composer.
          vm.addAttachment(
            QuantaAttachment(
              name: 'photo.png',
              mime: 'image/png',
              size: tinyPng.length,
              bytes: tinyPng,
            ),
          );
          await tester.pumpAndSettle();

          // Open More options -> Clear chat cache
          final moreMenu = find.byIcon(Icons.more_horiz_rounded);
          expect(moreMenu, findsOneWidget);
          await tester.tap(moreMenu);
          await tester.pumpAndSettle();

          final clearCacheItem = find.byIcon(Icons.cleaning_services_outlined);
          expect(clearCacheItem, findsOneWidget);
          await tester.tap(clearCacheItem);
          await tester.pumpAndSettle();

          expect(native.purgeCalls, 1);
          expect(find.byType(SnackBar), findsNothing);
          expect(find.text(cfg.expectedToast), findsOneWidget);

          final toastRect = tester.getRect(
            find.byKey(const Key('tarkh_toast_pill')),
          );
          final moreBtnRect = tester.getRect(moreMenu);
          final composerFieldRect = tester.getRect(find.byType(TextField));
          final contextBarRect = tester.getRect(
            find.byKey(const Key('chat_context_usage_bar')),
          );
          final replyRect = tester.getRect(
            find.textContaining('Réponse rapide locale confirmée.'),
          );
          final kvHitRect = tester.getRect(find.text('60%'));

          // ZERO overlap with top header icons, reply text, KV hit %, composer, or context bar!
          expect(toastRect.top, greaterThanOrEqualTo(moreBtnRect.bottom));
          expect(toastRect.overlaps(replyRect), isFalse);
          expect(toastRect.overlaps(kvHitRect), isFalse);
          expect(toastRect.overlaps(composerFieldRect), isFalse);
          expect(toastRect.overlaps(contextBarRect), isFalse);

          // Composer stays immediately usable while toast is visible
          await tester.enterText(find.byType(TextField), 'Second message');
          await tester.pump();
          expect(find.text('Second message'), findsOneWidget);
          final layoutErr = tester.takeException();
          expect(
            layoutErr,
            isNull,
            reason: layoutErr is FlutterError
                ? layoutErr.diagnostics.join('\n')
                : '$layoutErr',
          );

          dismissTarkhToast();
          await tester.pump();
          vm.dispose();
        }

        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      },
    );
  });
}
