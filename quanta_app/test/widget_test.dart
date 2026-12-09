import 'dart:async';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:flutter/services.dart';
import 'package:http/http.dart' as http;
import 'package:quanta_app/data/services/bench_parser.dart';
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
import 'package:quanta_app/ui/features/models/engine_sheet.dart';
import 'package:quanta_app/ui/features/models/handoff_sheet.dart';
import 'package:quanta_app/ui/features/models/usb_dialog.dart';

class _FakePrefsStore extends PrefsStore {
  ChatSettings _stored = const ChatSettings();

  @override
  Future<ChatSettings> load() async => _stored;

  @override
  Future<void> save(ChatSettings settings) async {
    _stored = settings;
  }
}

class _FakeNativeEngine extends NativeEngine {
  @override
  Future<bool> available() async => false;

  @override
  Future<String?> chatDirectory() async => null;

  @override
  Future<
    ({
      Uint8List bytes,
      int width,
      int height,
      int originalBytes,
      String mime,
    })
  >
  compressImage(Uint8List bytes, {int maxDim = 1024, int quality = 82}) async =>
      (
        bytes: bytes,
        width: 0,
        height: 0,
        originalBytes: bytes.lengthInBytes,
        mime: 'image/jpeg',
      );
}

class _FakeLlamaClient extends LlamaClient {
  _FakeLlamaClient({this.engineSupportsBenchmark = false});

  final bool engineSupportsBenchmark;

  @override
  Future<LlamaCapabilities?> fetchLlamaCapabilities(
    ExposurePolicy policy,
    String apiKey,
  ) async => const LlamaCapabilities(vision: false);
  @override
  Future<List<ServedModel>> fetchModels(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 6),
  }) async => [
    ServedModel(
      id: 'Inkling-2-Mini-phone-QM',
      isLlamaCpp: engineSupportsBenchmark,
    ),
  ];

  @override
  Stream<ChatStreamEvent> streamCompletion({
    required ExposurePolicy policy,
    required String apiKey,
    required Map<String, dynamic> body,
    required http.Client requestClient,
  }) async* {
    yield const ChatStreamEvent(reasoningDelta: 'Réflexion étape 1.');
    yield const ChatStreamEvent(
      contentDelta: 'Réponse **Quanta** prête.',
      tokensPerSecond: 12.5,
      tokens: 18,
    );
  }
}

class _SlotClient extends _FakeLlamaClient {
  final prompts = <List<dynamic>>[];

  @override
  Future<List<ServedModel>> fetchModels(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 6),
  }) async => [ServedModel(id: 'quanta-local')];

  @override
  Stream<ChatStreamEvent> streamCompletion({
    required ExposurePolicy policy,
    required String apiKey,
    required Map<String, dynamic> body,
    required http.Client requestClient,
  }) async* {
    prompts.add(body['messages'] as List<dynamic>);
    yield ChatStreamEvent(
      contentDelta: prompts.length == 1 ? 'Paris' : 'Salut',
    );
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  test(
    'embedded turns wait for slot save and preserve the new user message',
    () async {
      debugDefaultTargetPlatformOverride = TargetPlatform.android;
      final directory = await Directory.systemTemp.createTemp(
        'quanta-slot-test-',
      );
      const channel = MethodChannel('test/quanta-slot');
      final messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      final saving = Completer<void>();
      final restores = <String>[];
      messenger.setMockMethodCallHandler(channel, (call) async {
        switch (call.method) {
          case 'available':
            return true;
          case 'chatDirectory':
            return directory.path;
          case 'list':
            return [];
          case 'start':
            return {'port': 8000, 'key': 'local'};
          case 'status':
            return {'running': true};
          case 'memory':
            return {
              'available': 1,
              'total': 1,
              'loaded': true,
              'optimized': true,
            };
          case 'restoreCache':
            restores.add(call.arguments['chat'] as String);
            return false;
          case 'saveCache':
            await saving.future;
        }
        return null;
      });
      final client = _SlotClient();
      final prefs = _FakePrefsStore()
        .._stored = const ChatSettings(useEmbedded: true);
      final vm = ChatViewModel(
        client: client,
        prefsStore: prefs,
        nativeEngine: NativeEngine(channel: channel),
      );
      try {
        await vm.init();
        await vm.loadModel(
          const LocalModel(
            id: 'm',
            name: 'm',
            bytes: 1,
            isProjector: false,
            parts: 1,
          ),
        );
        expect(await vm.sendMessage('Capitale de la France ?'), true);
        final second = vm.sendMessage('bonjour');
        await Future<void>.delayed(Duration.zero);
        expect(client.prompts, hasLength(1));
        saving.complete();
        expect(await second, true);
        expect(client.prompts.last, [
          {'role': 'user', 'content': 'Capitale de la France ?'},
          {'role': 'assistant', 'content': 'Paris'},
          {'role': 'user', 'content': 'bonjour'},
        ]);
        expect(restores, hasLength(1));
        vm.clearChat();
        expect(await vm.sendMessage('yo'), true);
        expect(client.prompts.last, [
          {'role': 'user', 'content': 'yo'},
        ]);
        expect(restores.toSet(), hasLength(2));
        await vm.listChats();
      } finally {
        if (!saving.isCompleted) saving.complete();
        vm.dispose();
        messenger.setMockMethodCallHandler(channel, null);
        debugDefaultTargetPlatformOverride = null;
        await directory.delete(recursive: true);
      }
    },
  );
  test(
    'exposurePolicy autorise loopback sans clé et bloque distant sans clé',
    () {
      final local = ExposurePolicy.evaluate(
        host: '127.0.0.1',
        port: 8080,
        apiKey: '',
      );
      expect(local.allowed, true);
      expect(local.keyRequired, false);
      expect(local.openaiBaseUrl, 'http://127.0.0.1:8080/v1');

      final remoteNoKey = ExposurePolicy.evaluate(
        host: '192.0.2.1',
        port: 8080,
        apiKey: '',
      );
      expect(remoteNoKey.allowed, false);
      expect(remoteNoKey.keyRequired, true);

      final remoteWithKey = ExposurePolicy.evaluate(
        host: '192.0.2.1',
        port: 8080,
        apiKey: 'secret-user',
      );
      expect(remoteWithKey.allowed, true);
    },
  );

  test('buildChatRequest respecte think on/off et pièces jointes', () {
    final on = buildChatRequest(
      settings: const ChatSettings(think: true, effort: 'high'),
      text: 'Bonjour',
    );
    expect(on['reasoning_effort'], 'high');
    expect((on['chat_template_kwargs'] as Map)['think'], true);

    final off = buildChatRequest(
      settings: const ChatSettings(think: false, effort: 'medium'),
      text: 'Bonjour',
    );
    expect(off['reasoning_effort'], 'none');
    expect((off['chat_template_kwargs'] as Map)['effort'], 'medium');

    final img = QuantaAttachment.fromImageBytes(
      name: 'test.png',
      mime: 'image/png',
      bytes: Uint8List.fromList([1, 2, 3]),
    );
    final withImg = buildChatRequest(
      settings: const ChatSettings(),
      text: 'Décris',
      attachments: [img],
    );
    final content =
        ((withImg['messages'] as List).first as Map)['content'] as List;
    expect(content.map((part) => (part as Map)['type']), ['image_url', 'text']);
  });

  test('parseLlamaBench lit le dernier tg', () {
    const sample =
        '| inkling | 8.96 GiB | CPU | pp512 | 4.20 ± 0.10 |\n'
        '| inkling | 8.96 GiB | CPU | tg128 | 3.75 ± 0.05 |';
    expect(parseLlamaBench(sample), 3.75);
  });

  test('splitThinkTags extrait le raisonnement inline', () {
    final res = splitThinkTags('<think>étape A</think>Réponse finale', '');
    expect(res.reasoning, 'étape A');
    expect(res.content, 'Réponse finale');
  });

  testWidgets('benchmark sheet has an opaque background in both themes', (
    tester,
  ) async {
    for (final supportsPrefill in [true, false]) {
      final vm = ChatViewModel(
        client: _FakeLlamaClient(engineSupportsBenchmark: supportsPrefill),
        prefsStore: _FakePrefsStore(),
        nativeEngine: _FakeNativeEngine(),
      );
      await vm.init();
      await tester.pumpWidget(
        QuantaApp(key: ValueKey(supportsPrefill), viewModel: vm),
      );
      for (final mode in [ThemeMode.light, ThemeMode.dark]) {
        vm.updateSettings(vm.settings.copyWith(themeMode: mode));
        await tester.pumpAndSettle();
        await tester.tap(find.byTooltip('More options'));
        await tester.pumpAndSettle();
        await tester.tap(find.text('Benchmark'));
        await tester.pumpAndSettle();
        expect(
          find.text(
            supportsPrefill
                ? 'Prefill and decode benchmark'
                : 'Throughput benchmark (tokens/s)',
          ),
          findsOneWidget,
        );
        final sheet = find.byType(BottomSheet);
        final modal = tester.widget<BottomSheet>(sheet);
        expect(modal.backgroundColor?.a, 1);
        await tester.tap(
          find.descendant(
            of: sheet,
            matching: find.byIcon(Icons.close_rounded),
          ),
        );
        await tester.pumpAndSettle();
      }
    }
  });

  testWidgets('dictation updates the unsent composer and can be edited', (
    tester,
  ) async {
    const channel = MethodChannel('dev.quanta/speech_input');
    const codec = StandardMethodCodec();
    final messenger = tester.binding.defaultBinaryMessenger;
    int? id;
    messenger.setMockMethodCallHandler(channel, (call) async {
      if (call.method == 'start') id = call.arguments['id'] as int;
      return null;
    });
    addTearDown(() => messenger.setMockMethodCallHandler(channel, null));
    final vm = ChatViewModel(
      client: _FakeLlamaClient(),
      prefsStore: _FakePrefsStore(),
      nativeEngine: _FakeNativeEngine(),
    );
    await vm.init();
    await tester.pumpWidget(QuantaApp(viewModel: vm));

    await tester.enterText(find.byType(TextField), 'Hello');
    await tester.tap(find.byTooltip('Dictate a message'));
    await tester.pump();
    expect(id, isNotNull);
    await messenger.handlePlatformMessage(
      channel.name,
      codec.encodeMethodCall(MethodCall('partial', {'id': id, 'text': 'draf'})),
      (_) {},
    );
    await tester.pump();
    expect(find.text('Hello draf'), findsOneWidget);
    await messenger.handlePlatformMessage(
      channel.name,
      codec.encodeMethodCall(
        MethodCall('finished', {'id': id, 'text': 'draft'}),
      ),
      (_) {},
    );
    await tester.pumpAndSettle();
    expect(find.text('Hello draft'), findsOneWidget);
    expect(tester.widget<TextField>(find.byType(TextField)).readOnly, isFalse);
    expect(vm.messages, isEmpty);
  });

  testWidgets(
    'USB dialog shows the loopback forward and reveals the key on request',
    (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: UsbDialog(
              session: (port: 41234, key: 'test-session-key', projector: null),
            ),
          ),
        ),
      );
      expect(find.text('adb -d forward tcp:8080 tcp:41234'), findsOneWidget);
      expect(find.text('http://127.0.0.1:8080/v1'), findsOneWidget);
      expect(find.text('test-session-key'), findsNothing);
      final revealBtn = find.byTooltip('Show or hide API key');
      await tester.ensureVisible(revealBtn);
      await tester.tap(revealBtn);
      await tester.pumpAndSettle();
      expect(find.text('test-session-key'), findsOneWidget);
    },
  );

  testWidgets(
    'QuantaApp affiche accueil, bascule think et streame une réponse',
    (WidgetTester tester) async {
      final vm = ChatViewModel(
        client: _FakeLlamaClient(),
        prefsStore: _FakePrefsStore(),
        nativeEngine: _FakeNativeEngine(),
      );
      await vm.init();

      await tester.pumpWidget(QuantaApp(viewModel: vm));
      await tester.pumpAndSettle();

      expect(find.text('Tarkh'), findsOneWidget);
      expect(find.textContaining('Inkling-2-Mini-phone-QM'), findsOneWidget);
      expect(find.text('Think : on'), findsOneWidget);

      // Toggle quick Think chip
      await tester.tap(find.text('Think : on'));
      await tester.pump();
      expect(find.text('Think : off'), findsOneWidget);

      // Send a prompt
      await tester.enterText(find.byType(TextField), 'Salut Tarkh');
      await tester.tap(find.byTooltip('Send'));
      await tester.pumpAndSettle();

      expect(find.text('Salut Tarkh'), findsOneWidget);
      expect(find.textContaining('Reasoning'), findsOneWidget);
      expect(find.textContaining('12.5 tok/s'), findsOneWidget);
      expect(find.text('Regenerate'), findsOneWidget);

      // Regenerate last response without duplicating user prompt
      await tester.tap(find.text('Regenerate'));
      await tester.pumpAndSettle();
      expect(find.text('Salut Tarkh'), findsOneWidget);
      expect(vm.messages.length, 2);

      // Open Réglages sheet and verify it appears
      await tester.tap(find.byTooltip('Settings'));
      await tester.pumpAndSettle();
      expect(find.text('Generation settings'), findsOneWidget);
      expect(find.text('Maximum response length'), findsOneWidget);
      final settingsTitle = find.text('Generation settings');
      await tester.tap(find.text('Dark'));
      await tester.pumpAndSettle();
      expect(
        Theme.of(tester.element(settingsTitle)).brightness,
        Brightness.dark,
      );
      await tester.tap(find.text('Light'));
      await tester.pumpAndSettle();
      expect(vm.settings.themeMode, ThemeMode.light);
      expect(
        Theme.of(tester.element(settingsTitle)).brightness,
        Brightness.light,
      );

      vm.updateSettings(vm.settings.copyWith(language: AppLanguage.fr));
      await tester.pumpAndSettle();
      expect(find.text('Réglages de génération'), findsOneWidget);

      vm.updateSettings(vm.settings.copyWith(language: AppLanguage.en));
      await tester.pumpAndSettle();
      await tester.tap(find.byIcon(Icons.close_rounded));
      await tester.pumpAndSettle();

      tester.view.physicalSize = const Size(390, 844);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      await tester.pumpWidget(QuantaApp(viewModel: vm));
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
      expect(find.text('Tarkh'), findsOneWidget);
      expect(find.byTooltip('Settings'), findsOneWidget);

      // 1-tap theme button toggles cleanly between light and dark
      await tester.tap(find.byTooltip('Dark theme'));
      await tester.pumpAndSettle();
      expect(vm.settings.themeMode, ThemeMode.dark);
      await tester.tap(find.byTooltip('Light theme'));
      await tester.pumpAndSettle();
      expect(vm.settings.themeMode, ThemeMode.light);
    },
  );

  testWidgets(
    'EngineSheet shows Phone memory and cache controls when embedded engine is available',
    (WidgetTester tester) async {
      debugDefaultTargetPlatformOverride = TargetPlatform.android;
      const channel = MethodChannel('test/quanta-engine-sheet-memory');
      final messenger = tester.binding.defaultBinaryMessenger;
      messenger.setMockMethodCallHandler(channel, (call) async {
        switch (call.method) {
          case 'available':
            return true;
          case 'chatDirectory':
            return null;
          case 'list':
            return [];
          case 'memory':
            return {
              'available': 6 * 1073741824,
              'total': 12 * 1073741824,
              'loaded': false,
              'optimized': true,
              'cacheBytes': 32 * 1048576,
              'cacheLimit': 256 * 1048576,
              'thermalStatus': 2,
            };
        }
        return null;
      });
      final prefs = _FakePrefsStore()
        .._stored = const ChatSettings(useEmbedded: true);
      final vm = ChatViewModel(
        client: _FakeLlamaClient(),
        prefsStore: prefs,
        nativeEngine: NativeEngine(channel: channel),
      );
      addTearDown(() {
        vm.dispose();
        messenger.setMockMethodCallHandler(channel, null);
        debugDefaultTargetPlatformOverride = null;
      });
      await vm.init();
      await tester.pumpWidget(QuantaApp(viewModel: vm));
      await tester.pumpAndSettle();

      await tester.tap(find.text('Choose a GGUF model'));
      await tester.pumpAndSettle();

      // Unified 3-tab Moteur IA Hub: Models (with inline RAM Library) | Share | Advanced
      expect(find.byKey(const Key('hub_tab_models')), findsOneWidget);
      expect(find.byKey(const Key('hub_tab_share')), findsOneWidget);
      expect(find.byKey(const Key('hub_tab_advanced')), findsOneWidget);
      expect(find.byKey(const Key('models_subtab_library')), findsOneWidget);

      // Switch to inline RAM Library sub-tab without nested modal
      await tester.tap(find.byKey(const Key('models_subtab_library')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('catalog_card_minicpm5_15b_a2_5b')), findsOneWidget);

      // Switch to Share tab (USB-C / Bluetooth only — zero Wi-Fi)
      await tester.tap(find.byKey(const Key('hub_tab_share')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('share_role_host')), findsOneWidget);
      expect(find.byKey(const Key('share_role_client')), findsOneWidget);

      // Switch to Advanced tab for Phone memory & cache controls
      await tester.tap(find.byKey(const Key('hub_tab_advanced')));
      await tester.pumpAndSettle();

      expect(find.text('Phone memory'), findsOneWidget);
      expect(find.text('Optimized ARM engine'), findsOneWidget);
      expect(find.text('Battery priority (unrestricted)'), findsOneWidget);
      expect(find.text('Keep chat cache'), findsOneWidget);
      expect(find.text('32 of 256 MiB on this device'), findsOneWidget);
      expect(
        find.text('Phone is warm: speed may decrease'),
        findsOneWidget,
      );
    },
  );

  testWidgets(
    'Vision pictogram and toggle reflect availability and edit last message works',
    (tester) async {
      final prefs = _FakePrefsStore()
        .._stored = const ChatSettings(
          host: '127.0.0.1',
          port: 8080,
          think: false,
          visionEnabled: true,
        );
      final client = _FakeLlamaClient();
      final vm = ChatViewModel(
        client: client,
        prefsStore: prefs,
        nativeEngine: _FakeNativeEngine(),
      );
      addTearDown(vm.dispose);
      await vm.init();

      await tester.pumpWidget(QuantaApp(viewModel: vm));
      await tester.pumpAndSettle();

      // Vision pill is always visible in the composer with clear pictogram state.
      expect(find.text('Vision'), findsOneWidget);
      expect(vm.visionStatus, VisionAvailability.unavailable);
      expect(find.byIcon(Icons.hide_image_outlined), findsWidgets);

      // Send a message, then edit the last user prompt back into the composer.
      await tester.enterText(find.byType(TextField), 'Initial question');
      await tester.pump();
      await tester.tap(find.byTooltip('Send'));
      await tester.pumpAndSettle();

      expect(find.text('Initial question'), findsOneWidget);
      expect(vm.canEditLastUser, isTrue);
      await tester.tap(find.text('Edit'));
      await tester.pumpAndSettle();

      expect(vm.messages, isEmpty);
      expect(
        tester.widget<TextField>(find.byType(TextField)).controller?.text,
        'Initial question',
      );
    },
  );

  testWidgets(
    'Active vision exposes quick camera button and compression presets in attach sheet',
    (tester) async {
      final prefs = _FakePrefsStore()
        .._stored = const ChatSettings(
          host: '127.0.0.1',
          port: 8080,
          think: false,
          visionEnabled: true,
        );
      final client = _VisionFakeLlamaClient();
      final vm = ChatViewModel(
        client: client,
        prefsStore: prefs,
        nativeEngine: _FakeNativeEngine(),
      );
      addTearDown(vm.dispose);
      await vm.init();

      await tester.pumpWidget(QuantaApp(viewModel: vm));
      await tester.pumpAndSettle();

      expect(vm.effectiveVisionActive, isTrue);
      // Quick camera button is directly accessible in the composer toolbar!
      expect(find.byTooltip('Take a photo'), findsOneWidget);

      // Opening attach sheet reveals 2x2 Local Tools grid + photo compression presets.
      await tester.tap(find.byTooltip('Attach'));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('tool_tile_browser_use')), findsNothing);
      expect(find.byKey(const Key('tool_tile_image_studio')), findsNothing);
      expect(find.byKey(const Key('tool_tile_camera')), findsOneWidget);
      expect(find.byKey(const Key('tool_tile_document')), findsOneWidget);
      expect(find.byKey(const Key('tool_strip_share')), findsOneWidget);
      expect(find.text('Optimal · 1024px'), findsOneWidget);
      expect(find.text('Eco · 768px'), findsOneWidget);
      expect(find.text('HD · 1536px'), findsOneWidget);
      expect(find.text('Take a photo'), findsOneWidget);

      // Verify prepareCompressedImage returns valid JPEG attachment fallback on host.
      final prep = await vm.prepareCompressedImage(
        name: 'sample.jpg',
        fallbackMime: 'image/jpeg',
        rawBytes: Uint8List.fromList([0xFF, 0xD8, 0xFF, 0xD9]),
      );
      expect(prep.attachment.isImage, isTrue);
      expect(prep.attachment.size, 4);
    },
  );

  testWidgets(
    'v1.5 Compute Server dialog switches cleanly across USB-C and Bluetooth (Wi-Fi disabled)',
    (tester) async {
      var btOn = false;
      RemoteBridgeStatus makeStatus() => RemoteBridgeStatus(
        enginePort: 8080,
        btSupported: true,
        btAdapterOn: true,
        btPermissionGranted: true,
        btEnabled: btOn,
        btDeviceName: 'Galaxy S24 Ultra',
        btPeerName: btOn ? 'ruben-linux' : null,
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: UsbDialog(
              session: (
                port: 8080,
                key: 'tk-testkey1234567890123456',
                projector: null,
              ),
              onLoadBridgeStatus: () async => makeStatus(),
              onSetBluetoothBridge: (enabled) async {
                btOn = enabled;
                return makeStatus();
              },
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Wi-Fi tab is disabled/hidden
      expect(find.text('Wi-Fi'), findsNothing);

      // Default USB-C tab shows ADB forward, auto-reconnect watchdog & loopback endpoint
      expect(find.text('adb -d forward tcp:8080 tcp:8080'), findsOneWidget);
      expect(
        find.text('python3 bin/tarkh-bridge.py --usb --phone-port 8080 --port 8080'),
        findsOneWidget,
      );
      expect(find.text('http://127.0.0.1:8080/v1'), findsOneWidget);

      // Switch to Bluetooth tab & toggle RFCOMM bridge ON
      await tester.tap(find.text('Bluetooth'));
      await tester.pumpAndSettle();
      expect(
        find.text('python3 bin/tarkh-bridge.py --bt auto --port 8080'),
        findsOneWidget,
      );
      await tester.tap(find.byType(Switch));
      await tester.pumpAndSettle();
      expect(btOn, isTrue);
      expect(find.text('● :8080 · 2x'), findsOneWidget);
      expect(find.textContaining('ruben-linux'), findsOneWidget);
    },
  );

  testWidgets(
    'EngineSheet Share UI exposes 3-tab Bluetooth | USB-C | Wi-Fi LAN (opt-in OFF by default) + discoverable + USB Web UI + HandoffSheet Web QR gating',
    (tester) async {
      debugDefaultTargetPlatformOverride = TargetPlatform.android;
      const channel = MethodChannel('test/quanta-share-3tab');
      final messenger = tester.binding.defaultBinaryMessenger;
      var btOn = false;
      var wifiOn = false;
      var discoverableCalled = 0;

      Map<String, Object?> makeBridgeMap() => {
        'enginePort': 43120,
        'usbPort': 8080,
        'lanIp': '192.168.1.42',
        'wifiEnabled': wifiOn,
        'wifiHost': wifiOn ? '192.168.1.42' : null,
        'wifiPort': wifiOn ? 8080 : 0,
        'btSupported': true,
        'btAdapterOn': true,
        'btPermissionGranted': true,
        'btEnabled': btOn,
        'btDeviceName': 'Galaxy S24 Ultra',
      };

      messenger.setMockMethodCallHandler(channel, (call) async {
        switch (call.method) {
          case 'available':
            return true;
          case 'chatDirectory':
            return null;
          case 'list':
            return [
              {
                'id': 'minicpm5.gguf',
                'name': 'MiniCPM5-15B.gguf',
                'bytes': 5000000000,
                'projector': false,
                'parts': 1,
              },
            ];
          case 'start':
            return {'port': 43120, 'key': 'tk-activekey12345678901234'};
          case 'status':
            return {'running': true};
          case 'memory':
            return {
              'available': 6 * 1073741824,
              'total': 12 * 1073741824,
              'loaded': true,
              'optimized': true,
            };
          case 'bridgeStatus':
            return makeBridgeMap();
          case 'setBluetoothBridge':
            btOn = call.arguments['enabled'] == true;
            return makeBridgeMap();
          case 'setWifiBridge':
            wifiOn = call.arguments['enabled'] == true;
            return makeBridgeMap();
          case 'requestBluetoothDiscoverable':
            discoverableCalled++;
            return true;
          case 'setAutoUnloadOnExit':
            return makeBridgeMap();
        }
        return null;
      });

      final prefs = _FakePrefsStore()
        .._stored = const ChatSettings(useEmbedded: true);
      final vm = ChatViewModel(
        client: _SlotClient(),
        prefsStore: prefs,
        nativeEngine: NativeEngine(channel: channel),
      );
      addTearDown(() {
        vm.dispose();
        messenger.setMockMethodCallHandler(channel, null);
        debugDefaultTargetPlatformOverride = null;
      });

      await vm.init();
      await vm.loadModel(vm.localFiles.first);

      await tester.pumpWidget(
        MaterialApp(
          theme: QuantaTheme.light(),
          home: Scaffold(
            body: EngineSheet(
              viewModel: vm,
              initialTab: EngineHubTab.share,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // 3-tab transport bar: Bluetooth | USB-C | Wi-Fi LAN
      expect(find.byKey(const Key('host_transport_bt')), findsOneWidget);
      expect(find.byKey(const Key('host_transport_usb')), findsOneWidget);
      expect(find.byKey(const Key('host_transport_wifi')), findsOneWidget);

      // Bluetooth tab: 1-tap Make visible (Pair PC) button calls requestBluetoothDiscoverable
      expect(find.byKey(const Key('host_bt_discoverable_btn')), findsOneWidget);
      await tester.tap(find.byKey(const Key('host_bt_discoverable_btn')));
      await tester.pumpAndSettle();
      expect(discoverableCalled, 1);

      // USB-C tab: 1-command adb forward + zero-install Web UI URL http://127.0.0.1:8080/
      await tester.tap(find.byKey(const Key('host_transport_usb')));
      await tester.pumpAndSettle();
      expect(find.text('adb -d forward tcp:8080 tcp:8080'), findsOneWidget);
      expect(find.text('http://127.0.0.1:8080/'), findsOneWidget);

      // Wi-Fi LAN tab: explicitly OFF by default, shows URL & QR when opted in
      await tester.tap(find.byKey(const Key('host_transport_wifi')));
      await tester.pumpAndSettle();
      expect(wifiOn, isFalse);
      expect(find.text('http://192.168.1.42:8080/'), findsNothing);
      await tester.tap(find.byKey(const Key('host_wifi_switch')));
      await tester.pumpAndSettle();
      expect(wifiOn, isTrue);
      expect(find.text('http://192.168.1.42:8080/'), findsOneWidget);

      // HandoffSheet Web QR gating: Web/App QR switcher hidden when Wi-Fi OFF, shown when Wi-Fi ON
      await vm.setWifiBridge(false);
      await vm.setBluetoothBridge(true);
      await tester.pumpWidget(
        MaterialApp(
          theme: QuantaTheme.light(),
          home: Scaffold(body: HandoffSheet(viewModel: vm)),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('handoff_qr_mode_switcher')), findsNothing);

      await vm.setWifiBridge(true);
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('handoff_qr_mode_switcher')), findsOneWidget);
    },
  );

  test(
    'Issue #6: Qwen4-35B-A3B supports native Quanta Core Vision (mmproj) toggle while MiniCPM5 stays text-only',
    () async {
      final startedProjectors = <String?>[];
      var serverVision = false;
      final qwen4 = const LocalModel(
        id: 'folder:models/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf',
        name: 'Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf',
        bytes: 10000000000,
        isProjector: false,
        isCompanion: false,
        parts: 1,
        source: 'folder',
      );
      final mmproj = const LocalModel(
        id: 'folder:models/mmproj-Qwen4-35B-A3B-Q8_0.gguf',
        name: 'mmproj-Qwen4-35B-A3B-Q8_0.gguf',
        bytes: 600000000,
        isProjector: true,
        isCompanion: false,
        parts: 1,
        source: 'folder',
      );
      final minicpm5 = const LocalModel(
        id: 'folder:models/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E.gguf',
        name: 'MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E.gguf',
        bytes: 5100000000,
        isProjector: false,
        isCompanion: false,
        parts: 1,
        source: 'folder',
      );

      expect(qwen4.requiresQuantaCore, isTrue);
      expect(qwen4.supportsQuantaCoreVision, isTrue);
      expect(qwen4.supportsLocalVision, isTrue);
      expect(minicpm5.requiresQuantaCore, isTrue);
      expect(minicpm5.supportsQuantaCoreVision, isFalse);
      expect(minicpm5.supportsLocalVision, isFalse);

      final native = _Qwen4VisionFakeNativeEngine(
        files: [qwen4, mmproj, minicpm5],
        onStart: (projectorId) {
          startedProjectors.add(projectorId);
          serverVision = projectorId == null || projectorId.isNotEmpty;
        },
      );
      final client = _DynamicVisionFakeLlamaClient(() => serverVision);
      final prefs = _FakePrefsStore();
      await prefs.save(const ChatSettings(useEmbedded: true, visionEnabled: false));
      final vm = ChatViewModel(
        client: client,
        prefsStore: prefs,
        nativeEngine: native,
      );
      addTearDown(vm.dispose);
      await vm.init();

      // Load Qwen4 in default text-only mode (visionEnabled=false) -> availableOff because mmproj exists!
      await vm.loadModel(qwen4);
      expect(startedProjectors.last, '');
      expect(vm.visionStatus, VisionAvailability.availableOff);
      expect(vm.isLocalQuantaCoreTextOnly, isFalse);

      // 1-Tap Vision toggle reloads Qwen4 with projectorId=null (autoProjector -> --mmproj) -> active!
      await vm.toggleVision();
      expect(startedProjectors.last, isNull);
      expect(vm.visionStatus, VisionAvailability.active);
      expect(vm.effectiveVisionActive, isTrue);

      // MiniCPM5 remains honestly text-only even with an mmproj in the library
      await vm.loadModel(minicpm5, projectorId: '');
      expect(vm.visionStatus, VisionAvailability.unavailable);
      expect(vm.isLocalQuantaCoreTextOnly, isTrue);
    },
  );
}

class _Qwen4VisionFakeNativeEngine extends _FakeNativeEngine {
  _Qwen4VisionFakeNativeEngine({required this.files, required this.onStart});
  final List<LocalModel> files;
  final void Function(String? projectorId) onStart;

  @override
  Future<bool> available() async => true;

  @override
  Future<void> setLanguage(AppLanguage language) async {}

  @override
  Future<RemoteBridgeStatus> setAutoUnloadOnExit(bool enabled) async =>
      const RemoteBridgeStatus();

  @override
  Future<String?> getInitialDeepLink() async => null;

  @override
  Future<List<LocalModel>> list() async => files;

  @override
  Future<ModelDirectories?> modelDirectories() async => null;

  @override
  Future<EngineMemory> memory() async => (
        available: 8 * 1024 * 1024 * 1024,
        total: 12 * 1024 * 1024 * 1024,
        model: null,
        kind: null,
        loaded: true,
        optimized: true,
        cacheBytes: 0,
        cacheLimit: 0,
        thermalStatus: 0,
        thermalHeadroom: null,
        ignoringBatteryOptimizations: true,
        quantaCoreIsa: 'i8mm',
        swapUsed: 0,
        vkLockedMib: 0,
      );

  @override
  Future<RemoteBridgeStatus> bridgeStatus() async => const RemoteBridgeStatus();

  @override
  Future<({bool running, String? error})> status() async =>
      (running: true, error: null);

  @override
  Future<void> keepAwake(bool on) async {}

  @override
  Future<EngineSession> start({
    required String id,
    required String? projectorId,
    required int contextSize,
    required int threads,
    required int prefillThreads,
    required KvCacheFormat kvCacheFormat,
    bool useGpuPrefill = false,
    bool longContextTurbo = false,
    String codecSpec = 'full',
    int ramReserveGib = -1,
  }) async {
    onStart(projectorId);
    return (
      port: 8080,
      key: 'tk-test-qwen4-vision',
      projector: projectorId == '' ? null : 'mmproj-Qwen4-35B-A3B-Q8_0.gguf',
    );
  }
}

class _DynamicVisionFakeLlamaClient extends _FakeLlamaClient {
  _DynamicVisionFakeLlamaClient(this._visionEnabled)
      : super(engineSupportsBenchmark: true);
  final bool Function() _visionEnabled;

  @override
  Future<List<ServedModel>> fetchModels(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 6),
  }) async => [
    ServedModel(
      id: 'quanta-local',
      isLlamaCpp: true,
      vision: _visionEnabled(),
    ),
  ];

  @override
  Future<LlamaCapabilities?> fetchLlamaCapabilities(
    ExposurePolicy policy,
    String apiKey,
  ) async => LlamaCapabilities(vision: _visionEnabled());
}

class _VisionFakeLlamaClient extends _FakeLlamaClient {
  _VisionFakeLlamaClient() : super(engineSupportsBenchmark: true);

  @override
  Future<LlamaCapabilities?> fetchLlamaCapabilities(
    ExposurePolicy policy,
    String apiKey,
  ) async => const LlamaCapabilities(vision: true);
}
