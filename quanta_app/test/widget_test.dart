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
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';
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
      await tester.tap(find.byTooltip('Show or hide API key'));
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

      // Opening attach sheet reveals on-device photo compression presets + camera action.
      await tester.tap(find.byTooltip('Attach'));
      await tester.pumpAndSettle();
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
    'v1.3 Compute Server dialog switches cleanly across USB-C, Wi-Fi LAN, and Bluetooth RFCOMM',
    (tester) async {
      var wifiOn = false;
      var btOn = false;
      RemoteBridgeStatus makeStatus() => RemoteBridgeStatus(
        enginePort: 8080,
        lanIp: '192.168.1.42',
        wifiEnabled: wifiOn,
        wifiHost: wifiOn ? '192.168.1.42' : null,
        wifiPort: wifiOn ? 8080 : 0,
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
              onSetWifiBridge: (enabled) async {
                wifiOn = enabled;
                return makeStatus();
              },
              onSetBluetoothBridge: (enabled) async {
                btOn = enabled;
                return makeStatus();
              },
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Default USB-C tab shows ADB forward & loopback endpoint
      expect(find.text('adb -d forward tcp:8080 tcp:8080'), findsOneWidget);
      expect(find.text('http://127.0.0.1:8080/v1'), findsOneWidget);

      // Switch to Wi-Fi tab & toggle LAN bridge ON (zero model reload!)
      await tester.tap(find.text('Wi-Fi'));
      await tester.pumpAndSettle();
      expect(find.text('http://192.168.1.42:8080/v1'), findsOneWidget);
      await tester.tap(find.byType(Switch));
      await tester.pumpAndSettle();
      expect(wifiOn, isTrue);
      expect(find.text('● :8080 · 2x'), findsOneWidget);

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
      expect(find.text('● :8080 · 3x'), findsOneWidget);
      expect(find.textContaining('ruben-linux'), findsOneWidget);
    },
  );
}

class _VisionFakeLlamaClient extends _FakeLlamaClient {
  _VisionFakeLlamaClient() : super(engineSupportsBenchmark: true);

  @override
  Future<LlamaCapabilities?> fetchLlamaCapabilities(
    ExposurePolicy policy,
    String apiKey,
  ) async => const LlamaCapabilities(vision: true);
}
