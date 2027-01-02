import 'dart:async';
import 'dart:convert';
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
import 'package:quanta_app/domain/models/download_source.dart';
import 'package:quanta_app/domain/models/exposure_policy.dart';
import 'package:quanta_app/domain/models/peer_pairing.dart';
import 'package:quanta_app/main.dart';
import 'package:quanta_app/ui/core/quanta_theme.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';
import 'package:quanta_app/ui/features/models/engine_sheet.dart';
import 'package:quanta_app/ui/features/models/handoff_sheet.dart';
import 'package:quanta_app/ui/features/settings/settings_sheet.dart';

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
        expect(
          client.prompts.last.where((m) => (m as Map)['role'] != 'system'),
          [
            {'role': 'user', 'content': 'Capitale de la France ?'},
            {'role': 'assistant', 'content': 'Paris'},
            {'role': 'user', 'content': 'bonjour'},
          ],
        );
        expect(restores, hasLength(1));
        vm.clearChat();
        expect(await vm.sendMessage('yo'), true);
        expect(
          client.prompts.last.where((m) => (m as Map)['role'] != 'system'),
          [
            {'role': 'user', 'content': 'yo'},
          ],
        );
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
        final surface = tester.widget<Material>(
          find.descendant(of: sheet, matching: find.byType(Material)).first,
        );
        expect(surface.color?.a, 1);
        expect(
          surface.color,
          mode == ThemeMode.dark
              ? const Color(0xFF111114)
              : const Color(0xFFFFFFFF),
        );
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

  testWidgets('open settings sheet updates surface color live on theme toggle', (
    tester,
  ) async {
    final vm = ChatViewModel(
      client: _FakeLlamaClient(),
      prefsStore: _FakePrefsStore(),
      nativeEngine: _FakeNativeEngine(),
    );
    await vm.init();
    vm.updateSettings(vm.settings.copyWith(themeMode: ThemeMode.light));
    await tester.pumpWidget(QuantaApp(viewModel: vm));
    await tester.pumpAndSettle();

    await tester.tap(find.byTooltip('Settings'));
    await tester.pumpAndSettle();

    final sheet = find.byType(BottomSheet);
    Material topSurface() => tester.widget<Material>(
      find.descendant(of: sheet, matching: find.byType(Material)).first,
    );
    expect(topSurface().color, const Color(0xFFFFFFFF));

    // Switch Light -> Dark while sheet stays open
    await tester.tap(find.text('Dark'));
    await tester.pumpAndSettle();
    expect(topSurface().color, const Color(0xFF111114));

    // Switch Dark -> Light while sheet stays open
    await tester.tap(find.text('Light'));
    await tester.pumpAndSettle();
    expect(topSurface().color, const Color(0xFFFFFFFF));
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
      expect(find.byTooltip('Think : on'), findsOneWidget);

      // Toggle quick Think icon button
      await tester.tap(find.byKey(const Key('composer_think_chip')));
      await tester.pump();
      expect(find.byTooltip('Think : off'), findsOneWidget);

      // Send a prompt
      await tester.enterText(find.byType(TextField), 'Salut Tarkh');
      await tester.tap(find.byTooltip('Send'));
      await tester.pumpAndSettle();

      expect(find.text('Salut Tarkh'), findsOneWidget);
      expect(find.textContaining('Reasoning'), findsOneWidget);
      // Both Simple and Expert modes keep decode tok/s visible cleanly; Expert adds full TTFT/prefill details.
      expect(find.textContaining('12.5 tok/s'), findsOneWidget);
      vm.updateSettings(vm.settings.copyWith(expertMode: true));
      await tester.pumpAndSettle();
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

      // Duplicate theme toggle is hidden from the main header (lives in Settings only)
      expect(find.byTooltip('Dark theme'), findsNothing);
      expect(find.byTooltip('Light theme'), findsNothing);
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

      await tester.tap(find.byKey(const Key('topbar_model_selector')));
      await tester.pumpAndSettle();

      // Unified 3-tab Moteur IA Hub: Models (with inline RAM Library) | Share | Advanced
      expect(find.byKey(const Key('hub_tab_models')), findsOneWidget);
      expect(find.byKey(const Key('hub_tab_share')), findsOneWidget);
      expect(find.byKey(const Key('hub_tab_advanced')), findsOneWidget);
      expect(find.byKey(const Key('models_subtab_library')), findsOneWidget);

      // Switch to inline RAM Library sub-tab without nested modal
      await tester.tap(find.byKey(const Key('models_subtab_library')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('catalog_card_inkling_2_mini_tarkh_v2')), findsOneWidget);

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

      // Vision icon is always visible in the composer with clear pictogram state.
      expect(find.byKey(const Key('composer_vision_chip')), findsOneWidget);
      expect(vm.visionStatus, VisionAvailability.unavailable);
      expect(find.byIcon(Icons.hide_image_outlined), findsWidgets);

      // Send a message, then edit the last user prompt back into the composer.
      await tester.enterText(find.byType(TextField), 'Initial question');
      await tester.pump();
      await tester.tap(find.byTooltip('Send'));
      await tester.pumpAndSettle();

      expect(find.text('Initial question'), findsOneWidget);
      // User bubble is directly selectable and exposes a 1-tap Copy action.
      expect(find.byType(SelectableText), findsWidgets);
      expect(
        find.byKey(Key('copy_user_msg_${vm.messages.first.id}')),
        findsOneWidget,
      );

      // Editing the first message keeps the conversation onscreen (never jumps
      // back to the home/welcome view) and supports non-destructive Cancel + Send.
      expect(vm.canEditLastUser, isTrue);
      await tester.tap(find.text('Edit'));
      await tester.pumpAndSettle();

      expect(vm.messages.length, 2);
      expect(vm.isEditingMessage, isTrue);
      expect(find.byKey(const Key('editing_message_banner')), findsOneWidget);
      expect(find.text('How can I help?'), findsNothing);
      expect(
        tester.widget<TextField>(find.byType(TextField)).controller?.text,
        'Initial question',
      );

      // Canceling restores the original chat completely intact.
      await tester.tap(find.byKey(const Key('cancel_edit_message_btn')));
      await tester.pumpAndSettle();
      expect(vm.isEditingMessage, isFalse);
      expect(vm.messages.length, 2);
      expect(vm.messages.first.text, 'Initial question');

      // Re-entering edit and submitting replaces turn 0 cleanly in place.
      await tester.tap(find.text('Edit'));
      await tester.pumpAndSettle();
      await tester.enterText(find.byType(TextField), 'Revised first question');
      await tester.pump();
      await tester.tap(find.byTooltip('Send'));
      await tester.pumpAndSettle();

      expect(vm.isEditingMessage, isFalse);
      expect(vm.messages.length, 2);
      expect(vm.messages.first.text, 'Revised first question');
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
    'EngineSheet Share UI unifies Connect PC (USB-C), opt-in Wi-Fi / LAN (OFF by default) & Bluetooth with 1-Tap Pairing & Revoke',
    (tester) async {
      debugDefaultTargetPlatformOverride = TargetPlatform.android;
      const channel = MethodChannel('test/quanta-share-usbc');
      final messenger = tester.binding.defaultBinaryMessenger;
      var btOn = false;
      var discoverableCalled = 0;
      var revokeCalled = 0;
      var pairedCount = 2;

      Map<String, Object?> makeBridgeMap() => {
        'enginePort': 43120,
        'usbPort': 8080,
        'lanIp': '192.168.1.42',
        'wifiEnabled': false,
        'wifiHost': null,
        'wifiPort': 0,
        'btSupported': true,
        'btAdapterOn': true,
        'btPermissionGranted': true,
        'btEnabled': btOn,
        'btDeviceName': 'Galaxy S24 Ultra',
        'pairedClientsCount': pairedCount,
        'pairedClients': pairedCount > 0
            ? [
                {
                  'id': 'pc-1',
                  'clientName': 'Tarkh Desktop',
                  'createdAtMs': 1700000000000,
                },
                {
                  'id': 'pc-2',
                  'clientName': 'Workstation',
                  'createdAtMs': 1700000100000,
                },
              ]
            : <Object?>[],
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
          case 'revokePairedClients':
            revokeCalled++;
            pairedCount = 0;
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

      // USB-C is default, opt-in Wi-Fi / LAN and Bluetooth transports are available (LAN OFF by default)
      expect(find.byKey(const Key('host_transport_usb')), findsOneWidget);
      expect(find.byKey(const Key('host_transport_wifi')), findsOneWidget);
      expect(find.byKey(const Key('host_transport_bt')), findsOneWidget);
      expect(vm.remoteBridge.wifiEnabled, isFalse);

      // USB-C is default: shows 1-Tap Pairing + adb forward + Revoke paired PCs
      expect(find.text('adb -d forward tcp:8080 tcp:8080'), findsOneWidget);
      expect(find.text('http://127.0.0.1:8080/'), findsOneWidget);
      final revokeBtn = find.byKey(const Key('engine_revoke_paired_pcs_button'));
      expect(revokeBtn, findsOneWidget);
      await tester.ensureVisible(revokeBtn);
      await tester.pumpAndSettle();
      await tester.tap(revokeBtn);
      await tester.pumpAndSettle();
      expect(revokeCalled, 1);

      // Bluetooth tab: 1-tap Make visible (Pair PC) button calls requestBluetoothDiscoverable
      await tester.drag(find.byType(ListView).first, const Offset(0, 400));
      await tester.pumpAndSettle();
      await tester.ensureVisible(find.byKey(const Key('host_transport_bt')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('host_transport_bt')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('host_bt_discoverable_btn')), findsOneWidget);
      await tester.ensureVisible(
        find.byKey(const Key('host_bt_discoverable_btn')),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('host_bt_discoverable_btn')));
      await tester.pumpAndSettle();
      expect(discoverableCalled, 1);

      // HandoffSheet also hides Wi-Fi server exposure completely and exposes
      // unified OpenCode 1-command auto-pair, keep-awake toggle, and Bearer accordion.
      await tester.pumpWidget(
        MaterialApp(
          theme: QuantaTheme.light(),
          home: Scaffold(body: HandoffSheet(viewModel: vm)),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('Connect PC (USB-C)'), findsWidgets);
      expect(find.byKey(const Key('handoff_host_wifi_chip')), findsNothing);
      expect(find.byKey(const Key('handoff_qr_mode_switcher')), findsNothing);
      expect(find.byKey(const Key('handoff_keep_awake_switch')), findsOneWidget);
      expect(
        find.byKey(const Key('handoff_copy_opencode_pair_cmd')),
        findsOneWidget,
      );
      expect(find.byKey(const Key('handoff_dev_details_tile')), findsOneWidget);

      // Verify generated OpenCode JSON includes model, small_model, tool_call, and limits.
      final ocJson = ChatViewModel.buildOpenCodeConfigJson(
        baseUrl: 'http://127.0.0.1:8080/v1',
        apiKey: 'tkp-test-key',
        modelDisplayName: 'Qwen4-35B-A3B-Tarkh-v2-M',
      );
      final parsedOc = jsonDecode(ocJson) as Map<String, dynamic>;
      expect(parsedOc['model'], 'tarkh-phone/quanta-local');
      expect(parsedOc['small_model'], 'tarkh-phone/quanta-local');
      final ocProvider =
          (parsedOc['provider'] as Map<String, dynamic>)['tarkh-phone']
              as Map<String, dynamic>;
      expect((ocProvider['options'] as Map<String, dynamic>)['apiKey'], 'tkp-test-key');
      final ocModel =
          (ocProvider['models'] as Map<String, dynamic>)['quanta-local']
              as Map<String, dynamic>;
      expect(ocModel['tool_call'], isTrue);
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

  testWidgets(
    'Qwen4 .tarkh missing mmproj surfaces 1-tap Vision download & loading banner avoids duplicate model name',
    (WidgetTester tester) async {
      const qwen4 = LocalModel(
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
      const qwen4Ple = LocalModel(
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
      final files = <LocalModel>[qwen4, qwen4Ple];
      var downloadedVision = false;
      final fakeNative = _DownloadableVisionFakeNativeEngine(
        files: files,
        onDownloadVision: () {
          downloadedVision = true;
          files.add(
            const LocalModel(
              id: 'folder:models/mmproj-Qwen4-35B-A3B-Q8_0.gguf',
              name: 'mmproj-Qwen4-35B-A3B-Q8_0.gguf',
              bytes: 614194080,
              isProjector: true,
              parts: 1,
              source: 'folder',
            ),
          );
        },
      );
      final prefs = _FakePrefsStore();
      await prefs.save(const ChatSettings(useEmbedded: true, visionEnabled: false));
      final vm = ChatViewModel(
        client: _DynamicVisionFakeLlamaClient(() => downloadedVision),
        prefsStore: prefs,
        nativeEngine: fakeNative,
      );
      addTearDown(vm.dispose);
      await vm.init();
      await tester.pumpWidget(QuantaApp(viewModel: vm));
      await tester.pumpAndSettle();
      await vm.loadModel(qwen4);
      await tester.pumpAndSettle();

      // Missing mmproj exposes 1-tap downloadable Vision icon & attach-sheet download card
      expect(vm.missingVisionCompanion?.fileName, 'mmproj-Qwen4-35B-A3B-Q8_0.gguf');
      expect(find.byKey(const Key('composer_vision_chip')), findsOneWidget);
      await tester.tap(find.byKey(const Key('composer_vision_chip')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('attach_download_vision_card')), findsOneWidget);
      await tester.tap(find.byKey(const Key('attach_download_vision_btn')));
      await tester.pumpAndSettle();
      expect(downloadedVision, isTrue);
      expect(vm.visionStatus, VisionAvailability.active);
      expect(vm.missingVisionCompanion, isNull);
    },
  );

  testWidgets(
    'OLED server lock stays active and stopping server requires explicit confirmation',
    (tester) async {
      const model = LocalModel(
        id: 'qwen4-m',
        name: 'Qwen4-35B-A3B-Tarkh-v2-M.tarkh',
        fileName: 'Qwen4-35B-A3B-Tarkh-v2-M.tarkh',
        bytes: 7 * 1024 * 1024 * 1024,
        isProjector: false,
        parts: 1,
        source: 'folder',
      );
      const ple = LocalModel(
        id: 'qwen4-ple',
        name: 'qwen4_ple.tarkh',
        fileName: 'qwen4_ple.tarkh',
        bytes: 5444000000,
        isProjector: false,
        isCompanion: true,
        parts: 1,
        source: 'folder',
      );
      final fakeNative = _Qwen4VisionFakeNativeEngine(
        files: [model, ple],
        onStart: (_) {},
      );
      final prefs = _FakePrefsStore();
      await prefs.save(const ChatSettings(useEmbedded: true));
      final vm = ChatViewModel(
        client: _DynamicVisionFakeLlamaClient(() => false),
        prefsStore: prefs,
        nativeEngine: fakeNative,
      );
      addTearDown(vm.dispose);
      await vm.init();
      await tester.pumpWidget(QuantaApp(viewModel: vm));
      await tester.pumpAndSettle();
      await vm.loadModel(model);
      await tester.pumpAndSettle();

      // Engage OLED server lock -> fullscreen black shield appears & server stays alive
      vm.setOledServerLock(true);
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('oled_server_lock_overlay')), findsOneWidget);
      expect(vm.isOledServerLocked, isTrue);
      expect(vm.isServerKeepAwakeActive, isTrue);

      // Tapping "Stop server" on lock shield MUST ask confirmation first
      await tester.tap(find.byKey(const Key('oled_lock_stop_btn')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('confirm_stop_server_dialog')), findsOneWidget);

      // Choosing "Keep running" preserves the active server and lock screen
      await tester.tap(find.byKey(const Key('confirm_stop_server_keep_btn')));
      await tester.pumpAndSettle();
      expect(vm.usbSession, isNotNull);
      expect(vm.isOledServerLocked, isTrue);

      // Unlocking exits OLED lock while keeping the server running
      await tester.tap(find.byKey(const Key('oled_lock_unlock_btn')));
      await tester.pumpAndSettle();
      expect(vm.isOledServerLocked, isFalse);
      expect(vm.usbSession, isNotNull);

      // Notification stop request also goes through confirmation before stopping
      vm.requestStopServerConfirmation();
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('confirm_stop_server_dialog')), findsOneWidget);
      await tester.tap(find.byKey(const Key('confirm_stop_server_confirm_btn')));
      await tester.pumpAndSettle();
      expect(vm.usbSession, isNull);
    },
  );

  testWidgets(
    'Hard missing-PLE guard blocks broken Qwen4 .tarkh & 1-tap repair downloads only missing companions',
    (tester) async {
      const qwen4Only = LocalModel(
        id: 'qwen4-m-only',
        name: 'Qwen4-35B-A3B-Tarkh-v2-M.tarkh',
        fileName: 'Qwen4-35B-A3B-Tarkh-v2-M.tarkh',
        format: 'tarkh',
        bytes: 8550000000,
        isProjector: false,
        parts: 1,
        source: 'folder',
      );
      var nativeStartCount = 0;
      List<String> requestedDownloadFiles = const [];
      final fakeNative = _CompanionGuardFakeNativeEngine(
        files: [qwen4Only],
        onStartCall: () => nativeStartCount++,
        onDownloadFiles: (names) => requestedDownloadFiles = names,
      );
      final prefs = _FakePrefsStore();
      await prefs.save(const ChatSettings(useEmbedded: true));
      final vm = ChatViewModel(
        client: _DynamicVisionFakeLlamaClient(() => false),
        prefsStore: prefs,
        nativeEngine: fakeNative,
      );
      addTearDown(vm.dispose);
      await vm.init();
      await tester.pumpWidget(QuantaApp(viewModel: vm));
      await tester.pumpAndSettle();

      // Attempting to load Qwen4 .tarkh without qwen4_ple.tarkh MUST be blocked!
      await vm.loadModel(qwen4Only);
      await tester.pumpAndSettle();
      expect(nativeStartCount, 0);
      expect(vm.missingBundleModelForRepair?.id, 'qwen4_35b_tarkh_v2_m');
      expect(find.byKey(const Key('chat_engine_error_banner')), findsOneWidget);
      expect(find.text('Missing required model files'), findsOneWidget);
      expect(find.text('Download missing files'), findsOneWidget);

      // Tapping 1-click repair queues ONLY missing companions (never overwrites base .tarkh!)
      await tester.tap(find.byKey(const Key('engine_error_retry_btn')));
      await tester.pumpAndSettle();
      expect(requestedDownloadFiles, contains('qwen4_ple.tarkh'));
      expect(requestedDownloadFiles, contains('qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack'));
      expect(
        requestedDownloadFiles,
        isNot(contains('Qwen4-35B-A3B-Tarkh-v2-M.tarkh')),
      );
    },
  );

  testWidgets(
    'QR approval deep link (tarkh://approve) authorizes pending PC pairing without token copy-paste',
    (tester) async {
      final parsed = TarkhPairingApproval.tryParse(
        'tarkh://approve?id=req-qr-99&code=482-910&client=Web+UI',
      );
      expect(parsed, isNotNull);
      expect(parsed!.requestId, 'req-qr-99');
      expect(parsed.code, '482910');
      expect(parsed.clientName, 'Web UI');
      expect(TarkhPairingApproval.tryParse('https://example.com'), isNull);

      String? approvedId;
      String? approvedCode;
      final fakeNative = _CompanionGuardFakeNativeEngine(
        files: const [],
        onStartCall: () {},
        onDownloadFiles: (_) {},
        onApprovePairing: (id, code) {
          approvedId = id;
          approvedCode = code;
        },
      );
      final prefs = _FakePrefsStore();
      final vm = ChatViewModel(
        client: _DynamicVisionFakeLlamaClient(() => false),
        prefsStore: prefs,
        nativeEngine: fakeNative,
      );
      addTearDown(vm.dispose);
      await vm.init();
      final ok = await vm.handleDeepLink(
        'tarkh://approve?id=req-qr-99&code=482910&client=Tarkh+Web+UI',
      );
      expect(ok, isTrue);
      expect(approvedId, 'req-qr-99');
      expect(approvedCode, '482910');
    },
  );

  testWidgets(
    'Dedicated API tab exposes USB-C & Bluetooth Hermes/Pi/OpenCode presets and Settings exposes adaptive toggles',
    (tester) async {
      final prefs = _FakePrefsStore();
      await prefs.save(const ChatSettings(useEmbedded: true));
      final fakeNative = _Qwen4VisionFakeNativeEngine(
        files: const [
          LocalModel(
            id: 'qwen4-m',
            name: 'Qwen4-35B-A3B-Tarkh-v2-M.tarkh',
            fileName: 'Qwen4-35B-A3B-Tarkh-v2-M.tarkh',
            format: 'tarkh',
            bytes: 8550000000,
            isProjector: false,
            parts: 1,
            source: 'folder',
          ),
          LocalModel(
            id: 'qwen4-ple',
            name: 'qwen4_ple.tarkh',
            fileName: 'qwen4_ple.tarkh',
            format: 'tarkh',
            bytes: 5440000000,
            isProjector: false,
            isCompanion: true,
            parts: 1,
            source: 'folder',
          ),
        ],
        onStart: (_) {},
      );
      final vm = ChatViewModel(
        client: _SlotClient(),
        prefsStore: prefs,
        nativeEngine: fakeNative,
      );
      addTearDown(vm.dispose);
      await vm.init();
      await vm.loadModel(vm.localFiles.first);

      // 1. Dedicated API tab in EngineSheet
      await tester.pumpWidget(
        MaterialApp(
          theme: QuantaTheme.light(),
          home: Scaffold(
            body: EngineSheet(viewModel: vm, initialTab: EngineHubTab.api),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('hub_tab_api')), findsOneWidget);
      expect(find.byKey(const Key('api_transport_usb')), findsOneWidget);
      expect(find.byKey(const Key('api_transport_bt')), findsOneWidget);
      expect(find.byKey(const Key('api_preset_hermes')), findsOneWidget);
      expect(find.byKey(const Key('api_preset_pi')), findsOneWidget);
      expect(find.byKey(const Key('api_preset_opencode')), findsOneWidget);

      // Switch to Bluetooth inside API tab
      await tester.tap(find.byKey(const Key('api_transport_bt')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('api_bt_bridge_switch')), findsOneWidget);

      // Verify Hermes & Pi preset generators
      final hermesBt = ChatViewModel.buildHermesSnippet(
        baseUrl: 'http://127.0.0.1:8080/v1',
        apiKey: 'tk-test',
        bluetooth: true,
      );
      expect(hermesBt, contains('tarkh-bridge.py --bt'));
      expect(hermesBt, contains('OPENAI_BASE_URL="http://127.0.0.1:8080/v1"'));
      final piJson = jsonDecode(
        ChatViewModel.buildPiConfigJson(
          baseUrl: 'http://127.0.0.1:8080/v1',
          apiKey: 'tk-test',
        ),
      ) as Map<String, dynamic>;
      expect((piJson['providers'] as Map<String, dynamic>)['tarkh-phone'], isNotNull);

      // 2. SettingsSheet adaptive toggles & API tab shortcut
      var apiOpened = false;
      await tester.pumpWidget(
        MaterialApp(
          theme: QuantaTheme.light(),
          home: Scaffold(
            body: SettingsSheet(
              viewModel: vm,
              onOpenApiTab: () => apiOpened = true,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      await tester.scrollUntilVisible(
        find.byKey(const Key('settings_open_api_tab_btn')),
        250,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('settings_adaptive_spec_switch')), findsOneWidget);
      expect(find.byKey(const Key('settings_adaptive_thermal_switch')), findsOneWidget);
      await tester.ensureVisible(find.byKey(const Key('settings_adaptive_spec_switch')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('settings_adaptive_spec_switch')));
      await tester.pumpAndSettle();
      expect(vm.settings.adaptiveSpeculative, isFalse);
      await tester.ensureVisible(find.byKey(const Key('settings_adaptive_thermal_switch')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('settings_adaptive_thermal_switch')));
      await tester.pumpAndSettle();
      expect(vm.settings.adaptiveThermal, isFalse);
      expect(apiOpened, isFalse);
    },
  );
}

class _CompanionGuardFakeNativeEngine extends _DownloadableVisionFakeNativeEngine {
  _CompanionGuardFakeNativeEngine({
    required super.files,
    required this.onStartCall,
    required this.onDownloadFiles,
    this.onApprovePairing,
  }) : super(onDownloadVision: () {});

  final VoidCallback onStartCall;
  final void Function(List<String> fileNames) onDownloadFiles;
  final void Function(String requestId, String? code)? onApprovePairing;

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
    onStartCall();
    return super.start(
      id: id,
      projectorId: projectorId,
      contextSize: contextSize,
      threads: threads,
      prefillThreads: prefillThreads,
      kvCacheFormat: kvCacheFormat,
      useGpuPrefill: useGpuPrefill,
      longContextTurbo: longContextTurbo,
      codecSpec: codecSpec,
      ramReserveGib: ramReserveGib,
      powerProfile: powerProfile,
      cpuCapPercent: cpuCapPercent,
      gpuCapPercent: gpuCapPercent,
    );
  }

  @override
  Future<BundleDownloadResult> downloadBundle({
    required String modelId,
    String modelName = '',
    required List<({String fileName, String url, int expectedBytes})> files,
    DownloadSource downloadSource = DownloadSource.auto,
  }) async {
    onDownloadFiles([for (final f in files) f.fileName]);
    return (
      ok: true,
      downloadedCount: files.length,
      totalBytes: files.fold(0, (s, f) => s + f.expectedBytes),
    );
  }

  @override
  Future<bool> respondPairingRequest({
    required String requestId,
    required bool approved,
    String? code,
  }) async {
    if (approved) onApprovePairing?.call(requestId, code);
    return true;
  }
}

class _DownloadableVisionFakeNativeEngine extends _Qwen4VisionFakeNativeEngine {
  _DownloadableVisionFakeNativeEngine({
    required super.files,
    required this.onDownloadVision,
  }) : super(onStart: (_) {});

  final VoidCallback onDownloadVision;

  @override
  Future<BundleSpaceCheckResult> hasEnoughSpaceForBundle(
    int requiredBytes, {
    List<String> fileNames = const [],
  }) async => (
        hasEnoughSpace: true,
        requiredBytes: requiredBytes,
        remainingBytes: requiredBytes,
        availableBytes: 20 * 1024 * 1024 * 1024,
        headroomBytes: 512 * 1024 * 1024,
      );

  @override
  Future<BundleDownloadResult> downloadBundle({
    required String modelId,
    String modelName = '',
    required List<({String fileName, String url, int expectedBytes})> files,
    DownloadSource downloadSource = DownloadSource.auto,
  }) async {
    onDownloadVision();
    return (
      ok: true,
      downloadedCount: files.length,
      totalBytes: files.fold(0, (s, f) => s + f.expectedBytes),
    );
  }

  @override
  Future<TerminalDownloadState?> consumeTerminalDownloadState() async => null;

  @override
  Future<StorageStats?> storageStats() async => null;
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
  Future<EngineMemory> memory() async => const EngineMemory(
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
        batteryWatts: null,
        batteryTempC: null,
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
