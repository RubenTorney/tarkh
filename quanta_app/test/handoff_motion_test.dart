import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:material_ui/material_ui.dart';
import 'package:quanta_app/main.dart';
import 'package:quanta_app/data/services/chat_archive.dart';
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/domain/models/app_language.dart';
import 'package:quanta_app/domain/models/chat_message.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:quanta_app/domain/models/exposure_policy.dart';
import 'package:quanta_app/domain/models/peer_pairing.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';
import 'package:quanta_app/ui/features/models/handoff_sheet.dart';

class _MemPrefsStore extends PrefsStore {
  _MemPrefsStore({
    ChatSettings? initial,
    List<SavedPeer>? peers,
    bool autoUnload = true,
  }) : _settings = initial ?? const ChatSettings(useEmbedded: true, language: AppLanguage.fr),
       _peers = List<SavedPeer>.from(peers ?? const []),
       autoUnloadFlag = autoUnload;

  ChatSettings _settings;
  List<SavedPeer> _peers;
  bool autoUnloadFlag;

  @override
  Future<ChatSettings> load() async => _settings;

  @override
  Future<void> save(ChatSettings settings) async {
    _settings = settings;
  }

  @override
  Future<List<SavedPeer>> loadSavedPeers() async => List.unmodifiable(_peers);

  @override
  Future<void> saveSavedPeers(List<SavedPeer> peers) async {
    _peers = List<SavedPeer>.from(peers);
  }

  @override
  Future<bool> loadAutoUnloadOnExit() async => autoUnloadFlag;

  @override
  Future<void> saveAutoUnloadOnExit(bool enabled) async {
    autoUnloadFlag = enabled;
  }
}

class _FakeContinuityNative extends NativeEngine {
  _FakeContinuityNative({
    List<LocalModel>? models,
    this.chatDirPath,
    this.pairedBtPeers = const [],
  }) : _models = models ??
            const [
              LocalModel(
                id: 'minicpm5.gguf',
                name: 'MiniCPM5-15B-Tarkh.gguf',
                bytes: 5100 * 1024 * 1024,
                isProjector: false,
                parts: 1,
              ),
            ];

  final List<LocalModel> _models;
  final String? chatDirPath;
  final List<PairedBluetoothPeer> pairedBtPeers;

  bool wifiOn = false;
  bool btOn = false;
  bool autoUnload = true;
  bool handoffActive = false;
  int handoffCalls = 0;
  String? lastTargetName;
  String? lastMessagesJson;
  String? lastConnectedBtAddress;
  bool stopped = false;

  void Function(String reason)? _onRemoteShutdown;

  RemoteBridgeStatus _status() => RemoteBridgeStatus(
    enginePort: 8080,
    lanIp: '192.168.1.42',
    wifiEnabled: wifiOn,
    wifiHost: wifiOn ? '192.168.1.42' : null,
    wifiPort: wifiOn ? 8080 : 0,
    btSupported: true,
    btAdapterOn: true,
    btEnabled: btOn,
    btDeviceName: 'Galaxy S24 Ultra',
    continuityClients: handoffActive ? 1 : 0,
    handoffActive: handoffActive,
    handoffTargetName: lastTargetName,
    handoffSeq: handoffCalls,
    autoUnloadOnExit: autoUnload,
  );

  void simulateRemoteShutdown(String reason) {
    wifiOn = false;
    btOn = false;
    handoffActive = false;
    _onRemoteShutdown?.call(reason);
  }

  @override
  void onContinuityEvents({
    void Function(String reason)? onRemoteShutdown,
    void Function(RemoteBridgeStatus status)? onBridgeChanged,
    void Function(String uri)? onDeepLink,
    void Function(IncomingPairingRequest request)? onPairingRequest,
  }) {
    _onRemoteShutdown = onRemoteShutdown;
  }

  @override
  Future<bool> available() async => true;

  @override
  Future<String?> chatDirectory() async => chatDirPath;

  @override
  Future<void> setLanguage(AppLanguage language) async {}

  @override
  Future<List<LocalModel>> list() async => _models;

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
  }) async => (port: 18080, key: 'tk-fake-session-key-1234', projector: null);

  @override
  Future<void> keepAwake(bool enabled) async {}

  @override
  Future<({bool running, String? error})> status() async =>
      (running: true, error: null);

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
  Future<RemoteBridgeStatus> bridgeStatus() async => _status();

  @override
  Future<RemoteBridgeStatus> setWifiBridge(
    bool enabled, {
    int? port,
    String? allowlist,
  }) async {
    wifiOn = enabled;
    return _status();
  }

  @override
  Future<RemoteBridgeStatus> setBluetoothBridge(bool enabled) async {
    btOn = enabled;
    return _status();
  }

  @override
  Future<RemoteBridgeStatus> setAutoUnloadOnExit(bool enabled) async {
    autoUnload = enabled;
    return _status();
  }

  @override
  Future<RemoteBridgeStatus> triggerHandoff({
    required String title,
    required String messagesJson,
    String? targetName,
    bool autoUnload = true,
  }) async {
    handoffCalls++;
    handoffActive = true;
    lastTargetName = targetName;
    lastMessagesJson = messagesJson;
    this.autoUnload = autoUnload;
    return _status();
  }

  @override
  Future<RemoteBridgeStatus> reclaimHandoff() async {
    handoffActive = false;
    lastTargetName = null;
    return _status();
  }

  @override
  Future<BluetoothPeersListing> listBluetoothPeers({int scanBleMs = 1500}) async =>
      BluetoothPeersListing(
        supported: true,
        adapterOn: true,
        permissionGranted: true,
        peers: pairedBtPeers,
      );

  @override
  Future<PeerTunnelStatus> connectBluetoothPeer({
    required String address,
    String transport = 'auto',
    int psm = 0,
  }) async {
    lastConnectedBtAddress = address;
    return PeerTunnelStatus(
      connected: true,
      localPort: 18999,
      endpoint: 'http://127.0.0.1:18999/v1',
      peerName: pairedBtPeers
              .where((p) => p.address == address)
              .firstOrNull
              ?.name ??
          address,
      peerAddress: address,
      transport: transport,
    );
  }

  @override
  Future<String?> getInitialDeepLink() async => null;

  @override
  Future<void> stop() async {
    stopped = true;
    wifiOn = false;
    btOn = false;
    handoffActive = false;
  }
}

class _FakeClient extends LlamaClient {
  @override
  Future<List<ServedModel>> fetchModels(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 5),
  }) async => const [
    ServedModel(id: 'quanta-local', isLlamaCpp: true),
    ServedModel(id: 'qwen4-35b-tarkh', isLlamaCpp: true),
  ];

  @override
  Future<LlamaCapabilities?> fetchLlamaCapabilities(
    ExposurePolicy policy,
    String apiKey,
  ) async => const LlamaCapabilities(vision: false);
}

void main() {
  test('SavedPeer & tarkh://handoff / web ?handoff=1 links parse cleanly', () {
    final peers = [
      const SavedPeer(
        id: 'http://192.168.1.42:8080/v1',
        name: 'iPad Pro',
        transport: 'wifi',
        wifiEndpoint: 'http://192.168.1.42:8080/v1',
        apiKey: 'secret-123',
        model: 'qwen4-35b',
        lastUsedMs: 1700000000,
      ),
    ];
    final roundTrip = SavedPeer.decodeList(SavedPeer.encodeList(peers));
    expect(roundTrip.length, 1);
    expect(roundTrip.first.name, 'iPad Pro');
    expect(roundTrip.first.apiKey, 'secret-123');

    final handoff = TarkhPeerPairing.tryParse(
      'tarkh://handoff?v=1&name=S24U&wifi=http%3A%2F%2F192.168.1.42%3A8080%2Fv1&key=k42',
    );
    expect(handoff, isNotNull);
    expect(handoff!.isHandoff, isTrue);
    expect(handoff.deviceName, 'S24U');
    expect(handoff.apiKey, 'k42');

    final web = TarkhPeerPairing.tryParse(
      'http://192.168.1.42:8080/?handoff=1#key=web99',
    );
    expect(web, isNotNull);
    expect(web!.isHandoff, isTrue);
    expect(web.wifiEndpoint, 'http://192.168.1.42:8080/v1');
    expect(web.apiKey, 'web99');

    // Web QR URL is strictly gated on wifiEnabled && non-empty API key (P0-5)
    const offBridge = RemoteBridgeStatus(lanIp: '192.168.1.42', wifiEnabled: false);
    expect(offBridge.webHandoffUrl('tk-123'), isNull);
    const onBridge = RemoteBridgeStatus(
      lanIp: '192.168.1.42',
      wifiEnabled: true,
      wifiHost: '192.168.1.42',
      wifiPort: 8080,
    );
    expect(onBridge.webHandoffUrl(''), isNull);
    expect(onBridge.webHandoffUrl('tk-123'), 'http://192.168.1.42:8080/?handoff=1#key=tk-123');
  });

  testWidgets('Solo mode keeps Chat clean (zero clutter) and opens 3-role HandoffSheet', (
    tester,
  ) async {
    tester.view.physicalSize = const Size(390, 844);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);

    final native = _FakeContinuityNative();
    final vm = ChatViewModel(
      client: _FakeClient(),
      prefsStore: _MemPrefsStore(),
      nativeEngine: native,
    );
    await vm.init();
    addTearDown(vm.dispose);

    await tester.pumpWidget(QuantaApp(viewModel: vm));
    await tester.pumpAndSettle();

    expect(find.byKey(const Key('continuity_role_pill')), findsOneWidget);
    expect(find.byKey(const Key('chat_swipe_handoff_track')), findsNothing);

    await tester.tap(find.byKey(const Key('continuity_role_pill')));
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('handoff_role_switcher')), findsOneWidget);
    expect(find.text('Local'), findsNothing);
    expect(find.text('Hôte'), findsOneWidget);
    expect(find.text('Client'), findsOneWidget);
    // Opens directly on Host tab (no redundant Local tab)
    expect(find.textContaining('Libérer la RAM'), findsOneWidget);

    await tester.tap(find.text('Client'));
    await tester.pumpAndSettle();
    expect(find.text('Scanner QR'), findsOneWidget);
  });

  testWidgets('Right-to-left arrival motion sweeps smoothly from dx>0 to Offset.zero (and respects disableAnimations)', (
    tester,
  ) async {
    tester.view.physicalSize = const Size(1024, 768);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);

    final vm = ChatViewModel(
      client: _FakeClient(),
      prefsStore: _MemPrefsStore(),
      nativeEngine: _FakeContinuityNative(),
    );
    await vm.init();
    addTearDown(vm.dispose);

    await tester.pumpWidget(QuantaApp(viewModel: vm));
    await tester.pumpAndSettle();

    FractionalTranslation curtain() => tester.widget<FractionalTranslation>(
      find.byKey(const Key('continuity_arrival_curtain')),
    );

    expect(curtain().translation, Offset.zero);

    vm.triggerArrivalAnimation('Galaxy S24 Ultra');
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 40));
    final dxEarly = curtain().translation.dx;
    expect(dxEarly, greaterThan(0.25), reason: 'Should sweep in from the RIGHT edge');

    await tester.pump(const Duration(milliseconds: 200));
    final dxMid = curtain().translation.dx;
    expect(dxMid, lessThan(dxEarly), reason: 'Should move monotonically right -> left');

    await tester.pumpAndSettle();
    expect(curtain().translation, Offset.zero);

    await tester.pumpWidget(
      MediaQuery(
        data: const MediaQueryData(
          size: Size(1024, 768),
          disableAnimations: true,
        ),
        child: QuantaApp(viewModel: vm),
      ),
    );
    await tester.pumpAndSettle();
    vm.triggerArrivalAnimation('Galaxy S24 Ultra');
    await tester.pump(const Duration(milliseconds: 30));
    expect(curtain().translation, Offset.zero);
  });

  testWidgets('1-gesture swipe-left wipes left, activates Host dock, unloads cleanly (P0-7) & has zero overflow on 360px phone with 1.3x text scale (P1-5)', (
    tester,
  ) async {
    tester.view.physicalSize = const Size(360, 780);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);

    final tmpDir = Directory.systemTemp.createTempSync('tarkh_360_');
    addTearDown(() => tmpDir.deleteSync(recursive: true));

    final native = _FakeContinuityNative(chatDirPath: tmpDir.path);
    final saved = const SavedPeer(
      id: 'http://192.168.1.99:8080/v1',
      name: 'Tablette Salon',
      transport: 'wifi',
      wifiEndpoint: 'http://192.168.1.99:8080/v1',
    );
    final vm = ChatViewModel(
      client: _FakeClient(),
      prefsStore: _MemPrefsStore(peers: [saved]),
      nativeEngine: native,
    );
    await vm.init();
    addTearDown(vm.dispose);

    // Check 360px Light & Dark with 1.3x accessibility text scale -> ZERO overflow!
    for (final mode in [ThemeMode.light, ThemeMode.dark]) {
      vm.updateSettings(vm.settings.copyWith(themeMode: mode));
      await tester.pumpWidget(
        MediaQuery(
          data: const MediaQueryData(
            size: Size(360, 780),
            textScaler: TextScaler.linear(1.3),
          ),
          child: QuantaApp(viewModel: vm),
        ),
      );
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
    }

    await tester.pumpWidget(QuantaApp(viewModel: vm));
    await tester.pumpAndSettle();

    // Load the local model so the swipe-left triggers immediate wipe-left motion
    await vm.loadModel(vm.localFiles.first);
    await tester.pumpAndSettle();

    final track = find.byKey(const Key('chat_swipe_handoff_track'));
    expect(track, findsOneWidget);

    await tester.drag(track, const Offset(-260, 0));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 120));

    final curtain = tester.widget<FractionalTranslation>(
      find.byKey(const Key('continuity_arrival_curtain')),
    );
    expect(
      curtain.translation.dx,
      lessThan(-0.05),
      reason: 'Send motion should wipe left toward the tablet',
    );

    await tester.pumpAndSettle();
    expect(native.handoffCalls, 1);
    expect(native.btOn, isTrue);
    expect(native.wifiOn, isFalse);
    expect(native.lastTargetName, 'Tablette Salon');
    expect(vm.deviceRole, TarkhDeviceRole.host);
    expect(find.textContaining('Projeté → Tablette Salon'), findsOneWidget);
    expect(find.text('Reprendre'), findsOneWidget);

    // Pull session back to phone
    await tester.tap(find.text('Reprendre'));
    await tester.pumpAndSettle();
    expect(native.handoffActive, isFalse);

    // Tap Host dock power button -> asks confirmation before stopping the server!
    await tester.tap(find.byIcon(Icons.power_settings_new_rounded));
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('confirm_stop_server_dialog')), findsOneWidget);
    expect(native.stopped, isFalse);
    await tester.tap(find.byKey(const Key('confirm_stop_server_confirm_btn')));
    await tester.pumpAndSettle();
    expect(native.stopped, isTrue);
    expect(vm.deviceRole, TarkhDeviceRole.local);
    expect(find.textContaining('Serveur actif'), findsNothing);
  });

  testWidgets('Swipe-left with no installed model fails cleanly without blanking UI (P0-3)', (
    tester,
  ) async {
    tester.view.physicalSize = const Size(390, 844);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);

    final native = _FakeContinuityNative(models: const []);
    final saved = const SavedPeer(
      id: 'http://192.168.1.99:8080/v1',
      name: 'iPad Pro',
      transport: 'wifi',
      wifiEndpoint: 'http://192.168.1.99:8080/v1',
    );
    final vm = ChatViewModel(
      client: _FakeClient(),
      prefsStore: _MemPrefsStore(peers: [saved]),
      nativeEngine: native,
    );
    await vm.init();
    addTearDown(vm.dispose);

    await tester.pumpWidget(QuantaApp(viewModel: vm));
    await tester.pumpAndSettle();

    await tester.drag(find.byKey(const Key('chat_swipe_handoff_track')), const Offset(-260, 0));
    await tester.pumpAndSettle();

    expect(native.handoffCalls, 0);
    expect(vm.deviceRole, TarkhDeviceRole.local);
    final curtain = tester.widget<FractionalTranslation>(
      find.byKey(const Key('continuity_arrival_curtain')),
    );
    expect(curtain.translation, Offset.zero);
  });

  testWidgets('TarkhSwipeHandoffTrack fires once on prolonged drag and resets on cancel (P1-1)', (
    tester,
  ) async {
    var fires = 0;
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: Center(
            child: SizedBox(
              width: 300,
              child: TarkhSwipeHandoffTrack(
                label: 'Glisser à gauche',
                onTrigger: () => fires++,
              ),
            ),
          ),
        ),
      ),
    );

    final gesture = await tester.startGesture(
      tester.getCenter(find.byType(TarkhSwipeHandoffTrack)),
    );
    for (var i = 0; i < 6; i++) {
      await gesture.moveBy(const Offset(-38, 0));
      await tester.pump(const Duration(milliseconds: 16));
    }
    await tester.pump(const Duration(milliseconds: 350));
    await gesture.moveBy(const Offset(-20, 0));
    await tester.pump(const Duration(milliseconds: 50));
    await gesture.up();
    await tester.pumpAndSettle();
    expect(fires, 1, reason: 'Prolonged drag past threshold must never double-fire');

    final cancelGesture = await tester.startGesture(
      tester.getCenter(find.byType(TarkhSwipeHandoffTrack)),
    );
    await cancelGesture.moveBy(const Offset(-80, 0));
    await tester.pump();
    await cancelGesture.cancel();
    await tester.pumpAndSettle();
    expect(fires, 1);
  });

  test('Bluetooth-only QR (btAddress == null) resolves btName via listBluetoothPeers (P0-6)', () async {
    final native = _FakeContinuityNative(
      pairedBtPeers: const [
        PairedBluetoothPeer(
          name: 'Galaxy S24 Ultra',
          address: 'AA:BB:CC:DD:EE:FF',
        ),
      ],
    );
    final vm = ChatViewModel(
      client: _FakeClient(),
      prefsStore: _MemPrefsStore(),
      nativeEngine: native,
    );
    await vm.init();
    addTearDown(vm.dispose);

    final ok = await vm.handleDeepLink(
      'tarkh://handoff?v=1&name=S24U&bt=Galaxy+S24+Ultra&key=tk-bt-99',
    );
    expect(ok, isTrue);
    expect(native.lastConnectedBtAddress, 'AA:BB:CC:DD:EE:FF');
    expect(vm.savedPeers.first.btAddress, 'AA:BB:CC:DD:EE:FF');
  });

  test('Live loopback HTTP + SSE Handoff persists to real ChatArchive without overwriting previous chat (P0-1) & executes remote shutdown', () async {
    final prevOverrides = HttpOverrides.current;
    HttpOverrides.global = null;
    addTearDown(() => HttpOverrides.global = prevOverrides);

    final tmpDir = Directory.systemTemp.createTempSync('tarkh_archive_');
    addTearDown(() => tmpDir.deleteSync(recursive: true));
    final archive = ChatArchive(tmpDir.path);

    // Seed an existing local chat A on disk to verify SSE handoff B NEVER overwrites it!
    await archive.save(
      '1000001',
      const [
        ChatMessage(id: 'a1', role: ChatRole.user, text: 'Local question A', inContext: true),
        ChatMessage(id: 'a2', role: ChatRole.assistant, text: 'Local answer A', inContext: true),
      ],
    );

    final shutdownCompleter = Completer<String>();
    final sseControllers = <HttpResponse>[];

    final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    server.autoCompress = false;
    addTearDown(() async {
      for (final r in sseControllers) {
        await r.close();
      }
      await server.close(force: true);
    });

    server.listen((req) async {
      final path = req.uri.path;
      if (path == '/v1/models') {
        req.response
          ..statusCode = 200
          ..headers.contentType = ContentType.json
          ..write(jsonEncode({
            'data': [
              {'id': 'qwen4-35b', 'owned_by': 'llamacpp'},
            ],
          }));
        await req.response.close();
      } else if (path == '/tarkh/events') {
        req.response.statusCode = 200;
        req.response.headers.set('content-type', 'text/event-stream; charset=utf-8');
        req.response.bufferOutput = false;
        sseControllers.add(req.response);
        req.response.add(
          utf8.encode(
            'event: handoff\ndata: ${jsonEncode({
              'seq': 1,
              'deviceName': 'Galaxy S24 Ultra',
              'model': 'qwen4-35b',
              'messages': [
                {'role': 'user', 'content': 'Bonjour depuis le téléphone'},
                {'role': 'assistant', 'content': 'Transfert instantané réussi !'},
              ],
            })}\n\n',
          ),
        );
        await req.response.flush();
      } else if (path == '/tarkh/control/shutdown' && req.method == 'POST') {
        final auth = req.headers.value('authorization') ?? '';
        if (!shutdownCompleter.isCompleted) shutdownCompleter.complete(auth);
        req.response
          ..statusCode = 200
          ..headers.contentType = ContentType.json
          ..write('{"ok":true,"status":"unloading"}');
        await req.response.close();
      } else {
        req.response.statusCode = 404;
        await req.response.close();
      }
    });

    final baseEndpoint = 'http://127.0.0.1:${server.port}/v1';
    final vm = ChatViewModel(
      client: LlamaClient(),
      prefsStore: _MemPrefsStore(),
      nativeEngine: _FakeContinuityNative(chatDirPath: tmpDir.path),
      continuityClientFactory: http.Client.new,
    );
    await vm.init();
    addTearDown(vm.dispose);

    // Open chat A first so _chatId == '1000001'
    await vm.openChat('1000001');
    expect(vm.activeChatId, '1000001');

    final ok = await vm.connectToSavedPeer(
      SavedPeer(
        id: baseEndpoint,
        name: 'Galaxy S24 Ultra',
        transport: 'wifi',
        wifiEndpoint: baseEndpoint,
        apiKey: 'demo-key-42',
      ),
      animateArrival: false,
    );
    expect(ok, isTrue);

    for (var i = 0; i < 40 && vm.messages.firstOrNull?.text != 'Bonjour depuis le téléphone'; i++) {
      await Future<void>.delayed(const Duration(milliseconds: 50));
    }
    expect(vm.messages.length, 2);
    expect(vm.messages.first.text, 'Bonjour depuis le téléphone');
    expect(vm.messages.every((m) => m.inContext), isTrue);
    expect(vm.activeChatId, isNot('1000001'));
    expect(RegExp(r'^\d{1,20}$').hasMatch(vm.activeChatId ?? ''), isTrue);
    expect(vm.arrivalMotionNonce, greaterThanOrEqualTo(1));

    // Wait briefly for async archive write, then verify BOTH chat A and handed-off chat B exist on disk!
    await Future<void>.delayed(const Duration(milliseconds: 120));
    final listed = await archive.list();
    expect(listed.length, 2);
    final savedA = await archive.open('1000001');
    expect(savedA.first.text, 'Local question A');
    final savedB = await archive.open(vm.activeChatId!);
    expect(savedB.length, 2);
    expect(savedB.every((m) => m.inContext), isTrue);

    // 1-click remote shutdown from client -> verifies Bearer auth & phone unload!
    final shutOk = await vm.shutdownRemoteHost();
    expect(shutOk, isTrue);
    expect(await shutdownCompleter.future.timeout(const Duration(seconds: 2)), 'Bearer demo-key-42');
  });
}
