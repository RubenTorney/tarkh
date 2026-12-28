import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/domain/models/app_language.dart';
import 'package:quanta_app/domain/models/app_update_info.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:quanta_app/domain/models/exposure_policy.dart';
import 'package:quanta_app/domain/models/peer_pairing.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';

class _MemPrefs extends PrefsStore {
  _MemPrefs({required ChatSettings initial, List<SavedPeer> peers = const []})
    : _settings = initial,
      _peers = List<SavedPeer>.from(peers);

  ChatSettings _settings;
  List<SavedPeer> _peers;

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
}

class _FakeBtNative extends NativeEngine {
  _FakeBtNative({this.reconnectSucceeds = true});

  bool reconnectSucceeds;
  int connectCalls = 0;
  PeerTunnelStatus tunnel = const PeerTunnelStatus();

  @override
  Future<bool> available() async => true;

  @override
  Future<List<LocalModel>> list() async => const [];

  @override
  Future<RemoteBridgeStatus> bridgeStatus() async => const RemoteBridgeStatus();

  @override
  Future<void> setLanguage(AppLanguage language) async {}

  @override
  Future<RemoteBridgeStatus> setAutoUnloadOnExit(bool enabled) async =>
      const RemoteBridgeStatus();

  @override
  Future<String?> getInitialDeepLink() async => null;

  @override
  Future<PeerTunnelStatus> peerTunnelStatus() async => tunnel;

  @override
  Future<PeerTunnelStatus> connectBluetoothPeer({
    required String address,
    String transport = 'auto',
    int psm = 0,
  }) async {
    connectCalls++;
    if (!reconnectSucceeds) {
      tunnel = const PeerTunnelStatus(
        connected: false,
        error: 'Could not reach Tarkh Bluetooth bridge on Galaxy S24 Ultra.',
      );
      return tunnel;
    }
    tunnel = PeerTunnelStatus(
      connected: true,
      localPort: 54321,
      endpoint: 'http://127.0.0.1:54321',
      peerName: 'Galaxy S24 Ultra',
      peerAddress: address,
      transport: 'rfcomm',
    );
    return tunnel;
  }

  @override
  Future<void> stop() async {}

  @override
  void onImportProgress(void Function(ImportProgress progress)? listener) {}

  @override
  void onBundleDownloadProgress(
    void Function(BundleDownloadProgress progress)? listener,
  ) {}

  @override
  void onUpdateDownloadProgress(
    void Function(AppUpdateDownloadState state)? listener,
  ) {}

  @override
  void onAppResumed(void Function()? listener) {}

  @override
  void onContinuityEvents({
    void Function(String reason)? onRemoteShutdown,
    void Function(RemoteBridgeStatus status)? onBridgeChanged,
    void Function(String uri)? onDeepLink,
    void Function(IncomingPairingRequest req)? onPairingRequest,
  }) {}
}

class _FakeModelClient extends LlamaClient {
  final List<String> fetchedEndpoints = [];
  int alivePort = 54321;

  @override
  Future<List<ServedModel>> fetchModels(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 5),
  }) async {
    final uri = Uri.parse(policy.openaiBaseUrl);
    fetchedEndpoints.add(uri.toString());
    if (uri.port == alivePort && uri.host == '127.0.0.1') {
      return const [ServedModel(id: 'Qwen4-35B-A3B', isLlamaCpp: true)];
    }
    throw http.ClientException(
      'SocketException: Connection refused (OS Error: Connection refused, errno = 111), address = ${uri.host}, port = 51398',
      uri.replace(path: '/v1/models'),
    );
  }

  @override
  Future<LlamaCapabilities?> fetchLlamaCapabilities(
    ExposurePolicy policy,
    String apiKey,
  ) async => const LlamaCapabilities(vision: false);
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test(
    'init() with stale ephemeral 127.0.0.1:<port> and no saved peers falls back cleanly to Local mode with zero error',
    () async {
      final prefs = _MemPrefs(
        initial: const ChatSettings(
          useEmbedded: false,
          endpoint: 'http://127.0.0.1:43673',
          language: AppLanguage.en,
        ),
      );
      final native = _FakeBtNative();
      final client = _FakeModelClient();
      final vm = ChatViewModel(
        prefsStore: prefs,
        nativeEngine: native,
        client: client,
      );
      addTearDown(vm.dispose);

      await vm.init();

      expect(vm.settings.useEmbedded, isTrue);
      expect(vm.settings.endpoint, isEmpty);
      expect(vm.engineError, isNull);
      expect(vm.connectionState, EngineConnectionState.idle);
    },
  );

  test(
    'init() with stale ephemeral BT port and saved Bluetooth peer auto-reconnects on fresh port; Retry re-opens tunnel when offline',
    () async {
      const saved = SavedPeer(
        id: 's24u',
        name: 'Galaxy S24 Ultra',
        transport: 'bt',
        btAddress: 'AA:BB:CC:DD:EE:FF',
        apiKey: 'secret-token',
        model: 'Qwen4-35B-A3B',
        lastUsedMs: 1700000000000,
      );
      final prefs = _MemPrefs(
        initial: const ChatSettings(
          useEmbedded: false,
          endpoint: 'http://127.0.0.1:43673',
          apiKey: 'secret-token',
          language: AppLanguage.en,
        ),
        peers: [saved],
      );
      final native = _FakeBtNative(reconnectSucceeds: false);
      final client = _FakeModelClient();
      final vm = ChatViewModel(
        prefsStore: prefs,
        nativeEngine: native,
        client: client,
      );
      addTearDown(vm.dispose);

      await vm.init();
      // Should have attempted BT reconnect instead of hitting dead port 43673
      expect(native.connectCalls, 1);
      expect(client.fetchedEndpoints, isEmpty);
      expect(vm.engineError, isNotNull);
      expect(vm.engineError, isNot(contains('SocketException')));
      expect(vm.engineError, isNot(contains('43673')));

      // Now the server phone turns BT bridge ON and user taps Retry
      native.reconnectSucceeds = true;
      await vm.retryCurrentError();

      expect(native.connectCalls, 2);
      expect(vm.connectionState, EngineConnectionState.connected);
      expect(vm.settings.endpoint, 'http://127.0.0.1:54321');
      expect(vm.engineError, isNull);
    },
  );

  test(
    'Connection refused on real remote LAN host shows clean localized message without raw SocketException noise',
    () async {
      final prefs = _MemPrefs(
        initial: const ChatSettings(
          useEmbedded: false,
          endpoint: 'http://192.168.1.42:8080',
          apiKey: 'lan-token',
          language: AppLanguage.en,
        ),
      );
      final native = _FakeBtNative();
      final client = _FakeModelClient();
      final vm = ChatViewModel(
        prefsStore: prefs,
        nativeEngine: native,
        client: client,
      );
      addTearDown(vm.dispose);

      await vm.init();

      expect(vm.settings.useEmbedded, isFalse);
      expect(vm.connectionState, EngineConnectionState.offline);
      expect(vm.engineError, isNotNull);
      expect(vm.engineError, contains('192.168.1.42:8080'));
      expect(vm.engineError, isNot(contains('errno = 111')));
      expect(vm.engineError, isNot(contains('SocketException')));
    },
  );
}
