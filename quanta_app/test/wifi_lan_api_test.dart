import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:quanta_app/domain/models/exposure_policy.dart';
import 'package:quanta_app/domain/models/lan_access_config.dart';
import 'package:quanta_app/ui/core/quanta_theme.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';
import 'package:quanta_app/ui/features/models/engine_sheet.dart';
import 'package:quanta_app/ui/features/models/handoff_sheet.dart';

class _MemPrefs extends PrefsStore {
  _MemPrefs({ChatSettings? initial})
    : _settings = initial ?? const ChatSettings(useEmbedded: true);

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
}

void main() {
  group('LanAccessPolicy & LanIpAllowlist', () {
    test('validates ports strictly within 1024..65535', () {
      expect(LanAccessPolicy.isValidPort(0), isFalse);
      expect(LanAccessPolicy.isValidPort(80), isFalse);
      expect(LanAccessPolicy.isValidPort(1023), isFalse);
      expect(LanAccessPolicy.isValidPort(1024), isTrue);
      expect(LanAccessPolicy.isValidPort(8080), isTrue);
      expect(LanAccessPolicy.isValidPort(65535), isTrue);
      expect(LanAccessPolicy.isValidPort(65536), isFalse);
      expect(LanAccessPolicy.parsePort('11434'), 11434);
      expect(LanAccessPolicy.parsePort('abc'), isNull);
    });

    test('parses and matches exact IPv4, CIDR subnets, and wildcard prefixes', () {
      final empty = LanIpAllowlist.parse('');
      expect(empty.isEmpty, isTrue);
      expect(empty.isValid, isTrue);
      expect(empty.allowsIpv4('192.168.1.42'), isTrue);

      final parsed = LanIpAllowlist.parse(
        '192.168.1.42, 192.168.2.0/24; 10.0.* 172.16.5.',
      );
      expect(parsed.isValid, isTrue);
      expect(parsed.rules.length, 4);
      expect(parsed.allowsIpv4('192.168.1.42'), isTrue);
      expect(parsed.allowsIpv4('192.168.1.43'), isFalse);
      expect(parsed.allowsIpv4('192.168.2.199'), isTrue);
      expect(parsed.allowsIpv4('192.168.3.1'), isFalse);
      expect(parsed.allowsIpv4('10.0.44.5'), isTrue);
      expect(parsed.allowsIpv4('10.1.0.1'), isFalse);
      expect(parsed.allowsIpv4('172.16.5.9'), isTrue);
      expect(parsed.allowsIpv4('172.16.6.9'), isFalse);

      final slashZero = LanIpAllowlist.parse('0.0.0.0/0');
      expect(slashZero.isValid, isTrue);
      expect(slashZero.allowsIpv4('192.168.99.9'), isTrue);

      final bad = LanIpAllowlist.parse('192.168.1.42, 999.1.1.1, 10.0.0.0/33');
      expect(bad.isValid, isFalse);
      expect(bad.invalidEntries, ['999.1.1.1', '10.0.0.0/33']);
    });

    test('buildCurlExample formats endpoint and Bearer token cleanly', () {
      final cmd = LanAccessPolicy.buildCurlExample(
        baseUrl: 'http://192.168.1.42:8080/v1/',
        bearerToken: 'tkp-test123',
      );
      expect(cmd, contains('http://192.168.1.42:8080/v1/chat/completions'));
      expect(cmd, contains('Authorization: Bearer tkp-test123'));
      expect(cmd, contains('"model":"quanta-local"'));
    });

    test('buildHermesSnippet omits adb forward for direct Wi-Fi / LAN mode', () {
      final snippet = ChatViewModel.buildHermesSnippet(
        baseUrl: 'http://192.168.1.42:8080/v1',
        apiKey: 'tkp-lan-secret',
        bluetooth: false,
        lan: true,
      );
      expect(snippet, isNot(contains('adb -d forward')));
      expect(snippet, contains('OPENAI_BASE_URL="http://192.168.1.42:8080/v1"'));
      expect(snippet, contains('OPENAI_API_KEY="tkp-lan-secret"'));
    });
  });

  testWidgets(
    'Wi-Fi / LAN UI defaults OFF, gates enable on security dialog, manages port/allowlist/tokens & cleanly toggles OFF',
    (tester) async {
      debugDefaultTargetPlatformOverride = TargetPlatform.android;
      const channel = MethodChannel('test/quanta-wifi-lan-ui');
      final messenger = tester.binding.defaultBinaryMessenger;

      var wifiEnabled = false;
      var lanPort = 8080;
      var lanAllowlist = '';
      var setWifiCalls = 0;
      var updateConfigCalls = 0;
      var generateCalls = 0;
      var rotateCalls = 0;
      var revokeLanCalls = 0;
      final tokens = <Map<String, Object?>>[];

      Map<String, Object?> bridgeMap({String? mintedToken, String? mintedId}) => {
        'enginePort': 43120,
        'usbPort': 8080,
        'lanIp': '192.168.1.42',
        'wifiEnabled': wifiEnabled,
        'wifiHost': wifiEnabled ? '192.168.1.42' : null,
        'wifiBindHost': wifiEnabled ? '0.0.0.0' : '127.0.0.1',
        'wifiPort': wifiEnabled ? lanPort : 0,
        'lanRequestedPort': lanPort,
        'lanAllowlist': lanAllowlist,
        'wifiClients': wifiEnabled ? 1 : 0,
        'wifiRequestsTotal': wifiEnabled ? 7 : 0,
        'wifiBlockedRequests': wifiEnabled ? 2 : 0,
        'lanTokensCount': tokens.length,
        'lanTokenHint': tokens.isNotEmpty ? 'abcdef' : null,
        'generatedToken': ?mintedToken,
        'generatedTokenId': ?mintedId,
        'btSupported': true,
        'btAdapterOn': true,
        'btPermissionGranted': true,
        'btEnabled': false,
        'pairedClientsCount': tokens.length,
        'pairedClients': tokens,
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
                'bytes': 4500000000,
                'projector': false,
                'parts': 1,
              },
            ];
          case 'start':
            return {'port': 43120, 'key': 'tk-internal-loopback'};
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
            return bridgeMap();
          case 'setWifiBridge':
            setWifiCalls++;
            final args = call.arguments as Map;
            wifiEnabled = args['enabled'] == true;
            if (args['port'] is int) lanPort = args['port'] as int;
            if (args['allowlist'] is String) {
              lanAllowlist = args['allowlist'] as String;
            }
            String? minted;
            String? mintedId;
            if (wifiEnabled && tokens.isEmpty) {
              mintedId = 'lan-auto1';
              minted = 'tkp-initial-lan-token-abcdef';
              tokens.add({
                'id': mintedId,
                'clientName': 'Wi-Fi / LAN API',
                'createdAtMs': 1700000000000,
                'lastUsedAtMs': 1700000000000,
              });
            }
            return bridgeMap(mintedToken: minted, mintedId: mintedId);
          case 'updateLanConfig':
            updateConfigCalls++;
            final args = call.arguments as Map;
            lanPort = args['port'] as int;
            lanAllowlist = args['allowlist'] as String;
            return bridgeMap();
          case 'generateLanToken':
            final args = call.arguments as Map;
            final rotate = args['rotate'] == true;
            if (rotate) {
              rotateCalls++;
              tokens.clear();
            } else {
              generateCalls++;
            }
            final id = rotate ? 'lan-rot1' : 'lan-gen$generateCalls';
            final tok = rotate
                ? 'tkp-rotated-secret-999999'
                : 'tkp-generated-secret-111111';
            tokens.add({
              'id': id,
              'clientName': 'Wi-Fi / LAN API',
              'createdAtMs': 1700000001000,
              'lastUsedAtMs': 1700000001000,
            });
            return {
              'token': tok,
              'id': id,
              'clientName': 'Wi-Fi / LAN API',
              'status': bridgeMap(),
            };
          case 'revokeLanTokens':
            revokeLanCalls++;
            tokens.clear();
            return bridgeMap();
          case 'setAutoUnloadOnExit':
            return bridgeMap();
        }
        return null;
      });

      final vm = ChatViewModel(
        client: _StubClient(),
        prefsStore: _MemPrefs(),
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

      // 1. Default state: Wi-Fi / LAN tab exists, OFF by default
      expect(find.byKey(const Key('host_transport_usb')), findsOneWidget);
      expect(find.byKey(const Key('host_transport_wifi')), findsOneWidget);
      expect(find.byKey(const Key('host_transport_bt')), findsOneWidget);
      expect(vm.remoteBridge.wifiEnabled, isFalse);

      await tester.tap(find.byKey(const Key('host_transport_wifi')));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('host_wifi_switch')), findsOneWidget);
      expect(find.byKey(const Key('wifi_lan_security_banner')), findsNothing);
      expect(find.text('Bind 127.0.0.1:8080'), findsOneWidget);

      // 2. Tapping switch ON opens security confirmation dialog; Cancel keeps LAN OFF
      await tester.tap(find.byKey(const Key('host_wifi_switch')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('wifi_lan_security_dialog')), findsOneWidget);
      await tester.tap(find.byKey(const Key('wifi_lan_security_cancel_btn')));
      await tester.pumpAndSettle();
      expect(setWifiCalls, 0);
      expect(vm.remoteBridge.wifiEnabled, isFalse);

      // 3. Confirming security dialog enables LAN, shows warning banner, endpoint & telemetry
      await tester.tap(find.byKey(const Key('host_wifi_switch')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('wifi_lan_security_confirm_btn')));
      await tester.pumpAndSettle();
      expect(setWifiCalls, 1);
      expect(vm.remoteBridge.wifiEnabled, isTrue);
      expect(find.byKey(const Key('wifi_lan_security_banner')), findsOneWidget);
      expect(find.text('http://192.168.1.42:8080/v1'), findsOneWidget);
      expect(find.text('Bind 0.0.0.0:8080'), findsOneWidget);
      expect(find.text('1 active'), findsWidgets);
      expect(find.text('7 reqs'), findsOneWidget);
      expect(find.text('2 blocked'), findsOneWidget);
      expect(find.byKey(const Key('wifi_copy_base_url_btn')), findsOneWidget);
      expect(find.byKey(const Key('wifi_copy_curl_btn')), findsOneWidget);
      expect(vm.activeLanToken, 'tkp-initial-lan-token-abcdef');

      // Wait for top toast pill to auto-dismiss before interacting with scrolled controls.
      await tester.pump(const Duration(seconds: 3));
      await tester.pumpAndSettle();

      // 4. Token lifecycle: Rotate + Generate + Revoke LAN
      final rotateBtn = find.byKey(const Key('wifi_rotate_token_btn'));
      await tester.scrollUntilVisible(
        rotateBtn,
        180,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.pumpAndSettle();
      await tester.tap(rotateBtn);
      await tester.pumpAndSettle();
      expect(rotateCalls, 1);
      expect(vm.activeLanToken, 'tkp-rotated-secret-999999');

      await tester.pump(const Duration(seconds: 3));
      await tester.pumpAndSettle();

      final genBtn = find.byKey(const Key('wifi_generate_token_btn'));
      await tester.ensureVisible(genBtn);
      await tester.pumpAndSettle();
      await tester.tap(genBtn);
      await tester.pumpAndSettle();
      expect(generateCalls, 1);
      expect(vm.activeLanToken, 'tkp-generated-secret-111111');

      await tester.pump(const Duration(seconds: 3));
      await tester.pumpAndSettle();

      final revokeLanBtn = find.byKey(const Key('wifi_revoke_tokens_btn'));
      await tester.ensureVisible(revokeLanBtn);
      await tester.pumpAndSettle();
      await tester.tap(revokeLanBtn);
      await tester.pumpAndSettle();
      expect(revokeLanCalls, 1);
      expect(vm.activeLanToken, isNull);

      await tester.pump(const Duration(seconds: 3));
      await tester.pumpAndSettle();

      // 5. Port & IP allowlist validation + Apply
      final portField = find.byKey(const Key('wifi_port_field'));
      final allowField = find.byKey(const Key('wifi_allowlist_field'));
      final applyBtn = find.byKey(const Key('wifi_apply_config_btn'));

      await tester.scrollUntilVisible(
        applyBtn,
        180,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.pumpAndSettle();
      await tester.enterText(portField, '80');
      await tester.tap(applyBtn);
      await tester.pumpAndSettle();
      expect(updateConfigCalls, 0);
      expect(find.byKey(const Key('wifi_config_validation_error')), findsOneWidget);

      await tester.enterText(portField, '11434');
      await tester.enterText(allowField, '999.1.1.1');
      await tester.tap(applyBtn);
      await tester.pumpAndSettle();
      expect(updateConfigCalls, 0);
      expect(find.byKey(const Key('wifi_config_validation_error')), findsOneWidget);

      await tester.enterText(allowField, '192.168.1.42, 192.168.1.0/24');
      await tester.tap(applyBtn);
      await tester.pumpAndSettle();
      expect(updateConfigCalls, 1);
      expect(lanPort, 11434);
      expect(lanAllowlist, '192.168.1.42, 192.168.1.0/24');

      await tester.pump(const Duration(seconds: 3));
      await tester.pumpAndSettle();

      // 6. Toggle LAN OFF cleanly returns to loopback without confirmation dialog
      await tester.drag(find.byType(ListView).first, const Offset(0, 900));
      await tester.pumpAndSettle();
      await tester.ensureVisible(find.byKey(const Key('host_wifi_switch')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('host_wifi_switch')));
      await tester.pumpAndSettle();
      expect(setWifiCalls, 2);
      expect(vm.remoteBridge.wifiEnabled, isFalse);
      expect(find.text('Bind 127.0.0.1:8080'), findsOneWidget);

      await tester.pump(const Duration(seconds: 3));
      await tester.pumpAndSettle();

      // 7. API tab also exposes Wi-Fi / LAN transport pill and switch
      await tester.drag(find.byType(ListView).first, const Offset(0, 600));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('hub_tab_api')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('api_transport_wifi')), findsOneWidget);
      await tester.tap(find.byKey(const Key('api_transport_wifi')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('api_wifi_switch')), findsOneWidget);

      // 8. HandoffSheet exposes opt-in Wi-Fi / LAN switch (default OFF)
      await tester.pumpWidget(
        MaterialApp(
          theme: QuantaTheme.light(),
          home: Scaffold(body: HandoffSheet(viewModel: vm)),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('handoff_wifi_switch')), findsOneWidget);
    },
  );
}
