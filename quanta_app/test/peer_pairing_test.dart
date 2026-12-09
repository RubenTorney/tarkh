import 'package:flutter_test/flutter_test.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/domain/models/peer_pairing.dart';

void main() {
  group('TarkhPeerPairing', () {
    test('encodes and parses full Wi-Fi + Bluetooth + BLE L2CAP pairing link', () {
      const original = TarkhPeerPairing(
        deviceName: 'Galaxy S24 Ultra',
        model: 'quanta-local',
        wifiEndpoint: 'http://192.168.1.42:8080/v1',
        btName: 'Galaxy S24 Ultra',
        btAddress: 'AA:BB:CC:DD:EE:FF',
        btBlePsm: 192,
        apiKey: 'tk_test_secret_1234',
      );
      final encoded = original.encode();
      expect(encoded.startsWith('tarkh://pair?'), isTrue);

      final parsed = TarkhPeerPairing.tryParse(encoded);
      expect(parsed, isNotNull);
      expect(parsed!.deviceName, 'Galaxy S24 Ultra');
      expect(parsed.model, 'quanta-local');
      expect(parsed.wifiEndpoint, 'http://192.168.1.42:8080/v1');
      expect(parsed.btName, 'Galaxy S24 Ultra');
      expect(parsed.btAddress, 'AA:BB:CC:DD:EE:FF');
      expect(parsed.btBlePsm, 192);
      expect(parsed.apiKey, 'tk_test_secret_1234');
      expect(parsed.hasWifi, isTrue);
      expect(parsed.hasBluetooth, isTrue);
    });

    test('parses Bluetooth-only pairing link without Wi-Fi', () {
      const btOnly = TarkhPeerPairing(
        deviceName: 'S24U',
        btName: 'S24U',
        btBlePsm: 145,
        apiKey: 'tk_bt_only',
      );
      final parsed = TarkhPeerPairing.tryParse(btOnly.encode());
      expect(parsed, isNotNull);
      expect(parsed!.hasWifi, isFalse);
      expect(parsed.hasBluetooth, isTrue);
      expect(parsed.btBlePsm, 145);
      expect(parsed.apiKey, 'tk_bt_only');
    });

    test('parses zero-install Web-App QR URL with #key fragment', () {
      final parsed = TarkhPeerPairing.tryParse(
        'http://192.168.1.42:8080/#key=tk_live_abc123',
      );
      expect(parsed, isNotNull);
      expect(parsed!.hasWifi, isTrue);
      expect(parsed.wifiEndpoint, 'http://192.168.1.42:8080/v1');
      expect(parsed.apiKey, 'tk_live_abc123');
    });

    test('accepts raw http endpoint fallback and rejects garbage', () {
      final rawHttp = TarkhPeerPairing.tryParse('http://10.0.0.5:8080/v1');
      expect(rawHttp, isNotNull);
      expect(rawHttp!.wifiEndpoint, 'http://10.0.0.5:8080/v1');
      expect(TarkhPeerPairing.tryParse('not a valid link'), isNull);
      expect(TarkhPeerPairing.tryParse(''), isNull);
    });
  });

  group('NativeEngine peer data models', () {
    test('deserializes DiscoveredWifiPeer, BluetoothPeersListing and PeerTunnelStatus', () {
      final wifi = DiscoveredWifiPeer.fromMap({
        'name': 'Tarkh-SM-S928B',
        'host': '192.168.1.42',
        'port': 8080,
        'endpoint': 'http://192.168.1.42:8080/v1',
        'model': 'MiniCPM5-v14',
      });
      expect(wifi.endpoint, 'http://192.168.1.42:8080/v1');
      expect(wifi.model, 'MiniCPM5-v14');

      final bt = BluetoothPeersListing.fromMap({
        'supported': true,
        'adapterOn': true,
        'permissionGranted': true,
        'peers': [
          {
            'name': 'Galaxy S24 Ultra',
            'address': '11:22:33:44:55:66',
            'paired': true,
            'transport': 'ble_l2cap',
            'tarkhDetected': true,
            'rssi': -48,
          },
        ],
      });
      expect(bt.peers.length, 1);
      expect(bt.peers.single.tarkhDetected, isTrue);
      expect(bt.peers.single.transport, 'ble_l2cap');

      final tunnel = PeerTunnelStatus.fromMap({
        'connected': true,
        'localPort': 41234,
        'endpoint': 'http://127.0.0.1:41234/v1',
        'peerName': 'Galaxy S24 Ultra',
        'transport': 'rfcomm',
      });
      expect(tunnel.connected, isTrue);
      expect(tunnel.endpoint, 'http://127.0.0.1:41234/v1');
    });
  });
}
