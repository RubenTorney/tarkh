import 'dart:convert';

/// Persisted paired device for 1-tap Tarkh Continuity switching (Phone <-> Tablet / PC).
class SavedPeer {
  const SavedPeer({
    required this.id,
    required this.name,
    this.transport = 'wifi',
    this.wifiEndpoint,
    this.btName,
    this.btAddress,
    this.btBlePsm = 0,
    this.apiKey = '',
    this.model = 'quanta-local',
    this.lastUsedMs = 0,
  });

  factory SavedPeer.fromJson(Map<String, Object?> map) => SavedPeer(
    id: (map['id'] as String?) ?? '',
    name: (map['name'] as String?) ?? 'Tarkh',
    transport: (map['transport'] as String?) ?? 'wifi',
    wifiEndpoint: map['wifiEndpoint'] as String?,
    btName: map['btName'] as String?,
    btAddress: map['btAddress'] as String?,
    btBlePsm: (map['btBlePsm'] as num?)?.toInt() ?? 0,
    apiKey: (map['apiKey'] as String?) ?? '',
    model: (map['model'] as String?) ?? 'quanta-local',
    lastUsedMs: (map['lastUsedMs'] as num?)?.toInt() ?? 0,
  );

  final String id;
  final String name;
  final String transport; // 'wifi' | 'bluetooth' | 'ble_l2cap'
  final String? wifiEndpoint;
  final String? btName;
  final String? btAddress;
  final int btBlePsm;
  final String apiKey;
  final String model;
  final int lastUsedMs;

  bool get hasWifi => wifiEndpoint != null && wifiEndpoint!.trim().isNotEmpty;
  bool get hasBluetooth =>
      (btAddress != null && btAddress!.trim().isNotEmpty) ||
      (btName != null && btName!.trim().isNotEmpty) ||
      btBlePsm > 0;

  Map<String, Object?> toJson() => {
    'id': id,
    'name': name,
    'transport': transport,
    'wifiEndpoint': wifiEndpoint,
    'btName': btName,
    'btAddress': btAddress,
    'btBlePsm': btBlePsm,
    'apiKey': apiKey,
    'model': model,
    'lastUsedMs': lastUsedMs,
  };

  SavedPeer copyWith({
    String? name,
    String? transport,
    String? wifiEndpoint,
    String? btName,
    String? btAddress,
    int? btBlePsm,
    String? apiKey,
    String? model,
    int? lastUsedMs,
  }) => SavedPeer(
    id: id,
    name: name ?? this.name,
    transport: transport ?? this.transport,
    wifiEndpoint: wifiEndpoint ?? this.wifiEndpoint,
    btName: btName ?? this.btName,
    btAddress: btAddress ?? this.btAddress,
    btBlePsm: btBlePsm ?? this.btBlePsm,
    apiKey: apiKey ?? this.apiKey,
    model: model ?? this.model,
    lastUsedMs: lastUsedMs ?? this.lastUsedMs,
  );

  static String encodeList(List<SavedPeer> peers) =>
      jsonEncode(peers.map((p) => p.toJson()).toList());

  static List<SavedPeer> decodeList(String? raw) {
    if (raw == null || raw.trim().isEmpty) return const [];
    try {
      final decoded = jsonDecode(raw);
      if (decoded is! List) return const [];
      return decoded
          .whereType<Map>()
          .map(
            (m) => SavedPeer.fromJson(
              m.map((k, v) => MapEntry(k.toString(), v)),
            ),
          )
          .where((p) => p.id.isNotEmpty)
          .toList(growable: false);
    } catch (_) {
      return const [];
    }
  }
}

/// Cross-platform Tarkh-to-Tarkh peer pairing & Continuity handoff link (`tarkh://pair?...` / `tarkh://handoff?...`).
class TarkhPeerPairing {
  const TarkhPeerPairing({
    this.deviceName = '',
    this.model = 'quanta-local',
    this.wifiEndpoint,
    this.btName,
    this.btAddress,
    this.btBlePsm = 0,
    this.apiKey = '',
    this.isHandoff = false,
  });

  final String deviceName;
  final String model;
  final String? wifiEndpoint;
  final String? btName;
  final String? btAddress;
  final int btBlePsm;
  final String apiKey;
  final bool isHandoff;

  bool get hasWifi => wifiEndpoint != null && wifiEndpoint!.trim().isNotEmpty;
  bool get hasBluetooth =>
      (btAddress != null && btAddress!.trim().isNotEmpty) ||
      (btName != null && btName!.trim().isNotEmpty) ||
      btBlePsm > 0;

  String encode() {
    final params = <String, String>{'v': '1'};
    if (deviceName.trim().isNotEmpty) params['name'] = deviceName.trim();
    if (model.trim().isNotEmpty) params['model'] = model.trim();
    if (hasWifi) params['wifi'] = wifiEndpoint!.trim();
    if (btName != null && btName!.trim().isNotEmpty) {
      params['bt'] = btName!.trim();
    }
    if (btAddress != null && btAddress!.trim().isNotEmpty) {
      params['mac'] = btAddress!.trim();
    }
    if (btBlePsm > 0) params['psm'] = '$btBlePsm';
    if (apiKey.trim().isNotEmpty) params['key'] = apiKey.trim();
    return Uri(scheme: 'tarkh', host: 'pair', queryParameters: params).toString();
  }

  /// Parses either a `tarkh://pair?...` URI or a raw `http(s)://...` endpoint.
  static TarkhPeerPairing? tryParse(String raw) {
    final text = raw.trim();
    if (text.isEmpty) return null;
    final uri = Uri.tryParse(text);
    if (uri == null) return null;

    if (uri.scheme.toLowerCase() == 'tarkh' &&
        (uri.host.toLowerCase() == 'pair' ||
            uri.host.toLowerCase() == 'handoff' ||
            uri.path.contains('pair') ||
            uri.path.contains('handoff'))) {
      final isHandoff =
          uri.host.toLowerCase() == 'handoff' || uri.path.contains('handoff');
      final q = uri.queryParameters;
      final wifi = q['wifi']?.trim();
      final key = (q['key'] ?? '').trim();
      final psm = int.tryParse(q['psm'] ?? '') ?? 0;
      final bt = q['bt']?.trim();
      final mac = q['mac']?.trim();
      if ((wifi == null || wifi.isEmpty) &&
          (bt == null || bt.isEmpty) &&
          (mac == null || mac.isEmpty) &&
          key.isEmpty) {
        return null;
      }
      return TarkhPeerPairing(
        deviceName: (q['name'] ?? '').trim(),
        model: (q['model'] ?? 'quanta-local').trim(),
        wifiEndpoint: (wifi != null && wifi.isNotEmpty) ? wifi : null,
        btName: (bt != null && bt.isNotEmpty) ? bt : null,
        btAddress: (mac != null && mac.isNotEmpty) ? mac : null,
        btBlePsm: psm > 0 && psm <= 65535 ? psm : 0,
        apiKey: key,
        isHandoff: isHandoff,
      );
    }

    if ((uri.scheme == 'http' || uri.scheme == 'https') && uri.host.isNotEmpty) {
      String extractedKey = (uri.queryParameters['key'] ?? '').trim();
      if (extractedKey.isEmpty && uri.fragment.isNotEmpty) {
        final frag = Uri.splitQueryString(uri.fragment);
        extractedKey = (frag['key'] ?? '').trim();
      }
      final isHandoff = uri.queryParameters['handoff'] == '1';
      final cleanPath = uri.path.replaceFirst(RegExp(r'/+$'), '');
      final apiPath = cleanPath.endsWith('/v1')
          ? cleanPath
          : (cleanPath.isEmpty ? '/v1' : '$cleanPath/v1');
      final cleanEndpoint = Uri(
        scheme: uri.scheme,
        host: uri.host,
        port: uri.hasPort ? uri.port : null,
        path: apiPath,
      ).toString();
      return TarkhPeerPairing(
        wifiEndpoint: cleanEndpoint,
        apiKey: extractedKey,
        isHandoff: isHandoff,
      );
    }
    return null;
  }
}

/// Ephemeral local-loopback pairing approval QR payload
/// (`tarkh://approve?id=<request_id>&code=<6-digit>`).
///
/// Security property: contains ZERO Bearer secrets — only references an
/// already-pending loopback pairing request stored in the phone's
/// `RemoteBridge` (60s TTL). Scanning it on the host phone authorizes that
/// request with zero token copy-paste.
class TarkhPairingApproval {
  const TarkhPairingApproval({
    required this.requestId,
    required this.code,
    this.clientName,
  });

  final String requestId;
  final String code;
  final String? clientName;

  String encode() {
    final params = <String, String>{
      'id': requestId,
      'code': code,
    };
    if (clientName != null && clientName!.trim().isNotEmpty) {
      params['client'] = clientName!.trim();
    }
    return Uri(scheme: 'tarkh', host: 'approve', queryParameters: params)
        .toString();
  }

  static TarkhPairingApproval? tryParse(String raw) {
    final text = raw.trim();
    if (text.isEmpty) return null;
    final uri = Uri.tryParse(text);
    if (uri == null) return null;
    if (uri.scheme.toLowerCase() != 'tarkh') return null;
    final isApprove = uri.host.toLowerCase() == 'approve' ||
        uri.path.toLowerCase().contains('approve');
    if (!isApprove) return null;
    final id = (uri.queryParameters['id'] ?? '').trim();
    final code = (uri.queryParameters['code'] ?? '')
        .replaceAll('-', '')
        .replaceAll(' ', '')
        .trim();
    if (id.isEmpty || code.length < 4) return null;
    final client = uri.queryParameters['client']?.trim();
    return TarkhPairingApproval(
      requestId: id,
      code: code,
      clientName: (client != null && client.isNotEmpty) ? client : null,
    );
  }
}
