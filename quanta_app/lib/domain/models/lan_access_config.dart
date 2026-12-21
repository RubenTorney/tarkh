/// Pure-Dart validation and matching utilities for opt-in Wi-Fi / LAN API access.
/// Mirrors `LanAccessPolicy.kt` so Flutter UI validates ports and IP allowlists
/// immediately before calling the native Android bridge.
class LanAccessPolicy {
  const LanAccessPolicy._();

  static const int minPort = 1024;
  static const int maxPort = 65535;
  static const int defaultPort = 8080;
  static const String lanTokenIdPrefix = 'lan-';
  static const String defaultLanTokenLabel = 'Wi-Fi / LAN API';

  static bool isValidPort(int? port) =>
      port != null && port >= minPort && port <= maxPort;

  static int? parsePort(String raw) {
    final trimmed = raw.trim();
    if (trimmed.isEmpty) return null;
    final parsed = int.tryParse(trimmed);
    return isValidPort(parsed) ? parsed : null;
  }

  static int? parseIpv4String(String text) {
    final parts = text.split('.');
    if (parts.length != 4) return null;
    var acc = 0;
    for (final p in parts) {
      if (p.isEmpty || p.length > 3) return null;
      if (p.length > 1 && p.startsWith('0')) return null;
      final v = int.tryParse(p);
      if (v == null || v < 0 || v > 255) return null;
      acc = ((acc << 8) | v) & 0xFFFFFFFF;
    }
    return acc;
  }

  static String formatIpv4Int(int ip) =>
      '${(ip >> 24) & 0xFF}.${(ip >> 16) & 0xFF}.${(ip >> 8) & 0xFF}.${ip & 0xFF}';

  /// Builds a copy-ready curl example for the active LAN OpenAI-compatible API.
  static String buildCurlExample({
    required String baseUrl,
    required String bearerToken,
    String model = 'quanta-local',
  }) {
    final cleanBase = baseUrl.replaceFirst(RegExp(r'/+$'), '');
    final token = bearerToken.trim().isNotEmpty
        ? bearerToken.trim()
        : '<YOUR_LAN_TOKEN>';
    return 'curl -s $cleanBase/chat/completions '
        '-H "Authorization: Bearer $token" '
        '-H "Content-Type: application/json" '
        '-d \'{"model":"$model","messages":[{"role":"user","content":"Hello"}]}\'';
  }
}

class LanIpRule {
  const LanIpRule({
    required this.canonical,
    required this.network,
    required this.mask,
  });

  final String canonical;
  final int network;
  final int mask;

  bool matches(int ipv4Int) =>
      ((ipv4Int & mask) & 0xFFFFFFFF) == ((network & mask) & 0xFFFFFFFF);
}

class LanIpAllowlist {
  const LanIpAllowlist({
    required this.raw,
    required this.rules,
    required this.invalidEntries,
  });

  static const allowAll = LanIpAllowlist(
    raw: '',
    rules: [],
    invalidEntries: [],
  );

  final String raw;
  final List<LanIpRule> rules;
  final List<String> invalidEntries;

  bool get isEmpty => rules.isEmpty;
  bool get isValid => invalidEntries.isEmpty;
  String get normalizedRaw => rules.map((r) => r.canonical).join(', ');

  bool allowsIpv4(String ip) {
    if (isEmpty) return true;
    final parsed = LanAccessPolicy.parseIpv4String(ip.trim());
    if (parsed == null) return false;
    return rules.any((rule) => rule.matches(parsed));
  }

  static int _maskForPrefix(int prefix) {
    if (prefix <= 0) return 0;
    if (prefix >= 32) return 0xFFFFFFFF;
    return (0xFFFFFFFF << (32 - prefix)) & 0xFFFFFFFF;
  }

  static LanIpAllowlist parse(String? rawInput) {
    final raw = (rawInput ?? '').trim();
    if (raw.isEmpty) return allowAll;
    final tokens = raw
        .split(RegExp(r'[,;\s]+'))
        .map((t) => t.trim())
        .where((t) => t.isNotEmpty)
        .toList();
    if (tokens.isEmpty) return allowAll;

    final rules = <LanIpRule>[];
    final invalid = <String>[];
    final seen = <String>{};

    for (final token in tokens) {
      final rule = _parseRule(token);
      if (rule == null) {
        invalid.add(token);
      } else if (seen.add(rule.canonical)) {
        rules.add(rule);
      }
    }

    return LanIpAllowlist(
      raw: raw,
      rules: List.unmodifiable(rules),
      invalidEntries: List.unmodifiable(invalid),
    );
  }

  static LanIpRule? _parseRule(String token) {
    if (token.contains('/')) {
      final slash = token.indexOf('/');
      if (token.indexOf('/', slash + 1) >= 0) return null;
      final ipPart = token.substring(0, slash);
      final prefixPart = token.substring(slash + 1);
      final ipInt = LanAccessPolicy.parseIpv4String(ipPart);
      if (ipInt == null) return null;
      final prefix = int.tryParse(prefixPart);
      if (prefix == null || prefix < 0 || prefix > 32) return null;
      final mask = _maskForPrefix(prefix);
      final net = (ipInt & mask) & 0xFFFFFFFF;
      return LanIpRule(
        canonical: '${LanAccessPolicy.formatIpv4Int(net)}/$prefix',
        network: net,
        mask: mask,
      );
    }

    if (token.endsWith('.*') || token.endsWith('.')) {
      final stripped = token
          .replaceFirst(RegExp(r'\*$'), '')
          .replaceFirst(RegExp(r'\.$'), '');
      if (stripped.isEmpty) return null;
      final octets = stripped.split('.');
      if (octets.isEmpty || octets.length > 3) return null;
      var net = 0;
      for (var i = 0; i < 4; i++) {
        var octetVal = 0;
        if (i < octets.length) {
          final s = octets[i];
          if (s.isEmpty || s.length > 3) return null;
          if (s.length > 1 && s.startsWith('0')) return null;
          final parsed = int.tryParse(s);
          if (parsed == null || parsed < 0 || parsed > 255) return null;
          octetVal = parsed;
        }
        net = ((net << 8) | octetVal) & 0xFFFFFFFF;
      }
      final prefix = octets.length * 8;
      final mask = _maskForPrefix(prefix);
      return LanIpRule(
        canonical: '${LanAccessPolicy.formatIpv4Int(net)}/$prefix',
        network: net,
        mask: mask,
      );
    }

    final exact = LanAccessPolicy.parseIpv4String(token);
    if (exact == null) return null;
    return LanIpRule(canonical: token, network: exact, mask: 0xFFFFFFFF);
  }
}
