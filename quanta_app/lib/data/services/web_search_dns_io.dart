import 'dart:io';

/// Native IO DNS lookup used by `WebSearchService` to block SSRF redirects and
/// DNS rebinding to loopback, private RFC1918, link-local, CGNAT, or ULA IPs.
const bool dnsLookupSupported = true;

Future<List<String>?> lookupHostIps(String host, Duration timeout) async {
  try {
    final addresses = await InternetAddress.lookup(host).timeout(timeout);
    return [for (final addr in addresses) addr.address];
  } catch (_) {
    return null;
  }
}
