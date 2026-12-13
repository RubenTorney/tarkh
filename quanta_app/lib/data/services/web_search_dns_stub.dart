/// Web fallback stub where raw OS DNS lookup is unavailable; lexical/IP-literal
/// SSRF checks in `WebSearchService.isSafePublicHttpUri` still apply.
const bool dnsLookupSupported = false;

Future<List<String>?> lookupHostIps(String host, Duration timeout) async =>
    null;
