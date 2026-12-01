import 'dart:async';
import 'dart:convert';

import 'package:http/http.dart' as http;

import '../../domain/models/app_language.dart';

class WebSearchResult {
  const WebSearchResult({
    required this.title,
    required this.url,
    required this.snippet,
    required this.domain,
  });

  final String title;
  final String url;
  final String snippet;
  final String domain;

  factory WebSearchResult.fromJson(Map<String, dynamic> map) {
    final url = map['url'] as String? ?? '';
    return WebSearchResult(
      title: map['title'] as String? ?? '',
      url: url,
      snippet: map['snippet'] as String? ?? '',
      domain: map['domain'] as String? ?? WebSearchService.extractDomain(url),
    );
  }

  Map<String, Object?> toJson() => {
    'title': title,
    'url': url,
    'snippet': snippet,
    'domain': domain,
  };
}

class WebSearchService {
  WebSearchService({this.client});

  final http.Client? client;

  static const _userAgent =
      'Mozilla/5.0 (Linux; Android 14; Mobile) AppleWebKit/537.36 '
      '(KHTML, like Gecko) Chrome/126.0.0.0 Mobile Safari/537.36';

  static String extractDomain(String rawUrl) {
    final uri = Uri.tryParse(rawUrl);
    if (uri == null || uri.host.isEmpty) return rawUrl;
    return uri.host.replaceFirst(RegExp(r'^www\.'), '');
  }

  static List<String> extractUrls(String text) {
    final matches = RegExp(
      r'https?://[^\s<>()\[\]"\x27]+',
      caseSensitive: false,
    ).allMatches(text);
    final urls = <String>[];
    for (final m in matches) {
      var u = m.group(0) ?? '';
      while (u.endsWith('.') || u.endsWith(',') || u.endsWith(')') || u.endsWith(';')) {
        u = u.substring(0, u.length - 1);
      }
      if (u.isNotEmpty && !urls.contains(u)) urls.add(u);
    }
    return urls;
  }

  static String decodeHtmlEntities(String input) {
    return input
        .replaceAll('&amp;', '&')
        .replaceAll('&quot;', '"')
        .replaceAll('&#39;', "'")
        .replaceAll('&apos;', "'")
        .replaceAll('&lt;', '<')
        .replaceAll('&gt;', '>')
        .replaceAll('&nbsp;', ' ')
        .replaceAllMapped(RegExp(r'&#(\d+);'), (m) {
          final code = int.tryParse(m.group(1) ?? '');
          return code != null ? String.fromCharCode(code) : m.group(0)!;
        })
        .replaceAllMapped(RegExp(r'&#x([0-9a-fA-F]+);'), (m) {
          final code = int.tryParse(m.group(1) ?? '', radix: 16);
          return code != null ? String.fromCharCode(code) : m.group(0)!;
        });
  }

  static String stripHtml(String html) {
    final noScripts = html
        .replaceAll(RegExp(r'<script[\s\S]*?</script>', caseSensitive: false), ' ')
        .replaceAll(RegExp(r'<style[\s\S]*?</style>', caseSensitive: false), ' ');
    final plain = noScripts.replaceAll(RegExp(r'<[^>]+>'), ' ');
    return decodeHtmlEntities(plain).replaceAll(RegExp(r'\s+'), ' ').trim();
  }

  static String unwrapDuckDuckGoUrl(String href) {
    var clean = decodeHtmlEntities(href).trim();
    if (clean.startsWith('//')) clean = 'https:$clean';
    final uri = Uri.tryParse(clean);
    if (uri != null && uri.queryParameters.containsKey('uddg')) {
      return uri.queryParameters['uddg']!;
    }
    return clean;
  }

  static List<WebSearchResult> parseDuckDuckGoHtml(
    String html, {
    int limit = 4,
  }) {
    final results = <WebSearchResult>[];
    final seen = <String>{};

    final blocks = html.split(RegExp(r'class="result\b'));
    for (var i = 1; i < blocks.length && results.length < limit; i++) {
      final block = blocks[i];
      final titleMatch = RegExp(
        r'class="result__a"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)</a>',
        caseSensitive: false,
      ).firstMatch(block);
      if (titleMatch == null) continue;
      final url = unwrapDuckDuckGoUrl(titleMatch.group(1) ?? '');
      if (!url.startsWith('http://') && !url.startsWith('https://')) continue;
      if (url.contains('duckduckgo.com/y.js')) continue;
      if (!seen.add(url)) continue;

      final title = stripHtml(titleMatch.group(2) ?? '');
      if (title.isEmpty) continue;

      final snippetMatch = RegExp(
        r'class="result__snippet"[^>]*>([\s\S]*?)</(?:a|div|span)>',
        caseSensitive: false,
      ).firstMatch(block);
      final snippet = snippetMatch != null
          ? stripHtml(snippetMatch.group(1) ?? '')
          : '';

      results.add(
        WebSearchResult(
          title: title,
          url: url,
          snippet: snippet,
          domain: extractDomain(url),
        ),
      );
    }
    return results;
  }

  static List<WebSearchResult> parseWikipediaSearchJson(
    String jsonBody,
    String langCode, {
    int limit = 4,
  }) {
    final decoded = jsonDecode(jsonBody);
    if (decoded is! Map<String, dynamic>) return const [];
    final query = decoded['query'];
    if (query is! Map<String, dynamic>) return const [];
    final items = query['search'];
    if (items is! List) return const [];

    final results = <WebSearchResult>[];
    for (final item in items.take(limit)) {
      if (item is! Map<String, dynamic>) continue;
      final title = (item['title'] as String? ?? '').trim();
      if (title.isEmpty) continue;
      final snippet = stripHtml(item['snippet'] as String? ?? '');
      final slug = Uri.encodeComponent(title.replaceAll(' ', '_'));
      final url = 'https://$langCode.wikipedia.org/wiki/$slug';
      results.add(
        WebSearchResult(
          title: '$title — Wikipedia',
          url: url,
          snippet: snippet,
          domain: '$langCode.wikipedia.org',
        ),
      );
    }
    return results;
  }

  Future<List<WebSearchResult>> search(
    String query, {
    AppLanguage language = AppLanguage.fr,
    int limit = 4,
    Duration timeout = const Duration(seconds: 8),
  }) async {
    final trimmed = query.trim();
    if (trimmed.isEmpty) return const [];

    final httpClient = client ?? http.Client();
    final ownsClient = client == null;
    try {
      final results = <WebSearchResult>[];

      // 1. If the user pasted a direct URL, fetch a concise page summary first.
      final directUrls = extractUrls(trimmed);
      for (final rawUrl in directUrls.take(2)) {
        final fetched = await _fetchUrlResult(httpClient, rawUrl, timeout);
        if (fetched != null) results.add(fetched);
      }

      // 2. Primary zero-API-key web search via DuckDuckGo HTML Lite.
      final searchQuery = directUrls.isEmpty
          ? trimmed
          : trimmed.replaceAll(RegExp(r'https?://\S+'), '').trim();
      if (searchQuery.isNotEmpty && results.length < limit) {
        final ddg = await _searchDuckDuckGo(
          httpClient,
          searchQuery,
          limit: limit - results.length,
          timeout: timeout,
        );
        results.addAll(ddg);
      }

      // 3. Automatic Wikipedia REST API fallback if DuckDuckGo returned nothing.
      if (results.isEmpty && searchQuery.isNotEmpty) {
        final lang = language == AppLanguage.fr ? 'fr' : 'en';
        final wiki = await _searchWikipedia(
          httpClient,
          searchQuery,
          langCode: lang,
          limit: limit,
          timeout: timeout,
        );
        results.addAll(wiki);
      }

      return results.take(limit).toList(growable: false);
    } catch (_) {
      return const [];
    } finally {
      if (ownsClient) httpClient.close();
    }
  }

  Future<WebSearchResult?> _fetchUrlResult(
    http.Client client,
    String rawUrl,
    Duration timeout,
  ) async {
    try {
      final uri = Uri.parse(rawUrl);
      final resp = await client
          .get(uri, headers: const {'User-Agent': _userAgent})
          .timeout(timeout);
      if (resp.statusCode < 200 || resp.statusCode >= 300) return null;
      final body = utf8.decode(resp.bodyBytes, allowMalformed: true);
      final titleMatch = RegExp(
        r'<title[^>]*>([\s\S]*?)</title>',
        caseSensitive: false,
      ).firstMatch(body);
      final title = titleMatch != null
          ? stripHtml(titleMatch.group(1) ?? '')
          : extractDomain(rawUrl);
      final text = stripHtml(body);
      final snippet = text.length > 520 ? '${text.substring(0, 520)}…' : text;
      return WebSearchResult(
        title: title.isEmpty ? extractDomain(rawUrl) : title,
        url: rawUrl,
        snippet: snippet,
        domain: extractDomain(rawUrl),
      );
    } catch (_) {
      return null;
    }
  }

  Future<List<WebSearchResult>> _searchDuckDuckGo(
    http.Client client,
    String query, {
    required int limit,
    required Duration timeout,
  }) async {
    try {
      final uri = Uri.https('html.duckduckgo.com', '/html/', {'q': query});
      final resp = await client
          .get(
            uri,
            headers: const {
              'User-Agent': _userAgent,
              'Accept-Language': 'fr-FR,fr;q=0.9,en;q=0.8',
            },
          )
          .timeout(timeout);
      if (resp.statusCode != 200) return const [];
      final html = utf8.decode(resp.bodyBytes, allowMalformed: true);
      return parseDuckDuckGoHtml(html, limit: limit);
    } catch (_) {
      return const [];
    }
  }

  Future<List<WebSearchResult>> _searchWikipedia(
    http.Client client,
    String query, {
    required String langCode,
    required int limit,
    required Duration timeout,
  }) async {
    try {
      final uri = Uri.https('$langCode.wikipedia.org', '/w/api.php', {
        'action': 'query',
        'list': 'search',
        'srsearch': query,
        'srlimit': '$limit',
        'format': 'json',
      });
      final resp = await client
          .get(uri, headers: const {'User-Agent': 'QuantaMobileApp/1.0'})
          .timeout(timeout);
      if (resp.statusCode != 200) return const [];
      final body = utf8.decode(resp.bodyBytes, allowMalformed: true);
      return parseWikipediaSearchJson(body, langCode, limit: limit);
    } catch (_) {
      return const [];
    }
  }

  static String formatSearchContext({
    required String userPrompt,
    required List<WebSearchResult> results,
    required AppLanguage language,
    DateTime? now,
  }) {
    if (results.isEmpty) return userPrompt;
    final date = (now ?? DateTime.now()).toIso8601String().split('T').first;
    final buf = StringBuffer();
    if (language == AppLanguage.fr) {
      buf.writeln('[Résultats de recherche Web en direct — $date]');
    } else {
      buf.writeln('[Live Web Search Results — $date]');
    }
    for (var i = 0; i < results.length; i++) {
      final r = results[i];
      final snippet = r.snippet.length > 320
          ? '${r.snippet.substring(0, 320)}…'
          : r.snippet;
      buf.writeln('[${i + 1}] ${r.title} (${r.domain})');
      if (snippet.isNotEmpty) buf.writeln('    $snippet');
      buf.writeln('    URL: ${r.url}');
    }
    buf.writeln();
    if (language == AppLanguage.fr) {
      buf.writeln(
        'Utilise ces résultats web vérifiés pour répondre précisément à la question suivante et cite les sources pertinentes entre crochets [1], [2].',
      );
      buf.writeln('Question : $userPrompt');
    } else {
      buf.writeln(
        'Use these live web search results to answer accurately and cite relevant sources using [1], [2].',
      );
      buf.writeln('Question: $userPrompt');
    }
    return buf.toString();
  }
}
