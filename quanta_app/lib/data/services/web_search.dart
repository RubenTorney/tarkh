import 'dart:async';
import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:http/http.dart' as http;

import '../../domain/models/app_language.dart';
import 'web_search_dns_stub.dart'
    if (dart.library.io) 'web_search_dns_io.dart'
    as dns_lookup;

enum SearchTopic { techNews, coding, science, general }

class WebSearchResult {
  const WebSearchResult({
    required this.title,
    required this.url,
    required this.snippet,
    required this.domain,
    this.source,
    this.fullText,
  });

  final String title;
  final String url;
  final String snippet;
  final String domain;
  final String? source;
  final String? fullText;

  bool get hasFullText => fullText != null && fullText!.trim().isNotEmpty;

  WebSearchResult copyWith({
    String? title,
    String? url,
    String? snippet,
    String? domain,
    String? source,
    String? fullText,
  }) {
    return WebSearchResult(
      title: title ?? this.title,
      url: url ?? this.url,
      snippet: snippet ?? this.snippet,
      domain: domain ?? this.domain,
      source: source ?? this.source,
      fullText: fullText ?? this.fullText,
    );
  }

  factory WebSearchResult.fromJson(Map<String, dynamic> map) {
    final url = map['url'] as String? ?? '';
    return WebSearchResult(
      title: map['title'] as String? ?? '',
      url: url,
      snippet: map['snippet'] as String? ?? '',
      domain: map['domain'] as String? ?? WebSearchService.extractDomain(url),
      source: map['source'] as String?,
      fullText: map['fullText'] as String?,
    );
  }

  Map<String, Object?> toJson() => {
    'title': title,
    'url': url,
    'snippet': snippet,
    'domain': domain,
    if (source != null && source!.isNotEmpty) 'source': source,
    if (fullText != null && fullText!.isNotEmpty) 'fullText': fullText,
  };
}

class WebSearchService {
  WebSearchService({this.client, this.dnsLookup});

  final http.Client? client;

  /// Optional DNS resolver override for unit tests. When null, production runs
  /// use `InternetAddress.lookup` while injected mock `client` instances skip
  /// live OS DNS while still enforcing all lexical/IP-literal SSRF checks.
  final Future<List<String>?> Function(String host)? dnsLookup;

  static const int defaultQuickLimit = 8;
  static const int defaultDeepLimit = 14;
  static const int maxDeepLimit = 16;
  static const int quickFullPageCount = 3;
  static const int deepFullPageCount = 5;
  static const int quickReadMaxChars = 2000;
  static const int deepReadMaxChars = 2600;
  static const int maxFetchBytes = 512 * 1024;
  static const int maxFetchRedirects = 5;
  static const Duration fullPageTimeout = Duration(seconds: 5);

  static const _userAgent =
      'Mozilla/5.0 (Linux; Android 14; Mobile) AppleWebKit/537.36 '
      '(KHTML, like Gecko) Chrome/126.0.0.0 Mobile Safari/537.36';

  static const _apiUserAgent = 'TarkhApp/2.0 (https://github.com/RubenTorney/tarkh)';

  static const _binaryExtensions = <String>{
    '.pdf',
    '.png',
    '.jpg',
    '.jpeg',
    '.gif',
    '.webp',
    '.svg',
    '.ico',
    '.mp4',
    '.mp3',
    '.wav',
    '.webm',
    '.zip',
    '.tar',
    '.gz',
    '.7z',
    '.apk',
    '.exe',
    '.dmg',
    '.gguf',
    '.tarkh',
    '.bin',
  };

  static String extractDomain(String rawUrl) {
    final uri = Uri.tryParse(rawUrl);
    if (uri == null || uri.host.isEmpty) return rawUrl;
    return uri.host.replaceFirst(RegExp(r'^www\.'), '');
  }

  static String canonicalUrl(String rawUrl) {
    final trimmed = rawUrl.trim();
    final uri = Uri.tryParse(trimmed);
    if (uri == null || uri.host.isEmpty) return trimmed.toLowerCase();
    final host = uri.host.toLowerCase().replaceFirst(RegExp(r'^www\.'), '');
    var path = uri.path;
    if (path.length > 1 && path.endsWith('/')) {
      path = path.substring(0, path.length - 1);
    }
    final keptParams = <String, String>{};
    uri.queryParameters.forEach((k, v) {
      final lk = k.toLowerCase();
      if (lk.startsWith('utm_') ||
          lk == 'fbclid' ||
          lk == 'gclid' ||
          lk == 'ref' ||
          lk == 'mc_cid' ||
          lk == 'mc_eid') {
        return;
      }
      keptParams[k] = v;
    });
    final sortedKeys = keptParams.keys.toList()..sort();
    final queryStr = sortedKeys.isEmpty
        ? ''
        : '?${sortedKeys.map((k) => '$k=${keptParams[k]}').join('&')}';
    return '$host$path$queryStr';
  }

  static List<String> extractUrls(String text) {
    final matches = RegExp(
      r'https?://[^\s<>()\[\]"\x27]+',
      caseSensitive: false,
    ).allMatches(text);
    final urls = <String>[];
    for (final m in matches) {
      var u = m.group(0) ?? '';
      while (u.endsWith('.') ||
          u.endsWith(',') ||
          u.endsWith(')') ||
          u.endsWith(';')) {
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
        .replaceAll('&mdash;', '—')
        .replaceAll('&ndash;', '–')
        .replaceAll('&hellip;', '…')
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
        .replaceAll(
          RegExp(r'<script[\s\S]*?</script>', caseSensitive: false),
          ' ',
        )
        .replaceAll(
          RegExp(r'<style[\s\S]*?</style>', caseSensitive: false),
          ' ',
        );
    final plain = noScripts.replaceAll(RegExp(r'<[^>]+>'), ' ');
    return decodeHtmlEntities(plain).replaceAll(RegExp(r'\s+'), ' ').trim();
  }

  /// Strips diacritics for accent-insensitive French/European relevance scoring.
  static String _foldAccents(String input) {
    const map = <String, String>{
      'à': 'a', 'á': 'a', 'â': 'a', 'ä': 'a', 'ã': 'a', 'å': 'a',
      'ç': 'c',
      'è': 'e', 'é': 'e', 'ê': 'e', 'ë': 'e',
      'ì': 'i', 'í': 'i', 'î': 'i', 'ï': 'i',
      'ñ': 'n',
      'ò': 'o', 'ó': 'o', 'ô': 'o', 'ö': 'o', 'õ': 'o',
      'ù': 'u', 'ú': 'u', 'û': 'u', 'ü': 'u',
      'ý': 'y', 'ÿ': 'y',
      'œ': 'oe', 'æ': 'ae',
    };
    final lower = input.toLowerCase();
    final buf = StringBuffer();
    for (var i = 0; i < lower.length; i++) {
      final ch = lower[i];
      buf.write(map[ch] ?? ch);
    }
    return buf.toString();
  }

  /// Strips conversational filler (FR + EN) from chat prompts so search engines
  /// receive crisp, entity-dense queries instead of verbose chat sentences.
  static String cleanSearchQuery(String raw) {
    var q = raw.replaceAll(RegExp(r'\s+'), ' ').trim();
    if (q.isEmpty) return '';
    if (extractUrls(q).isNotEmpty) return q;

    final leadPatterns = <RegExp>[
      RegExp(
        r'^(?:bonjour|salut|coucou|hey|hi|hello)[\s,!.:;-]+',
        caseSensitive: false,
      ),
      RegExp(
        r'^(?:est[- ]ce que tu peux|est[- ]ce que vous pouvez|peux[- ]tu|pourrais[- ]tu|pouvez[- ]vous|j[’\x27]aimerais savoir|je voudrais savoir|je veux savoir|dis[- ]moi|donne[- ]moi|explique[- ]moi|trouve[- ]moi|cherche[- ]moi|fais[- ]moi|fais)\s+(?:(?:une\s+)?(?:recherche(?:\s+web|\s+approfondie)?|deep\s*research|synth[eè]se|analyse(?:\s+compl[eè]te)?|point)\s+(?:sur|de|du|des|d[’\x27])|me\s+dire|me\s+donner|me\s+trouver|m[’\x27]expliquer|savoir)?\s*',
        caseSensitive: false,
      ),
      RegExp(
        r'^(?:can you|could you|would you|please|pls|tell me|give me|find me|explain to me|search for|look up|do a deep research on|research)\s+(?:about|on|for|what is|what are)?\s*',
        caseSensitive: false,
      ),
    ];
    for (var pass = 0; pass < 2; pass++) {
      for (final re in leadPatterns) {
        final next = q.replaceFirst(re, '').trim();
        if (next.length >= 4) q = next;
      }
    }

    final tailRe = RegExp(
      r'[\s,;-]+(?:s[’\x27]il te pla[iî]t|s[’\x27]il vous pla[iî]t|stp|svp|merci(?:\s+d[’\x27]avance)?|please|thanks|thank you)[?!.\s]*$',
      caseSensitive: false,
    );
    final noTail = q.replaceFirst(tailRe, '').trim();
    if (noTail.length >= 4) q = noTail;
    q = q.replaceFirst(RegExp(r'^[?:;,.\-–—\s]+'), '').trim();
    return q.length >= 3 ? q : raw.trim();
  }

  /// Extracts weighted, accent-folded content terms from a search query.
  /// Proper nouns, acronyms, numbers, and rare long tokens receive 2.0 weight.
  static Map<String, double> _extractWeightedQueryTerms(String query) {
    final terms = <String, double>{};
    if (query.trim().isEmpty) return terms;
    final rawTokens = RegExp(
      r"[\p{L}\p{N}\-_.+]{2,}",
      unicode: true,
    ).allMatches(query);
    var idx = 0;
    for (final m in rawTokens) {
      final raw = m.group(0)!;
      final folded = _foldAccents(raw).replaceAll(RegExp(r'^[-_.+]+|[-_.+]+$'), '');
      idx++;
      if (folded.isEmpty) continue;
      final hasDigit = RegExp(r'\d').hasMatch(folded);
      final isAcronym = raw.length >= 2 && raw.length <= 6 && raw == raw.toUpperCase() && RegExp(r'[A-Z]').hasMatch(raw);
      if (folded.length < 3 && !hasDigit && !isAcronym) continue;
      if (_stopWords.contains(folded)) continue;

      final isProperNoun = idx > 1 && raw[0] == raw[0].toUpperCase() && raw[0] != raw[0].toLowerCase();
      final weight = (hasDigit || isAcronym || isProperNoun || folded.length >= 8)
          ? 2.0
          : 1.0;
      final prev = terms[folded];
      if (prev == null || weight > prev) {
        terms[folded] = weight;
      }
    }
    return terms;
  }

  static const _lowSignalDomains = <String>{
    'pinterest.com',
    'pinterest.fr',
    'quora.com',
    'fr.quora.com',
    'facebook.com',
    'm.facebook.com',
    'instagram.com',
    'tiktok.com',
  };

  /// Scores a candidate result against the query's weighted content terms and
  /// returns `(score, matchedUniqueTerms)`.
  static ({double score, int matchedTerms}) scoreResultRelevance(
    WebSearchResult item,
    String query, {
    int crossEngineHits = 1,
  }) {
    final terms = _extractWeightedQueryTerms(query);
    final titleFold = _foldAccents(item.title);
    final snippetFold = _foldAccents(item.snippet);
    final urlFold = _foldAccents('${item.domain} ${item.url}');
    final cleanQFold = _foldAccents(cleanSearchQuery(query));

    var score = 0.0;
    var matched = 0;
    var totalWeight = 0.0;
    var matchedWeight = 0.0;

    for (final entry in terms.entries) {
      final t = entry.key;
      final w = entry.value;
      totalWeight += w;
      final inTitle = titleFold.contains(t);
      final inUrl = urlFold.contains(t);
      final inSnip = snippetFold.contains(t);
      if (inTitle || inUrl || inSnip) {
        matched++;
        matchedWeight += w;
        if (inTitle) score += 3.0 * w;
        if (inUrl) score += 1.5 * w;
        if (inSnip) score += 1.0 * w;
      }
    }

    // Coverage bonus: strongly reward pages matching a high share of query entities.
    if (totalWeight > 0) {
      score += 4.0 * (matchedWeight / totalWeight);
    }

    // Exact phrase match bonus in title or snippet.
    if (cleanQFold.length >= 6 &&
        (titleFold.contains(cleanQFold) || snippetFold.contains(cleanQFold))) {
      score += 3.5;
    }

    // Cross-engine / multi-query corroboration bonus.
    if (crossEngineHits > 1) {
      score += 1.6 * (crossEngineHits - 1);
    }

    // Mild provider prior (primary web search > encyclopedia > specialized).
    final src = (item.source ?? '').toLowerCase();
    if (src == 'direct') {
      score += 6.0;
    } else if (src == 'duckduckgo' || src.startsWith('searxng')) {
      score += 0.9;
    } else if (src == 'wikipedia') {
      score += 0.6;
    } else if (src.isNotEmpty) {
      score += 0.3;
    }

    // Down-rank social/SEO noise unless the user explicitly mentioned that site.
    final dom = item.domain.toLowerCase();
    if (_lowSignalDomains.any((d) => dom == d || dom.endsWith('.$d')) &&
        !cleanQFold.contains(dom.split('.').first)) {
      score -= 3.0;
    }

    return (score: score, matchedTerms: matched);
  }

  /// Selects the most query-relevant paragraphs from [text] (preserving the
  /// opening lead + top matching paragraphs in reading order) up to [maxChars].
  static String selectRelevantExcerpts(
    String text, {
    required String query,
    required int maxChars,
  }) {
    if (text.length <= maxChars) return text;
    final terms = _extractWeightedQueryTerms(query);
    if (terms.isEmpty) {
      final cut = text.substring(0, maxChars);
      final lastBreak = math.max(cut.lastIndexOf('\n'), cut.lastIndexOf(' '));
      final trimmed =
          lastBreak > (maxChars * 0.75).round() ? cut.substring(0, lastBreak) : cut;
      return '${trimmed.trimRight()}…';
    }

    final cookieNoiseRe = RegExp(
      r'\b(accept all cookies|accepter les cookies|cookie policy|politique de confidentialit[eé]|privacy policy|subscribe to our newsletter|sign in to continue|log in|create an account|all rights reserved|tous droits r[eé]serv[eé]s)\b',
      caseSensitive: false,
    );

    final rawParas = text
        .split('\n')
        .map((p) => p.trim())
        .where((p) => p.length >= 25 && !cookieNoiseRe.hasMatch(p))
        .toList();
    if (rawParas.length <= 2) {
      final cut = text.substring(0, maxChars);
      final lastBreak = math.max(cut.lastIndexOf('\n'), cut.lastIndexOf(' '));
      final trimmed =
          lastBreak > (maxChars * 0.75).round() ? cut.substring(0, lastBreak) : cut;
      return '${trimmed.trimRight()}…';
    }

    final scored = <({int idx, double score, String para})>[];
    for (var i = 0; i < rawParas.length; i++) {
      final p = rawParas[i];
      final fold = _foldAccents(p);
      var s = i == 0 ? 1.2 : 0.0; // mild lead-paragraph continuity bias
      for (final e in terms.entries) {
        if (fold.contains(e.key)) {
          s += e.value * 2.0;
        }
      }
      // Prefer dense informative paragraphs over giant walls or tiny stubs.
      if (p.length >= 80 && p.length <= 700) s += 0.4;
      scored.add((idx: i, score: s, para: p));
    }

    scored.sort((a, b) {
      final cmp = b.score.compareTo(a.score);
      return cmp != 0 ? cmp : a.idx.compareTo(b.idx);
    });

    final chosen = <({int idx, String para})>[];
    var used = 0;
    for (final item in scored) {
      final addLen = item.para.length + (chosen.isEmpty ? 0 : 6);
      if (used + addLen <= maxChars) {
        chosen.add((idx: item.idx, para: item.para));
        used += addLen;
      } else if (chosen.isEmpty) {
        chosen.add((
          idx: item.idx,
          para: '${item.para.substring(0, math.max(1, maxChars - 1)).trimRight()}…',
        ));
        break;
      }
    }
    chosen.sort((a, b) => a.idx.compareTo(b.idx));

    final buf = StringBuffer();
    var prevIdx = -1;
    for (final c in chosen) {
      if (buf.isNotEmpty) {
        buf.write(c.idx == prevIdx + 1 ? '\n' : '\n[…]\n');
      }
      buf.write(c.para);
      prevIdx = c.idx;
    }
    return buf.toString();
  }

  /// Full-Page Readability Extraction ("Deep Reader").
  /// Strips chrome (`<nav>`, `<header>`, `<footer>`, `<aside>`, `<script>`,
  /// `<style>`, `<noscript>`, `<svg>`, `<form>`, `<iframe>`), prefers
  /// `<article>` / `<main>` blocks, preserves paragraph structure, and when
  /// [query] is supplied extracts the highest-relevance passages within
  /// [maxChars] (typically 1,800–2,800 chars).
  static String extractReadableText(
    String html, {
    int maxChars = deepReadMaxChars,
    String query = '',
  }) {
    if (html.trim().isEmpty || maxChars <= 0) return '';
    // Cap input size so malformed mega-pages stay fast on mobile CPUs.
    final bounded = html.length > 512000 ? html.substring(0, 512000) : html;
    var cleaned = bounded
        .replaceAll(RegExp(r'<!--[\s\S]*?-->'), ' ')
        .replaceAll(
          RegExp(r'<script\b[^>]*>[\s\S]*?</script>', caseSensitive: false),
          ' ',
        )
        .replaceAll(
          RegExp(r'<style\b[^>]*>[\s\S]*?</style>', caseSensitive: false),
          ' ',
        )
        .replaceAll(
          RegExp(r'<noscript\b[^>]*>[\s\S]*?</noscript>', caseSensitive: false),
          ' ',
        )
        .replaceAll(
          RegExp(r'<svg\b[^>]*>[\s\S]*?</svg>', caseSensitive: false),
          ' ',
        )
        .replaceAll(
          RegExp(r'<template\b[^>]*>[\s\S]*?</template>', caseSensitive: false),
          ' ',
        )
        .replaceAll(
          RegExp(r'<iframe\b[^>]*>[\s\S]*?</iframe>', caseSensitive: false),
          ' ',
        )
        .replaceAll(
          RegExp(r'<nav\b[^>]*>[\s\S]*?</nav>', caseSensitive: false),
          ' ',
        )
        .replaceAll(
          RegExp(r'<header\b[^>]*>[\s\S]*?</header>', caseSensitive: false),
          ' ',
        )
        .replaceAll(
          RegExp(r'<footer\b[^>]*>[\s\S]*?</footer>', caseSensitive: false),
          ' ',
        )
        .replaceAll(
          RegExp(r'<aside\b[^>]*>[\s\S]*?</aside>', caseSensitive: false),
          ' ',
        )
        .replaceAll(
          RegExp(r'<form\b[^>]*>[\s\S]*?</form>', caseSensitive: false),
          ' ',
        );

    String extractTagInner(String src, String tag) {
      final matches = RegExp(
        '<$tag\\b[^>]*>([\\s\\S]*?)</$tag>',
        caseSensitive: false,
      ).allMatches(src);
      final buf = StringBuffer();
      for (final m in matches) {
        final chunk = m.group(1)?.trim() ?? '';
        if (chunk.isNotEmpty) {
          if (buf.isNotEmpty) buf.write('\n\n');
          buf.write(chunk);
        }
      }
      return buf.toString();
    }

    String htmlToCleanParagraphs(String fragment) {
      final withBreaks = fragment
          .replaceAll(RegExp(r'<br\s*/?>', caseSensitive: false), '\n')
          .replaceAll(
            RegExp(
              r'</(?:p|div|section|article|main|h[1-6]|li|tr|blockquote|pre|dt|dd)>',
              caseSensitive: false,
            ),
            '\n',
          )
          .replaceAll(RegExp(r'<li\b[^>]*>', caseSensitive: false), '• ')
          .replaceAll(RegExp(r'<[^>]+>'), ' ');
      final decoded = decodeHtmlEntities(withBreaks);
      final lines = <String>[];
      for (final rawLine in decoded.split(RegExp(r'\r?\n'))) {
        final compact = rawLine.replaceAll(RegExp(r'[ \t\f\v]+'), ' ').trim();
        if (compact.isEmpty) continue;
        lines.add(compact);
      }
      return lines.join('\n');
    }

    // Prefer <article>, then <main>, then <body>, then full cleaned HTML.
    String chosen = '';
    for (final tag in const ['article', 'main']) {
      final inner = extractTagInner(cleaned, tag);
      if (inner.isNotEmpty) {
        final candidate = htmlToCleanParagraphs(inner);
        if (candidate.length >= 140) {
          chosen = candidate;
          break;
        }
      }
    }
    if (chosen.isEmpty) {
      final body = extractTagInner(cleaned, 'body');
      chosen = htmlToCleanParagraphs(body.isNotEmpty ? body : cleaned);
    }

    if (chosen.length <= maxChars) return chosen;
    if (query.trim().isNotEmpty) {
      return selectRelevantExcerpts(chosen, query: query, maxChars: maxChars);
    }
    final cut = chosen.substring(0, maxChars);
    final lastBreak = math.max(cut.lastIndexOf('\n'), cut.lastIndexOf(' '));
    final trimmed =
        lastBreak > (maxChars * 0.75).round() ? cut.substring(0, lastBreak) : cut;
    return '${trimmed.trimRight()}…';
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

  /// Classifies the query into relevant specialized zero-key API domains.
  static Set<SearchTopic> detectTopics(String query) {
    final lower = query.toLowerCase();
    final topics = <SearchTopic>{};

    final codingRe = RegExp(
      r'\b(code|coding|error|exception|stacktrace|bug|fix|crash|null|undefined|async|await|'
      r'flutter|dart|kotlin|swift|rust|python|typescript|javascript|node|react|vue|go|golang|'
      r'c\+\+|cpp|cmake|gradle|docker|kubernetes|git|github|sql|postgres|sqlite|regex|api|sdk|'
      r'library|package|framework|repo|repository|compiler|segfault|oom|http|json|yaml|'
      r'stackoverflow|fonction|erreur|librairie|paquet|d[eé]p[oô]t)\b',
      caseSensitive: false,
    );
    if (codingRe.hasMatch(lower)) topics.add(SearchTopic.coding);

    final scienceRe = RegExp(
      r'\b(paper|arxiv|preprint|study|research|theorem|proof|quantization|transformer|'
      r'attention|diffusion|neural|gradient|llm|moe|speculative|drafter|kv[- ]?cache|'
      r'distillation|rlhf|benchmark|ablation|dataset|algorithm|physics|quantum|biology|'
      r'chemistry|clinical|medical|math|matrix|equation|article scientifique|recherche|'
      r'publication|[eé]tude)\b',
      caseSensitive: false,
    );
    if (scienceRe.hasMatch(lower)) topics.add(SearchTopic.science);

    final techNewsRe = RegExp(
      r'\b(ai|ia|llm|gpt|claude|gemini|qwen|llama|mistral|deepseek|minicpm|open[- ]?source|'
      r'release|version|launch|announcement|startup|news|actualit[eé]|tech|hardware|gpu|'
      r'npu|cpu|soc|snapdragon|apple|nvidia|amd|intel|arm64|vulkan|metal|linux|android|ios|'
      r'security|cve|vulnerability|hacker news|hn|202[4-9])\b',
      caseSensitive: false,
    );
    if (techNewsRe.hasMatch(lower)) topics.add(SearchTopic.techNews);

    if (topics.isEmpty) topics.add(SearchTopic.general);
    return topics;
  }

  static List<WebSearchResult> parseDuckDuckGoHtml(
    String html, {
    int limit = 10,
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
      if (!seen.add(canonicalUrl(url))) continue;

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
          source: 'duckduckgo',
        ),
      );
    }
    return results;
  }

  static List<WebSearchResult> parseSearxngJson(
    String jsonBody, {
    int limit = 10,
  }) {
    final decoded = jsonDecode(jsonBody);
    if (decoded is! Map<String, dynamic>) return const [];
    final items = decoded['results'];
    if (items is! List) return const [];

    final results = <WebSearchResult>[];
    final seen = <String>{};
    for (final raw in items) {
      if (results.length >= limit) break;
      if (raw is! Map<String, dynamic>) continue;
      final url = (raw['url'] as String? ?? '').trim();
      if (!url.startsWith('http://') && !url.startsWith('https://')) continue;
      if (!seen.add(canonicalUrl(url))) continue;
      final title = stripHtml((raw['title'] as String? ?? '').trim());
      if (title.isEmpty) continue;
      final content = stripHtml(
        (raw['content'] as String? ?? raw['snippet'] as String? ?? '').trim(),
      );
      final engine = (raw['engine'] as String? ?? '').trim();
      results.add(
        WebSearchResult(
          title: title,
          url: url,
          snippet: content,
          domain: extractDomain(url),
          source: engine.isNotEmpty ? 'searxng:$engine' : 'searxng',
        ),
      );
    }
    return results;
  }

  static List<WebSearchResult> parseWikipediaSearchJson(
    String jsonBody,
    String langCode, {
    int limit = 6,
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
          source: 'wikipedia',
        ),
      );
    }
    return results;
  }

  static List<WebSearchResult> parseHackerNewsJson(
    String jsonBody, {
    int limit = 6,
  }) {
    final decoded = jsonDecode(jsonBody);
    if (decoded is! Map<String, dynamic>) return const [];
    final hits = decoded['hits'];
    if (hits is! List) return const [];

    final results = <WebSearchResult>[];
    final seen = <String>{};
    for (final raw in hits) {
      if (results.length >= limit) break;
      if (raw is! Map<String, dynamic>) continue;
      final title = stripHtml((raw['title'] as String? ?? '').trim());
      if (title.isEmpty) continue;
      final objectId = (raw['objectID'] ?? '').toString().trim();
      var url = (raw['url'] as String? ?? '').trim();
      if (url.isEmpty && objectId.isNotEmpty) {
        url = 'https://news.ycombinator.com/item?id=$objectId';
      }
      if (!url.startsWith('http://') && !url.startsWith('https://')) continue;
      if (!seen.add(canonicalUrl(url))) continue;
      final points = (raw['points'] as num?)?.toInt();
      final comments = (raw['num_comments'] as num?)?.toInt();
      final storyText = stripHtml(raw['story_text'] as String? ?? '');
      final metaParts = <String>[
        'Hacker News',
        if (points != null) '$points pts',
        if (comments != null) '$comments comments',
      ];
      final snippet = storyText.isNotEmpty
          ? '${metaParts.join(' · ')} — ${storyText.length > 260 ? '${storyText.substring(0, 260)}…' : storyText}'
          : metaParts.join(' · ');
      results.add(
        WebSearchResult(
          title: title,
          url: url,
          snippet: snippet,
          domain: extractDomain(url),
          source: 'hn',
        ),
      );
    }
    return results;
  }

  static List<WebSearchResult> parseGitHubSearchJson(
    String jsonBody, {
    int limit = 5,
  }) {
    final decoded = jsonDecode(jsonBody);
    if (decoded is! Map<String, dynamic>) return const [];
    final items = decoded['items'];
    if (items is! List) return const [];

    final results = <WebSearchResult>[];
    final seen = <String>{};
    for (final raw in items) {
      if (results.length >= limit) break;
      if (raw is! Map<String, dynamic>) continue;
      final url = (raw['html_url'] as String? ?? '').trim();
      if (!url.startsWith('http://') && !url.startsWith('https://')) continue;
      if (!seen.add(canonicalUrl(url))) continue;
      final fullName = (raw['full_name'] as String? ?? raw['name'] as String? ?? '')
          .trim();
      if (fullName.isEmpty) continue;
      final desc = stripHtml((raw['description'] as String? ?? '').trim());
      final stars = (raw['stargazers_count'] as num?)?.toInt();
      final lang = (raw['language'] as String? ?? '').trim();
      final meta = <String>[
        if (lang.isNotEmpty) lang,
        if (stars != null) '★ $stars',
      ].join(' · ');
      final snippet = [
        if (meta.isNotEmpty) meta,
        if (desc.isNotEmpty) desc,
      ].join(' — ');
      results.add(
        WebSearchResult(
          title: '$fullName — GitHub',
          url: url,
          snippet: snippet,
          domain: extractDomain(url),
          source: 'github',
        ),
      );
    }
    return results;
  }

  static List<WebSearchResult> parseStackExchangeJson(
    String jsonBody, {
    int limit = 5,
  }) {
    final decoded = jsonDecode(jsonBody);
    if (decoded is! Map<String, dynamic>) return const [];
    final items = decoded['items'];
    if (items is! List) return const [];

    final results = <WebSearchResult>[];
    final seen = <String>{};
    for (final raw in items) {
      if (results.length >= limit) break;
      if (raw is! Map<String, dynamic>) continue;
      final url = (raw['link'] as String? ?? '').trim();
      if (!url.startsWith('http://') && !url.startsWith('https://')) continue;
      if (!seen.add(canonicalUrl(url))) continue;
      final title = decodeHtmlEntities((raw['title'] as String? ?? '').trim());
      if (title.isEmpty) continue;
      final score = (raw['score'] as num?)?.toInt();
      final answers = (raw['answer_count'] as num?)?.toInt();
      final answered = raw['is_answered'] == true;
      final tags = (raw['tags'] as List?)
          ?.whereType<String>()
          .take(4)
          .join(', ');
      final meta = <String>[
        if (score != null) 'score $score',
        if (answers != null) '$answers answers',
        if (answered) 'answered',
        if (tags != null && tags.isNotEmpty) '[$tags]',
      ].join(' · ');
      results.add(
        WebSearchResult(
          title: '$title — Stack Overflow',
          url: url,
          snippet: meta,
          domain: extractDomain(url),
          source: 'stackexchange',
        ),
      );
    }
    return results;
  }

  static List<WebSearchResult> parseArxivAtomXml(
    String xmlBody, {
    int limit = 5,
  }) {
    final entries = RegExp(
      r'<entry\b[^>]*>([\s\S]*?)</entry>',
      caseSensitive: false,
    ).allMatches(xmlBody);
    final results = <WebSearchResult>[];
    final seen = <String>{};

    String? tagValue(String block, String tag) {
      final m = RegExp(
        '<$tag\\b[^>]*>([\\s\\S]*?)</$tag>',
        caseSensitive: false,
      ).firstMatch(block);
      if (m == null) return null;
      return decodeHtmlEntities(m.group(1) ?? '')
          .replaceAll(RegExp(r'\s+'), ' ')
          .trim();
    }

    for (final match in entries) {
      if (results.length >= limit) break;
      final block = match.group(1) ?? '';
      final title = tagValue(block, 'title') ?? '';
      if (title.isEmpty) continue;
      var url = tagValue(block, 'id') ?? '';
      if (url.isEmpty) {
        final linkMatch = RegExp(
          r'<link[^>]+href="([^"]+)"',
          caseSensitive: false,
        ).firstMatch(block);
        url = linkMatch?.group(1)?.trim() ?? '';
      }
      if (url.startsWith('http://arxiv.org/')) {
        url = url.replaceFirst('http://', 'https://');
      }
      if (!url.startsWith('http://') && !url.startsWith('https://')) continue;
      if (!seen.add(canonicalUrl(url))) continue;

      final summary = tagValue(block, 'summary') ?? '';
      final published = (tagValue(block, 'published') ?? '').split('T').first;
      final snippetBody = summary.length > 340
          ? '${summary.substring(0, 340)}…'
          : summary;
      final snippet = published.isNotEmpty
          ? 'arXiv ($published) — $snippetBody'
          : 'arXiv — $snippetBody';

      results.add(
        WebSearchResult(
          title: '$title — arXiv',
          url: url,
          snippet: snippet,
          domain: extractDomain(url),
          source: 'arxiv',
          fullText: summary.length >= 200
              ? (published.isNotEmpty
                    ? 'arXiv ($published)\n$summary'
                    : summary)
              : null,
        ),
      );
    }
    return results;
  }

  /// Interleaves, deduplicates, and (when [relevanceQuery] is provided)
  /// relevance-reranks & filters off-topic results across providers while
  /// preserving domain diversity (`<= 2` results per host).
  static List<WebSearchResult> mergeAndDeduplicate(
    List<List<WebSearchResult>> buckets, {
    required int limit,
    String relevanceQuery = '',
  }) {
    if (limit <= 0 || buckets.isEmpty) return const [];
    final candidates = <WebSearchResult>[];
    final seenUrls = <String, int>{};
    final hitCounts = <String, int>{};
    final seenTitleDomains = <String>{};

    bool tryAdd(WebSearchResult item) {
      final canon = canonicalUrl(item.url);
      final titleKey =
          '${item.domain.toLowerCase()}|${item.title.toLowerCase().replaceAll(RegExp(r'\s+'), ' ').trim()}';
      final existingIdx = seenUrls[canon];
      if (existingIdx != null) {
        hitCounts[canon] = (hitCounts[canon] ?? 1) + 1;
        // Upgrade existing entry if the new duplicate has richer text.
        if (item.hasFullText && !candidates[existingIdx].hasFullText) {
          candidates[existingIdx] =
              candidates[existingIdx].copyWith(fullText: item.fullText);
        } else if (item.snippet.length > candidates[existingIdx].snippet.length) {
          candidates[existingIdx] =
              candidates[existingIdx].copyWith(snippet: item.snippet);
        }
        return false;
      }
      if (seenTitleDomains.contains(titleKey)) return false;
      seenUrls[canon] = candidates.length;
      hitCounts[canon] = 1;
      seenTitleDomains.add(titleKey);
      candidates.add(item);
      return true;
    }

    // Gather round-robin across buckets so primary web engines lead ties.
    final cursors = List<int>.filled(buckets.length, 0);
    var progressed = true;
    final gatherCap = relevanceQuery.trim().isEmpty ? limit : math.max(limit * 3, 32);
    while (candidates.length < gatherCap && progressed) {
      progressed = false;
      for (var b = 0; b < buckets.length && candidates.length < gatherCap; b++) {
        final list = buckets[b];
        final quota = b == 0 ? 2 : 1;
        var addedThisRound = 0;
        while (cursors[b] < list.length &&
            addedThisRound < quota &&
            candidates.length < gatherCap) {
          final item = list[cursors[b]++];
          progressed = true;
          if (tryAdd(item)) {
            addedThisRound++;
          }
        }
      }
    }

    if (relevanceQuery.trim().isEmpty ||
        _extractWeightedQueryTerms(relevanceQuery).isEmpty) {
      return candidates.take(limit).toList(growable: false);
    }

    final scored = <({WebSearchResult item, double score, int matched, int order})>[];
    for (var i = 0; i < candidates.length; i++) {
      final item = candidates[i];
      final canon = canonicalUrl(item.url);
      final s = scoreResultRelevance(
        item,
        relevanceQuery,
        crossEngineHits: hitCounts[canon] ?? 1,
      );
      scored.add((item: item, score: s.score, matched: s.matchedTerms, order: i));
    }

    // Drop zero-overlap off-topic items when we already have enough relevant
    // candidates (preserves cross-lingual / synthetic mock results safely).
    final relevantOnly = scored
        .where((e) => e.matched > 0 || e.item.source == 'direct')
        .toList();
    final minToDropZero = math.min(limit, 3);
    final pool = relevantOnly.length >= minToDropZero ? relevantOnly : scored;

    pool.sort((a, b) {
      final cmp = b.score.compareTo(a.score);
      return cmp != 0 ? cmp : a.order.compareTo(b.order);
    });

    // Enforce domain diversity (max 2 results per host unless needed to fill).
    final selected = <WebSearchResult>[];
    final deferred = <WebSearchResult>[];
    final domainCounts = <String, int>{};
    for (final entry in pool) {
      final dom = entry.item.domain.toLowerCase();
      final cnt = domainCounts[dom] ?? 0;
      if (cnt < 2) {
        domainCounts[dom] = cnt + 1;
        selected.add(entry.item);
        if (selected.length >= limit) break;
      } else {
        deferred.add(entry.item);
      }
    }
    for (final item in deferred) {
      if (selected.length >= limit) break;
      selected.add(item);
    }
    return selected;
  }

  /// Derives 2–3 complementary search sub-queries deterministically without
  /// requiring an LLM round-trip (used directly or as fast fallback).
  static List<String> deriveFallbackSubQueries(
    String query, {
    AppLanguage language = AppLanguage.en,
  }) {
    final cleaned = cleanSearchQuery(query);
    if (cleaned.isEmpty) return const [];
    final out = <String>[cleaned];
    final seen = <String>{cleaned.toLowerCase()};

    final keywords = <String>[];
    final seenKw = <String>{};
    for (final m in RegExp(r"[\p{L}\p{N}\-_.+]{2,}", unicode: true).allMatches(cleaned)) {
      final token = m.group(0)!;
      final folded = _foldAccents(token);
      final hasDigit = RegExp(r'\d').hasMatch(folded);
      if (folded.length < 3 && !hasDigit) continue;
      if (_stopWords.contains(folded) || !seenKw.add(folded)) continue;
      keywords.add(token);
      if (keywords.length >= 6) break;
    }

    if (keywords.length >= 2) {
      final concise = keywords.join(' ');
      if (seen.add(concise.toLowerCase())) {
        out.add(concise);
      }
    }

    final topics = detectTopics(cleaned);
    final anchor = keywords.isNotEmpty
        ? keywords.take(4).join(' ')
        : cleaned;
    final angleSuffix = topics.contains(SearchTopic.science)
        ? 'paper benchmark architecture'
        : topics.contains(SearchTopic.coding)
        ? 'documentation example github'
        : topics.contains(SearchTopic.techNews)
        ? (language == AppLanguage.fr ? 'fiche technique comparatif 2026' : 'specifications benchmark comparison')
        : (language == AppLanguage.fr ? 'chiffres officiels explication' : 'facts official details');
    final focused = '$anchor $angleSuffix'.trim();
    if (seen.add(focused.toLowerCase())) {
      out.add(focused);
    }

    return out.take(3).toList(growable: false);
  }

  /// Parses a JSON array of 2–3 sub-queries from a local model response,
  /// safely falling back to [deriveFallbackSubQueries] on invalid output.
  static List<String> parsePlannedSubQueries(
    String rawModelOutput,
    String originalQuery, {
    AppLanguage language = AppLanguage.en,
  }) {
    final cleaned = rawModelOutput
        .replaceAll(RegExp(r'<think>[\s\S]*?</think>', caseSensitive: false), '')
        .replaceAll(RegExp(r'```(?:json)?', caseSensitive: false), '')
        .replaceAll('```', '')
        .trim();

    final parsed = <String>[];
    final seen = <String>{};
    void addCandidate(String s) {
      final t = s.replaceAll(RegExp(r'\s+'), ' ').trim();
      if (t.length < 3 || t.length > 140) return;
      if (seen.add(t.toLowerCase())) parsed.add(t);
    }

    final start = cleaned.indexOf('[');
    final end = cleaned.lastIndexOf(']');
    if (start != -1 && end > start) {
      try {
        final decoded = jsonDecode(cleaned.substring(start, end + 1));
        if (decoded is List) {
          for (final item in decoded) {
            if (item is String) addCandidate(item);
          }
        }
      } catch (_) {}
    }

    if (parsed.isEmpty) {
      return deriveFallbackSubQueries(originalQuery, language: language);
    }
    // Always ensure original query or at least 2 complementary queries exist.
    if (parsed.length < 2) {
      for (final fb in deriveFallbackSubQueries(originalQuery, language: language)) {
        addCandidate(fb);
        if (parsed.length >= 3) break;
      }
    }
    return parsed.take(3).toList(growable: false);
  }

  /// Builds a concise 2nd-round follow-up query when round 1 found < 8 sources.
  static String buildFollowUpQuery(
    String originalQuery,
    List<WebSearchResult> existing, {
    AppLanguage language = AppLanguage.en,
  }) {
    final cleaned = cleanSearchQuery(originalQuery);
    final keywords = <String>[];
    final seen = <String>{};
    for (final m in RegExp(r"[\p{L}\p{N}\-_]{2,}", unicode: true).allMatches(cleaned)) {
      final token = m.group(0)!;
      final folded = _foldAccents(token);
      if (folded.length < 3 && !RegExp(r'\d').hasMatch(folded)) continue;
      if (_stopWords.contains(folded) || !seen.add(folded)) continue;
      keywords.add(token);
      if (keywords.length >= 5) break;
    }
    if (keywords.isEmpty) return cleaned;
    final suffix = language == AppLanguage.fr ? 'détails sources' : 'details analysis';
    return '${keywords.join(' ')} $suffix';
  }

  /// Standard search entry point (backwards-compatible signature, upgraded from
  /// 4 to 8 federated sources + parallel Deep Reader top-3 full-page extraction).
  Future<List<WebSearchResult>> search(
    String query, {
    AppLanguage language = AppLanguage.fr,
    int limit = defaultQuickLimit,
    Duration timeout = const Duration(seconds: 8),
  }) {
    return searchFederated(
      query,
      language: language,
      limit: limit,
      timeout: timeout,
      deepResearch: false,
      fetchFullPages: true,
    );
  }

  /// Federated zero-API-key multi-source search with optional SearXNG,
  /// specialized open APIs (Wikipedia, Hacker News, GitHub, StackExchange, arXiv),
  /// and parallel Full-Page Readability Extraction ("Deep Reader").
  Future<List<WebSearchResult>> searchFederated(
    String query, {
    AppLanguage language = AppLanguage.fr,
    int? limit,
    Duration timeout = const Duration(seconds: 8),
    bool deepResearch = false,
    String searxngUrl = '',
    bool fetchFullPages = true,
    int? maxPagesToRead,
    int? maxCharsPerPage,
    void Function(String status)? onProgress,
  }) async {
    final trimmed = query.trim();
    if (trimmed.isEmpty) return const [];
    final effectiveLimit =
        limit ?? (deepResearch ? defaultDeepLimit : defaultQuickLimit);

    final httpClient = client ?? http.Client();
    final ownsClient = client == null;
    try {
      final buckets = <List<WebSearchResult>>[];

      // 1. Direct URLs pasted by the user get full readability extraction first.
      final verifyDns = dnsLookup != null || client == null;
      final directUrls = extractUrls(trimmed);
      if (directUrls.isNotEmpty) {
        final directResults = await Future.wait(
          directUrls.take(2).map(
            (u) => _fetchUrlResult(
              httpClient,
              u,
              timeout,
              maxChars: deepResearch ? deepReadMaxChars : quickReadMaxChars,
              verifyDns: verifyDns,
            ),
          ),
        );
        final validDirect = directResults.whereType<WebSearchResult>().toList();
        if (validDirect.isNotEmpty) buckets.add(validDirect);
      }

      final rawSearchQuery = directUrls.isEmpty
          ? trimmed
          : trimmed.replaceAll(RegExp(r'https?://\S+'), '').trim();
      final searchQuery = cleanSearchQuery(rawSearchQuery);

      if (searchQuery.isNotEmpty) {
        final topics = detectTopics(searchQuery);
        final lang = language.wikiLangCode;
        final normalizedSearx = _normalizeSearxngBase(searxngUrl);

        final futures = <Future<List<WebSearchResult>>>[
          _searchDuckDuckGo(
            httpClient,
            searchQuery,
            limit: 10,
            timeout: timeout,
            language: language,
          ),
        ];

        if (normalizedSearx != null) {
          futures.add(
            _searchSearxng(
              httpClient,
              normalizedSearx,
              searchQuery,
              langCode: lang,
              limit: 10,
              timeout: timeout,
            ),
          );
        }

        // Strict topic-gated specialized zero-key APIs (never pollute general
        // French/non-tech queries with unrelated GitHub, Hacker News or arXiv).
        final includeWiki =
            deepResearch || topics.contains(SearchTopic.general) || topics.contains(SearchTopic.science);
        final includeHn =
            topics.contains(SearchTopic.techNews) || topics.contains(SearchTopic.coding);
        final includeCoding = topics.contains(SearchTopic.coding);
        final includeArxiv = topics.contains(SearchTopic.science);

        if (includeWiki) {
          futures.add(
            _searchWikipedia(
              httpClient,
              searchQuery,
              langCode: lang,
              limit: deepResearch ? 5 : 3,
              timeout: timeout,
            ),
          );
          if (deepResearch && lang != 'en' && !includeCoding && !includeArxiv) {
            futures.add(
              _searchWikipedia(
                httpClient,
                searchQuery,
                langCode: 'en',
                limit: 3,
                timeout: timeout,
              ),
            );
          }
        }
        if (includeHn) {
          futures.add(
            _searchHackerNews(
              httpClient,
              searchQuery,
              limit: deepResearch ? 6 : 4,
              timeout: timeout,
            ),
          );
        }
        if (includeCoding) {
          futures.add(
            _searchGitHub(
              httpClient,
              searchQuery,
              limit: deepResearch ? 5 : 3,
              timeout: timeout,
            ),
          );
          futures.add(
            _searchStackExchange(
              httpClient,
              searchQuery,
              limit: deepResearch ? 5 : 3,
              timeout: timeout,
            ),
          );
        }
        if (includeArxiv) {
          futures.add(
            _searchArxiv(
              httpClient,
              searchQuery,
              limit: deepResearch ? 5 : 3,
              timeout: timeout,
            ),
          );
        }

        final providerLists = await Future.wait(futures);
        for (final list in providerLists) {
          if (list.isNotEmpty) buckets.add(list);
        }

        // Fallback to Wikipedia if nothing returned yet and Wikipedia wasn't already queried.
        if (buckets.isEmpty && !includeWiki) {
          final wiki = await _searchWikipedia(
            httpClient,
            searchQuery,
            langCode: lang,
            limit: effectiveLimit,
            timeout: timeout,
          );
          if (wiki.isNotEmpty) buckets.add(wiki);
        }
      }

      var merged = mergeAndDeduplicate(
        buckets,
        limit: effectiveLimit,
        relevanceQuery: searchQuery,
      );
      if (merged.isEmpty) return const [];

      if (fetchFullPages) {
        final pagesToRead =
            maxPagesToRead ??
            (deepResearch ? deepFullPageCount : quickFullPageCount);
        final charsPerPage =
            maxCharsPerPage ??
            (deepResearch ? deepReadMaxChars : quickReadMaxChars);
        onProgress?.call(
          deepResearch
              ? language.text(
                  'Deep Research · ${merged.length} sources · reading pages…',
                  'Deep Research · ${merged.length} sources · lecture pages…',
                )
              : language.text(
                  'Web search · ${merged.length} sources · reading pages…',
                  'Recherche web · ${merged.length} sources · lecture pages…',
                ),
        );
        merged = await enrichWithFullPageRead(
          merged,
          maxPages: pagesToRead,
          maxCharsPerPage: charsPerPage,
          timeout: fullPageTimeout,
          httpClient: httpClient,
          query: searchQuery,
          verifyDns: verifyDns,
        );
      }

      return merged;
    } catch (_) {
      return const [];
    } finally {
      if (ownsClient) httpClient.close();
    }
  }

  /// Fetches full pages for the top [maxPages] results in parallel with a
  /// strict [timeout] (default 5s) and attaches clean readable text via
  /// [extractReadableText].
  Future<List<WebSearchResult>> enrichWithFullPageRead(
    List<WebSearchResult> results, {
    int maxPages = quickFullPageCount,
    int maxCharsPerPage = quickReadMaxChars,
    Duration timeout = fullPageTimeout,
    http.Client? httpClient,
    String query = '',
    bool? verifyDns,
  }) async {
    if (results.isEmpty || maxPages <= 0) return results;
    final activeClient = httpClient ?? client ?? http.Client();
    final ownsClient = httpClient == null && client == null;
    final shouldVerifyDns =
        verifyDns ?? (dnsLookup != null || (httpClient == null && client == null));
    try {
      final out = List<WebSearchResult>.from(results);
      final targetIndices = <int>[];
      final candidateCap = (maxPages + 2) < out.length ? (maxPages + 2) : out.length;
      for (var i = 0; i < out.length && targetIndices.length < candidateCap; i++) {
        final r = out[i];
        if (r.hasFullText) continue;
        if (!_isReadableWebUrl(r.url)) continue;
        targetIndices.add(i);
      }
      if (targetIndices.isEmpty) return out;

      final texts = await Future.wait(
        targetIndices.map(
          (idx) => _fetchReadablePageText(
            activeClient,
            out[idx].url,
            maxChars: maxCharsPerPage,
            timeout: timeout,
            query: query,
            verifyDns: shouldVerifyDns,
          ),
        ),
      );

      var enriched = 0;
      for (var k = 0; k < targetIndices.length && enriched < maxPages; k++) {
        final extracted = texts[k];
        if (extracted != null && extracted.length >= 120) {
          final idx = targetIndices[k];
          out[idx] = out[idx].copyWith(fullText: extracted);
          enriched++;
        }
      }
      return out;
    } finally {
      if (ownsClient) activeClient.close();
    }
  }

  static bool _isPublicIpv4Octets(int a, int b, int c, int d) {
    if (a == 0) return false; // 0.0.0.0/8 ("this" network)
    if (a == 10) return false; // 10.0.0.0/8 (RFC1918)
    if (a == 100 && b >= 64 && b <= 127) return false; // 100.64.0.0/10 (CGNAT)
    if (a == 127) return false; // 127.0.0.0/8 (loopback)
    if (a == 169 && b == 254) return false; // 169.254.0.0/16 (link-local / metadata)
    if (a == 172 && b >= 16 && b <= 31) return false; // 172.16.0.0/12 (RFC1918)
    if (a == 192 && b == 168) return false; // 192.168.0.0/16 (RFC1918)
    if (a == 198 && (b == 18 || b == 19)) return false; // 198.18.0.0/15 (benchmark)
    if (a >= 224) return false; // 224.0.0.0/4 multicast + 240.0.0.0/4 reserved + broadcast
    return true;
  }

  static List<int>? _tryParseStrictIpv4(String host) {
    final parts = host.split('.');
    if (parts.length != 4) return null;
    final octets = <int>[];
    for (final p in parts) {
      if (p.isEmpty || p.length > 3) return null;
      if (p.length > 1 && p.startsWith('0')) return null; // reject octal ambiguity
      final v = int.tryParse(p);
      if (v == null || v < 0 || v > 255) return null;
      octets.add(v);
    }
    return octets;
  }

  static bool _looksLikeNumericIpv4Variant(String host) {
    final parts = host.split('.');
    if (parts.isEmpty || parts.length > 4) return false;
    return parts.every(
      (p) =>
          p.isNotEmpty &&
          (RegExp(r'^[0-9]+$').hasMatch(p) ||
              RegExp(r'^0x[0-9a-f]+$', caseSensitive: false).hasMatch(p)),
    );
  }

  /// Returns `true` iff [rawIp] is a valid globally routable public IPv4 or
  /// IPv6 address (rejecting loopback, RFC1918, link-local, CGNAT, ULA,
  /// unspecified, multicast, and IPv4-mapped private IPv6 addresses).
  static bool isPublicIpAddress(String rawIp) {
    var ip = rawIp.trim().toLowerCase();
    if (ip.isEmpty) return false;
    if (ip.startsWith('[') && ip.endsWith(']')) {
      ip = ip.substring(1, ip.length - 1);
    }
    final zoneIdx = ip.indexOf('%');
    if (zoneIdx != -1) {
      ip = ip.substring(0, zoneIdx);
    }
    if (ip.contains(':')) {
      List<int> b;
      try {
        b = Uri.parseIPv6Address(ip);
      } on FormatException {
        return false;
      }
      if (b.length != 16) return false;
      final isAllZero = b.every((x) => x == 0);
      if (isAllZero) return false; // ::
      final isLoopback =
          b.sublist(0, 15).every((x) => x == 0) && b[15] == 1;
      if (isLoopback) return false; // ::1
      if ((b[0] & 0xfe) == 0xfc) return false; // fc00::/7 (ULA)
      if (b[0] == 0xfe && (b[1] & 0xc0) == 0x80) return false; // fe80::/10 (link-local)
      if (b[0] == 0xfe && (b[1] & 0xc0) == 0xc0) return false; // fec0::/10 (site-local)
      if (b[0] == 0xff) return false; // ff00::/8 (multicast)
      // ::ffff:0:0/96 (IPv4-mapped IPv6)
      if (b.sublist(0, 10).every((x) => x == 0) &&
          b[10] == 0xff &&
          b[11] == 0xff) {
        return _isPublicIpv4Octets(b[12], b[13], b[14], b[15]);
      }
      // 64:ff9b::/96 (NAT64 well-known prefix)
      if (b[0] == 0x00 &&
          b[1] == 0x64 &&
          b[2] == 0xff &&
          b[3] == 0x9b &&
          b.sublist(4, 12).every((x) => x == 0)) {
        return _isPublicIpv4Octets(b[12], b[13], b[14], b[15]);
      }
      // ::/96 (deprecated IPv4-compatible IPv6)
      if (b.sublist(0, 12).every((x) => x == 0)) {
        return _isPublicIpv4Octets(b[12], b[13], b[14], b[15]);
      }
      // 2002::/16 (6to4 embedding IPv4 in bytes 2..5)
      if (b[0] == 0x20 && b[1] == 0x02) {
        return _isPublicIpv4Octets(b[2], b[3], b[4], b[5]);
      }
      return true;
    }
    final octets = _tryParseStrictIpv4(ip);
    if (octets == null) return false;
    return _isPublicIpv4Octets(octets[0], octets[1], octets[2], octets[3]);
  }

  /// Recognizes standard Fake-IP DNS pools allocated by TUN VPN proxies
  /// (Clash / Mihomo / Sing-box / v2ray / Surge / Shadowrocket / OpenClash):
  ///  - `198.18.0.0/15` (RFC 2544 benchmarking range, non-routable on LANs)
  ///  - `fc00::/18` (Sing-box / Clash default Fake-IPv6; real RFC 4193 LAN ULAs use `fd00::/8`)
  ///  - `fdfe:dcba:9876::/48` (Clash / Mihomo default Fake-IPv6 pool)
  ///
  /// Only consulted for resolved DNS answers of verified public domain names
  /// (never for raw IP literals or local/internal hostnames).
  static bool isVpnFakeIpAddress(String rawIp) {
    var ip = rawIp.trim().toLowerCase();
    if (ip.isEmpty) return false;
    if (ip.startsWith('[') && ip.endsWith(']')) {
      ip = ip.substring(1, ip.length - 1);
    }
    final zoneIdx = ip.indexOf('%');
    if (zoneIdx != -1) {
      ip = ip.substring(0, zoneIdx);
    }
    if (ip.contains(':')) {
      List<int> b;
      try {
        b = Uri.parseIPv6Address(ip);
      } on FormatException {
        return false;
      }
      if (b.length != 16) return false;
      // ::ffff:198.18.0.0/111 (IPv4-mapped)
      if (b.sublist(0, 10).every((x) => x == 0) &&
          b[10] == 0xff &&
          b[11] == 0xff) {
        return b[12] == 198 && (b[13] == 18 || b[13] == 19);
      }
      // 64:ff9b::198.18.0.0/111 (NAT64)
      if (b[0] == 0x00 &&
          b[1] == 0x64 &&
          b[2] == 0xff &&
          b[3] == 0x9b &&
          b.sublist(4, 12).every((x) => x == 0)) {
        return b[12] == 198 && (b[13] == 18 || b[13] == 19);
      }
      // ::198.18.0.0/111 (IPv4-compatible)
      if (b.sublist(0, 12).every((x) => x == 0)) {
        return b[12] == 198 && (b[13] == 18 || b[13] == 19);
      }
      // fc00::/18 (Sing-box / Clash default Fake-IPv6)
      if (b[0] == 0xfc && b[1] == 0x00 && (b[2] & 0xc0) == 0) return true;
      // fdfe:dcba:9876::/48 (Clash / Mihomo default Fake-IPv6)
      if (b[0] == 0xfd &&
          b[1] == 0xfe &&
          b[2] == 0xdc &&
          b[3] == 0xba &&
          b[4] == 0x98 &&
          b[5] == 0x76) {
        return true;
      }
      return false;
    }
    final octets = _tryParseStrictIpv4(ip);
    if (octets == null) return false;
    return octets[0] == 198 && (octets[1] == 18 || octets[1] == 19);
  }

  static bool _isAllowedResolvedDomainIp(String rawIp) =>
      isPublicIpAddress(rawIp) || isVpnFakeIpAddress(rawIp);

  /// Lexical SSRF guard validating scheme (`http`/`https`), rejecting private,
  /// loopback, link-local, CGNAT, ULA, unspecified, `.local`, `.internal`, and
  /// obfuscated numeric IP hosts.
  static bool isSafePublicHttpUri(Uri uri) {
    final scheme = uri.scheme.toLowerCase();
    if (scheme != 'http' && scheme != 'https') return false;
    var host = uri.host.trim().toLowerCase();
    while (host.endsWith('.')) {
      host = host.substring(0, host.length - 1);
    }
    if (host.isEmpty) return false;
    if (host.contains(RegExp(r'[\s\x00-\x1f]'))) return false;
    if (host.contains(':') || (host.startsWith('[') && host.endsWith(']'))) {
      return isPublicIpAddress(host);
    }
    if (host == 'localhost' ||
        host.endsWith('.localhost') ||
        host == 'local' ||
        host.endsWith('.local') ||
        host == 'internal' ||
        host.endsWith('.internal') ||
        host == 'localdomain' ||
        host.endsWith('.localdomain') ||
        host == 'ip6-localhost' ||
        host == 'ip6-loopback' ||
        host == 'metadata' ||
        host == 'metadata.google.internal') {
      return false;
    }
    // Single-label hosts (including integer/hex IPv4 encodings like 2130706433)
    // cannot be public internet FQDNs.
    if (!host.contains('.')) return false;
    if (_looksLikeNumericIpv4Variant(host)) {
      final octets = _tryParseStrictIpv4(host);
      if (octets == null) return false;
      return _isPublicIpv4Octets(octets[0], octets[1], octets[2], octets[3]);
    }
    return true;
  }

  Future<bool> _isSafePublicTarget(
    Uri uri, {
    required bool verifyDns,
    required Duration timeout,
  }) async {
    if (!isSafePublicHttpUri(uri)) return false;
    var host = uri.host.trim().toLowerCase();
    while (host.endsWith('.')) {
      host = host.substring(0, host.length - 1);
    }
    // IP literals have already been fully verified by isSafePublicHttpUri.
    if (host.contains(':') || _tryParseStrictIpv4(host) != null) {
      return true;
    }
    if (!verifyDns) return true;
    final resolver = dnsLookup;
    if (resolver != null) {
      final ips = await resolver(host);
      if (ips == null || ips.isEmpty) return false;
      return ips.every(_isAllowedResolvedDomainIp);
    }
    if (!dns_lookup.dnsLookupSupported) return true;
    final dnsTimeout = timeout < const Duration(milliseconds: 2500)
        ? timeout
        : const Duration(milliseconds: 2500);
    final ips = await dns_lookup.lookupHostIps(host, dnsTimeout);
    if (ips == null || ips.isEmpty) return false;
    return ips.every(_isAllowedResolvedDomainIp);
  }

  static bool _isAllowedTextContentType(String? rawContentType) {
    final ct = (rawContentType ?? '').toLowerCase().split(';').first.trim();
    if (ct.isEmpty) return true;
    return ct.startsWith('text/') ||
        ct == 'application/json' ||
        ct.endsWith('+json') ||
        ct == 'application/xhtml+xml' ||
        ct == 'application/xml' ||
        ct.endsWith('+xml');
  }

  Future<String?> _fetchBoundedText(
    http.Client httpClient,
    Uri initialUri, {
    required Map<String, String> headers,
    required Duration timeout,
    required bool verifyDns,
    int maxBytes = maxFetchBytes,
    int maxRedirects = maxFetchRedirects,
  }) async {
    final deadline = DateTime.now().add(timeout);
    var currentUri = initialUri;

    for (var hop = 0; hop <= maxRedirects; hop++) {
      final remainingBefore = deadline.difference(DateTime.now());
      if (remainingBefore <= Duration.zero) return null;

      final safe = await _isSafePublicTarget(
        currentUri,
        verifyDns: verifyDns,
        timeout: remainingBefore,
      );
      if (!safe) return null;

      final remaining = deadline.difference(DateTime.now());
      if (remaining <= Duration.zero) return null;

      final req = http.Request('GET', currentUri)
        ..followRedirects = false
        ..maxRedirects = 0
        ..headers.addAll(headers);

      final streamed = await httpClient.send(req).timeout(remaining);
      final code = streamed.statusCode;

      if (code == 301 ||
          code == 302 ||
          code == 303 ||
          code == 307 ||
          code == 308) {
        await streamed.stream.listen((_) {}).cancel();
        if (hop >= maxRedirects) return null;
        final location = streamed.headers['location']?.trim();
        if (location == null || location.isEmpty) return null;
        currentUri = currentUri.resolve(location);
        continue;
      }

      if (code < 200 || code >= 300) {
        await streamed.stream.listen((_) {}).cancel();
        return null;
      }

      if (!_isAllowedTextContentType(streamed.headers['content-type'])) {
        await streamed.stream.listen((_) {}).cancel();
        return null;
      }

      final readRemaining = deadline.difference(DateTime.now());
      if (readRemaining <= Duration.zero) {
        await streamed.stream.listen((_) {}).cancel();
        return null;
      }

      final builder = BytesBuilder(copy: false);
      final completer = Completer<Uint8List>();
      late final StreamSubscription<List<int>> sub;
      sub = streamed.stream.listen(
        (chunk) {
          if (completer.isCompleted) return;
          final room = maxBytes - builder.length;
          if (room <= 0) {
            unawaited(sub.cancel());
            completer.complete(builder.takeBytes());
            return;
          }
          if (chunk.length >= room) {
            builder.add(chunk.sublist(0, room));
            unawaited(sub.cancel());
            completer.complete(builder.takeBytes());
          } else {
            builder.add(chunk);
          }
        },
        onDone: () {
          if (!completer.isCompleted) {
            completer.complete(builder.takeBytes());
          }
        },
        onError: (Object err, StackTrace st) {
          if (!completer.isCompleted) {
            completer.completeError(err, st);
          }
        },
        cancelOnError: true,
      );

      final bytes = await completer.future.timeout(
        readRemaining,
        onTimeout: () async {
          await sub.cancel();
          throw TimeoutException('Timed out reading response body');
        },
      );
      return utf8.decode(bytes, allowMalformed: true);
    }
    return null;
  }

  static bool _isReadableWebUrl(String rawUrl) {
    final uri = Uri.tryParse(rawUrl);
    if (uri == null || !isSafePublicHttpUri(uri)) {
      return false;
    }
    final lowPath = uri.path.toLowerCase();
    for (final ext in _binaryExtensions) {
      if (lowPath.endsWith(ext)) return false;
    }
    return true;
  }

  static Uri? _normalizeSearxngBase(String raw) {
    final trimmed = raw.trim();
    if (trimmed.isEmpty) return null;
    final withScheme = trimmed.startsWith('http://') || trimmed.startsWith('https://')
        ? trimmed
        : 'https://$trimmed';
    final uri = Uri.tryParse(withScheme);
    if (uri == null || uri.host.isEmpty) return null;
    if (uri.scheme != 'http' && uri.scheme != 'https') return null;
    return uri;
  }

  Future<String?> _fetchReadablePageText(
    http.Client httpClient,
    String rawUrl, {
    required int maxChars,
    required Duration timeout,
    String query = '',
    bool verifyDns = true,
  }) async {
    try {
      final uri = Uri.tryParse(rawUrl);
      if (uri == null) return null;
      final body = await _fetchBoundedText(
        httpClient,
        uri,
        headers: const {
          'User-Agent': _userAgent,
          'Accept':
              'text/html,application/xhtml+xml,text/plain,application/json;q=0.8,*/*;q=0.5',
        },
        timeout: timeout,
        verifyDns: verifyDns,
      );
      if (body == null || body.isEmpty) return null;
      final readable = extractReadableText(
        body,
        maxChars: maxChars,
        query: query,
      );
      return readable.isEmpty ? null : readable;
    } catch (_) {
      return null;
    }
  }

  Future<WebSearchResult?> _fetchUrlResult(
    http.Client httpClient,
    String rawUrl,
    Duration timeout, {
    int maxChars = quickReadMaxChars,
    bool verifyDns = true,
  }) async {
    try {
      final uri = Uri.tryParse(rawUrl);
      if (uri == null) return null;
      final body = await _fetchBoundedText(
        httpClient,
        uri,
        headers: const {
          'User-Agent': _userAgent,
          'Accept':
              'text/html,application/xhtml+xml,text/plain,application/json;q=0.8,*/*;q=0.5',
        },
        timeout: timeout,
        verifyDns: verifyDns,
      );
      if (body == null || body.isEmpty) return null;
      final titleMatch = RegExp(
        r'<title[^>]*>([\s\S]*?)</title>',
        caseSensitive: false,
      ).firstMatch(body);
      final title = titleMatch != null
          ? stripHtml(titleMatch.group(1) ?? '')
          : extractDomain(rawUrl);
      final readable = extractReadableText(body, maxChars: maxChars);
      final snippet = readable.length > 520
          ? '${readable.substring(0, 520)}…'
          : readable;
      return WebSearchResult(
        title: title.isEmpty ? extractDomain(rawUrl) : title,
        url: rawUrl,
        snippet: snippet,
        domain: extractDomain(rawUrl),
        source: 'direct',
        fullText: readable.isNotEmpty ? readable : null,
      );
    } catch (_) {
      return null;
    }
  }

  Future<List<WebSearchResult>> _searchDuckDuckGo(
    http.Client httpClient,
    String query, {
    required int limit,
    required Duration timeout,
    AppLanguage language = AppLanguage.en,
  }) async {
    try {
      final uri = Uri.https('html.duckduckgo.com', '/html/', {'q': query});
      final acceptLang = language == AppLanguage.fr
          ? 'fr-FR,fr;q=0.9,en;q=0.8'
          : '${language.speechLocaleTag},${language.code};q=0.9,en;q=0.8';
      final resp = await httpClient
          .get(
            uri,
            headers: {
              'User-Agent': _userAgent,
              'Accept-Language': acceptLang,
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

  Future<List<WebSearchResult>> _searchSearxng(
    http.Client httpClient,
    Uri baseUri,
    String query, {
    required String langCode,
    required int limit,
    required Duration timeout,
  }) async {
    try {
      final basePath = baseUri.path.endsWith('/')
          ? baseUri.path.substring(0, baseUri.path.length - 1)
          : baseUri.path;
      final searchPath = basePath.endsWith('/search') ? basePath : '$basePath/search';
      final uri = baseUri.replace(
        path: searchPath,
        queryParameters: {
          'q': query,
          'format': 'json',
          'language': langCode,
        },
      );
      final resp = await httpClient
          .get(
            uri,
            headers: const {
              'User-Agent': _apiUserAgent,
              'Accept': 'application/json',
            },
          )
          .timeout(timeout);
      if (resp.statusCode != 200) return const [];
      final body = utf8.decode(resp.bodyBytes, allowMalformed: true);
      return parseSearxngJson(body, limit: limit);
    } catch (_) {
      return const [];
    }
  }

  Future<List<WebSearchResult>> _searchWikipedia(
    http.Client httpClient,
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
      final resp = await httpClient
          .get(uri, headers: const {'User-Agent': _apiUserAgent})
          .timeout(timeout);
      if (resp.statusCode != 200) return const [];
      final body = utf8.decode(resp.bodyBytes, allowMalformed: true);
      return parseWikipediaSearchJson(body, langCode, limit: limit);
    } catch (_) {
      return const [];
    }
  }

  Future<List<WebSearchResult>> _searchHackerNews(
    http.Client httpClient,
    String query, {
    required int limit,
    required Duration timeout,
  }) async {
    try {
      final uri = Uri.https('hn.algolia.com', '/api/v1/search', {
        'query': query,
        'tags': 'story',
        'hitsPerPage': '$limit',
      });
      final resp = await httpClient
          .get(
            uri,
            headers: const {
              'User-Agent': _apiUserAgent,
              'Accept': 'application/json',
            },
          )
          .timeout(timeout);
      if (resp.statusCode != 200) return const [];
      final body = utf8.decode(resp.bodyBytes, allowMalformed: true);
      return parseHackerNewsJson(body, limit: limit);
    } catch (_) {
      return const [];
    }
  }

  Future<List<WebSearchResult>> _searchGitHub(
    http.Client httpClient,
    String query, {
    required int limit,
    required Duration timeout,
  }) async {
    try {
      final uri = Uri.https('api.github.com', '/search/repositories', {
        'q': query,
        'per_page': '$limit',
        'sort': 'stars',
      });
      final resp = await httpClient
          .get(
            uri,
            headers: const {
              'User-Agent': _apiUserAgent,
              'Accept': 'application/vnd.github+json',
            },
          )
          .timeout(timeout);
      if (resp.statusCode != 200) return const [];
      final body = utf8.decode(resp.bodyBytes, allowMalformed: true);
      return parseGitHubSearchJson(body, limit: limit);
    } catch (_) {
      return const [];
    }
  }

  Future<List<WebSearchResult>> _searchStackExchange(
    http.Client httpClient,
    String query, {
    required int limit,
    required Duration timeout,
  }) async {
    try {
      final uri = Uri.https('api.stackexchange.com', '/2.3/search/advanced', {
        'order': 'desc',
        'sort': 'relevance',
        'q': query,
        'site': 'stackoverflow',
        'pagesize': '$limit',
      });
      final resp = await httpClient
          .get(
            uri,
            headers: const {
              'User-Agent': _apiUserAgent,
              'Accept': 'application/json',
            },
          )
          .timeout(timeout);
      if (resp.statusCode != 200) return const [];
      final body = utf8.decode(resp.bodyBytes, allowMalformed: true);
      return parseStackExchangeJson(body, limit: limit);
    } catch (_) {
      return const [];
    }
  }

  Future<List<WebSearchResult>> _searchArxiv(
    http.Client httpClient,
    String query, {
    required int limit,
    required Duration timeout,
  }) async {
    try {
      final uri = Uri.https('export.arxiv.org', '/api/query', {
        'search_query': 'all:$query',
        'start': '0',
        'max_results': '$limit',
      });
      final resp = await httpClient
          .get(
            uri,
            headers: const {
              'User-Agent': _apiUserAgent,
              'Accept': 'application/atom+xml',
            },
          )
          .timeout(timeout);
      if (resp.statusCode != 200) return const [];
      final body = utf8.decode(resp.bodyBytes, allowMalformed: true);
      return parseArxivAtomXml(body, limit: limit);
    } catch (_) {
      return const [];
    }
  }

  static const _stopWords = <String>{
    // French
    'les', 'des', 'une', 'est', 'sont', 'pour', 'avec', 'dans', 'sur', 'par',
    'plus', 'moins', 'que', 'qui', 'quoi', 'dont', 'mais', 'donc', 'alors',
    'aussi', 'comme', 'tout', 'tous', 'toute', 'toutes', 'cette', 'cest',
    'quel', 'quelle', 'quels', 'quelles', 'comment', 'pourquoi', 'quand',
    'combien', 'peux', 'peut', 'fais', 'faire', 'donne', 'moi', 'nous', 'vous',
    'elle', 'elles', 'ils', 'leur', 'leurs', 'notre', 'votre', 'son', 'ses',
    'aux', 'ete', 'etre', 'avoir', 'entre', 'vers', 'sans', 'sous', 'chez',
    // English
    'the', 'and', 'for', 'with', 'from', 'that', 'this', 'those', 'these',
    'what', 'which', 'where', 'when', 'why', 'how', 'does', 'did', 'are',
    'was', 'were', 'been', 'have', 'has', 'had', 'can', 'could', 'would',
    'should', 'will', 'about', 'into', 'over', 'after', 'before', 'between',
    'more', 'most', 'some', 'such', 'than', 'then', 'there', 'their', 'they',
    'them', 'your', 'our', 'its', 'give', 'tell', 'show', 'please',
  };

  /// Detects pure in-conversation follow-ups (summarize, translate, rephrase,
  /// continue, recall prior turn) where launching an unrelated web search would
  /// inject noise and derail small mobile models away from conversation history.
  static bool shouldSkipSearchForFollowUp(
    String prompt, {
    required bool hasHistory,
  }) {
    if (!hasHistory) return false;
    final trimmed = prompt.trim();
    if (trimmed.isEmpty) return true;
    if (extractUrls(trimmed).isNotEmpty) return false;
    final lower = trimmed.toLowerCase();
    // Strip references to already-completed search results in prior turns
    // (e.g. "d'après la recherche précédente" / "from the previous search")
    // so they don't falsely trigger a brand-new web query.
    final normalized = lower.replaceAll(
      RegExp(
        r'\b(la |ta |cette |the |previous |last )?(recherche|search|r[eé]sultats?)\s+(pr[eé]c[eé]dente?s?|ant[eé]rieure?s?|d[’\x27]avant)\b|\b(previous|prior|earlier)\s+(search|results?)\b',
        caseSensitive: false,
      ),
      ' ',
    );
    // Never skip if the user explicitly asks for fresh web/factual verification.
    final explicitSearchCue = RegExp(
      r'\b(cherche|recherche|v[eé]rifie|actualit[eé]s?|news|derni[eè]res?|latest|current|aujourd|today|prix|price|co[uû]t|cost|m[eé]t[eé]o|weather|score|cours|lien|link|url|site|web|internet|202\d)\b',
      caseSensitive: false,
    );
    if (explicitSearchCue.hasMatch(normalized)) return false;

    final metaPattern = RegExp(
      r'^(r[eé]sume|r[eé]sumer|synth[eé]tise|reformule|traduis|traduire|explique|r[eé]p[eè]te|continue|poursuis|d[eé]veloppe|corrige|am[eé]liore|raccourcis|fais([- ]moi)? un r[eé]sum[eé]|donne([- ]moi)? un r[eé]sum[eé]|en r[eé]sum[eé]|(est[- ]ce que )?(tu peux|peux[- ]tu|pourrais[- ]tu) (me )?(r[eé]sumer|faire un r[eé]sum[eé]|synth[eé]tiser|reformuler|traduire|expliquer)|rappelle[- ]moi|summarize|summarise|(make|write|give me) a summary|tldr|tl;dr|translate|rephrase|rewrite|explain (that|this|it)|continue|go on|keep going|shorten|what did (i|we|you) (just )?(say|ask|discuss))(?=$|[\s?!.,:;])',
      caseSensitive: false,
      unicode: true,
    );
    return metaPattern.hasMatch(lower);
  }

  /// Enriches short or referential follow-up prompts (e.g. "Et son prix ?",
  /// "What about battery life?") with anchor keywords from the previous user
  /// turn so federated search targets the actual conversation topic.
  static String buildContextualQuery(
    String prompt, {
    List<String> priorUserPrompts = const [],
  }) {
    final trimmed = prompt.trim();
    if (trimmed.isEmpty ||
        priorUserPrompts.isEmpty ||
        extractUrls(trimmed).isNotEmpty) {
      return trimmed;
    }

    final words = trimmed
        .split(RegExp(r'\s+'))
        .where((w) => w.isNotEmpty)
        .toList();
    final lower = trimmed.toLowerCase();
    final hasReferentialCue = RegExp(
      r'(^|\s)(et|mais|ou|donc|pourquoi|combien|lequel|laquelle|lesquels|celui|celle|ceux|[cç]a|cela|son|sa|ses|leur|leurs|y|en|plus de|compare|comparez|comparatif|d[eé]taille|approfondis|and|but|why|how much|which one|what about|how about|its|their|that|this|those|these|it|more details|compare)(\s|[?!.,:;’\x27]|$)',
      caseSensitive: false,
    ).hasMatch(lower);

    if (words.length > 9 && !hasReferentialCue) {
      return trimmed;
    }

    final lastPrior = priorUserPrompts.lastWhere(
      (p) => p.trim().isNotEmpty,
      orElse: () => '',
    );
    if (lastPrior.isEmpty) return trimmed;

    final currentTokens = RegExp(r"[\p{L}\p{N}]+", unicode: true)
        .allMatches(lower)
        .map((m) => m.group(0)!)
        .toSet();
    final anchors = <String>[];
    final seen = <String>{};
    for (final m in RegExp(r"[\p{L}\p{N}\-]{3,}", unicode: true).allMatches(lastPrior)) {
      final token = m.group(0)!;
      final norm = token.toLowerCase();
      if (_stopWords.contains(norm) ||
          currentTokens.contains(norm) ||
          !seen.add(norm)) {
        continue;
      }
      anchors.add(token);
      if (anchors.length >= 5) break;
    }

    if (anchors.isEmpty) return trimmed;
    final combined = '${anchors.join(' ')} $trimmed';
    return combined.length <= 160 ? combined : combined.substring(0, 160).trim();
  }

  static String formatSearchContext({
    required String userPrompt,
    required List<WebSearchResult> results,
    required AppLanguage language,
    DateTime? now,
    bool hasHistory = false,
    bool deepResearch = false,
    int? maxTotalChars,
  }) {
    if (results.isEmpty) return userPrompt;
    final date = (now ?? DateTime.now()).toIso8601String().split('T').first;
    final buf = StringBuffer();
    if (deepResearch) {
      buf.writeln('[Deep Research — ${results.length} sources · $date]');
    } else if (language == AppLanguage.fr) {
      buf.writeln('[Résultats de recherche Web en direct — $date]');
    } else {
      buf.writeln('[Live Web Search Results — $date]');
    }

    final perPageCap = deepResearch ? deepReadMaxChars : quickReadMaxChars;
    final charBudget = maxTotalChars ?? (deepResearch ? 22000 : 12000);
    var usedBodyChars = 0;

    for (var i = 0; i < results.length; i++) {
      final r = results[i];
      final sourceTag = (r.source != null && r.source!.isNotEmpty)
          ? ' · ${r.source}'
          : '';
      buf.writeln('[${i + 1}] ${r.title} (${r.domain})$sourceTag');
      final remaining = (charBudget - usedBodyChars).clamp(0, charBudget);
      if (r.hasFullText && remaining > 300) {
        final allowed = math.min(perPageCap, remaining);
        final raw = r.fullText!.trim();
        final body = raw.length > allowed ? '${raw.substring(0, allowed)}…' : raw;
        usedBodyChars += body.length;
        buf.writeln('    $body');
      } else if (r.snippet.isNotEmpty) {
        final snipLimit = remaining > 0 ? math.min(400, remaining) : 240;
        final snippet = r.snippet.length > snipLimit
            ? '${r.snippet.substring(0, snipLimit)}…'
            : r.snippet;
        usedBodyChars += snippet.length;
        buf.writeln('    $snippet');
      }
      buf.writeln('    URL: ${r.url}');
    }
    buf.writeln();
    if (deepResearch) {
      if (language == AppLanguage.fr) {
        buf.writeln(
          'Synthétise ces ${results.length} sources de Deep Research de façon rigoureuse et structurée, en croisant les faits vérifiés et en citant systématiquement tes sources en ligne [1]..[${results.length}]. N’ajoute PAS de section Sources ni d’URL brutes à la fin : les boutons cliquables des sources s’affichent déjà sous ta réponse.',
        );
        buf.writeln(language.webSearchLanguageGuard);
        buf.writeln('Question : $userPrompt');
      } else if (language == AppLanguage.zh) {
        buf.writeln(
          '请使用简体中文严谨、清晰地综合以上 ${results.length} 条深度研究来源，交叉核实关键事实，并在正文中用 [1]..[${results.length}] 标注引用来源。不要在末尾重复列出“Sources”或原始网址（应用已在回复下方显示可点击来源按钮）。',
        );
        buf.writeln(language.webSearchLanguageGuard);
        buf.writeln('问题：$userPrompt');
      } else if (language == AppLanguage.zhHant) {
        buf.writeln(
          '請使用繁體中文嚴謹、清晰地綜合以上 ${results.length} 條深度研究來源，交叉核實關鍵事實，並在內文中以 [1]..[${results.length}] 標註引用來源。不要在文末重複列出「Sources」或原始網址（應用程式已在回覆下方顯示可點擊來源按鈕）。',
        );
        buf.writeln(language.webSearchLanguageGuard);
        buf.writeln('問題：$userPrompt');
      } else {
        buf.writeln(
          'Synthesize these ${results.length} Deep Research sources rigorously and concisely, cross-checking verified facts and citing sources inline as [1]..[${results.length}]. Do NOT append a Sources list or raw URLs at the end: clickable source buttons are already displayed below your answer.',
        );
        buf.writeln(language.webSearchLanguageGuard);
        buf.writeln('Question: $userPrompt');
      }
    } else if (language == AppLanguage.fr) {
      buf.writeln(
        hasHistory
            ? 'Tiens compte de l’historique complet de la conversation ci-dessus. Utilise ces résultats web en complément uniquement s’ils sont pertinents pour la question suivante et cite les sources utiles en ligne [1], [2]. N’ajoute PAS de section Sources ni d’URL brutes à la fin : les boutons cliquables des sources s’affichent déjà sous ta réponse.'
            : 'Utilise ces résultats web vérifiés pour répondre précisément à la question suivante et cite les sources pertinentes en ligne [1], [2]. N’ajoute PAS de section Sources ni d’URL brutes à la fin : les boutons cliquables des sources s’affichent déjà sous ta réponse.',
      );
      buf.writeln(language.webSearchLanguageGuard);
      buf.writeln('Question : $userPrompt');
    } else if (language == AppLanguage.zh) {
      buf.writeln(
        hasHistory
            ? '请结合上文完整对话历史，使用简体中文回答以下问题；仅在相关时参考上述实时网页结果，用 [1]、[2] 在正文中标注引用，不要在末尾附加“Sources”列表或原始网址。'
            : '请根据以上实时网页检索结果，使用简体中文准确回答以下问题，用 [1]、[2] 在正文中标注引用，不要在末尾附加“Sources”列表或原始网址。',
      );
      buf.writeln(language.webSearchLanguageGuard);
      buf.writeln('问题：$userPrompt');
    } else if (language == AppLanguage.zhHant) {
      buf.writeln(
        hasHistory
            ? '請結合上文完整對話歷史，使用繁體中文回答以下問題；僅在相關時參考上述即時網頁結果，以 [1]、[2] 在內文中標註引用，不要在文末附加「Sources」列表或原始網址。'
            : '請根據以上即時網頁檢索結果，使用繁體中文準確回答以下問題，以 [1]、[2] 在內文中標註引用，不要在文末附加「Sources」列表或原始網址。',
      );
      buf.writeln(language.webSearchLanguageGuard);
      buf.writeln('問題：$userPrompt');
    } else {
      buf.writeln(
        hasHistory
            ? 'Keep the full conversation history above in mind. Use these live web search results alongside it only when relevant to the question below, and cite helpful sources inline using [1], [2]. Do NOT append a Sources list or raw URLs at the end: clickable source buttons are already displayed below your answer.'
            : 'Use these live web search results to answer accurately and cite relevant sources inline using [1], [2]. Do NOT append a Sources list or raw URLs at the end: clickable source buttons are already displayed below your answer.',
      );
      buf.writeln(language.webSearchLanguageGuard);
      buf.writeln('Question: $userPrompt');
    }
    return buf.toString();
  }
}

/// Strips a redundant trailing `Sources` / `References` heading + URL list that
/// models occasionally append even when clickable source chips are rendered
/// right below the message bubble.
String stripTrailingWebSourcesBlock(String text) {
  if (text.isEmpty) return text;
  final lines = text.split('\n');
  final headingRe = RegExp(
    r'^\s*(?:#{1,4}\s*)?(?:\*\*|__)?\s*(?:sources?|r[eé]f[eé]rences?|references?|links?|liens?|来源|參考資料|参考资料)\s*:?\s*(?:\*\*|__)?\s*:?\s*$',
    caseSensitive: false,
  );
  // Look near the end of the reply (bottom 45% or last 18 lines) so we never
  // strip an intentional mid-article section.
  final minIdx = math.max(1, math.min(lines.length - 18, (lines.length * 0.55).floor()));
  for (var i = lines.length - 1; i >= minIdx; i--) {
    if (!headingRe.hasMatch(lines[i])) continue;
    var onlyRefs = true;
    for (var j = i + 1; j < lines.length; j++) {
      final ln = lines[j].trim();
      if (ln.isEmpty || ln == '---' || ln == '***') continue;
      final looksLikeRef =
          ln.contains('http://') ||
          ln.contains('https://') ||
          RegExp(r'^(?:[-*•]\s*)?(?:\[\d+\]|\d+[.)\]:]?)\s*').hasMatch(ln) ||
          (ln.startsWith('[') && ln.contains(']('));
      if (!looksLikeRef) {
        onlyRefs = false;
        break;
      }
    }
    if (onlyRefs) {
      var cut = i;
      while (cut > 0 &&
          (lines[cut - 1].trim().isEmpty ||
              lines[cut - 1].trim() == '---' ||
              lines[cut - 1].trim() == '***')) {
        cut--;
      }
      if (cut > 0) {
        return lines.sublist(0, cut).join('\n').trimRight();
      }
    }
  }
  return text;
}
