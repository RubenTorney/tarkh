import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:quanta_app/data/services/web_search.dart';
import 'package:quanta_app/domain/models/app_language.dart';

void main() {
  test('parses DuckDuckGo HTML results, unwraps uddg links, skips ads', () {
    const html = '''
<div class="results">
  <div class="result results_links">
    <a class="result__a" href="https://duckduckgo.com/y.js?ad=1">Sponsored Ad</a>
    <a class="result__snippet">Buy stuff</a>
  </div>
  <div class="result results_links">
    <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Farticle%3Fid%3D42&amp;rut=abc">Quanta &amp; Mobile LLMs</a>
    <a class="result__snippet">Fast <b>ARM64</b> inference &amp; 128k context.</a>
  </div>
  <div class="result results_links">
    <a class="result__a" href="https://www.python.org/doc/">Python Docs</a>
    <div class="result__snippet">Official documentation &quot;v3&quot;.</div>
  </div>
</div>
''';
    final items = WebSearchService.parseDuckDuckGoHtml(html, limit: 4);
    expect(items, hasLength(2));
    expect(items[0].title, 'Quanta & Mobile LLMs');
    expect(items[0].url, 'https://example.org/article?id=42');
    expect(items[0].domain, 'example.org');
    expect(items[0].snippet, 'Fast ARM64 inference & 128k context.');
    expect(items[1].domain, 'python.org');
    expect(items[1].snippet, 'Official documentation "v3".');
  });

  test('parses Wikipedia API JSON fallback cleanly', () {
    const jsonBody = '''
{
  "query": {
    "search": [
      {
        "title": "Snapdragon 8 Gen 3",
        "snippet": "Le <span class=\\"searchmatch\\">Snapdragon</span> 8 Gen 3 est un SoC ARM64."
      }
    ]
  }
}
''';
    final items = WebSearchService.parseWikipediaSearchJson(jsonBody, 'fr');
    expect(items, hasLength(1));
    expect(items.first.title, 'Snapdragon 8 Gen 3 — Wikipedia');
    expect(
      items.first.url,
      'https://fr.wikipedia.org/wiki/Snapdragon_8_Gen_3',
    );
    expect(items.first.snippet, 'Le Snapdragon 8 Gen 3 est un SoC ARM64.');
  });

  test('extracts direct URLs and formats dated citation prompt', () {
    final urls = WebSearchService.extractUrls(
      'Résume https://example.com/news.html, merci!',
    );
    expect(urls, ['https://example.com/news.html']);

    final prompt = WebSearchService.formatSearchContext(
      userPrompt: 'Quelle est la nouveauté ?',
      results: const [
        WebSearchResult(
          title: 'Nouvelle version',
          url: 'https://example.com/news',
          snippet: 'Sortie officielle en 2026.',
          domain: 'example.com',
        ),
      ],
      language: AppLanguage.fr,
      now: DateTime.utc(2026, 12, 1),
    );
    expect(prompt, contains('2026-12-01'));
    expect(prompt, contains('[1] Nouvelle version (example.com)'));
    expect(prompt, contains('Question : Quelle est la nouveauté ?'));
  });

  test('enriches referential follow-up queries with prior turn keywords', () {
    final q = WebSearchService.buildContextualQuery(
      'Et la batterie tient combien ?',
      priorUserPrompts: const ['Prix et specs du Samsung Galaxy S24 Ultra'],
    );
    expect(q, contains('Samsung'));
    expect(q, contains('Galaxy'));
    expect(q, contains('Et la batterie tient combien ?'));

    // Direct URLs stay untouched.
    final urlQ = WebSearchService.buildContextualQuery(
      'Résume https://example.com/a',
      priorUserPrompts: const ['Autre sujet'],
    );
    expect(urlQ, 'Résume https://example.com/a');
  });

  test('skips noisy search for pure in-conversation meta follow-ups', () {
    expect(
      WebSearchService.shouldSkipSearchForFollowUp(
        'Résume notre conversation en 3 points',
        hasHistory: true,
      ),
      isTrue,
    );
    expect(
      WebSearchService.shouldSkipSearchForFollowUp(
        'Traduis ta réponse précédente en anglais',
        hasHistory: true,
      ),
      isTrue,
    );
    // Explicit factual/fresh cue still triggers web search!
    expect(
      WebSearchService.shouldSkipSearchForFollowUp(
        'Résume les dernières news sur Qwen4 en 2026',
        hasHistory: true,
      ),
      isFalse,
    );
    // First turn (no history) never skips.
    expect(
      WebSearchService.shouldSkipSearchForFollowUp(
        'Résume cet article',
        hasHistory: false,
      ),
      isFalse,
    );
  });

  test('formatSearchContext anchors prior history when hasHistory is true', () {
    final prompt = WebSearchService.formatSearchContext(
      userPrompt: 'Et son prix ?',
      results: const [
        WebSearchResult(
          title: 'Tarifs 2026',
          url: 'https://example.com/price',
          snippet: 'À partir de 999 €.',
          domain: 'example.com',
        ),
      ],
      language: AppLanguage.fr,
      now: DateTime.utc(2026, 12, 9),
      hasHistory: true,
    );
    expect(prompt, contains('historique complet de la conversation'));
    expect(prompt, contains('[1] Tarifs 2026 (example.com)'));
    expect(prompt, contains('Question : Et son prix ?'));
  });

  test('Harness V2: cleans FR/EN conversational filler from search queries', () {
    final fr = WebSearchService.cleanSearchQuery(
      'Est-ce que tu peux me dire le prix du Samsung Galaxy S24 Ultra s\'il te plaît ?',
    );
    expect(fr.toLowerCase(), isNot(contains('est-ce que')));
    expect(fr.toLowerCase(), isNot(contains('plaît')));
    expect(fr, contains('Samsung Galaxy S24 Ultra'));

    final en = WebSearchService.cleanSearchQuery(
      'Can you please tell me how Raspberry Pi 5 PCIe works thanks?',
    );
    expect(en.toLowerCase(), isNot(startsWith('can you')));
    expect(en.toLowerCase(), isNot(contains('thanks')));
    expect(en, contains('Raspberry Pi 5 PCIe'));
  });

  test('Harness V2: non-tech FR Deep Research never queries HN/GitHub/arXiv', () async {
    final requestedHosts = <String>[];
    final mockClient = MockClient((req) async {
      requestedHosts.add(req.url.host);
      if (req.url.host.contains('wikipedia.org')) {
        return http.Response(
          '{"query":{"search":[{"title":"Blanquette de veau","snippet":"La blanquette de veau est un plat traditionnel français."}]}}',
          200,
          headers: {'content-type': 'application/json; charset=utf-8'},
        );
      }
      return http.Response('<html><body></body></html>', 200);
    });
    final svc = WebSearchService(client: mockClient);
    final results = await svc.searchFederated(
      'Recette de la blanquette de veau traditionnelle',
      language: AppLanguage.fr,
      deepResearch: true,
      fetchFullPages: false,
    );
    expect(results, isNotEmpty);
    expect(requestedHosts, isNot(contains('hn.algolia.com')));
    expect(requestedHosts, isNot(contains('api.github.com')));
    expect(requestedHosts, isNot(contains('api.stackexchange.com')));
    expect(requestedHosts, isNot(contains('export.arxiv.org')));
  });

  test('Harness V2: mergeAndDeduplicate ranks entity matches first and drops zero-overlap noise', () {
    final merged = WebSearchService.mergeAndDeduplicate(
      const [
        [
          WebSearchResult(
            title: 'Random Crypto Promo Spam',
            url: 'https://noise.example/crypto',
            snippet: 'Buy coins now with instant rewards.',
            domain: 'noise.example',
            source: 'ddg',
          ),
          WebSearchResult(
            title: 'Recette blanquette de veau traditionnelle à l\'ancienne',
            url: 'https://cuisine.example/blanquette-veau',
            snippet: 'Épaule de veau, carottes, poireaux, crème fraîche et jaune d\'œuf.',
            domain: 'cuisine.example',
            source: 'ddg',
          ),
          WebSearchResult(
            title: 'Blanquette de veau — Wikipedia',
            url: 'https://fr.wikipedia.org/wiki/Blanquette_de_veau',
            snippet: 'La blanquette de veau est une recette traditionnelle française.',
            domain: 'fr.wikipedia.org',
            source: 'wikipedia',
          ),
          WebSearchResult(
            title: 'Ingrédients blanquette de veau facile',
            url: 'https://recettes.example/blanquette',
            snippet: 'Cuisson mijotée de la blanquette de veau traditionnelle en 2h.',
            domain: 'recettes.example',
            source: 'bing',
          ),
        ],
      ],
      limit: 8,
      relevanceQuery: 'recette blanquette de veau traditionnelle',
    );
    expect(merged.map((r) => r.domain), isNot(contains('noise.example')));
    expect(merged.first.title.toLowerCase(), contains('blanquette'));
  });

  test('Harness V2: extractReadableText skips cookie banners and extracts query-matching paragraphs', () {
    final filler = List.generate(
      14,
      (i) => '<p>Paragraphe générique numéro $i sur le design éditorial et les archives du site web.</p>',
    ).join('\n');
    final html = '''
<html><body>
  <p>We use cookies and privacy policy settings. Accept all cookies to continue browsing.</p>
  $filler
  <p>Le Snapdragon 8 Gen 3 intègre un GPU Adreno 750 et une mémoire LPDDR5X à 76.8 GB/s.</p>
  <p>Subscribe to our newsletter for weekly updates.</p>
</body></html>
''';
    final excerpt = WebSearchService.extractReadableText(
      html,
      maxChars: 420,
      query: 'Snapdragon 8 Gen 3 Adreno 750 LPDDR5X',
    );
    expect(excerpt, contains('Adreno 750'));
    expect(excerpt, contains('76.8 GB/s'));
    expect(excerpt.toLowerCase(), isNot(contains('accept all cookies')));
  });

  test('skips redundant web search for natural FR/EN summary follow-up phrasing', () {
    expect(
      WebSearchService.shouldSkipSearchForFollowUp('Fais un résumé', hasHistory: true),
      isTrue,
    );
    expect(
      WebSearchService.shouldSkipSearchForFollowUp('Peux-tu faire un résumé ?', hasHistory: true),
      isTrue,
    );
    expect(
      WebSearchService.shouldSkipSearchForFollowUp('Donne-moi un résumé en 5 points', hasHistory: true),
      isTrue,
    );
    expect(
      WebSearchService.shouldSkipSearchForFollowUp('Give me a summary of that', hasHistory: true),
      isTrue,
    );
  });

  test('SSRF validator rejects private, loopback, link-local, CGNAT, ULA, local & non-HTTP URIs', () {
    const blocked = [
      'http://127.0.0.1/admin',
      'http://127.255.0.1:8080/v1/models',
      'http://localhost:8080/',
      'http://sub.localhost/test',
      'http://0.0.0.0/',
      'http://10.0.0.1/',
      'http://172.16.0.1/',
      'http://172.31.255.254/',
      'http://192.168.1.1/',
      'http://169.254.169.254/latest/meta-data/',
      'http://100.64.0.1/',
      'http://[::1]/',
      'http://[fe80::1]/',
      'http://[fc00::1]/',
      'http://[fd12:3456::1]/',
      'http://[::ffff:127.0.0.1]/',
      'http://router.local/status',
      'http://metadata.google.internal/',
      'http://2130706433/',
      'file:///etc/passwd',
      'ftp://example.org/file.txt',
    ];
    for (final raw in blocked) {
      expect(
        WebSearchService.isSafePublicHttpUri(Uri.parse(raw)),
        isFalse,
        reason: 'Expected SSRF validator to reject $raw',
      );
    }

    const allowed = [
      'https://example.org/article',
      'http://93.184.216.34/page',
      'https://172.32.0.1/public',
      'https://100.128.0.1/public',
      'https://[2606:2800:220:1:248:1893:25c8:1946]/',
    ];
    for (final raw in allowed) {
      expect(
        WebSearchService.isSafePublicHttpUri(Uri.parse(raw)),
        isTrue,
        reason: 'Expected SSRF validator to allow $raw',
      );
    }
  });

  test('bounded page fetch blocks SSRF redirects, DNS rebinding, binary content-types & caps body at 512 KB', () async {
    final hitUrls = <String>[];
    final mockClient = MockClient.streaming((req, _) async {
      hitUrls.add(req.url.toString());
      if (req.url.host == 'redir-ssrf.example.org') {
        return http.StreamedResponse(
          const Stream.empty(),
          302,
          headers: {'location': 'http://169.254.169.254/latest/meta-data/'},
        );
      }
      if (req.url.host == 'binary.example.org') {
        return http.StreamedResponse(
          Stream.value(List<int>.filled(4096, 0)),
          200,
          headers: {'content-type': 'application/octet-stream'},
        );
      }
      if (req.url.host == 'huge.example.org') {
        // Stream > 2 MB in 64 KB chunks; client must cancel after 512 KB.
        Stream<List<int>> hugeStream() async* {
          yield '<html><body><article><p>Tarkh bounded streaming guard works properly on huge pages.</p>'.codeUnits;
          final chunk = ('A' * 65536).codeUnits;
          for (var i = 0; i < 40; i++) {
            yield chunk;
          }
          yield '</article></body></html>'.codeUnits;
        }
        return http.StreamedResponse(
          hugeStream(),
          200,
          headers: {'content-type': 'text/html; charset=utf-8'},
        );
      }
      return http.StreamedResponse(const Stream.empty(), 404);
    });

    final svc = WebSearchService(
      client: mockClient,
      dnsLookup: (host) async {
        if (host == 'rebind.example.org') return const ['127.0.0.1'];
        return const ['93.184.216.34'];
      },
    );

    final enriched = await svc.enrichWithFullPageRead(
      const [
        WebSearchResult(
          title: 'SSRF Redirect',
          url: 'https://redir-ssrf.example.org/start',
          snippet: 's',
          domain: 'redir-ssrf.example.org',
        ),
        WebSearchResult(
          title: 'DNS Rebind',
          url: 'https://rebind.example.org/secret',
          snippet: 's',
          domain: 'rebind.example.org',
        ),
        WebSearchResult(
          title: 'Binary Blob',
          url: 'https://binary.example.org/blob',
          snippet: 's',
          domain: 'binary.example.org',
        ),
        WebSearchResult(
          title: 'Huge Page',
          url: 'https://huge.example.org/stream',
          snippet: 's',
          domain: 'huge.example.org',
        ),
      ],
      maxPages: 4,
    );

    expect(enriched[0].hasFullText, isFalse);
    expect(enriched[1].hasFullText, isFalse);
    expect(enriched[2].hasFullText, isFalse);
    expect(enriched[3].hasFullText, isTrue);
    expect(enriched[3].fullText, contains('Tarkh bounded streaming guard'));
    expect(hitUrls.any((u) => u.contains('169.254.169.254')), isFalse);
    expect(hitUrls.any((u) => u.contains('rebind.example.org')), isFalse);
  });

  test('allows VPN Fake-IP DNS answers for public domains while blocking raw Fake-IP literals', () async {
    // Raw Fake-IP literals must stay blocked in isSafePublicHttpUri.
    for (final raw in const [
      'https://198.18.0.1/page',
      'https://198.19.255.254/page',
      'https://[fc00::1]/page',
      'https://[fdfe:dcba:9876::1]/page',
    ]) {
      expect(
        WebSearchService.isSafePublicHttpUri(Uri.parse(raw)),
        isFalse,
        reason: 'Raw Fake-IP literal $raw must stay blocked',
      );
    }

    expect(WebSearchService.isVpnFakeIpAddress('198.18.0.42'), isTrue);
    expect(WebSearchService.isVpnFakeIpAddress('198.19.1.2'), isTrue);
    expect(WebSearchService.isVpnFakeIpAddress('fc00::42'), isTrue);
    expect(WebSearchService.isVpnFakeIpAddress('fdfe:dcba:9876::42'), isTrue);
    expect(WebSearchService.isVpnFakeIpAddress('::ffff:198.18.0.42'), isTrue);
    expect(WebSearchService.isVpnFakeIpAddress('127.0.0.1'), isFalse);
    expect(WebSearchService.isVpnFakeIpAddress('192.168.1.1'), isFalse);
    expect(WebSearchService.isVpnFakeIpAddress('10.0.0.1'), isFalse);
    expect(WebSearchService.isVpnFakeIpAddress('fc00:4000::1'), isFalse);
    expect(WebSearchService.isVpnFakeIpAddress('fd12:3456::1'), isFalse);

    final mockClient = MockClient.streaming((req, _) async {
      return http.StreamedResponse(
        Stream.value(
          '<html><body><article><p>Tarkh VPN Fake-IP domain fetch works cleanly behind Clash, Mihomo, and Sing-box TUN proxies with strict SSRF protection, preventing private IP literal access while keeping public domain fetches working reliably.</p></article></body></html>'
              .codeUnits,
        ),
        200,
        headers: {'content-type': 'text/html; charset=utf-8'},
      );
    });

    final svc = WebSearchService(
      client: mockClient,
      dnsLookup: (host) async {
        if (host == 'clash-v4.example.org') return const ['198.18.0.42'];
        if (host == 'clash-v6.example.org') return const ['fdfe:dcba:9876::42'];
        if (host == 'lan-rebind.example.org') return const ['192.168.1.1'];
        return const ['93.184.216.34'];
      },
    );

    final enriched = await svc.enrichWithFullPageRead(
      const [
        WebSearchResult(
          title: 'Clash v4 Fake-IP',
          url: 'https://clash-v4.example.org/doc',
          snippet: 's',
          domain: 'clash-v4.example.org',
        ),
        WebSearchResult(
          title: 'Clash v6 Fake-IP',
          url: 'https://clash-v6.example.org/doc',
          snippet: 's',
          domain: 'clash-v6.example.org',
        ),
        WebSearchResult(
          title: 'LAN Rebind',
          url: 'https://lan-rebind.example.org/admin',
          snippet: 's',
          domain: 'lan-rebind.example.org',
        ),
      ],
      maxPages: 3,
    );

    expect(enriched[0].hasFullText, isTrue);
    expect(enriched[1].hasFullText, isTrue);
    expect(enriched[2].hasFullText, isFalse);
  });
}
