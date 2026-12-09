import 'package:flutter_test/flutter_test.dart';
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
}
