import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:material_ui/material_ui.dart';
import 'package:quanta_app/data/services/context_benchmark.dart';
import 'package:quanta_app/data/services/github_report.dart';
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/data/services/web_search.dart';
import 'package:quanta_app/domain/models/app_language.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:quanta_app/domain/models/exposure_policy.dart';
import 'package:quanta_app/ui/core/quanta_theme.dart';
import 'package:quanta_app/ui/features/bench/bench_sheet.dart';
import 'package:quanta_app/ui/features/chat/chat_screen.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';
import 'package:quanta_app/ui/features/models/engine_sheet.dart';
import 'package:quanta_app/ui/features/settings/settings_sheet.dart';
import 'package:shared_preferences/shared_preferences.dart';

class _ScriptedLlama extends LlamaClient {
  final List<Map<String, dynamic>> sentBodies = [];
  final List<List<ChatStreamEvent>> queuedStreams = [];
  bool failNext = false;
  BenchResult? benchResult;
  EngineTelemetry? telemetry;

  @override
  Future<List<ServedModel>> fetchModels(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 6),
  }) async => const [ServedModel(id: 'Qwen4-35B-A3B-Tarkh.tarkh', isLlamaCpp: true)];

  @override
  Future<LlamaCapabilities?> fetchLlamaCapabilities(
    ExposurePolicy policy,
    String apiKey,
  ) async => const LlamaCapabilities(contextSize: 4096);

  @override
  Future<EngineTelemetry?> fetchTelemetry(
    ExposurePolicy policy,
    String apiKey,
  ) async => telemetry;

  @override
  Future<BenchResult> measureThroughput({
    required ExposurePolicy policy,
    required ChatSettings settings,
    required int benchTokens,
    LlamaCapabilities? capabilities,
  }) async =>
      benchResult ??
      const BenchResult(
        tokensPerSecond: 22.5,
        tokens: 96,
        elapsedSeconds: 4.26,
        prefillTokensPerSecond: 145.0,
        ttftMs: 420.0,
        prefillMs: 420.0,
        decodeMs: 4266.7,
        promptTokens: 512,
        cachedPromptTokens: 128,
        specAccPct: 67.5,
        specMeanLen: 2.4,
      );

  @override
  Stream<ChatStreamEvent> streamCompletion({
    required ExposurePolicy policy,
    required String apiKey,
    required Map<String, dynamic> body,
    required http.Client requestClient,
  }) async* {
    sentBodies.add(Map<String, dynamic>.from(body));
    if (failNext) {
      failNext = false;
      throw const LlamaException('Engine temporarily unavailable');
    }
    final events = queuedStreams.isNotEmpty
        ? queuedStreams.removeAt(0)
        : const [ChatStreamEvent(contentDelta: 'OK')];
    for (final ev in events) {
      yield ev;
    }
  }
}

class _StubNative extends NativeEngine {
  _StubNative({
    this.isAvailable = false,
    this.models = const [],
    List<EngineMemory>? memorySequence,
  }) : _memorySequence = memorySequence ?? const [];

  final bool isAvailable;
  final List<LocalModel> models;
  final List<EngineMemory> _memorySequence;
  int _memoryReadIndex = 0;
  final List<String> openedUrls = [];
  final List<({String title, String body})> notifications = [];
  int permissionRequests = 0;

  @override
  Future<DeviceCalibration> calibrate() async => (
        totalCpus: 8,
        fastCpus: 6,
        bestThreads: 6,
        peakCpuGbs: 48.0,
        gpuName: 'Adreno 750',
        gpuVulkan: true,
        gpuUma: true,
        gpuB32Speedup: 2.1,
        recommendGpuPrefill: false,
        memTotalMib: 11800,
        memAvailMib: 6100,
        recommendCtx: 32768,
        recommendKvHot: 16384,
      );

  @override
  Future<bool> requestNotificationPermission() async {
    permissionRequests++;
    return true;
  }

  @override
  Future<bool> showResearchReadyNotification({
    required String title,
    required String body,
  }) async {
    notifications.add((title: title, body: body));
    return true;
  }

  @override
  Future<bool> available() async => isAvailable;

  @override
  Future<String?> chatDirectory() async => null;

  @override
  Future<void> setLanguage(AppLanguage language) async {}

  @override
  Future<List<LocalModel>> list() async => models;

  @override
  Future<EngineMemory> memory() async {
    if (_memorySequence.isNotEmpty) {
      final idx = _memoryReadIndex < _memorySequence.length
          ? _memoryReadIndex++
          : _memorySequence.length - 1;
      return _memorySequence[idx];
    }
    return const EngineMemory(
      available: 6 * 1073741824,
      total: 12 * 1073741824,
      model: null,
      kind: null,
      loaded: false,
      optimized: true,
      cacheBytes: 0,
      cacheLimit: 0,
      thermalStatus: 0,
      thermalHeadroom: 0.9,
      ignoringBatteryOptimizations: true,
      quantaCoreIsa: 'i8mm',
      swapUsed: 0,
      vkLockedMib: 0,
      batteryWatts: 3.1,
      batteryTempC: 33.4,
    );
  }

  @override
  Future<StorageStats?> storageStats() async => null;

  @override
  Future<RemoteBridgeStatus> bridgeStatus() async => const RemoteBridgeStatus();

  @override
  Future<RemoteBridgeStatus> setAutoUnloadOnExit(bool enabled) async =>
      const RemoteBridgeStatus();

  @override
  Future<String?> getInitialDeepLink() async => null;

  @override
  Future<ModelDirectories?> modelDirectories() async => null;

  @override
  Future<PeerTunnelStatus> peerTunnelStatus() async => const PeerTunnelStatus();

  @override
  void onImportProgress(ValueChanged<ImportProgress>? listener) {}

  @override
  void onBundleDownloadProgress(
    ValueChanged<BundleDownloadProgress>? listener,
  ) {}

  @override
  void onAppResumed(VoidCallback? listener) {}

  @override
  void onContinuityEvents({
    ValueChanged<String>? onRemoteShutdown,
    ValueChanged<RemoteBridgeStatus>? onBridgeChanged,
    ValueChanged<String>? onDeepLink,
    ValueChanged<IncomingPairingRequest>? onPairingRequest,
  }) {}

  @override
  Future<bool> openUrl(String url) async {
    openedUrls.add(url);
    return true;
  }

  @override
  Future<void> keepAwake(bool enabled) async {}

  @override
  Future<void> stop() async {}
}

String _ddgHtmlWithCount(int count, {String prefix = 'ddg'}) {
  final buf = StringBuffer('<div class="results">');
  for (var i = 1; i <= count; i++) {
    buf.write('''
      <div class="result results_links">
        <a class="result__a" href="https://$prefix$i.example.org/post-$i">$prefix Result $i</a>
        <div class="result__snippet">Snippet for $prefix result number $i about mobile AI.</div>
      </div>
    ''');
  }
  buf.write('</div>');
  return buf.toString();
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('1. Federated Multi-Source Web Search & Deep Reader', () {
    test('parses SearXNG JSON, Hacker News, GitHub, StackExchange & arXiv Atom', () {
      const searxJson = '''
      {
        "results": [
          {
            "title": "Tarkh ARM64 Engine",
            "url": "https://searx-hit.example.com/tarkh",
            "content": "<b>NEON i8mm</b> quantization with BinKV-Q4.",
            "engine": "brave"
          },
          {
            "title": "Duplicate URL",
            "url": "https://www.searx-hit.example.com/tarkh/?utm_source=test",
            "content": "Should be deduplicated.",
            "engine": "google"
          }
        ]
      }
      ''';
      final searx = WebSearchService.parseSearxngJson(searxJson);
      expect(searx, hasLength(1));
      expect(searx.single.title, 'Tarkh ARM64 Engine');
      expect(searx.single.source, 'searxng:brave');
      expect(searx.single.snippet, 'NEON i8mm quantization with BinKV-Q4.');

      const hnJson = '''
      {
        "hits": [
          {
            "objectID": "42001",
            "title": "Running 35B MoE LLMs on Snapdragon 8 Gen 3",
            "url": "https://blog.example.dev/qwen4-mobile",
            "points": 412,
            "num_comments": 128
          },
          {
            "objectID": "42002",
            "title": "Ask HN: Best local LLM quantization?",
            "url": "",
            "points": 95,
            "num_comments": 44,
            "story_text": "Looking for low-RAM ARM64 options."
          }
        ]
      }
      ''';
      final hn = WebSearchService.parseHackerNewsJson(hnJson);
      expect(hn, hasLength(2));
      expect(hn[0].source, 'hn');
      expect(hn[0].snippet, contains('412 pts'));
      expect(hn[1].url, 'https://news.ycombinator.com/item?id=42002');
      expect(hn[1].snippet, contains('low-RAM ARM64'));

      const ghJson = '''
      {
        "items": [
          {
            "full_name": "RubenTorney/tarkh",
            "html_url": "https://github.com/RubenTorney/tarkh",
            "description": "Zero-swap ARM64 local LLM engine",
            "stargazers_count": 2048,
            "language": "C++"
          }
        ]
      }
      ''';
      final gh = WebSearchService.parseGitHubSearchJson(ghJson);
      expect(gh, hasLength(1));
      expect(gh.single.title, 'RubenTorney/tarkh — GitHub');
      expect(gh.single.source, 'github');
      expect(gh.single.snippet, contains('★ 2048'));

      const seJson = '''
      {
        "items": [
          {
            "title": "How to fix Flutter RenderFlex overflow?",
            "link": "https://stackoverflow.com/questions/12345/renderflex",
            "score": 87,
            "answer_count": 5,
            "is_answered": true,
            "tags": ["flutter", "dart"]
          }
        ]
      }
      ''';
      final se = WebSearchService.parseStackExchangeJson(seJson);
      expect(se, hasLength(1));
      expect(se.single.source, 'stackexchange');
      expect(se.single.snippet, contains('score 87'));
      expect(se.single.snippet, contains('[flutter, dart]'));

      const arxivXml = '''
      <?xml version="1.0" encoding="UTF-8"?>
      <feed xmlns="http://www.w3.org/2005/Atom">
        <entry>
          <id>http://arxiv.org/abs/2601.12345v1</id>
          <published>2026-01-15T10:00:00Z</published>
          <title>  BinKV-Q4: Sub-Bit Rotated Key-Value Compression for 256K Context  </title>
          <summary>We introduce BinKV-Q4, a rotated 1-bit prescoring attention mechanism achieving 100% needle recall at 256K tokens on mobile ARM64 devices with 1.1 GiB DRAM footprint.</summary>
        </entry>
      </feed>
      ''';
      final arxiv = WebSearchService.parseArxivAtomXml(arxivXml);
      expect(arxiv, hasLength(1));
      expect(arxiv.single.source, 'arxiv');
      expect(arxiv.single.url, 'https://arxiv.org/abs/2601.12345v1');
      expect(arxiv.single.title, contains('BinKV-Q4'));
      expect(arxiv.single.snippet, contains('2026-01-15'));
    });

    test('extractReadableText strips nav/header/footer/aside/script/style and prefers article', () {
      final longParagraph = List.filled(
        20,
        'Tarkh achieves zero-swap ARM64 inference using NEON i8mm dot-product kernels and UFS KV caching.',
      ).join(' ');
      final html = '''
      <html>
        <head>
          <style>.hidden { display: none; }</style>
          <script>console.log("tracking-script-noise");</script>
        </head>
        <body>
          <header><nav>HOME ABOUT LOGIN COOKIE BANNER</nav></header>
          <aside>SIDEBAR AD BUY NOW</aside>
          <article>
            <h1>Tarkh v2.0 Architecture</h1>
            <p>$longParagraph</p>
          </article>
          <footer>COPYRIGHT 2026 FOOTER NOISE</footer>
        </body>
      </html>
      ''';
      final extracted = WebSearchService.extractReadableText(html, maxChars: 2000);
      expect(extracted, contains('Tarkh v2.0 Architecture'));
      expect(extracted, contains('NEON i8mm dot-product kernels'));
      expect(extracted, isNot(contains('COOKIE BANNER')));
      expect(extracted, isNot(contains('SIDEBAR AD')));
      expect(extracted, isNot(contains('FOOTER NOISE')));
      expect(extracted, isNot(contains('tracking-script-noise')));
      expect(extracted.length, inInclusiveRange(1500, 2005));
    });

    test('federated Quick Search returns 8 deduplicated sources (>4) and enriches top 3 full pages', () async {
      final fetchedHosts = <String>[];
      final mockClient = MockClient((req) async {
        fetchedHosts.add(req.url.host);
        if (req.url.host == 'html.duckduckgo.com') {
          return http.Response(_ddgHtmlWithCount(8), 200);
        }
        if (req.url.host == 'searx.local') {
          return http.Response(
            jsonEncode({
              'results': [
                {
                  'title': 'SearXNG Deep Result',
                  'url': 'https://searx-unique.example.org/spec',
                  'content': 'Independent SearXNG snippet.',
                  'engine': 'qwant',
                },
              ],
            }),
            200,
          );
        }
        if (req.url.host == 'hn.algolia.com') {
          return http.Response(
            jsonEncode({
              'hits': [
                {
                  'objectID': '9001',
                  'title': 'HN AI Benchmark Discussion',
                  'url': 'https://hn-hit.example.org/bench',
                  'points': 310,
                  'num_comments': 80,
                },
              ],
            }),
            200,
          );
        }
        if (req.url.host == 'export.arxiv.org') {
          return http.Response(
            '<feed><entry><id>http://arxiv.org/abs/2602.00001</id>'
            '<published>2026-02-01T00:00:00Z</published>'
            '<title>Mobile Quantization Paper</title>'
            '<summary>Detailed quantization methodology for mobile transformers.</summary>'
            '</entry></feed>',
            200,
          );
        }
        if (req.url.host.endsWith('.example.org')) {
          final articleText = List.filled(
            18,
            'Deep reader full article text from ${req.url.host} verifying rich page extraction.',
          ).join(' ');
          return http.Response(
            '<html><body><nav>Nav Noise</nav><article><p>$articleText</p></article></body></html>',
            200,
            headers: {'content-type': 'text/html; charset=utf-8'},
          );
        }
        return http.Response('{}', 200);
      });

      final service = WebSearchService(client: mockClient);
      final results = await service.searchFederated(
        'Qwen4 AI quantization paper benchmark 2026',
        language: AppLanguage.en,
        searxngUrl: 'https://searx.local',
        deepResearch: false,
      );

      expect(results.length, 8);
      expect(fetchedHosts, contains('html.duckduckgo.com'));
      expect(fetchedHosts, contains('searx.local'));
      expect(fetchedHosts, contains('hn.algolia.com'));
      expect(fetchedHosts, contains('export.arxiv.org'));
      // Top 3 readable pages received full-page readability extraction (> 1,000 chars each).
      final deepRead = results.where((r) => r.hasFullText).toList();
      expect(deepRead.length, greaterThanOrEqualTo(3));
      expect(deepRead.first.fullText, isNot(contains('Nav Noise')));
      expect(deepRead.first.fullText!.length, greaterThan(1000));
    });

    test('Deep Research multi-query loop gathers 12-16 deduplicated sources and injects structured context', () async {
      final queriedUrls = <Uri>[];
      final mockClient = MockClient((req) async {
        queriedUrls.add(req.url);
        if (req.url.host == 'html.duckduckgo.com') {
          final q = (req.url.queryParameters['q'] ?? '').hashCode.abs() % 999;
          return http.Response(_ddgHtmlWithCount(6, prefix: 'q$q-site'), 200);
        }
        if (req.url.host == 'hn.algolia.com') {
          final q = (req.url.queryParameters['q'] ?? '').hashCode.abs() % 999;
          return http.Response(
            jsonEncode({
              'hits': [
                for (var i = 1; i <= 3; i++)
                  {
                    'objectID': '$q$i',
                    'title': 'HN Thread $q-$i',
                    'url': 'https://hn-$q-$i.example.org/story',
                    'points': 100 + i,
                    'num_comments': 20 + i,
                  },
              ],
            }),
            200,
          );
        }
        if (req.url.host == 'api.github.com') {
          return http.Response(
            jsonEncode({
              'items': [
                {
                  'full_name': 'org/binkv-q4',
                  'html_url': 'https://github.com/org/binkv-q4',
                  'description': 'Fast KV cache quantization',
                  'stargazers_count': 512,
                  'language': 'C++',
                },
              ],
            }),
            200,
          );
        }
        if (req.url.host == 'export.arxiv.org') {
          return http.Response(
            '<feed><entry><id>http://arxiv.org/abs/2603.77777</id>'
            '<published>2026-03-10T00:00:00Z</published>'
            '<title>Efficient 256K Mobile Context</title>'
            '<summary>${List.filled(6, 'Arxiv paper abstract detailing 256K UFS paged KV cache.').join(' ')}</summary>'
            '</entry></feed>',
            200,
          );
        }
        if (req.url.host.endsWith('.example.org')) {
          final articleBody = List.filled(
            24,
            'Long verified deep-research article paragraph from ${req.url.host} on mobile LLM context.',
          ).join(' ');
          return http.Response(
            '<html><body><main><p>$articleBody</p></main></body></html>',
            200,
            headers: {'content-type': 'text/html'},
          );
        }
        return http.Response('{}', 200);
      });

      SharedPreferences.setMockInitialValues({});
      final llama = _ScriptedLlama()
        ..queuedStreams.addAll([
          // Query planner LLM turn returns 3 complementary JSON sub-queries
          const [
            ChatStreamEvent(
              contentDelta:
                  '["Qwen4 256K KV cache mobile", "BinKV-Q4 quantization paper", "ARM64 local LLM UFS spill benchmark"]',
            ),
          ],
          // Main synthesis answer
          const [
            ChatStreamEvent(
              contentDelta: 'Deep synthesis citing [1], [2], and [12].',
            ),
          ],
        ]);

      final vm = ChatViewModel(
        client: llama,
        prefsStore: PrefsStore(),
        nativeEngine: _StubNative(),
        webSearchService: WebSearchService(client: mockClient),
      );
      addTearDown(vm.dispose);
      await vm.init();
      vm.updateSettings(
        vm.settings.copyWith(
          useEmbedded: false,
          host: '127.0.0.1',
          port: 8080,
          contextSize: 32768,
          language: AppLanguage.fr,
          webSearch: true,
          deepResearch: true,
          think: false,
        ),
      );

      final ok = await vm.sendMessage(
        'Analyse complète de BinKV-Q4 et du contexte 256K sur mobile ARM64',
      );
      expect(ok, isTrue);

      // Should have 2 LLM calls: 1 query-planner + 1 final synthesis
      expect(llama.sentBodies.length, 2);
      final assistantMsg = vm.messages.last;
      expect(assistantMsg.webSources.length, inInclusiveRange(12, 16));
      expect(
        assistantMsg.webSources.where((s) => s.hasFullText).length,
        greaterThanOrEqualTo(5),
      );

      // Context injected into final prompt must use [Deep Research — N sources] header
      final finalUserContent =
          ((llama.sentBodies.last['messages'] as List).last as Map)['content']
              as String;
      expect(
        finalUserContent,
        contains('[Deep Research — ${assistantMsg.webSources.length} sources'),
      );
      expect(finalUserContent, contains('[1]'));
      expect(finalUserContent, contains('[12]'));
    });
  });

  group('2. Conversation Auto-Compaction & Manual Compaction', () {
    test('auto-compacts at >=80% context fill before sending new turn and preserves last 2 turns verbatim', () async {
      SharedPreferences.setMockInitialValues({});
      final llama = _ScriptedLlama();
      final vm = ChatViewModel(
        client: llama,
        prefsStore: PrefsStore(),
        nativeEngine: _StubNative(),
      );
      addTearDown(vm.dispose);
      await vm.init();
      vm.updateSettings(
        vm.settings.copyWith(
          useEmbedded: false,
          host: '127.0.0.1',
          port: 8080,
          contextSize: 4096,
          language: AppLanguage.fr,
          autoCompact: true,
          webSearch: false,
          think: false,
        ),
      );

      // Populate 4 turns (8 messages) where turn 4 reports promptTokens=3400 (>83% of 4096!)
      for (var t = 1; t <= 4; t++) {
        llama.queuedStreams.add([
          ChatStreamEvent(
            contentDelta:
                'Réponse tour $t concernant `EngineProcess.kt` et le module `compactConversation` (${'x' * 120}).',
            promptTokens: t == 4 ? 3400 : 400 * t,
            tokens: 120,
          ),
        ]);
        await vm.sendMessage(
          'Question tour $t sur lib/ui/features/chat/chat_view_model.dart (${'q' * 80})',
        );
      }

      expect(vm.messages.length, 8);
      expect(vm.contextUsageRatio, greaterThanOrEqualTo(0.80));
      final ratioBefore = vm.contextUsageRatio;

      // Next sendMessage must trigger automatic compaction FIRST (1 summary call + 1 real turn call)
      llama.queuedStreams.addAll([
        const [
          ChatStreamEvent(
            contentDelta:
                '- Fichiers : `EngineProcess.kt`, `chat_view_model.dart`\n- Décision : activer compaction auto à 80%.',
          ),
        ],
        const [
          ChatStreamEvent(
            contentDelta: 'Suite fluide après compaction.',
            promptTokens: 620,
            tokens: 20,
          ),
        ],
      ]);

      final sent = await vm.sendMessage('Tour 5 après dépassement 80%');
      expect(sent, isTrue);

      // Expected messages: 1 compacted summary + 4 kept recent (turns 3 & 4) + 2 new (turn 5) = 7
      expect(vm.messages.length, 7);
      expect(vm.messages.first.isCompacted, isTrue);
      expect(vm.messages.first.text, startsWith('[Mémoire compactée]'));
      expect(vm.messages.first.text, contains('EngineProcess.kt'));
      // Last 2 turns prior to turn 5 (turns 3 & 4) preserved verbatim!
      expect(vm.messages[1].text, contains('Question tour 3'));
      expect(vm.messages[2].text, contains('Réponse tour 3'));
      expect(vm.messages[3].text, contains('Question tour 4'));
      expect(vm.messages[4].text, contains('Réponse tour 4'));
      expect(vm.messages[5].text, 'Tour 5 après dépassement 80%');
      expect(vm.contextUsageRatio, lessThan(ratioBefore * 0.5));
      expect(vm.consumeCompactionNotice(), contains('Contexte compacté · -'));
    });

    test('manual compactConversation falls back cleanly to deterministic extractive summary when engine fails', () async {
      SharedPreferences.setMockInitialValues({});
      final llama = _ScriptedLlama();
      final vm = ChatViewModel(
        client: llama,
        prefsStore: PrefsStore(),
        nativeEngine: _StubNative(),
      );
      addTearDown(vm.dispose);
      await vm.init();
      vm.updateSettings(
        vm.settings.copyWith(
          useEmbedded: false,
          host: '127.0.0.1',
          port: 8080,
          contextSize: 4096,
          language: AppLanguage.en,
          autoCompact: false,
          webSearch: false,
          think: false,
        ),
      );

      for (var t = 1; t <= 3; t++) {
        llama.queuedStreams.add([
          ChatStreamEvent(
            contentDelta:
                'Updated `web_search.dart` with `extractReadableText` in turn $t.',
            promptTokens: t == 3 ? 3300 : 800 * t,
            tokens: 150,
          ),
        ]);
        await vm.sendMessage('Modify web_search.dart for turn $t');
      }
      expect(vm.canCompactConversation, isTrue);

      // Force LLM error during manual compaction -> deterministic extractive summary must succeed!
      llama.failNext = true;
      final ok = await vm.compactConversation();
      expect(ok, isTrue);
      expect(vm.messages.length, 5); // 1 compacted + 4 kept recent (last 2 turns)
      expect(vm.messages.first.isCompacted, isTrue);
      expect(vm.messages.first.text, startsWith('[Compacted Context]'));
      expect(vm.messages.first.text, contains('web_search.dart'));
      expect(vm.messages.first.text, contains('extractReadableText'));
      expect(vm.messages[1].text, contains('turn 2'));
      expect(vm.messages[3].text, contains('turn 3'));
      expect(vm.contextUsageRatio, lessThan(0.25));
      expect(vm.consumeCompactionNotice(), contains('Context compacted · -'));
    });
  });

  group('3. 256K Context Support & Preferences Persistence', () {
    test('PrefsStore persists deepResearch, searxngUrl, autoCompact & 256K contextSize', () async {
      SharedPreferences.setMockInitialValues({});
      final store = PrefsStore();
      final defaults = await store.load();
      expect(defaults.deepResearch, isFalse);
      expect(defaults.searxngUrl, isEmpty);
      expect(defaults.autoCompact, isTrue);

      await store.save(
        defaults.copyWith(
          contextSize: 262144,
          deepResearch: true,
          searxngUrl: 'https://searx.tarkh.local',
          autoCompact: false,
        ),
      );
      final reloaded = await store.load();
      expect(reloaded.contextSize, 262144);
      expect(reloaded.deepResearch, isTrue);
      expect(reloaded.searxngUrl, 'https://searx.tarkh.local');
      expect(reloaded.autoCompact, isFalse);
    });

    test('KvRamBudget unlocks 256K with UFS spill flag on Qwen4 and MiniCPM5', () {
      final q4 = KvRamBudget.compute(
        deviceTotalRamMb: 12288,
        modelName: 'Qwen4-35B-A3B-Tarkh-v2.tarkh',
        modelFileBytes: 9800 * 1024 * 1024,
        kvCacheFormat: KvCacheFormat.q8,
        isAndroid: true,
      );
      expect(q4.supportsUfsSpill, isTrue);
      expect(q4.maxAllowedCtx, 262144);
      expect(q4.usesUfsSpill(262144), isTrue);

      final cpm5 = KvRamBudget.compute(
        deviceTotalRamMb: 12288,
        modelName: 'MiniCPM5-15B-A2.5B-Tarkh.tarkh',
        modelFileBytes: 5200 * 1024 * 1024,
        kvCacheFormat: KvCacheFormat.q8,
        isAndroid: true,
      );
      expect(cpm5.supportsUfsSpill, isTrue);
      expect(cpm5.maxAllowedCtx, 262144);
    });
  });

  group('4. Privacy-Safe GitHub Benchmark & Bug Reporting', () {
    test('generates tarkh-bench-report-v2 JSON & GitHub Issue URIs with full thermal/battery/cache/cpu_freqs and zero PII leaks', () {
      final jsonStr = GitHubReportService.buildBenchmarkReportJson(
        device: "Ruben's iPhone SM-S928B (192.168.1.42) aa:bb:cc:dd:ee:ff serial=SN99887766",
        os: 'android',
        ramTotalMib: 11800,
        ramAvailMib: 6100,
        isa: 'i8mm',
        modelBasename: '/storage/emulated/0/Android/media/dev.quanta/Qwen4-35B-A3B.tarkh',
        drafterBasename: '/data/user/0/qwen4-dflash2-q4.pack',
        useGpuPrefill: false,
        threads: 6,
        contextSize: 131072,
        prefillTps: 148.42,
        decodeTps: 24.85,
        ttftMs: 412.6,
        prefillMs: 412.6,
        decodeMs: 2575.5,
        specAccPct: 68.4,
        specMeanLen: 2.35,
        tempC: 36.4,
        tempStartC: 33.1,
        tempPeakC: 36.8,
        tempEndC: 36.4,
        cpuDieTempC: 78.4,
        thermalStatusPeak: 2,
        batteryPctStart: 88,
        batteryPctEnd: 86,
        batteryPct: 86,
        isCharging: false,
        batteryWatts: 4.25,
        cpuMaxCapStartMhz: 3398,
        cpuMaxCapEndMhz: 2035,
        cpuCurMhz: 2035,
        deviceManufacturer: 'Samsung',
        deviceModel: 'SM-S928B',
        socModel: 'Qualcomm SM8650',
        gpuName: 'Adreno 750',
        osVersion: 'Android 15 (SDK 35)',
        cpuCores: 8,
        kvUsedTokens: 4160,
        kvMaxTokens: 131072,
        kvRamMib: 34.5,
        kvSpillMib: 12.0,
        kvPrefixCacheHitPct: 50.0,
        mflashEnabled: true,
        mflashHitPct: 91.2,
        expertPoolMib: 4096.0,
        expertPoolHitPct: 94.5,
        swapUsedMib: 0,
        contextSpans: const [
          ContextBenchResult(
            promptTokens: 4096,
            decodeTokens: 64,
            cacheHitTokens: 2048,
            prefillRate: 148.4,
            decodeRate: 24.8,
            ttftMs: 412.6,
            prefillMs: 412.6,
            decodeMs: 2580.6,
            kvRamMib: 34.5,
            kvSpillMib: 12.0,
            tempC: 35.2,
            cpuDieTempC: 76.1,
            thermalStatus: 1,
            cpuMaxFreqMhz: 3398,
            batteryPct: 87,
            specAccPct: 68.4,
            specMeanLen: 2.35,
            mflashHitPct: 91.2,
          ),
        ],
      );

      final parsed = jsonDecode(jsonStr) as Map<String, dynamic>;
      // Backward-compatible top-level summary fields
      expect(parsed['schema_version'], 'tarkh-bench-report-v2');
      expect(parsed['engine_version'], GitHubReportService.engineVersion);
      expect(parsed['app_version'], GitHubReportService.appVersion);
      expect(parsed['os'], 'android');
      expect(parsed['model_basename'], 'Qwen4-35B-A3B.tarkh');
      expect(parsed['drafter'], 'qwen4-dflash2-q4.pack');
      expect(parsed['decode_tps'], 24.85);
      expect(parsed['prefill_tps'], 148.42);
      expect(parsed['ram_total_mib'], 11800);
      expect(parsed['ctx'], 131072);

      // Structured device_profile & runtime_config
      final deviceProfile = parsed['device_profile'] as Map<String, dynamic>;
      expect(deviceProfile['manufacturer'], 'Samsung');
      expect(deviceProfile['model'], 'SM-S928B');
      expect(deviceProfile['soc'], 'Qualcomm SM8650');
      expect(deviceProfile['gpu'], 'Adreno 750');
      expect(deviceProfile['os_version'], 'Android 15 (SDK 35)');
      expect(deviceProfile['cpu_cores'], 8);

      final runtimeCfg = parsed['runtime_config'] as Map<String, dynamic>;
      expect(runtimeCfg['model_basename'], 'Qwen4-35B-A3B.tarkh');
      expect(runtimeCfg['threads'], 6);
      expect(runtimeCfg['ctx'], 131072);

      // Detailed timings & performance
      final timings = parsed['timings'] as Map<String, dynamic>;
      expect(timings['ttft_ms'], 412.6);
      expect(timings['prefill_ms'], 412.6);
      expect(timings['decode_ms'], 2575.5);
      expect(timings['ms_per_tok'], closeTo(1000.0 / 24.85, 0.02));
      expect(timings['prefill_tps'], 148.42);
      expect(timings['decode_tps'], 24.85);
      expect(timings['spec_acc_pct'], 68.4);
      expect(timings['spec_mean_len'], 2.35);

      // Thermal & battery envelope
      final thermal = parsed['thermal_profile'] as Map<String, dynamic>;
      expect(thermal['temp_start_c'], 33.1);
      expect(thermal['temp_peak_c'], 36.8);
      expect(thermal['temp_end_c'], 36.4);
      expect((thermal['battery_temp_c'] as Map)['start'], 33.1);
      expect((thermal['battery_temp_c'] as Map)['peak'], 36.8);
      expect((thermal['battery_temp_c'] as Map)['end'], 36.4);
      expect(thermal['cpu_die_temp_c'], 78.4);
      expect(thermal['thermal_status_peak'], 2);
      expect(thermal['thermal_status_label'], 'moderate');
      expect(thermal['thermal_throttled'], isTrue);
      expect(thermal['battery_pct_start'], 88);
      expect(thermal['battery_pct_end'], 86);
      expect(thermal['battery_pct'], 86);
      expect(thermal['is_charging'], isFalse);
      expect(thermal['battery_watts'], 4.25);

      // CPU frequencies & SSRM throttle detection
      final cpuFreqs = parsed['cpu_freqs'] as Map<String, dynamic>;
      expect(cpuFreqs['cpu_max_cap_start_mhz'], 3398);
      expect(cpuFreqs['cpu_max_cap_end_mhz'], 2035);
      expect(cpuFreqs['cpu_cur_mhz'], 2035);
      expect(cpuFreqs['freq_throttled'], isTrue);

      // Cache profiling (KV + MFlashKV + Expert Pool + Swap)
      final cache = parsed['cache_profile'] as Map<String, dynamic>;
      expect(cache['kv_used_tokens'], 4160);
      expect(cache['kv_max_tokens'], 131072);
      expect(cache['kv_ram_mib'], 34.5);
      expect(cache['kv_spill_mib'], 12.0);
      expect(cache['kv_prefix_cache_hit_pct'], 50.0);
      expect(cache['mflash_enabled'], isTrue);
      expect(cache['mflash_hit_pct'], 91.2);
      expect(cache['expert_pool_mib'], 4096.0);
      expect(cache['expert_pool_hit_pct'], 94.5);
      expect(cache['swap_used_mib'], 0);

      // Enriched context_spans
      final spans = parsed['context_spans'] as List<dynamic>;
      expect(spans, hasLength(1));
      final span0 = spans.first as Map<String, dynamic>;
      expect(span0['ttft_ms'], 412.6);
      expect(span0['kv_ram_mib'], 34.5);
      expect(span0['temp_c'], 35.2);
      expect(span0['thermal_status'], 1);
      expect(span0['spec_acc_pct'], 68.4);
      expect(span0['kv_prefix_cache_hit_pct'], 50.0);
      expect(span0['mflash_hit_pct'], 91.2);

      // Strict privacy invariant checks
      expect(jsonStr, isNot(contains('192.168.1.42')));
      expect(jsonStr, isNot(contains('aa:bb:cc:dd:ee:ff')));
      expect(jsonStr, isNot(contains('SN99887766')));
      expect(jsonStr, isNot(contains("Ruben's iPhone")));
      expect(jsonStr, isNot(contains('/storage/emulated/0')));
      expect(jsonStr, isNot(contains('/data/user/0')));

      final benchIssue = GitHubReportService.buildBenchmarkIssueUri(
        device: 'Samsung SM-S928B · Qualcomm SM8650 · 12 GB',
        modelBasename: '/data/local/Qwen4-35B-A3B.tarkh',
        jsonReport: jsonStr,
      );
      expect(benchIssue.uri.host, 'github.com');
      expect(benchIssue.uri.path, '/RubenTorney/tarkh/issues/new');
      expect(benchIssue.uri.queryParameters['template'], 'hardware-bench.yml');
      expect(benchIssue.uri.queryParameters['json_report'], contains('tarkh-bench-report-v2'));
      expect(benchIssue.uri.toString().length, lessThanOrEqualTo(GitHubReportService.maxUrlLength));

      // Bug report sanitizes chat content, Bearer keys, IPs, emails, serials, MACs, and caps to 30 lines
      final noisyLogs = <String>[
        for (var i = 1; i <= 40; i++) 'engine_init step=$i ok',
        'user: My secret private medical diary entry',
        '{"messages": [{"role": "user", "content": "CONFIDENTIAL CHAT LEAK"}]}',
        'Authorization: Bearer tk-supersecretkey1234567890 from 10.0.0.77 user@example.com serial=SN99887766 hostname=my-workstation.local 11-22-33-44-55-66',
        'Failed loading /data/user/0/dev.quanta.quanta_app/files/model.tarkh',
      ];
      final bugIssue = GitHubReportService.buildBugReportIssueUri(
        platform: 'Android (i8mm)',
        loadedModel: '/storage/emulated/0/models/Qwen4-35B-A3B.tarkh',
        contextSize: 262144,
        ramAvailBytes: 6 * 1073741824,
        ramTotalBytes: 12 * 1073741824,
        thermalStatus: 1,
        batteryTempC: 37.5,
        engineLogs: noisyLogs,
      );

      expect(bugIssue.uri.host, 'github.com');
      expect(bugIssue.uri.path, '/RubenTorney/tarkh/issues/new');
      expect(bugIssue.uri.queryParameters['template'], 'bug_report.yml');
      expect(
        bugIssue.uri.queryParameters['title'],
        '[Bug] Tarkh v2.3.0 - Qwen4-35B-A3B.tarkh',
      );
      expect(bugIssue.uri.queryParameters['title'], isNot(contains('\u2014')));
      final body = bugIssue.diagnosticText;
      expect(body, contains('Qwen4-35B-A3B.tarkh'));
      expect(body, contains('262144 tok'));
      expect(body, isNot(contains('secret private medical diary')));
      expect(body, isNot(contains('CONFIDENTIAL CHAT LEAK')));
      expect(body, isNot(contains('tk-supersecretkey1234567890')));
      expect(body, isNot(contains('10.0.0.77')));
      expect(body, isNot(contains('user@example.com')));
      expect(body, isNot(contains('SN99887766')));
      expect(body, isNot(contains('my-workstation.local')));
      expect(body, isNot(contains('11-22-33-44-55-66')));
      expect(body, isNot(contains('/data/user/0/')));
      expect(
        GitHubReportService.sanitizeLogLines(noisyLogs).length,
        lessThanOrEqualTo(30),
      );

      // Bug report title derives short version dynamically and falls back cleanly to v2
      expect(GitHubReportService.formatShortVersion('2.3.0+23000'), 'v2.3.0');
      expect(GitHubReportService.formatShortVersion('v2.4.1-rc.1+24101'), 'v2.4.1-rc.1');
      expect(GitHubReportService.formatShortVersion('unknown'), 'v2');
      expect(GitHubReportService.formatShortVersion(''), 'v2');
      expect(GitHubReportService.formatShortVersion(null), 'v2');

      final customVerBug = GitHubReportService.buildBugReportIssueUri(
        platform: 'Android (i8mm)',
        appVersion: '2.4.0+24000',
        loadedModel: '/data/local/MiniCPM5-15B.tarkh',
        contextSize: 32768,
      );
      expect(
        customVerBug.uri.queryParameters['title'],
        '[Bug] Tarkh v2.4.0 - MiniCPM5-15B.tarkh',
      );
      expect(customVerBug.diagnosticText, contains('`2.4.0+24000`'));

      final noModelBug = GitHubReportService.buildBugReportIssueUri(
        platform: 'Android (i8mm)',
        appVersion: '2.4.0',
        contextSize: 8192,
      );
      expect(
        noModelBug.uri.queryParameters['title'],
        '[Bug] Tarkh v2.4.0 (Android (i8mm))',
      );

      final unknownVerBug = GitHubReportService.buildBugReportIssueUri(
        platform: 'Android (i8mm)',
        appVersion: 'unknown',
        loadedModel: 'Inkling-2-Mini.tarkh',
        contextSize: 8192,
      );
      expect(
        unknownVerBug.uri.queryParameters['title'],
        '[Bug] Tarkh v2 - Inkling-2-Mini.tarkh',
      );
    });

    test('MemorySnapshot.fromMap parses anonymous Android/iOS hardware & thermal fields with safe null defaults', () {
      final minimal = MemorySnapshot.fromMap({
        'available': 4 * 1073741824,
        'total': 8 * 1073741824,
        'loaded': false,
        'optimized': true,
      });
      expect(minimal.deviceManufacturer, isNull);
      expect(minimal.deviceModel, isNull);
      expect(minimal.socModel, isNull);
      expect(minimal.osVersion, isNull);
      expect(minimal.cpuCores, isNull);
      expect(minimal.batteryPct, isNull);
      expect(minimal.isCharging, isNull);
      expect(minimal.cpuMaxFreqMhz, isNull);
      expect(minimal.cpuCurFreqMhz, isNull);
      expect(minimal.cpuDieTempC, isNull);

      final full = MemorySnapshot.fromMap({
        'available': 6 * 1073741824,
        'total': 12 * 1073741824,
        'loaded': true,
        'optimized': true,
        'thermalStatus': 1,
        'quantaCoreIsa': 'i8mm',
        'batteryWatts': 4.1,
        'batteryTempC': 34.8,
        'deviceManufacturer': 'samsung',
        'deviceModel': 'SM-S928B',
        'socModel': 'Qualcomm SM8650',
        'osVersion': 'Android 15 (SDK 35)',
        'cpuCores': 8,
        'batteryPct': 84,
        'isCharging': false,
        'cpuMaxFreqMhz': 3398,
        'cpuCurFreqMhz': 2950,
        'cpuDieTempC': 77.2,
      });
      expect(full.deviceManufacturer, 'samsung');
      expect(full.deviceModel, 'SM-S928B');
      expect(full.socModel, 'Qualcomm SM8650');
      expect(full.osVersion, 'Android 15 (SDK 35)');
      expect(full.cpuCores, 8);
      expect(full.batteryPct, 84);
      expect(full.isCharging, isFalse);
      expect(full.cpuMaxFreqMhz, 3398);
      expect(full.cpuCurFreqMhz, 2950);
      expect(full.cpuDieTempC, 77.2);
    });

    test('ChatViewModel tracks thermal/battery/CPU-cap throttling across runBenchmark & formats Android/iOS device labels', () async {
      debugDefaultTargetPlatformOverride = TargetPlatform.android;
      addTearDown(() => debugDefaultTargetPlatformOverride = null);
      SharedPreferences.setMockInitialValues({});

      final llama = _ScriptedLlama()
        ..telemetry = const EngineTelemetry(
          socName: 'Qualcomm SM8650',
          tempC: 81.5,
          powerW: 5.1,
          swapUsedMib: 0,
          kvUsedTokens: 608,
          kvMaxTokens: 4096,
          kvRamMib: 4.8,
          kvSpillMib: 0.0,
          mflashEnabled: true,
          mflashHitPct: 88.5,
          expertPoolMib: 3800.0,
          expertPoolHitPct: 92.3,
          specAccPct: 69.2,
          specMeanLen: 2.5,
        );
      final native = _StubNative(
        isAvailable: true,
        memorySequence: const [
          // init() snapshot
          EngineMemory(
            available: 7 * 1073741824,
            total: 12 * 1073741824,
            loaded: true,
            optimized: true,
            thermalStatus: 0,
            quantaCoreIsa: 'i8mm',
            batteryWatts: 3.1,
            batteryTempC: 32.0,
            deviceManufacturer: 'samsung',
            deviceModel: 'SM-S928B',
            socModel: 'Qualcomm SM8650',
            osVersion: 'Android 15 (SDK 35)',
            cpuCores: 8,
            batteryPct: 90,
            isCharging: false,
            cpuMaxFreqMhz: 3398,
            cpuCurFreqMhz: 3190,
            cpuDieTempC: 48.0,
          ),
          // runBenchmark start snapshot
          EngineMemory(
            available: 7 * 1073741824,
            total: 12 * 1073741824,
            loaded: true,
            optimized: true,
            thermalStatus: 0,
            quantaCoreIsa: 'i8mm',
            batteryWatts: 3.3,
            batteryTempC: 32.5,
            deviceManufacturer: 'samsung',
            deviceModel: 'SM-S928B',
            socModel: 'Qualcomm SM8650',
            osVersion: 'Android 15 (SDK 35)',
            cpuCores: 8,
            batteryPct: 90,
            isCharging: false,
            cpuMaxFreqMhz: 3398,
            cpuCurFreqMhz: 3398,
            cpuDieTempC: 54.0,
          ),
          // runBenchmark end snapshot (thermal throttle simulated!)
          EngineMemory(
            available: 6 * 1073741824,
            total: 12 * 1073741824,
            loaded: true,
            optimized: true,
            thermalStatus: 2,
            quantaCoreIsa: 'i8mm',
            batteryWatts: 4.9,
            batteryTempC: 37.8,
            deviceManufacturer: 'samsung',
            deviceModel: 'SM-S928B',
            socModel: 'Qualcomm SM8650',
            osVersion: 'Android 15 (SDK 35)',
            cpuCores: 8,
            batteryPct: 88,
            isCharging: false,
            cpuMaxFreqMhz: 2035,
            cpuCurFreqMhz: 2035,
            cpuDieTempC: 81.5,
          ),
        ],
      );

      final vm = ChatViewModel(
        client: llama,
        prefsStore: PrefsStore(),
        nativeEngine: native,
      );
      await vm.init();
      await vm.runCalibration();
      vm.updateSettings(vm.settings.copyWith(useEmbedded: false));
      await vm.refreshModel();
      expect(vm.canSend, isTrue);
      await vm.runBenchmark(96);

      final report = jsonDecode(vm.buildBenchmarkReportJson()) as Map<String, dynamic>;
      expect(report['schema_version'], 'tarkh-bench-report-v2');
      expect(report['decode_tps'], 22.5);
      expect(report['prefill_tps'], 145.0);
      expect(
        report['device'],
        'Samsung SM-S928B · Qualcomm SM8650 · Adreno 750 · 12 GB',
      );
      final thermal = report['thermal_profile'] as Map<String, dynamic>;
      expect(thermal['temp_start_c'], 32.5);
      expect(thermal['temp_peak_c'], 37.8);
      expect(thermal['temp_end_c'], 37.8);
      expect(thermal['battery_pct_start'], 90);
      expect(thermal['battery_pct_end'], 88);
      expect(thermal['thermal_status_peak'], 2);
      expect(thermal['thermal_throttled'], isTrue);

      final freqs = report['cpu_freqs'] as Map<String, dynamic>;
      expect(freqs['cpu_max_cap_start_mhz'], 3398);
      expect(freqs['cpu_max_cap_end_mhz'], 2035);
      expect(freqs['freq_throttled'], isTrue);

      final cache = report['cache_profile'] as Map<String, dynamic>;
      expect(cache['kv_ram_mib'], 4.8);
      expect(cache['mflash_enabled'], isTrue);
      expect(cache['mflash_hit_pct'], 88.5);
      expect(cache['expert_pool_mib'], 3800.0);
      expect(cache['expert_pool_hit_pct'], 92.3);
      expect(cache['kv_prefix_cache_hit_pct'], 25.0);

      // Also verify iOS anonymous hardware label formatting (no user name!)
      debugDefaultTargetPlatformOverride = TargetPlatform.iOS;
      final iosNative = _StubNative(
        isAvailable: false,
        memorySequence: const [
          EngineMemory(
            available: 5 * 1073741824,
            total: 8 * 1073741824,
            loaded: false,
            optimized: true,
            thermalStatus: 1,
            quantaCoreIsa: 'arm64',
            deviceManufacturer: 'Apple',
            deviceModel: 'iPhone16,2',
            osVersion: 'iOS 18.2',
            cpuCores: 6,
            batteryPct: 76,
            isCharging: true,
          ),
        ],
      );
      final iosVm = ChatViewModel(
        client: _ScriptedLlama()
          ..queuedStreams.add(const [
            ChatStreamEvent(
              contentDelta: 'Private assistant answer',
              tokensPerSecond: 19.4,
              tokens: 48,
              prefillMilliseconds: 310.0,
              prefillTokensPerSecond: 120.5,
              decodeMilliseconds: 2474.2,
              cachedPromptTokens: 64,
              promptTokens: 128,
              specAccPct: 61.0,
              specMeanLen: 2.1,
            ),
          ]),
        prefsStore: PrefsStore(),
        nativeEngine: iosNative,
      );
      await iosVm.init();
      await iosVm.refreshModel();
      await iosVm.sendMessage('My strictly private chat question');

      final iosReportStr = iosVm.buildBenchmarkReportJson();
      final iosReport = jsonDecode(iosReportStr) as Map<String, dynamic>;
      expect(iosReport['device'], 'Apple iPhone16,2 · 8 GB');
      expect(iosReport['os'], 'ios');
      // Live chat turn fallback populates timings & KV prefix hit % with ZERO prompt/chat leak!
      expect(iosReport['decode_tps'], 19.4);
      expect(iosReport['prefill_tps'], 120.5);
      expect((iosReport['timings'] as Map)['ttft_ms'], 310.0);
      expect((iosReport['cache_profile'] as Map)['kv_prefix_cache_hit_pct'], 50.0);
      expect((iosReport['thermal_profile'] as Map)['battery_pct'], 76);
      expect((iosReport['thermal_profile'] as Map)['is_charging'], isTrue);
      expect(iosReportStr, isNot(contains('My strictly private chat question')));
      expect(iosReportStr, isNot(contains('Private assistant answer')));

      final vmBug = vm.prepareBugReportGitHubIssue();
      expect(
        vmBug.uri.queryParameters['title'],
        startsWith('[Bug] Tarkh v2.3.0 - '),
      );
      expect(vmBug.uri.queryParameters['title'], isNot(contains('\u2014')));

      vm.dispose();
      iosVm.dispose();
    });
  });

  group('5. UI & Zero-Overflow Responsive QA (360x800 Studio Light & Dark)', () {
    testWidgets('ChatScreen, SettingsSheet, BenchSheet & EngineSheet (256K) render with zero overflow at 360x800', (tester) async {
      debugDefaultTargetPlatformOverride = TargetPlatform.android;
      tester.view.physicalSize = const Size(360, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        debugDefaultTargetPlatformOverride = null;
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      final overflowErrors = <FlutterErrorDetails>[];
      final prevOnError = FlutterError.onError;
      FlutterError.onError = (details) {
        if (details.exceptionAsString().contains('overflowed')) {
          overflowErrors.add(details);
        }
        prevOnError?.call(details);
      };
      addTearDown(() => FlutterError.onError = prevOnError);

      SharedPreferences.setMockInitialValues({});
      const qwen4Model = LocalModel(
        id: 'folder:Qwen4-35B-A3B/model.tarkh',
        name: 'Qwen4-35B-A3B-Tarkh.tarkh',
        bytes: 9500 * 1024 * 1024,
        isProjector: false,
        parts: 1,
        source: 'folder',
        fileName: 'model.tarkh',
        parentDir: 'Qwen4-35B-A3B',
      );
      final native = _StubNative(isAvailable: true, models: const [qwen4Model]);
      final llama = _ScriptedLlama();
      final vm = ChatViewModel(
        client: llama,
        prefsStore: PrefsStore(),
        nativeEngine: native,
      );
      addTearDown(vm.dispose);
      await vm.init();
      vm.updateSettings(
        vm.settings.copyWith(
          useEmbedded: false,
          host: '127.0.0.1',
          port: 8080,
          contextSize: 4096,
          language: AppLanguage.fr,
          deepResearch: false,
          webSearch: false,
          autoCompact: false,
          think: false,
        ),
      );

      // 1. ChatScreen at 360x800 with Deep Research toggle chip + Compact button on context bar
      for (var t = 1; t <= 3; t++) {
        llama.queuedStreams.add([
          ChatStreamEvent(
            contentDelta: 'Réponse $t sur `web_search.dart`.',
            promptTokens: t == 3 ? 3400 : 800 * t,
            tokens: 80,
          ),
        ]);
        await vm.sendMessage('Question $t');
      }
      await tester.pumpWidget(
        MaterialApp(
          locale: const Locale('fr'),
          theme: QuantaTheme.light(),
          home: ChatScreen(viewModel: vm),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('composer_deep_research_chip')), findsOneWidget);
      expect(find.byKey(const Key('context_bar_compact_btn')), findsOneWidget);
      await tester.ensureVisible(
        find.byKey(const Key('composer_deep_research_chip')),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('composer_deep_research_chip')));
      await tester.pumpAndSettle();
      expect(vm.settings.deepResearch, isTrue);

      // Tap manual Compact button in context bar -> renders compacted summary card cleanly
      llama.queuedStreams.add(const [
        ChatStreamEvent(contentDelta: '- Fichiers : `web_search.dart`\n- Résumé compacté.'),
      ]);
      await tester.tap(find.byKey(const Key('context_bar_compact_btn')));
      await tester.pumpAndSettle();
      expect(vm.isCompacting, isFalse);
      expect(vm.messages.first.isCompacted, isTrue);
      // Scroll to top of the compact 360x800 transcript so item 0 is in view.
      await tester.drag(find.byType(ListView).first, const Offset(0, 600));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('compacted_context_card')), findsOneWidget);

      // Switch contextSize to 262144 (256K) for EngineSheet check below
      vm.updateSettings(vm.settings.copyWith(contextSize: 262144));

      // 2. SettingsSheet at 360x800 Dark with Deep Research, SearXNG, Auto-Compact & GitHub actions
      await tester.pumpWidget(
        MaterialApp(
          locale: const Locale('fr'),
          theme: QuantaTheme.dark(),
          home: Scaffold(body: SettingsSheet(viewModel: vm)),
        ),
      );
      await tester.pumpAndSettle();
      await tester.scrollUntilVisible(
        find.byKey(const Key('settings_report_bug_btn')),
        250,
        scrollable: find.byType(Scrollable).first,
      );
      expect(find.byKey(const Key('settings_deep_research_switch')), findsOneWidget);
      expect(find.byKey(const Key('settings_auto_compact_switch')), findsOneWidget);
      expect(find.byKey(const Key('settings_report_bug_btn')), findsOneWidget);
      expect(find.byKey(const Key('settings_share_bench_btn')), findsOneWidget);

      // 3. BenchSheet at 360x800 Light with Share Benchmark (GitHub) button
      await tester.pumpWidget(
        MaterialApp(
          locale: const Locale('fr'),
          theme: QuantaTheme.light(),
          home: Scaffold(body: BenchSheet(viewModel: vm)),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('bench_share_github_btn')), findsOneWidget);
      await tester.tap(find.byKey(const Key('bench_share_github_btn')));
      await tester.pumpAndSettle();
      expect(native.openedUrls, isNotEmpty);
      expect(native.openedUrls.last, contains('github.com/RubenTorney/tarkh/issues/new'));
      expect(native.openedUrls.last, contains('template=hardware-bench.yml'));

      // 4. EngineSheet Advanced tab at 360x800 showing 256K UFS Spill badge
      vm.updateSettings(vm.settings.copyWith(useEmbedded: true, expertMode: true));
      await tester.pumpWidget(
        MaterialApp(
          locale: const Locale('fr'),
          theme: QuantaTheme.dark(),
          home: Scaffold(
            body: EngineSheet(
              viewModel: vm,
              initialTab: EngineHubTab.advanced,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      await tester.ensureVisible(find.byKey(const Key('load_settings_tile')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('load_settings_tile')));
      await tester.pumpAndSettle();
      await tester.ensureVisible(
        find.byKey(const Key('engine_context_dropdown')),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('engine_context_dropdown')), findsOneWidget);
      expect(find.byKey(const Key('ctx_spill_badge')), findsOneWidget);

      expect(overflowErrors, isEmpty);
    });

    test('Deep Research triggers completion notification while plain chat stays silent', () async {
      SharedPreferences.setMockInitialValues({});
      final llama = _ScriptedLlama();
      final native = _StubNative(isAvailable: true);
      final web = WebSearchService(
        client: MockClient((req) async {
          if (req.url.host.contains('wikipedia.org')) {
            return http.Response(
              '{"query":{"search":[{"title":"Snapdragon 8 Gen 3","snippet":"Snapdragon 8 Gen 3 mobile SoC."}]}}',
              200,
              headers: {'content-type': 'application/json; charset=utf-8'},
            );
          }
          return http.Response('<html><body></body></html>', 200);
        }),
      );
      final vm = ChatViewModel(
        prefsStore: PrefsStore(),
        client: llama,
        nativeEngine: native,
        webSearchService: web,
      );
      addTearDown(vm.dispose);
      await vm.init();
      vm.updateSettings(
        vm.settings.copyWith(
          useEmbedded: false,
          host: '127.0.0.1',
          port: 8080,
          language: AppLanguage.fr,
          webSearch: false,
          deepResearch: false,
          think: false,
        ),
      );

      // 1. Plain chat -> NO research notification.
      llama.queuedStreams.add(const [ChatStreamEvent(contentDelta: 'Bonjour !')]);
      await vm.sendMessage('Salut');
      expect(native.notifications, isEmpty);

      // 2. Enable Deep Research -> politely requests notification permission & notifies on completion!
      vm.updateSettings(
        vm.settings.copyWith(webSearch: true, deepResearch: true),
      );
      expect(native.permissionRequests, greaterThanOrEqualTo(1));
      llama.queuedStreams.add(const [
        ChatStreamEvent(
          contentDelta: 'Snapdragon 8 Gen 3 specs\nSnapdragon 8 Gen 3 Adreno 750 LPDDR5X',
        ),
      ]);
      llama.queuedStreams.add(const [
        ChatStreamEvent(
          contentDelta: '## Résumé\nLe **Snapdragon 8 Gen 3** offre 76.8 GB/s de bande passante LPDDR5X.',
        ),
      ]);
      await vm.sendMessage('Specs Snapdragon 8 Gen 3');
      expect(native.notifications, hasLength(1));
      expect(native.notifications.single.title, contains('Deep Research terminée'));
      expect(native.notifications.single.body, contains('Snapdragon 8 Gen 3'));
      expect(native.notifications.single.body, isNot(contains('**')));
    });
  });
}
