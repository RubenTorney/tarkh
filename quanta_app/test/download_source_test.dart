import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:material_ui/material_ui.dart';
import 'package:quanta_app/data/services/dynamic_catalog_service.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/domain/models/app_language.dart';
import 'package:quanta_app/domain/models/download_source.dart';
import 'package:quanta_app/domain/models/model_catalog.dart';
import 'package:quanta_app/ui/core/quanta_theme.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';
import 'package:quanta_app/ui/features/models/model_library_sheet.dart';
import 'package:quanta_app/ui/features/settings/settings_sheet.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  tearDown(() {
    ModelCatalog.resetDynamicModels();
  });

  group('DownloadSourceResolver - priority order & URL rewriting', () {
    test('parses all codes and defaults cleanly to auto', () {
      expect(DownloadSource.fromCode(null), DownloadSource.auto);
      expect(DownloadSource.fromCode(''), DownloadSource.auto);
      expect(DownloadSource.fromCode('auto'), DownloadSource.auto);
      expect(DownloadSource.fromCode('modelscope'), DownloadSource.modelscope);
      expect(DownloadSource.fromCode('modelscope.cn'), DownloadSource.modelscope);
      expect(DownloadSource.fromCode('hfMirror'), DownloadSource.hfMirror);
      expect(DownloadSource.fromCode('hf-mirror'), DownloadSource.hfMirror);
      expect(DownloadSource.fromCode('hf-mirror.com'), DownloadSource.hfMirror);
      expect(DownloadSource.fromCode('huggingface'), DownloadSource.huggingface);
      expect(DownloadSource.fromCode('unknown'), DownloadSource.auto);
    });

    test('computes deterministic failover order for all 4 modes + China region hint', () {
      expect(
        DownloadSourceResolver.priorityOrder(
          DownloadSource.auto,
          preferChinaMirrors: false,
        ),
        [
          DownloadSource.huggingface,
          DownloadSource.hfMirror,
          DownloadSource.modelscope,
        ],
      );
      expect(
        DownloadSourceResolver.priorityOrder(
          DownloadSource.auto,
          preferChinaMirrors: true,
        ),
        [
          DownloadSource.hfMirror,
          DownloadSource.modelscope,
          DownloadSource.huggingface,
        ],
      );
      expect(
        DownloadSourceResolver.priorityOrder(DownloadSource.modelscope),
        [
          DownloadSource.modelscope,
          DownloadSource.hfMirror,
          DownloadSource.huggingface,
        ],
      );
      expect(
        DownloadSourceResolver.priorityOrder(DownloadSource.hfMirror),
        [
          DownloadSource.hfMirror,
          DownloadSource.modelscope,
          DownloadSource.huggingface,
        ],
      );
      expect(
        DownloadSourceResolver.priorityOrder(DownloadSource.huggingface),
        [
          DownloadSource.huggingface,
          DownloadSource.hfMirror,
          DownloadSource.modelscope,
        ],
      );
    });

    test('prefers China mirrors for zh-Hans / CN / Asia/Shanghai but NOT zh-Hant', () {
      expect(
        DownloadSourceResolver.prefersChinaMirrors(language: AppLanguage.zh),
        isTrue,
      );
      expect(
        DownloadSourceResolver.prefersChinaMirrors(language: AppLanguage.zhHant),
        isFalse,
      );
      expect(
        DownloadSourceResolver.prefersChinaMirrors(
          language: AppLanguage.en,
          countryCode: 'CN',
        ),
        isTrue,
      );
      expect(
        DownloadSourceResolver.prefersChinaMirrors(
          language: AppLanguage.en,
          timeZoneName: 'Asia/Shanghai',
        ),
        isTrue,
      );
      expect(
        DownloadSourceResolver.prefersChinaMirrors(
          language: AppLanguage.en,
          countryCode: 'US',
          timeZoneName: 'America/Los_Angeles',
        ),
        isFalse,
      );
    });

    test('rewrites HuggingFace, hf-mirror, and ModelScope direct file URLs idempotently', () {
      const hfUrl =
          'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Tarkh-v2.tarkh';

      final msOrder = DownloadSourceResolver.resolveCandidates(
        hfUrl,
        preference: DownloadSource.modelscope,
      );
      expect(msOrder.map((c) => c.source).toList(), [
        DownloadSource.modelscope,
        DownloadSource.hfMirror,
        DownloadSource.huggingface,
      ]);
      expect(
        msOrder[0].url,
        'https://www.modelscope.cn/models/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/master/Qwen4-35B-A3B-Tarkh-v2.tarkh',
      );
      expect(
        msOrder[1].url,
        'https://hf-mirror.com/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Tarkh-v2.tarkh',
      );
      expect(msOrder[2].url, hfUrl);
      expect(msOrder[0].repoKey, 'RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2');

      // Re-resolving from an already-rewritten ModelScope URL is idempotent and maps master -> main for HF.
      final roundTrip = DownloadSourceResolver.resolveCandidates(
        msOrder[0].url,
        preference: DownloadSource.huggingface,
      );
      expect(roundTrip[0].url, hfUrl);
      expect(roundTrip[1].url, msOrder[1].url);
      expect(roundTrip[2].url, msOrder[0].url);
    });

    test('passes non-hub URLs through unchanged as direct candidates', () {
      const localUrl = 'http://127.0.0.1:18080/model.tarkh';
      final cands = DownloadSourceResolver.resolveCandidates(
        localUrl,
        preference: DownloadSource.modelscope,
      );
      expect(cands.length, 1);
      expect(cands.single.url, localUrl);
      expect(cands.single.isDirect, isTrue);
      expect(cands.single.sourceCode, 'direct');
    });

    test('rewrites browser search & repo URLs for hf-mirror and ModelScope', () {
      const searchUrl =
          'https://huggingface.co/models?search=gemma-4-E2B+GGUF&sort=downloads';
      expect(
        DownloadSourceResolver.resolveBrowserUrl(
          searchUrl,
          preference: DownloadSource.hfMirror,
        ),
        'https://hf-mirror.com/models?search=gemma-4-E2B+GGUF&sort=downloads',
      );
      expect(
        DownloadSourceResolver.resolveBrowserUrl(
          searchUrl,
          preference: DownloadSource.modelscope,
        ),
        'https://www.modelscope.cn/models?name=gemma-4-E2B+GGUF',
      );
      expect(
        DownloadSourceResolver.resolveBrowserUrl(
          'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF',
          preference: DownloadSource.modelscope,
        ),
        'https://www.modelscope.cn/models/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF',
      );
    });
  });

  group('PrefsStore & NativeEngine IPC - downloadSource persistence & activeSource', () {
    test('persists all 4 DownloadSource values and defaults to auto', () async {
      SharedPreferences.setMockInitialValues({});
      final store = PrefsStore();
      final initial = await store.load();
      expect(initial.downloadSource, DownloadSource.auto);

      for (final src in DownloadSource.values) {
        await store.save(initial.copyWith(downloadSource: src));
        final reloaded = await store.load();
        expect(reloaded.downloadSource, src);
      }
    });

    test('sends downloadSource to Android channel and parses activeSource in progress events', () async {
      const channel = MethodChannel('dev.quanta/test_dl_source');
      final messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      final recorded = <MethodCall>[];
      messenger.setMockMethodCallHandler(channel, (call) async {
        recorded.add(call);
        if (call.method == 'downloadBundle') {
          return {'ok': true, 'downloadedCount': 1, 'totalBytes': 1024};
        }
        if (call.method == 'activeDownloadProgress') {
          return {
            'active': true,
            'modelId': 'qwen4_35b_tarkh_v2',
            'fileIndex': 1,
            'fileCount': 3,
            'fileName': 'Qwen4-35B-A3B-Tarkh-v2.tarkh',
            'fileBytes': 512,
            'fileTotal': 1024,
            'overallFraction': 0.25,
            'resumedBytes': 0,
            'activeSource': 'hfMirror',
          };
        }
        return null;
      });
      addTearDown(() => messenger.setMockMethodCallHandler(channel, null));

      final engine = NativeEngine(channel: channel);
      await engine.setDownloadSource(DownloadSource.modelscope);
      await engine.downloadBundle(
        modelId: 'qwen4_35b_tarkh_v2',
        modelName: 'Qwen4',
        downloadSource: DownloadSource.hfMirror,
        files: const [
          (
            fileName: 'Qwen4-35B-A3B-Tarkh-v2.tarkh',
            url:
                'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/Qwen4-35B-A3B-Tarkh-v2.tarkh',
            expectedBytes: 1024,
          ),
        ],
      );

      expect(recorded[0].method, 'downloadSource');
      expect(recorded[0].arguments, 'modelscope');
      expect(recorded[1].method, 'downloadBundle');
      final args = recorded[1].arguments as Map;
      expect(args['downloadSource'], 'hfMirror');

      BundleDownloadProgress? received;
      engine.onBundleDownloadProgress((p) => received = p);
      await messenger.handlePlatformMessage(
        channel.name,
        const StandardMethodCodec().encodeMethodCall(
          const MethodCall('bundleDownloadProgress', {
            'active': true,
            'modelId': 'qwen4_35b_tarkh_v2',
            'fileIndex': 1,
            'fileCount': 2,
            'fileName': 'Qwen4-35B-A3B-Tarkh-v2.tarkh',
            'fileBytes': 500,
            'fileTotal': 1000,
            'overallFraction': 0.5,
            'resumedBytes': 0,
            'activeSource': 'modelscope',
          }),
        ),
        (_) {},
      );
      expect(received?.activeSource, 'modelscope');
    });
  });

  group('DynamicCatalogService - mirror preference & 404 failover', () {
    test('tries ModelScope first when selected, falls back cleanly on 404 to hf-mirror.com', () async {
      SharedPreferences.setMockInitialValues({});
      final rawBytes = Uint8List.fromList(
        File('../catalog/tarkh-catalog-v2.json').readAsBytesSync(),
      );
      final sigHex =
          File('../catalog/tarkh-catalog-v2.sig').readAsStringSync().trim();

      final attemptedHosts = <String>[];
      final client = MockClient((req) async {
        attemptedHosts.add(req.url.host);
        if (req.url.host == 'www.modelscope.cn') {
          return http.Response('not found', 404);
        }
        if (req.url.host == 'hf-mirror.com') {
          if (req.url.toString().endsWith('.json')) {
            return http.Response.bytes(rawBytes, 200);
          }
          return http.Response(sigHex, 200);
        }
        return http.Response('unreachable', 503);
      });

      final svc = DynamicCatalogService(httpClient: client);
      final res = await svc.fetchCatalog(
        forceRefresh: true,
        downloadSource: DownloadSource.modelscope,
      );
      expect(res.source, DynamicCatalogSource.networkMirror);
      expect(res.activeDownloadSource, 'hfMirror');
      expect(res.models, isNotEmpty);
      expect(attemptedHosts.first, 'www.modelscope.cn');
      expect(attemptedHosts, contains('hf-mirror.com'));
      expect(attemptedHosts, isNot(contains('raw.githubusercontent.com')));
    });

    test('auto mode with China hint prioritizes hf-mirror.com before GitHub raw', () async {
      SharedPreferences.setMockInitialValues({});
      final rawBytes = Uint8List.fromList(
        File('../catalog/tarkh-catalog-v2.json').readAsBytesSync(),
      );
      final sigHex =
          File('../catalog/tarkh-catalog-v2.sig').readAsStringSync().trim();

      final attemptedHosts = <String>[];
      final client = MockClient((req) async {
        attemptedHosts.add(req.url.host);
        if (req.url.host == 'hf-mirror.com') {
          if (req.url.toString().endsWith('.json')) {
            return http.Response.bytes(rawBytes, 200);
          }
          return http.Response(sigHex, 200);
        }
        return http.Response('blocked', 503);
      });

      final svc = DynamicCatalogService(httpClient: client);
      final res = await svc.fetchCatalog(
        forceRefresh: true,
        downloadSource: DownloadSource.auto,
        preferChinaMirrors: true,
      );
      expect(res.source, DynamicCatalogSource.networkMirror);
      expect(res.activeDownloadSource, 'hfMirror');
      expect(attemptedHosts.first, 'hf-mirror.com');
    });
  });

  group('UI - Settings selector & active download source badge', () {
    testWidgets('SettingsSheet lets user select Download source across all 4 options', (
      tester,
    ) async {
      tester.view.physicalSize = const Size(430, 932);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      SharedPreferences.setMockInitialValues({});
      final vm = ChatViewModel();
      await tester.pumpWidget(
        MaterialApp(
          theme: QuantaTheme.light(),
          home: Scaffold(
            body: SettingsSheet(viewModel: vm),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final tile = find.byKey(const Key('settings_download_source_tile'));
      await tester.scrollUntilVisible(
        tile,
        150,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.ensureVisible(tile);
      await tester.pumpAndSettle();
      expect(tile, findsOneWidget);
      expect(find.text('Auto (recommended)'), findsOneWidget);

      await tester.tap(tile);
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('download_source_option_auto')), findsOneWidget);
      expect(find.byKey(const Key('download_source_option_modelscope')), findsOneWidget);
      expect(find.byKey(const Key('download_source_option_hfMirror')), findsOneWidget);
      expect(find.byKey(const Key('download_source_option_huggingface')), findsOneWidget);

      await tester.tap(find.byKey(const Key('download_source_option_hfMirror')));
      await tester.pumpAndSettle();

      expect(vm.settings.downloadSource, DownloadSource.hfMirror);
      expect(find.text('hf-mirror.com'), findsOneWidget);
    });

    testWidgets('ModelLibrarySheet displays active download source badge and source picker chip', (
      tester,
    ) async {
      tester.view.physicalSize = const Size(430, 932);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      SharedPreferences.setMockInitialValues({});
      var selected = DownloadSource.auto;
      await tester.pumpWidget(
        MaterialApp(
          theme: QuantaTheme.dark(),
          home: Scaffold(
            body: StatefulBuilder(
              builder: (context, setState) => ModelLibrarySheet(
                memory: const EngineMemory(
                  total: 16 * 1073741824,
                  available: 11 * 1073741824,
                  loaded: false,
                  optimized: true,
                ),
                installedModels: const [],
                onOpenUrl: (_) async {},
                onDownloadBundle: (_) async {},
                onCancelBundleDownload: () {},
                downloadSource: selected,
                onDownloadSourceChanged: (next) => setState(() => selected = next),
                bundleDownloadProgress: const (
                  active: true,
                  modelId: 'qwen4_35b_tarkh_v2',
                  fileIndex: 1,
                  fileCount: 3,
                  fileName: 'Qwen4-35B-A3B-Tarkh-v2.tarkh',
                  fileBytes: 512 * 1024 * 1024,
                  fileTotal: 2 * 1073741824,
                  overallFraction: 0.25,
                  bytesPerSecond: 14.2 * 1024 * 1024,
                  etaSeconds: 120,
                  resumedBytes: 0,
                  error: null,
                  activeSource: 'hfMirror',
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pump();

      expect(find.byKey(const Key('bundle_download_source_badge')), findsWidgets);
      expect(find.text('Source: hf-mirror.com'), findsWidgets);

      final chip = find.byKey(const Key('library_download_source_chip'));
      expect(chip, findsOneWidget);
      await tester.tap(chip);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 400));

      await tester.tap(find.byKey(const Key('download_source_option_modelscope')));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 400));
      expect(selected, DownloadSource.modelscope);
      expect(find.text('ModelScope'), findsOneWidget);
    });

    test('all 14 non-EN/FR languages translate new download source strings cleanly', () {
      for (final lang in AppLanguage.values) {
        if (lang == AppLanguage.en || lang == AppLanguage.fr) continue;
        expect(
          lang.text('Download source', 'Source de téléchargement'),
          isNot('Download source'),
          reason: '${lang.code} missing Download source translation',
        );
        expect(
          lang.text('Auto (recommended)', 'Auto (recommandé)'),
          isNot('Auto (recommended)'),
          reason: '${lang.code} missing Auto (recommended) translation',
        );
        final srcLine = lang.text('Source: hf-mirror.com', 'Source : hf-mirror.com');
        expect(srcLine, contains('hf-mirror.com'));
        expect(srcLine, isNot(contains('{0}')));
      }
      expect(AppLanguage.zh.text('Download source', ''), '下载源');
      expect(AppLanguage.zh.text('Auto (recommended)', ''), '自动（推荐）');
      expect(AppLanguage.zh.text('Source: hf-mirror.com', ''), '下载源：hf-mirror.com');
    });
  });
}
