import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:material_ui/material_ui.dart';
import 'package:quanta_app/data/services/dynamic_catalog_service.dart';
import 'package:quanta_app/data/services/ed25519_verify.dart';
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/domain/models/app_language.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:quanta_app/domain/models/model_catalog.dart';
import 'package:quanta_app/ui/features/models/model_library_sheet.dart';
import 'package:shared_preferences/shared_preferences.dart';

String _toHex(Uint8List bytes) =>
    bytes.map((b) => b.toRadixString(16).padLeft(2, '0')).join();

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  tearDown(() {
    ModelCatalog.resetDynamicModels();
  });

  group('Ed25519Verifier — SHA-512 & RFC 8032 vectors', () {
    test('FIPS 180-4 SHA-512 empty and "abc" vectors', () {
      expect(
        _toHex(Ed25519Verifier.sha512(Uint8List(0))),
        'cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce'
        '47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e',
      );
      expect(
        _toHex(Ed25519Verifier.sha512(Uint8List.fromList(utf8.encode('abc')))),
        'ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a'
        '2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f',
      );
    });

    test('RFC 8032 section 7.1 TEST 1 (empty message)', () {
      const pubHex =
          'd75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a';
      const sigHex =
          'e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155'
          '5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b';
      expect(
        Ed25519Verifier.verifyHex(
          message: Uint8List(0),
          signatureHex: sigHex,
          publicKeyHex: pubHex,
        ),
        isTrue,
      );
      // Flipping a single byte in the message must fail.
      expect(
        Ed25519Verifier.verifyHex(
          message: Uint8List.fromList([0x00]),
          signatureHex: sigHex,
          publicKeyHex: pubHex,
        ),
        isFalse,
      );
      // Flipping a bit in the signature must fail.
      final badSig = Ed25519Verifier.decodeHex(sigHex)!;
      badSig[0] ^= 0x01;
      expect(
        Ed25519Verifier.verify(
          message: Uint8List(0),
          signature: badSig,
          publicKey: Ed25519Verifier.decodeHex(pubHex)!,
        ),
        isFalse,
      );
    });

    test('RFC 8032 section 7.1 TEST 2 (1-byte 0x72) & TEST 3 (2-byte 0xaf82)', () {
      const pub2 =
          '3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c';
      const sig2 =
          '92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da'
          '085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00';
      expect(
        Ed25519Verifier.verifyHex(
          message: Uint8List.fromList([0x72]),
          signatureHex: sig2,
          publicKeyHex: pub2,
        ),
        isTrue,
      );

      const pub3 =
          'fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025';
      const sig3 =
          '6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac'
          '18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a';
      expect(
        Ed25519Verifier.verifyHex(
          message: Uint8List.fromList([0xaf, 0x82]),
          signatureHex: sig3,
          publicKeyHex: pub3,
        ),
        isTrue,
      );
    });

    test('rejects non-canonical S >= L and wrong lengths', () {
      const pubHex =
          'd75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a';
      final sig = Ed25519Verifier.decodeHex(
        'e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155'
        'ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff',
      )!;
      expect(
        Ed25519Verifier.verify(
          message: Uint8List(0),
          signature: sig,
          publicKey: Ed25519Verifier.decodeHex(pubHex)!,
        ),
        isFalse,
      );
      expect(
        Ed25519Verifier.verify(
          message: Uint8List(0),
          signature: Uint8List(63),
          publicKey: Uint8List(32),
        ),
        isFalse,
      );
    });

    test('verifies real signed catalog/tarkh-catalog-v2.json and rejects 1-byte tamper', () {
      final jsonFile = File('../catalog/tarkh-catalog-v2.json');
      final sigFile = File('../catalog/tarkh-catalog-v2.sig');
      final pubFile = File('../catalog/tarkh-catalog-v2.pub');
      expect(jsonFile.existsSync(), isTrue);
      expect(sigFile.existsSync(), isTrue);
      expect(pubFile.existsSync(), isTrue);

      final rawBytes = Uint8List.fromList(jsonFile.readAsBytesSync());
      final sigHex = sigFile.readAsStringSync().trim();
      final pubHex = pubFile.readAsStringSync().trim();
      expect(pubHex, kTarkhCatalogPublicKeyHex);

      expect(
        Ed25519Verifier.verifyHex(
          message: rawBytes,
          signatureHex: sigHex,
          publicKeyHex: pubHex,
        ),
        isTrue,
      );

      final tampered = Uint8List.fromList(rawBytes);
      tampered[tampered.length ~/ 2] ^= 0x01;
      expect(
        Ed25519Verifier.verifyHex(
          message: tampered,
          signatureHex: sigHex,
          publicKeyHex: pubHex,
        ),
        isFalse,
      );
    });
  });

  group('DynamicCatalogService — 5-layer security', () {
    test('strict HTTPS URL allowlist accepts trusted orgs and rejects http/evil/traversal', () {
      expect(
        DynamicCatalogService.isAllowedUrl(
          'https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-v2-S.tarkh',
        ),
        isTrue,
      );
      expect(
        DynamicCatalogService.isAllowedUrl(
          'https://huggingface.co/OpenBMB/MiniCPM/resolve/main/a.gguf',
        ),
        isTrue,
      );
      expect(
        DynamicCatalogService.isAllowedUrl(
          'http://huggingface.co/RTorney/a.tarkh',
        ),
        isFalse,
      );
      expect(
        DynamicCatalogService.isAllowedUrl(
          'https://evil.example/RTorney/a.tarkh',
        ),
        isFalse,
      );
      expect(
        DynamicCatalogService.isAllowedUrl(
          'https://huggingface.co/evil/repo/resolve/main/a.tarkh',
        ),
        isFalse,
      );
      expect(
        DynamicCatalogService.isAllowedUrl(
          'https://huggingface.co/RTorney/../evil/resolve/main/a.tarkh',
        ),
        isFalse,
      );
    });

    test('semver minEngineVersion comparison works cleanly', () {
      expect(DynamicCatalogService.compareSemver('2.1.0', '2.1.2'), lessThan(0));
      expect(DynamicCatalogService.compareSemver('2.1.2', '2.1.2'), equals(0));
      expect(DynamicCatalogService.compareSemver('2.2.0', '2.1.2'), greaterThan(0));
      expect(DynamicCatalogService.compareSemver('3.0.0', '2.1.2'), greaterThan(0));
    });

    test('fetches real signed catalog, caches in SharedPreferences, and verifies minEngineVersion gating', () async {
      SharedPreferences.setMockInitialValues({});
      final rawBytes = Uint8List.fromList(
        File('../catalog/tarkh-catalog-v2.json').readAsBytesSync(),
      );
      final sigHex = File('../catalog/tarkh-catalog-v2.sig').readAsStringSync().trim();

      var networkHits = 0;
      final client = MockClient((req) async {
        networkHits++;
        if (req.url.toString().endsWith('.json')) {
          return http.Response.bytes(
            rawBytes,
            200,
            headers: {'etag': '"v212-test-etag"'},
          );
        }
        if (req.url.toString().endsWith('.sig')) {
          return http.Response(sigHex, 200);
        }
        return http.Response('not found', 404);
      });

      final svc = DynamicCatalogService(
        httpClient: client,
        currentEngineVersion: '2.1.2',
      );
      final res1 = await svc.fetchCatalog(forceRefresh: true);
      expect(res1.source, DynamicCatalogSource.networkPrimary);
      expect(res1.models.any((m) => m.id == 'minicpm5_15b_tarkh_v2_s'), isTrue);
      expect(res1.models.any((m) => m.id == 'minicpm5_15b_tarkh_v2_l'), isTrue);
      expect(res1.models.any((m) => m.id == 'qwen4_35b_tarkh_v2'), isTrue);
      expect(ModelCatalog.all.length, res1.models.length);

      // Second non-forced fetch uses verified local cache (0 extra network calls!).
      final hitsBefore = networkHits;
      final res2 = await svc.fetchCatalog();
      expect(res2.source, DynamicCatalogSource.cache);
      expect(networkHits, hitsBefore);

      // Older engine version (2.0.0) gates out all models requiring minEngineVersion 2.1.0!
      final olderSvc = DynamicCatalogService(
        httpClient: client,
        currentEngineVersion: '2.0.0',
      );
      final gated = olderSvc.verifyAndParse(
        rawJsonBytes: rawBytes,
        signatureHex: sigHex,
        source: DynamicCatalogSource.networkPrimary,
      );
      expect(gated, isNotNull);
      expect(gated!.models, isEmpty);
      expect(gated.skippedIncompatibleCount, greaterThan(0));
    });

    test('rejects tampered remote JSON and falls back cleanly to baked-in catalog', () async {
      SharedPreferences.setMockInitialValues({});
      final rawBytes = Uint8List.fromList(
        File('../catalog/tarkh-catalog-v2.json').readAsBytesSync(),
      );
      final tampered = Uint8List.fromList(rawBytes);
      tampered[10] ^= 0x01;
      final sigHex = File('../catalog/tarkh-catalog-v2.sig').readAsStringSync().trim();

      final client = MockClient((req) async {
        if (req.url.toString().endsWith('.json')) {
          return http.Response.bytes(tampered, 200);
        }
        return http.Response(sigHex, 200);
      });

      final svc = DynamicCatalogService(httpClient: client);
      final res = await svc.fetchCatalog(forceRefresh: true);
      expect(res.source, DynamicCatalogSource.bakedIn);
      expect(res.models, ModelCatalog.bakedIn);
    });

    test('falls back to HF mirror when primary returns 500 and handles offline gracefully', () async {
      SharedPreferences.setMockInitialValues({});
      final rawBytes = Uint8List.fromList(
        File('../catalog/tarkh-catalog-v2.json').readAsBytesSync(),
      );
      final sigHex = File('../catalog/tarkh-catalog-v2.sig').readAsStringSync().trim();

      final mirrorClient = MockClient((req) async {
        if (req.url.host == 'raw.githubusercontent.com') {
          return http.Response('error', 500);
        }
        if (req.url.toString().endsWith('.json')) {
          return http.Response.bytes(rawBytes, 200);
        }
        return http.Response(sigHex, 200);
      });

      final svc = DynamicCatalogService(httpClient: mirrorClient);
      final res = await svc.fetchCatalog(forceRefresh: true);
      expect(res.source, DynamicCatalogSource.networkMirror);
      expect(res.models.isNotEmpty, isTrue);

      // Offline network client with empty cache falls back instantaneously to bakedIn.
      SharedPreferences.setMockInitialValues({});
      final offlineClient = MockClient((_) async => throw const SocketException('offline'));
      final offlineSvc = DynamicCatalogService(httpClient: offlineClient);
      final offRes = await offlineSvc.fetchCatalog(forceRefresh: true);
      expect(offRes.source, DynamicCatalogSource.bakedIn);
      expect(offRes.models, ModelCatalog.bakedIn);
    });
  });

  group('buildChatRequest — min_p & repeat_penalty defaults', () {
    test('includes min_p=0.05 and repeat_penalty=1.05 when temperature > 0 and omits when temp == 0', () {
      final sampled = buildChatRequest(
        text: 'Hello',
        settings: const ChatSettings(temperature: 0.7),
      );
      expect(sampled['min_p'], 0.05);
      expect(sampled['repeat_penalty'], 1.05);

      final greedy = buildChatRequest(
        text: 'Hello',
        settings: const ChatSettings(temperature: 0.0),
      );
      expect(greedy.containsKey('min_p'), isFalse);
      expect(greedy.containsKey('repeat_penalty'), isFalse);
    });
  });

  group('Turnkey Dynamic Bundle Gallery — Idempotent 1-Click Install & Upgrade', () {
    test('all tarkhNative .tarkh entries in signed catalog carry valid allowlisted URLs & exact companions', () {
      final rawBytes = Uint8List.fromList(
        File('../catalog/tarkh-catalog-v2.json').readAsBytesSync(),
      );
      final sigHex = File('../catalog/tarkh-catalog-v2.sig').readAsStringSync().trim();
      final svc = DynamicCatalogService();
      final res = svc.verifyAndParse(
        rawJsonBytes: rawBytes,
        signatureHex: sigHex,
        source: DynamicCatalogSource.networkPrimary,
      );
      expect(res, isNotNull);
      final byId = {for (final m in res!.models) m.id: m};

      for (final qid in ['qwen4_35b_tarkh_v2', 'qwen4_35b_tarkh_v2_m', 'qwen4_35b_tarkh_v2_l', 'qwen4_35b_tarkh_v2_xl']) {
        final q = byId[qid]!;
        expect(DynamicCatalogService.isAllowedUrl(q.downloadUrl), isTrue);
        final compNames = q.companions.map((c) => c.fileName).toSet();
        expect(compNames, contains('qwen4_ple.tarkh'));
        expect(compNames, contains('qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack'));
        expect(compNames, contains('mmproj-Qwen4-35B-A3B-Q8_0.gguf'));
      }
      for (final cid in ['minicpm5_15b_tarkh_v2_s', 'minicpm5_15b_tarkh_v2_l', 'minicpm5_15b_tarkh_v2']) {
        final c = byId[cid]!;
        expect(DynamicCatalogService.isAllowedUrl(c.downloadUrl), isTrue);
        expect(c.companions.map((x) => x.fileName), contains('minicpm5-15b-dspark-tarkh-q4-hot16k.dspk'));
      }
      expect(
        byId['inkling_2_mini_tarkh_v2']!.companions.map((x) => x.fileName),
        contains('inkling2-mini-dflash2-tarkh-v2.pack'),
      );
      expect(
        byId['nanbeige_4_3_tarkh_v2']!.companions.map((x) => x.fileName),
        contains('nanbeige43-3b-dflash2-tarkh-v2.pack'),
      );
      // Legacy v1.3 GGUFs must NOT be present in v2.1.2 catalog.
      expect(byId.containsKey('qwen4_35b_a3b'), isFalse);
      expect(byId.containsKey('minicpm5_15b_a2_5b'), isFalse);
      expect(byId.containsKey('inkling_2_mini'), isFalse);
    });

    test('idempotent skip: queues ONLY missing v2.1 drafter when base + PLE + mmproj exist, and 0 files when complete', () {
      final qwen4 = ModelCatalog.bakedIn.firstWhere((m) => m.id == 'qwen4_35b_tarkh_v2');

      // Base model + PLE + Vision mmproj + .steer already installed with exact real-world byte sizes!
      const partialLocal = [
        LocalModel(
          id: 'q4_base',
          name: 'Qwen4-35B-A3B-Tarkh-v2.tarkh',
          bytes: 9438519104,
          isProjector: false,
          parts: 1,
        ),
        LocalModel(
          id: 'q4_ple',
          name: 'qwen4_ple.tarkh',
          bytes: 5443871000,
          isProjector: false,
          isCompanion: true,
          parts: 1,
        ),
        LocalModel(
          id: 'q4_vis',
          name: 'mmproj-Qwen4-35B-A3B-Q8_0.gguf',
          bytes: 612000000,
          isProjector: true,
          parts: 1,
        ),
        LocalModel(
          id: 'q4_steer',
          name: 'Qwen4-35B-A3B-Tarkh-v2.steer',
          bytes: 148160,
          isProjector: false,
          isCompanion: true,
          parts: 1,
        ),
      ];

      final missing = qwen4.missingBundleFiles(partialLocal, lang: AppLanguage.en);
      expect(missing.length, 1);
      expect(missing.single.fileName, 'qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack');

      // Once the v2.4 drafter is also present, 0 files are queued!
      final completeLocal = [
        ...partialLocal,
        const LocalModel(
          id: 'q4_df2',
          name: 'qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
          bytes: 222751328,
          isProjector: false,
          isCompanion: true,
          parts: 1,
        ),
      ];
      expect(qwen4.missingBundleFiles(completeLocal, lang: AppLanguage.en), isEmpty);
      expect(qwen4.missingCompanions(completeLocal, lang: AppLanguage.en), isEmpty);
    });

    test('v2.5 bakedIn catalog surfaces all Abliterated models and 1-tap .steer companions without double-steering', () {
      ModelCatalog.resetDynamicModels();
      final abliteratedAll = ModelCatalog.filter(
        deviceNominalRamGb: 24,
        fitOnlyMyRam: false,
        spotlight: CatalogSpotlightFilter.abliterated,
      );
      expect(abliteratedAll.length, 12);
      expect(abliteratedAll.every((m) => m.isAbliterated), isTrue);
      // 12 GB S24 Ultra immediately sees compatible Abliterated models
      final abliterated12 = ModelCatalog.filter(
        deviceNominalRamGb: 12,
        fitOnlyMyRam: true,
        spotlight: CatalogSpotlightFilter.abliterated,
      );
      expect(abliterated12.length, greaterThanOrEqualTo(8));
      // Stock Tarkh v2 resolves .steer; baked Abliterated returns null (anti-double-steer)
      expect(ModelCatalog.steerCompanionFor('Qwen4-35B-A3B-Tarkh-v2-M.tarkh')?.fileName, 'Qwen4-35B-A3B-Tarkh-v2.steer');
      expect(ModelCatalog.steerCompanionFor('MiniCPM5-15B-A2.5B-Tarkh-v2-S.tarkh')?.fileName, 'MiniCPM5-15B-A2.5B-Tarkh-v2.steer');
      expect(ModelCatalog.steerCompanionFor('Inkling-2-Mini-Tarkh-v2-S.tarkh')?.fileName, 'Inkling-2-Mini-Tarkh-v2.steer');
      expect(ModelCatalog.steerCompanionFor('MiniCPM-o-5_5-Tarkh-v2-S.tarkh')?.fileName, 'MiniCPM-o-5_5-Tarkh-v2.steer');
      expect(ModelCatalog.steerCompanionFor('MiniCPM-o-5_5-Tarkh-v2-M.tarkh')?.fileName, 'MiniCPM-o-5_5-Tarkh-v2.steer');
      expect(ModelCatalog.steerCompanionFor('Qwen4-35B-A3B-Abliterated-Tarkh-v2-M.tarkh'), isNull);
      expect(ModelCatalog.steerCompanionFor('MiniCPM-o-5_5-Abliterated-Tarkh-v2-S.tarkh'), isNull);
      expect(ModelCatalog.steerCompanionFor('MiniCPM-o-5_5-Abliterated-Tarkh-v2-M.tarkh'), isNull);
    });

    test('dynamically injected future bundle JSON works identically for 1-click install with companions', () {
      final futureModel = CatalogModel.fromJson({
        'id': 'future_moe_40b_tarkh_v2_2',
        'name': 'FutureMoE-40B · Tarkh v2.2',
        'provider': 'OpenLab · Tarkh Native',
        'architecture': 'moe',
        'paramsLabel': '3B act. / 40B',
        'quantLabel': 'TARKH-VQ · 2.0 bpw',
        'sizeGb': 9.5,
        'minRamGb': 12,
        'recommendedTier': 'ram12',
        'capabilities': ['fast', 'moe', 'coding'],
        'summaryEn': 'Future dynamic MoE bundle pushed via signed catalog.',
        'summaryFr': 'Futur bundle MoE dynamique poussé via catalogue signé.',
        'downloadUrl': 'https://huggingface.co/RTorney/FutureMoE-40B-Tarkh-v2/resolve/main/FutureMoE-40B-Tarkh-v2.tarkh',
        'matchTokens': ['futuremoe 40b+tarkh v2'],
        'tarkhNative': true,
        'isUnpruned': true,
        'minEngineVersion': '2.1.2',
        'deprecated': false,
        'companions': [
          {
            'fileName': 'futuremoe-40b-dflash2-tarkh-v2.pack',
            'downloadUrl': 'https://huggingface.co/RTorney/FutureMoE-40B-Tarkh-v2/resolve/main/futuremoe-40b-dflash2-tarkh-v2.pack',
            'sizeGb': 0.15,
            'kind': 'drafter',
            'labelEn': 'DFLASH-2 Drafter',
            'labelFr': 'Drafter DFLASH-2',
          },
        ],
      })!;
      ModelCatalog.setDynamicModels([futureModel]);
      expect(ModelCatalog.all.single.id, 'future_moe_40b_tarkh_v2_2');
      expect(ModelCatalog.all.single.bundleDownloadFiles.length, 2);
      expect(
        ModelCatalog.all.single.missingBundleFiles(const []).map((f) => f.fileName).toList(),
        ['FutureMoE-40B-Tarkh-v2.tarkh', 'futuremoe-40b-dflash2-tarkh-v2.pack'],
      );
    });

    testWidgets('ModelLibrarySheet shows 1-tap Upgrade CTA when base + PLE exist and only v2.1 Drafter is missing', (tester) async {
      SharedPreferences.setMockInitialValues({});
      CatalogModel? requestedBundle;
      const partialLocal = [
        LocalModel(
          id: 'q4_base',
          name: 'Qwen4-35B-A3B-Tarkh-v2.tarkh',
          bytes: 9438519104,
          isProjector: false,
          parts: 1,
        ),
        LocalModel(
          id: 'q4_ple',
          name: 'qwen4_ple.tarkh',
          bytes: 5443871000,
          isProjector: false,
          isCompanion: true,
          parts: 1,
        ),
        LocalModel(
          id: 'q4_vis',
          name: 'mmproj-Qwen4-35B-A3B-Q8_0.gguf',
          bytes: 612000000,
          isProjector: true,
          parts: 1,
        ),
      ];

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ModelLibrarySheet(
              memory: EngineMemory(
                total: 12 * 1073741824,
                available: 8 * 1073741824,
                loaded: false,
                optimized: true,
              ),
              installedModels: partialLocal,
              onOpenUrl: (_) async {},
              onLoadInstalled: (_) async {},
              onDownloadBundle: (m) async {
                requestedBundle = m;
              },
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final upgradeBtn = find.byKey(const Key('catalog_complete_bundle_qwen4_35b_tarkh_v2'));
      await tester.scrollUntilVisible(
        upgradeBtn,
        250,
        scrollable: find.byType(Scrollable).last,
      );
      expect(upgradeBtn, findsOneWidget);
      await tester.ensureVisible(upgradeBtn);
      await tester.pumpAndSettle();
      await tester.tap(upgradeBtn);
      await tester.pump();
      expect(requestedBundle?.id, 'qwen4_35b_tarkh_v2');
    });

    test('formats sub-megabyte .steer companions in KB/Ko instead of 0 MB', () {
      const steerComp = BundleCompanionFile(
        fileName: 'MiniCPM5-15B-A2.5B-Tarkh-v2.steer',
        downloadUrl:
            'https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-v2.steer',
        sizeGb: 0.00008,
        kind: 'steer',
        labelEn: 'Abliterated (Uncensored) Live Toggle (.steer)',
        labelFr: 'Toggle Abliterated (Uncensored) (.steer)',
      );
      expect(steerComp.sizeLabelFor(AppLanguage.en), '84 KB');
      expect(steerComp.sizeLabelFor(AppLanguage.fr), '84 Ko');
      expect(steerComp.sizeLabelFor(AppLanguage.en), isNot('0 MB'));
    });

    test('MiniCPM-o 5.5 supports native Quanta Core Vision (mmproj) across all 4 tiers', () {
      for (final name in [
        'MiniCPM-o-5_5-Tarkh-v2-S.tarkh',
        'MiniCPM-o-5_5-Tarkh-v2-M.tarkh',
        'MiniCPM-o-5_5-Abliterated-Tarkh-v2-S.tarkh',
        'MiniCPM-o-5_5-Abliterated-Tarkh-v2-M.tarkh',
      ]) {
        final local = LocalModel(
          id: 'folder:$name',
          name: name,
          bytes: 8144275968,
          isProjector: false,
          parts: 1,
          format: 'tarkh',
        );
        expect(local.supportsQuantaCoreVision, isTrue, reason: name);
        expect(local.supportsLocalVision, isTrue, reason: name);
        final vis = ModelCatalog.visionCompanionFor(name);
        expect(vis, isNotNull, reason: name);
        expect(vis!.kind, 'vision');
        expect(vis.fileName, contains('MiniCPM-o-5_5'));
      }
      for (final id in [
        'minicpm_o_5_5_tarkh_v2_s',
        'minicpm_o_5_5_tarkh_v2_m',
        'minicpm_o_5_5_abliterated_tarkh_v2_s',
        'minicpm_o_5_5_abliterated_tarkh_v2_m',
      ]) {
        final entry = ModelCatalog.all.firstWhere((m) => m.id == id);
        expect(entry.capabilities.contains(ModelCapability.multimodal), isTrue, reason: id);
        expect(entry.hasVisionCompanion, isTrue, reason: id);
      }
    });
  });
}
