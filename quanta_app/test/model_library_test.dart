import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/domain/models/app_language.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:quanta_app/domain/models/exposure_policy.dart';
import 'package:quanta_app/domain/models/model_catalog.dart';
import 'package:quanta_app/ui/core/quanta_theme.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';
import 'package:quanta_app/ui/features/models/engine_sheet.dart';
import 'package:quanta_app/ui/features/models/model_library_sheet.dart';
import 'package:shared_preferences/shared_preferences.dart';

EngineMemory _fakeMemory({
  required double totalGib,
  required double availGib,
}) => EngineMemory(
  available: (availGib * 1073741824).round(),
  total: (totalGib * 1073741824).round(),
  model: null,
  kind: null,
  loaded: false,
  optimized: true,
  cacheBytes: 0,
  cacheLimit: 0,
  thermalStatus: 0,
  thermalHeadroom: 1.0,
  ignoringBatteryOptimizations: true,
  quantaCoreIsa: 'arm64-dotprod',
  swapUsed: 0,
  vkLockedMib: 0,
  batteryWatts: null,
  batteryTempC: null,
);

void main() {
  group('ModelCatalog RAM tier detection & filtering', () {
    test('maps Android Linux MemTotal GiB cleanly to commercial RAM tiers', () {
      expect(
        RamTier.fromTotalBytes((5.4 * 1073741824).round()),
        RamTier.ram6,
      );
      expect(
        RamTier.fromTotalBytes((7.4 * 1073741824).round()),
        RamTier.ram8,
      );
      expect(
        RamTier.fromTotalBytes((11.1 * 1073741824).round()),
        RamTier.ram12,
      );
      expect(
        RamTier.fromTotalBytes((22.6 * 1073741824).round()),
        RamTier.ram24,
      );
    });

    test('6 GB phone excludes heavy 12–24 GB models and recommends <= 2 GB models first', () {
      final list = ModelCatalog.filter(
        deviceNominalRamGb: 6.0,
        fitOnlyMyRam: true,
      );
      expect(list, isNotEmpty);
      expect(list.every((m) => m.minRamGb <= 6), isTrue);
      expect(
        list.any((m) => m.id == 'qwen4_35b_a3b' || m.id == 'minicpm5_15b_a2_5b'),
        isFalse,
      );
      expect(list.first.recommendedTier, RamTier.ram6);
    });

    test('12 GB phone prioritizes Tier 1 Tarkh v2 .tarkh models & matches installed MiniCPM5', () {
      const installed = [
        LocalModel(
          id: 'm1',
          name: 'MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh',
          bytes: 6066641305,
          isProjector: false,
          parts: 1,
        ),
      ];
      final list = ModelCatalog.filter(
        deviceNominalRamGb: 12.0,
        fitOnlyMyRam: true,
        installed: installed,
      );
      expect(list.first.tier, ModelTier.tarkhNative);
      final cpm = list.firstWhere((m) => m.id == 'minicpm5_15b_tarkh_v2_l');
      expect(cpm.matchInstalled(installed)?.id, 'm1');
      expect(list.any((m) => m.id == 'qwen4_35b_tarkh_v2'), isTrue);
      expect(list.any((m) => m.id == 'qwen4_35b_a3b'), isFalse);
      expect(list.any((m) => m.id == 'minicpm5_15b_a2_5b'), isFalse);
      expect(list.any((m) => m.id == 'inkling_2_mini'), isFalse);
    });

    test('24 GB flagship includes Qwen4-35B-A3B Tarkh v2.1 tiers and Gemma 4 26B-A4B', () {
      final list = ModelCatalog.filter(
        deviceNominalRamGb: 24.0,
        fitOnlyMyRam: true,
        capability: ModelCapability.moe,
      );
      final ids = list.map((m) => m.id).toSet();
      expect(ids.contains('qwen4_35b_tarkh_v2'), isTrue);
      expect(ids.contains('qwen4_35b_tarkh_v2_l'), isTrue);
      expect(ids.contains('qwen4_35b_tarkh_v2_xl'), isTrue);
      expect(ids.contains('qwen4_35b_a3b'), isFalse);
      expect(ids.contains('gemma_4_26b_a4b'), isTrue);
      expect(list.first.tier, ModelTier.tarkhNative);
    });

    test('isolates Tarkh v2 .tarkh cards across S/M/L/XL tiers with zero matchTokens collisions', () {
      final byId = {for (final m in ModelCatalog.all) m.id: m};
      const installed = [
        LocalModel(
          id: 't1',
          name: 'Qwen4-35B-A3B-Tarkh-v2.tarkh',
          bytes: 9438519104,
          isProjector: false,
          parts: 1,
        ),
        LocalModel(
          id: 't2',
          name: 'MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh',
          bytes: 4337916969,
          isProjector: false,
          parts: 1,
        ),
        LocalModel(
          id: 't2s',
          name: 'MiniCPM5-15B-A2.5B-Tarkh-v2-S.tarkh',
          bytes: 3929894912,
          isProjector: false,
          parts: 1,
        ),
        LocalModel(
          id: 't2l',
          name: 'MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh',
          bytes: 6066641305,
          isProjector: false,
          parts: 1,
        ),
        LocalModel(
          id: 't3',
          name: 'Inkling-2-Mini-Tarkh-v2.tarkh',
          bytes: 7118908211,
          isProjector: false,
          parts: 1,
        ),
        LocalModel(
          id: 't4',
          name: 'Nanbeige4.3-3B-Tarkh-v2.tarkh',
          bytes: 1771674009,
          isProjector: false,
          parts: 1,
        ),
        LocalModel(
          id: 'rco',
          name: 'Qwen3-1.7B-Tarkh-Ultra-Hybrid-Soup-RCO-Mobile-0.9GB.gguf',
          bytes: 882000000,
          isProjector: false,
          parts: 1,
        ),
      ];

      expect(byId['qwen4_35b_tarkh_v2']!.matchInstalled(installed)?.id, 't1');
      expect(byId['qwen4_35b_tarkh_v2_l']!.matchInstalled(installed), isNull);
      expect(byId['qwen4_35b_tarkh_v2_xl']!.matchInstalled(installed), isNull);
      expect(byId['minicpm5_15b_tarkh_v2']!.matchInstalled(installed)?.id, 't2');
      expect(byId['minicpm5_15b_tarkh_v2_s']!.matchInstalled(installed)?.id, 't2s');
      expect(byId['minicpm5_15b_tarkh_v2_l']!.matchInstalled(installed)?.id, 't2l');
      expect(byId['inkling_2_mini_tarkh_v2']!.matchInstalled(installed)?.id, 't3');
      expect(byId['nanbeige_4_3_tarkh_v2']!.matchInstalled(installed)?.id, 't4');
      expect(byId['nanbeige_4_3_3b']!.matchInstalled(installed), isNull);
      expect(byId['qwen3_1_7b_rco_09g']!.matchInstalled(installed)?.id, 'rco');
      expect(byId['qwen3_5_2b']!.matchInstalled(installed), isNull);

      // Legacy GGUF files do not collide with native .tarkh cards
      const legacyInstalled = [
        LocalModel(
          id: 'g1',
          name: 'Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf',
          bytes: 16557098598,
          isProjector: false,
          parts: 1,
        ),
        LocalModel(
          id: 'g2',
          name: 'Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf',
          bytes: 2641000000,
          isProjector: false,
          parts: 1,
        ),
      ];
      expect(byId['qwen4_35b_tarkh_v2']!.matchInstalled(legacyInstalled), isNull);
      expect(byId['nanbeige_4_3_3b']!.matchInstalled(legacyInstalled)?.id, 'g2');
      expect(byId['nanbeige_4_3_tarkh_v2']!.matchInstalled(legacyInstalled), isNull);

      // Qwen4 Tarkh v2.1 1-click bundle packages base + PLE + DFLASH-2 v2.1 + Vision mmproj + .steer
      final q4Files = byId['qwen4_35b_tarkh_v2']!.bundleDownloadFiles
          .map((f) => f.fileName)
          .toList();
      expect(q4Files, [
        'Qwen4-35B-A3B-Tarkh-v2.tarkh',
        'qwen4_ple.tarkh',
        'qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
        'mmproj-Qwen4-35B-A3B-Q8_0.gguf',
        'Qwen4-35B-A3B-Tarkh-v2.steer',
      ]);
      expect(
        byId['qwen4_35b_tarkh_v2_l']!.bundleDownloadFiles.map((f) => f.fileName).toList(),
        [
          'Qwen4-35B-A3B-Tarkh-v2-L.tarkh',
          'qwen4_ple.tarkh',
          'qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
          'mmproj-Qwen4-35B-A3B-Q8_0.gguf',
          'Qwen4-35B-A3B-Tarkh-v2.steer',
        ],
      );
      expect(
        byId['qwen4_35b_tarkh_v2_xl']!.bundleDownloadFiles.map((f) => f.fileName).toList(),
        [
          'Qwen4-35B-A3B-Tarkh-v2-XL.tarkh',
          'qwen4_ple.tarkh',
          'qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
          'mmproj-Qwen4-35B-A3B-Q8_0.gguf',
          'Qwen4-35B-A3B-Tarkh-v2.steer',
        ],
      );
    });
  });

  group('ModelLibrarySheet 360x800 Light & Dark UX', () {
    Future<void> pumpSheet(
      WidgetTester tester, {
      required Brightness brightness,
      required EngineMemory memory,
      List<LocalModel> installed = const [],
      required Future<void> Function(String url) onOpenUrl,
      Future<void> Function(LocalModel model)? onLoadInstalled,
    }) async {
      tester.view.physicalSize = const Size(360, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      await tester.pumpWidget(
        MaterialApp(
          theme: ThemeData(brightness: brightness, useMaterial3: true),
          home: Scaffold(
            body: ModelLibrarySheet(
              memory: memory,
              installedModels: installed,
              onOpenUrl: onOpenUrl,
              onLoadInstalled: onLoadInstalled,
              dropFolder: '/storage/emulated/0/Download/Tarkh',
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
    }

    testWidgets('renders 12 GB Light mobile view cleanly, switches to 6 GB & triggers HF download', (tester) async {
      String? openedUrl;
      await pumpSheet(
        tester,
        brightness: Brightness.light,
        memory: _fakeMemory(totalGib: 11.1, availGib: 7.2),
        onOpenUrl: (u) async => openedUrl = u,
      );

      expect(tester.takeException(), isNull);
      expect(find.byKey(const Key('catalog_card_minicpm5_15b_tarkh_v2_l')), findsOneWidget);

      // Tap 6 GB tier chip and verify small models appear
      await tester.tap(find.byKey(const Key('tier_chip_ram6')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('catalog_card_nanbeige_4_3_tarkh_v2')), findsOneWidget);
      expect(find.byKey(const Key('catalog_card_minicpm5_15b_tarkh_v2_l')), findsNothing);

      final dlBtn = find.byKey(const Key('catalog_download_nanbeige_4_3_tarkh_v2'));
      await tester.ensureVisible(dlBtn);
      await tester.pumpAndSettle();
      await tester.tap(dlBtn);
      await tester.pumpAndSettle();
      expect(openedUrl, contains('huggingface.co'));
      expect(tester.takeException(), isNull);
    });

    testWidgets('renders 24 GB Dark mobile view, detects installed Qwen4 .tarkh & loads it', (tester) async {
      LocalModel? loaded;
      const qwen4 = LocalModel(
        id: 'q4',
        name: 'Qwen4-35B-A3B-Tarkh-v2.tarkh',
        bytes: 9438519104,
        isProjector: false,
        parts: 1,
      );
      const qwen4Ple = LocalModel(
        id: 'q4-ple',
        name: 'qwen4_ple.tarkh',
        fileName: 'qwen4_ple.tarkh',
        bytes: 5444000000,
        isProjector: false,
        isCompanion: true,
        parts: 1,
      );
      await pumpSheet(
        tester,
        brightness: Brightness.dark,
        memory: _fakeMemory(totalGib: 22.8, availGib: 16.5),
        installed: const [qwen4, qwen4Ple],
        onOpenUrl: (_) async {},
        onLoadInstalled: (m) async => loaded = m,
      );

      expect(tester.takeException(), isNull);
      // Filter to MoE to bring Qwen4 Tarkh v2 immediately to top
      await tester.tap(find.byKey(const Key('cap_chip_moe')));
      await tester.pumpAndSettle();
      final loadBtn = find.byKey(const Key('catalog_load_qwen4_35b_tarkh_v2'));
      await tester.scrollUntilVisible(loadBtn, 250, scrollable: find.byType(Scrollable).last);
      expect(loadBtn, findsOneWidget);
      await tester.ensureVisible(loadBtn);
      await tester.pumpAndSettle();
      await tester.tap(loadBtn);
      await tester.pumpAndSettle();
      expect(loaded?.id, 'q4');
      expect(tester.takeException(), isNull);
    });

    testWidgets('filters ⚡ Tarkh vs GGUF & pins ★ Favorites at very top without triggering download', (tester) async {
      SharedPreferences.setMockInitialValues({});
      String? openedUrl;
      await pumpSheet(
        tester,
        brightness: Brightness.light,
        memory: _fakeMemory(totalGib: 11.4, availGib: 7.4),
        onOpenUrl: (u) async => openedUrl = u,
      );

      // Default view shows Tier 1 Tarkh Native (.tarkh) header at very top
      expect(find.byKey(const Key('tier_header_tarkhNative')), findsOneWidget);
      expect(find.byKey(const Key('tier_header_favorites')), findsNothing);

      // 1-tap GGUF filter isolates Tier 3 standard GGUFs
      await tester.tap(find.byKey(const Key('engine_tier_chip_gguf')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('tier_header_ggufStandard')), findsOneWidget);
      expect(find.byKey(const Key('tier_header_tarkhNative')), findsNothing);
      expect(find.byKey(const Key('catalog_card_gemma_4_e4b')), findsOneWidget);
      expect(find.byKey(const Key('catalog_card_inkling_2_mini_tarkh_v2')), findsNothing);

      // 1-tap ⚡ Tarkh filter isolates Tarkh tiers only
      await tester.tap(find.byKey(const Key('engine_tier_chip_tarkh')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('tier_header_tarkhNative')), findsOneWidget);
      expect(find.byKey(const Key('tier_header_ggufStandard')), findsNothing);
      final inklingCard = find.byKey(const Key('catalog_card_inkling_2_mini_tarkh_v2'));
      await tester.scrollUntilVisible(
        inklingCard,
        220,
        scrollable: find.byType(Scrollable).last,
      );
      expect(inklingCard, findsOneWidget);

      // Tap ☆ star on Inkling-2 Tarkh v2: must NOT trigger download & must pin ★ FAVORITES at very top!
      final starBtn = find.byKey(const Key('catalog_star_inkling_2_mini_tarkh_v2'));
      await tester.ensureVisible(starBtn);
      await tester.pumpAndSettle();
      await tester.tap(starBtn, warnIfMissed: false);
      await tester.pumpAndSettle();
      expect(openedUrl, isNull);
      // Scroll catalog list back to top so ★ FAVORITES header is visible
      await tester.scrollUntilVisible(
        find.byKey(const Key('tier_header_favorites')),
        -300,
        scrollable: find.byType(Scrollable).last,
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('tier_header_favorites')), findsOneWidget);

      // Verify persistence in PrefsStore
      final persisted = await PrefsStore().loadFavoriteModels();
      expect(persisted, contains('inkling_2_mini_tarkh_v2'));

      // Tap ★ quick filter chip shows ONLY favorites
      await tester.tap(find.byKey(const Key('engine_tier_chip_favorites')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('tier_header_favorites')), findsOneWidget);
      expect(find.byKey(const Key('tier_header_tarkhNative')), findsNothing);
      expect(find.byKey(const Key('catalog_card_inkling_2_mini_tarkh_v2')), findsOneWidget);
      expect(tester.takeException(), isNull);
    });
  });

  group('3-Tier classification, model.tarkh naming fix & 16-lang i18n', () {
    test('resolves parent folder name for model.tarkh and rejects generic dirs', () {
      const tarkhModel = LocalModel(
        id: 'folder:Qwen4-35B-A3B-Tarkh-v1-Apex20/model.tarkh',
        name: 'model.tarkh',
        fileName: 'model.tarkh',
        directory: '/storage/emulated/0/Android/media/dev.quanta.quanta_app/models/tarkh_v1/Qwen4-35B-A3B-Tarkh-v1-Apex20',
        bytes: 11200000000,
        isProjector: false,
        parts: 1,
        source: 'folder',
      );
      expect(tarkhModel.displayName, 'Qwen4-35B-A3B-Tarkh-v1-Apex20');
      expect(tarkhModel.formatExtension, '.tarkh');
      expect(tarkhModel.pathCaption, 'Qwen4-35B-A3B-Tarkh-v1-Apex20/model.tarkh');
      expect(tarkhModel.tier(), ModelTier.tarkhNative);
      expect(tarkhModel.requiresQuantaCore, isTrue);

      const tarkhBareNameModel = LocalModel(
        id: 'folder:Qwen3-4B-Super20/model.tarkh',
        name: 'model',
        fileName: 'model.tarkh',
        bytes: 2100000000,
        isProjector: false,
        parts: 1,
        source: 'folder',
      );
      expect(tarkhBareNameModel.displayName, 'Qwen3-4B-Super20');
      expect(tarkhBareNameModel.formatExtension, '.tarkh');
      expect(tarkhBareNameModel.tier(), ModelTier.tarkhNative);

      const genericParent = LocalModel(
        id: 'folder:tarkh_v1/model.tarkh',
        name: 'model.tarkh',
        fileName: 'model.tarkh',
        parentDir: 'tarkh_v1',
        bytes: 1000000000,
        isProjector: false,
        parts: 1,
      );
      expect(genericParent.displayName, 'model.tarkh');
      expect(genericParent.tier(), ModelTier.tarkhNative);
    });

    test('classifies Tier 1 (.tarkh), Tier 2 (Tarkh Sauce), and Tier 3 (Standard GGUF)', () {
      const tier1 = LocalModel(
        id: 'folder:MiniCPM5-Turbo20/model.tarkh',
        name: 'MiniCPM5-Turbo20.tarkh',
        fileName: 'model.tarkh',
        bytes: 5000000000,
        isProjector: false,
        parts: 1,
      );
      const tier2 = LocalModel(
        id: 'folder:models/Qwen3-4B-Tarkh-Apex-Soup-RCO-Mobile-Q4_0.gguf',
        name: 'Qwen3-4B-Tarkh-Apex-Soup-RCO-Mobile-Q4_0.gguf',
        bytes: 2300000000,
        isProjector: false,
        parts: 1,
      );
      const tier2Drafter = LocalModel(
        id: 'folder:models/Custom-3B-Q4_K_M.gguf',
        name: 'Custom-3B-Q4_K_M.gguf',
        bytes: 1900000000,
        isProjector: false,
        parts: 1,
      );
      const tier3a = LocalModel(
        id: 'folder:models/Qwen3.5-0.8B-Q4_K_M.gguf',
        name: 'Qwen3.5-0.8B-Q4_K_M.gguf',
        bytes: 500000000,
        isProjector: false,
        parts: 1,
      );
      const tier3b = LocalModel(
        id: 'folder:models/Marco-o1-7B-Q4_K_M.gguf',
        name: 'Marco-o1-7B-Q4_K_M.gguf',
        bytes: 4200000000,
        isProjector: false,
        parts: 1,
      );

      expect(tier1.tier(), ModelTier.tarkhNative);
      expect(tier2.tier(), ModelTier.tarkhSauce);
      expect(tier2Drafter.tier(hasDrafter: true), ModelTier.tarkhSauce);
      expect(tier2Drafter.tier(hasDrafter: false), ModelTier.ggufStandard);
      expect(tier3a.tier(), ModelTier.ggufStandard);
      expect(tier3b.tier(), ModelTier.ggufStandard);

      // Catalog models match exact tiers too
      final byId = {for (final m in ModelCatalog.all) m.id: m};
      expect(byId['qwen4_35b_tarkh_v2']!.tier, ModelTier.tarkhNative);
      expect(byId['minicpm5_15b_tarkh_v2_s']!.tier, ModelTier.tarkhNative);
      expect(byId['nanbeige_4_3_3b']!.tier, ModelTier.tarkhSauce);
      expect(byId['gemma_4_e4b']!.tier, ModelTier.ggufStandard);
      expect(byId['qwen3_5_9b']!.tier, ModelTier.ggufStandard);
    });

    test('translates all 3-tier headers, pills and Favorites across all 16 languages', () {
      const keys = [
        '★ FAVORITES',
        '⚡ TARKH TURBO · NATIVE (.tarkh)',
        '✦ TARKH SAUCE · OPTIMIZED',
        '◇ CLASSIC MODELS · GGUF',
        '⚡ TARKH NATIVE',
        '✦ TARKH SAUCE',
        'Add to favorites',
        'Remove from favorites',
        'No favorite models yet. Tap ☆ on any model to pin it here.',
      ];
      for (final lang in AppLanguage.values) {
        if (lang == AppLanguage.en || lang == AppLanguage.fr) continue;
        for (final k in keys) {
          final translated = lang.text(k, k);
          expect(
            translated,
            isNot(equals(k)),
            reason: '${lang.code} missing translation for "$k"',
          );
          expect(translated.trim(), isNotEmpty);
        }
      }
    });

    testWidgets('EngineSheet Installed tab groups 3 tiers, fixes model.tarkh name & pins ★ Favorites', (tester) async {
      debugDefaultTargetPlatformOverride = TargetPlatform.android;
      addTearDown(() => debugDefaultTargetPlatformOverride = null);
      tester.view.physicalSize = const Size(390, 844);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      const installed = [
        LocalModel(
          id: 'folder:models/Qwen3.5-4B-Q4_0.gguf',
          name: 'Qwen3.5-4B-Q4_0.gguf',
          bytes: 2500000000,
          isProjector: false,
          parts: 1,
          source: 'folder',
        ),
        LocalModel(
          id: 'folder:models/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf',
          name: 'Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf',
          bytes: 2460000000,
          isProjector: false,
          parts: 1,
          source: 'folder',
        ),
        LocalModel(
          id: 'folder:models/nanbeige43-dflash2-q4.pack',
          name: 'nanbeige43-dflash2-q4.pack',
          bytes: 470000000,
          isProjector: false,
          isCompanion: true,
          parts: 1,
          source: 'folder',
        ),
        LocalModel(
          id: 'folder:Qwen4-35B-A3B-Tarkh-v1-Apex20/model.tarkh',
          name: 'model.tarkh',
          fileName: 'model.tarkh',
          directory: '/storage/emulated/0/models/tarkh_v1/Qwen4-35B-A3B-Tarkh-v1-Apex20',
          bytes: 11000000000,
          isProjector: false,
          parts: 1,
          source: 'folder',
        ),
      ];

      final fakeNative = _TierTestNativeEngine(installed);
      final prefs = _InMemoryPrefsStore(const ChatSettings(useEmbedded: true));
      final vm = ChatViewModel(
        nativeEngine: fakeNative,
        prefsStore: prefs,
        client: _StubLlamaClient(),
      );
      addTearDown(vm.dispose);
      await vm.init();
      await vm.refreshLocalModels();

      for (final theme in [QuantaTheme.light(), QuantaTheme.dark()]) {
        await tester.pumpWidget(
          MaterialApp(
            theme: theme,
            home: Scaffold(
              body: EngineSheet(
                viewModel: vm,
                initialTab: EngineHubTab.models,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        // Naming fix: never displays bare "model", shows parent folder name + path caption
        expect(find.text('Qwen4-35B-A3B-Tarkh-v1-Apex20'), findsOneWidget);
        expect(find.text('Qwen4-35B-A3B-Tarkh-v1-Apex20/model.tarkh'), findsOneWidget);
        expect(find.text('model'), findsNothing);

        // All 3 tier headers render in strict order: Tier 1 < Tier 2 < Tier 3
        final t1Y = tester.getTopLeft(find.byKey(const Key('installed_tier_header_tarkhNative'))).dy;
        final t2Y = tester.getTopLeft(find.byKey(const Key('installed_tier_header_tarkhSauce'))).dy;
        final t3Y = tester.getTopLeft(find.byKey(const Key('installed_tier_header_ggufStandard'))).dy;
        expect(t1Y, lessThan(t2Y));
        expect(t2Y, lessThan(t3Y));

        // Drafter pill DFLASH-2 appears on Nanbeige
        expect(find.text('DFLASH-2'), findsOneWidget);
        expect(find.text('.TARKH'), findsOneWidget);
      }

      // Star Tier 3 GGUF -> must pin ★ FAVORITES right above Tier 1 without loading!
      final tier3Star = find.byKey(
        const Key('installed_star_folder:models/Qwen3.5-4B-Q4_0.gguf'),
      );
      await tester.ensureVisible(tier3Star);
      await tester.pumpAndSettle();
      await tester.tap(tier3Star);
      await tester.pumpAndSettle();
      expect(fakeNative.loadCalls, 0);
      await tester.ensureVisible(
        find.byKey(const Key('installed_tier_header_favorites')),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('installed_tier_header_favorites')), findsOneWidget);
      final favY = tester.getTopLeft(find.byKey(const Key('installed_tier_header_favorites'))).dy;
      final t1Y = tester.getTopLeft(find.byKey(const Key('installed_tier_header_tarkhNative'))).dy;
      expect(favY, lessThan(t1Y));

      // Tap ⚡ Tarkh filter chip -> keeps Tier 1 & Tier 2, hides Tier 3
      final tarkhChip = find.byKey(const Key('installed_tier_chip_tarkh'));
      await tester.ensureVisible(tarkhChip);
      await tester.pumpAndSettle();
      await tester.tap(tarkhChip);
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('installed_tier_header_tarkhNative')), findsOneWidget);
      expect(find.byKey(const Key('installed_tier_header_tarkhSauce')), findsOneWidget);
      expect(find.byKey(const Key('installed_tier_header_ggufStandard')), findsNothing);
      expect(tester.takeException(), isNull);
    });
  });
}

class _TierTestNativeEngine extends NativeEngine {
  _TierTestNativeEngine(this._files);
  final List<LocalModel> _files;
  int loadCalls = 0;

  @override
  Future<bool> available() async => true;

  @override
  Future<List<LocalModel>> list() async => _files;

  @override
  Future<EngineMemory> memory() async => _fakeMemory(totalGib: 11.4, availGib: 7.4);

  @override
  Future<RemoteBridgeStatus> bridgeStatus() async => const RemoteBridgeStatus();

  @override
  Future<PeerTunnelStatus> peerTunnelStatus() async => const PeerTunnelStatus();

  @override
  Future<ModelDirectories?> modelDirectories() async => null;

  @override
  Future<void> setLanguage(AppLanguage language) async {}

  @override
  Future<RemoteBridgeStatus> setAutoUnloadOnExit(bool enabled) async =>
      const RemoteBridgeStatus();

  @override
  Future<String?> getInitialDeepLink() async => null;

  @override
  Future<String?> chatDirectory() async => null;

  @override
  void onImportProgress(ValueChanged<ImportProgress>? listener) {}

  @override
  void onBundleDownloadProgress(
    ValueChanged<BundleDownloadProgress>? listener,
  ) {}

  @override
  void onContinuityEvents({
    ValueChanged<String>? onRemoteShutdown,
    ValueChanged<RemoteBridgeStatus>? onBridgeChanged,
    ValueChanged<String>? onDeepLink,
    ValueChanged<IncomingPairingRequest>? onPairingRequest,
  }) {}

  @override
  Future<EngineSession> start({
    required String id,
    required String? projectorId,
    required int contextSize,
    required int threads,
    required int prefillThreads,
    required KvCacheFormat kvCacheFormat,
    bool useGpuPrefill = false,
    bool useVkDecode = false,
    bool longContextTurbo = false,
    String codecSpec = 'full',
    int ramReserveGib = -1,
    PowerProfile powerProfile = PowerProfile.sweetSpot,
    int cpuCapPercent = 85,
    int gpuCapPercent = 80,
    bool adaptiveSpeculative = true,
    bool adaptiveThermal = true,
  }) async {
    loadCalls++;
    return (port: 8080, key: 'k', projector: null);
  }
}

class _InMemoryPrefsStore extends PrefsStore {
  _InMemoryPrefsStore(this._settings);
  ChatSettings _settings;
  Set<String> _favorites = const {};

  @override
  Future<ChatSettings> load() async => _settings;

  @override
  Future<void> save(ChatSettings settings) async {
    _settings = settings;
  }

  @override
  Future<Set<String>> loadFavoriteModels() async => _favorites;

  @override
  Future<void> saveFavoriteModels(Set<String> favorites) async {
    _favorites = Set.unmodifiable(favorites);
  }
}

class _StubLlamaClient extends LlamaClient {
  @override
  Future<LlamaCapabilities?> fetchLlamaCapabilities(
    ExposurePolicy policy,
    String apiKey,
  ) async => const LlamaCapabilities(vision: false);

  @override
  Future<List<ServedModel>> fetchModels(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 6),
  }) async => const [];
}
