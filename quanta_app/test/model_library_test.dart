import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/domain/models/model_catalog.dart';
import 'package:quanta_app/ui/features/models/model_library_sheet.dart';

EngineMemory _fakeMemory({
  required double totalGib,
  required double availGib,
}) => (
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

    test('12 GB phone prioritizes 12 GB recommended models & matches installed MiniCPM5', () {
      const installed = [
        LocalModel(
          id: 'm1',
          name: 'MiniCPM5-15B-A2.5B-IQ3_XXS.gguf',
          bytes: 5400000000,
          isProjector: false,
          parts: 1,
        ),
      ];
      final list = ModelCatalog.filter(
        deviceNominalRamGb: 12.0,
        fitOnlyMyRam: true,
        installed: installed,
      );
      expect(list.first.id, 'minicpm5_15b_a2_5b');
      expect(list.first.matchInstalled(installed)?.id, 'm1');
      expect(list.any((m) => m.id == 'qwen4_35b_a3b'), isFalse);
    });

    test('24 GB flagship includes Qwen4-35B-A3B and Gemma 4 26B-A4B as recommended', () {
      final list = ModelCatalog.filter(
        deviceNominalRamGb: 24.0,
        fitOnlyMyRam: true,
        capability: ModelCapability.moe,
      );
      final ids = list.map((m) => m.id).toSet();
      expect(ids.contains('qwen4_35b_a3b'), isTrue);
      expect(ids.contains('gemma_4_26b_a4b'), isTrue);
      expect(list.first.fitForNominalRam(24.0), ModelFit.recommended);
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
      expect(find.byKey(const Key('catalog_card_minicpm5_15b_a2_5b')), findsOneWidget);

      // Tap 6 GB tier chip and verify small models appear
      await tester.tap(find.byKey(const Key('tier_chip_ram6')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('catalog_card_qwen3_5_0_8b')), findsOneWidget);
      expect(find.byKey(const Key('catalog_card_minicpm5_15b_a2_5b')), findsNothing);

      await tester.tap(find.byKey(const Key('catalog_download_qwen3_5_0_8b')));
      await tester.pumpAndSettle();
      expect(openedUrl, contains('huggingface.co'));
      expect(tester.takeException(), isNull);
    });

    testWidgets('renders 24 GB Dark mobile view, detects installed Qwen4 & loads it', (tester) async {
      LocalModel? loaded;
      const qwen4 = LocalModel(
        id: 'q4',
        name: 'Qwen4-35B-A3B-IQ3_XXS.gguf',
        bytes: 12500000000,
        isProjector: false,
        parts: 1,
      );
      await pumpSheet(
        tester,
        brightness: Brightness.dark,
        memory: _fakeMemory(totalGib: 22.8, availGib: 16.5),
        installed: const [qwen4],
        onOpenUrl: (_) async {},
        onLoadInstalled: (m) async => loaded = m,
      );

      expect(tester.takeException(), isNull);
      // Filter to MoE to bring Qwen4 immediately to top
      await tester.tap(find.byKey(const Key('cap_chip_moe')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('catalog_load_qwen4_35b_a3b')), findsOneWidget);

      await tester.tap(find.byKey(const Key('catalog_load_qwen4_35b_a3b')));
      await tester.pumpAndSettle();
      expect(loaded?.id, 'q4');
      expect(tester.takeException(), isNull);
    });
  });
}
