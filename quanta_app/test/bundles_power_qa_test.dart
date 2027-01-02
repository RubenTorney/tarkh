import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:quanta_app/data/services/chat_archive.dart';
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/domain/models/app_language.dart';
import 'package:quanta_app/domain/models/chat_message.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:quanta_app/domain/models/exposure_policy.dart';
import 'package:quanta_app/domain/models/model_catalog.dart';
import 'package:quanta_app/ui/core/quanta_theme.dart';
import 'package:quanta_app/ui/features/chat/chat_screen.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';
import 'package:quanta_app/ui/features/chat/history_sheet.dart';
import 'package:quanta_app/ui/features/models/engine_sheet.dart';
import 'package:quanta_app/ui/features/models/handoff_sheet.dart';
import 'package:quanta_app/ui/features/models/model_library_sheet.dart';
import 'package:quanta_app/ui/features/settings/settings_sheet.dart';
import 'package:quanta_app/ui/widgets/tarkh_toast.dart';
import 'package:shared_preferences/shared_preferences.dart';

class _InMemoryChatArchive extends ChatArchive {
  _InMemoryChatArchive(this._saved) : super('');
  final List<SavedChat> _saved;

  @override
  Future<List<SavedChat>> list() async => _saved;

  @override
  Future<List<ChatMessage>> open(String id) async => const [];

  @override
  Future<void> save(String id, List<ChatMessage> messages) async {}

  @override
  Future<void> delete(String id) async {}

  @override
  Future<void> deleteMany(Iterable<String> ids) async {}

  @override
  Future<void> deleteAll() async {}
}

class _MemPrefsStore extends PrefsStore {
  _MemPrefsStore([this._stored = const ChatSettings()]);
  ChatSettings _stored;

  @override
  Future<ChatSettings> load() async => _stored;

  @override
  Future<void> save(ChatSettings settings) async {
    _stored = settings;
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
  }) async => [ServedModel(id: 'quanta-local', isLlamaCpp: true)];
}

EngineMemory _makeMemory({
  double totalGib = 11.4,
  double availGib = 7.2,
  double? batteryWatts = 4.2,
  double? batteryTempC = 36.4,
  double? thermalHeadroom = 0.85,
}) => EngineMemory(
  available: (availGib * 1073741824).round(),
  total: (totalGib * 1073741824).round(),
  model: null,
  kind: null,
  loaded: false,
  optimized: true,
  cacheBytes: 24 * 1048576,
  cacheLimit: 256 * 1048576,
  thermalStatus: 0,
  thermalHeadroom: thermalHeadroom,
  ignoringBatteryOptimizations: true,
  quantaCoreIsa: 'i8mm',
  swapUsed: 0,
  vkLockedMib: 0,
  batteryWatts: batteryWatts,
  batteryTempC: batteryTempC,
);

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('Model Bundles catalog & companion discovery', () {
    test('declares verified HF companions, rank badges & unpruned flags for flagships', () {
      final byId = {for (final m in ModelCatalog.all) m.id: m};

      // Legacy v1.3 GGUFs removed in v2.1.2
      expect(byId.containsKey('qwen4_35b_a3b'), isFalse);
      expect(byId.containsKey('minicpm5_15b_a2_5b'), isFalse);
      expect(byId.containsKey('inkling_2_mini'), isFalse);

      final qwen4 = byId['qwen4_35b_tarkh_v2']!;
      expect(qwen4.isUnpruned, isTrue);
      expect(qwen4.supportsDirectDownload, isTrue);
      expect(qwen4.tier, ModelTier.tarkhNative);
      expect(qwen4.drafterBadgeLabel, 'DFLASH-2');
      expect(qwen4.companions.length, 4);
      expect(
        qwen4.companions.any(
          (c) =>
              c.fileName == 'qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack' &&
              c.kind == 'drafter' &&
              c.downloadUrl.startsWith('https://huggingface.co/RTorney/'),
        ),
        isTrue,
      );
      expect(
        qwen4.companions.any(
          (c) =>
              c.fileName == 'mmproj-Qwen4-35B-A3B-Q8_0.gguf' &&
              c.kind == 'vision' &&
              c.downloadUrl.startsWith('https://huggingface.co/RTorney/'),
        ),
        isTrue,
      );
      expect(
        qwen4.optionalVisionCompanion?.fileName,
        'mmproj-Qwen4-35B-A3B-Q8_0.gguf',
      );

      final nanbeige = byId['nanbeige_4_3_3b']!;
      expect(nanbeige.isUnpruned, isTrue);
      expect(nanbeige.rankBadgeEn, contains('6–8 GB'));
      expect(nanbeige.companions.single.fileName, 'nanbeige43-dflash2-q4.pack');
      expect(nanbeige.companions.single.kind, 'drafter');
      expect(nanbeige.totalBundleSizeGb, closeTo(2.93, 0.01));

      final minicpm5S = byId['minicpm5_15b_tarkh_v2_s']!;
      expect(minicpm5S.isUnpruned, isTrue);
      expect(minicpm5S.drafterBadgeLabel, 'DSpark-Q4');
      expect(minicpm5S.companions.first.kind, 'drafter');
      expect(minicpm5S.companions.first.fileName, 'minicpm5-15b-dspark-tarkh-q4-hot16k.dspk');
      expect(minicpm5S.steerCompanion?.fileName, 'MiniCPM5-15B-A2.5B-Tarkh-v2.steer');

      final minicpm5L = byId['minicpm5_15b_tarkh_v2_l']!;
      expect(minicpm5L.isUnpruned, isTrue);
      expect(minicpm5L.companions.first.fileName, 'minicpm5-15b-dspark-tarkh-q4-hot16k.dspk');
      expect(minicpm5L.steerCompanion?.fileName, 'MiniCPM5-15B-A2.5B-Tarkh-v2.steer');

      final inklingS = byId['inkling_2_mini_tarkh_v2_s']!;
      expect(inklingS.isUnpruned, isTrue);
      expect(inklingS.sizeGb, closeTo(5.79, 0.01));
      expect(inklingS.minEngineVersion, '2.1.2');
      expect(inklingS.companions.first.fileName, 'inkling2-mini-dflash2-tarkh-v2.pack');
      expect(inklingS.steerCompanion?.fileName, 'Inkling-2-Mini-Tarkh-v2.steer');

      final inklingL = byId['inkling_2_mini_tarkh_v2_l']!;
      expect(inklingL.isUnpruned, isTrue);
      expect(inklingL.sizeGb, closeTo(9.36, 0.01));
      expect(inklingL.minEngineVersion, '2.1.2');
      expect(inklingL.companions.first.fileName, 'inkling2-mini-dflash2-tarkh-v2.pack');
      expect(inklingL.steerCompanion?.fileName, 'Inkling-2-Mini-Tarkh-v2.steer');

      expect(ModelCatalog.bestForRam(6.0)?.id, 'nanbeige_4_3_tarkh_v2');
      expect(ModelCatalog.bestForRam(8.0)?.id, 'minicpm5_15b_tarkh_v2_s');
      expect(ModelCatalog.bestForRam(12.0)?.id, 'minicpm5_15b_tarkh_v2_l');
      expect(ModelCatalog.bestForRam(24.0)?.id, 'inkling_2_mini_tarkh_v2_l');
    });

    testWidgets(
      'ModelLibrarySheet displays Bundle Contents, Best-for-phone badge, filter pills & 1-tap progress at 360x800 Light & Dark',
      (tester) async {
        tester.view.physicalSize = const Size(360, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        CatalogModel? downloaded;
        for (final theme in [QuantaTheme.light(), QuantaTheme.dark()]) {
          downloaded = null;
          await tester.pumpWidget(
            MaterialApp(
              theme: theme,
              home: Scaffold(
                body: ModelLibrarySheet(
                  key: ValueKey(theme.brightness),
                  memory: _makeMemory(totalGib: 7.6, availGib: 5.2),
                  installedModels: const [],
                  onOpenUrl: (_) async {},
                  onDownloadBundle: (m) async => downloaded = m,
                  dropFolder: '/storage/emulated/0/Android/media/dev.quanta.quanta_app/models',
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();
          expect(tester.takeException(), isNull);

          // Best for your phone badge + Bundle contents strip on MiniCPM5 Tarkh v2.1-S (.tarkh)
          expect(
            find.byKey(const Key('best_for_phone_badge_minicpm5_15b_tarkh_v2_s')),
            findsOneWidget,
          );
          expect(
            find.byKey(const Key('bundle_contents_minicpm5_15b_tarkh_v2_s')),
            findsOneWidget,
          );
          expect(find.textContaining('DSpark-Q4 Hot-16K Drafter'), findsWidgets);
          expect(find.textContaining('3.92 GB'), findsWidgets);

          // Verify all flagship bundles resolve to official multilingual+code drafters
          // (no single-language regression on Code/JSON/EN/ES/JA) and compact sizes.
          final qwen4 = ModelCatalog.all.firstWhere(
            (m) => m.id == 'qwen4_35b_tarkh_v2',
          );
          expect(
            qwen4.bundleDownloadFilesFor(AppLanguage.fr).any(
              (f) => f.fileName == 'qwen4-35b-dflash2-prexon-v9-tarkh-sel-q4.pack',
            ),
            isTrue,
          );
          final inkling = ModelCatalog.all.firstWhere(
            (m) => m.id == 'inkling_2_mini_tarkh_v2',
          );
          expect(
            inkling.bundleDownloadFilesFor(AppLanguage.fr).any(
              (f) => f.fileName == 'inkling2-mini-dflash2-tarkh-v2.pack',
            ),
            isTrue,
          );
          expect(inkling.companions.first.sizeGb, closeTo(0.21, 0.001));

          // Spotlight filter pills: Recommended, Abliterated, With Drafter, 0% Pruned, Vision, All
          expect(
            find.byKey(const Key('spotlight_chip_abliterated')),
            findsOneWidget,
          );
          await tester.ensureVisible(
            find.byKey(const Key('spotlight_chip_withDrafter')),
          );
          await tester.pumpAndSettle();
          await tester.tap(
            find.byKey(const Key('spotlight_chip_withDrafter')),
          );
          await tester.pumpAndSettle();
          expect(
            find.byKey(const Key('catalog_card_minicpm5_15b_tarkh_v2_s')),
            findsOneWidget,
          );
          expect(
            find.byKey(const Key('catalog_card_qwen3_5_0_8b')),
            findsNothing,
          );

          await tester.ensureVisible(
            find.byKey(const Key('spotlight_chip_unpruned')),
          );
          await tester.pumpAndSettle();
          await tester.tap(find.byKey(const Key('spotlight_chip_unpruned')));
          await tester.pumpAndSettle();
          expect(
            find.byKey(const Key('catalog_card_minicpm5_15b_tarkh_v2_s')),
            findsOneWidget,
          );

          // Trigger 1-tap bundle download
          final dlBtn = find.byKey(
            const Key('catalog_download_minicpm5_15b_tarkh_v2_s'),
          );
          await tester.ensureVisible(dlBtn);
          await tester.pumpAndSettle();
          await tester.tap(dlBtn);
          await tester.pumpAndSettle();
          expect(downloaded?.id, 'minicpm5_15b_tarkh_v2_s');
          expect(tester.takeException(), isNull);
        }

        // Verify live unified download progress banner renders cleanly at 360x800
        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.dark(),
            home: Scaffold(
              body: ModelLibrarySheet(
                memory: _makeMemory(totalGib: 7.6, availGib: 5.2),
                storageStats: const StorageStats(
                  availableBytes: 24 * 1073741824,
                  totalBytes: 256 * 1073741824,
                ),
                installedModels: const [],
                onOpenUrl: (_) async {},
                onDownloadBundle: (_) async {},
                onCancelBundleDownload: () {},
                bundleDownloadProgress: (
                  active: true,
                  modelId: 'minicpm5_15b_tarkh_v2',
                  fileIndex: 1,
                  fileCount: 2,
                  fileName: 'MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh',
                  fileBytes: 1024 * 1024 * 1300,
                  fileTotal: 1024 * 1024 * 4100,
                  overallFraction: 0.32,
                  bytesPerSecond: 18.5 * 1024 * 1024,
                  etaSeconds: 152,
                  resumedBytes: 512 * 1024 * 1024,
                  error: null,
                  activeSource: 'hfMirror',
                ),
              ),
            ),
          ),
        );
        await tester.pump();
        expect(find.byKey(const Key('library_storage_gauge')), findsOneWidget);
        expect(find.textContaining('24.0 GB free'), findsOneWidget);
        expect(find.textContaining('File 1/2'), findsWidgets);
        expect(find.text('32%'), findsWidgets);
        expect(find.textContaining('18.5 MB/s'), findsWidgets);
        expect(find.textContaining('2m 32s left'), findsWidgets);
        expect(find.textContaining('Resumed'), findsWidgets);
        expect(tester.takeException(), isNull);
      },
    );
  });

  group('PowerProfile persistence, telemetry & bundle native ops', () {
    test('PrefsStore persists PowerProfile, cpuCapPercent & gpuCapPercent with clamping', () async {
      final store = PrefsStore();
      SharedPreferences.setMockInitialValues({});
      final defaults = await store.load();
      expect(defaults.powerProfile, PowerProfile.sweetSpot);
      expect(defaults.cpuCapPercent, 85);
      expect(defaults.gpuCapPercent, 80);

      await store.save(
        defaults.copyWith(
          powerProfile: PowerProfile.eco,
          cpuCapPercent: 60,
          gpuCapPercent: 35,
        ),
      );
      final eco = await store.load();
      expect(eco.powerProfile, PowerProfile.eco);
      expect(eco.cpuCapPercent, 60);
      expect(eco.gpuCapPercent, 35);

      await store.save(
        defaults.copyWith(
          powerProfile: PowerProfile.max,
          cpuCapPercent: 120, // clamps to 100
          gpuCapPercent: -10, // clamps to 0
        ),
      );
      final clamped = await store.load();
      expect(clamped.powerProfile, PowerProfile.max);
      expect(clamped.cpuCapPercent, 100);
      expect(clamped.gpuCapPercent, 0);
    });

    test('NativeEngine serializes deleteBundle, cleanupOrphans & parses battery telemetry', () async {
      const channel = MethodChannel('test/quanta-bundle-ops');
      final messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      final calls = <MethodCall>[];
      messenger.setMockMethodCallHandler(channel, (call) async {
        calls.add(call);
        switch (call.method) {
          case 'deleteBundle':
            return {
              'deletedCount': 2,
              'freedBytes': 3145728000,
              'cacheFreedBytes': 67108864,
              'deletedNames': ['Nanbeige.gguf', 'nanbeige43-dflash2-q4.pack'],
            };
          case 'cleanupOrphans':
            return {
              'removedCount': 1,
              'freedBytes': 52428800,
              'removedNames': ['.broken.gguf.part'],
            };
          case 'memory':
            return {
              'available': 6 * 1073741824,
              'total': 12 * 1073741824,
              'loaded': true,
              'optimized': true,
              'batteryWatts': 3.85,
              'batteryTempC': 34.2,
            };
        }
        return null;
      });
      addTearDown(() => messenger.setMockMethodCallHandler(channel, null));

      final engine = NativeEngine(channel: channel);
      final deleted = await engine.deleteBundle('folder:models/Nanbeige.gguf');
      expect(deleted.deletedCount, 2);
      expect(deleted.freedBytes, 3145728000);
      expect(deleted.cacheFreedBytes, 67108864);

      final cleaned = await engine.cleanupOrphans();
      expect(cleaned.removedCount, 1);
      expect(cleaned.freedBytes, 52428800);

      final mem = await engine.memory();
      expect(mem.batteryWatts, closeTo(3.85, 0.001));
      expect(mem.batteryTempC, closeTo(34.2, 0.001));
    });

    testWidgets(
      'EngineSheet -> Advanced displays Power & Thermal Efficiency card, live W/°C & updates PowerProfile + sliders',
      (tester) async {
        debugDefaultTargetPlatformOverride = TargetPlatform.android;
        const channel = MethodChannel('test/quanta-power-ui');
        final messenger = tester.binding.defaultBinaryMessenger;
        var orphanCalls = 0;
        messenger.setMockMethodCallHandler(channel, (call) async {
          switch (call.method) {
            case 'available':
              return true;
            case 'list':
              return [
                {
                  'id': 'grp/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf',
                  'name': 'Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf',
                  'bytes': 2641000000,
                  'projector': false,
                  'companion': false,
                  'parts': 1,
                  'source': 'imported',
                },
                {
                  'id': 'grp/nanbeige43-dflash2-q4.pack',
                  'name': 'nanbeige43-dflash2-q4.pack',
                  'bytes': 491000000,
                  'projector': false,
                  'companion': true,
                  'parts': 1,
                  'source': 'imported',
                },
              ];
            case 'memory':
              return {
                'available': 7 * 1073741824,
                'total': 12 * 1073741824,
                'loaded': false,
                'optimized': true,
                'thermalHeadroom': 0.88,
                'batteryWatts': 4.1,
                'batteryTempC': 35.6,
              };
            case 'cleanupOrphans':
              orphanCalls++;
              return {
                'removedCount': 1,
                'freedBytes': 10485760,
                'removedNames': ['.stale.part'],
              };
            case 'bridgeStatus':
            case 'setAutoUnloadOnExit':
              return <String, Object?>{};
          }
          return null;
        });

        final vm = ChatViewModel(
          client: _StubLlamaClient(),
          prefsStore: _MemPrefsStore(
            const ChatSettings(useEmbedded: true, expertMode: true),
          ),
          nativeEngine: NativeEngine(channel: channel),
        );
        addTearDown(() {
          vm.dispose();
          messenger.setMockMethodCallHandler(channel, null);
          debugDefaultTargetPlatformOverride = null;
        });
        await vm.init();

        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.light(),
            home: Scaffold(
              body: EngineSheet(
                viewModel: vm,
                initialTab: EngineHubTab.models,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Installed model shows paired DFlash2 drafter badge & clean orphans button works
        expect(find.textContaining('DFlash2'), findsOneWidget);
        await tester.tap(find.byKey(const Key('clean_orphans_btn')));
        await tester.pumpAndSettle();
        expect(orphanCalls, 1);

        // Open model bundle menu and verify rejected Move bundle action is removed
        await tester.tap(
          find.byKey(
            const Key(
              'model_menu_grp/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf',
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.text('Bundle info (2 files)'), findsOneWidget);
        expect(find.textContaining('Move bundle'), findsNothing);
        expect(find.text('Delete full bundle'), findsOneWidget);

        // Dismiss popup menu before switching tabs
        await tester.tapAt(const Offset(10, 10));
        await tester.pumpAndSettle();

        // Switch to Advanced tab and verify Power & Thermal Efficiency card
        dismissTarkhToast();
        await tester.pump();
        await tester.tap(find.byKey(const Key('hub_tab_advanced')));
        await tester.pumpAndSettle();
        await tester.ensureVisible(find.text('Eco'));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('power_thermal_card')), findsOneWidget);
        expect(find.text('35.6 °C'), findsOneWidget);
        expect(find.text('4.1 W'), findsOneWidget);
        expect(find.text('88%'), findsOneWidget);
        expect(vm.settings.powerProfile, PowerProfile.sweetSpot);

        // Tap Eco segment
        await tester.tap(find.text('Eco'));
        await tester.pumpAndSettle();
        expect(vm.settings.powerProfile, PowerProfile.eco);
        expect(vm.settings.cpuCapPercent, 60);
        expect(vm.settings.gpuCapPercent, 40);

        // Tap Max segment
        await tester.tap(find.text('Max'));
        await tester.pumpAndSettle();
        expect(vm.settings.powerProfile, PowerProfile.max);
        expect(vm.settings.cpuCapPercent, 100);
        expect(vm.settings.gpuCapPercent, 100);
        expect(tester.takeException(), isNull);
      },
    );
  });

  group('Responsive, RTL Arabic, 1.3x text scale & Tablet QA', () {
    testWidgets(
      'SettingsSheet, EngineSheet, HandoffSheet, HistorySheet & ChatScreen have zero overflow at 360x800, 1.3x textScale, RTL Arabic & Light/Dark',
      (tester) async {
        debugDefaultTargetPlatformOverride = TargetPlatform.android;
        final archive = _InMemoryChatArchive([
          SavedChat(
            id: 'chat-1',
            title: 'مرحبا تارخ',
            updatedAt: DateTime(2026, 12, 10),
            preview: 'أهلاً بك! كيف يمكنني مساعدتك اليوم؟',
            messageCount: 2,
          ),
        ]);

        const channel = MethodChannel('test/quanta-rtl-qa');
        final messenger = tester.binding.defaultBinaryMessenger;
        messenger.setMockMethodCallHandler(channel, (call) async {
          switch (call.method) {
            case 'available':
              return true;
            case 'list':
              return [
                {
                  'id': 'folder:models/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf',
                  'name': 'Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf',
                  'bytes': 2641000000,
                  'projector': false,
                  'companion': false,
                  'parts': 1,
                  'source': 'folder',
                },
              ];
            case 'memory':
              return {
                'available': 6 * 1073741824,
                'total': 12 * 1073741824,
                'loaded': false,
                'optimized': true,
                'thermalHeadroom': 0.9,
                'batteryWatts': 3.4,
                'batteryTempC': 33.8,
              };
            case 'modelDirectories':
              return {
                'dropFolder': '/storage/emulated/0/Android/media/dev.quanta.quanta_app/models',
                'internalFolder': '/data/user/0/dev.quanta.quanta_app/no_backup/gguf',
              };
            case 'bridgeStatus':
            case 'setAutoUnloadOnExit':
              return <String, Object?>{};
          }
          return null;
        });

        final vm = ChatViewModel(
          client: _StubLlamaClient(),
          prefsStore: _MemPrefsStore(
            const ChatSettings(
              useEmbedded: true,
              language: AppLanguage.ar,
              themeMode: ThemeMode.dark,
            ),
          ),
          nativeEngine: NativeEngine(channel: channel),
          chatArchive: archive,
        );
        addTearDown(() {
          vm.dispose();
          messenger.setMockMethodCallHandler(channel, null);
          debugDefaultTargetPlatformOverride = null;
        });
        await vm.init();

        tester.view.physicalSize = const Size(360, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        Widget wrapRtl(Widget child, ThemeData theme) => MediaQuery(
          data: const MediaQueryData(
            size: Size(360, 800),
            textScaler: TextScaler.linear(1.3),
          ),
          child: MaterialApp(
            locale: AppLanguage.ar.locale,
            supportedLocales: AppLanguage.supportedLocales,
            localizationsDelegates: GlobalMaterialLocalizations.delegates,
            theme: theme,
            builder: (ctx, w) => Directionality(
              textDirection: TextDirection.rtl,
              child: w!,
            ),
            home: Scaffold(body: child),
          ),
        );

        // 1. SettingsSheet (Arabic RTL + 1.3x + 360x800 + Dark & Light)
        for (final theme in [QuantaTheme.dark(), QuantaTheme.light()]) {
          await tester.pumpWidget(wrapRtl(SettingsSheet(viewModel: vm), theme));
          await tester.pumpAndSettle();
          expect(tester.takeException(), isNull);
        }

        // 2. EngineSheet -> Advanced (including expanded Load settings!) in Arabic RTL + 1.3x
        await tester.pumpWidget(
          wrapRtl(
            EngineSheet(viewModel: vm, initialTab: EngineHubTab.advanced),
            QuantaTheme.dark(),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('power_thermal_card')), findsOneWidget);
        final advErr = tester.takeException();
        expect(
          advErr,
          isNull,
          reason: advErr is FlutterError
              ? advErr.diagnostics.map((d) => d.toDescription()).join('\n')
              : advErr?.toString(),
        );

        // Scroll down and expand Load settings accordion to verify zero dropdown overflow
        final loadSettingsTile = find.byType(ExpansionTile).last;
        await tester.drag(find.byType(ListView).first, const Offset(0, -1400));
        await tester.pumpAndSettle();
        await tester.ensureVisible(loadSettingsTile);
        await tester.pumpAndSettle();
        await tester.tap(loadSettingsTile);
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        // 3. EngineSheet -> Models (Installed + RAM Library) in Arabic RTL + 1.3x
        await tester.pumpWidget(
          wrapRtl(
            EngineSheet(
              key: const ValueKey('engine_models_rtl'),
              viewModel: vm,
              initialTab: EngineHubTab.models,
            ),
            QuantaTheme.light(),
          ),
        );
        await tester.pumpAndSettle();
        final modelsErr = tester.takeException();
        expect(
          modelsErr,
          isNull,
          reason: modelsErr is FlutterError
              ? modelsErr.toStringDeep()
              : modelsErr?.toString(),
        );

        await tester.tap(find.byKey(const Key('models_subtab_library')));
        await tester.pumpAndSettle();
        final libErr = tester.takeException();
        expect(
          libErr,
          isNull,
          reason: libErr is FlutterError
              ? libErr.toStringDeep()
              : libErr?.toString(),
        );

        // 4. HandoffSheet & HistorySheet & ChatScreen in Arabic RTL + 1.3x
        await tester.pumpWidget(
          wrapRtl(HandoffSheet(viewModel: vm), QuantaTheme.dark()),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        await tester.pumpWidget(
          wrapRtl(HistorySheet(viewModel: vm), QuantaTheme.light()),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        await tester.pumpWidget(
          wrapRtl(ChatScreen(viewModel: vm), QuantaTheme.dark()),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        // 5. Tablet 800x1280 layout check
        tester.view.physicalSize = const Size(800, 1280);
        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.light(),
            home: ChatScreen(viewModel: vm),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
      },
    );
  });
}
