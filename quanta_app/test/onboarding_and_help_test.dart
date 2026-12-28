import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/domain/models/app_distribution.dart';
import 'package:quanta_app/domain/models/app_language.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:quanta_app/domain/models/exposure_policy.dart';
import 'package:quanta_app/domain/models/tarkh_guide_content.dart';
import 'package:quanta_app/ui/core/quanta_theme.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';
import 'package:quanta_app/ui/features/help/help_faq_sheet.dart';
import 'package:quanta_app/ui/features/help/onboarding_sheet.dart';

class _MemPrefs extends PrefsStore {
  _MemPrefs(this._settings, {this.onboardingDone = true});
  ChatSettings _settings;
  bool onboardingDone;

  @override
  Future<ChatSettings> load() async => _settings;

  @override
  Future<void> save(ChatSettings settings) async {
    _settings = settings;
  }

  @override
  Future<bool> loadOnboardingCompleted() async => onboardingDone;

  @override
  Future<void> saveOnboardingCompleted(bool completed) async {
    onboardingDone = completed;
  }
}

class _FakeNative extends NativeEngine {
  @override
  Future<bool> available() async => false;

  @override
  Future<List<LocalModel>> list() async => const [];

  @override
  Future<bool> openUrl(String url) async => true;
}

class _FakeClient extends LlamaClient {
  @override
  Future<List<ServedModel>> fetchModels(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 6),
  }) async => const [];
}

void main() {
  tearDown(() {
    TarkhDistribution.debugChannelOverride = null;
  });

  group('Starter tier & phone readiness logic', () {
    test('recommends quickTest for 6 GB RAM phones', () {
      const sixGb = 6 * 1024 * 1024 * 1024;
      expect(
        recommendStarterTier(totalRamBytes: sixGb),
        TarkhStarterTier.quickTest,
      );
    });

    test('recommends fastDaily for 8 GB RAM phones', () {
      const eightGb = 8 * 1024 * 1024 * 1024;
      expect(
        recommendStarterTier(totalRamBytes: eightGb),
        TarkhStarterTier.fastDaily,
      );
    });

    test('recommends proVision for 12 GB phones with >=16 GB free, else fastDaily', () {
      const twelveGb = 12 * 1024 * 1024 * 1024;
      const twentyGb = 20 * 1024 * 1024 * 1024;
      const tenGb = 10 * 1024 * 1024 * 1024;
      expect(
        recommendStarterTier(totalRamBytes: twelveGb, freeStorageBytes: twentyGb),
        TarkhStarterTier.proVision,
      );
      expect(
        recommendStarterTier(totalRamBytes: twelveGb, freeStorageBytes: tenGb),
        TarkhStarterTier.fastDaily,
      );
    });

    test('flags warm battery and low storage clearly', () {
      final warm = evaluatePhoneReadiness(
        lang: AppLanguage.fr,
        totalRamBytes: 12 * 1024 * 1024 * 1024,
        freeStorageBytes: 30 * 1024 * 1024 * 1024,
        batteryTempC: 40.2,
        hasInstalledModel: true,
      );
      expect(warm.level, DeviceReadinessLevel.caution);

      final lowDisk = evaluatePhoneReadiness(
        lang: AppLanguage.en,
        totalRamBytes: 12 * 1024 * 1024 * 1024,
        freeStorageBytes: 1 * 1024 * 1024 * 1024,
        batteryTempC: 31.0,
        hasInstalledModel: false,
      );
      expect(lowDisk.level, DeviceReadinessLevel.actionNeeded);
    });

    test('all 16 locales have non-empty onboarding & FAQ strings without em-dash', () {
      for (final lang in AppLanguage.values) {
        final strings = [
          TarkhGuideStrings.helpTitle(lang),
          TarkhGuideStrings.welcomeTitle(lang),
          TarkhGuideStrings.welcomeSubtitle(lang),
          TarkhGuideStrings.step2Title(lang),
          TarkhGuideStrings.step3Title(lang),
          TarkhGuideStrings.searchFaqHint(lang),
          TarkhGuideStrings.replayTourLabel(lang),
          ...TarkhStarterTier.values.map(
            (t) => TarkhGuideStrings.tierTitle(lang, t),
          ),
        ];
        for (final s in strings) {
          expect(s.trim().isNotEmpty, isTrue, reason: 'Empty string for $lang');
          expect(s.contains('\u2014'), isFalse, reason: 'Em-dash in $lang: $s');
        }
        final faqs = TarkhGuideStrings.faqItems(lang);
        expect(faqs.length, greaterThanOrEqualTo(9));
        for (final item in faqs) {
          expect(item.question.contains('\u2014'), isFalse);
          expect(item.answer.contains('\u2014'), isFalse);
        }
      }
    });

    test('Google Play distribution channel disables in-app APK self-update', () async {
      TarkhDistribution.debugChannelOverride = 'play';
      expect(TarkhDistribution.isPlayStore, isTrue);
      expect(TarkhDistribution.allowSelfUpdate, isFalse);

      final vm = ChatViewModel(
        client: _FakeClient(),
        prefsStore: _MemPrefs(const ChatSettings()),
        nativeEngine: _FakeNative(),
        autoCheckUpdates: false,
      );
      addTearDown(vm.dispose);
      expect(vm.allowSelfUpdate, isFalse);
      expect(await vm.checkForAppUpdate(forceRefresh: true), isNull);

      TarkhDistribution.debugChannelOverride = 'github';
      expect(TarkhDistribution.isPlayStore, isFalse);
      expect(TarkhDistribution.allowSelfUpdate, isTrue);
    });
  });

  group('OnboardingSheet & HelpFaqSheet widgets', () {
    testWidgets('navigates all 3 onboarding steps and completes cleanly', (
      tester,
    ) async {
      final prefs = _MemPrefs(
        const ChatSettings(language: AppLanguage.fr),
        onboardingDone: false,
      );
      final vm = ChatViewModel(
        client: _FakeClient(),
        prefsStore: prefs,
        nativeEngine: _FakeNative(),
        autoCheckUpdates: false,
      );
      await tester.runAsync(() => vm.init());
      addTearDown(vm.dispose);

      await tester.pumpWidget(
        MaterialApp(
          theme: QuantaTheme.light(),
          home: Scaffold(body: OnboardingSheet(viewModel: vm)),
        ),
      );
      await tester.pump(const Duration(milliseconds: 250));

      expect(find.byKey(const Key('onboarding_step1_title')), findsOneWidget);
      expect(find.text('1 / 3'), findsOneWidget);

      await tester.tap(find.byKey(const Key('onboarding_next_btn')));
      await tester.pump(const Duration(milliseconds: 250));
      expect(find.byKey(const Key('onboarding_step2_title')), findsOneWidget);
      expect(find.text('2 / 3'), findsOneWidget);
      expect(find.byKey(const Key('onboarding_tier_fastDaily')), findsOneWidget);

      await tester.tap(find.byKey(const Key('onboarding_next_btn')));
      await tester.pump(const Duration(milliseconds: 250));
      expect(find.byKey(const Key('onboarding_step3_title')), findsOneWidget);
      expect(find.text('3 / 3'), findsOneWidget);

      await tester.tap(find.byKey(const Key('onboarding_done_btn')));
      await tester.pump(const Duration(milliseconds: 250));
      expect(prefs.onboardingDone, isTrue);
    });

    testWidgets('HelpFaqSheet filters FAQ live and supports Eco switch', (
      tester,
    ) async {
      final vm = ChatViewModel(
        client: _FakeClient(),
        prefsStore: _MemPrefs(const ChatSettings(language: AppLanguage.en)),
        nativeEngine: _FakeNative(),
        autoCheckUpdates: false,
      );
      await tester.runAsync(() => vm.init());
      addTearDown(vm.dispose);

      await tester.pumpWidget(
        MaterialApp(
          theme: QuantaTheme.light(),
          home: Scaffold(body: HelpFaqSheet(viewModel: vm)),
        ),
      );
      await tester.pump(const Duration(milliseconds: 250));

      expect(find.byKey(const Key('help_diagnostic_card')), findsOneWidget);
      expect(find.byKey(const Key('faq_item_privacy_airplane')), findsOneWidget);

      await tester.enterText(
        find.byKey(const Key('help_faq_search_field')),
        'TarkhOS',
      );
      await tester.pump(const Duration(milliseconds: 250));
      expect(find.byKey(const Key('faq_item_raspberry_tarkhos')), findsOneWidget);
      expect(find.byKey(const Key('faq_item_privacy_airplane')), findsNothing);

      await tester.tap(find.byKey(const Key('help_diag_eco_chip')));
      await tester.pump(const Duration(milliseconds: 250));
      expect(vm.settings.powerProfile, PowerProfile.eco);
    });
  });
}
