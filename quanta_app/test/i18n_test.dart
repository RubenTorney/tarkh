import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:quanta_app/domain/models/app_language.dart';
import 'package:quanta_app/domain/models/app_translations.dart';
import 'package:quanta_app/main.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';

void main() {
  test('AppLanguage resolves all 16 locales including zh-Hans / zh-Hant & RTL', () {
    expect(AppLanguage.values.length, 16);
    expect(AppLanguage.supportedLocales.length, 16);
    expect(
      AppLanguage.fromLocale(const Locale('zh', 'CN')),
      AppLanguage.zh,
    );
    expect(
      AppLanguage.fromLocale(
        const Locale.fromSubtags(languageCode: 'zh', scriptCode: 'Hans'),
      ),
      AppLanguage.zh,
    );
    expect(
      AppLanguage.fromLocale(const Locale('zh', 'TW')),
      AppLanguage.zhHant,
    );
    expect(
      AppLanguage.fromLocale(const Locale('zh', 'HK')),
      AppLanguage.zhHant,
    );
    expect(AppLanguage.fromLocale(const Locale('ja', 'JP')), AppLanguage.ja);
    expect(AppLanguage.fromLocale(const Locale('ko', 'KR')), AppLanguage.ko);
    expect(AppLanguage.fromLocale(const Locale('pt', 'BR')), AppLanguage.pt);
    expect(AppLanguage.fromLocale(const Locale('ru', 'RU')), AppLanguage.ru);
    expect(AppLanguage.fromLocale(const Locale('vi', 'VN')), AppLanguage.vi);
    expect(AppLanguage.fromLocale(const Locale('id', 'ID')), AppLanguage.id);
    expect(AppLanguage.fromLocale(const Locale('th', 'TH')), AppLanguage.th);
    expect(AppLanguage.fromLocale(const Locale('hi', 'IN')), AppLanguage.hi);
    expect(AppLanguage.fromLocale(const Locale('ar', 'SA')), AppLanguage.ar);
    expect(AppLanguage.ar.isRtl, isTrue);
    expect(AppLanguage.zh.isRtl, isFalse);
  });

  test('All 14 generated languages translate static and dynamic UI strings', () {
    final samples = <String>[
      'Settings',
      'Choose language',
      'Generation settings',
      'Models',
      'Temperature · 0.70',
      'Installed (4)',
      'Delete 3 selected chats?',
      'KV Cache hit: 120 / 200 tokens reused (60%)',
    ];
    for (final lang in AppLanguage.values) {
      if (lang == AppLanguage.en || lang == AppLanguage.fr) continue;
      for (final en in samples) {
        final out = lang.text(en, en);
        expect(
          out,
          isNot(equals(en)),
          reason: '${lang.code} did not translate "$en"',
        );
        expect(out.trim(), isNotEmpty);
      }
      // Verify placeholders were substituted cleanly (no raw {0}/{1})
      expect(lang.text('Installed (4)', 'Installés (4)'), contains('4'));
      expect(
        lang.text('Installed (4)', 'Installés (4)'),
        isNot(contains('{0}')),
      );
      expect(
        lang.text('Temperature · 0.70', 'Température · 0.70'),
        contains('0.70'),
      );
    }
  });

  test('All 14 non-EN/FR languages have 100% keyset parity & translate Tarkh v2.0 UX/Security strings (incl. German)', () {
    final nonEnFr = AppLanguage.values
        .where((l) => l != AppLanguage.en && l != AppLanguage.fr)
        .toList();
    expect(nonEnFr.length, 14);
    final deKeys = kAppTranslations[AppLanguage.de]!.keys.toSet();
    expect(deKeys.length, greaterThanOrEqualTo(800));
    for (final lang in nonEnFr) {
      final table = kAppTranslations[lang];
      expect(table, isNotNull, reason: 'Missing table for ${lang.code}');
      expect(
        table!.keys.toSet(),
        equals(deKeys),
        reason: 'Keyset drift detected for ${lang.code}',
      );
    }

    final v2Samples = <String>[
      'Engine failed to start',
      'Download failed',
      'Retry download',
      'Connection error',
      'Not enough storage',
      'Switch to Eco',
      'Revoke paired PCs',
      'Connect PC (USB-C)',
      'Started a new chat',
      'Undo',
      'Allow Tarkh Desktop to connect? Code: 123-456',
      'Tap to load Qwen4 (skipped auto-reload to protect memory)',
      'Balanced',
      'Catalog',
    ];
    for (final lang in nonEnFr) {
      for (final en in v2Samples) {
        final out = lang.text(en, en);
        expect(
          out.trim(),
          isNotEmpty,
          reason: '${lang.code} returned empty translation for "$en"',
        );
        expect(
          out,
          isNot(contains('{0}')),
          reason: '${lang.code} left raw {0} placeholder for "$en"',
        );
        expect(
          out,
          isNot(contains('{1}')),
          reason: '${lang.code} left raw {1} placeholder for "$en"',
        );
      }
      // Explicitly verify German translates key security & UX strings away from English
      if (lang == AppLanguage.de) {
        expect(lang.text('Engine failed to start', ''), isNot('Engine failed to start'));
        expect(lang.text('Download failed', ''), isNot('Download failed'));
        expect(lang.text('Not enough storage', ''), isNot('Not enough storage'));
        expect(lang.text('Revoke paired PCs', ''), isNot('Revoke paired PCs'));
        expect(lang.text('Switch to Eco', ''), isNot('Switch to Eco'));
        expect(lang.text('Started a new chat', ''), isNot('Started a new chat'));
        expect(
          lang.text('Allow Tarkh Desktop to connect? Code: 123-456', ''),
          allOf(contains('Tarkh Desktop'), contains('123-456'), isNot(startsWith('Allow '))),
        );
      }
    }
  });

  testWidgets('1-tap top bar quick language switcher switches live to Chinese & Japanese', (
    tester,
  ) async {
    tester.view.physicalSize = const Size(1080, 2340);
    tester.view.devicePixelRatio = 2.5;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    final vm = ChatViewModel();
    await tester.pumpWidget(QuantaApp(viewModel: vm));
    await tester.pumpAndSettle();

    // Top bar badge shows EN initially
    expect(find.text('EN'), findsOneWidget);

    // Tap quick language pill
    await tester.tap(find.text('EN'));
    await tester.pumpAndSettle();

    // Language picker sheet displays Chinese & Japanese
    expect(find.text('简体中文'), findsOneWidget);
    expect(find.text('日本語'), findsAtLeastNWidgets(1));

    // Select Simplified Chinese (简体中文)
    await tester.tap(find.text('简体中文'));
    await tester.pumpAndSettle();
    expect(vm.settings.language, AppLanguage.zh);
    expect(find.text('中文'), findsOneWidget);

    // Switch quickly to Arabic and verify RTL directionality
    await tester.tap(find.text('中文'));
    await tester.pumpAndSettle();
    await tester.scrollUntilVisible(
      find.text('العربية'),
      200,
      scrollable: find.byType(Scrollable).last,
    );
    await tester.tap(find.text('العربية'));
    await tester.pumpAndSettle();
    expect(vm.settings.language, AppLanguage.ar);
    expect(
      Directionality.of(tester.element(find.text('عربي'))),
      TextDirection.rtl,
    );
  });
}
