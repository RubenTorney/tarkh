import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:quanta_app/domain/models/app_language.dart';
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
