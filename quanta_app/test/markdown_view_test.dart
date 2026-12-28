import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:quanta_app/ui/core/markdown_view.dart';
import 'package:quanta_app/ui/core/quanta_theme.dart';

Widget _wrap(String md) {
  return MaterialApp(
    theme: QuantaTheme.light(),
    home: Scaffold(
      body: SingleChildScrollView(
        child: QuantaMarkdownView(text: md),
      ),
    ),
  );
}

void main() {
  testWidgets('tight ordered list renders sequential 1..4 numbers', (tester) async {
    await tester.pumpWidget(
      _wrap(
        '1. First item\n'
        '2. Second item\n'
        '3. Third item\n'
        '4. Fourth item',
      ),
    );
    expect(find.text('1.'), findsOneWidget);
    expect(find.text('2.'), findsOneWidget);
    expect(find.text('3.'), findsOneWidget);
    expect(find.text('4.'), findsOneWidget);
  });

  testWidgets('loose ordered list with blank lines keeps 1..4 instead of 1, 1, 1, 1', (tester) async {
    await tester.pumpWidget(
      _wrap(
        '1. **Privacy**: Everything runs on device.\n\n'
        '2. **Speed**: Fast speculative decoding.\n\n'
        '3. **Offline**: Works in airplane mode.\n\n'
        '4. **Open source**: Free forever.',
      ),
    );
    expect(find.text('1.'), findsOneWidget);
    expect(find.text('2.'), findsOneWidget);
    expect(find.text('3.'), findsOneWidget);
    expect(find.text('4.'), findsOneWidget);
  });

  testWidgets('ordered list interrupted by sub-bullets preserves explicit numbering', (tester) async {
    await tester.pumpWidget(
      _wrap(
        '1. **Step one**\n'
        '   - detail A\n'
        '   - detail B\n\n'
        '2. **Step two**\n'
        '   - detail C\n\n'
        '3. **Step three**',
      ),
    );
    expect(find.text('1.'), findsOneWidget);
    expect(find.text('2.'), findsOneWidget);
    expect(find.text('3.'), findsOneWidget);
    expect(find.text('•'), findsNWidgets(3));
  });

  testWidgets('CommonMark lazy-numbered loose list increments 1, 2, 3', (tester) async {
    await tester.pumpWidget(
      _wrap(
        '1. Alpha\n\n'
        '1. Beta\n\n'
        '1. Gamma',
      ),
    );
    expect(find.text('1.'), findsOneWidget);
    expect(find.text('2.'), findsOneWidget);
    expect(find.text('3.'), findsOneWidget);
  });

  testWidgets('ordered list starting above 1 after code block keeps start number', (tester) async {
    await tester.pumpWidget(
      _wrap(
        '1. Install dependencies\n\n'
        '```bash\n'
        'echo ok\n'
        '```\n\n'
        '2. Run the app\n'
        '3. Enjoy local AI',
      ),
    );
    expect(find.text('1.'), findsOneWidget);
    expect(find.text('2.'), findsOneWidget);
    expect(find.text('3.'), findsOneWidget);
  });
}
