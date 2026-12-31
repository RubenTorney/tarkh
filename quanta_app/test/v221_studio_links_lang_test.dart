import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/data/services/web_search.dart';
import 'package:quanta_app/domain/models/app_language.dart';
import 'package:quanta_app/domain/models/attachment.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:quanta_app/domain/models/model_catalog.dart';
import 'package:quanta_app/ui/core/markdown_view.dart';
import 'package:quanta_app/ui/core/quanta_theme.dart';
import 'package:quanta_app/ui/features/docs/document_studio_sheet.dart';

void main() {
  group('v2.2.1 — 16-Language Response Lock', () {
    test('all 16 AppLanguage locales define response and web search guards', () {
      expect(AppLanguage.values.length, 16);
      for (final lang in AppLanguage.values) {
        expect(lang.responseLanguageDirective.trim(), isNotEmpty);
        expect(lang.webSearchLanguageGuard.trim(), isNotEmpty);
      }
    });

    test('buildChatRequest injects language lock when enforceResponseLanguage=true', () {
      final frReq = buildChatRequest(
        settings: const ChatSettings(language: AppLanguage.fr),
        text: 'Explique le KV cache',
        enforceResponseLanguage: true,
      );
      final msgs = frReq['messages'] as List<dynamic>;
      expect((msgs.first as Map)['role'], 'system');
      expect(
        (msgs.first as Map)['content'] as String,
        contains('Réponds toujours en français'),
      );

      final withCustom = buildChatRequest(
        settings: const ChatSettings(
          language: AppLanguage.ja,
          systemPrompt: 'Be concise.',
        ),
        text: 'こんにちは',
        enforceResponseLanguage: true,
      );
      final sysContent =
          ((withCustom['messages'] as List).first as Map)['content'] as String;
      expect(sysContent, contains('Be concise.'));
      expect(sysContent, contains('日本語'));

      // Photo + foreign-language prompt with enforceResponseLanguage=false must
      // omit the UI language lock so EN UI never forces "C'est quoi?" -> "It is what?".
      final photoReq = buildChatRequest(
        settings: const ChatSettings(language: AppLanguage.en),
        text: "C'est quoi?",
        attachments: [
          QuantaAttachment.fromImageBytes(
            name: 'table.jpg',
            mime: 'image/jpeg',
            bytes: Uint8List.fromList([0xff, 0xd8, 0xff, 0xd9]),
            visionDetail: 'medium',
          ),
        ],
        enforceResponseLanguage: false,
      );
      final photoMsgs = photoReq['messages'] as List<dynamic>;
      final sysMsgs = photoMsgs.where((m) => (m as Map)['role'] == 'system');
      for (final s in sysMsgs) {
        expect((s as Map)['content'] as String, isNot(contains('Always respond in English')));
      }
      final o55Vision = ModelCatalog.visionCompanionFor('MiniCPM-o-5_5-Tarkh-v2-S');
      expect(o55Vision?.fileName, 'MiniCPM-o-5_5-vision-Q8_0-Pad32.gguf');
    });

    test('WebSearchService.formatSearchContext enforces UI language & clickable sources', () {
      final prompt = WebSearchService.formatSearchContext(
        userPrompt: 'Compare Qwen4 et MiniCPM5',
        language: AppLanguage.fr,
        deepResearch: true,
        results: const [
          WebSearchResult(
            title: 'Tarkh Release Notes',
            url: 'https://github.com/RubenTorney/tarkh',
            snippet: 'English benchmark summary for mobile MoE inference.',
            domain: 'github.com',
          ),
        ],
      );
      expect(prompt, contains('en français'));
      expect(prompt, contains('[1]..[1]'));
      expect(prompt, contains('boutons cliquables'));
    });

    test('stripTrailingWebSourcesBlock strips redundant model Sources URL lists cleanly', () {
      const noisy =
          'Le Raspberry Pi 5 est disponible depuis octobre 2023 [1].\n\n'
          '**Sources**\n'
          '1. [ZDNet](https://www.zdnet.fr/actualites/pi5)\n'
          '[2] (https://www.raspberrytips.fr/pi5)';
      expect(
        stripTrailingWebSourcesBlock(noisy),
        'Le Raspberry Pi 5 est disponible depuis octobre 2023 [1].',
      );
      const normal = 'Voici une explication sans section finale.';
      expect(stripTrailingWebSourcesBlock(normal), normal);
    });
  });

  group('v2.2.1 — Clickable Markdown Citations & Links', () {
    testWidgets('inline [1] citation pill invokes onOpenUrl cleanly', (
      tester,
    ) async {
      String? openedUrl;
      String? openedTitle;
      await tester.pumpWidget(
        MaterialApp(
          theme: QuantaTheme.light(),
          home: Scaffold(
            body: QuantaMarkdownView(
              text:
                  'Tarkh achieves zero-swap decode [1]. See [GitHub](https://github.com/RubenTorney/tarkh) or https://rubentorney.com.',
              onOpenUrl: (url, {title}) {
                openedUrl = url;
                openedTitle = title;
              },
              citationSources: const {
                1: (
                  title: 'Tarkh Repo',
                  domain: 'github.com',
                  url: 'https://github.com/RubenTorney/tarkh',
                ),
              },
            ),
          ),
        ),
      );
      await tester.pump();
      expect(find.text('1'), findsOneWidget);
      await tester.tap(find.text('1'));
      await tester.pump();
      expect(openedUrl, 'https://github.com/RubenTorney/tarkh');
      expect(openedTitle, 'Tarkh Repo');
    });
  });

  group('v2.2.1 — Document Studio Live Preview & Export (360x800)', () {
    const sampleDoc = '''
# Q1 Mobile AI Benchmarks

## Performance Summary
| Model | Decode | Context |
| --- | --- | --- |
| Qwen4-35B | 29.7 tok/s | 131K |
| MiniCPM5-15B | 43.5 tok/s | 131K |

## Key Takeaways
- Zero-swap MFlashKV-Edge works automatically
- Works offline across 16 languages
''';

    testWidgets(
      'DocumentStudioSheet switches Word/Excel/PPT/PDF/MD with zero overflow & exports',
      (tester) async {
        tester.view.physicalSize = const Size(360, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        String? exportedFmt;
        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.dark(),
            home: Scaffold(
              body: DocumentStudioSheet.exportPreview(
                title: 'Q1 Mobile AI Benchmarks',
                content: sampleDoc,
                onExport: (fmt, title, content) async {
                  exportedFmt = fmt;
                },
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Starts on Excel because sampleDoc contains a Markdown table
        expect(find.text('Qwen4-35B'), findsOneWidget);

        // Switch to PowerPoint 16:9 deck
        final pptChip = find.byKey(const Key('doc_fmt_pptx'));
        await tester.ensureVisible(pptChip);
        await tester.tap(pptChip);
        await tester.pumpAndSettle();
        expect(find.textContaining('16:9 DECK'), findsOneWidget);

        // Switch to Word (.docx)
        final wordChip = find.byKey(const Key('doc_fmt_docx'));
        await tester.ensureVisible(wordChip);
        await tester.tap(wordChip);
        await tester.pumpAndSettle();
        expect(find.text('WORD · A4'), findsOneWidget);

        // Switch to Markdown (.md)
        final mdChip = find.byKey(const Key('doc_fmt_md'));
        await tester.ensureVisible(mdChip);
        await tester.tap(mdChip);
        await tester.pumpAndSettle();
        expect(find.text('MARKDOWN PREVIEW'), findsOneWidget);

        // Trigger export
        await tester.tap(find.byKey(const Key('doc_studio_export_btn')));
        await tester.pumpAndSettle();
        expect(exportedFmt, 'md');
      },
    );

    testWidgets('inspectAttachment opens CSV attachment in spreadsheet mode', (
      tester,
    ) async {
      await tester.pumpWidget(
        MaterialApp(
          theme: QuantaTheme.light(),
          home: Scaffold(
            body: DocumentStudioSheet.inspectAttachment(
              attachment: const QuantaAttachment(
                name: 'metrics.csv',
                mime: 'text/csv',
                size: 42,
                text: 'Model,TPS\nQwen4,29.7\nMiniCPM5,43.5',
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('metrics.csv'), findsAtLeastNWidgets(1));
      expect(find.text('29.7'), findsOneWidget);
    });
  });
}
