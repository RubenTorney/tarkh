import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../domain/models/app_language.dart';
import '../../../domain/models/attachment.dart';
import '../../core/markdown_view.dart';
import '../../core/quanta_motion.dart';
import '../../core/quanta_theme.dart';
import '../../widgets/tarkh_toast.dart';

enum DocumentPreviewFormat { docx, xlsx, pptx, pdf, md }

class _SlidePreview {
  const _SlidePreview({required this.title, required this.bullets});
  final String title;
  final List<String> bullets;
}

class _SheetPreview {
  const _SheetPreview({required this.name, required this.rows});
  final String name;
  final List<List<String>> rows;
}

/// Swiss-Monochrome In-App Document Studio & Previewer for Tarkh.
///
/// Supports BOTH:
/// 1. Live format preview + 1-tap export & share (`.docx`, `.xlsx`, `.pptx`, `.pdf`, `.md`)
///    from any AI response.
/// 2. Live in-app reading/previewing of attached files (`.docx`, `.xlsx`, `.pptx`, `.pdf`,
///    `.md`, `.csv`, `.json`, `.html`, code) without leaving Tarkh.
class DocumentStudioSheet extends StatefulWidget {
  const DocumentStudioSheet({
    super.key,
    required this.title,
    required this.content,
    this.initialFormat = DocumentPreviewFormat.docx,
    this.inspectOnly = false,
    this.fileExtension,
    this.onExport,
    this.onOpenUrl,
  });

  factory DocumentStudioSheet.exportPreview({
    required String title,
    required String content,
    required Future<void> Function(String format, String title, String content)
    onExport,
    void Function(String url, {String? title})? onOpenUrl,
  }) {
    final hasTable = _hasMarkdownTable(content);
    return DocumentStudioSheet(
      title: title,
      content: content,
      initialFormat: hasTable
          ? DocumentPreviewFormat.xlsx
          : DocumentPreviewFormat.docx,
      inspectOnly: false,
      onExport: onExport,
      onOpenUrl: onOpenUrl,
    );
  }

  factory DocumentStudioSheet.inspectAttachment({
    required QuantaAttachment attachment,
    Future<void> Function(String format, String title, String content)?
    onExport,
    void Function(String url, {String? title})? onOpenUrl,
  }) {
    final ext = attachment.name.contains('.')
        ? attachment.name.split('.').last.toLowerCase()
        : 'txt';
    final initial = switch (ext) {
      'xlsx' || 'csv' => DocumentPreviewFormat.xlsx,
      'pptx' => DocumentPreviewFormat.pptx,
      'pdf' => DocumentPreviewFormat.pdf,
      'docx' => DocumentPreviewFormat.docx,
      _ => DocumentPreviewFormat.md,
    };
    return DocumentStudioSheet(
      title: attachment.name,
      content: attachment.text ?? '',
      initialFormat: initial,
      inspectOnly: true,
      fileExtension: ext,
      onExport: onExport,
      onOpenUrl: onOpenUrl,
    );
  }

  final String title;
  final String content;
  final DocumentPreviewFormat initialFormat;
  final bool inspectOnly;
  final String? fileExtension;
  final Future<void> Function(String format, String title, String content)?
  onExport;
  final void Function(String url, {String? title})? onOpenUrl;

  static bool _hasMarkdownTable(String md) {
    final lines = md.replaceAll('\r\n', '\n').split('\n');
    for (var i = 0; i + 1 < lines.length; i++) {
      if (lines[i].contains('|') && _isSepRow(lines[i + 1])) return true;
    }
    return false;
  }

  static bool _isSepRow(String line) {
    final t = line.trim().replaceAll(RegExp(r'^\||\|$'), '').trim();
    if (t.isEmpty) return false;
    return t.split('|').every((cell) {
      final c = cell.trim();
      return c.isNotEmpty && RegExp(r'^[-:]+$').hasMatch(c);
    });
  }

  @override
  State<DocumentStudioSheet> createState() => _DocumentStudioSheetState();
}

class _DocumentStudioSheetState extends State<DocumentStudioSheet> {
  late DocumentPreviewFormat _format = widget.initialFormat;
  bool _showRawMarkdown = false;
  bool _exporting = false;
  int _slideIndex = 0;
  int _sheetIndex = 0;
  late final PageController _slideCtrl = PageController();
  late final List<_SlidePreview> _slides = _buildSlides(
    widget.title,
    widget.content,
  );
  late final List<_SheetPreview> _sheets = _buildSheets(
    widget.title,
    widget.content,
    widget.fileExtension,
  );

  @override
  void dispose() {
    _slideCtrl.dispose();
    super.dispose();
  }

  static String _stripMd(String s) => s
      .replaceAllMapped(RegExp(r'\*\*([^*]+)\*\*'), (m) => m.group(1) ?? '')
      .replaceAllMapped(RegExp(r'\*([^*]+)\*'), (m) => m.group(1) ?? '')
      .replaceAllMapped(RegExp(r'`([^`]+)`'), (m) => m.group(1) ?? '')
      .trim();

  static List<String> _splitTableRow(String line) => line
      .trim()
      .replaceAll(RegExp(r'^\||\|$'), '')
      .split('|')
      .map((c) => _stripMd(c))
      .toList();

  static List<_SlidePreview> _buildSlides(String deckTitle, String content) {
    final slides = <_SlidePreview>[];
    var curTitle = deckTitle.isEmpty ? 'Tarkh Presentation' : deckTitle;
    var bullets = <String>[];
    final lines = content.replaceAll('\r\n', '\n').split('\n');
    var inCode = false;
    for (final raw in lines) {
      final t = raw.trim();
      if (t.startsWith('```')) {
        inCode = !inCode;
        continue;
      }
      if (t.isEmpty) continue;
      if (!inCode &&
          (t.startsWith('# ') ||
              t.startsWith('## ') ||
              RegExp(r'^Slide\s+\d+\b', caseSensitive: false).hasMatch(t))) {
        final heading = _stripMd(t.replaceFirst(RegExp(r'^#+\s*'), ''));
        if (bullets.isNotEmpty || slides.isNotEmpty) {
          if (bullets.isNotEmpty || curTitle.isNotEmpty) {
            slides.add(_SlidePreview(title: curTitle, bullets: bullets));
          }
          curTitle = heading.isEmpty ? curTitle : heading;
          bullets = <String>[];
        } else {
          curTitle = heading.isEmpty ? curTitle : heading;
        }
      } else {
        if (!inCode && DocumentStudioSheet._isSepRow(t)) continue;
        final String text;
        if (!inCode && t.contains('|')) {
          final cells = _splitTableRow(t).where((c) => c.isNotEmpty).toList();
          text = cells.length >= 2
              ? '${cells.first} : ${cells.skip(1).join(' · ')}'
              : cells.join(' ');
        } else {
          text = inCode
              ? raw
              : _stripMd(
                  t
                      .replaceFirst(RegExp(r'^[-*]\s+'), '')
                      .replaceFirst(RegExp(r'^\d+\.\s+'), ''),
                );
        }
        if (text.isNotEmpty) {
          bullets.add(text.length > 220 ? '${text.substring(0, 219)}…' : text);
          if (bullets.length >= 7) {
            slides.add(_SlidePreview(title: curTitle, bullets: bullets));
            curTitle = '$curTitle (cont.)';
            bullets = <String>[];
          }
        }
      }
    }
    if (bullets.isNotEmpty || slides.isEmpty) {
      slides.add(_SlidePreview(title: curTitle, bullets: bullets));
    }
    return slides;
  }

  static List<_SheetPreview> _buildSheets(
    String title,
    String content,
    String? ext,
  ) {
    final lines = content.replaceAll('\r\n', '\n').split('\n');
    if (ext == 'csv') {
      final rows = <List<String>>[];
      for (final raw in lines) {
        if (raw.trim().isEmpty) continue;
        rows.add(_parseCsvLine(raw));
      }
      if (rows.isNotEmpty) {
        return [_SheetPreview(name: title, rows: rows)];
      }
    }

    final sheets = <_SheetPreview>[];
    var heading = title.isEmpty ? 'Sheet 1' : title;
    var i = 0;
    var inCode = false;
    while (i < lines.length) {
      final raw = lines[i];
      final t = raw.trim();
      if (t.startsWith('```')) {
        inCode = !inCode;
        i++;
        continue;
      }
      if (!inCode && t.startsWith('#')) {
        final h = _stripMd(t.replaceFirst(RegExp(r'^#+\s*'), ''));
        if (h.isNotEmpty) heading = h;
        i++;
        continue;
      }
      if (!inCode &&
          t.contains('|') &&
          i + 1 < lines.length &&
          DocumentStudioSheet._isSepRow(lines[i + 1])) {
        final rows = <List<String>>[_splitTableRow(raw)];
        i += 2;
        while (i < lines.length) {
          final r = lines[i].trim();
          if (r.isEmpty || !r.contains('|')) break;
          rows.add(_splitTableRow(lines[i]));
          i++;
        }
        if (rows.isNotEmpty) {
          sheets.add(_SheetPreview(name: heading, rows: rows));
        }
        continue;
      }
      i++;
    }
    if (sheets.isNotEmpty) return sheets;

    // Synthesize clean structured table from headings + key/value lines
    final fallback = <List<String>>[
      ['Section', 'Item', 'Details'],
    ];
    var sec = title.isEmpty ? 'Document' : title;
    inCode = false;
    for (final raw in lines) {
      final t = raw.trim();
      if (t.startsWith('```')) {
        inCode = !inCode;
        continue;
      }
      if (t.isEmpty) continue;
      if (!inCode && t.startsWith('#')) {
        final h = _stripMd(t.replaceFirst(RegExp(r'^#+\s*'), ''));
        if (h.isNotEmpty) sec = h;
        continue;
      }
      final clean = _stripMd(
        t
            .replaceFirst(RegExp(r'^[-*]\s+'), '')
            .replaceFirst(RegExp(r'^\d+\.\s+'), ''),
      );
      final colon = clean.indexOf(':');
      if (colon > 0 && colon <= 44 && colon + 1 < clean.length) {
        fallback.add([
          sec,
          clean.substring(0, colon).trim(),
          clean.substring(colon + 1).trim(),
        ]);
      } else {
        fallback.add([sec, clean, '']);
      }
    }
    return [_SheetPreview(name: title.isEmpty ? 'Data' : title, rows: fallback)];
  }

  static List<String> _parseCsvLine(String line) {
    final out = <String>[];
    final buf = StringBuffer();
    var inQuotes = false;
    for (var i = 0; i < line.length; i++) {
      final ch = line[i];
      if (ch == '"') {
        if (inQuotes && i + 1 < line.length && line[i + 1] == '"') {
          buf.write('"');
          i++;
        } else {
          inQuotes = !inQuotes;
        }
      } else if (ch == ',' && !inQuotes) {
        out.add(buf.toString().trim());
        buf.clear();
      } else {
        buf.write(ch);
      }
    }
    out.add(buf.toString().trim());
    return out;
  }

  String _formatCode(DocumentPreviewFormat f) => switch (f) {
    DocumentPreviewFormat.docx => 'docx',
    DocumentPreviewFormat.xlsx => 'xlsx',
    DocumentPreviewFormat.pptx => 'pptx',
    DocumentPreviewFormat.pdf => 'pdf',
    DocumentPreviewFormat.md => 'md',
  };

  String _formatLabel(DocumentPreviewFormat f) => switch (f) {
    DocumentPreviewFormat.docx => 'Word (.docx)',
    DocumentPreviewFormat.xlsx => 'Excel (.xlsx)',
    DocumentPreviewFormat.pptx => 'PPT (.pptx)',
    DocumentPreviewFormat.pdf => 'PDF (.pdf)',
    DocumentPreviewFormat.md => 'Markdown (.md)',
  };

  IconData _formatIcon(DocumentPreviewFormat f) => switch (f) {
    DocumentPreviewFormat.docx => Icons.description_outlined,
    DocumentPreviewFormat.xlsx => Icons.table_chart_outlined,
    DocumentPreviewFormat.pptx => Icons.slideshow_outlined,
    DocumentPreviewFormat.pdf => Icons.picture_as_pdf_outlined,
    DocumentPreviewFormat.md => Icons.article_outlined,
  };

  Future<void> _handleExport() async {
    final exporter = widget.onExport;
    if (exporter == null || _exporting) return;
    setState(() => _exporting = true);
    try {
      await exporter(_formatCode(_format), widget.title, widget.content);
      if (mounted) Navigator.pop(context);
    } finally {
      if (mounted) setState(() => _exporting = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final scheme = Theme.of(context).colorScheme;
    final maxH = MediaQuery.sizeOf(context).height * 0.88;

    return SafeArea(
      top: false,
      child: SizedBox(
        height: maxH,
        child: Padding(
          padding: const EdgeInsets.fromLTRB(16, 4, 16, 14),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              QuantaSheetHeader(
                title: widget.inspectOnly
                    ? context.tr('Document preview', 'Aperçu du document')
                    : context.tr('Document Studio', 'Studio Documents'),
                subtitle: widget.title,
                closeTooltip: context.tr('Close', 'Fermer'),
              ),
              const SizedBox(height: 10),
              // Interactive format pills (Word / Excel / PPT / PDF / Markdown)
              SingleChildScrollView(
                scrollDirection: Axis.horizontal,
                child: Row(
                  children: [
                    for (final f in DocumentPreviewFormat.values) ...[
                      if (f != DocumentPreviewFormat.values.first)
                        const SizedBox(width: 6),
                      ChoiceChip(
                        key: Key('doc_fmt_${f.name}'),
                        selected: _format == f,
                        showCheckmark: false,
                        avatar: Icon(
                          _formatIcon(f),
                          size: 16,
                          color: _format == f
                              ? scheme.onPrimary
                              : scheme.onSurface,
                        ),
                        label: Text(
                          _formatLabel(f),
                          style: TextStyle(
                            fontSize: 12.5,
                            fontWeight: FontWeight.w600,
                            color: _format == f
                                ? scheme.onPrimary
                                : scheme.onSurface,
                          ),
                        ),
                        selectedColor: scheme.primary,
                        backgroundColor: qc.surfaceElevated,
                        side: BorderSide(
                          color: _format == f ? scheme.primary : qc.border,
                        ),
                        onSelected: (_) {
                          HapticFeedback.selectionClick();
                          setState(() => _format = f);
                        },
                      ),
                    ],
                  ],
                ),
              ),
              const SizedBox(height: 10),
              // Live in-app document canvas
              Expanded(
                child: Container(
                  decoration: BoxDecoration(
                    color: qc.surfaceElevated,
                    borderRadius: BorderRadius.circular(16),
                    border: Border.all(color: qc.border),
                  ),
                  clipBehavior: Clip.antiAlias,
                  child: switch (_format) {
                    DocumentPreviewFormat.pptx => _buildSlidesCanvas(
                      context,
                      qc,
                      scheme,
                    ),
                    DocumentPreviewFormat.xlsx => _buildSpreadsheetCanvas(
                      context,
                      qc,
                      scheme,
                    ),
                    DocumentPreviewFormat.md => _buildMarkdownCanvas(
                      context,
                      qc,
                      scheme,
                    ),
                    DocumentPreviewFormat.docx ||
                    DocumentPreviewFormat.pdf => _buildDocumentPageCanvas(
                      context,
                      qc,
                      scheme,
                    ),
                  },
                ),
              ),
              const SizedBox(height: 12),
              // Bottom ergonomic thumb action bar
              Row(
                children: [
                  OutlinedButton.icon(
                    onPressed: () {
                      Clipboard.setData(ClipboardData(text: widget.content));
                      HapticFeedback.lightImpact();
                      showTarkhToast(
                        context,
                        context.tr('Copied to clipboard', 'Copié'),
                      );
                    },
                    icon: const Icon(Icons.copy_rounded, size: 16),
                    label: Text(context.tr('Copy', 'Copier')),
                  ),
                  const SizedBox(width: 10),
                  if (widget.onExport != null)
                    Expanded(
                      child: FilledButton.icon(
                        key: const Key('doc_studio_export_btn'),
                        onPressed: _exporting ? null : _handleExport,
                        icon: _exporting
                            ? SizedBox(
                                width: 16,
                                height: 16,
                                child: CircularProgressIndicator(
                                  strokeWidth: 2,
                                  color: scheme.onPrimary,
                                ),
                              )
                            : const Icon(Icons.ios_share_rounded, size: 17),
                        label: Text(
                          context.tr(
                            'Export ${_formatLabel(_format)}',
                            'Exporter ${_formatLabel(_format)}',
                          ),
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                    )
                  else
                    Expanded(
                      child: FilledButton(
                        onPressed: () => Navigator.pop(context),
                        child: Text(context.tr('Close', 'Fermer')),
                      ),
                    ),
                ],
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildDocumentPageCanvas(
    BuildContext context,
    QuantaColors qc,
    ColorScheme scheme,
  ) {
    final badge = _format == DocumentPreviewFormat.docx
        ? 'WORD · A4'
        : 'PDF · A4';
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
          decoration: BoxDecoration(
            color: qc.surfaceMuted,
            border: Border(bottom: BorderSide(color: qc.border)),
          ),
          child: Row(
            children: [
              Icon(_formatIcon(_format), size: 15, color: scheme.primary),
              const SizedBox(width: 6),
              Expanded(
                child: Text(
                  badge,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontSize: 11.5,
                    fontWeight: FontWeight.w700,
                    letterSpacing: 0.4,
                    color: qc.mutedText,
                  ),
                ),
              ),
              const SizedBox(width: 8),
              Text(
                '${widget.content.length} chars',
                style: TextStyle(fontSize: 11.5, color: qc.mutedText),
              ),
            ],
          ),
        ),
        Expanded(
          child: SingleChildScrollView(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  widget.title,
                  style: TextStyle(
                    fontSize: 18,
                    fontWeight: FontWeight.w700,
                    letterSpacing: -0.3,
                    color: scheme.onSurface,
                  ),
                ),
                const SizedBox(height: 8),
                Divider(height: 1, color: qc.border),
                const SizedBox(height: 12),
                QuantaMarkdownView(
                  text: widget.content,
                  onOpenUrl: widget.onOpenUrl,
                ),
              ],
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildMarkdownCanvas(
    BuildContext context,
    QuantaColors qc,
    ColorScheme scheme,
  ) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 6),
          decoration: BoxDecoration(
            color: qc.surfaceMuted,
            border: Border(bottom: BorderSide(color: qc.border)),
          ),
          child: Row(
            children: [
              Expanded(
                child: Text(
                  _showRawMarkdown ? 'MARKDOWN RAW' : 'MARKDOWN PREVIEW',
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontSize: 11.5,
                    fontWeight: FontWeight.w700,
                    letterSpacing: 0.4,
                    color: qc.mutedText,
                  ),
                ),
              ),
              const SizedBox(width: 6),
              TextButton(
                onPressed: () =>
                    setState(() => _showRawMarkdown = !_showRawMarkdown),
                style: TextButton.styleFrom(
                  visualDensity: VisualDensity.compact,
                  padding: const EdgeInsets.symmetric(horizontal: 8),
                  minimumSize: const Size(0, 32),
                  tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                ),
                child: Text(
                  _showRawMarkdown
                      ? context.tr('Formatted', 'Aperçu')
                      : context.tr('Source', 'Source'),
                  style: const TextStyle(fontSize: 12),
                ),
              ),
            ],
          ),
        ),
        Expanded(
          child: SingleChildScrollView(
            padding: const EdgeInsets.all(16),
            child: _showRawMarkdown
                ? SelectableText(
                    widget.content,
                    style: TextStyle(
                      fontFamily: 'monospace',
                      fontSize: 12.5,
                      height: 1.45,
                      color: scheme.onSurface,
                    ),
                  )
                : QuantaMarkdownView(
                    text: widget.content,
                    onOpenUrl: widget.onOpenUrl,
                  ),
          ),
        ),
      ],
    );
  }

  Widget _buildSpreadsheetCanvas(
    BuildContext context,
    QuantaColors qc,
    ColorScheme scheme,
  ) {
    final safeIdx = _sheetIndex.clamp(0, _sheets.length - 1);
    final sheet = _sheets[safeIdx];
    final maxCols = sheet.rows.fold<int>(
      1,
      (acc, r) => r.length > acc ? r.length : acc,
    );

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 7),
          decoration: BoxDecoration(
            color: qc.surfaceMuted,
            border: Border(bottom: BorderSide(color: qc.border)),
          ),
          child: Row(
            children: [
              Icon(Icons.table_chart_outlined, size: 15, color: scheme.primary),
              const SizedBox(width: 6),
              Expanded(
                child: SingleChildScrollView(
                  scrollDirection: Axis.horizontal,
                  child: Row(
                    children: [
                      for (var i = 0; i < _sheets.length; i++) ...[
                        if (i > 0) const SizedBox(width: 6),
                        InkWell(
                          borderRadius: BorderRadius.circular(8),
                          onTap: () => setState(() => _sheetIndex = i),
                          child: Container(
                            padding: const EdgeInsets.symmetric(
                              horizontal: 8,
                              vertical: 3,
                            ),
                            decoration: BoxDecoration(
                              color: i == safeIdx
                                  ? scheme.primary
                                  : Colors.transparent,
                              borderRadius: BorderRadius.circular(8),
                            ),
                            child: Text(
                              _sheets[i].name,
                              style: TextStyle(
                                fontSize: 11.5,
                                fontWeight: FontWeight.w600,
                                color: i == safeIdx
                                    ? scheme.onPrimary
                                    : qc.mutedText,
                              ),
                            ),
                          ),
                        ),
                      ],
                    ],
                  ),
                ),
              ),
              const SizedBox(width: 8),
              Text(
                '${sheet.rows.length}×$maxCols',
                style: TextStyle(
                  fontSize: 11.5,
                  fontFamily: 'monospace',
                  color: qc.mutedText,
                ),
              ),
            ],
          ),
        ),
        Expanded(
          child: SingleChildScrollView(
            padding: const EdgeInsets.all(10),
            child: SingleChildScrollView(
              scrollDirection: Axis.horizontal,
              child: Table(
                defaultColumnWidth: const IntrinsicColumnWidth(),
                border: TableBorder.all(
                  color: qc.border.withValues(alpha: 0.85),
                  width: 0.7,
                ),
                children: [
                  for (var r = 0; r < sheet.rows.length; r++)
                    TableRow(
                      decoration: BoxDecoration(
                        color: r == 0
                            ? scheme.primary.withValues(alpha: 0.12)
                            : (r.isOdd
                                  ? qc.surfaceMuted.withValues(alpha: 0.4)
                                  : Colors.transparent),
                      ),
                      children: [
                        for (var c = 0; c < maxCols; c++)
                          ConstrainedBox(
                            constraints: const BoxConstraints(
                              minWidth: 72,
                              maxWidth: 260,
                            ),
                            child: Padding(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 10,
                                vertical: 7,
                              ),
                              child: Text(
                                c < sheet.rows[r].length ? sheet.rows[r][c] : '',
                                style: TextStyle(
                                  fontSize: r == 0 ? 12.5 : 12.5,
                                  fontWeight: r == 0
                                      ? FontWeight.w700
                                      : FontWeight.w400,
                                  color: scheme.onSurface,
                                ),
                              ),
                            ),
                          ),
                      ],
                    ),
                ],
              ),
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildSlidesCanvas(
    BuildContext context,
    QuantaColors qc,
    ColorScheme scheme,
  ) {
    final total = _slides.length;
    final cur = _slideIndex.clamp(0, total - 1);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
          decoration: BoxDecoration(
            color: qc.surfaceMuted,
            border: Border(bottom: BorderSide(color: qc.border)),
          ),
          child: Row(
            children: [
              Icon(Icons.slideshow_outlined, size: 15, color: scheme.primary),
              const SizedBox(width: 6),
              Expanded(
                child: Text(
                  '16:9 DECK · ${cur + 1} / $total',
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontSize: 11.5,
                    fontWeight: FontWeight.w700,
                    letterSpacing: 0.4,
                    color: qc.mutedText,
                  ),
                ),
              ),
              IconButton(
                visualDensity: VisualDensity.compact,
                icon: const Icon(Icons.chevron_left_rounded, size: 20),
                onPressed: cur > 0
                    ? () {
                        _slideCtrl.previousPage(
                          duration: const Duration(milliseconds: 220),
                          curve: Curves.easeOut,
                        );
                      }
                    : null,
              ),
              IconButton(
                visualDensity: VisualDensity.compact,
                icon: const Icon(Icons.chevron_right_rounded, size: 20),
                onPressed: cur + 1 < total
                    ? () {
                        _slideCtrl.nextPage(
                          duration: const Duration(milliseconds: 220),
                          curve: Curves.easeOut,
                        );
                      }
                    : null,
              ),
            ],
          ),
        ),
        Expanded(
          child: PageView.builder(
            controller: _slideCtrl,
            itemCount: total,
            onPageChanged: (idx) => setState(() => _slideIndex = idx),
            itemBuilder: (context, idx) {
              final slide = _slides[idx];
              return Padding(
                padding: const EdgeInsets.all(14),
                child: Center(
                  child: AspectRatio(
                    aspectRatio: 16 / 10,
                    child: Container(
                      decoration: BoxDecoration(
                        color: Theme.of(context).scaffoldBackgroundColor,
                        borderRadius: BorderRadius.circular(14),
                        border: Border.all(color: qc.border, width: 1.2),
                      ),
                      clipBehavior: Clip.antiAlias,
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          Container(height: 4, color: scheme.primary),
                          Expanded(
                            child: SingleChildScrollView(
                              padding: const EdgeInsets.fromLTRB(16, 14, 16, 10),
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  Text(
                                    slide.title,
                                    style: TextStyle(
                                      fontSize: 16.5,
                                      fontWeight: FontWeight.w700,
                                      letterSpacing: -0.3,
                                      color: scheme.onSurface,
                                    ),
                                  ),
                                  const SizedBox(height: 10),
                                  for (final b in slide.bullets)
                                    Padding(
                                      padding: const EdgeInsets.only(bottom: 6),
                                      child: Row(
                                        crossAxisAlignment:
                                            CrossAxisAlignment.start,
                                        children: [
                                          Text(
                                            '•  ',
                                            style: TextStyle(
                                              fontWeight: FontWeight.w700,
                                              color: scheme.primary,
                                            ),
                                          ),
                                          Expanded(
                                            child: Text(
                                              b,
                                              style: TextStyle(
                                                fontSize: 13,
                                                height: 1.38,
                                                color: scheme.onSurface,
                                              ),
                                            ),
                                          ),
                                        ],
                                      ),
                                    ),
                                ],
                              ),
                            ),
                          ),
                          Padding(
                            padding: const EdgeInsets.fromLTRB(16, 4, 16, 8),
                            child: Text(
                              'Tarkh · Slide ${idx + 1} / $total',
                              style: TextStyle(
                                fontSize: 10.5,
                                color: qc.mutedText,
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              );
            },
          ),
        ),
      ],
    );
  }
}
