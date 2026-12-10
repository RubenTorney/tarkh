import 'dart:async';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:material_ui/material_ui.dart';

import '../../../data/services/native_engine.dart';
import '../../../data/services/speech_input.dart';
import '../../../domain/models/app_language.dart';
import '../../../domain/models/attachment.dart';
import '../../../domain/models/chat_message.dart';
import '../../../domain/models/peer_pairing.dart';
import '../../core/markdown_view.dart';
import '../../core/quanta_motion.dart';
import '../../core/quanta_theme.dart';
import '../bench/bench_sheet.dart';
import '../bench/context_bench_sheet.dart';
import '../browser/browser_use_sheet.dart';
import '../image/image_studio_sheet.dart';
import '../models/engine_sheet.dart';
import '../models/handoff_sheet.dart';
import '../settings/language_picker_sheet.dart';
import '../settings/settings_sheet.dart';
import 'chat_view_model.dart';
import 'history_sheet.dart';

enum _PhotoCompressionPreset {
  eco(768, 76, 'Eco · 768px', 'Éco · 768px'),
  balanced(1024, 82, 'Optimal · 1024px', 'Optimal · 1024px'),
  hd(1536, 88, 'HD · 1536px', 'HD · 1536px');

  const _PhotoCompressionPreset(
    this.maxDim,
    this.quality,
    this.labelEn,
    this.labelFr,
  );

  final int maxDim;
  final int quality;
  final String labelEn;
  final String labelFr;

  String label(BuildContext context) => context.tr(labelEn, labelFr);
}

/// Image generation is disabled in the UI until per-block Adreno Vulkan
/// chunking resolves the mobile KGSL watchdog timeout.
const bool _kImageStudioEnabled = bool.fromEnvironment(
  'TARKH_IMAGE_STUDIO',
  defaultValue: false,
);

/// Browser-Use agent is disabled in the release UI for now.
const bool _kBrowserUseEnabled = bool.fromEnvironment(
  'TARKH_BROWSER_USE',
  defaultValue: false,
);

class ChatScreen extends StatefulWidget {
  const ChatScreen({super.key, required this.viewModel});

  final ChatViewModel viewModel;

  @override
  State<ChatScreen> createState() => _ChatScreenState();
}

class _ChatScreenState extends State<ChatScreen> with TickerProviderStateMixin {
  final _promptCtrl = TextEditingController();
  final _scrollCtrl = ScrollController();
  final _imagePicker = ImagePicker();
  bool _pickingAttachment = false;
  bool _showScrollDown = false;
  _PhotoCompressionPreset _photoPreset = _PhotoCompressionPreset.balanced;
  final _speech = const SpeechInput();
  int _speechCounter = 0;
  int? _speechId;
  bool _speechStopping = false;
  String _speechPrefix = '';
  int _lastArrivalNonce = 0;
  bool _handoffBusy = false;

  late final AnimationController _sendAnimCtrl = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 420),
  );
  late final AnimationController _arriveAnimCtrl = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 540),
    value: 1.0, // resting fully onscreen (Offset.zero)
  );

  bool get _dictating => _speechId != null;

  @override
  void initState() {
    super.initState();
    widget.viewModel.addListener(_onModelChanged);
    _scrollCtrl.addListener(_onScroll);
    if (NativeEngine.isAndroid) _speech.listen(_onSpeechUpdate);
    if (widget.viewModel.arrivalMotionNonce > 0) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (mounted) _onModelChanged();
      });
    }
  }

  @override
  void dispose() {
    widget.viewModel.removeListener(_onModelChanged);
    _scrollCtrl.removeListener(_onScroll);
    _sendAnimCtrl.dispose();
    _arriveAnimCtrl.dispose();
    if (NativeEngine.isAndroid) {
      _speech.listen(null);
      if (_dictating) unawaited(_speech.cancel().catchError((Object _) {}));
    }
    _promptCtrl.dispose();
    _scrollCtrl.dispose();
    super.dispose();
  }

  void _onScroll() {
    if (!_scrollCtrl.hasClients) return;
    final distFromBottom =
        _scrollCtrl.position.maxScrollExtent - _scrollCtrl.offset;
    final shouldShow = distFromBottom > 140;
    if (shouldShow != _showScrollDown && mounted) {
      setState(() => _showScrollDown = shouldShow);
    }
  }

  void _scrollToBottom({bool immediate = false}) {
    if (!_scrollCtrl.hasClients) return;
    final target = _scrollCtrl.position.maxScrollExtent;
    if (immediate) {
      _scrollCtrl.jumpTo(target);
    } else {
      _scrollCtrl.animateTo(
        target,
        duration: const Duration(milliseconds: 220),
        curve: QuantaMotion.spring,
      );
    }
  }

  void _onModelChanged() {
    if (!mounted) return;
    final vm = widget.viewModel;
    if (vm.arrivalMotionNonce != _lastArrivalNonce) {
      _lastArrivalNonce = vm.arrivalMotionNonce;
      final reduceMotion = MediaQuery.maybeDisableAnimationsOf(context) ?? false;
      if (reduceMotion) {
        _arriveAnimCtrl.value = 1.0;
      } else {
        HapticFeedback.mediumImpact();
        _arriveAnimCtrl.forward(from: 0.0);
      }
    }
    final notice = vm.consumeContinuityNotice();
    if (notice != null && notice.isNotEmpty) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (mounted) _showSnack(notice);
      });
    }
    if (vm.messages.isNotEmpty) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (!_scrollCtrl.hasClients) return;
        final dist = _scrollCtrl.position.maxScrollExtent - _scrollCtrl.offset;
        // Never yank the user away if they intentionally scrolled up to read earlier messages.
        if (dist < 140) {
          _scrollCtrl.animateTo(
            _scrollCtrl.position.maxScrollExtent,
            duration: const Duration(milliseconds: 160),
            curve: Curves.easeOutCubic,
          );
        }
      });
    }
  }

  void _showSnack(String msg) {
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(content: Text(msg), duration: const Duration(seconds: 2)),
    );
  }

  void _onSpeechUpdate(SpeechUpdate update) {
    if (!mounted || update.id != _speechId) return;
    if (update.text case final words? when words.isNotEmpty) {
      final text = _speechPrefix.isEmpty ? words : '$_speechPrefix $words';
      _promptCtrl.value = TextEditingValue(
        text: text,
        selection: TextSelection.collapsed(offset: text.length),
      );
    }
    if (update.finished) {
      setState(() {
        _speechId = null;
        _speechStopping = false;
      });
      if (update.error case final error?) _showSnack(error);
    }
  }

  Future<void> _toggleSpeech() async {
    if (_speechStopping) return;
    final old = _speechId;
    final id = old ?? ++_speechCounter;
    if (old == null) {
      FocusScope.of(context).unfocus();
      _speechPrefix = _promptCtrl.text.trimRight();
      setState(() => _speechId = id);
    } else {
      setState(() => _speechStopping = true);
    }
    try {
      if (old == null) {
        await _speech.start(id, widget.viewModel.settings.language.speechLocaleTag);
      } else {
        await _speech.stop();
      }
    } on Exception catch (error) {
      if (mounted && id == _speechId) {
        setState(() {
          _speechId = null;
          _speechStopping = false;
        });
        final message = error is PlatformException ? error.message : null;
        _showSnack(
          message ??
              context.tr(
                'Dictation is unavailable.',
                'La dictée est indisponible.',
              ),
        );
      }
    }
  }

  void _cancelSpeech() {
    if (!_dictating) return;
    setState(() {
      _speechId = null;
      _speechStopping = false;
    });
    unawaited(_speech.cancel().catchError((Object _) {}));
  }

  Future<void> _pickImage(ImageSource source) async {
    if (_pickingAttachment) return;
    _pickingAttachment = true;
    final language = widget.viewModel.settings.language;
    final preset = _photoPreset;
    try {
      final picked = await _imagePicker.pickImage(
        source: source,
        maxWidth: preset.maxDim.toDouble(),
        maxHeight: preset.maxDim.toDouble(),
        imageQuality: preset.quality,
      );
      if (picked == null || !mounted) return;
      final rawBytes = await picked.readAsBytes();
      if (!mounted) return;
      final lower = picked.name.toLowerCase();
      final fallbackMime = lower.endsWith('.png')
          ? 'image/png'
          : lower.endsWith('.webp')
          ? 'image/webp'
          : lower.endsWith('.gif')
          ? 'image/gif'
          : 'image/jpeg';
      final prepared = await widget.viewModel.prepareCompressedImage(
        name: picked.name,
        fallbackMime: fallbackMime,
        rawBytes: rawBytes,
        maxDim: preset.maxDim,
        quality: preset.quality,
      );
      if (!mounted) return;
      if (prepared.attachment.size > maxUploadBytes) {
        throw FormatException(
          language.text('The image exceeds 8 MiB.', 'L’image dépasse 8 Mio.'),
        );
      }
      widget.viewModel.addAttachment(prepared.attachment);
      HapticFeedback.lightImpact();
      final finalSize = formatCompactBytes(prepared.attachment.size);
      final dims = prepared.width > 0 && prepared.height > 0
          ? '${prepared.width}×${prepared.height} · '
          : '';
      if (prepared.originalBytes > prepared.attachment.size + 8192) {
        final pct =
            ((1 - prepared.attachment.size / prepared.originalBytes) * 100)
                .round();
        _showSnack(
          context.tr(
            'Photo optimized · $dims$finalSize (−$pct%)',
            'Photo optimisée · $dims$finalSize (−$pct %)',
          ),
        );
      }
    } catch (err) {
      if (mounted) _showSnack(err.toString());
    } finally {
      _pickingAttachment = false;
    }
  }

  Future<void> _pickTextFile() async {
    if (_pickingAttachment) return;
    _pickingAttachment = true;
    final language = widget.viewModel.settings.language;
    try {
      final files = await FilePicker.pickFiles(
        type: FileType.custom,
        allowedExtensions: [
          'txt',
          'md',
          'json',
          'jsonl',
          'csv',
          'tsv',
          'log',
          'xml',
          'yaml',
          'yml',
          'py',
          'dart',
          'cpp',
          'c',
          'h',
          'hpp',
          'rs',
          'js',
          'ts',
          'kt',
          'java',
          'go',
          'sh',
          'sql',
          'html',
          'css',
          'toml',
          if (NativeEngine.isAndroid) ...['pdf', 'docx', 'pptx'],
        ],
      );
      for (final file in files) {
        try {
          final len = await file.length();
          if (len != null && len > maxUploadBytes) {
            throw FormatException(
              language.text(
                '${file.name} exceeds 8 MiB.',
                '${file.name} dépasse 8 Mio.',
              ),
            );
          }
          final bytes = await file.readAsBytes();
          if (!mounted) return;
          final vm = widget.viewModel;
          final extension = file.name.split('.').last.toLowerCase();
          final attachment =
              extension == 'pdf' || extension == 'docx' || extension == 'pptx'
              ? await vm.extractDocument(
                  name: file.name,
                  bytes: bytes,
                  extension: extension,
                )
              : QuantaAttachment.fromTextBytes(
                  name: file.name,
                  mime: 'text/plain',
                  bytes: bytes,
                );
          if (mounted) vm.addAttachment(attachment);
        } catch (error) {
          if (mounted) {
            _showSnack(
              error is PlatformException
                  ? error.message ?? error.code
                  : error.toString(),
            );
          }
        }
      }
    } catch (error) {
      if (mounted) _showSnack(error.toString());
    } finally {
      _pickingAttachment = false;
    }
  }

  void _showAttachPicker() {
    _cancelSpeech();
    HapticFeedback.selectionClick();
    final vm = widget.viewModel;
    final visionStatus = vm.visionStatus;
    final visionDisabled = !vm.effectiveVisionActive;
    showQuantaModalSheet<void>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setSheetState) {
          final qc = Theme.of(ctx).extension<QuantaColors>()!;
          final primary = Theme.of(ctx).colorScheme.primary;
          return SafeArea(
            top: false,
            child: Padding(
              padding: const EdgeInsets.fromLTRB(16, 4, 16, 16),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  QuantaSheetHeader(
                    title: context.tr('Attach to message', 'Joindre au message'),
                    subtitle: visionDisabled
                        ? (visionStatus == VisionAvailability.availableOff
                            ? context.tr(
                                'Vision paused — enable Vision to send photos',
                                'Vision en pause — activez Vision pour envoyer des photos',
                              )
                            : vm.isLocalQuantaCoreTextOnly
                            ? context.tr(
                                'This Quanta Core model runs text-only — use Qwen4 + mmproj, a standard VLM GGUF, or a remote server',
                                'Ce modèle Quanta Core tourne en texte seul — utilisez Qwen4 + mmproj, un VLM GGUF standard ou un serveur distant',
                              )
                            : context.tr(
                                'Text-only model — import an mmproj projector for photos',
                                'Modèle texte seul — importez un projecteur mmproj pour la vision',
                              ))
                        : context.tr(
                            'Vision active · photos auto-compressed on device',
                            'Vision active · photos compressées sur l’appareil',
                          ),
                    closeTooltip: context.tr('Close', 'Fermer'),
                  ),
                  const SizedBox(height: 14),
                  if (!visionDisabled) ...[
                    QuantaEntrance(
                      delay: const Duration(milliseconds: 20),
                      child: Container(
                        padding: const EdgeInsets.all(10),
                        decoration: BoxDecoration(
                          color: qc.surfaceMuted.withValues(alpha: 0.65),
                          borderRadius: BorderRadius.circular(14),
                          border: Border.all(color: qc.border),
                        ),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Row(
                              children: [
                                Icon(
                                  Icons.compress_rounded,
                                  size: 14,
                                  color: qc.ok,
                                ),
                                const SizedBox(width: 6),
                                Text(
                                  context.tr(
                                    'ON-DEVICE PHOTO COMPRESSION',
                                    'COMPRESSION PHOTO LOCALE',
                                  ),
                                  style: TextStyle(
                                    fontFamily: 'monospace',
                                    fontSize: 10.5,
                                    fontWeight: FontWeight.w700,
                                    letterSpacing: 0.4,
                                    color: qc.mutedText,
                                  ),
                                ),
                              ],
                            ),
                            const SizedBox(height: 8),
                            Row(
                              children: [
                                for (final p in _PhotoCompressionPreset.values)
                                  Expanded(
                                    child: Padding(
                                      padding: EdgeInsets.only(
                                        right: p == _PhotoCompressionPreset.hd
                                            ? 0
                                            : 6,
                                      ),
                                      child: QuantaPressScale(
                                        haptic: true,
                                        onTap: () {
                                          setState(() => _photoPreset = p);
                                          setSheetState(() {});
                                        },
                                        child: AnimatedContainer(
                                          duration: QuantaMotion.micro,
                                          curve: QuantaMotion.snappy,
                                          padding: const EdgeInsets.symmetric(
                                            vertical: 7,
                                          ),
                                          decoration: BoxDecoration(
                                            color: _photoPreset == p
                                                ? primary
                                                : qc.surfaceElevated,
                                            borderRadius:
                                                BorderRadius.circular(10),
                                            border: Border.all(
                                              color: _photoPreset == p
                                                  ? primary
                                                  : qc.border,
                                            ),
                                          ),
                                          alignment: Alignment.center,
                                          child: Text(
                                            p.label(ctx),
                                            maxLines: 1,
                                            overflow: TextOverflow.ellipsis,
                                            style: TextStyle(
                                              fontSize: 11,
                                              fontWeight: FontWeight.w600,
                                              color: _photoPreset == p
                                                  ? Theme.of(ctx)
                                                      .colorScheme
                                                      .onPrimary
                                                  : Theme.of(ctx)
                                                      .colorScheme
                                                      .onSurface,
                                            ),
                                          ),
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
                    const SizedBox(height: 10),
                  ],
                  QuantaEntrance(
                    delay: const Duration(milliseconds: 35),
                    child: Column(
                      children: [
                        if (_kBrowserUseEnabled || _kImageStudioEnabled) ...[
                          Row(
                            children: [
                              if (_kBrowserUseEnabled)
                                Expanded(
                                  child: _LocalToolTile(
                                    key: const Key('tool_tile_browser_use'),
                                    icon: Icons.travel_explore_rounded,
                                    title: context.tr('Web Agent', 'Agent Web'),
                                    subtitle: context.tr(
                                      'Local browsing',
                                      'Navigation locale',
                                    ),
                                    onTap: () {
                                      Navigator.pop(ctx);
                                      _openBrowserUse();
                                    },
                                  ),
                                ),
                              if (_kBrowserUseEnabled && _kImageStudioEnabled)
                                const SizedBox(width: 8),
                              if (_kImageStudioEnabled)
                                Expanded(
                                  child: _LocalToolTile(
                                    key: const Key('tool_tile_image_studio'),
                                    icon: Icons.auto_awesome_outlined,
                                    title: context.tr(
                                      'Image Studio',
                                      'Studio Image',
                                    ),
                                    subtitle: 'Ming 4,85 Go · RGBA',
                                    onTap: () {
                                      Navigator.pop(ctx);
                                      _openImageStudio();
                                    },
                                  ),
                                ),
                            ],
                          ),
                          const SizedBox(height: 8),
                        ],
                        Row(
                          children: [
                            Expanded(
                              child: _LocalToolTile(
                                key: const Key('tool_tile_camera'),
                                icon: Icons.photo_camera_outlined,
                                title: context.tr(
                                  'Take a photo',
                                  'Photo / Caméra',
                                ),
                                subtitle: visionDisabled
                                    ? context.tr(
                                        'Requires Vision',
                                        'Vision requise',
                                      )
                                    : context.tr(
                                        'Local vision',
                                        'Vision locale',
                                      ),
                                enabled: !visionDisabled,
                                onTap: () {
                                  Navigator.pop(ctx);
                                  _pickImage(ImageSource.camera);
                                },
                              ),
                            ),
                            const SizedBox(width: 8),
                            Expanded(
                              child: _LocalToolTile(
                                key: const Key('tool_tile_document'),
                                icon: Icons.description_outlined,
                                title: context.tr(
                                  'File / PDF',
                                  'Fichier / PDF',
                                ),
                                subtitle: context.tr(
                                  'Offline analysis',
                                  'Analyse hors-ligne',
                                ),
                                onTap: () {
                                  Navigator.pop(ctx);
                                  _pickTextFile();
                                },
                              ),
                            ),
                          ],
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 8),
                  QuantaEntrance(
                    delay: const Duration(milliseconds: 70),
                    child: _SheetActionCard(
                      icon: visionStatus == VisionAvailability.active
                          ? Icons.photo_library_outlined
                          : visionStatus == VisionAvailability.availableOff
                          ? Icons.visibility_off_outlined
                          : Icons.hide_image_outlined,
                      title: context.tr(
                        'Choose from gallery',
                        'Image depuis la galerie',
                      ),
                      subtitle: visionDisabled
                          ? (visionStatus == VisionAvailability.availableOff
                              ? context.tr(
                                  'Tap Vision in the bar to enable',
                                  'Activez Vision dans la barre',
                                )
                              : vm.isLocalQuantaCoreTextOnly
                              ? context.tr(
                                  'Requires a standard VLM GGUF or remote Vision server',
                                  'Nécessite un VLM GGUF standard ou un serveur Vision distant',
                                )
                              : context.tr(
                                  'Import an mmproj projector in Models',
                                  'Importez un projecteur mmproj dans Modèles',
                                ))
                          : context.tr(
                              'Smart resize for fast local vision prefill',
                              'Redimensionnement rapide pour la vision locale',
                            ),
                      enabled: !visionDisabled,
                      onTap: () {
                        Navigator.pop(ctx);
                        _pickImage(ImageSource.gallery);
                      },
                    ),
                  ),
                  const SizedBox(height: 10),
                  // Quick-actions strip (Mockup 3: Think / Web Search / Share Engine >)
                  Wrap(
                    spacing: 8,
                    runSpacing: 6,
                    children: [
                      FilterChip(
                        key: const Key('tool_strip_think'),
                        visualDensity: VisualDensity.compact,
                        showCheckmark: false,
                        selected: vm.settings.think,
                        label: Text(
                          vm.settings.think
                              ? context.tr('Think: On', 'Réflexion : On')
                              : context.tr('Think: Off', 'Réflexion : Off'),
                          style: const TextStyle(fontSize: 12),
                        ),
                        onSelected: (v) {
                          vm.updateSettings(vm.settings.copyWith(think: v));
                          setSheetState(() {});
                        },
                      ),
                      FilterChip(
                        key: const Key('tool_strip_web'),
                        visualDensity: VisualDensity.compact,
                        showCheckmark: false,
                        selected: vm.settings.webSearch,
                        label: Text(
                          context.tr('Web Search', 'Recherche Web'),
                          style: const TextStyle(fontSize: 12),
                        ),
                        onSelected: (v) {
                          vm.updateSettings(
                            vm.settings.copyWith(webSearch: v),
                          );
                          setSheetState(() {});
                        },
                      ),
                      ActionChip(
                        key: const Key('tool_strip_share'),
                        visualDensity: VisualDensity.compact,
                        label: Text(
                          context.tr('Share Engine ›', 'Partager Moteur ›'),
                          style: const TextStyle(fontSize: 12),
                        ),
                        onPressed: () {
                          Navigator.pop(ctx);
                          _openModels(initialTab: EngineHubTab.share);
                        },
                      ),
                    ],
                  ),
                ],
              ),
            ),
          );
        },
      ),
    );
  }

  Future<void> _exportDeliverable({
    required String format,
    required String title,
    required String content,
    String? language,
  }) async {
    if (!NativeEngine.isAndroid) {
      await Clipboard.setData(ClipboardData(text: content));
      if (mounted) {
        _showSnack(
          context.tr(
            'Copied to clipboard (file export is Android-native)',
            'Copié dans le presse-papiers (export fichier natif Android)',
          ),
        );
      }
      return;
    }
    try {
      final res = await widget.viewModel.exportDeliverable(
        format: format,
        title: title,
        content: content,
        language: language,
      );
      if (mounted) {
        _showSnack(
          context.tr('Exported ${res.name}', 'Exporté : ${res.name}'),
        );
      }
    } catch (err) {
      if (mounted) _showSnack(err.toString());
    }
  }

  void _showExportSheet(String content) {
    HapticFeedback.selectionClick();
    final firstLine = content
        .split('\n')
        .map((l) => l.replaceAll(RegExp(r'^[#*\s-]+'), '').trim())
        .firstWhere((l) => l.isNotEmpty, orElse: () => 'Tarkh Document');
    final title = firstLine.length > 48 ? firstLine.substring(0, 48) : firstLine;
    showQuantaModalSheet<void>(
      context: context,
      builder: (ctx) => SafeArea(
        top: false,
        child: Padding(
          padding: const EdgeInsets.fromLTRB(16, 4, 16, 16),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              QuantaSheetHeader(
                title: context.tr(
                  'Export deliverable',
                  'Exporter le livrable',
                ),
                subtitle: title,
                closeTooltip: context.tr('Close', 'Fermer'),
              ),
              const SizedBox(height: 14),
              QuantaEntrance(
                delay: const Duration(milliseconds: 30),
                child: _SheetActionCard(
                  icon: Icons.picture_as_pdf_outlined,
                  title: context.tr('PDF Document (.pdf)', 'Document PDF (.pdf)'),
                  subtitle: context.tr(
                    'Formatted A4 report with headings & code blocks',
                    'Rapport A4 mis en page avec titres et blocs de code',
                  ),
                  enabled: true,
                  accent: true,
                  onTap: () {
                    Navigator.pop(ctx);
                    _exportDeliverable(
                      format: 'pdf',
                      title: title,
                      content: content,
                    );
                  },
                ),
              ),
              const SizedBox(height: 8),
              QuantaEntrance(
                delay: const Duration(milliseconds: 65),
                child: _SheetActionCard(
                  icon: Icons.slideshow_outlined,
                  title: context.tr(
                    'PowerPoint Deck (.pptx)',
                    'Présentation PowerPoint (.pptx)',
                  ),
                  subtitle: context.tr(
                    '16:9 slides split automatically from headings',
                    'Diapositives 16:9 découpées automatiquement par titres',
                  ),
                  enabled: true,
                  onTap: () {
                    Navigator.pop(ctx);
                    _exportDeliverable(
                      format: 'pptx',
                      title: title,
                      content: content,
                    );
                  },
                ),
              ),
              const SizedBox(height: 8),
              QuantaEntrance(
                delay: const Duration(milliseconds: 100),
                child: _SheetActionCard(
                  icon: Icons.article_outlined,
                  title: context.tr('Rich Markdown (.md)', 'Markdown enrichi (.md)'),
                  subtitle: context.tr(
                    'Ready for Obsidian, GitHub, Notion or VS Code',
                    'Prêt pour Obsidian, GitHub, Notion ou VS Code',
                  ),
                  enabled: true,
                  onTap: () {
                    Navigator.pop(ctx);
                    _exportDeliverable(
                      format: 'md',
                      title: title,
                      content: content,
                    );
                  },
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  void _openHistory() {
    _cancelSpeech();
    HapticFeedback.selectionClick();
    showQuantaModalSheet<void>(
      context: context,
      builder: (_) => HistorySheet(viewModel: widget.viewModel),
    );
  }

  void _openModels({EngineHubTab? initialTab}) {
    _cancelSpeech();
    HapticFeedback.selectionClick();
    showQuantaModalSheet<void>(
      context: context,
      builder: (_) => EngineSheet(
        viewModel: widget.viewModel,
        initialTab: initialTab,
      ),
    );
  }

  void _openHandoff() {
    _cancelSpeech();
    HapticFeedback.selectionClick();
    showQuantaModalSheet<void>(
      context: context,
      builder: (_) => HandoffSheet(
        viewModel: widget.viewModel,
        onTriggerSendMotion: _runSendHandoffMotion,
      ),
    );
  }

  Future<void> _runSendHandoffMotion(SavedPeer? target) async {
    if (_handoffBusy || !mounted) return;
    setState(() => _handoffBusy = true);
    final reduceMotion = MediaQuery.maybeDisableAnimationsOf(context) ?? false;
    try {
      // Load/verify the local engine first while keeping the UI onscreen with progress,
      // so the phone never sits blank during a slow model load.
      final ready = await widget.viewModel.ensureHostEngineReady();
      if (!ready || !mounted) return;
      HapticFeedback.mediumImpact();
      final handoffFuture = widget.viewModel.handoffToPeer(
        target: target,
        enableWifi: false,
        enableBluetooth: true,
      );
      if (!reduceMotion) {
        await Future.wait<void>([
          _sendAnimCtrl.forward(from: 0.0),
          handoffFuture.then((_) {}),
        ]);
      } else {
        await handoffFuture;
      }
    } finally {
      if (mounted) {
        // Snap cleanly back to the Host Dock state instead of rewinding backwards.
        _sendAnimCtrl.value = 0.0;
        setState(() => _handoffBusy = false);
      }
    }
  }

  void _openImageStudio() {
    _cancelSpeech();
    HapticFeedback.selectionClick();
    final settings = widget.viewModel.settings;
    showQuantaModalSheet<void>(
      context: context,
      builder: (_) => ImageStudioSheet(
        defaultPeerUrl: settings.endpoint.startsWith('http://127.0.0.1')
            ? null
            : settings.endpoint,
        defaultApiKey: settings.apiKey,
        onAttachImage: (attachment, prompt) {
          widget.viewModel.addAttachment(attachment);
          if (_promptCtrl.text.trim().isEmpty && prompt.isNotEmpty) {
            _promptCtrl.text = prompt;
          }
          _showSnack(
            context.tr(
              'Generated RGBA image attached to chat.',
              'Image RGBA générée jointe à la discussion.',
            ),
          );
        },
      ),
    );
  }

  void _openBrowserUse() {
    _cancelSpeech();
    HapticFeedback.selectionClick();
    final draft = _promptCtrl.text.trim();
    showQuantaModalSheet<void>(
      context: context,
      builder: (_) => BrowserUseSheet(
        viewModel: widget.viewModel,
        initialGoal: draft.isNotEmpty ? draft : null,
        onInsertResult: (summary) {
          final trimmed = summary.trim();
          if (trimmed.isEmpty) return;
          final existing = _promptCtrl.text.trim();
          _promptCtrl.text = existing.isEmpty
              ? trimmed
              : '$existing\n\n$trimmed';
          _promptCtrl.selection = TextSelection.collapsed(
            offset: _promptCtrl.text.length,
          );
          if (mounted) {
            setState(() {});
            _showSnack(
              context.tr(
                'Browser-Use result inserted into composer.',
                'Résultat Browser-Use inséré dans le message.',
              ),
            );
          }
        },
      ),
    );
  }

  void _openSettings() {
    _cancelSpeech();
    HapticFeedback.selectionClick();
    showQuantaModalSheet<void>(
      context: context,
      builder: (_) => SettingsSheet(viewModel: widget.viewModel),
    );
  }

  void _openBench() {
    _cancelSpeech();
    HapticFeedback.selectionClick();
    showQuantaModalSheet<void>(
      context: context,
      backgroundColor: Theme.of(context).scaffoldBackgroundColor,
      showDragHandle: widget.viewModel.canBenchmarkContext,
      builder: (_) => widget.viewModel.canBenchmarkContext
          ? ContextBenchSheet(viewModel: widget.viewModel)
          : BenchSheet(viewModel: widget.viewModel),
    );
  }

  void _submit() {
    final text = _promptCtrl.text.trim();
    if (_dictating || (text.isEmpty && widget.viewModel.attachments.isEmpty)) {
      return;
    }
    HapticFeedback.lightImpact();
    final vm = widget.viewModel;
    final operation = vm.sendMessage(text);
    if (vm.isGenerating) _promptCtrl.clear();
    unawaited(operation);
  }

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final scheme = Theme.of(context).colorScheme;
    final isDark = Theme.of(context).brightness == Brightness.dark;

    return ListenableBuilder(
      listenable: widget.viewModel,
      builder: (context, _) {
        final vm = widget.viewModel;
        final s = vm.settings;
        final isConnected =
            vm.connectionState == EngineConnectionState.connected;

        return AnnotatedRegion<SystemUiOverlayStyle>(
          value: (isDark
                  ? SystemUiOverlayStyle.light
                  : SystemUiOverlayStyle.dark)
              .copyWith(
                statusBarColor: Colors.transparent,
                systemNavigationBarColor: Theme.of(
                  context,
                ).scaffoldBackgroundColor,
                systemNavigationBarIconBrightness: isDark
                    ? Brightness.light
                    : Brightness.dark,
              ),
          child: Scaffold(
          body: AnimatedBuilder(
            animation: Listenable.merge([_sendAnimCtrl, _arriveAnimCtrl]),
            builder: (context, child) {
              const continuityCurve = Cubic(0.22, 1.0, 0.36, 1.0);
              final arriveT = continuityCurve.transform(_arriveAnimCtrl.value);
              final sendT = continuityCurve.transform(_sendAnimCtrl.value);
              final dx = (1.0 - arriveT) - (sendT * 1.05);
              final scale = (1.0 - (1.0 - arriveT) * 0.015) * (1.0 - sendT * 0.04);
              final showSheen = _arriveAnimCtrl.isAnimating;
              return Stack(
                children: [
                  FractionalTranslation(
                    key: const Key('continuity_arrival_curtain'),
                    translation: Offset(dx, 0.0),
                    child: Transform.scale(
                      scale: scale,
                      child: Opacity(
                        opacity: (1.0 - sendT * 0.35).clamp(0.0, 1.0),
                        child: child,
                      ),
                    ),
                  ),
                  if (showSheen)
                    Positioned.fill(
                      child: IgnorePointer(
                        child: Align(
                          alignment: Alignment(1.0 - 2.0 * arriveT, 0.0),
                          child: Container(
                            width: 3,
                            decoration: BoxDecoration(
                              color: const Color(0xFF2D6A4F).withValues(
                                alpha: (1.0 - arriveT).clamp(0.0, 0.9),
                              ),
                              boxShadow: [
                                BoxShadow(
                                  color: const Color(0xFF2D6A4F).withValues(
                                    alpha: 0.35 * (1.0 - arriveT),
                                  ),
                                  blurRadius: 16,
                                  spreadRadius: 2,
                                ),
                              ],
                            ),
                          ),
                        ),
                      ),
                    ),
                ],
              );
            },
            child: SafeArea(
            child: Center(
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 860),
                child: Column(
              children: [
                // Ultra-clean single-row Apple/ChatGPT top bar
                Padding(
                  padding: const EdgeInsets.fromLTRB(8, 4, 6, 4),
                  child: Row(
                    children: [
                      if (vm.hasChatArchive)
                        IconButton(
                          tooltip: context.tr('Chats', 'Discussions'),
                          visualDensity: VisualDensity.compact,
                          onPressed: _openHistory,
                          icon: const Icon(Icons.menu_rounded, size: 22),
                        ),
                      Expanded(
                        child: InkWell(
                          onTap: vm.initialized ? _openModels : null,
                          borderRadius: BorderRadius.circular(14),
                          child: Padding(
                            padding: const EdgeInsets.symmetric(
                              horizontal: 6,
                              vertical: 4,
                            ),
                            child: Row(
                              children: [
                                _TarkhAvatar(size: 28, radius: 8),
                                const SizedBox(width: 9),
                                Expanded(
                                  child: Column(
                                    crossAxisAlignment:
                                        CrossAxisAlignment.start,
                                    mainAxisSize: MainAxisSize.min,
                                    children: [
                                      Row(
                                        mainAxisSize: MainAxisSize.min,
                                        children: [
                                          Flexible(
                                            child: Text(
                                              'Tarkh',
                                              maxLines: 1,
                                              overflow: TextOverflow.ellipsis,
                                              style: TextStyle(
                                                fontSize: 15.5,
                                                fontWeight: FontWeight.w700,
                                                letterSpacing: -0.3,
                                                color: scheme.onSurface,
                                              ),
                                            ),
                                          ),
                                          const SizedBox(width: 6),
                                          Container(
                                            width: 6.5,
                                            height: 6.5,
                                            decoration: BoxDecoration(
                                              shape: BoxShape.circle,
                                              color: vm.isLoading
                                                  ? scheme.primary
                                                  : isConnected
                                                  ? qc.ok
                                                  : qc.mutedText.withValues(
                                                      alpha: 0.45,
                                                    ),
                                            ),
                                          ),
                                          const SizedBox(width: 2),
                                          Icon(
                                            Icons.keyboard_arrow_down_rounded,
                                            size: 16,
                                            color: qc.mutedText,
                                          ),
                                        ],
                                      ),
                                      Row(
                                        children: [
                                          Flexible(
                                            child: Text(
                                              vm.announcedModel,
                                              maxLines: 1,
                                              overflow: TextOverflow.ellipsis,
                                              style: TextStyle(
                                                fontSize: 11.5,
                                                color: qc.mutedText,
                                                height: 1.15,
                                              ),
                                            ),
                                          ),
                                          if (isConnected) ...[
                                            const SizedBox(width: 5),
                                            _VisionStatusBadge(
                                              status: vm.visionStatus,
                                            ),
                                          ],
                                        ],
                                      ),
                                    ],
                                  ),
                                ),
                              ],
                            ),
                          ),
                        ),
                      ),
                      _ContinuityRolePill(
                        key: const Key('continuity_role_pill'),
                        role: vm.deviceRole,
                        clients: vm.remoteBridge.continuityClients,
                        hasSavedPeers: vm.savedPeers.isNotEmpty ||
                            vm.suggestedHandoffTargetName != null,
                        onTap: _openHandoff,
                      ),
                      const SizedBox(width: 2),
                      if (MediaQuery.sizeOf(context).width >= 380)
                        IconButton(
                          padding: EdgeInsets.zero,
                          constraints: const BoxConstraints.tightFor(
                            width: 34,
                            height: 34,
                          ),
                          icon: AnimatedSwitcher(
                            duration: QuantaMotion.fast,
                            transitionBuilder: (child, anim) =>
                                RotationTransition(
                                  turns: Tween<double>(begin: 0.78, end: 1.0)
                                      .animate(
                                        CurvedAnimation(
                                          parent: anim,
                                          curve: QuantaMotion.spring,
                                        ),
                                      ),
                                  child: FadeTransition(
                                    opacity: anim,
                                    child: child,
                                  ),
                                ),
                            child: Icon(
                              isDark
                                  ? Icons.light_mode_outlined
                                  : Icons.dark_mode_outlined,
                              key: ValueKey(isDark),
                              size: 19,
                            ),
                          ),
                          tooltip: isDark
                              ? context.tr('Light theme', 'Mode clair')
                              : context.tr('Dark theme', 'Mode sombre'),
                          onPressed: () {
                            HapticFeedback.selectionClick();
                            vm.toggleTheme(
                              isDark ? Brightness.dark : Brightness.light,
                            );
                          },
                        ),
                      IconButton(
                        padding: EdgeInsets.zero,
                        constraints: const BoxConstraints.tightFor(
                          width: 34,
                          height: 34,
                        ),
                        icon: const Icon(Icons.edit_note_rounded, size: 22),
                        tooltip: context.tr('New chat', 'Nouvelle discussion'),
                        onPressed: vm.messages.isEmpty && vm.attachments.isEmpty
                            ? null
                            : () {
                                _cancelSpeech();
                                vm.clearChat();
                                _promptCtrl.clear();
                              },
                      ),
                      if (MediaQuery.sizeOf(context).width >= 340)
                        Tooltip(
                          message: context.tr(
                            'Switch language',
                            'Changer de langue',
                          ),
                          child: InkWell(
                            borderRadius: BorderRadius.circular(8),
                            onTap: () {
                              HapticFeedback.selectionClick();
                              showLanguagePickerSheet(context, vm);
                            },
                            child: Container(
                              height: 28,
                              padding: const EdgeInsets.symmetric(horizontal: 7),
                              alignment: Alignment.center,
                              decoration: BoxDecoration(
                                color: scheme.surfaceContainerHighest.withValues(
                                  alpha: 0.72,
                                ),
                                borderRadius: BorderRadius.circular(8),
                                border: Border.all(
                                  color: scheme.outlineVariant.withValues(
                                    alpha: 0.55,
                                  ),
                                ),
                              ),
                              child: Row(
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  Icon(
                                    Icons.translate_rounded,
                                    size: 13,
                                    color: scheme.onSurface,
                                  ),
                                  const SizedBox(width: 3),
                                  Text(
                                    vm.settings.language.shortBadge,
                                    style: Theme.of(context)
                                        .textTheme
                                        .labelSmall
                                        ?.copyWith(
                                          fontWeight: FontWeight.w700,
                                          fontSize: 10.5,
                                          letterSpacing: 0.1,
                                        ),
                                  ),
                                ],
                              ),
                            ),
                          ),
                        ),
                      IconButton(
                        padding: EdgeInsets.zero,
                        constraints: const BoxConstraints.tightFor(
                          width: 34,
                          height: 34,
                        ),
                        onPressed: _openSettings,
                        tooltip: context.tr('Settings', 'Réglages'),
                        icon: const Icon(Icons.tune_rounded, size: 20),
                      ),
                      SizedBox(
                        width: 34,
                        height: 34,
                        child: PopupMenuButton<String>(
                          padding: EdgeInsets.zero,
                          tooltip: context.tr('More options', 'Plus d’options'),
                          icon: const Icon(Icons.more_horiz_rounded, size: 21),
                        onSelected: (option) {
                          if (option == 'language') {
                            showLanguagePickerSheet(context, vm);
                          } else if (_kBrowserUseEnabled && option == 'browser') {
                            _openBrowserUse();
                          } else if (option == 'bench') {
                            _openBench();
                          } else if (option == 'cache') {
                            final cleared = context.tr(
                              'Chat cache cleared',
                              'Cache du chat purgé',
                            );
                            unawaited(
                              vm.purgeContextCache().then((_) {
                                if (!mounted) return;
                                _showSnack(vm.engineError ?? cleared);
                              }),
                            );
                          } else {
                            vm.toggleTheme(
                              isDark ? Brightness.dark : Brightness.light,
                            );
                          }
                        },
                        itemBuilder: (_) => [
                          PopupMenuItem(
                            value: 'language',
                            child: Row(
                              children: [
                                const Icon(Icons.translate_rounded, size: 18),
                                const SizedBox(width: 10),
                                Flexible(
                                  child: Text(
                                    '${context.tr('Language', 'Langue')} · ${vm.settings.language.nativeName}',
                                    overflow: TextOverflow.ellipsis,
                                  ),
                                ),
                              ],
                            ),
                          ),
                          if (_kBrowserUseEnabled)
                            PopupMenuItem(
                              value: 'browser',
                              child: Row(
                                children: [
                                  const Icon(
                                    Icons.travel_explore_rounded,
                                    size: 18,
                                  ),
                                  const SizedBox(width: 10),
                                  Flexible(
                                    child: Text(
                                      context.tr('Browser-Use', 'Browser-Use'),
                                      overflow: TextOverflow.ellipsis,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          PopupMenuItem(
                            value: 'bench',
                            child: Row(
                              children: const [
                                Icon(Icons.speed_rounded, size: 18),
                                SizedBox(width: 10),
                                Text('Benchmark'),
                              ],
                            ),
                          ),
                          if (vm.nativeAvailable)
                            PopupMenuItem(
                              value: 'cache',
                              enabled: vm.canPurgeContext,
                              child: Row(
                                children: [
                                  const Icon(
                                    Icons.cleaning_services_outlined,
                                    size: 18,
                                  ),
                                  const SizedBox(width: 10),
                                  Text(
                                    context.tr(
                                      'Clear chat cache',
                                      'Purger le cache du chat',
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          PopupMenuItem(
                            value: 'theme',
                            child: Row(
                              children: [
                                Icon(
                                  isDark
                                      ? Icons.light_mode_outlined
                                      : Icons.dark_mode_outlined,
                                  size: 18,
                                ),
                                const SizedBox(width: 10),
                                Text(
                                  isDark
                                      ? context.tr('Light theme', 'Mode clair')
                                      : context.tr('Dark theme', 'Mode sombre'),
                                ),
                              ],
                            ),
                          ),
                        ],
                        ),
                      ),
                    ],
                  ),
                ),
                // Whisper-thin top separator
                Container(
                  height: 0.6,
                  color: qc.border.withValues(alpha: 0.55),
                ),
                // Contextual Tarkh Continuity Dock (zero clutter in solo mode!)
                AnimatedSize(
                  duration: QuantaMotion.fast,
                  curve: QuantaMotion.spring,
                  alignment: Alignment.topCenter,
                  child: _ContinuityDock(
                    key: const Key('continuity_dock'),
                    viewModel: vm,
                    busy: _handoffBusy,
                    onSwipeSend: (peer) => _runSendHandoffMotion(peer),
                    onOpenHub: _openHandoff,
                  ),
                ),
                // Spacious transcript viewport + floating Apple scroll-to-bottom pill
                Expanded(
                  child: Stack(
                    children: [
                      vm.messages.isEmpty
                          ? _EmptyWelcome(
                              onChooseModel: vm.canSend ? null : _openModels,
                              onSelectPrompt: (p) {
                                _promptCtrl.text = p;
                                setState(() {});
                              },
                            )
                          : ListView.separated(
                              controller: _scrollCtrl,
                              physics: const BouncingScrollPhysics(
                                parent: AlwaysScrollableScrollPhysics(),
                              ),
                              padding: const EdgeInsets.fromLTRB(
                                16,
                                18,
                                16,
                                24,
                              ),
                              itemCount: vm.messages.length,
                              separatorBuilder: (_, _) =>
                                  const SizedBox(height: 22),
                              itemBuilder: (context, index) => RepaintBoundary(
                                child: _MessageTile(
                                  key: ValueKey(
                                    'msg_${index}_${vm.messages[index].role.name}',
                                  ),
                                  message: vm.messages[index],
                                  prefillProgress: vm.prefillProgress,
                                  isSearchingWeb:
                                      index == vm.messages.length - 1 &&
                                      vm.isSearchingWeb,
                                  onExport: () => _showExportSheet(
                                    vm.messages[index].text,
                                  ),
                                  onExportCode: (lang, code) =>
                                      _exportDeliverable(
                                        format: 'code',
                                        title: 'tarkh-$lang',
                                        content: code,
                                        language: lang,
                                      ),
                                  onRegenerate:
                                      index == vm.messages.length - 1 &&
                                          vm.canRegenerate
                                      ? () => unawaited(vm.regenerateLast())
                                      : null,
                                  onEditUser:
                                      index == vm.messages.length - 2 &&
                                          vm.canEditLastUser
                                      ? () {
                                          final edited = vm
                                              .prepareEditLastUser();
                                          if (edited != null) {
                                            _promptCtrl.value =
                                                TextEditingValue(
                                                  text: edited,
                                                  selection:
                                                      TextSelection.collapsed(
                                                        offset: edited.length,
                                                      ),
                                                );
                                            setState(() {});
                                          }
                                        }
                                      : null,
                                ),
                              ),
                            ),
                      if (vm.messages.isNotEmpty)
                        Positioned(
                          right: 16,
                          bottom: 10,
                          child: IgnorePointer(
                            ignoring: !_showScrollDown,
                            child: AnimatedSlide(
                              duration: QuantaMotion.fast,
                              curve: QuantaMotion.spring,
                              offset: _showScrollDown
                                  ? Offset.zero
                                  : const Offset(0, 0.5),
                              child: AnimatedOpacity(
                                duration: QuantaMotion.fast,
                                opacity: _showScrollDown ? 1.0 : 0.0,
                                child: QuantaPressScale(
                                  haptic: true,
                                  onTap: _scrollToBottom,
                                  child: Container(
                                    width: 36,
                                    height: 36,
                                    decoration: BoxDecoration(
                                      color: qc.surfaceElevated,
                                      shape: BoxShape.circle,
                                      border: Border.all(color: qc.border),
                                      boxShadow: [
                                        BoxShadow(
                                          color: Colors.black.withValues(
                                            alpha: isDark ? 0.4 : 0.10,
                                          ),
                                          blurRadius: 12,
                                          offset: const Offset(0, 3),
                                        ),
                                      ],
                                    ),
                                    child: Icon(
                                      Icons.arrow_downward_rounded,
                                      size: 18,
                                      color: scheme.onSurface,
                                    ),
                                  ),
                                ),
                              ),
                            ),
                          ),
                        ),
                    ],
                  ),
                ),
                // Floating minimalist Apple/ChatGPT pill composer
                Padding(
                  padding: const EdgeInsets.fromLTRB(12, 4, 12, 10),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      AnimatedSize(
                        duration: QuantaMotion.fast,
                        curve: QuantaMotion.spring,
                        child: vm.attachments.isEmpty
                            ? const SizedBox.shrink()
                            : Padding(
                                padding: const EdgeInsets.only(bottom: 8),
                                child: SizedBox(
                                  height: 66,
                                  child: ListView.separated(
                                    scrollDirection: Axis.horizontal,
                                    itemCount: vm.attachments.length,
                                    separatorBuilder: (_, _) =>
                                        const SizedBox(width: 8),
                                    itemBuilder: (context, idx) {
                                      final file = vm.attachments[idx];
                                      if (file.bytes != null) {
                                        final tag =
                                            'draft_img_${idx}_${file.size}';
                                        return QuantaEntrance(
                                          duration: QuantaMotion.fast,
                                          offsetY: 6,
                                          child: _ComposerPhotoCard(
                                            bytes: file.bytes!,
                                            sizeLabel: formatCompactBytes(
                                              file.size,
                                            ),
                                            heroTag: tag,
                                            onTap: () => showQuantaPhotoLightbox(
                                              context: context,
                                              bytes: file.bytes!,
                                              title: file.name,
                                              subtitle: formatCompactBytes(
                                                file.size,
                                              ),
                                              heroTag: tag,
                                            ),
                                            onRemove: () {
                                              HapticFeedback.selectionClick();
                                              vm.removeAttachmentAt(idx);
                                            },
                                          ),
                                        );
                                      }
                                      return Align(
                                        alignment: Alignment.center,
                                        child: Chip(
                                          visualDensity: VisualDensity.compact,
                                          avatar: const Icon(
                                            Icons.description_outlined,
                                            size: 15,
                                          ),
                                          label: Text(
                                            '${file.name} · ${formatCompactBytes(file.size)}',
                                            overflow: TextOverflow.ellipsis,
                                            style: const TextStyle(
                                              fontSize: 12,
                                            ),
                                          ),
                                          onDeleted: () {
                                            HapticFeedback.selectionClick();
                                            vm.removeAttachmentAt(idx);
                                          },
                                        ),
                                      );
                                    },
                                  ),
                                ),
                              ),
                      ),
                      Container(
                        decoration: BoxDecoration(
                          color: qc.surfaceElevated,
                          borderRadius: BorderRadius.circular(26),
                          border: Border.all(
                            color: _dictating
                                ? qc.err.withValues(alpha: 0.7)
                                : qc.border,
                          ),
                          boxShadow: isDark
                              ? null
                              : [
                                  BoxShadow(
                                    color: Colors.black.withValues(alpha: 0.05),
                                    blurRadius: 16,
                                    offset: const Offset(0, 4),
                                  ),
                                ],
                        ),
                        child: Column(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            TextField(
                              controller: _promptCtrl,
                              readOnly: _dictating,
                              minLines: 1,
                              maxLines: 5,
                              textCapitalization: TextCapitalization.sentences,
                              style: const TextStyle(
                                fontSize: 15.5,
                                height: 1.4,
                              ),
                              decoration: InputDecoration(
                                hintText: _dictating
                                    ? context.tr('Listening…', 'Écoute…')
                                    : context.tr(
                                        'Message Tarkh…',
                                        'Message à Tarkh…',
                                      ),
                                hintStyle: TextStyle(
                                  color: qc.mutedText.withValues(alpha: 0.85),
                                ),
                                filled: false,
                                border: InputBorder.none,
                                enabledBorder: InputBorder.none,
                                focusedBorder: InputBorder.none,
                                isDense: true,
                                contentPadding: const EdgeInsets.fromLTRB(
                                  16,
                                  12,
                                  16,
                                  4,
                                ),
                              ),
                            ),
                            Padding(
                              padding: const EdgeInsets.fromLTRB(8, 2, 8, 7),
                              child: Row(
                                children: [
                                  _ComposerCircleIcon(
                                    tooltip: context.tr('Attach', 'Joindre'),
                                    icon: Icons.add_rounded,
                                    onTap: _showAttachPicker,
                                  ),
                                  if (vm.effectiveVisionActive) ...[
                                    const SizedBox(width: 6),
                                    _ComposerCircleIcon(
                                      tooltip: context.tr(
                                        'Take a photo',
                                        'Prendre une photo',
                                      ),
                                      icon: Icons.photo_camera_outlined,
                                      onTap: () {
                                        _cancelSpeech();
                                        _pickImage(ImageSource.camera);
                                      },
                                    ),
                                  ],
                                  const SizedBox(width: 6),
                                  Expanded(
                                    child: SingleChildScrollView(
                                      scrollDirection: Axis.horizontal,
                                      child: Row(
                                        mainAxisSize: MainAxisSize.min,
                                        children: [
                                          _ComposerToggle(
                                            label:
                                                'Think : ${s.think ? 'on' : 'off'}',
                                            icon: Icons.auto_awesome_rounded,
                                            active: s.think,
                                            onTap: () {
                                              HapticFeedback.selectionClick();
                                              vm.updateSettings(
                                                s.copyWith(think: !s.think),
                                              );
                                            },
                                          ),
                                          const SizedBox(width: 4),
                                          _ComposerToggle(
                                            label: 'Web',
                                            icon: Icons.public_rounded,
                                            active: s.webSearch,
                                            onTap: () {
                                              HapticFeedback.selectionClick();
                                              vm.updateSettings(
                                                s.copyWith(
                                                  webSearch: !s.webSearch,
                                                ),
                                              );
                                            },
                                          ),
                                          if (_kBrowserUseEnabled) ...[
                                            const SizedBox(width: 4),
                                            _ComposerToggle(
                                              key: const Key(
                                                'composer_browser_use_chip',
                                              ),
                                              label: context.tr(
                                                'Browser',
                                                'Browser',
                                              ),
                                              icon:
                                                  Icons.travel_explore_rounded,
                                              active: false,
                                              onTap: _openBrowserUse,
                                            ),
                                          ],
                                          const SizedBox(width: 4),
                                          _VisionComposerToggle(
                                            status: vm.visionStatus,
                                            onTap: () {
                                              HapticFeedback.selectionClick();
                                              if (vm.visionStatus ==
                                                  VisionAvailability
                                                      .unavailable) {
                                                ScaffoldMessenger.of(
                                                  context,
                                                ).showSnackBar(
                                                  SnackBar(
                                                    content: Text(
                                                      vm.isLocalQuantaCoreTextOnly
                                                          ? context.tr(
                                                              'Vision (mmproj) is not active on this Quanta Core model yet. Use a standard VLM GGUF (Qwen3.5 / Gemma-3) or a remote Vision server.',
                                                              'La Vision (mmproj) n’est pas encore active sur ce modèle Quanta Core. Utilisez un VLM GGUF standard (Qwen3.5 / Gemma-3) ou un serveur Vision distant.',
                                                            )
                                                          : context.tr(
                                                              'Vision unavailable: import a matching mmproj file in Models.',
                                                              'Vision indisponible : importez un fichier mmproj compatible dans Modèles.',
                                                            ),
                                                    ),
                                                    action: SnackBarAction(
                                                      label: context.tr(
                                                        'Models',
                                                        'Modèles',
                                                      ),
                                                      onPressed: _openModels,
                                                    ),
                                                  ),
                                                );
                                              } else {
                                                unawaited(vm.toggleVision());
                                              }
                                            },
                                          ),
                                        ],
                                      ),
                                    ),
                                  ),
                                  const SizedBox(width: 6),
                                  if (NativeEngine.isAndroid) ...[
                                    Tooltip(
                                      message: _dictating
                                          ? context.tr(
                                              'Stop dictation',
                                              'Arrêter la dictée',
                                            )
                                          : context.tr(
                                              'Dictate a message',
                                              'Dicter un message',
                                            ),
                                      child: InkWell(
                                        onTap: _speechStopping
                                            ? null
                                            : _toggleSpeech,
                                        borderRadius: BorderRadius.circular(99),
                                        child: Container(
                                          width: 34,
                                          height: 34,
                                          decoration: BoxDecoration(
                                            shape: BoxShape.circle,
                                            color: _dictating
                                                ? qc.err.withValues(alpha: 0.16)
                                                : Colors.transparent,
                                          ),
                                          child: Icon(
                                            _dictating
                                                ? Icons.stop_circle_outlined
                                                : Icons.mic_none_rounded,
                                            size: 20,
                                            color: _dictating
                                                ? qc.err
                                                : qc.mutedText,
                                          ),
                                        ),
                                      ),
                                    ),
                                    const SizedBox(width: 4),
                                  ],
                                  if (vm.isGenerating)
                                    Tooltip(
                                      message: context.tr('Stop', 'Arrêter'),
                                      child: InkWell(
                                        onTap: vm.stopGeneration,
                                        borderRadius: BorderRadius.circular(99),
                                        child: Container(
                                          width: 36,
                                          height: 36,
                                          decoration: BoxDecoration(
                                            shape: BoxShape.circle,
                                            color: qc.err.withValues(
                                              alpha: 0.16,
                                            ),
                                            border: Border.all(color: qc.err),
                                          ),
                                          child: Icon(
                                            Icons.stop_rounded,
                                            size: 19,
                                            color: qc.err,
                                          ),
                                        ),
                                      ),
                                    )
                                  else
                                    _SendCircleButton(
                                      tooltip: context.tr('Send', 'Envoyer'),
                                      enabled: vm.canSend && !_dictating,
                                      onTap: _submit,
                                    ),
                                ],
                              ),
                            ),
                          ],
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ),
              ),
            ),
            ),
          ),
        ),
        );
      },
    );
  }
}

class _ContinuityRolePill extends StatelessWidget {
  const _ContinuityRolePill({
    super.key,
    required this.role,
    required this.clients,
    required this.hasSavedPeers,
    required this.onTap,
  });

  final TarkhDeviceRole role;
  final int clients;
  final bool hasSavedPeers;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final scheme = Theme.of(context).colorScheme;
    final isDark = Theme.of(context).brightness == Brightness.dark;
    final emerald = isDark ? const Color(0xFF74C69D) : const Color(0xFF2D6A4F);
    final active = role != TarkhDeviceRole.local;
    final label = switch (role) {
      TarkhDeviceRole.local =>
        hasSavedPeers ? context.tr('SWAP', 'SWAP') : context.tr('LOCAL', 'LOCAL'),
      TarkhDeviceRole.host =>
        clients > 0 ? '${context.tr('HOST', 'HÔTE')}·$clients' : context.tr('HOST', 'HÔTE'),
      TarkhDeviceRole.client => context.tr('CLIENT', 'CLIENT'),
    };
    final icon = switch (role) {
      TarkhDeviceRole.local => Icons.swap_horiz_rounded,
      TarkhDeviceRole.host => Icons.cast_connected_rounded,
      TarkhDeviceRole.client => Icons.tablet_mac_rounded,
    };

    final wide = MediaQuery.sizeOf(context).width >= 480;
    return Tooltip(
      message: context.tr(
        'Tarkh Continuity (Host · Client)',
        'Tarkh Continuity (Hôte · Client)',
      ),
      child: Material(
        color: active
            ? emerald.withValues(alpha: isDark ? 0.16 : 0.13)
            : qc.surfaceMuted,
        shape: StadiumBorder(
          side: BorderSide(
            color: active ? emerald.withValues(alpha: 0.48) : qc.border,
          ),
        ),
        child: InkWell(
          onTap: onTap,
          customBorder: const StadiumBorder(),
          child: Padding(
            padding: EdgeInsets.symmetric(
              horizontal: wide ? 8 : 7,
              vertical: 5,
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Icon(
                  icon,
                  size: 14,
                  color: active ? emerald : scheme.onSurface.withValues(alpha: 0.78),
                ),
                if (active && !wide) ...[
                  const SizedBox(width: 3),
                  Container(
                    width: 6,
                    height: 6,
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      color: emerald,
                    ),
                  ),
                ],
                if (wide) ...[
                  const SizedBox(width: 4),
                  Text(
                    label,
                    style: TextStyle(
                      fontFamily: 'monospace',
                      fontSize: 10.5,
                      fontWeight: FontWeight.w700,
                      letterSpacing: 0.2,
                      color: active ? emerald : scheme.onSurface.withValues(alpha: 0.85),
                    ),
                  ),
                ],
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class _ContinuityDock extends StatelessWidget {
  const _ContinuityDock({
    super.key,
    required this.viewModel,
    required this.busy,
    required this.onSwipeSend,
    required this.onOpenHub,
  });

  final ChatViewModel viewModel;
  final bool busy;
  final Future<void> Function(SavedPeer? peer) onSwipeSend;
  final VoidCallback onOpenHub;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final scheme = Theme.of(context).colorScheme;
    final isDark = Theme.of(context).brightness == Brightness.dark;
    final emerald = isDark ? const Color(0xFF74C69D) : const Color(0xFF2D6A4F);
    final role = viewModel.deviceRole;
    final bridge = viewModel.remoteBridge;
    final primaryPeer = viewModel.savedPeers.firstOrNull;
    final targetName = viewModel.suggestedHandoffTargetName;

    // Pure solo mode (local + no saved/seen peer + not hosting): ZERO visual clutter!
    if (role == TarkhDeviceRole.local && targetName == null) {
      return const SizedBox.shrink();
    }

    if (role == TarkhDeviceRole.host) {
      final target = bridge.handoffTargetName?.isNotEmpty == true
          ? bridge.handoffTargetName!
          : (targetName ?? context.tr('Tablet / Web', 'Tablette / Web'));
      final n = bridge.continuityClients;
      final frLive = n <= 1 ? '$n actif' : '$n actifs';
      final frConn = n <= 1 ? '$n connecté' : '$n connectés';
      return Container(
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 7),
        decoration: BoxDecoration(
          color: emerald.withValues(alpha: isDark ? 0.12 : 0.08),
          border: Border(
            bottom: BorderSide(color: emerald.withValues(alpha: 0.30)),
          ),
        ),
        child: Row(
          children: [
            Container(
              width: 7,
              height: 7,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: emerald,
              ),
            ),
            const SizedBox(width: 8),
            Expanded(
              child: GestureDetector(
                onTap: onOpenHub,
                child: Text(
                  bridge.handoffActive
                      ? context.tr(
                          'Projected → $target ($n live)',
                          'Projeté → $target ($frLive)',
                        )
                      : context.tr(
                          'Hosting active ($n connected)',
                          'Serveur actif ($frConn)',
                        ),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                    color: emerald,
                  ),
                ),
              ),
            ),
            if (bridge.handoffActive)
              TextButton(
                style: TextButton.styleFrom(
                  visualDensity: VisualDensity.compact,
                  padding: const EdgeInsets.symmetric(horizontal: 8),
                ),
                onPressed: () => unawaited(viewModel.reclaimFromPeer()),
                child: Text(
                  context.tr('Pull back', 'Reprendre'),
                  style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600),
                ),
              ),
            IconButton(
              visualDensity: VisualDensity.compact,
              tooltip: context.tr('Stop server & free RAM', 'Éteindre serveur & libérer RAM'),
              icon: Icon(
                Icons.power_settings_new_rounded,
                size: 18,
                color: scheme.error,
              ),
              onPressed: () => unawaited(viewModel.unloadModel()),
            ),
          ],
        ),
      );
    }

    if (role == TarkhDeviceRole.client) {
      final hostName = viewModel.activePeerName ?? context.tr('Remote host', 'Hôte distant');
      final isLive = viewModel.connectionState == EngineConnectionState.connected;
      final storageText = viewModel.hasChatArchive
          ? context.tr('saved locally', 'sauvegarde locale')
          : context.tr('session memory', 'session en mémoire');
      return Container(
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
        decoration: BoxDecoration(
          color: qc.surfaceMuted,
          border: Border(bottom: BorderSide(color: qc.border)),
        ),
        child: Row(
          children: [
            Container(
              width: 7,
              height: 7,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: isLive ? emerald : qc.mutedText,
              ),
            ),
            const SizedBox(width: 8),
            Expanded(
              child: GestureDetector(
                onTap: onOpenHub,
                child: Text(
                  'Client → $hostName · $storageText',
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                    color: scheme.onSurface.withValues(alpha: 0.85),
                  ),
                ),
              ),
            ),
            if (isLive)
              IconButton(
                visualDensity: VisualDensity.compact,
                tooltip: context.tr(
                  'Unload remote phone RAM',
                  'Éteindre serveur téléphone & libérer RAM',
                ),
                icon: Icon(
                  Icons.power_settings_new_rounded,
                  size: 18,
                  color: scheme.error,
                ),
                onPressed: () => unawaited(viewModel.shutdownRemoteHost()),
              ),
            TextButton(
              style: TextButton.styleFrom(
                visualDensity: VisualDensity.compact,
                padding: const EdgeInsets.symmetric(horizontal: 8),
              ),
              onPressed: () => unawaited(viewModel.switchToLocalMode()),
              child: Text(
                context.tr('Local', 'Local'),
                style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600),
              ),
            ),
          ],
        ),
      );
    }

    // Local mode WITH a paired/seen target -> sleek 1-gesture swipe-left bar right in Chat!
    if (!viewModel.nativeAvailable || targetName == null) {
      return const SizedBox.shrink();
    }
    return Padding(
      padding: const EdgeInsets.fromLTRB(12, 6, 12, 2),
      child: TarkhSwipeHandoffTrack(
        key: const Key('chat_swipe_handoff_track'),
        compact: true,
        busy: busy,
        label: context.tr(
          'Slide left → $targetName',
          'Glisser à gauche → $targetName',
        ),
        onTrigger: () => unawaited(onSwipeSend(primaryPeer)),
      ),
    );
  }
}

class _TarkhAvatar extends StatelessWidget {
  const _TarkhAvatar({required this.size, required this.radius, this.glow = false});

  final double size;
  final double radius;
  final bool glow;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    return Container(
      width: size,
      height: size,
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(radius),
        border: Border.all(color: qc.border, width: 1),
        boxShadow: glow
            ? [
                BoxShadow(
                  color: Colors.black.withValues(alpha: 0.14),
                  blurRadius: 20,
                  spreadRadius: -4,
                  offset: const Offset(0, 8),
                ),
              ]
            : null,
      ),
      child: ClipRRect(
        borderRadius: BorderRadius.circular(radius - 0.5),
        child: Image.asset(
          'assets/tarkh_icon.png',
          width: size,
          height: size,
          fit: BoxFit.cover,
        ),
      ),
    );
  }
}

class _ComposerCircleIcon extends StatelessWidget {
  const _ComposerCircleIcon({
    required this.tooltip,
    required this.icon,
    required this.onTap,
  });

  final String tooltip;
  final IconData icon;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    return Tooltip(
      message: tooltip,
      child: QuantaPressScale(
        haptic: true,
        onTap: onTap,
        child: Container(
          width: 34,
          height: 34,
          decoration: BoxDecoration(
            shape: BoxShape.circle,
            color: qc.surfaceMuted,
            border: Border.all(
              color: qc.border.withValues(alpha: 0.65),
              width: 0.7,
            ),
          ),
          child: Icon(
            icon,
            size: 19.5,
            color: Theme.of(context).colorScheme.onSurface,
          ),
        ),
      ),
    );
  }
}

class _ComposerPhotoCard extends StatelessWidget {
  const _ComposerPhotoCard({
    required this.bytes,
    required this.sizeLabel,
    required this.heroTag,
    required this.onTap,
    required this.onRemove,
  });

  final Uint8List bytes;
  final String sizeLabel;
  final String heroTag;
  final VoidCallback onTap;
  final VoidCallback onRemove;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    return SizedBox(
      width: 64,
      height: 64,
      child: Stack(
        clipBehavior: Clip.none,
        children: [
          Positioned.fill(
            child: QuantaPressScale(
              haptic: true,
              onTap: onTap,
              child: Container(
                decoration: BoxDecoration(
                  borderRadius: BorderRadius.circular(14),
                  border: Border.all(color: qc.border, width: 1),
                ),
                clipBehavior: Clip.antiAlias,
                child: Stack(
                  fit: StackFit.expand,
                  children: [
                    Hero(
                      tag: heroTag,
                      child: Image.memory(bytes, fit: BoxFit.cover),
                    ),
                    Positioned(
                      left: 0,
                      right: 0,
                      bottom: 0,
                      child: Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 4,
                          vertical: 2,
                        ),
                        color: Colors.black.withValues(alpha: 0.64),
                        child: Text(
                          sizeLabel,
                          textAlign: TextAlign.center,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: const TextStyle(
                            fontFamily: 'monospace',
                            fontSize: 9.5,
                            fontWeight: FontWeight.w600,
                            color: Color(0xFFFAFAFA),
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
          Positioned(
            top: -5,
            right: -5,
            child: QuantaPressScale(
              onTap: onRemove,
              child: Container(
                width: 20,
                height: 20,
                decoration: BoxDecoration(
                  color: const Color(0xFF111111),
                  shape: BoxShape.circle,
                  border: Border.all(
                    color: Colors.white.withValues(alpha: 0.85),
                    width: 1.2,
                  ),
                ),
                child: const Icon(
                  Icons.close_rounded,
                  size: 12,
                  color: Colors.white,
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _SheetActionCard extends StatelessWidget {
  const _SheetActionCard({
    required this.icon,
    required this.title,
    required this.subtitle,
    required this.enabled,
    required this.onTap,
    this.accent = false,
  });

  final IconData icon;
  final String title;
  final String subtitle;
  final bool enabled;
  final VoidCallback onTap;
  final bool accent;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final scheme = Theme.of(context).colorScheme;
    return QuantaPressScale(
      haptic: true,
      onTap: enabled ? onTap : null,
      child: Opacity(
        opacity: enabled ? 1.0 : 0.48,
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
          decoration: BoxDecoration(
            color: qc.surfaceElevated,
            borderRadius: BorderRadius.circular(16),
            border: Border.all(
              color: accent && enabled
                  ? scheme.primary.withValues(alpha: 0.35)
                  : qc.border,
            ),
          ),
          child: Row(
            children: [
              Container(
                width: 38,
                height: 38,
                decoration: BoxDecoration(
                  color: accent && enabled
                      ? scheme.primary.withValues(alpha: 0.11)
                      : qc.surfaceMuted,
                  borderRadius: BorderRadius.circular(11),
                ),
                child: Icon(
                  icon,
                  size: 20,
                  color: accent && enabled ? scheme.primary : scheme.onSurface,
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      title,
                      style: TextStyle(
                        fontSize: 14,
                        fontWeight: FontWeight.w600,
                        letterSpacing: -0.15,
                        color: scheme.onSurface,
                      ),
                    ),
                    const SizedBox(height: 1.5),
                    Text(
                      subtitle,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(fontSize: 12, color: qc.mutedText),
                    ),
                  ],
                ),
              ),
              Icon(
                Icons.chevron_right_rounded,
                size: 18,
                color: qc.mutedText.withValues(alpha: 0.6),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _VisionStatusBadge extends StatelessWidget {
  const _VisionStatusBadge({required this.status});

  final VisionAvailability status;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final (icon, color, tip) = switch (status) {
      VisionAvailability.active => (
        Icons.visibility_rounded,
        qc.ok,
        context.tr('Vision active', 'Vision active'),
      ),
      VisionAvailability.availableOff => (
        Icons.visibility_off_rounded,
        qc.mutedText,
        context.tr('Vision available (off)', 'Vision disponible (désactivée)'),
      ),
      VisionAvailability.unavailable => (
        Icons.hide_image_outlined,
        qc.mutedText.withValues(alpha: 0.45),
        context.tr('Vision unavailable', 'Vision indisponible'),
      ),
    };
    return Tooltip(
      message: tip,
      child: Icon(icon, size: 13.5, color: color),
    );
  }
}

class _VisionComposerToggle extends StatelessWidget {
  const _VisionComposerToggle({required this.status, required this.onTap});

  final VisionAvailability status;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final isActive = status == VisionAvailability.active;
    final isUnavailable = status == VisionAvailability.unavailable;
    final icon = switch (status) {
      VisionAvailability.active => Icons.visibility_rounded,
      VisionAvailability.availableOff => Icons.visibility_off_rounded,
      VisionAvailability.unavailable => Icons.hide_image_outlined,
    };
    final accent = isActive
        ? qc.ok
        : isUnavailable
        ? qc.mutedText.withValues(alpha: 0.48)
        : qc.mutedText;
    final tooltip = switch (status) {
      VisionAvailability.active => context.tr(
        'Vision active — tap to turn off',
        'Vision active — appuyer pour désactiver',
      ),
      VisionAvailability.availableOff => context.tr(
        'Vision paused — tap to enable',
        'Vision en pause — appuyer pour activer',
      ),
      VisionAvailability.unavailable => context.tr(
        'Vision unavailable (no mmproj projector)',
        'Vision indisponible (aucun projecteur mmproj)',
      ),
    };
    return Tooltip(
      message: tooltip,
      child: QuantaPressScale(
        onTap: onTap,
        child: AnimatedContainer(
          duration: QuantaMotion.micro,
          curve: QuantaMotion.snappy,
          height: 32,
          padding: const EdgeInsets.symmetric(horizontal: 10),
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(99),
            color: isActive
                ? qc.ok.withValues(alpha: 0.14)
                : Colors.transparent,
            border: Border.all(
              color: isActive
                  ? qc.ok.withValues(alpha: 0.65)
                  : isUnavailable
                  ? qc.border.withValues(alpha: 0.55)
                  : qc.border,
            ),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(icon, size: 14, color: accent),
              const SizedBox(width: 5),
              Text(
                'Vision',
                style: TextStyle(
                  fontSize: 12,
                  fontWeight: FontWeight.w600,
                  color: isActive
                      ? qc.ok
                      : isUnavailable
                      ? qc.mutedText.withValues(alpha: 0.55)
                      : Theme.of(
                          context,
                        ).colorScheme.onSurface.withValues(alpha: 0.78),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _ComposerToggle extends StatelessWidget {
  const _ComposerToggle({
    super.key,
    required this.label,
    required this.onTap,
    required this.icon,
    this.active = false,
  });

  final String label;
  final VoidCallback onTap;
  final IconData icon;
  final bool active;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final primary = Theme.of(context).colorScheme.primary;
    return QuantaPressScale(
      onTap: onTap,
      child: AnimatedContainer(
        duration: QuantaMotion.micro,
        curve: QuantaMotion.snappy,
        height: 31,
        padding: const EdgeInsets.symmetric(horizontal: 7.5),
        decoration: BoxDecoration(
          borderRadius: BorderRadius.circular(99),
          color: active ? primary.withValues(alpha: 0.14) : Colors.transparent,
          border: Border.all(
            color: active ? primary.withValues(alpha: 0.65) : qc.border,
          ),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(
              icon,
              size: 13.5,
              color: active ? primary : qc.mutedText,
            ),
            const SizedBox(width: 3.5),
            Text(
              label,
              style: TextStyle(
                fontSize: 11.5,
                fontWeight: FontWeight.w600,
                color: active
                    ? primary
                    : Theme.of(context).colorScheme.onSurface.withValues(
                        alpha: 0.78,
                      ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _SendCircleButton extends StatelessWidget {
  const _SendCircleButton({
    required this.tooltip,
    required this.enabled,
    required this.onTap,
  });

  final String tooltip;
  final bool enabled;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final qc = Theme.of(context).extension<QuantaColors>()!;
    return Tooltip(
      message: tooltip,
      child: Semantics(
        button: true,
        enabled: enabled,
        label: tooltip,
        child: QuantaPressScale(
          scale: 0.92,
          onTap: enabled ? onTap : null,
          child: AnimatedContainer(
            duration: QuantaMotion.micro,
            curve: QuantaMotion.snappy,
            width: 36,
            height: 36,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: enabled ? scheme.primary : qc.surfaceMuted,
            ),
            child: Icon(
              Icons.arrow_upward_rounded,
              size: 20,
              color: enabled
                  ? scheme.onPrimary
                  : qc.mutedText.withValues(alpha: 0.55),
            ),
          ),
        ),
      ),
    );
  }
}

class _EmptyWelcome extends StatelessWidget {
  const _EmptyWelcome({required this.onSelectPrompt, this.onChooseModel});

  final ValueChanged<String> onSelectPrompt;
  final VoidCallback? onChooseModel;

  List<({IconData icon, String title, String sub, String prompt})> _starters(
    BuildContext context,
  ) => [
    (
      icon: Icons.memory_rounded,
      title: context.tr('GGUF quantization', 'Quantification GGUF'),
      sub: context.tr(
        'Clear explanation in five points',
        'Explication claire en 5 points',
      ),
      prompt: context.tr(
        'Explain how Q4_K_M quantization works in a GGUF model in five simple points.',
        'Explique en 5 points simples comment fonctionne la quantification Q4_K_M d’un modèle GGUF.',
      ),
    ),
    (
      icon: Icons.code_rounded,
      title: context.tr('Quick Python script', 'Script Python rapide'),
      sub: context.tr('Readable, commented code', 'Code propre et commenté'),
      prompt: context.tr(
        'Write a concise Python function to parse JSONL logs and summarize p50 and p95 latency.',
        'Écris une fonction Python concise pour parser des logs JSONL et résumer les latences p50/p95.',
      ),
    ),
    (
      icon: Icons.psychology_outlined,
      title: context.tr('Reasoning test', 'Test de raisonnement'),
      sub: context.tr('Try thinking mode', 'Évaluer le mode think'),
      prompt: context.tr(
        'Three switches control three bulbs in a closed room. Explain how to match each switch to its bulb in a single visit.',
        'Résous ce casse-tête étape par étape : trois interrupteurs commandent trois ampoules dans une pièce fermée. Comment savoir lequel va avec laquelle en un seul passage ?',
      ),
    ),
  ];

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final primary = Theme.of(context).colorScheme.primary;
    final starters = _starters(context);

    return Center(
      child: SingleChildScrollView(
        padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 16),
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 460),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const QuantaEntrance(
                offsetY: 12,
                child: _TarkhAvatar(size: 66, radius: 19, glow: true),
              ),
              const SizedBox(height: 16),
              QuantaEntrance(
                delay: const Duration(milliseconds: 50),
                offsetY: 10,
                child: Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 12,
                    vertical: 5,
                  ),
                  decoration: BoxDecoration(
                    color: qc.surfaceElevated,
                    borderRadius: BorderRadius.circular(99),
                    border: Border.all(color: qc.border),
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Container(
                        width: 7,
                        height: 7,
                        decoration: BoxDecoration(
                          color: qc.ok,
                          shape: BoxShape.circle,
                        ),
                      ),
                      const SizedBox(width: 7),
                      Flexible(
                        child: Text(
                          context.tr(
                            'tarkh · on-device · 0 cloud',
                            'tarkh · sur l’appareil · 0 cloud',
                          ),
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(
                            fontFamily: 'monospace',
                            fontSize: 11.5,
                            color: qc.mutedText,
                            letterSpacing: 0.1,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 14),
              QuantaEntrance(
                delay: const Duration(milliseconds: 95),
                offsetY: 10,
                child: Column(
                  children: [
                    Text(
                      context.tr('How can I help?', 'Comment puis-je aider ?'),
                      textAlign: TextAlign.center,
                      style: const TextStyle(
                        fontSize: 25,
                        fontWeight: FontWeight.w700,
                        letterSpacing: -0.65,
                      ),
                    ),
                    const SizedBox(height: 6),
                    Text(
                      onChooseModel == null
                          ? context.tr(
                              '100% local inference · Ready',
                              'Inférence 100 % locale · Prêt',
                            )
                          : context.tr(
                              'Import a GGUF model or connect a local server.',
                              'Importez un modèle GGUF ou connectez un serveur local.',
                            ),
                      textAlign: TextAlign.center,
                      style: TextStyle(fontSize: 13.5, color: qc.mutedText),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 24),
              if (onChooseModel != null)
                QuantaEntrance(
                  delay: const Duration(milliseconds: 140),
                  child: QuantaPressScale(
                    haptic: true,
                    onTap: onChooseModel,
                    child: FilledButton.icon(
                      style: FilledButton.styleFrom(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 20,
                          vertical: 13,
                        ),
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(99),
                        ),
                      ),
                      onPressed: onChooseModel,
                      icon: const Icon(Icons.memory_rounded, size: 19),
                      label: Text(
                        context.tr('Choose a model', 'Choisir un modèle'),
                      ),
                    ),
                  ),
                ),
              if (onChooseModel == null)
                for (var i = 0; i < starters.length; i++) ...[
                  if (i > 0) const SizedBox(height: 8),
                  QuantaEntrance(
                    delay: Duration(milliseconds: 130 + i * 45),
                    offsetY: 10,
                    child: QuantaPressScale(
                      haptic: true,
                      onTap: () => onSelectPrompt(starters[i].prompt),
                      child: Container(
                        width: double.infinity,
                        padding: const EdgeInsets.symmetric(
                          horizontal: 14,
                          vertical: 12,
                        ),
                        decoration: BoxDecoration(
                          color: qc.surfaceElevated,
                          borderRadius: BorderRadius.circular(16),
                          border: Border.all(color: qc.border),
                        ),
                        child: Row(
                          children: [
                            Container(
                              width: 34,
                              height: 34,
                              decoration: BoxDecoration(
                                color: primary.withValues(alpha: 0.11),
                                borderRadius: BorderRadius.circular(10),
                              ),
                              child: Icon(
                                starters[i].icon,
                                size: 18,
                                color: primary,
                              ),
                            ),
                            const SizedBox(width: 12),
                            Expanded(
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  Text(
                                    starters[i].title,
                                    style: const TextStyle(
                                      fontSize: 13.5,
                                      fontWeight: FontWeight.w600,
                                      letterSpacing: -0.15,
                                    ),
                                  ),
                                  const SizedBox(height: 1),
                                  Text(
                                    starters[i].sub,
                                    style: TextStyle(
                                      fontSize: 12,
                                      color: qc.mutedText,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                            Icon(
                              Icons.arrow_forward_ios_rounded,
                              size: 13,
                              color: qc.mutedText.withValues(alpha: 0.6),
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
                ],
            ],
          ),
        ),
      ),
    );
  }
}

class _MessageTile extends StatelessWidget {
  const _MessageTile({
    super.key,
    required this.message,
    this.prefillProgress,
    this.isSearchingWeb = false,
    this.onRegenerate,
    this.onEditUser,
    this.onExport,
    this.onExportCode,
  });

  final ChatMessage message;
  final ({int processed, int total})? prefillProgress;
  final bool isSearchingWeb;
  final VoidCallback? onRegenerate;
  final VoidCallback? onEditUser;
  final VoidCallback? onExport;
  final void Function(String language, String code)? onExportCode;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final primary = Theme.of(context).colorScheme.primary;
    final isUser = message.role == ChatRole.user;

    if (isUser) {
      final maxBubbleWidth =
          (MediaQuery.sizeOf(context).width * 0.82).clamp(240.0, 460.0);
      return QuantaEntrance(
        duration: QuantaMotion.fast,
        offsetY: 8,
        child: Align(
          alignment: Alignment.centerRight,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.end,
            mainAxisSize: MainAxisSize.min,
            children: [
              Container(
                constraints: BoxConstraints(maxWidth: maxBubbleWidth),
                padding: const EdgeInsets.symmetric(
                  horizontal: 16,
                  vertical: 11,
                ),
                decoration: BoxDecoration(
                  color: qc.userBubble,
                  borderRadius: const BorderRadius.only(
                    topLeft: Radius.circular(22),
                    topRight: Radius.circular(22),
                    bottomLeft: Radius.circular(22),
                    bottomRight: Radius.circular(6),
                  ),
                  border: Border.all(color: qc.userBubbleBorder, width: 0.9),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    if (message.attachments.isNotEmpty) ...[
                      Wrap(
                        spacing: 8,
                        runSpacing: 8,
                        children: [
                          for (var i = 0; i < message.attachments.length; i++)
                            if (message.attachments[i].bytes != null)
                              _MessagePhotoThumb(
                                attachment: message.attachments[i],
                                heroTag:
                                    'msg_img_${message.hashCode}_$i',
                              )
                            else
                              Container(
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 9,
                                  vertical: 4,
                                ),
                                decoration: BoxDecoration(
                                  color: primary.withValues(alpha: 0.11),
                                  borderRadius: BorderRadius.circular(9),
                                ),
                                child: Row(
                                  mainAxisSize: MainAxisSize.min,
                                  children: [
                                    Icon(
                                      Icons.description_outlined,
                                      size: 13,
                                      color: qc.userBubbleText,
                                    ),
                                    const SizedBox(width: 5),
                                    Flexible(
                                      child: Text(
                                        message.attachments[i].name,
                                        maxLines: 1,
                                        overflow: TextOverflow.ellipsis,
                                        style: TextStyle(
                                          fontFamily: 'monospace',
                                          fontSize: 11.5,
                                          color: qc.userBubbleText,
                                        ),
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                        ],
                      ),
                      const SizedBox(height: 8),
                    ],
                    Text(
                      message.text.isEmpty
                          ? context.tr('(attachment)', '(pièce jointe)')
                          : message.text,
                      style: TextStyle(
                        color: qc.userBubbleText,
                        fontSize: 15.5,
                        height: 1.46,
                        letterSpacing: -0.05,
                      ),
                    ),
                  ],
                ),
              ),
              if (onEditUser != null)
                Padding(
                  padding: const EdgeInsets.only(top: 5, right: 2),
                  child: _MessageAction(
                    icon: Icons.edit_outlined,
                    label: context.tr('Edit', 'Modifier'),
                    onTap: onEditUser!,
                  ),
                ),
            ],
          ),
        ),
      );
    }

    // Editorial Apple-style borderless assistant response for maximum legibility
    final bodyContent = Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Padding(
          padding: const EdgeInsets.only(bottom: 8),
          child: Row(
            children: [
              const _TarkhAvatar(size: 20, radius: 6),
              if (message.isStreaming) ...[
                const SizedBox(width: 7),
                QuantaStreamingCursor(color: qc.ok, size: 6.5),
              ],
            ],
          ),
        ),
        if (message.webSources.isNotEmpty) ...[
          Padding(
            padding: const EdgeInsets.only(bottom: 10),
            child: Material(
              color: qc.surfaceElevated,
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(14),
                side: BorderSide(color: qc.border),
              ),
              clipBehavior: Clip.antiAlias,
              child: ExpansionTile(
                initiallyExpanded: false,
                minTileHeight: 40,
                tilePadding: const EdgeInsets.symmetric(horizontal: 12),
                childrenPadding: const EdgeInsets.fromLTRB(12, 0, 12, 10),
                leading: Icon(Icons.public_rounded, size: 17, color: primary),
                title: Text(
                  context.tr(
                    'Web search · ${message.webSources.length} sources',
                    'Recherche Web · ${message.webSources.length} sources',
                  ),
                  style: TextStyle(
                    fontSize: 12.5,
                    fontWeight: FontWeight.w600,
                    color: Theme.of(context).colorScheme.onSurface,
                  ),
                ),
                children: [
                  for (var i = 0; i < message.webSources.length; i++)
                    InkWell(
                      borderRadius: BorderRadius.circular(8),
                      onTap: () {
                        Clipboard.setData(
                          ClipboardData(text: message.webSources[i].url),
                        );
                        HapticFeedback.lightImpact();
                        ScaffoldMessenger.of(context).showSnackBar(
                          SnackBar(
                            content: Text(
                              context.tr(
                                'Source URL copied',
                                'URL de la source copiée',
                              ),
                            ),
                            duration: const Duration(seconds: 2),
                          ),
                        );
                      },
                      child: Padding(
                        padding: const EdgeInsets.symmetric(
                          vertical: 5,
                          horizontal: 4,
                        ),
                        child: Row(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Container(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 6,
                                vertical: 2,
                              ),
                              decoration: BoxDecoration(
                                color: primary.withValues(alpha: 0.14),
                                borderRadius: BorderRadius.circular(6),
                              ),
                              child: Text(
                                '${i + 1}',
                                style: TextStyle(
                                  fontSize: 11,
                                  fontWeight: FontWeight.w700,
                                  color: primary,
                                ),
                              ),
                            ),
                            const SizedBox(width: 8),
                            Expanded(
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  Text(
                                    message.webSources[i].title,
                                    style: const TextStyle(
                                      fontSize: 12.5,
                                      fontWeight: FontWeight.w600,
                                    ),
                                    maxLines: 2,
                                    overflow: TextOverflow.ellipsis,
                                  ),
                                  Text(
                                    message.webSources[i].domain,
                                    style: TextStyle(
                                      fontSize: 11,
                                      color: primary,
                                    ),
                                  ),
                                  if (message.webSources[i].snippet.isNotEmpty)
                                    Text(
                                      message.webSources[i].snippet,
                                      style: TextStyle(
                                        fontSize: 11.5,
                                        color: qc.mutedText,
                                      ),
                                      maxLines: 2,
                                      overflow: TextOverflow.ellipsis,
                                    ),
                                ],
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                ],
              ),
            ),
          ),
        ],
        if (message.reasoning.isNotEmpty) ...[
          Padding(
            padding: const EdgeInsets.only(bottom: 10),
            child: _ReasoningCard(
              reasoning: message.reasoning,
              isStreaming: message.isStreaming,
              hasAnswer: message.text.isNotEmpty,
            ),
          ),
        ],
        if (message.isStreaming &&
            message.text.isEmpty &&
            message.reasoning.isEmpty)
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 4),
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
              decoration: BoxDecoration(
                color: qc.surfaceElevated,
                borderRadius: BorderRadius.circular(14),
                border: Border.all(color: qc.border),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: [
                  Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      QuantaStreamingCursor(color: qc.ok, size: 7.5),
                      const SizedBox(width: 10),
                      Flexible(
                        child: Text(
                          isSearchingWeb
                              ? context.tr(
                                  'Searching the web…',
                                  'Recherche sur le web…',
                                )
                              : switch (prefillProgress) {
                                  (
                                    processed: final processed,
                                    total: final total,
                                  )
                                      when processed < total =>
                                    context.tr(
                                      'Prefill $processed / $total tokens',
                                      'Préremplissage $processed / $total tokens',
                                    ),
                                  _ => context.tr('Thinking…', 'Réflexion…'),
                                },
                          style: TextStyle(
                            fontSize: 13.5,
                            fontWeight: FontWeight.w500,
                            color: qc.mutedText,
                          ),
                        ),
                      ),
                    ],
                  ),
                  if (prefillProgress case (
                    processed: final processed,
                    total: final total,
                  ) when total > 0 && processed < total) ...[
                    const SizedBox(height: 8),
                    ClipRRect(
                      borderRadius: BorderRadius.circular(99),
                      child: LinearProgressIndicator(
                        minHeight: 3.5,
                        value: (processed / total).clamp(0.0, 1.0),
                        backgroundColor: qc.surfaceMuted,
                        valueColor: AlwaysStoppedAnimation<Color>(primary),
                      ),
                    ),
                  ],
                ],
              ),
            ),
          )
        else if (message.text.isNotEmpty)
          QuantaMarkdownView(
            text: message.text,
            isStreaming: message.isStreaming,
            onExportCode: onExportCode,
          ),
      ],
    );

    return QuantaEntrance(
      duration: QuantaMotion.fast,
      offsetY: 6,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          if (message.isError)
            Container(
              width: double.infinity,
              padding: const EdgeInsets.all(14),
              decoration: BoxDecoration(
                color: qc.err.withValues(alpha: 0.10),
                borderRadius: BorderRadius.circular(16),
                border: Border.all(color: qc.err.withValues(alpha: 0.55)),
              ),
              child: bodyContent,
            )
          else
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 2),
              child: bodyContent,
            ),
          if (!message.isStreaming &&
              (message.stats != null ||
                  (!message.isError && message.text.isNotEmpty)))
            QuantaEntrance(
              duration: QuantaMotion.fast,
              offsetY: 4,
              child: Padding(
                padding: const EdgeInsets.only(top: 10, left: 2),
                child: Wrap(
                  spacing: 10,
                  runSpacing: 6,
                  crossAxisAlignment: WrapCrossAlignment.center,
                  children: [
                    if (message.stats != null)
                      Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 8,
                          vertical: 3,
                        ),
                        decoration: BoxDecoration(
                          color: qc.surfaceMuted,
                          borderRadius: BorderRadius.circular(8),
                          border: Border.all(
                            color: qc.border.withValues(alpha: 0.7),
                            width: 0.7,
                          ),
                        ),
                        child: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Container(
                              width: 5.5,
                              height: 5.5,
                              decoration: BoxDecoration(
                                color: qc.ok,
                                shape: BoxShape.circle,
                              ),
                            ),
                            const SizedBox(width: 6),
                            Flexible(
                              child: Text(
                                message.stats!,
                                maxLines: 2,
                                overflow: TextOverflow.ellipsis,
                                style: TextStyle(
                                  fontFamily: 'monospace',
                                  fontSize: 11,
                                  color: qc.mutedText,
                                ),
                              ),
                            ),
                          ],
                        ),
                      ),
                    if ((message.cachedTokens ?? 0) > 0)
                      _CacheHitPill(
                        cachedTokens: message.cachedTokens!,
                        promptTokens: message.promptTokens,
                      ),
                    if (!message.isError && message.text.isNotEmpty) ...[
                      _CopyMessageAction(text: message.text),
                      if (onExport != null)
                        _MessageAction(
                          icon: Icons.ios_share_rounded,
                          label: context.tr('Export', 'Exporter'),
                          accent: true,
                          onTap: onExport!,
                        ),
                    ],
                    if (onRegenerate != null)
                      _MessageAction(
                        icon: Icons.refresh_rounded,
                        label: context.tr('Regenerate', 'Régénérer'),
                        onTap: onRegenerate!,
                      ),
                  ],
                ),
              ),
            ),
        ],
      ),
    );
  }
}

class _MessagePhotoThumb extends StatelessWidget {
  const _MessagePhotoThumb({required this.attachment, required this.heroTag});

  final QuantaAttachment attachment;
  final String heroTag;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final sizeStr = formatCompactBytes(attachment.size);
    return QuantaPressScale(
      haptic: true,
      onTap: () => showQuantaPhotoLightbox(
        context: context,
        bytes: attachment.bytes!,
        title: attachment.name,
        subtitle: sizeStr,
        heroTag: heroTag,
      ),
      child: Container(
        width: 162,
        height: 118,
        decoration: BoxDecoration(
          borderRadius: BorderRadius.circular(14),
          border: Border.all(color: qc.border.withValues(alpha: 0.8), width: 0.8),
        ),
        clipBehavior: Clip.antiAlias,
        child: Stack(
          fit: StackFit.expand,
          children: [
            Hero(
              tag: heroTag,
              child: Image.memory(attachment.bytes!, fit: BoxFit.cover),
            ),
            Positioned(
              right: 6,
              bottom: 6,
              child: Container(
                padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                decoration: BoxDecoration(
                  color: Colors.black.withValues(alpha: 0.65),
                  borderRadius: BorderRadius.circular(6),
                ),
                child: Text(
                  sizeStr,
                  style: const TextStyle(
                    fontFamily: 'monospace',
                    fontSize: 10,
                    fontWeight: FontWeight.w600,
                    color: Color(0xFFFAFAFA),
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _ReasoningCard extends StatefulWidget {
  const _ReasoningCard({
    required this.reasoning,
    required this.isStreaming,
    required this.hasAnswer,
  });

  final String reasoning;
  final bool isStreaming;
  final bool hasAnswer;

  @override
  State<_ReasoningCard> createState() => _ReasoningCardState();
}

class _ReasoningCardState extends State<_ReasoningCard> {
  late bool _expanded = widget.isStreaming && !widget.hasAnswer;
  bool _userToggled = false;

  @override
  void didUpdateWidget(covariant _ReasoningCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!_userToggled && !oldWidget.hasAnswer && widget.hasAnswer) {
      _expanded = false;
    }
  }

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final primary = Theme.of(context).colorScheme.primary;
    final activelyThinking = widget.isStreaming && !widget.hasAnswer;
    return Container(
      decoration: BoxDecoration(
        color: qc.surfaceElevated,
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: qc.border),
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          InkWell(
            onTap: () {
              HapticFeedback.selectionClick();
              setState(() {
                _userToggled = true;
                _expanded = !_expanded;
              });
            },
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
              child: Row(
                children: [
                  if (activelyThinking)
                    QuantaStreamingCursor(color: qc.ok, size: 7)
                  else
                    Icon(Icons.auto_awesome_rounded, size: 15, color: primary),
                  const SizedBox(width: 9),
                  Expanded(
                    child: Text(
                      activelyThinking
                          ? context.tr(
                              'Reasoning in progress (${widget.reasoning.length} chars)',
                              'Raisonnement en cours (${widget.reasoning.length} car.)',
                            )
                          : context.tr(
                              'Reasoning (${widget.reasoning.length} chars)',
                              'Raisonnement (${widget.reasoning.length} car.)',
                            ),
                      style: TextStyle(
                        fontSize: 12.5,
                        fontWeight: FontWeight.w600,
                        color: qc.mutedText,
                      ),
                    ),
                  ),
                  AnimatedRotation(
                    turns: _expanded ? 0.5 : 0.0,
                    duration: QuantaMotion.fast,
                    curve: QuantaMotion.spring,
                    child: Icon(
                      Icons.keyboard_arrow_down_rounded,
                      size: 18,
                      color: qc.mutedText,
                    ),
                  ),
                ],
              ),
            ),
          ),
          AnimatedSize(
            duration: QuantaMotion.medium,
            curve: QuantaMotion.spring,
            alignment: Alignment.topCenter,
            child: _expanded
                ? Container(
                    padding: const EdgeInsets.fromLTRB(12, 0, 12, 12),
                    decoration: BoxDecoration(
                      border: Border(
                        top: BorderSide(
                          color: qc.border.withValues(alpha: 0.6),
                          width: 0.7,
                        ),
                      ),
                    ),
                    child: Padding(
                      padding: const EdgeInsets.only(top: 10),
                      child: SelectableText(
                        widget.reasoning,
                        style: TextStyle(
                          fontSize: 13,
                          color: qc.mutedText,
                          height: 1.5,
                        ),
                      ),
                    ),
                  )
                : const SizedBox.shrink(),
          ),
        ],
      ),
    );
  }
}

class _CacheHitPill extends StatelessWidget {
  const _CacheHitPill({
    required this.cachedTokens,
    this.promptTokens,
  });

  final int cachedTokens;
  final int? promptTokens;

  static String _compactTok(int n) => n >= 1000
      ? '${(n / 1000).toStringAsFixed(n >= 10000 ? 0 : 1)}k'
      : '$n';

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final isDark = Theme.of(context).brightness == Brightness.dark;
    final total = promptTokens;
    final ratio = (total != null && total >= cachedTokens && total > 0)
        ? (cachedTokens / total).clamp(0.0, 1.0)
        : null;
    final pct = ratio != null ? (ratio * 100).round() : null;
    final accent = isDark ? const Color(0xFF74C69D) : const Color(0xFF2D6A4F);
    final label = pct != null ? '$pct%' : _compactTok(cachedTokens);
    final tooltipText = pct != null
        ? context.tr(
            'KV Cache hit: $cachedTokens / $total tokens reused ($pct%)',
            'Cache KV : $cachedTokens / $total tokens réutilisés ($pct %)',
          )
        : context.tr(
            'KV Cache hit: $cachedTokens prompt tokens reused',
            'Cache KV : $cachedTokens tokens réutilisés',
          );

    return Tooltip(
      message: tooltipText,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 3),
        decoration: BoxDecoration(
          color: accent.withValues(alpha: isDark ? 0.14 : 0.09),
          borderRadius: BorderRadius.circular(8),
          border: Border.all(
            color: accent.withValues(alpha: isDark ? 0.34 : 0.28),
            width: 0.7,
          ),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(Icons.bolt_rounded, size: 12.5, color: accent),
            const SizedBox(width: 2.5),
            Text(
              label,
              style: TextStyle(
                fontFamily: 'monospace',
                fontSize: 10.5,
                fontWeight: FontWeight.w700,
                color: accent,
                letterSpacing: -0.2,
              ),
            ),
            if (ratio != null) ...[
              const SizedBox(width: 5),
              SizedBox(
                width: 22,
                height: 4,
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(99),
                  child: Stack(
                    children: [
                      Container(color: qc.border.withValues(alpha: 0.65)),
                      FractionallySizedBox(
                        widthFactor: ratio.clamp(0.08, 1.0),
                        child: Container(color: accent),
                      ),
                    ],
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

class _CopyMessageAction extends StatefulWidget {
  const _CopyMessageAction({required this.text});

  final String text;

  @override
  State<_CopyMessageAction> createState() => _CopyMessageActionState();
}

class _CopyMessageActionState extends State<_CopyMessageAction> {
  bool _copied = false;
  Timer? _timer;

  @override
  void dispose() {
    _timer?.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    return QuantaPressScale(
      onTap: () {
        Clipboard.setData(ClipboardData(text: widget.text));
        HapticFeedback.lightImpact();
        _timer?.cancel();
        setState(() => _copied = true);
        _timer = Timer(const Duration(milliseconds: 1700), () {
          if (mounted) setState(() => _copied = false);
        });
      },
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 3),
        child: AnimatedSwitcher(
          duration: QuantaMotion.micro,
          child: _copied
              ? Row(
                  key: const ValueKey('done'),
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Icon(Icons.check_rounded, size: 13.5, color: qc.ok),
                    const SizedBox(width: 4),
                    Text(
                      context.tr('Copied', 'Copié'),
                      style: TextStyle(
                        fontSize: 12,
                        fontWeight: FontWeight.w600,
                        color: qc.ok,
                      ),
                    ),
                  ],
                )
              : Row(
                  key: const ValueKey('idle'),
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Icon(Icons.copy_rounded, size: 13.5, color: qc.mutedText),
                    const SizedBox(width: 4),
                    Text(
                      context.tr('Copy', 'Copier'),
                      style: TextStyle(
                        fontSize: 12,
                        fontWeight: FontWeight.w500,
                        color: qc.mutedText,
                      ),
                    ),
                  ],
                ),
        ),
      ),
    );
  }
}

class _LocalToolTile extends StatelessWidget {
  const _LocalToolTile({
    super.key,
    required this.icon,
    required this.title,
    required this.subtitle,
    required this.onTap,
    this.enabled = true,
  });

  final IconData icon;
  final String title;
  final String subtitle;
  final VoidCallback onTap;
  final bool enabled;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final scheme = Theme.of(context).colorScheme;
    return Opacity(
      opacity: enabled ? 1.0 : 0.45,
      child: Material(
        color: qc.surfaceElevated,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(14),
          side: BorderSide(color: qc.border),
        ),
        child: InkWell(
          borderRadius: BorderRadius.circular(14),
          onTap: enabled ? onTap : null,
          child: Padding(
            padding: const EdgeInsets.all(12),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Icon(icon, size: 22, color: scheme.onSurface),
                const SizedBox(height: 8),
                Text(
                  title,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(
                    fontWeight: FontWeight.w700,
                    fontSize: 13.5,
                  ),
                ),
                const SizedBox(height: 2),
                Text(
                  subtitle,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(fontSize: 11.5, color: qc.mutedText),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class _MessageAction extends StatelessWidget {
  const _MessageAction({
    required this.icon,
    required this.label,
    required this.onTap,
    this.accent = false,
  });

  final IconData icon;
  final String label;
  final VoidCallback onTap;
  final bool accent;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final color = accent ? Theme.of(context).colorScheme.primary : qc.mutedText;
    return QuantaPressScale(
      haptic: true,
      onTap: onTap,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 3),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(icon, size: 13.5, color: color),
            const SizedBox(width: 4),
            Text(
              label,
              style: TextStyle(
                fontSize: 12,
                fontWeight: accent ? FontWeight.w600 : FontWeight.w500,
                color: color,
              ),
            ),
          ],
        ),
      ),
    );
  }
}
