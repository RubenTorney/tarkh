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
import '../../core/markdown_view.dart';
import '../../core/quanta_theme.dart';
import '../bench/bench_sheet.dart';
import '../bench/context_bench_sheet.dart';
import '../models/engine_sheet.dart';
import '../settings/settings_sheet.dart';
import 'chat_view_model.dart';
import 'history_sheet.dart';

class ChatScreen extends StatefulWidget {
  const ChatScreen({super.key, required this.viewModel});

  final ChatViewModel viewModel;

  @override
  State<ChatScreen> createState() => _ChatScreenState();
}

class _ChatScreenState extends State<ChatScreen> {
  final _promptCtrl = TextEditingController();
  final _scrollCtrl = ScrollController();
  final _imagePicker = ImagePicker();
  bool _pickingAttachment = false;
  final _speech = const SpeechInput();
  int _speechCounter = 0;
  int? _speechId;
  bool _speechStopping = false;
  String _speechPrefix = '';

  bool get _dictating => _speechId != null;

  @override
  void initState() {
    super.initState();
    widget.viewModel.addListener(_onModelChanged);
    if (NativeEngine.isAndroid) _speech.listen(_onSpeechUpdate);
  }

  @override
  void dispose() {
    widget.viewModel.removeListener(_onModelChanged);
    if (NativeEngine.isAndroid) {
      _speech.listen(null);
      if (_dictating) unawaited(_speech.cancel().catchError((Object _) {}));
    }
    _promptCtrl.dispose();
    _scrollCtrl.dispose();
    super.dispose();
  }

  void _onModelChanged() {
    if (!mounted) return;
    if (widget.viewModel.messages.isNotEmpty) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (_scrollCtrl.hasClients) {
          _scrollCtrl.animateTo(
            _scrollCtrl.position.maxScrollExtent,
            duration: const Duration(milliseconds: 160),
            curve: Curves.easeOut,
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
        final locale = WidgetsBinding.instance.platformDispatcher.locale;
        await _speech.start(id, locale.toLanguageTag());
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
    try {
      final picked = await _imagePicker.pickImage(
        source: source,
        maxWidth: 1600,
        maxHeight: 1600,
        imageQuality: 90,
      );
      if (picked == null || !mounted) return;
      if (await picked.length() > maxUploadBytes) {
        throw FormatException(
          language.text('The image exceeds 8 MiB.', 'L’image dépasse 8 Mio.'),
        );
      }
      final bytes = await picked.readAsBytes();
      if (!mounted) return;
      final lower = picked.name.toLowerCase();
      final mime = lower.endsWith('.png')
          ? 'image/png'
          : lower.endsWith('.webp')
          ? 'image/webp'
          : lower.endsWith('.gif')
          ? 'image/gif'
          : 'image/jpeg';
      widget.viewModel.addAttachment(
        QuantaAttachment.fromImageBytes(
          name: picked.name,
          mime: mime,
          bytes: bytes,
        ),
      );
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
    final vm = widget.viewModel;
    final visionStatus = vm.visionStatus;
    final visionDisabled = !vm.effectiveVisionActive;
    showModalBottomSheet<void>(
      context: context,
      showDragHandle: true,
      builder: (ctx) => SafeArea(
        child: Wrap(
          children: [
            ListTile(
              leading: Icon(
                visionStatus == VisionAvailability.active
                    ? Icons.photo_library_outlined
                    : visionStatus == VisionAvailability.availableOff
                    ? Icons.visibility_off_outlined
                    : Icons.hide_image_outlined,
              ),
              title: Text(
                context.tr('Choose from gallery', 'Image depuis la galerie'),
              ),
              subtitle: visionDisabled
                  ? Text(
                      visionStatus == VisionAvailability.availableOff
                          ? context.tr(
                              'Vision is paused — tap Vision in the bar to enable',
                              'Vision désactivée — activez Vision dans la barre',
                            )
                          : context.tr(
                              'Unavailable — import an mmproj projector in Models',
                              'Indisponible — importez un projecteur mmproj dans Modèles',
                            ),
                    )
                  : null,
              enabled: !visionDisabled,
              onTap: visionDisabled
                  ? null
                  : () {
                      Navigator.pop(ctx);
                      _pickImage(ImageSource.gallery);
                    },
            ),
            ListTile(
              leading: const Icon(Icons.photo_camera_outlined),
              title: Text(context.tr('Take a photo', 'Prendre une photo')),
              enabled: !visionDisabled,
              onTap: visionDisabled
                  ? null
                  : () {
                      Navigator.pop(ctx);
                      _pickImage(ImageSource.camera);
                    },
            ),
            ListTile(
              leading: const Icon(Icons.description_outlined),
              title: Text(
                context.tr('Attach documents', 'Joindre des documents'),
              ),
              subtitle: Text(
                NativeEngine.isAndroid
                    ? context.tr(
                        'PDF, Word, PowerPoint, Code, Text, CSV',
                        'PDF, Word, PowerPoint, Code, Texte, CSV',
                      )
                    : context.tr(
                        'Code, Text, CSV, Markdown, JSON',
                        'Code, Texte, CSV, Markdown, JSON',
                      ),
              ),
              onTap: () {
                Navigator.pop(ctx);
                _pickTextFile();
              },
            ),
            const SizedBox(height: 8),
          ],
        ),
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
    final firstLine = content
        .split('\n')
        .map((l) => l.replaceAll(RegExp(r'^[#*\s-]+'), '').trim())
        .firstWhere((l) => l.isNotEmpty, orElse: () => 'Tarkh Document');
    final title = firstLine.length > 48 ? firstLine.substring(0, 48) : firstLine;
    showModalBottomSheet<void>(
      context: context,
      showDragHandle: true,
      builder: (ctx) => SafeArea(
        child: Wrap(
          children: [
            ListTile(
              title: Text(
                context.tr(
                  'Export deliverable (100% offline)',
                  'Exporter le livrable (100 % hors ligne)',
                ),
                style: const TextStyle(fontWeight: FontWeight.w700),
              ),
              subtitle: Text(
                title,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
              ),
            ),
            ListTile(
              leading: const Icon(Icons.picture_as_pdf_outlined),
              title: Text(
                context.tr('PDF Document (.pdf)', 'Document PDF (.pdf)'),
              ),
              subtitle: Text(
                context.tr(
                  'Formatted A4 report with headings & code blocks',
                  'Rapport A4 mis en page avec titres et blocs de code',
                ),
              ),
              onTap: () {
                Navigator.pop(ctx);
                _exportDeliverable(
                  format: 'pdf',
                  title: title,
                  content: content,
                );
              },
            ),
            ListTile(
              leading: const Icon(Icons.slideshow_outlined),
              title: Text(
                context.tr(
                  'PowerPoint Deck (.pptx)',
                  'Présentation PowerPoint (.pptx)',
                ),
              ),
              subtitle: Text(
                context.tr(
                  '16:9 slides split automatically from headings',
                  'Diapositives 16:9 découpées automatiquement par titres',
                ),
              ),
              onTap: () {
                Navigator.pop(ctx);
                _exportDeliverable(
                  format: 'pptx',
                  title: title,
                  content: content,
                );
              },
            ),
            ListTile(
              leading: const Icon(Icons.article_outlined),
              title: Text(
                context.tr('Rich Markdown (.md)', 'Markdown enrichi (.md)'),
              ),
              subtitle: Text(
                context.tr(
                  'Ready for Obsidian, GitHub, Notion or VS Code',
                  'Prêt pour Obsidian, GitHub, Notion ou VS Code',
                ),
              ),
              onTap: () {
                Navigator.pop(ctx);
                _exportDeliverable(
                  format: 'md',
                  title: title,
                  content: content,
                );
              },
            ),
            const SizedBox(height: 8),
          ],
        ),
      ),
    );
  }

  void _openHistory() {
    _cancelSpeech();
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      showDragHandle: true,
      builder: (_) => HistorySheet(viewModel: widget.viewModel),
    );
  }

  void _openModels() {
    _cancelSpeech();
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      showDragHandle: true,
      builder: (_) => EngineSheet(viewModel: widget.viewModel),
    );
  }

  void _openSettings() {
    _cancelSpeech();
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      showDragHandle: true,
      builder: (_) => SettingsSheet(viewModel: widget.viewModel),
    );
  }

  void _openBench() {
    _cancelSpeech();
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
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
          body: SafeArea(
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
                      IconButton(
                        visualDensity: VisualDensity.compact,
                        icon: Icon(
                          isDark
                              ? Icons.light_mode_outlined
                              : Icons.dark_mode_outlined,
                          size: 20,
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
                        visualDensity: VisualDensity.compact,
                        icon: const Icon(Icons.edit_note_rounded, size: 23),
                        tooltip: context.tr('New chat', 'Nouvelle discussion'),
                        onPressed: vm.messages.isEmpty && vm.attachments.isEmpty
                            ? null
                            : () {
                                _cancelSpeech();
                                vm.clearChat();
                                _promptCtrl.clear();
                              },
                      ),
                      IconButton(
                        visualDensity: VisualDensity.compact,
                        onPressed: _openSettings,
                        tooltip: context.tr('Settings', 'Réglages'),
                        icon: const Icon(Icons.tune_rounded, size: 21),
                      ),
                      PopupMenuButton<String>(
                        tooltip: context.tr('More options', 'Plus d’options'),
                        icon: const Icon(Icons.more_horiz_rounded, size: 22),
                        onSelected: (option) {
                          if (option == 'bench') {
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
                    ],
                  ),
                ),
                // Whisper-thin top separator
                Container(
                  height: 0.6,
                  color: qc.border.withValues(alpha: 0.55),
                ),
                // Spacious transcript viewport
                Expanded(
                  child: vm.messages.isEmpty
                      ? _EmptyWelcome(
                          onChooseModel: vm.canSend ? null : _openModels,
                          onSelectPrompt: (p) {
                            _promptCtrl.text = p;
                            setState(() {});
                          },
                        )
                      : ListView.separated(
                          controller: _scrollCtrl,
                          padding: const EdgeInsets.fromLTRB(16, 16, 16, 20),
                          itemCount: vm.messages.length,
                          separatorBuilder: (_, _) =>
                              const SizedBox(height: 18),
                          itemBuilder: (context, index) => _MessageTile(
                            message: vm.messages[index],
                            prefillProgress: vm.prefillProgress,
                            isSearchingWeb:
                                index == vm.messages.length - 1 &&
                                vm.isSearchingWeb,
                            onExport: () =>
                                _showExportSheet(vm.messages[index].text),
                            onExportCode: (lang, code) => _exportDeliverable(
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
                                    final edited = vm.prepareEditLastUser();
                                    if (edited != null) {
                                      _promptCtrl.value = TextEditingValue(
                                        text: edited,
                                        selection: TextSelection.collapsed(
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
                // Floating minimalist Apple/ChatGPT pill composer
                Padding(
                  padding: const EdgeInsets.fromLTRB(12, 4, 12, 10),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      if (vm.attachments.isNotEmpty) ...[
                        SizedBox(
                          height: 38,
                          child: ListView.separated(
                            scrollDirection: Axis.horizontal,
                            itemCount: vm.attachments.length,
                            separatorBuilder: (_, _) =>
                                const SizedBox(width: 6),
                            itemBuilder: (context, idx) {
                              final file = vm.attachments[idx];
                              return Chip(
                                visualDensity: VisualDensity.compact,
                                avatar: file.bytes != null
                                    ? ClipRRect(
                                        borderRadius: BorderRadius.circular(4),
                                        child: Image.memory(
                                          file.bytes!,
                                          width: 20,
                                          height: 20,
                                          fit: BoxFit.cover,
                                        ),
                                      )
                                    : const Icon(
                                        Icons.description_outlined,
                                        size: 15,
                                      ),
                                label: Text(
                                  file.name,
                                  overflow: TextOverflow.ellipsis,
                                  style: const TextStyle(fontSize: 12),
                                ),
                                onDeleted: () => vm.removeAttachmentAt(idx),
                              );
                            },
                          ),
                        ),
                        const SizedBox(height: 6),
                      ],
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
                                          const SizedBox(width: 6),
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
                                          const SizedBox(width: 6),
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
                                                      context.tr(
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
        );
      },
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
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(99),
        child: Container(
          width: 34,
          height: 34,
          decoration: BoxDecoration(
            shape: BoxShape.circle,
            color: qc.surfaceMuted,
          ),
          child: Icon(
            icon,
            size: 20,
            color: Theme.of(context).colorScheme.onSurface,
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
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(99),
        child: Container(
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
    return InkWell(
      onTap: onTap,
      borderRadius: BorderRadius.circular(99),
      child: Container(
        height: 32,
        padding: const EdgeInsets.symmetric(horizontal: 10),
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
              size: 14,
              color: active ? primary : qc.mutedText,
            ),
            const SizedBox(width: 5),
            Text(
              label,
              style: TextStyle(
                fontSize: 12,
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
        child: InkWell(
          onTap: enabled ? onTap : null,
          borderRadius: BorderRadius.circular(99),
          child: Container(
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
              const _TarkhAvatar(size: 64, radius: 18, glow: true),
              const SizedBox(height: 16),
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 5),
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
                    Text(
                      context.tr(
                        'tarkh · on-device · 0 cloud',
                        'tarkh · sur l’appareil · 0 cloud',
                      ),
                      style: TextStyle(
                        fontFamily: 'monospace',
                        fontSize: 11.5,
                        color: qc.mutedText,
                        letterSpacing: 0.1,
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 14),
              Text(
                context.tr('How can I help?', 'Comment puis-je aider ?'),
                textAlign: TextAlign.center,
                style: const TextStyle(
                  fontSize: 24,
                  fontWeight: FontWeight.w700,
                  letterSpacing: -0.6,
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
              const SizedBox(height: 24),
              if (onChooseModel != null)
                FilledButton.icon(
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
              if (onChooseModel == null)
                for (var i = 0; i < starters.length; i++) ...[
                  if (i > 0) const SizedBox(height: 8),
                  InkWell(
                    onTap: () => onSelectPrompt(starters[i].prompt),
                    borderRadius: BorderRadius.circular(16),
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
          (MediaQuery.sizeOf(context).width * 0.80).clamp(240.0, 440.0);
      return Align(
        alignment: Alignment.centerRight,
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.end,
          mainAxisSize: MainAxisSize.min,
          children: [
            Container(
              constraints: BoxConstraints(maxWidth: maxBubbleWidth),
              padding: const EdgeInsets.symmetric(horizontal: 15, vertical: 10),
              decoration: BoxDecoration(
                color: qc.userBubble,
                borderRadius: const BorderRadius.only(
                  topLeft: Radius.circular(20),
                  topRight: Radius.circular(20),
                  bottomLeft: Radius.circular(20),
                  bottomRight: Radius.circular(6),
                ),
                border: Border.all(color: qc.userBubbleBorder, width: 0.9),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  if (message.attachments.isNotEmpty) ...[
                    Wrap(
                      spacing: 6,
                      runSpacing: 6,
                      children: [
                        for (final att in message.attachments)
                          if (att.bytes != null)
                            ClipRRect(
                              borderRadius: BorderRadius.circular(12),
                              child: Image.memory(
                                att.bytes!,
                                width: 150,
                                height: 110,
                                fit: BoxFit.cover,
                              ),
                            )
                          else
                            Container(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 8,
                                vertical: 3,
                              ),
                              decoration: BoxDecoration(
                                color: primary.withValues(alpha: 0.14),
                                borderRadius: BorderRadius.circular(8),
                              ),
                              child: Text(
                                att.name,
                                style: TextStyle(
                                  fontFamily: 'monospace',
                                  fontSize: 11.5,
                                  color: qc.userBubbleText,
                                ),
                              ),
                            ),
                      ],
                    ),
                    const SizedBox(height: 6),
                  ],
                  Text(
                    message.text.isEmpty
                        ? context.tr('(attachment)', '(pièce jointe)')
                        : message.text,
                    style: TextStyle(
                      color: qc.userBubbleText,
                      fontSize: 15.5,
                      height: 1.45,
                    ),
                  ),
                ],
              ),
            ),
            if (onEditUser != null)
              Padding(
                padding: const EdgeInsets.only(top: 4, right: 2),
                child: _MessageAction(
                  icon: Icons.edit_outlined,
                  label: context.tr('Edit', 'Modifier'),
                  onTap: onEditUser!,
                ),
              ),
          ],
        ),
      );
    }

    // Borderless ChatGPT/Apple-style assistant prose for maximum reading room
    final bodyContent = Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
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
            child: Material(
              color: qc.surfaceElevated,
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(14),
                side: BorderSide(color: qc.border),
              ),
              clipBehavior: Clip.antiAlias,
              child: ExpansionTile(
                initiallyExpanded: message.isStreaming && message.text.isEmpty,
                minTileHeight: 40,
                tilePadding: const EdgeInsets.symmetric(horizontal: 12),
                childrenPadding: const EdgeInsets.fromLTRB(12, 0, 12, 10),
                leading: Icon(
                  Icons.auto_awesome_rounded,
                  size: 16,
                  color: primary,
                ),
                title: Text(
                  message.isStreaming
                      ? context.tr(
                          'Reasoning in progress (${message.reasoning.length} chars)',
                          'Raisonnement en cours (${message.reasoning.length} car.)',
                        )
                      : context.tr(
                          'Reasoning (${message.reasoning.length} chars)',
                          'Raisonnement (${message.reasoning.length} car.)',
                        ),
                  style: TextStyle(
                    fontSize: 12.5,
                    fontWeight: FontWeight.w600,
                    color: qc.mutedText,
                  ),
                ),
                children: [
                  Align(
                    alignment: Alignment.centerLeft,
                    child: SelectableText(
                      message.reasoning,
                      style: TextStyle(
                        fontSize: 13,
                        color: qc.mutedText,
                        height: 1.45,
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ],
        if (message.isStreaming &&
            message.text.isEmpty &&
            message.reasoning.isEmpty)
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 6),
            child: Row(
              children: [
                SizedBox.square(
                  dimension: 17,
                  child: CircularProgressIndicator(
                    strokeWidth: 2.2,
                    value: prefillProgress == null
                        ? null
                        : prefillProgress!.processed / prefillProgress!.total,
                  ),
                ),
                const SizedBox(width: 10),
                Flexible(
                  child: Text(
                    isSearchingWeb
                        ? context.tr(
                            'Searching the web…',
                            'Recherche sur le web…',
                          )
                        : switch (prefillProgress) {
                            (processed: final processed, total: final total)
                                when processed < total =>
                              context.tr(
                                'Prefill $processed / $total tokens',
                                'Préremplissage $processed / $total tokens',
                              ),
                            _ => context.tr(
                              'Thinking…',
                              'Réflexion…',
                            ),
                          },
                    style: TextStyle(fontSize: 14, color: qc.mutedText),
                  ),
                ),
              ],
            ),
          )
        else if (message.text.isNotEmpty)
          QuantaMarkdownView(
            text: message.text,
            onExportCode: onExportCode,
          ),
      ],
    );

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        if (message.isError)
          Container(
            width: double.infinity,
            padding: const EdgeInsets.all(13),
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
          Padding(
            padding: const EdgeInsets.only(top: 8, left: 2),
            child: Wrap(
              spacing: 10,
              runSpacing: 4,
              crossAxisAlignment: WrapCrossAlignment.center,
              children: [
                if (message.stats != null)
                  Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 7,
                      vertical: 2,
                    ),
                    decoration: BoxDecoration(
                      color: qc.surfaceMuted,
                      borderRadius: BorderRadius.circular(6),
                    ),
                    child: Text(
                      message.stats!,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        fontFamily: 'monospace',
                        fontSize: 11,
                        color: qc.mutedText,
                      ),
                    ),
                  ),
                if (!message.isError && message.text.isNotEmpty) ...[
                  _MessageAction(
                    icon: Icons.copy_rounded,
                    label: context.tr('Copy', 'Copier'),
                    onTap: () {
                      Clipboard.setData(ClipboardData(text: message.text));
                      ScaffoldMessenger.of(context).showSnackBar(
                        SnackBar(
                          content: Text(
                            context.tr('Response copied', 'Réponse copiée'),
                          ),
                        ),
                      );
                    },
                  ),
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
      ],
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
    return InkWell(
      onTap: onTap,
      borderRadius: BorderRadius.circular(8),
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
