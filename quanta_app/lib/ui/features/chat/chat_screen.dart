import 'dart:async';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:material_ui/material_ui.dart';

import '../../../data/services/native_engine.dart';
import '../../../data/services/speech_input.dart';
import '../../../data/services/voice_output.dart';
import '../../../data/services/web_search.dart';
import '../../../domain/models/app_language.dart';
import '../../../domain/models/attachment.dart';
import '../../../domain/models/chat_message.dart';
import '../../../domain/models/chat_settings.dart';
import '../../../domain/models/download_source.dart';
import '../../../domain/models/model_catalog.dart';
import '../../../domain/models/peer_pairing.dart';
import '../../core/markdown_view.dart';
import '../../core/quanta_motion.dart';
import '../../core/quanta_theme.dart';
import '../../widgets/tarkh_toast.dart';
import '../bench/bench_sheet.dart';
import '../bench/context_bench_sheet.dart';
import '../browser/browser_use_sheet.dart';
import '../docs/document_studio_sheet.dart';
import '../help/help_faq_sheet.dart';
import '../help/onboarding_sheet.dart';
import '../image/image_studio_sheet.dart';
import '../models/app_update_sheet.dart';
import '../models/engine_sheet.dart';
import '../models/handoff_sheet.dart';
import '../models/model_library_sheet.dart';
import '../models/model_switcher_widgets.dart';
import '../models/server_guard.dart';
import '../settings/language_picker_sheet.dart';
import '../settings/settings_sheet.dart';
import '../voice/voice_call_screen.dart';
import 'chat_view_model.dart';
import 'history_sheet.dart';

enum _PhotoCompressionPreset {
  eco(768, 76, 'low', 'Eco · 768px', 'Éco · 768px'),
  balanced(1024, 80, 'medium', 'Optimal · 1024px', 'Optimal · 1024px'),
  hd(1536, 88, 'high', 'HD · 1536px', 'HD · 1536px');

  const _PhotoCompressionPreset(
    this.maxDim,
    this.quality,
    this.visionDetail,
    this.labelEn,
    this.labelFr,
  );

  final int maxDim;
  final int quality;
  final String visionDetail;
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
  final _promptFocus = FocusNode();
  final _scrollCtrl = ScrollController();
  final _imagePicker = ImagePicker();
  bool _pickingAttachment = false;
  bool _showScrollDown = false;
  _PhotoCompressionPreset _photoPreset = _PhotoCompressionPreset.balanced;
  final _speech = const SpeechInput();
  final _voiceOutput = const VoiceOutput();
  int _speechCounter = 0;
  int? _speechId;
  bool _speechStopping = false;
  String _speechPrefix = '';
  String? _speakingMessageId;
  int _lastArrivalNonce = 0;
  int _lastConfirmStopNonce = 0;
  bool _stopConfirmOpen = false;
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
  bool _didAutoOpenOnboarding = false;

  void _openHelpFaq() {
    unawaited(
      showHelpFaqSheet(
        context,
        widget.viewModel,
        onOpenModels: _openModels,
      ),
    );
  }

  void _openOnboarding() {
    unawaited(
      showOnboardingSheet(
        context,
        widget.viewModel,
        onOpenFullCatalog: _openModels,
      ),
    );
  }

  void _maybeAutoOpenOnboarding() {
    if (_didAutoOpenOnboarding || !mounted) return;
    if (widget.viewModel.shouldShowOnboarding) {
      _didAutoOpenOnboarding = true;
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (mounted && widget.viewModel.shouldShowOnboarding) {
          _openOnboarding();
        }
      });
    }
  }

  @override
  void initState() {
    super.initState();
    widget.viewModel.addListener(_onModelChanged);
    _scrollCtrl.addListener(_onScroll);
    if (NativeEngine.isMobile) _speech.listen(_onSpeechUpdate);
    _voiceOutput.listen(_onVoiceOutputEvent);
    if (widget.viewModel.arrivalMotionNonce > 0) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (mounted) _onModelChanged();
      });
    }
    _maybeAutoOpenOnboarding();
  }

  @override
  void dispose() {
    widget.viewModel.removeListener(_onModelChanged);
    _scrollCtrl.removeListener(_onScroll);
    _sendAnimCtrl.dispose();
    _arriveAnimCtrl.dispose();
    if (NativeEngine.isMobile) {
      _speech.listen(null, onlyIfCurrent: _onSpeechUpdate);
      if (_dictating) unawaited(_speech.cancel().catchError((Object _) {}));
    }
    _voiceOutput.listen(null, onlyIfCurrent: _onVoiceOutputEvent);
    if (_speakingMessageId != null) {
      unawaited(_voiceOutput.stop().catchError((Object _) {}));
    }
    _promptCtrl.dispose();
    _promptFocus.dispose();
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
    _maybeAutoOpenOnboarding();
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
    if (vm.confirmStopServerNonce != _lastConfirmStopNonce) {
      _lastConfirmStopNonce = vm.confirmStopServerNonce;
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (mounted) unawaited(_promptStopServer(allowKeepInBackground: false));
      });
    }
    final notice = vm.consumeContinuityNotice();
    if (notice != null && notice.isNotEmpty) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (mounted) _showSnack(notice);
      });
    }
    final compactNotice = vm.consumeCompactionNotice();
    if (compactNotice != null && compactNotice.isNotEmpty) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (mounted) _showSnack(compactNotice);
      });
    }
    if (vm.messages.isEmpty) {
      if (_showScrollDown) setState(() => _showScrollDown = false);
    } else {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (!mounted || !_scrollCtrl.hasClients) return;
        final dist = _scrollCtrl.position.maxScrollExtent - _scrollCtrl.offset;
        // Never yank the user away if they intentionally scrolled up to read earlier messages.
        if (dist < 140) {
          if (_showScrollDown) setState(() => _showScrollDown = false);
          if (vm.isGenerating) {
            // Pin immediately during live token streaming so 30-40 tok/s bursts never
            // cancel/restart 160ms spring scroll animations and cause jank.
            _scrollCtrl.jumpTo(_scrollCtrl.position.maxScrollExtent);
          } else {
            _scrollCtrl.animateTo(
              _scrollCtrl.position.maxScrollExtent,
              duration: const Duration(milliseconds: 160),
              curve: Curves.easeOutCubic,
            );
          }
        } else if (!_showScrollDown) {
          setState(() => _showScrollDown = true);
        }
      });
    }
  }

  Future<void> _promptStopServer({required bool allowKeepInBackground}) async {
    if (_stopConfirmOpen || !mounted) return;
    final vm = widget.viewModel;
    if (!vm.hasActiveServerToProtect) return;
    _stopConfirmOpen = true;
    try {
      final confirmed = await confirmStopServerDialog(
        context,
        vm,
        allowKeepInBackground: allowKeepInBackground,
      );
      if (confirmed && mounted) {
        await vm.unloadModel();
      }
    } finally {
      _stopConfirmOpen = false;
    }
  }

  void _showSnack(
    String msg, {
    bool isError = false,
    String? actionLabel,
    VoidCallback? onAction,
    Duration? duration,
  }) {
    showTarkhToast(
      context,
      msg,
      isError: isError,
      actionLabel: actionLabel,
      onAction: onAction,
      duration: duration,
    );
  }

  bool _isSpeechPermissionError(String message) {
    final lower = message.toLowerCase();
    return lower.contains('microphone') ||
        lower.contains('micro') ||
        lower.contains('appops') ||
        lower.contains('code 9');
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
      if (update.error case final error?) {
        final showSettings =
            NativeEngine.isMobile && _isSpeechPermissionError(error);
        _showSnack(
          error,
          isError: true,
          actionLabel:
              showSettings ? context.tr('Settings', 'Réglages') : null,
          onAction: showSettings
              ? () => unawaited(_speech.openAppSettings())
              : null,
          duration: showSettings ? const Duration(seconds: 6) : null,
        );
      }
    }
  }

  Future<void> _toggleSpeech() async {
    if (_speechStopping) {
      // Second tap while stopping force-cancels immediately so the red stop
      // button can never stay stuck even if a native callback is delayed.
      _cancelSpeech();
      return;
    }
    final old = _speechId;
    final id = old ?? ++_speechCounter;
    if (old == null) {
      FocusScope.of(context).unfocus();
      _speechPrefix = _promptCtrl.text.trimRight();
      if (NativeEngine.isMobile) {
        // Always ensure ChatScreen owns the speech channel before starting.
        _speech.listen(_onSpeechUpdate);
      }
      setState(() => _speechId = id);
    } else {
      setState(() => _speechStopping = true);
      // Failsafe: if native stop() takes > 3.5s without returning finished=true,
      // release the button cleanly so dictation never gets permanently locked.
      Future<void>.delayed(const Duration(milliseconds: 3500), () {
        if (mounted && _speechId == id && _speechStopping) {
          _cancelSpeech();
        }
      });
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
        final isPermError =
            error is PlatformException && error.code == 'permission';
        final resolvedMessage = message ??
            context.tr(
              'Dictation is unavailable.',
              'La dictée est indisponible.',
            );
        final showSettings = NativeEngine.isMobile &&
            (isPermError || _isSpeechPermissionError(resolvedMessage));
        _showSnack(
          resolvedMessage,
          isError: true,
          actionLabel:
              showSettings ? context.tr('Settings', 'Réglages') : null,
          onAction: showSettings
              ? () => unawaited(_speech.openAppSettings())
              : null,
          duration: showSettings ? const Duration(seconds: 6) : null,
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

  void _onVoiceOutputEvent(VoiceOutputEvent event) {
    if (!mounted) return;
    if (event.type == 'done' && _speakingMessageId != null) {
      setState(() => _speakingMessageId = null);
    }
  }

  static String _plainTextForSpeech(String raw) {
    return raw
        .replaceAll(RegExp(r'```[\s\S]*?```'), ' ')
        .replaceAllMapped(RegExp(r'`([^`]+)`'), (m) => m[1] ?? '')
        .replaceAllMapped(RegExp(r'\[([^\]]+)\]\([^\)]+\)'), (m) => m[1] ?? '')
        .replaceAll(RegExp(r'[#*_~>]+'), ' ')
        .replaceAll(RegExp(r'\s+'), ' ')
        .trim();
  }

  Future<void> _toggleSpeakMessage(ChatMessage message) async {
    if (_speakingMessageId == message.id) {
      setState(() => _speakingMessageId = null);
      await _voiceOutput.stop();
      return;
    }
    final spoken = _plainTextForSpeech(message.text);
    if (spoken.isEmpty) return;
    setState(() => _speakingMessageId = message.id);
    await _voiceOutput.init();
    final ok = await _voiceOutput.speak(
      spoken,
      language: widget.viewModel.settings.language.speechLocaleTag,
      flush: true,
    );
    if (!ok && mounted && _speakingMessageId == message.id) {
      setState(() => _speakingMessageId = null);
      _showSnack(
        context.tr(
          'Offline speech playback is unavailable on this device.',
          'La lecture vocale hors-ligne est indisponible sur cet appareil.',
        ),
      );
    }
  }

  Future<void> _openVoiceCall() async {
    _cancelSpeech();
    if (_speakingMessageId != null) {
      setState(() => _speakingMessageId = null);
      unawaited(_voiceOutput.stop().catchError((Object _) {}));
    }
    FocusScope.of(context).unfocus();
    HapticFeedback.lightImpact();
    await Navigator.of(context).push<void>(
      MaterialPageRoute<void>(
        fullscreenDialog: true,
        builder: (_) => VoiceCallScreen(
          viewModel: widget.viewModel,
          speech: _speech,
        ),
      ),
    );
    if (mounted) {
      if (NativeEngine.isMobile) {
        _speech.listen(_onSpeechUpdate);
      }
      _voiceOutput.listen(_onVoiceOutputEvent);
    }
  }

  Future<void> _pickImage(ImageSource source) async {
    if (_pickingAttachment) return;
    _pickingAttachment = true;
    final language = widget.viewModel.settings.language;
    final preset = _photoPreset;
    try {
      // Avoid double JPEG compression: let ImagePicker cap extreme camera
      // megapixel counts without re-quantizing quality, then let native
      // ImageCompressor perform ONE clean EXIF-aware resize + JPEG pass.
      final picked = await _imagePicker.pickImage(
        source: source,
        maxWidth: 2048,
        maxHeight: 2048,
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
        visionDetail: preset.visionDetail,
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
      if (mounted) _showSnack(err.toString(), isError: true);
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
          if (NativeEngine.isAndroid) ...['pdf', 'docx', 'pptx', 'xlsx'],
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
              extension == 'pdf' ||
                  extension == 'docx' ||
                  extension == 'pptx' ||
                  extension == 'xlsx'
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
              isError: true,
            );
          }
        }
      }
    } catch (error) {
      if (mounted) _showSnack(error.toString(), isError: true);
    } finally {
      _pickingAttachment = false;
    }
  }

  void _showAttachPicker() {
    _cancelSpeech();
    HapticFeedback.selectionClick();
    final vm = widget.viewModel;
    showQuantaModalSheet<void>(
      context: context,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setSheetState) => ListenableBuilder(
          listenable: vm,
          builder: (ctx, _) {
          final qc = Theme.of(ctx).extension<QuantaColors>()!;
          final primary = Theme.of(ctx).colorScheme.primary;
          final curVisionStatus = vm.visionStatus;
          final curVisionDisabled = !vm.effectiveVisionActive;
          final missingVision = vm.missingVisionCompanion;
          final dlVision = vm.isDownloadingVision ? vm.bundleDownloadProgress : null;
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
                    subtitle: curVisionDisabled
                        ? (curVisionStatus == VisionAvailability.availableOff
                            ? context.tr(
                                'Vision paused: enable Vision to send photos',
                                'Vision en pause : activez Vision pour envoyer des photos',
                              )
                            : missingVision != null
                            ? context.tr(
                                'Vision module (${missingVision.sizeLabelFor(vm.settings.language)}) required for photos',
                                'Module Vision (${missingVision.sizeLabelFor(vm.settings.language)}) requis pour les photos',
                              )
                            : vm.isLocalQuantaCoreTextOnly
                            ? context.tr(
                                'This model runs text-only: switch to Qwen4 or MiniCPM-o 5.5 + Vision',
                                'Ce modèle est texte seul : utilisez Qwen4 ou MiniCPM-o 5.5 + Vision',
                              )
                            : context.tr(
                                'Text-only model: import an mmproj projector for photos',
                                'Modèle texte seul : importez un projecteur mmproj pour la vision',
                              ))
                        : context.tr(
                            'Vision active · photos auto-compressed on device',
                            'Vision active · photos compressées sur l’appareil',
                          ),
                    closeTooltip: context.tr('Close', 'Fermer'),
                  ),
                  const SizedBox(height: 14),
                  if (curVisionDisabled && missingVision != null) ...[
                    Container(
                      key: const Key('attach_download_vision_card'),
                      padding: const EdgeInsets.all(12),
                      decoration: BoxDecoration(
                        color: qc.surfaceElevated,
                        borderRadius: BorderRadius.circular(14),
                        border: Border.all(
                          color: primary.withValues(alpha: 0.35),
                        ),
                      ),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          Row(
                            children: [
                              Icon(
                                Icons.visibility_outlined,
                                size: 18,
                                color: primary,
                              ),
                              const SizedBox(width: 8),
                              Expanded(
                                child: Column(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    Text(
                                      context.tr(
                                        'Install Vision module',
                                        'Installer le module Vision',
                                      ),
                                      style: const TextStyle(
                                        fontSize: 13.5,
                                        fontWeight: FontWeight.w700,
                                      ),
                                    ),
                                    Text(
                                      '${missingVision.fileName} · ${missingVision.sizeLabelFor(vm.settings.language)}',
                                      maxLines: 1,
                                      overflow: TextOverflow.ellipsis,
                                      style: TextStyle(
                                        fontFamily: 'monospace',
                                        fontSize: 12,
                                        color: qc.mutedText,
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                            ],
                          ),
                          const SizedBox(height: 10),
                          if (dlVision != null) ...[
                            ClipRRect(
                              borderRadius: BorderRadius.circular(99),
                              child: LinearProgressIndicator(
                                value: dlVision.overallFraction > 0
                                    ? dlVision.overallFraction.clamp(0.0, 1.0)
                                    : null,
                                minHeight: 5,
                              ),
                            ),
                            const SizedBox(height: 6),
                            Row(
                              children: [
                                Expanded(
                                  child: Text(
                                    () {
                                      final src =
                                          DownloadSource.formatActiveSource(
                                            dlVision.activeSource,
                                            context.appLanguage,
                                          );
                                      final srcPart =
                                          src.isNotEmpty ? ' · $src' : '';
                                      final speedPart =
                                          dlVision.bytesPerSecond != null &&
                                                  dlVision.bytesPerSecond! > 0
                                              ? ' · ${(dlVision.bytesPerSecond! / (1024 * 1024)).toStringAsFixed(1)} MB/s'
                                              : '';
                                      return '${(dlVision.overallFraction * 100).round()}%$speedPart$srcPart';
                                    }(),
                                    style: TextStyle(
                                      fontFamily: 'monospace',
                                      fontSize: 12,
                                      color: qc.mutedText,
                                    ),
                                  ),
                                ),
                                TextButton(
                                  onPressed: () =>
                                      unawaited(vm.cancelBundleDownload()),
                                  child: Text(context.tr('Cancel', 'Annuler')),
                                ),
                              ],
                            ),
                          ] else
                            FilledButton.icon(
                              key: const Key('attach_download_vision_btn'),
                              onPressed: vm.isDownloadingBundle || vm.isLoading
                                  ? null
                                  : () => unawaited(vm.downloadVisionModule()),
                              icon: const Icon(Icons.download_rounded, size: 17),
                              label: Text(
                                context.tr(
                                  'Download & enable (${missingVision.sizeLabelFor(vm.settings.language)})',
                                  'Télécharger et activer (${missingVision.sizeLabelFor(vm.settings.language)})',
                                ),
                              ),
                            ),
                        ],
                      ),
                    ),
                    const SizedBox(height: 10),
                  ],
                  if (!curVisionDisabled) ...[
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
                                Expanded(
                                  child: Text(
                                    context.tr(
                                      'ON-DEVICE PHOTO COMPRESSION',
                                      'COMPRESSION PHOTO LOCALE',
                                    ),
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    style: TextStyle(
                                      fontFamily: 'monospace',
                                      fontSize: 12,
                                      fontWeight: FontWeight.w700,
                                      letterSpacing: 0.4,
                                      color: qc.mutedText,
                                    ),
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
                                        semanticLabel: p.label(ctx),
                                        semanticSelected: _photoPreset == p,
                                        semanticToggled: _photoPreset == p,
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
                                              fontSize: 12,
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
                                subtitle: curVisionDisabled
                                    ? context.tr(
                                        'Requires Vision',
                                        'Vision requise',
                                      )
                                    : context.tr(
                                        'Local vision',
                                        'Vision locale',
                                      ),
                                enabled: !curVisionDisabled,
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
                      icon: curVisionStatus == VisionAvailability.active
                          ? Icons.photo_library_outlined
                          : curVisionStatus == VisionAvailability.availableOff
                          ? Icons.visibility_off_outlined
                          : Icons.hide_image_outlined,
                      title: context.tr(
                        'Choose from gallery',
                        'Image depuis la galerie',
                      ),
                      subtitle: curVisionDisabled
                          ? (curVisionStatus == VisionAvailability.availableOff
                              ? context.tr(
                                  'Tap Vision in the bar to enable',
                                  'Activez Vision dans la barre',
                                )
                              : missingVision != null
                              ? context.tr(
                                  'Download the Vision module above first',
                                  'Téléchargez d’abord le module Vision ci-dessus',
                                )
                              : vm.isLocalQuantaCoreTextOnly
                              ? context.tr(
                                  'Requires Qwen4 + Vision, a VLM GGUF, or remote server',
                                  'Nécessite Qwen4 + Vision, un VLM GGUF ou un serveur distant',
                                )
                              : context.tr(
                                  'Import an mmproj projector in Models',
                                  'Importez un projecteur mmproj dans Modèles',
                                ))
                          : context.tr(
                              'Smart resize for fast local vision prefill',
                              'Redimensionnement rapide pour la vision locale',
                            ),
                      enabled: !curVisionDisabled,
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
                              ? context.tr('Think: On', 'Réflexion : activée')
                              : context.tr(
                                  'Think: Off',
                                  'Réflexion : désactivée',
                                ),
                          style: const TextStyle(fontSize: 12),
                        ),
                        onSelected: (v) {
                          vm.updateSettings(vm.settings.copyWith(think: v));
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
                            vm.settings.copyWith(
                              webSearch: v,
                              deepResearch: v ? vm.settings.deepResearch : false,
                            ),
                          );
                          setSheetState(() {});
                        },
                      ),
                      FilterChip(
                        key: const Key('tool_strip_deep_research'),
                        visualDensity: VisualDensity.compact,
                        showCheckmark: false,
                        selected: vm.settings.deepResearch,
                        label: Text(
                          context.tr('Deep Research', 'Deep Research'),
                          style: const TextStyle(fontSize: 12),
                        ),
                        onSelected: (v) {
                          vm.updateSettings(
                            vm.settings.copyWith(
                              webSearch: v ? true : vm.settings.webSearch,
                              deepResearch: v,
                            ),
                          );
                          setSheetState(() {});
                        },
                      ),
                      if (vm.activeModelSupportsUncensored &&
                          !vm.isActiveModelBakedAbliterated)
                        FilterChip(
                          key: const Key('tool_strip_steer'),
                          visualDensity: VisualDensity.compact,
                          showCheckmark: false,
                          selected: vm.isActiveModelUncensored,
                          avatar: Icon(
                            vm.isDownloadingSteer
                                ? Icons.downloading_rounded
                                : vm.isActiveModelUncensored
                                ? Icons.lock_open_rounded
                                : Icons.lock_outline_rounded,
                            size: 14,
                          ),
                          label: Text(
                            vm.isDownloadingSteer
                                ? context.tr('Enabling…', 'Activation…')
                                : vm.isActiveModelUncensored
                                ? context.tr(
                                    'Uncensored : ON',
                                    'Non censuré : ON',
                                  )
                                : context.tr('Uncensored', 'Non censuré'),
                            style: const TextStyle(fontSize: 12),
                          ),
                          onSelected: (vm.togglingSteer ||
                                  vm.isDownloadingSteer)
                              ? null
                              : (v) async {
                                  final target =
                                      vm.localModel ?? vm.skippedAutoReloadModel;
                                  if (vm.settings.useEmbedded &&
                                      target != null) {
                                    if (vm.missingSteerCompanion != null && v) {
                                      Navigator.pop(ctx);
                                      unawaited(
                                        vm.setModelUncensored(target, true),
                                      );
                                      return;
                                    }
                                    await vm.setModelUncensored(target, v);
                                  } else {
                                    await vm.setSteerEnabled(v);
                                  }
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
      if (mounted) _showSnack(err.toString(), isError: true);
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
      builder: (_) => DocumentStudioSheet.exportPreview(
        title: title,
        content: content,
        onExport: (format, docTitle, docContent) => _exportDeliverable(
          format: format,
          title: docTitle,
          content: docContent,
        ),
        onOpenUrl: _openInAppUrl,
      ),
    );
  }

  void _openAttachmentPreview(QuantaAttachment attachment) {
    HapticFeedback.selectionClick();
    showQuantaModalSheet<void>(
      context: context,
      builder: (_) => DocumentStudioSheet.inspectAttachment(
        attachment: attachment,
        onExport: (format, docTitle, docContent) => _exportDeliverable(
          format: format,
          title: docTitle,
          content: docContent,
        ),
        onOpenUrl: _openInAppUrl,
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

  void _openModels({
    EngineHubTab? initialTab,
    CatalogSpotlightFilter? openCatalogSpotlight,
  }) {
    _cancelSpeech();
    unawaited(
      showTarkhEngineHubModal(
        context,
        viewModel: widget.viewModel,
        initialTab: initialTab,
        openCatalogSpotlight: openCatalogSpotlight,
      ),
    );
  }

  void _openQuickModelSwitcher() {
    _cancelSpeech();
    unawaited(
      showTarkhModelSwitcherModal(
        context,
        viewModel: widget.viewModel,
      ),
    );
  }

  Future<void> _downloadAndLoadBestModel(CatalogModel model) async {
    final vm = widget.viewModel;
    final res = await vm.downloadCatalogBundle(model);
    if (!mounted || res == null || !res.ok) return;
    final installed = model.matchInstalled(vm.localFiles);
    if (installed != null) {
      await vm.loadModel(installed);
    }
  }

  void _openHandoff() {
    _cancelSpeech();
    HapticFeedback.selectionClick();
    showQuantaModalSheet<void>(
      context: context,
      builder: (_) => HandoffSheet(
        viewModel: widget.viewModel,
        onTriggerSendMotion: _runSendHandoffMotion,
        onOpenModels: () {
          Navigator.of(context).pop();
          _openModels();
        },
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

  void _openInAppUrl(String url, {String? title}) {
    final clean = url.trim();
    if (!clean.startsWith('http://') && !clean.startsWith('https://')) return;
    final isDark = Theme.of(context).brightness == Brightness.dark;
    unawaited(
      widget.viewModel
          .openInAppBrowser(clean, title: title, dark: isDark)
          .then((opened) {
            if (!opened && mounted) {
              Clipboard.setData(ClipboardData(text: clean));
              showTarkhToast(
                context,
                context.tr('Source URL copied', 'URL de la source copiée'),
              );
            }
          }),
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
      builder: (_) => SettingsSheet(
        viewModel: widget.viewModel,
        onOpenApiTab: () => _openModels(initialTab: EngineHubTab.api),
      ),
    );
  }

  void _openBench() {
    _cancelSpeech();
    HapticFeedback.selectionClick();
    showQuantaModalSheet<void>(
      context: context,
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
          child: PopScope(
            canPop: !vm.hasActiveServerToProtect && !vm.isOledServerLocked,
            onPopInvokedWithResult: (didPop, _) {
              if (didPop) return;
              if (vm.isOledServerLocked) {
                _showSnack(
                  context.tr(
                    'Tap "Unlock screen" to exit OLED server lock.',
                    'Appuyez sur « Déverrouiller l’écran » pour quitter le mode verrouillé.',
                  ),
                );
                return;
              }
              if (vm.hasActiveServerToProtect) {
                unawaited(_promptStopServer(allowKeepInBackground: true));
              }
            },
            child: Stack(
              children: [
                Scaffold(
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
                              color: qc.ok.withValues(
                                alpha: (1.0 - arriveT).clamp(0.0, 0.9),
                              ),
                              boxShadow: [
                                BoxShadow(
                                  color: qc.ok.withValues(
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
                // Breathable Swiss-monochrome header:
                // - On compact screens (<640dp): 2 clean tiers so Brand + Actions never crush
                //   the active model name into "Q…", and the full active model pill sits
                //   comfortably on Row 2 with status dot, format tag, and model-picker chevron.
                // - On wide screens (>=640dp): spacious single-row layout.
                LayoutBuilder(
                  builder: (context, constraints) {
                    final maxW = constraints.maxWidth;
                    final isCompactTop = maxW < 640;
                    final textScale = MediaQuery.textScalerOf(context).scale(1.0);
                    final neededForExtras = vm.hasChatArchive ? 420.0 : 380.0;
                    final showExtraTopActions =
                        maxW >= neededForExtras && textScale <= 1.15;
                    const iconSide = 44.0;

                    Widget buildBrandTitle() => Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        _TarkhAvatar(size: 26, radius: 7.5),
                        const SizedBox(width: 7),
                        Flexible(
                          child: Text(
                            'Tarkh',
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                              fontSize: 15.5,
                              fontWeight: FontWeight.w700,
                              letterSpacing: -0.35,
                              color: scheme.onSurface,
                            ),
                          ),
                        ),
                      ],
                    );

                    Widget buildModelSelectorPill({required bool fullWidth}) =>
                        TarkhModelSelectorPill(
                          viewModel: vm,
                          fullWidth: fullWidth,
                          onTap: _openQuickModelSwitcher,
                        );

                    final actionRow = <Widget>[
                      _ContinuityRolePill(
                        key: const Key('continuity_role_pill'),
                        role: vm.deviceRole,
                        clients: vm.remoteBridge.continuityClients,
                        hasSavedPeers:
                            vm.savedPeers.isNotEmpty ||
                            vm.suggestedHandoffTargetName != null,
                        onTap: _openHandoff,
                      ),
                      IconButton(
                        padding: EdgeInsets.zero,
                        constraints: const BoxConstraints(
                          minWidth: iconSide,
                          minHeight: iconSide,
                        ),
                        icon: const Icon(Icons.edit_note_rounded, size: 21),
                        tooltip: context.tr('New chat', 'Nouvelle discussion'),
                        onPressed: vm.messages.isEmpty && vm.attachments.isEmpty
                            ? null
                            : () {
                                _cancelSpeech();
                                final hadMessages = vm.messages.isNotEmpty;
                                vm.clearChat(allowUndo: true);
                                _promptCtrl.clear();
                                if (hadMessages && vm.canUndoClearChat) {
                                  showTarkhToast(
                                    context,
                                    context.tr(
                                      'Started a new chat',
                                      'Nouvelle discussion démarrée',
                                    ),
                                    actionLabel: context.tr('Undo', 'Annuler'),
                                    onAction: vm.undoClearChat,
                                    duration: const Duration(seconds: 5),
                                  );
                                }
                              },
                      ),
                      if (showExtraTopActions)
                        Tooltip(
                          message: context.tr(
                            'Switch language',
                            'Changer de langue',
                          ),
                          child: Semantics(
                            button: true,
                            label: context.tr(
                              'Switch language',
                              'Changer de langue',
                            ),
                            child: InkWell(
                              borderRadius: BorderRadius.circular(10),
                              onTap: () {
                                HapticFeedback.selectionClick();
                                showLanguagePickerSheet(context, vm);
                              },
                              child: SizedBox(
                                height: iconSide,
                                child: Center(
                                  child: Container(
                                    height: 28,
                                    padding: const EdgeInsets.symmetric(
                                      horizontal: 7,
                                    ),
                                    alignment: Alignment.center,
                                    decoration: BoxDecoration(
                                      color: scheme.surfaceContainerHighest
                                          .withValues(alpha: 0.72),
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
                                                fontSize: 12,
                                                letterSpacing: 0.1,
                                              ),
                                        ),
                                      ],
                                    ),
                                  ),
                                ),
                              ),
                            ),
                          ),
                        ),
                      IconButton(
                        key: const Key('chat_topbar_help_btn'),
                        padding: EdgeInsets.zero,
                        constraints: const BoxConstraints(
                          minWidth: iconSide,
                          minHeight: iconSide,
                        ),
                        onPressed: _openHelpFaq,
                        tooltip: context.tr('Help & FAQ', 'Aide & FAQ'),
                        icon: const Icon(Icons.help_outline_rounded, size: 19),
                      ),
                      IconButton(
                        padding: EdgeInsets.zero,
                        constraints: const BoxConstraints(
                          minWidth: iconSide,
                          minHeight: iconSide,
                        ),
                        onPressed: _openSettings,
                        tooltip: context.tr('Settings', 'Réglages'),
                        icon: const Icon(Icons.tune_rounded, size: 19),
                      ),
                      SizedBox(
                        width: iconSide,
                        height: iconSide,
                        child: PopupMenuButton<String>(
                          padding: EdgeInsets.zero,
                          tooltip: context.tr('More options', 'Plus d’options'),
                          icon: const Icon(Icons.more_horiz_rounded, size: 21),
                          onSelected: (option) {
                            if (option == 'help') {
                              _openHelpFaq();
                            } else if (option == 'onboarding') {
                              _openOnboarding();
                            } else if (option == 'language') {
                              showLanguagePickerSheet(context, vm);
                            } else if (_kBrowserUseEnabled &&
                                option == 'browser') {
                              _openBrowserUse();
                            } else if (option == 'bench') {
                              _openBench();
                            } else if (option == 'compact') {
                              unawaited(vm.compactConversation());
                            } else if (option == 'cache') {
                              final cleared = context.tr(
                                'Chat cache cleared',
                                'Cache du chat purgé',
                              );
                              unawaited(
                                vm.purgeContextCache().then((_) {
                                  if (!mounted) return;
                                  final err = vm.engineError;
                                  _showSnack(
                                    err ?? cleared,
                                    isError: err != null,
                                  );
                                }),
                              );
                            } else if (option == 'changelog') {
                              unawaited(showPatchLogSheet(context, vm));
                            } else {
                              vm.toggleTheme(
                                isDark ? Brightness.dark : Brightness.light,
                              );
                            }
                          },
                          itemBuilder: (_) => [
                            PopupMenuItem(
                              key: const Key('chat_menu_help_item'),
                              value: 'help',
                              child: Row(
                                children: [
                                  const Icon(Icons.help_outline_rounded, size: 18),
                                  const SizedBox(width: 10),
                                  Flexible(
                                    child: Text(
                                      context.tr('Help & FAQ', 'Aide & FAQ'),
                                      overflow: TextOverflow.ellipsis,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                            PopupMenuItem(
                              key: const Key('chat_menu_onboarding_item'),
                              value: 'onboarding',
                              child: Row(
                                children: [
                                  const Icon(Icons.school_outlined, size: 18),
                                  const SizedBox(width: 10),
                                  Flexible(
                                    child: Text(
                                      context.tr(
                                        'Starter guide',
                                        'Tutoriel de démarrage',
                                      ),
                                      overflow: TextOverflow.ellipsis,
                                    ),
                                  ),
                                ],
                              ),
                            ),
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
                                        context.tr(
                                          'Browser-Use',
                                          'Browser-Use',
                                        ),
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
                                  Flexible(
                                    child: Text(
                                      'Benchmark',
                                      overflow: TextOverflow.ellipsis,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                            PopupMenuItem(
                              value: 'compact',
                              enabled: vm.canCompactConversation,
                              child: Row(
                                children: [
                                  const Icon(Icons.compress_rounded, size: 18),
                                  const SizedBox(width: 10),
                                  Flexible(
                                    child: Text(
                                      context.tr(
                                        'Compact context',
                                        'Compacter le contexte',
                                      ),
                                      overflow: TextOverflow.ellipsis,
                                    ),
                                  ),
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
                                    Flexible(
                                      child: Text(
                                        context.tr(
                                          'Clear chat cache',
                                          'Purger le cache du chat',
                                        ),
                                        overflow: TextOverflow.ellipsis,
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                            PopupMenuItem(
                              key: const Key('chat_menu_patch_log_item'),
                              value: 'changelog',
                              child: Row(
                                children: [
                                  const Icon(Icons.history_rounded, size: 18),
                                  const SizedBox(width: 10),
                                  Flexible(
                                    child: Text(
                                      context.tr(
                                        'Patch notes',
                                        'Notes de version',
                                      ),
                                      overflow: TextOverflow.ellipsis,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                            if (!showExtraTopActions)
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
                                    Flexible(
                                      child: Text(
                                        isDark
                                            ? context.tr(
                                                'Light theme',
                                                'Mode clair',
                                              )
                                            : context.tr(
                                                'Dark theme',
                                                'Mode sombre',
                                              ),
                                        overflow: TextOverflow.ellipsis,
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                          ],
                        ),
                      ),
                    ];

                    if (isCompactTop) {
                      return Column(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Padding(
                            padding: const EdgeInsets.fromLTRB(4, 2, 4, 2),
                            child: Row(
                              children: [
                                if (vm.hasChatArchive)
                                  IconButton(
                                    padding: EdgeInsets.zero,
                                    constraints: const BoxConstraints(
                                      minWidth: iconSide,
                                      minHeight: iconSide,
                                    ),
                                    tooltip: context.tr('Chats', 'Discussions'),
                                    onPressed: _openHistory,
                                    icon: const Icon(
                                      Icons.menu_rounded,
                                      size: 21,
                                    ),
                                  ),
                                Expanded(
                                  child: Align(
                                    alignment: AlignmentDirectional.centerStart,
                                    child: InkWell(
                                      onTap: vm.initialized
                                          ? _openModels
                                          : null,
                                      borderRadius: BorderRadius.circular(10),
                                      child: Padding(
                                        padding: const EdgeInsets.symmetric(
                                          horizontal: 4,
                                          vertical: 6,
                                        ),
                                        child: buildBrandTitle(),
                                      ),
                                    ),
                                  ),
                                ),
                                ...actionRow,
                              ],
                            ),
                          ),
                          Padding(
                            padding: const EdgeInsets.fromLTRB(12, 2, 12, 6),
                            child: buildModelSelectorPill(fullWidth: true),
                          ),
                        ],
                      );
                    }

                    return Padding(
                      padding: const EdgeInsets.fromLTRB(10, 4, 10, 4),
                      child: Row(
                        children: [
                          if (vm.hasChatArchive) ...[
                            IconButton(
                              padding: EdgeInsets.zero,
                              constraints: const BoxConstraints(
                                minWidth: iconSide,
                                minHeight: iconSide,
                              ),
                              tooltip: context.tr('Chats', 'Discussions'),
                              onPressed: _openHistory,
                              icon: const Icon(Icons.menu_rounded, size: 22),
                            ),
                            const SizedBox(width: 4),
                          ],
                          buildBrandTitle(),
                          const SizedBox(width: 12),
                          Expanded(
                            child: Align(
                              alignment: AlignmentDirectional.centerStart,
                              child: ConstrainedBox(
                                constraints: const BoxConstraints(
                                  maxWidth: 380,
                                ),
                                child: buildModelSelectorPill(fullWidth: false),
                              ),
                            ),
                          ),
                          const SizedBox(width: 8),
                          ...actionRow,
                        ],
                      ),
                    );
                  },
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
                // 1-Tap USB-C Pairing confirmation banner (highest priority)
                AnimatedSize(
                  duration: QuantaMotion.fast,
                  curve: QuantaMotion.spring,
                  alignment: Alignment.topCenter,
                  child: vm.pendingPairingRequest != null
                      ? Builder(
                          builder: (context) {
                            final req = vm.pendingPairingRequest!;
                            return _PairingRequestBanner(
                              key: const Key('chat_pairing_request_banner'),
                              request: req,
                              onAllow: () => unawaited(
                                vm.respondToPairingRequest(
                                  true,
                                  requestId: req.requestId,
                                  code: req.code.isNotEmpty
                                      ? req.code
                                      : req.displayCode,
                                ),
                              ),
                              onDeny: () => unawaited(
                                vm.respondToPairingRequest(
                                  false,
                                  requestId: req.requestId,
                                ),
                              ),
                            );
                          },
                        )
                      : const SizedBox.shrink(),
                ),
                // Main-screen thermal warning banner (thermalStatus >= 2)
                AnimatedSize(
                  duration: QuantaMotion.fast,
                  curve: QuantaMotion.spring,
                  alignment: Alignment.topCenter,
                  child: ((vm.memory?.thermalStatus ?? 0) >= 2 &&
                          vm.settings.powerProfile != PowerProfile.eco)
                      ? _ChatThermalBanner(
                          key: const Key('chat_thermal_warning_banner'),
                          thermalStatus: vm.memory!.thermalStatus,
                          busy: vm.isLoading,
                          onSwitchToEco: () {
                            vm.applyPowerProfile(
                              PowerProfile.eco,
                              applyImmediately: true,
                            );
                            _showSnack(
                              context.tr(
                                'Switched to Eco profile.',
                                'Passage en mode Éco activé.',
                              ),
                            );
                          },
                        )
                      : const SizedBox.shrink(),
                ),
                // Subtle dismissible Swiss-Monochrome update banner when a newer release exists
                AnimatedSize(
                  duration: QuantaMotion.fast,
                  curve: QuantaMotion.spring,
                  alignment: Alignment.topCenter,
                  child: vm.showAppUpdateBanner
                      ? AppUpdateBanner(
                          key: const Key('chat_app_update_banner'),
                          updateInfo: vm.appUpdateInfo!,
                          onReview: () =>
                              unawaited(showAppUpdateSheet(context, vm)),
                          onDismiss: () =>
                              unawaited(vm.dismissAppUpdateBanner()),
                        )
                      : const SizedBox.shrink(),
                ),
                // Tap-to-load banner when startup auto-reload was skipped for RAM safety
                AnimatedSize(
                  duration: QuantaMotion.fast,
                  curve: QuantaMotion.spring,
                  alignment: Alignment.topCenter,
                  child: (vm.skippedAutoReloadModel != null && !vm.isLoading)
                      ? _SkippedAutoReloadBanner(
                          key: const Key('chat_skipped_autoreload_banner'),
                          modelName: vm.skippedAutoReloadModel!.displayName,
                          onLoad: () =>
                              unawaited(vm.loadSkippedAutoReloadModel()),
                          onDismiss: vm.dismissSkippedAutoReload,
                        )
                      : const SizedBox.shrink(),
                ),
                // Inline engine loading status or typed recoverable error banner
                AnimatedSize(
                  duration: QuantaMotion.fast,
                  curve: QuantaMotion.spring,
                  alignment: Alignment.topCenter,
                  child: vm.isLoading
                      ? _EngineLoadingBanner(
                          key: const Key('chat_engine_loading_banner'),
                          label: context.tr(
                            'Preparing model on device…',
                            'Préparation du modèle sur l’appareil…',
                          ),
                          onCancel: () => unawaited(vm.unloadModel()),
                        )
                      : vm.isDownloadingVision &&
                            vm.bundleDownloadProgress != null
                      ? _VisionDownloadBanner(
                          key: const Key('chat_vision_download_banner'),
                          progress: vm.bundleDownloadProgress!,
                          onCancel: () => unawaited(vm.cancelBundleDownload()),
                        )
                      : (vm.uiError != null &&
                            vm.uiError!.message.trim().isNotEmpty)
                      ? _EngineErrorBanner(
                          key: const Key('chat_engine_error_banner'),
                          uiError: vm.uiError!,
                          repairBundleModel: vm.missingBundleModelForRepair,
                          canRetry: switch (vm.uiError!.kind) {
                            UiErrorKind.engineStart =>
                              !vm.settings.useEmbedded ||
                                  vm.lastAttemptedModel != null ||
                                  vm.localModel != null ||
                                  vm.installedBaseModels.isNotEmpty,
                            UiErrorKind.download => true,
                            UiErrorKind.share ||
                            UiErrorKind.network => !vm.settings.useEmbedded,
                            UiErrorKind.generation =>
                              vm.canContinueLast || vm.canRegenerate,
                            UiErrorKind.storage || UiErrorKind.general => false,
                          },
                          onRetry: () => unawaited(vm.retryCurrentError()),
                          onRepairBundle: vm.missingBundleModelForRepair == null
                              ? null
                              : () {
                                  final repair = vm.missingBundleModelForRepair!;
                                  vm.dismissEngineError();
                                  unawaited(
                                    vm.downloadCatalogBundle(
                                      repair,
                                      companionsOnly: true,
                                    ),
                                  );
                                },
                          onChooseModel: _openModels,
                          onDismiss: vm.dismissEngineError,
                        )
                      : const SizedBox.shrink(),
                ),
                // Spacious transcript viewport + floating Apple scroll-to-bottom pill
                Expanded(
                  child: Stack(
                    children: [
                      vm.messages.isEmpty
                          ? _EmptyWelcome(
                              viewModel: vm,
                              onChooseModel: vm.canSend ? null : _openModels,
                              onOpenVoiceCall: _openVoiceCall,
                              onInstallBestModel: (best) =>
                                  unawaited(_downloadAndLoadBestModel(best)),
                              onLoadModel: (m) => unawaited(vm.loadModel(m)),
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
                                  expertMode: vm.settings.expertMode,
                                  prefillProgress: vm.prefillProgress,
                                  isSearchingWeb:
                                      index == vm.messages.length - 1 &&
                                      vm.isSearchingWeb,
                                  webSearchStatus:
                                      index == vm.messages.length - 1
                                      ? vm.webSearchStatus
                                      : null,
                                  isSpeaking:
                                      _speakingMessageId ==
                                      vm.messages[index].id,
                                  onToggleSpeak:
                                      vm.messages[index].role ==
                                              ChatRole.assistant &&
                                          !vm.messages[index].isStreaming &&
                                          !vm.messages[index].isError &&
                                          vm.messages[index].text.isNotEmpty
                                      ? () => unawaited(
                                          _toggleSpeakMessage(
                                            vm.messages[index],
                                          ),
                                        )
                                      : null,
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
                                  onOpenUrl: _openInAppUrl,
                                  onInspectAttachment: _openAttachmentPreview,
                                  onContinue:
                                      index == vm.messages.length - 1 &&
                                          vm.canContinueLast
                                      ? () =>
                                            unawaited(vm.continueLastResponse())
                                      : null,
                                  onRegenerate:
                                      index == vm.messages.length - 1 &&
                                          vm.canRegenerate
                                      ? () => unawaited(vm.regenerateLast())
                                      : null,
                                  onEditUser: vm.canEditUserMessageAt(index)
                                      ? () {
                                          final edited = vm
                                              .startEditingUserMessage(index);
                                          if (edited != null) {
                                            _promptCtrl.value =
                                                TextEditingValue(
                                                  text: edited,
                                                  selection:
                                                      TextSelection.collapsed(
                                                        offset: edited.length,
                                                      ),
                                                );
                                            _promptFocus.requestFocus();
                                            setState(() {});
                                          }
                                        }
                                      : null,
                                  isEditing: vm.editingMessageIndex == index,
                                ),
                              ),
                            ),
                      if (vm.messages.isNotEmpty)
                        PositionedDirectional(
                          end: 16,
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
                                  semanticLabel: context.tr(
                                    'Scroll to bottom',
                                    'Aller en bas',
                                  ),
                                  excludeSemantics: true,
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
                                  height: 74,
                                  child: ListView.separated(
                                    scrollDirection: Axis.horizontal,
                                    padding: const EdgeInsets.only(
                                      top: 6,
                                      right: 6,
                                    ),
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
                                        child: InputChip(
                                          visualDensity: VisualDensity.compact,
                                          avatar: const Icon(
                                            Icons.visibility_outlined,
                                            size: 15,
                                          ),
                                          label: Text(
                                            '${file.name} · ${formatCompactBytes(file.size)}',
                                            overflow: TextOverflow.ellipsis,
                                            style: const TextStyle(
                                              fontSize: 12,
                                            ),
                                          ),
                                          onPressed: () =>
                                              _openAttachmentPreview(file),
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
                      if (vm.isEditingMessage)
                        Padding(
                          padding: const EdgeInsets.only(bottom: 8),
                          child: Container(
                            key: const Key('editing_message_banner'),
                            padding: const EdgeInsets.symmetric(
                              horizontal: 12,
                              vertical: 6,
                            ),
                            decoration: BoxDecoration(
                              color: qc.surfaceElevated,
                              borderRadius: BorderRadius.circular(14),
                              border: Border.all(
                                color: Theme.of(
                                  context,
                                ).colorScheme.primary.withValues(alpha: 0.55),
                              ),
                            ),
                            child: Row(
                              children: [
                                Icon(
                                  Icons.edit_outlined,
                                  size: 15,
                                  color: Theme.of(context).colorScheme.primary,
                                ),
                                const SizedBox(width: 8),
                                Expanded(
                                  child: Text(
                                    context.tr(
                                      'Editing message',
                                      'Modification du message',
                                    ),
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    style: TextStyle(
                                      fontSize: 12.5,
                                      fontWeight: FontWeight.w600,
                                      color: Theme.of(
                                        context,
                                      ).colorScheme.onSurface,
                                    ),
                                  ),
                                ),
                                TextButton(
                                  key: const Key('cancel_edit_message_btn'),
                                  style: TextButton.styleFrom(
                                    visualDensity: VisualDensity.compact,
                                    padding: const EdgeInsets.symmetric(
                                      horizontal: 10,
                                      vertical: 2,
                                    ),
                                    minimumSize: const Size(0, 28),
                                  ),
                                  onPressed: () {
                                    HapticFeedback.selectionClick();
                                    vm.cancelEditingMessage();
                                    _promptCtrl.clear();
                                    setState(() {});
                                  },
                                  child: Text(
                                    context.tr('Cancel', 'Annuler'),
                                    style: const TextStyle(
                                      fontSize: 12.5,
                                      fontWeight: FontWeight.w600,
                                    ),
                                  ),
                                ),
                              ],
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
                                : vm.isEditingMessage
                                ? Theme.of(
                                    context,
                                  ).colorScheme.primary.withValues(alpha: 0.75)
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
                              focusNode: _promptFocus,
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
                              padding: const EdgeInsets.fromLTRB(6, 2, 6, 6),
                              child: Row(
                                children: [
                                  _ComposerCircleIcon(
                                    tooltip: context.tr('Attach', 'Joindre'),
                                    icon: Icons.add_rounded,
                                    onTap: _showAttachPicker,
                                  ),
                                  if (vm.effectiveVisionActive) ...[
                                    const SizedBox(width: 2),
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
                                  const SizedBox(width: 2),
                                  Expanded(
                                    child: SingleChildScrollView(
                                      scrollDirection: Axis.horizontal,
                                      child: Row(
                                        mainAxisSize: MainAxisSize.min,
                                        children: [
                                          _ComposerToggle(
                                            key: const Key(
                                              'composer_think_chip',
                                            ),
                                            label: s.think
                                                ? context.tr(
                                                    'Think : on',
                                                    'Penser : on',
                                                  )
                                                : context.tr(
                                                    'Think : off',
                                                    'Penser : off',
                                                  ),
                                            icon: Icons.auto_awesome_rounded,
                                            active: s.think,
                                            onTap: () {
                                              HapticFeedback.selectionClick();
                                              vm.updateSettings(
                                                s.copyWith(think: !s.think),
                                              );
                                            },
                                          ),
                                          if (vm.activeModelSupportsUncensored) ...[
                                            const SizedBox(width: 2),
                                            _SteerComposerToggle(
                                              key: const Key(
                                                'composer_steer_chip',
                                              ),
                                              available:
                                                  vm.steerStatus?.available ==
                                                  true,
                                              enabled:
                                                  vm.isActiveModelUncensored,
                                              bakedAbliterated:
                                                  vm.isActiveModelBakedAbliterated,
                                              toggling: vm.togglingSteer,
                                              downloading:
                                                  vm.isDownloadingSteer,
                                              missingCompanion:
                                                  vm.missingSteerCompanion,
                                              onTap: () {
                                                HapticFeedback.selectionClick();
                                                if (vm.isActiveModelBakedAbliterated) {
                                                  _showSnack(
                                                    context.tr(
                                                      'Uncensored model active natively.',
                                                      'Modèle non censuré actif nativement.',
                                                    ),
                                                  );
                                                  return;
                                                }
                                                if (vm.togglingSteer ||
                                                    vm.isDownloadingSteer) {
                                                  return;
                                                }
                                                final next =
                                                    !vm.isActiveModelUncensored;
                                                final target =
                                                    vm.localModel ??
                                                    vm.skippedAutoReloadModel;
                                                final msgOn = context.tr(
                                                  'Uncensored mode ON',
                                                  'Mode non censuré activé',
                                                );
                                                final msgOff = context.tr(
                                                  'Standard mode',
                                                  'Mode standard',
                                                );
                                                if (vm.settings.useEmbedded &&
                                                    target != null) {
                                                  if (next &&
                                                      vm.missingSteerCompanion !=
                                                          null) {
                                                    _showSnack(
                                                      context.tr(
                                                        'Enabling Uncensored mode…',
                                                        'Activation du mode non censuré…',
                                                      ),
                                                    );
                                                  }
                                                  unawaited(
                                                    vm
                                                        .setModelUncensored(
                                                          target,
                                                          next,
                                                        )
                                                        .then((ok) {
                                                          if (!mounted || !ok) {
                                                            return;
                                                          }
                                                          _showSnack(
                                                            vm.isActiveModelUncensored
                                                                ? msgOn
                                                                : msgOff,
                                                          );
                                                        }),
                                                  );
                                                  return;
                                                }
                                                unawaited(
                                                  vm
                                                      .setSteerEnabled(next)
                                                      .then((_) {
                                                        if (!mounted) return;
                                                        _showSnack(
                                                          vm.isActiveModelUncensored
                                                              ? msgOn
                                                              : msgOff,
                                                        );
                                                      }),
                                                );
                                              },
                                            ),
                                          ],
                                          const SizedBox(width: 2),
                                          _ComposerToggle(
                                            key: const Key('composer_web_chip'),
                                            label: 'Web',
                                            icon: Icons.public_rounded,
                                            active: s.webSearch,
                                            onTap: () {
                                              HapticFeedback.selectionClick();
                                              final nextWeb = !s.webSearch;
                                              vm.updateSettings(
                                                s.copyWith(
                                                  webSearch: nextWeb,
                                                  deepResearch: nextWeb
                                                      ? s.deepResearch
                                                      : false,
                                                ),
                                              );
                                            },
                                          ),
                                          const SizedBox(width: 2),
                                          _ComposerToggle(
                                            key: const Key(
                                              'composer_deep_research_chip',
                                            ),
                                            label: context.tr(
                                              'Deep Research',
                                              'Deep Research',
                                            ),
                                            icon: Icons.manage_search_rounded,
                                            active: s.deepResearch,
                                            onTap: () {
                                              HapticFeedback.selectionClick();
                                              final nextDeep = !s.deepResearch;
                                              vm.updateSettings(
                                                s.copyWith(
                                                  webSearch: nextDeep
                                                      ? true
                                                      : s.webSearch,
                                                  deepResearch: nextDeep,
                                                ),
                                              );
                                            },
                                          ),
                                          if (_kBrowserUseEnabled) ...[
                                            const SizedBox(width: 2),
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
                                          const SizedBox(width: 2),
                                          _VisionComposerToggle(
                                            key: const Key(
                                              'composer_vision_chip',
                                            ),
                                            status: vm.visionStatus,
                                            missingCompanion:
                                                vm.missingVisionCompanion,
                                            downloading: vm.isDownloadingVision,
                                            onTap: () {
                                              HapticFeedback.selectionClick();
                                              if (vm.visionStatus ==
                                                  VisionAvailability
                                                      .unavailable) {
                                                if (vm.missingVisionCompanion !=
                                                    null) {
                                                  _showAttachPicker();
                                                } else {
                                                  showTarkhToast(
                                                    context,
                                                    vm.isLocalQuantaCoreTextOnly
                                                        ? context.tr(
                                                            'This model is text-only: switch to Qwen4 or MiniCPM-o 5.5 + Vision in Models.',
                                                            'Ce modèle est texte seul : passez sur Qwen4 ou MiniCPM-o 5.5 + Vision dans Modèles.',
                                                          )
                                                        : context.tr(
                                                            'Vision unavailable: import or download a matching mmproj file in Models.',
                                                            'Vision indisponible : téléchargez ou importez un fichier mmproj compatible dans Modèles.',
                                                          ),
                                                    actionLabel: context.tr(
                                                      'Models',
                                                      'Modèles',
                                                    ),
                                                    onAction: _openModels,
                                                  );
                                                }
                                              } else {
                                                unawaited(vm.toggleVision());
                                              }
                                            },
                                          ),
                                        ],
                                      ),
                                    ),
                                  ),
                                  const SizedBox(width: 4),
                                  if (NativeEngine.isMobile) ...[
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
                                      child: Semantics(
                                        button: true,
                                        label: _dictating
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
                                          borderRadius: BorderRadius.circular(
                                            99,
                                          ),
                                          child: SizedBox(
                                            width: 36,
                                            height: 44,
                                            child: Center(
                                              child: Container(
                                                width: 34,
                                                height: 34,
                                                decoration: BoxDecoration(
                                                  shape: BoxShape.circle,
                                                  color: _dictating
                                                      ? qc.err.withValues(
                                                          alpha: 0.16,
                                                        )
                                                      : Colors.transparent,
                                                ),
                                                child: Icon(
                                                  _dictating
                                                      ? Icons
                                                            .stop_circle_outlined
                                                      : Icons.mic_none_rounded,
                                                  size: 19,
                                                  color: _dictating
                                                      ? qc.err
                                                      : qc.mutedText,
                                                ),
                                              ),
                                            ),
                                          ),
                                        ),
                                      ),
                                    ),
                                    const SizedBox(width: 2),
                                    Tooltip(
                                      message: context.tr(
                                        'Live voice call',
                                        'Appel vocal en direct',
                                      ),
                                      child: Semantics(
                                        button: true,
                                        label: context.tr(
                                          'Live voice call',
                                          'Appel vocal en direct',
                                        ),
                                        child: InkWell(
                                          key: const Key(
                                            'composer_voice_call_button',
                                          ),
                                          onTap: _openVoiceCall,
                                          borderRadius: BorderRadius.circular(
                                            99,
                                          ),
                                          child: SizedBox(
                                            width: 36,
                                            height: 44,
                                            child: Center(
                                              child: Container(
                                                width: 34,
                                                height: 34,
                                                decoration: BoxDecoration(
                                                  shape: BoxShape.circle,
                                                  color: qc.surfaceMuted
                                                      .withValues(alpha: 0.72),
                                                  border: Border.all(
                                                    color: qc.border,
                                                  ),
                                                ),
                                                child: Icon(
                                                  Icons.graphic_eq_rounded,
                                                  size: 18,
                                                  color: Theme.of(
                                                    context,
                                                  ).colorScheme.onSurface,
                                                ),
                                              ),
                                            ),
                                          ),
                                        ),
                                      ),
                                    ),
                                    const SizedBox(width: 3),
                                  ],
                                  if (vm.isGenerating)
                                    Tooltip(
                                      message: context.tr('Stop', 'Arrêter'),
                                      child: Semantics(
                                        button: true,
                                        label: context.tr('Stop', 'Arrêter'),
                                        child: InkWell(
                                          onTap: vm.stopGeneration,
                                          borderRadius: BorderRadius.circular(
                                            99,
                                          ),
                                          child: SizedBox(
                                            width: 38,
                                            height: 44,
                                            child: Center(
                                              child: Container(
                                                width: 36,
                                                height: 36,
                                                decoration: BoxDecoration(
                                                  shape: BoxShape.circle,
                                                  color: qc.err.withValues(
                                                    alpha: 0.16,
                                                  ),
                                                  border: Border.all(
                                                    color: qc.err,
                                                  ),
                                                ),
                                                child: Icon(
                                                  Icons.stop_rounded,
                                                  size: 18,
                                                  color: qc.err,
                                                ),
                                              ),
                                            ),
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
                      if (vm.messages.isNotEmpty || isConnected)
                        Padding(
                          padding: const EdgeInsets.only(top: 6),
                          child: _ContextUsageBar(
                            key: const Key('chat_context_usage_bar'),
                            usedTokens: vm.estimatedUsedContextTokens,
                            maxTokens: vm.effectiveContextSize,
                            ratio: vm.contextUsageRatio,
                            nearLimit: vm.isContextNearLimit,
                            canCompact: vm.canCompactConversation,
                            isCompacting: vm.isCompacting,
                            onCompact: () => unawaited(vm.compactConversation()),
                            deviceTempC: vm.memory?.batteryTempC ?? vm.memory?.cpuDieTempC,
                            thermalStatus: vm.memory?.thermalStatus ?? 0,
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
                if (vm.isOledServerLocked)
                  OledServerLockOverlay(
                    viewModel: vm,
                    onRequestStopServer: () => unawaited(
                      _promptStopServer(allowKeepInBackground: false),
                    ),
                  ),
              ],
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
    final emerald = qc.okBright;
    final active = role != TarkhDeviceRole.local;
    final label = switch (role) {
      TarkhDeviceRole.local =>
        hasSavedPeers ? context.tr('SWAP', 'SWAP') : context.tr('LOCAL', 'LOCAL'),
      TarkhDeviceRole.host =>
        clients > 0 ? '${context.tr('HOST', 'HÔTE')}·$clients' : context.tr('HOST', 'HÔTE'),
      TarkhDeviceRole.client => context.tr('CLIENT', 'CLIENT'),
    };
    final icon = switch (role) {
      TarkhDeviceRole.local => Icons.usb_rounded,
      TarkhDeviceRole.host => Icons.cast_connected_rounded,
      TarkhDeviceRole.client => Icons.tablet_mac_rounded,
    };

    final wide = MediaQuery.sizeOf(context).width >= 480;
    return Tooltip(
      message: context.tr(
        'Connect PC (USB-C)',
        'Connecter un PC (USB-C)',
      ),
      child: Semantics(
        button: true,
        label: context.tr(
          'Connect PC (USB-C) ($label)',
          'Connecter un PC (USB-C) ($label)',
        ),
        child: InkWell(
          onTap: onTap,
          borderRadius: BorderRadius.circular(99),
          child: SizedBox(
            height: 44,
            child: Center(
              child: Container(
                padding: EdgeInsets.symmetric(
                  horizontal: wide ? 9 : 8,
                  vertical: 5,
                ),
                decoration: ShapeDecoration(
                  color: active
                      ? emerald.withValues(alpha: isDark ? 0.16 : 0.13)
                      : qc.surfaceMuted,
                  shape: StadiumBorder(
                    side: BorderSide(
                      color: active ? emerald.withValues(alpha: 0.48) : qc.border,
                    ),
                  ),
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Icon(
                      icon,
                      size: 14,
                      color: active
                          ? emerald
                          : scheme.onSurface.withValues(alpha: 0.78),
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
                          fontSize: 12,
                          fontWeight: FontWeight.w700,
                          letterSpacing: 0.2,
                          color: active
                              ? emerald
                              : scheme.onSurface.withValues(alpha: 0.85),
                        ),
                      ),
                    ],
                  ],
                ),
              ),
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
    final emerald = qc.okBright;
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
                      : bridge.wifiEnabled
                      ? context.tr(
                          'Wi-Fi / LAN ${bridge.wifiHost ?? bridge.lanIp ?? '0.0.0.0'}:${bridge.effectiveLanPort} (${bridge.wifiClients} live)',
                          'Wi-Fi / LAN ${bridge.wifiHost ?? bridge.lanIp ?? '0.0.0.0'}:${bridge.effectiveLanPort} (${bridge.wifiClients} actif(s))',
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
              onPressed: () async {
                final confirmed = await confirmStopServerDialog(
                  context,
                  viewModel,
                );
                if (confirmed) {
                  await viewModel.unloadModel();
                }
              },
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
        semanticLabel: tooltip,
        onTap: onTap,
        child: SizedBox(
          width: 34,
          height: 44,
          child: Center(
            child: Container(
              width: 30,
              height: 30,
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
                size: 17.5,
                color: Theme.of(context).colorScheme.onSurface,
              ),
            ),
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
              semanticLabel: context.tr('Preview photo', 'Aperçu photo'),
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
                            fontSize: 12,
                            fontWeight: FontWeight.w600,
                            color: Colors.white,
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
              semanticLabel: context.tr(
                'Remove attachment',
                'Retirer la pièce jointe',
              ),
              excludeSemantics: true,
              onTap: onRemove,
              child: Container(
                width: 20,
                height: 20,
                decoration: BoxDecoration(
                  color: Theme.of(context).colorScheme.primary,
                  shape: BoxShape.circle,
                  border: Border.all(
                    color: Theme.of(context).colorScheme.onPrimary.withValues(
                      alpha: 0.85,
                    ),
                    width: 1.2,
                  ),
                ),
                child: Icon(
                  Icons.close_rounded,
                  size: 12,
                  color: Theme.of(context).colorScheme.onPrimary,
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
  });

  final IconData icon;
  final String title;
  final String subtitle;
  final bool enabled;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final scheme = Theme.of(context).colorScheme;
    return QuantaPressScale(
      haptic: true,
      semanticLabel: '$title. $subtitle',
      onTap: enabled ? onTap : null,
      child: Opacity(
        opacity: enabled ? 1.0 : 0.48,
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
          decoration: BoxDecoration(
            color: qc.surfaceElevated,
            borderRadius: BorderRadius.circular(16),
            border: Border.all(color: qc.border),
          ),
          child: Row(
            children: [
              Container(
                width: 38,
                height: 38,
                decoration: BoxDecoration(
                  color: qc.surfaceMuted,
                  borderRadius: BorderRadius.circular(11),
                ),
                child: Icon(
                  icon,
                  size: 20,
                  color: scheme.onSurface,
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
                Directionality.of(context) == TextDirection.rtl
                    ? Icons.chevron_left_rounded
                    : Icons.chevron_right_rounded,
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

class _SteerComposerToggle extends StatelessWidget {
  const _SteerComposerToggle({
    super.key,
    required this.available,
    required this.enabled,
    required this.bakedAbliterated,
    required this.toggling,
    required this.downloading,
    required this.onTap,
    this.missingCompanion,
  });

  final bool available;
  final bool enabled;
  final bool bakedAbliterated;
  final bool toggling;
  final bool downloading;
  final BundleCompanionFile? missingCompanion;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final scheme = Theme.of(context).colorScheme;
    final isActive = bakedAbliterated || enabled;
    final icon = (toggling || downloading)
        ? Icons.downloading_rounded
        : isActive
        ? Icons.lock_open_rounded
        : Icons.lock_outline_rounded;
    final accent = isActive
        ? qc.ok
        : downloading
        ? scheme.primary
        : qc.mutedText;
    final tooltip = bakedAbliterated
        ? context.tr(
            'Uncensored model active natively',
            'Modèle non censuré actif nativement',
          )
        : downloading
        ? context.tr(
            'Enabling Uncensored mode…',
            'Activation du mode non censuré…',
          )
        : isActive
        ? context.tr(
            'Uncensored ON: tap to return to standard mode',
            'Non censuré ON : appuyer pour revenir au mode standard',
          )
        : context.tr(
            'Standard mode: tap to enable Uncensored mode',
            'Mode standard : appuyer pour activer le mode non censuré',
          );

    return Tooltip(
      message: tooltip,
      child: QuantaPressScale(
        semanticLabel: tooltip,
        semanticSelected: isActive,
        semanticToggled: isActive,
        onTap: onTap,
        child: SizedBox(
          width: 30,
          height: 44,
          child: Center(
            child: AnimatedContainer(
              duration: QuantaMotion.micro,
              curve: QuantaMotion.snappy,
              width: 28,
              height: 28,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: isActive
                    ? qc.ok.withValues(alpha: 0.16)
                    : Colors.transparent,
                border: Border.all(
                  color: isActive
                      ? qc.ok.withValues(alpha: 0.72)
                      : qc.border,
                ),
              ),
              child: Icon(icon, size: 15, color: accent),
            ),
          ),
        ),
      ),
    );
  }
}

class _VisionComposerToggle extends StatelessWidget {
  const _VisionComposerToggle({
    super.key,
    required this.status,
    required this.onTap,
    this.missingCompanion,
    this.downloading = false,
  });

  final VisionAvailability status;
  final VoidCallback onTap;
  final BundleCompanionFile? missingCompanion;
  final bool downloading;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final scheme = Theme.of(context).colorScheme;
    final isActive = status == VisionAvailability.active;
    final isInstallable =
        status == VisionAvailability.unavailable && missingCompanion != null;
    final isUnavailable =
        status == VisionAvailability.unavailable && !isInstallable;
    final icon = downloading
        ? Icons.downloading_rounded
        : isInstallable
        ? Icons.download_for_offline_outlined
        : switch (status) {
            VisionAvailability.active => Icons.visibility_rounded,
            VisionAvailability.availableOff => Icons.visibility_off_rounded,
            VisionAvailability.unavailable => Icons.hide_image_outlined,
          };
    final accent = isActive
        ? qc.ok
        : (downloading || isInstallable)
        ? scheme.primary
        : isUnavailable
        ? qc.mutedText.withValues(alpha: 0.48)
        : qc.mutedText;
    final tooltip = downloading
        ? context.tr(
            'Downloading Vision module…',
            'Téléchargement du module Vision…',
          )
        : isInstallable
        ? context.tr(
            'Tap to download Vision module (mmproj)',
            'Appuyer pour télécharger le module Vision (mmproj)',
          )
        : switch (status) {
            VisionAvailability.active => context.tr(
              'Vision active · tap to turn off',
              'Vision active · appuyer pour désactiver',
            ),
            VisionAvailability.availableOff => context.tr(
              'Vision paused · tap to enable',
              'Vision en pause · appuyer pour activer',
            ),
            VisionAvailability.unavailable => context.tr(
              'Vision unavailable (no mmproj projector)',
              'Vision indisponible (aucun projecteur mmproj)',
            ),
          };
    return Tooltip(
      message: tooltip,
      child: QuantaPressScale(
        semanticLabel: tooltip,
        semanticSelected: isActive,
        semanticToggled: isActive,
        onTap: onTap,
        child: SizedBox(
          width: 30,
          height: 44,
          child: Center(
            child: AnimatedContainer(
              duration: QuantaMotion.micro,
              curve: QuantaMotion.snappy,
              width: 28,
              height: 28,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: isActive
                    ? qc.ok.withValues(alpha: 0.16)
                    : isInstallable
                    ? scheme.primary.withValues(alpha: 0.10)
                    : Colors.transparent,
                border: Border.all(
                  color: isActive
                      ? qc.ok.withValues(alpha: 0.72)
                      : isInstallable
                      ? scheme.primary.withValues(alpha: 0.50)
                      : isUnavailable
                      ? qc.border.withValues(alpha: 0.55)
                      : qc.border,
                ),
              ),
              child: Icon(icon, size: 15, color: accent),
            ),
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
    return Tooltip(
      message: label,
      child: QuantaPressScale(
        semanticLabel: label,
        semanticSelected: active,
        semanticToggled: active,
        onTap: onTap,
        child: SizedBox(
          width: 30,
          height: 44,
          child: Center(
            child: AnimatedContainer(
              duration: QuantaMotion.micro,
              curve: QuantaMotion.snappy,
              width: 28,
              height: 28,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: active
                    ? primary.withValues(alpha: 0.16)
                    : Colors.transparent,
                border: Border.all(
                  color: active ? primary.withValues(alpha: 0.72) : qc.border,
                ),
              ),
              child: Icon(
                icon,
                size: 15,
                color: active ? primary : qc.mutedText,
              ),
            ),
          ),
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
      child: QuantaPressScale(
        scale: 0.92,
        semanticLabel: tooltip,
        onTap: enabled ? onTap : null,
        child: SizedBox(
          width: 38,
          height: 44,
          child: Center(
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
                size: 19,
                color: enabled
                    ? scheme.onPrimary
                    : qc.mutedText.withValues(alpha: 0.55),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _EmptyWelcome extends StatelessWidget {
  const _EmptyWelcome({
    required this.viewModel,
    required this.onSelectPrompt,
    required this.onInstallBestModel,
    required this.onLoadModel,
    this.onChooseModel,
    this.onOpenVoiceCall,
  });

  final ChatViewModel viewModel;
  final ValueChanged<String> onSelectPrompt;
  final ValueChanged<CatalogModel> onInstallBestModel;
  final ValueChanged<LocalModel> onLoadModel;
  final VoidCallback? onChooseModel;
  final VoidCallback? onOpenVoiceCall;

  List<({IconData icon, String title, String sub, String prompt})> _starters(
    BuildContext context,
  ) => [
    (
      icon: Icons.edit_note_rounded,
      title: context.tr('Draft a clear email', 'Rédiger un e-mail clair'),
      sub: context.tr(
        'Concise, polite & structured',
        'Concis, poli et structuré',
      ),
      prompt: context.tr(
        'Help me write a short, polite email rescheduling a meeting to next Thursday afternoon.',
        'Aide-moi à rédiger un e-mail court et poli pour décaler une réunion à jeudi prochain après-midi.',
      ),
    ),
    (
      icon: Icons.auto_stories_outlined,
      title: context.tr(
        'Explain a topic simply',
        'Expliquer un sujet simplement',
      ),
      sub: context.tr(
        'Plain words & five key points',
        'Mots simples en 5 points clés',
      ),
      prompt: context.tr(
        'Explain how vaccines train the immune system in five short, easy-to-follow points.',
        'Explique en 5 points simples et clairs comment un vaccin entraîne le système immunitaire.',
      ),
    ),
    (
      icon: Icons.lightbulb_outline_rounded,
      title: context.tr('Plan a weekend trip', 'Organiser un week-end'),
      sub: context.tr(
        'Ideas, timing & walking routes',
        'Idées, étapes et itinéraires',
      ),
      prompt: context.tr(
        'Plan a relaxed two-day weekend itinerary in Lisbon with great local food spots and scenic walks.',
        'Propose un itinéraire détendu de deux jours à Lisbonne avec de bonnes adresses locales et de belles balades à pied.',
      ),
    ),
  ];

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final scheme = Theme.of(context).colorScheme;
    final primary = scheme.primary;
    final isDark = Theme.of(context).brightness == Brightness.dark;
    final lang = context.appLanguage;
    final starters = _starters(context);
    final vm = viewModel;
    final installed = vm.modelsSortedByLastUsed;
    final showInstallBestCard =
        onChooseModel != null &&
        vm.settings.useEmbedded &&
        vm.nativeAvailable &&
        installed.isEmpty;
    final showQuickLoadInstalled =
        onChooseModel != null &&
        vm.settings.useEmbedded &&
        vm.nativeAvailable &&
        installed.isNotEmpty;
    final totalRamBytes = vm.memory?.total ?? 0;
    final nominalRamGb = totalRamBytes > 0
        ? RamTier.nominalDeviceRamGb(totalRamBytes)
        : 12.0;
    final ramTier = totalRamBytes > 0
        ? RamTier.fromTotalBytes(totalRamBytes)
        : null;
    final bestBundle = ModelCatalog.bestTarkhV2ForRam(nominalRamGb);
    final dlProgress = vm.bundleDownloadProgress;
    final isDownloadingBest =
        dlProgress != null &&
        dlProgress.active &&
        dlProgress.modelId == bestBundle.id;
    final storage = vm.storageStats;
    final lowStorage = !vm.hasEnoughSpaceForCatalogBundle(bestBundle);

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
                            fontSize: 12,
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
                          : showQuickLoadInstalled
                          ? context.tr(
                              'Load an installed model to start chatting offline.',
                              'Chargez un modèle installé pour discuter hors-ligne.',
                            )
                          : context.tr(
                              'Install a private on-device AI model · runs 100% offline.',
                              'Installez un modèle IA privé sur votre appareil · 100 % hors-ligne.',
                            ),
                      textAlign: TextAlign.center,
                      style: TextStyle(fontSize: 13.5, color: qc.mutedText),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 22),
              if (showInstallBestCard)
                QuantaEntrance(
                  delay: const Duration(milliseconds: 135),
                  child: ModelTierCardShell(
                    key: const Key('empty_install_best_card'),
                    tier: ModelTier.tarkhNative,
                    isHighlighted: true,
                    highlightColor: qc.ok.withValues(alpha: 0.55),
                    borderRadius: 18,
                    child: Padding(
                      padding: const EdgeInsets.all(14),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          Wrap(
                            spacing: 6,
                            runSpacing: 4,
                            crossAxisAlignment: WrapCrossAlignment.center,
                            children: [
                              Container(
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 7,
                                  vertical: 2.5,
                                ),
                                decoration: BoxDecoration(
                                  color: qc.ok.withValues(
                                    alpha: isDark ? 0.18 : 0.12,
                                  ),
                                  borderRadius: BorderRadius.circular(6),
                                ),
                                child: Text(
                                  ramTier != null
                                      ? context.tr(
                                          'Recommended for ${ramTier.labelEn}',
                                          'Recommandé pour ${ramTier.labelFr}',
                                        )
                                      : context.tr(
                                          'Recommended for your phone',
                                          'Recommandé pour votre téléphone',
                                        ),
                                  style: TextStyle(
                                    fontSize: 12,
                                    fontWeight: FontWeight.w700,
                                    color: qc.ok,
                                  ),
                                ),
                              ),
                              ...buildModelTierBadgePills(
                                context,
                                tier: bestBundle.tier,
                                formatExtension: bestBundle.formatExtension,
                                drafterLabel: bestBundle.drafterBadgeLabel,
                              ),
                            ],
                          ),
                          const SizedBox(height: 10),
                          Text(
                            bestBundle.name,
                            style: const TextStyle(
                              fontSize: 16,
                              fontWeight: FontWeight.w700,
                              letterSpacing: -0.25,
                            ),
                          ),
                          const SizedBox(height: 3),
                          Text(
                            bestBundle.summary(lang),
                            maxLines: 2,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                              fontSize: 12.5,
                              color: qc.mutedText,
                              height: 1.35,
                            ),
                          ),
                          if (storage != null && storage.availableBytes > 0) ...[
                            const SizedBox(height: 8),
                            Row(
                              key: const Key('empty_storage_gauge'),
                              children: [
                                Icon(
                                  Icons.storage_rounded,
                                  size: 14,
                                  color: lowStorage ? qc.warn : qc.mutedText,
                                ),
                                const SizedBox(width: 5),
                                Expanded(
                                  child: Text(
                                    formatStorageFreeGb(
                                      storage.availableBytes,
                                      lang,
                                    ),
                                    style: TextStyle(
                                      fontFamily: 'monospace',
                                      fontSize: 12,
                                      fontWeight: FontWeight.w600,
                                      color: lowStorage
                                          ? qc.warn
                                          : qc.mutedText,
                                    ),
                                  ),
                                ),
                                Text(
                                  bestBundle.totalBundleSizeLabelFor(lang),
                                  style: TextStyle(
                                    fontFamily: 'monospace',
                                    fontSize: 12,
                                    fontWeight: FontWeight.w700,
                                    color: scheme.onSurface,
                                  ),
                                ),
                              ],
                            ),
                          ],
                          const SizedBox(height: 12),
                          if (isDownloadingBest) ...[
                            _InlineDownloadProgressBox(
                              progress: dlProgress,
                              onCancel: vm.cancelBundleDownload,
                            ),
                          ] else ...[
                            FilledButton.icon(
                              key: const Key('empty_install_best_btn'),
                              style: FilledButton.styleFrom(
                                minimumSize: const Size.fromHeight(46),
                                shape: RoundedRectangleBorder(
                                  borderRadius: BorderRadius.circular(12),
                                ),
                              ),
                              onPressed:
                                  (vm.isDownloadingBundle || lowStorage)
                                      ? null
                                      : () => onInstallBestModel(bestBundle),
                              icon: Icon(
                                lowStorage
                                    ? Icons.sd_storage_outlined
                                    : Icons.download_rounded,
                                size: 19,
                              ),
                              label: Text(
                                lowStorage
                                    ? context.tr(
                                        'Not enough storage',
                                        'Espace insuffisant',
                                      )
                                    : context.tr(
                                        'Install best model · ${bestBundle.totalBundleSizeLabelFor(lang)}',
                                        'Installer le meilleur modèle · ${bestBundle.totalBundleSizeLabelFor(lang)}',
                                      ),
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                              ),
                            ),
                            const SizedBox(height: 8),
                            OutlinedButton(
                              style: OutlinedButton.styleFrom(
                                minimumSize: const Size.fromHeight(44),
                                shape: RoundedRectangleBorder(
                                  borderRadius: BorderRadius.circular(12),
                                ),
                              ),
                              onPressed: onChooseModel,
                              child: Text(
                                context.tr(
                                  'Browse all models',
                                  'Parcourir tous les modèles',
                                ),
                              ),
                            ),
                          ],
                        ],
                      ),
                    ),
                  ),
                )
              else if (showQuickLoadInstalled)
                QuantaEntrance(
                  delay: const Duration(milliseconds: 135),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      FilledButton.icon(
                        key: const Key('empty_load_recent_btn'),
                        style: FilledButton.styleFrom(
                          minimumSize: const Size.fromHeight(46),
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(14),
                          ),
                        ),
                        onPressed: vm.isLoading
                            ? null
                            : () => onLoadModel(installed.first),
                        icon: const Icon(Icons.play_arrow_rounded, size: 20),
                        label: Text(
                          context.tr(
                            'Load ${installed.first.displayName}',
                            'Charger ${installed.first.displayName}',
                          ),
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                      const SizedBox(height: 8),
                      OutlinedButton.icon(
                        style: OutlinedButton.styleFrom(
                          minimumSize: const Size.fromHeight(44),
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(14),
                          ),
                        ),
                        onPressed: onChooseModel,
                        icon: const Icon(Icons.memory_rounded, size: 18),
                        label: Text(
                          context.tr('Choose a model', 'Choisir un modèle'),
                        ),
                      ),
                    ],
                  ),
                )
              else if (onChooseModel != null)
                QuantaEntrance(
                  delay: const Duration(milliseconds: 140),
                  child: FilledButton.icon(
                    style: FilledButton.styleFrom(
                      minimumSize: const Size(180, 46),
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
              if (onChooseModel == null && onOpenVoiceCall != null) ...[
                QuantaEntrance(
                  delay: const Duration(milliseconds: 115),
                  offsetY: 10,
                  child: QuantaPressScale(
                    key: const Key('welcome_voice_call_chip'),
                    haptic: true,
                    semanticLabel: context.tr(
                      'Start Tarkh Voice live 3D call',
                      'Démarrer un appel vocal 3D Tarkh Voice',
                    ),
                    onTap: onOpenVoiceCall!,
                    child: Container(
                      width: double.infinity,
                      padding: const EdgeInsets.symmetric(
                        horizontal: 14,
                        vertical: 12,
                      ),
                      decoration: BoxDecoration(
                        color: qc.surfaceElevated,
                        borderRadius: BorderRadius.circular(16),
                        border: Border.all(
                          color: primary.withValues(alpha: isDark ? 0.42 : 0.28),
                        ),
                      ),
                      child: Row(
                        children: [
                          Container(
                            width: 34,
                            height: 34,
                            decoration: BoxDecoration(
                              color: primary.withValues(alpha: 0.14),
                              borderRadius: BorderRadius.circular(10),
                            ),
                            child: Icon(
                              Icons.graphic_eq_rounded,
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
                                  context.tr(
                                    'Tarkh Voice · Live 3D',
                                    'Tarkh Voice · Direct 3D',
                                  ),
                                  style: const TextStyle(
                                    fontSize: 13.5,
                                    fontWeight: FontWeight.w700,
                                    letterSpacing: -0.15,
                                  ),
                                ),
                                const SizedBox(height: 1),
                                Text(
                                  context.tr(
                                    'Hands-free voice & Vision · Saved in chat',
                                    'Voix mains libres & Vision · Sauvegardé dans le chat',
                                  ),
                                  maxLines: 1,
                                  overflow: TextOverflow.ellipsis,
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
                            color: primary.withValues(alpha: 0.78),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
                const SizedBox(height: 8),
              ],
              if (onChooseModel == null)
                for (var i = 0; i < starters.length; i++) ...[
                  if (i > 0) const SizedBox(height: 8),
                  QuantaEntrance(
                    delay: Duration(milliseconds: 130 + i * 45),
                    offsetY: 10,
                    child: QuantaPressScale(
                      haptic: true,
                      semanticLabel: starters[i].title,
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
    this.expertMode = false,
    this.prefillProgress,
    this.isSearchingWeb = false,
    this.webSearchStatus,
    this.isSpeaking = false,
    this.onToggleSpeak,
    this.onContinue,
    this.onRegenerate,
    this.onEditUser,
    this.isEditing = false,
    this.onExport,
    this.onExportCode,
    this.onOpenUrl,
    this.onInspectAttachment,
  });

  final ChatMessage message;
  final bool expertMode;
  final ({int processed, int total})? prefillProgress;
  final bool isSearchingWeb;
  final String? webSearchStatus;
  final bool isSpeaking;
  final VoidCallback? onToggleSpeak;
  final VoidCallback? onContinue;
  final VoidCallback? onRegenerate;
  final VoidCallback? onEditUser;
  final bool isEditing;
  final VoidCallback? onExport;
  final void Function(String language, String code)? onExportCode;
  final void Function(String url, {String? title})? onOpenUrl;
  final void Function(QuantaAttachment attachment)? onInspectAttachment;

  /// Concise chat speed summary visible in default mode: keeps live decode
  /// speed (`tok/s`) and total duration (`s`) while leaving verbose TTFT/prefill
  /// telemetry to Expert mode.
  static String? _compactSpeedLabel(String rawStats) {
    final parts = rawStats.split('·').map((p) => p.trim()).toList();
    String? tps;
    String? dur;
    for (final p in parts) {
      if (tps == null &&
          RegExp(r'^[0-9]+(?:\.[0-9]+)?\s*(?:tok/s|t/s)$', caseSensitive: false)
              .hasMatch(p)) {
        tps = p;
      } else if (RegExp(r'^[0-9]+(?:\.[0-9]+)?\s*s$').hasMatch(p)) {
        dur = p;
      }
    }
    if (tps != null && dur != null) return '$tps · $dur';
    if (tps != null) return tps;
    if (dur != null) return dur;
    return rawStats.trim().isNotEmpty ? rawStats.trim() : null;
  }

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final primary = Theme.of(context).colorScheme.primary;
    final isUser = message.role == ChatRole.user;

    if (message.isCompacted) {
      final cleanBody = message.text
          .replaceFirst(
            RegExp(r'^\[(?:Mémoire compactée|Compacted Context)\]\s*'),
            '',
          )
          .trim();
      return Padding(
        padding: const EdgeInsets.symmetric(vertical: 2),
        child: Material(
          key: const Key('compacted_context_card'),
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
            childrenPadding: const EdgeInsets.fromLTRB(12, 0, 12, 12),
            leading: Icon(Icons.compress_rounded, size: 17, color: qc.mutedText),
            title: Text(
              context.tr(
                'Compacted Context',
                'Mémoire compactée',
              ),
              style: TextStyle(
                fontSize: 12.5,
                fontWeight: FontWeight.w600,
                color: Theme.of(context).colorScheme.onSurface,
              ),
            ),
            children: [
              Align(
                alignment: AlignmentDirectional.centerStart,
                child: SelectableText(
                  cleanBody.isNotEmpty ? cleanBody : message.text,
                  style: TextStyle(
                    fontSize: 12.5,
                    height: 1.45,
                    color: qc.mutedText,
                  ),
                ),
              ),
            ],
          ),
        ),
      );
    }

    if (isUser) {
      final maxBubbleWidth =
          (MediaQuery.sizeOf(context).width * 0.82).clamp(240.0, 460.0);
      return QuantaEntrance(
        duration: QuantaMotion.fast,
        offsetY: 8,
        child: Align(
          alignment: AlignmentDirectional.centerEnd,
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
                  borderRadius: const BorderRadiusDirectional.only(
                    topStart: Radius.circular(22),
                    topEnd: Radius.circular(22),
                    bottomStart: Radius.circular(22),
                    bottomEnd: Radius.circular(6),
                  ),
                  border: Border.all(
                    color: isEditing ? primary : qc.userBubbleBorder,
                    width: isEditing ? 1.5 : 0.9,
                  ),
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
                              InkWell(
                                borderRadius: BorderRadius.circular(9),
                                onTap: onInspectAttachment == null
                                    ? null
                                    : () => onInspectAttachment!(
                                        message.attachments[i],
                                      ),
                                child: Container(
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
                                            fontSize: 12,
                                            color: qc.userBubbleText,
                                          ),
                                        ),
                                      ),
                                      if (onInspectAttachment != null) ...[
                                        const SizedBox(width: 4),
                                        Icon(
                                          Icons.visibility_outlined,
                                          size: 12.5,
                                          color: qc.userBubbleText.withValues(
                                            alpha: 0.72,
                                          ),
                                        ),
                                      ],
                                    ],
                                  ),
                                ),
                              ),
                        ],
                      ),
                      const SizedBox(height: 8),
                    ],
                    SelectableText(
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
              if (message.text.trim().isNotEmpty || onEditUser != null)
                Padding(
                  padding: const EdgeInsets.only(top: 5, right: 2),
                  child: Wrap(
                    spacing: 10,
                    runSpacing: 4,
                    alignment: WrapAlignment.end,
                    crossAxisAlignment: WrapCrossAlignment.center,
                    children: [
                      if (message.text.trim().isNotEmpty)
                        _CopyMessageAction(
                          key: Key('copy_user_msg_${message.id}'),
                          text: message.text,
                        ),
                      if (onEditUser != null)
                        _MessageAction(
                          key: Key('edit_user_msg_${message.id}'),
                          icon: Icons.edit_outlined,
                          label: isEditing
                              ? context.tr('Editing…', 'Modification…')
                              : context.tr('Edit', 'Modifier'),
                          accent: isEditing,
                          onTap: onEditUser!,
                        ),
                    ],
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
                leading: Icon(
                  message.webSources.length > 8
                      ? Icons.manage_search_rounded
                      : Icons.public_rounded,
                  size: 17,
                  color: primary,
                ),
                title: Text(
                  message.webSources.length > 8
                      ? context.tr(
                          'Deep Research · ${message.webSources.length} sources',
                          'Deep Research · ${message.webSources.length} sources',
                        )
                      : context.tr(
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
                        final src = message.webSources[i];
                        HapticFeedback.selectionClick();
                        if (onOpenUrl != null) {
                          onOpenUrl!(src.url, title: src.title);
                        } else {
                          Clipboard.setData(ClipboardData(text: src.url));
                          showTarkhToast(
                            context,
                            context.tr(
                              'Source URL copied',
                              'URL de la source copiée',
                            ),
                          );
                        }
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
                                  fontSize: 12,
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
                                    [
                                      message.webSources[i].domain,
                                      if (message.webSources[i].source != null &&
                                          message.webSources[i].source!.isNotEmpty)
                                        message.webSources[i].source!,
                                      if (message.webSources[i].hasFullText)
                                        context.tr('Full page', 'Page lue'),
                                    ].join(' · '),
                                    style: TextStyle(
                                      fontSize: 12,
                                      color: primary,
                                    ),
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                  ),
                                  if (message.webSources[i].snippet.isNotEmpty)
                                    Text(
                                      message.webSources[i].snippet,
                                      style: TextStyle(
                                        fontSize: 12,
                                        color: qc.mutedText,
                                      ),
                                      maxLines: 2,
                                      overflow: TextOverflow.ellipsis,
                                    ),
                                ],
                              ),
                            ),
                            const SizedBox(width: 4),
                            IconButton(
                              tooltip: context.tr('Copy link', 'Copier le lien'),
                              visualDensity: VisualDensity.compact,
                              padding: const EdgeInsets.all(4),
                              constraints: const BoxConstraints(
                                minWidth: 30,
                                minHeight: 30,
                              ),
                              icon: Icon(
                                Icons.copy_rounded,
                                size: 15,
                                color: qc.mutedText,
                              ),
                              onPressed: () {
                                Clipboard.setData(
                                  ClipboardData(text: message.webSources[i].url),
                                );
                                HapticFeedback.lightImpact();
                                showTarkhToast(
                                  context,
                                  context.tr(
                                    'Source URL copied',
                                    'URL de la source copiée',
                                  ),
                                );
                              },
                            ),
                            Padding(
                              padding: const EdgeInsets.only(top: 6),
                              child: Icon(
                                Icons.open_in_new_rounded,
                                size: 15,
                                color: primary,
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
                              ? (webSearchStatus != null &&
                                        webSearchStatus!.isNotEmpty
                                    ? webSearchStatus!
                                    : context.tr(
                                        'Searching the web…',
                                        'Recherche sur le web…',
                                      ))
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
        else if (message.text.isNotEmpty) ...[
          QuantaMarkdownView(
            text: message.webSources.isNotEmpty
                ? stripTrailingWebSourcesBlock(message.text)
                : message.text,
            isStreaming: message.isStreaming,
            onExportCode: onExportCode,
            onOpenUrl: onOpenUrl,
            citationSources: message.webSources.isEmpty
                ? const {}
                : {
                    for (var i = 0; i < message.webSources.length; i++)
                      i + 1: (
                        title: message.webSources[i].title,
                        domain: message.webSources[i].domain,
                        url: message.webSources[i].url,
                      ),
                  },
          ),
          if (message.webSources.isNotEmpty) ...[
            const SizedBox(height: 10),
            Text(
              context.tr('Sources', 'Sources'),
              style: TextStyle(
                fontSize: 11.5,
                fontWeight: FontWeight.w700,
                letterSpacing: 0.2,
                color: qc.mutedText,
              ),
            ),
            const SizedBox(height: 6),
            SingleChildScrollView(
              scrollDirection: Axis.horizontal,
              child: Row(
                children: [
                  for (var i = 0; i < message.webSources.length; i++) ...[
                    if (i > 0) const SizedBox(width: 6),
                    Material(
                      color: qc.surfaceElevated,
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(99),
                        side: BorderSide(color: qc.border),
                      ),
                      clipBehavior: Clip.antiAlias,
                      child: InkWell(
                        onTap: () {
                          final src = message.webSources[i];
                          HapticFeedback.selectionClick();
                          if (onOpenUrl != null) {
                            onOpenUrl!(src.url, title: src.title);
                          } else {
                            Clipboard.setData(ClipboardData(text: src.url));
                            showTarkhToast(
                              context,
                              context.tr(
                                'Source URL copied',
                                'URL de la source copiée',
                              ),
                            );
                          }
                        },
                        child: Padding(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 10,
                            vertical: 6,
                          ),
                          child: Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              Container(
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 5,
                                  vertical: 1,
                                ),
                                decoration: BoxDecoration(
                                  color: primary.withValues(alpha: 0.14),
                                  borderRadius: BorderRadius.circular(5),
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
                              const SizedBox(width: 6),
                              ConstrainedBox(
                                constraints: const BoxConstraints(maxWidth: 165),
                                child: Text(
                                  message.webSources[i].domain,
                                  maxLines: 1,
                                  overflow: TextOverflow.ellipsis,
                                  style: TextStyle(
                                    fontSize: 12,
                                    fontWeight: FontWeight.w500,
                                    color: Theme.of(context)
                                        .colorScheme
                                        .onSurface,
                                  ),
                                ),
                              ),
                              const SizedBox(width: 4),
                              Icon(
                                Icons.north_east_rounded,
                                size: 12.5,
                                color: qc.mutedText,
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
          ],
        ],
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
          if (!message.isStreaming && message.isTruncated && !message.isError)
            Padding(
              padding: const EdgeInsetsDirectional.only(top: 10, start: 2),
              child: Wrap(
                spacing: 8,
                runSpacing: 6,
                crossAxisAlignment: WrapCrossAlignment.center,
                children: [
                  Container(
                    key: Key('truncated_badge_${message.id}'),
                    padding: const EdgeInsets.symmetric(
                      horizontal: 9,
                      vertical: 4,
                    ),
                    decoration: BoxDecoration(
                      color: qc.warn.withValues(alpha: 0.12),
                      borderRadius: BorderRadius.circular(8),
                      border: Border.all(
                        color: qc.warn.withValues(alpha: 0.42),
                        width: 0.8,
                      ),
                    ),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Icon(
                          Icons.short_text_rounded,
                          size: 14,
                          color: qc.warn,
                        ),
                        const SizedBox(width: 5),
                        Text(
                          context.tr(
                            'Response truncated',
                            'Réponse tronquée',
                          ),
                          style: TextStyle(
                            fontSize: 12,
                            fontWeight: FontWeight.w600,
                            color: qc.warn,
                          ),
                        ),
                      ],
                    ),
                  ),
                  if (onContinue != null)
                    FilledButton.tonalIcon(
                      key: const Key('continue_generation_btn'),
                      style: FilledButton.styleFrom(
                        minimumSize: const Size(0, 40),
                        padding: const EdgeInsets.symmetric(
                          horizontal: 12,
                          vertical: 6,
                        ),
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(10),
                        ),
                      ),
                      onPressed: onContinue,
                      icon: const Icon(Icons.play_arrow_rounded, size: 17),
                      label: Text(
                        context.tr('Continue', 'Continuer'),
                        style: const TextStyle(
                          fontSize: 12.5,
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                    ),
                ],
              ),
            ),
          if (!message.isStreaming &&
              message.finishReason == 'loop_guard' &&
              !message.isError)
            Padding(
              padding: const EdgeInsetsDirectional.only(top: 10, start: 2),
              child: Container(
                key: Key('loop_guard_badge_${message.id}'),
                padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 4),
                decoration: BoxDecoration(
                  color: qc.surfaceMuted,
                  borderRadius: BorderRadius.circular(8),
                  border: Border.all(
                    color: qc.border.withValues(alpha: 0.85),
                    width: 0.8,
                  ),
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Icon(
                      Icons.shield_outlined,
                      size: 13.5,
                      color: qc.mutedText,
                    ),
                    const SizedBox(width: 5),
                    Flexible(
                      child: Text(
                        context.tr(
                          'Loop guard · Cleaned',
                          'Antiboucle · Réponse nettoyée',
                        ),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: TextStyle(
                          fontSize: 12,
                          fontWeight: FontWeight.w600,
                          color: qc.mutedText,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          if (!message.isStreaming &&
              (message.stats != null ||
                  (!message.isError && message.text.isNotEmpty)))
            QuantaEntrance(
              duration: QuantaMotion.fast,
              offsetY: 4,
              child: Padding(
                padding: const EdgeInsetsDirectional.only(top: 10, start: 2),
                child: Wrap(
                  spacing: 10,
                  runSpacing: 6,
                  crossAxisAlignment: WrapCrossAlignment.center,
                  children: [
                    if (message.stats != null)
                      Builder(
                        builder: (context) {
                          final displayStats = expertMode
                              ? message.stats!
                              : (_compactSpeedLabel(message.stats!) ??
                                    context.tr('Done', 'Terminé'));
                          return Container(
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
                                    displayStats,
                                    maxLines: 2,
                                    overflow: TextOverflow.ellipsis,
                                    style: TextStyle(
                                      fontFamily: 'monospace',
                                      fontSize: 12,
                                      color: qc.mutedText,
                                    ),
                                  ),
                                ),
                              ],
                            ),
                          );
                        },
                      ),
                    if ((message.cachedTokens ?? 0) > 0)
                      _CacheHitPill(
                        cachedTokens: message.cachedTokens!,
                        promptTokens: message.promptTokens,
                        expertMode: expertMode,
                      ),
                    if (!message.isError && message.text.isNotEmpty) ...[
                      _CopyMessageAction(text: message.text),
                      if (onToggleSpeak != null)
                        _MessageAction(
                          key: Key('message_speak_action_${message.id}'),
                          icon: isSpeaking
                              ? Icons.stop_circle_outlined
                              : Icons.volume_up_outlined,
                          label: isSpeaking
                              ? context.tr('Stop', 'Arrêter')
                              : context.tr('Listen', 'Écouter'),
                          accent: isSpeaking,
                          onTap: onToggleSpeak!,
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
      semanticLabel: context.tr(
        'View image ${attachment.name}',
        'Voir l’image ${attachment.name}',
      ),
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
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                    color: Colors.white,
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
    this.expertMode = false,
  });

  final int cachedTokens;
  final int? promptTokens;
  final bool expertMode;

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
    final accent = qc.okBright;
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
            Icon(Icons.bolt_rounded, size: 13, color: accent),
            const SizedBox(width: 3),
            Text(
              label,
              style: TextStyle(
                fontFamily: 'monospace',
                fontSize: 12,
                fontWeight: FontWeight.w700,
                color: accent,
                letterSpacing: -0.1,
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
  const _CopyMessageAction({super.key, required this.text});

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
      semanticLabel: _copied
          ? context.tr('Copied', 'Copié')
          : context.tr('Copy message', 'Copier le message'),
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
                  style: TextStyle(fontSize: 12, color: qc.mutedText),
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
    super.key,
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
      semanticLabel: label,
      onTap: onTap,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 6),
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

class _EngineLoadingBanner extends StatelessWidget {
  const _EngineLoadingBanner({
    super.key,
    required this.label,
    required this.onCancel,
  });

  final String label;
  final VoidCallback onCancel;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final scheme = Theme.of(context).colorScheme;
    return Container(
      margin: const EdgeInsets.fromLTRB(12, 6, 12, 2),
      padding: const EdgeInsets.fromLTRB(12, 6, 6, 8),
      decoration: BoxDecoration(
        color: qc.surfaceElevated,
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: qc.border),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: [
          Row(
            children: [
              Expanded(
                child: Text(
                  label,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontSize: 12.5,
                    fontWeight: FontWeight.w500,
                    color: qc.mutedText,
                  ),
                ),
              ),
              TextButton(
                style: TextButton.styleFrom(
                  minimumSize: const Size(44, 34),
                  padding: const EdgeInsets.symmetric(horizontal: 10),
                ),
                onPressed: onCancel,
                child: Text(
                  context.tr('Cancel', 'Annuler'),
                  style: const TextStyle(fontSize: 12.5),
                ),
              ),
            ],
          ),
          const SizedBox(height: 4),
          ClipRRect(
            borderRadius: BorderRadius.circular(99),
            child: LinearProgressIndicator(
              minHeight: 3,
              backgroundColor: qc.surfaceMuted,
              valueColor: AlwaysStoppedAnimation<Color>(scheme.primary),
            ),
          ),
        ],
      ),
    );
  }
}

class _VisionDownloadBanner extends StatelessWidget {
  const _VisionDownloadBanner({
    super.key,
    required this.progress,
    required this.onCancel,
  });

  final BundleDownloadProgress progress;
  final VoidCallback onCancel;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final scheme = Theme.of(context).colorScheme;
    final pct = (progress.overallFraction * 100).clamp(0, 100).round();
    final src = DownloadSource.formatActiveSource(
      progress.activeSource,
      context.appLanguage,
    );
    final srcPart = src.isNotEmpty ? ' · $src' : '';
    final mbps = progress.bytesPerSecond != null && progress.bytesPerSecond! > 0
        ? ' · ${(progress.bytesPerSecond! / (1024 * 1024)).toStringAsFixed(1)} MB/s'
        : '';
    return Container(
      margin: const EdgeInsets.fromLTRB(12, 6, 12, 2),
      padding: const EdgeInsets.fromLTRB(12, 6, 6, 8),
      decoration: BoxDecoration(
        color: qc.surfaceElevated,
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: scheme.primary.withValues(alpha: 0.35)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: [
          Row(
            children: [
              Icon(Icons.visibility_outlined, size: 15, color: scheme.primary),
              const SizedBox(width: 8),
              Expanded(
                child: Text(
                  '${context.tr('Vision module', 'Module Vision')} · $pct%$mbps$srcPart',
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontSize: 12.5,
                    fontWeight: FontWeight.w600,
                    color: scheme.onSurface,
                  ),
                ),
              ),
              TextButton(
                style: TextButton.styleFrom(
                  minimumSize: const Size(44, 34),
                  padding: const EdgeInsets.symmetric(horizontal: 10),
                ),
                onPressed: onCancel,
                child: Text(
                  context.tr('Cancel', 'Annuler'),
                  style: const TextStyle(fontSize: 12.5),
                ),
              ),
            ],
          ),
          const SizedBox(height: 4),
          ClipRRect(
            borderRadius: BorderRadius.circular(99),
            child: LinearProgressIndicator(
              value: progress.overallFraction > 0
                  ? progress.overallFraction.clamp(0.0, 1.0)
                  : null,
              minHeight: 3,
              backgroundColor: qc.surfaceMuted,
              valueColor: AlwaysStoppedAnimation<Color>(scheme.primary),
            ),
          ),
        ],
      ),
    );
  }
}

class _PairingRequestBanner extends StatelessWidget {
  const _PairingRequestBanner({
    super.key,
    required this.request,
    required this.onAllow,
    required this.onDeny,
  });

  final IncomingPairingRequest request;
  final VoidCallback onAllow;
  final VoidCallback onDeny;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final scheme = Theme.of(context).colorScheme;
    return Semantics(
      liveRegion: true,
      child: Container(
        margin: const EdgeInsets.fromLTRB(12, 8, 12, 2),
        padding: const EdgeInsets.fromLTRB(12, 10, 12, 10),
        decoration: BoxDecoration(
          color: qc.ok.withValues(alpha: 0.10),
          borderRadius: BorderRadius.circular(14),
          border: Border.all(color: qc.okBright, width: 1.4),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          mainAxisSize: MainAxisSize.min,
          children: [
            Row(
              children: [
                Icon(Icons.verified_user_outlined, size: 19, color: qc.okBright),
                const SizedBox(width: 9),
                Expanded(
                  child: Text(
                    context.tr(
                      'Allow ${request.clientName} to connect? Code: ${request.displayCode}',
                      'Autoriser ${request.clientName} à se connecter ? Code : ${request.displayCode}',
                    ),
                    style: TextStyle(
                      fontSize: 13.5,
                      fontWeight: FontWeight.w700,
                      color: scheme.onSurface,
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            Wrap(
              spacing: 8,
              runSpacing: 6,
              children: [
                FilledButton.icon(
                  key: const Key('pairing_allow_btn'),
                  onPressed: onAllow,
                  icon: const Icon(Icons.check_rounded, size: 17),
                  label: Text(context.tr('Allow', 'Autoriser')),
                ),
                OutlinedButton.icon(
                  key: const Key('pairing_deny_btn'),
                  onPressed: onDeny,
                  icon: const Icon(Icons.close_rounded, size: 17),
                  label: Text(context.tr('Deny', 'Refuser')),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }
}

class _ChatThermalBanner extends StatelessWidget {
  const _ChatThermalBanner({
    super.key,
    required this.thermalStatus,
    required this.busy,
    required this.onSwitchToEco,
  });

  final int thermalStatus;
  final bool busy;
  final VoidCallback onSwitchToEco;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final isSevere = thermalStatus >= 3;
    final tint = isSevere ? qc.err : qc.warn;
    return Semantics(
      liveRegion: true,
      child: Container(
        margin: const EdgeInsets.fromLTRB(12, 8, 12, 2),
        padding: const EdgeInsets.fromLTRB(12, 9, 10, 9),
        decoration: BoxDecoration(
          color: tint.withValues(alpha: 0.10),
          borderRadius: BorderRadius.circular(14),
          border: Border.all(color: tint.withValues(alpha: 0.45)),
        ),
        child: Row(
          children: [
            Icon(
              isSevere
                  ? Icons.local_fire_department_rounded
                  : Icons.device_thermostat_rounded,
              size: 19,
              color: tint,
            ),
            const SizedBox(width: 9),
            Expanded(
              child: Text(
                isSevere
                    ? context.tr(
                        'Phone is very warm: switch to Eco to cool down.',
                        'Téléphone très chaud : passez en Éco pour refroidir.',
                      )
                    : context.tr(
                        'Phone is warm: Eco mode keeps speeds steady.',
                        'Téléphone chaud : le mode Éco stabilise la température.',
                      ),
                style: TextStyle(
                  fontSize: 12.5,
                  fontWeight: FontWeight.w600,
                  color: tint,
                ),
              ),
            ),
            const SizedBox(width: 8),
            FilledButton.tonal(
              key: const Key('chat_thermal_eco_btn'),
              style: FilledButton.styleFrom(
                visualDensity: VisualDensity.compact,
                padding: const EdgeInsets.symmetric(horizontal: 10),
              ),
              onPressed: busy ? null : onSwitchToEco,
              child: Text(context.tr('Switch to Eco', 'Passer en Éco')),
            ),
          ],
        ),
      ),
    );
  }
}

class _SkippedAutoReloadBanner extends StatelessWidget {
  const _SkippedAutoReloadBanner({
    super.key,
    required this.modelName,
    required this.onLoad,
    required this.onDismiss,
  });

  final String modelName;
  final VoidCallback onLoad;
  final VoidCallback onDismiss;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final scheme = Theme.of(context).colorScheme;
    return Semantics(
      liveRegion: true,
      child: Container(
        margin: const EdgeInsets.fromLTRB(12, 8, 12, 2),
        padding: const EdgeInsets.fromLTRB(12, 8, 6, 8),
        decoration: BoxDecoration(
          color: qc.surfaceElevated,
          borderRadius: BorderRadius.circular(14),
          border: Border.all(color: qc.border),
        ),
        child: Row(
          children: [
            Icon(Icons.memory_rounded, size: 18, color: qc.mutedText),
            const SizedBox(width: 9),
            Expanded(
              child: Text(
                context.tr(
                  'Tap to load $modelName (skipped auto-reload to protect memory)',
                  'Touchez pour charger $modelName (rechargement auto ignoré pour la mémoire)',
                ),
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  fontSize: 12.5,
                  fontWeight: FontWeight.w600,
                  color: scheme.onSurface,
                ),
              ),
            ),
            const SizedBox(width: 6),
            FilledButton.tonal(
              key: const Key('skipped_autoreload_load_btn'),
              style: FilledButton.styleFrom(
                visualDensity: VisualDensity.compact,
                padding: const EdgeInsets.symmetric(horizontal: 10),
              ),
              onPressed: onLoad,
              child: Text(context.tr('Load', 'Charger')),
            ),
            IconButton(
              padding: EdgeInsets.zero,
              constraints: const BoxConstraints(minWidth: 36, minHeight: 36),
              tooltip: context.tr('Dismiss', 'Fermer'),
              onPressed: onDismiss,
              icon: Icon(Icons.close_rounded, size: 17, color: qc.mutedText),
            ),
          ],
        ),
      ),
    );
  }
}

class _EngineErrorBanner extends StatefulWidget {
  const _EngineErrorBanner({
    super.key,
    required this.uiError,
    required this.canRetry,
    required this.onRetry,
    required this.onChooseModel,
    required this.onDismiss,
    this.repairBundleModel,
    this.onRepairBundle,
  });

  final UiError uiError;
  final bool canRetry;
  final VoidCallback onRetry;
  final VoidCallback onChooseModel;
  final VoidCallback onDismiss;
  final CatalogModel? repairBundleModel;
  final VoidCallback? onRepairBundle;

  @override
  State<_EngineErrorBanner> createState() => _EngineErrorBannerState();
}

class _EngineErrorBannerState extends State<_EngineErrorBanner> {
  bool _showDetails = false;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final scheme = Theme.of(context).colorScheme;
    final rawError = widget.uiError.message;
    final kind = widget.uiError.kind;
    final firstLine = rawError
        .split('\n')
        .map((l) => l.trim())
        .firstWhere((l) => l.isNotEmpty, orElse: () => rawError);

    final hasRepair =
        widget.repairBundleModel != null && widget.onRepairBundle != null;
    final title = hasRepair
        ? context.tr(
            'Missing required model files',
            'Fichiers obligatoires du modèle manquants',
          )
        : switch (kind) {
      UiErrorKind.engineStart => context.tr(
        'Engine failed to start',
        'Le moteur n’a pas pu démarrer',
      ),
      UiErrorKind.download => context.tr(
        'Download failed',
        'Échec du téléchargement',
      ),
      UiErrorKind.share => context.tr(
        'Connection error',
        'Erreur de connexion',
      ),
      UiErrorKind.generation => context.tr(
        'Response interrupted',
        'Réponse interrompue',
      ),
      UiErrorKind.storage => context.tr(
        'Storage error',
        'Erreur de stockage',
      ),
      UiErrorKind.network => context.tr(
        'Network error',
        'Erreur réseau',
      ),
      UiErrorKind.general => context.tr(
        'Operation failed',
        'Opération échouée',
      ),
    };

    final (actionLabel, actionIcon, actionCallback) = hasRepair
        ? (
            context.tr(
              'Download missing files',
              'Télécharger les fichiers manquants',
            ),
            Icons.download_for_offline_rounded,
            widget.onRepairBundle!,
          )
        : switch (kind) {
      UiErrorKind.engineStart => (
        widget.canRetry
            ? context.tr('Retry', 'Réessayer')
            : context.tr('Choose a model', 'Choisir un modèle'),
        Icons.refresh_rounded,
        widget.canRetry ? widget.onRetry : widget.onChooseModel,
      ),
      UiErrorKind.download => (
        context.tr('Retry download', 'Relancer le téléchargement'),
        Icons.download_rounded,
        widget.onRetry,
      ),
      UiErrorKind.share ||
      UiErrorKind.network ||
      UiErrorKind.generation ||
      UiErrorKind.storage ||
      UiErrorKind.general => (
        widget.canRetry
            ? context.tr('Retry', 'Réessayer')
            : context.tr('Dismiss', 'Fermer'),
        widget.canRetry ? Icons.refresh_rounded : Icons.close_rounded,
        widget.canRetry ? widget.onRetry : widget.onDismiss,
      ),
    };

    return Semantics(
      liveRegion: true,
      child: Container(
        margin: const EdgeInsets.fromLTRB(12, 8, 12, 2),
        padding: const EdgeInsets.fromLTRB(12, 10, 8, 10),
        decoration: BoxDecoration(
          color: qc.err.withValues(alpha: 0.08),
          borderRadius: BorderRadius.circular(14),
          border: Border.all(color: qc.err.withValues(alpha: 0.45)),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          mainAxisSize: MainAxisSize.min,
          children: [
            Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Padding(
                  padding: const EdgeInsets.only(top: 2),
                  child: Icon(
                    Icons.error_outline_rounded,
                    size: 18,
                    color: qc.err,
                  ),
                ),
                const SizedBox(width: 9),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        title,
                        style: TextStyle(
                          fontSize: 13,
                          fontWeight: FontWeight.w700,
                          color: scheme.onSurface,
                        ),
                      ),
                      const SizedBox(height: 2),
                      Text(
                        firstLine,
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis,
                        style: TextStyle(
                          fontSize: 12,
                          color: qc.mutedText,
                          height: 1.3,
                        ),
                      ),
                    ],
                  ),
                ),
                IconButton(
                  padding: EdgeInsets.zero,
                  constraints: const BoxConstraints(minWidth: 44, minHeight: 44),
                  tooltip: context.tr('Dismiss', 'Fermer'),
                  onPressed: widget.onDismiss,
                  icon: Icon(Icons.close_rounded, size: 18, color: qc.mutedText),
                ),
              ],
            ),
            const SizedBox(height: 6),
            Wrap(
              spacing: 8,
              runSpacing: 6,
              crossAxisAlignment: WrapCrossAlignment.center,
              children: [
                FilledButton.tonalIcon(
                  key: const Key('engine_error_retry_btn'),
                  style: FilledButton.styleFrom(
                    minimumSize: const Size(0, 40),
                    padding: const EdgeInsets.symmetric(
                      horizontal: 12,
                      vertical: 6,
                    ),
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(10),
                    ),
                  ),
                  onPressed: actionCallback,
                  icon: Icon(actionIcon, size: 16),
                  label: Text(
                    actionLabel,
                    style: const TextStyle(
                      fontSize: 12.5,
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                ),
                TextButton.icon(
                  key: const Key('engine_error_details_toggle'),
                  style: TextButton.styleFrom(
                    minimumSize: const Size(0, 40),
                    padding: const EdgeInsets.symmetric(
                      horizontal: 10,
                      vertical: 6,
                    ),
                  ),
                  onPressed: () => setState(() => _showDetails = !_showDetails),
                  icon: Icon(
                    _showDetails
                        ? Icons.keyboard_arrow_up_rounded
                        : Icons.keyboard_arrow_down_rounded,
                    size: 16,
                  ),
                  label: Text(
                    _showDetails
                        ? context.tr('Hide details', 'Masquer détails')
                        : context.tr('Technical details', 'Détails techniques'),
                    style: const TextStyle(fontSize: 12),
                  ),
                ),
              ],
            ),
            AnimatedSize(
              duration: QuantaMotion.fast,
              curve: QuantaMotion.spring,
              alignment: Alignment.topCenter,
              child: _showDetails
                  ? Container(
                      key: const Key('engine_error_details_box'),
                      margin: const EdgeInsets.only(top: 6),
                      padding: const EdgeInsets.all(10),
                      decoration: BoxDecoration(
                        color: qc.surfaceElevated,
                        borderRadius: BorderRadius.circular(10),
                        border: Border.all(color: qc.border),
                      ),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          SelectableText(
                            rawError,
                            style: TextStyle(
                              fontFamily: 'monospace',
                              fontSize: 12,
                              color: scheme.onSurface,
                              height: 1.35,
                            ),
                          ),
                          const SizedBox(height: 6),
                          Align(
                            alignment: AlignmentDirectional.centerEnd,
                            child: TextButton.icon(
                              style: TextButton.styleFrom(
                                visualDensity: VisualDensity.compact,
                              ),
                              onPressed: () {
                                Clipboard.setData(
                                  ClipboardData(text: rawError),
                                );
                                HapticFeedback.lightImpact();
                              },
                              icon: const Icon(Icons.copy_rounded, size: 14),
                              label: Text(
                                context.tr('Copy error', 'Copier l’erreur'),
                                style: const TextStyle(fontSize: 12),
                              ),
                            ),
                          ),
                        ],
                      ),
                    )
                  : const SizedBox.shrink(),
            ),
          ],
        ),
      ),
    );
  }
}

class _ContextUsageBar extends StatelessWidget {
  const _ContextUsageBar({
    super.key,
    required this.usedTokens,
    required this.maxTokens,
    required this.ratio,
    required this.nearLimit,
    this.canCompact = false,
    this.isCompacting = false,
    this.onCompact,
    this.deviceTempC,
    this.thermalStatus = 0,
  });

  final int usedTokens;
  final int maxTokens;
  final double ratio;
  final bool nearLimit;
  final bool canCompact;
  final bool isCompacting;
  final VoidCallback? onCompact;
  final double? deviceTempC;
  final int thermalStatus;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final scheme = Theme.of(context).colorScheme;
    final lang = context.appLanguage;
    final useComma = lang == AppLanguage.fr ||
        lang == AppLanguage.de ||
        lang == AppLanguage.es ||
        lang == AppLanguage.it ||
        lang == AppLanguage.pt;
    final usedStr = ChatViewModel.formatCompactTokens(
      usedTokens,
      useCommaDecimal: useComma,
    );
    final maxStr = ChatViewModel.formatCompactTokens(
      maxTokens,
      useCommaDecimal: useComma,
    );
    final label = context.tr(
      'Context $usedStr / $maxStr',
      'Contexte $usedStr / $maxStr',
    );
    final barColor = nearLimit
        ? qc.warn
        : scheme.onSurface.withValues(alpha: 0.45);
    final textColor = nearLimit ? qc.warn : qc.mutedText;
    final showCompactAction = (canCompact || isCompacting) && onCompact != null;

    return Semantics(
      label: label,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 10),
        child: Row(
          children: [
            if (nearLimit) ...[
              Icon(Icons.warning_amber_rounded, size: 13.5, color: qc.warn),
              const SizedBox(width: 4),
            ],
            Flexible(
              flex: 5,
              fit: FlexFit.loose,
              child: Text(
                label,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  fontFamily: 'monospace',
                  fontSize: showCompactAction ? 11 : 12,
                  fontWeight: nearLimit ? FontWeight.w700 : FontWeight.w500,
                  color: textColor,
                  fontFeatures: const [FontFeature.tabularFigures()],
                ),
              ),
            ),
            const SizedBox(width: 6),
            Expanded(
              flex: 2,
              child: ClipRRect(
                borderRadius: BorderRadius.circular(99),
                child: LinearProgressIndicator(
                  minHeight: 3.5,
                  value: ratio.clamp(0.0, 1.0),
                  backgroundColor: qc.border.withValues(alpha: 0.65),
                  valueColor: AlwaysStoppedAnimation<Color>(barColor),
                ),
              ),
            ),
            if (showCompactAction) ...[
              const SizedBox(width: 6),
              InkWell(
                key: const Key('context_bar_compact_btn'),
                borderRadius: BorderRadius.circular(99),
                onTap: isCompacting ? null : onCompact,
                child: Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 7,
                    vertical: 2.5,
                  ),
                  decoration: BoxDecoration(
                    color: nearLimit
                        ? qc.warn.withValues(alpha: 0.14)
                        : qc.surfaceElevated,
                    borderRadius: BorderRadius.circular(99),
                    border: Border.all(
                      color: nearLimit
                          ? qc.warn.withValues(alpha: 0.55)
                          : qc.border,
                    ),
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      if (isCompacting)
                        SizedBox(
                          width: 11,
                          height: 11,
                          child: CircularProgressIndicator(
                            strokeWidth: 1.6,
                            color: textColor,
                          ),
                        )
                      else
                        Icon(
                          Icons.compress_rounded,
                          size: 12,
                          color: nearLimit ? qc.warn : scheme.onSurface,
                        ),
                      const SizedBox(width: 3),
                      Text(
                        context.tr('Compact', 'Compacter'),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: TextStyle(
                          fontSize: 11,
                          fontWeight: FontWeight.w600,
                          color: nearLimit ? qc.warn : scheme.onSurface,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ],
            if (deviceTempC != null || thermalStatus >= 1) ...[
              const SizedBox(width: 6),
              Builder(
                builder: (_) {
                  final isHot = (deviceTempC != null && deviceTempC! >= 40.5) ||
                      thermalStatus >= 3;
                  final isWarm = (deviceTempC != null && deviceTempC! >= 37.5) ||
                      thermalStatus >= 2;
                  final tempColor = isHot
                      ? scheme.error
                      : (isWarm ? qc.warn : qc.mutedText);
                  final tempText = deviceTempC != null
                      ? '${deviceTempC!.round()}°C'
                      : (thermalStatus >= 3
                          ? context.tr('Hot', 'Chaud')
                          : context.tr('Warm', 'Tiède'));
                  return Row(
                    key: const Key('chat_live_temp_badge'),
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Icon(
                        Icons.thermostat_rounded,
                        size: 12.5,
                        color: tempColor,
                      ),
                      Text(
                        tempText,
                        style: TextStyle(
                          fontFamily: 'monospace',
                          fontSize: 11,
                          fontWeight:
                              (isHot || isWarm) ? FontWeight.w700 : FontWeight.w500,
                          color: tempColor,
                          fontFeatures: const [FontFeature.tabularFigures()],
                        ),
                      ),
                    ],
                  );
                },
              ),
            ],
          ],
        ),
      ),
    );
  }
}

class _InlineDownloadProgressBox extends StatelessWidget {
  const _InlineDownloadProgressBox({
    required this.progress,
    required this.onCancel,
  });

  final BundleDownloadProgress progress;
  final VoidCallback onCancel;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final lang = context.appLanguage;
    final pct = (progress.overallFraction * 100).round().clamp(0, 100);
    final activeSourceLabel = DownloadSource.formatActiveSource(
      progress.activeSource,
      lang,
    );
    final metaParts = <String>[
      if (activeSourceLabel.isNotEmpty)
        context.tr('Source: $activeSourceLabel', 'Source : $activeSourceLabel'),
      if (progress.bytesPerSecond != null && progress.bytesPerSecond! > 0)
        formatTransferSpeed(progress.bytesPerSecond!, lang),
      if (progress.etaSeconds != null && progress.etaSeconds! >= 0)
        formatEtaDuration(progress.etaSeconds!, lang),
      if (progress.resumedBytes > 0)
        context.tr('Resumed', 'Reprise'),
    ];
    return Container(
      key: const Key('empty_download_progress'),
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        color: qc.ok.withValues(alpha: 0.08),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: qc.ok.withValues(alpha: 0.4)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              SizedBox(
                width: 14,
                height: 14,
                child: CircularProgressIndicator(
                  strokeWidth: 2,
                  color: qc.ok,
                ),
              ),
              const SizedBox(width: 8),
              Expanded(
                child: Text(
                  context.tr(
                    'File ${progress.fileIndex}/${progress.fileCount} · ${progress.fileName}',
                    'Fichier ${progress.fileIndex}/${progress.fileCount} · ${progress.fileName}',
                  ),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(
                    fontFamily: 'monospace',
                    fontSize: 12,
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ),
              const SizedBox(width: 6),
              Text(
                '$pct%',
                style: TextStyle(
                  fontFamily: 'monospace',
                  fontSize: 12,
                  fontWeight: FontWeight.w700,
                  color: qc.ok,
                ),
              ),
            ],
          ),
          const SizedBox(height: 6),
          ClipRRect(
            borderRadius: BorderRadius.circular(99),
            child: LinearProgressIndicator(
              minHeight: 5,
              value: progress.overallFraction > 0
                  ? progress.overallFraction.clamp(0.0, 1.0)
                  : null,
              color: qc.ok,
              backgroundColor: qc.border.withValues(alpha: 0.55),
            ),
          ),
          const SizedBox(height: 6),
          Row(
            children: [
              Expanded(
                child: Text(
                  metaParts.isNotEmpty
                      ? metaParts.join(' · ')
                      : (progress.fileTotal > 0
                            ? '${formatCompactBytes(progress.fileBytes)} / ${formatCompactBytes(progress.fileTotal)}'
                            : context.tr('Starting download…', 'Démarrage…')),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontFamily: 'monospace',
                    fontSize: 12,
                    color: qc.mutedText,
                  ),
                ),
              ),
              TextButton(
                style: TextButton.styleFrom(
                  visualDensity: VisualDensity.compact,
                  minimumSize: const Size(44, 36),
                ),
                onPressed: onCancel,
                child: Text(context.tr('Cancel', 'Annuler')),
              ),
            ],
          ),
        ],
      ),
    );
  }
}
