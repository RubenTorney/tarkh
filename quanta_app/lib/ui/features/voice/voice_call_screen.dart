import 'dart:async';
import 'dart:math' as math;
import 'dart:ui' show ImageFilter;

import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:material_ui/material_ui.dart';

import '../../../data/services/live_camera.dart';
import '../../../data/services/live_screen.dart';
import '../../../data/services/llama_client.dart';
import '../../../data/services/loop_guard.dart';
import '../../../data/services/native_engine.dart';
import '../../../data/services/omni_voice_client.dart';
import '../../../data/services/speech_input.dart';
import '../../../data/services/voice_output.dart';
import '../../../data/services/web_search.dart';
import '../../../domain/models/app_language.dart';
import '../../../domain/models/attachment.dart';
import '../../../domain/models/chat_message.dart';
import '../../../domain/models/chat_settings.dart';
import '../../../domain/models/download_source.dart';
import '../../core/quanta_motion.dart';
import '../../core/quanta_theme.dart';
import '../chat/chat_view_model.dart';
import '../models/model_switcher_widgets.dart';
import 'spectral_avatar_3d.dart';

enum _VoiceOptionsAction { voicePack, language, omniBridge }

/// Full-screen Swiss-minimalist live local voice + vision assistant with a
/// 60 fps 3D projected spectral orb, live Camera2 video stream, floating PiP
/// Vision preview, and optional Raspberry Pi 5 `tarkhos-omni` 24 kHz PCM bridge.
class VoiceCallScreen extends StatefulWidget {
  const VoiceCallScreen({
    super.key,
    required this.viewModel,
    this.speech = const SpeechInput(),
    this.voiceOutput = const VoiceOutput(),
    this.liveCamera = const LiveCamera(),
    this.liveScreen = const LiveScreen(),
    this.omniClient,
    this.autoStartListening = true,
    this.onPickVisionImage,
    this.initialUserTranscript,
    this.initialAssistantCaption,
    this.initialLiveVideoSession,
    this.initialLiveScreenActive = false,
    this.showScreenShareButton,
  });

  final ChatViewModel viewModel;
  final SpeechInput speech;
  final VoiceOutput voiceOutput;
  final LiveCamera liveCamera;
  final LiveScreen liveScreen;
  final OmniVoiceClient? omniClient;
  final bool autoStartListening;

  /// Optional test / custom hook returning an image attachment directly.
  final Future<QuantaAttachment?> Function(ImageSource source)?
      onPickVisionImage;

  /// Optional initial transcript/caption (useful for previewing or golden tests).
  final String? initialUserTranscript;
  final String? initialAssistantCaption;

  /// Optional initial live camera session (for deterministic widget tests).
  final LiveCameraSession? initialLiveVideoSession;

  /// Optional initial live screen share state (for deterministic widget tests).
  final bool initialLiveScreenActive;

  /// Optional override to show/hide the Android live screen share dock button in tests.
  final bool? showScreenShareButton;

  /// Returns true ONLY when the user explicitly requests a web search by voice
  /// (e.g. "fais une recherche web", "search the web"). Exposed for unit tests.
  static bool matchesExplicitWebSearchIntent(String text) =>
      _VoiceCallScreenState._looksLikeWebSearchRequest(text);

  @override
  State<VoiceCallScreen> createState() => _VoiceCallScreenState();
}

class _VoiceCallScreenState extends State<VoiceCallScreen> {
  final _imagePicker = ImagePicker();
  late final OmniVoiceClient _omniClient;
  late final bool _ownsOmniClient;

  VoiceCallPhase _phase = VoiceCallPhase.idle;
  double _audioLevel = 0.0;

  bool _muted = false;
  bool _audioMutedForTurn = false;
  bool _speakerOn = true;
  bool _videoCaptionsVisible = true;
  bool _fastVoiceMode = true;
  bool _voiceWebSearch = false;
  bool _currentTurnIsDocMode = false;
  bool _lastTurnSavedRichContent = false;
  bool _pickingVision = false;
  bool _startingLiveVideo = false;
  LiveCameraSession? _liveVideoSession;
  bool _liveScreenSupported = false;
  bool _liveScreenActive = false;
  bool _liveScreenOverlayVisible = false;
  bool _startingLiveScreen = false;
  int _lastOverlayPushMs = 0;
  String _lastOverlaySig = '';
  Uint8List? _preencodedLiveFrameBytes;
  int _preencodedLiveFrameAtMs = 0;
  Future<bool>? _inFlightPreencodeFuture;
  Uint8List? _inFlightPreencodeBytes;
  int _inFlightPreencodeAtMs = 0;
  bool _hasLiveVisualContext = false;
  bool _liveSceneChangedSinceLastVisualTurn = false;
  bool _preencodingLiveFrame = false;
  int _preencodeTriggeredForSpeechId = -1;
  bool _liveVideoAutoWatch = false;
  int _lastAutoWatchAtMs = 0;
  int _lastLiveWebPrefetchMs = 0;
  bool _liveWebPrefetching = false;
  bool _modalSheetOpen = false;
  bool _disposed = false;
  bool _wasModelLoading = false;

  final ScrollController _chatScrollController = ScrollController();
  bool _autoFollowChat = true;
  final List<
    ({
      String user,
      String assistant,
      Uint8List? imageBytes,
      bool isHd,
      bool isScreen,
      List<WebSearchResult> webSources,
    })
  > _voiceSessionHistory = [];
  Uint8List? _lastTurnImageBytes;
  bool _lastTurnImageIsHd = false;
  bool _lastTurnImageIsScreen = false;
  List<WebSearchResult> _lastTurnWebSources = const [];

  int _speechSeq = 0;
  int? _activeSpeechId;
  String _liveUserTranscript = '';
  String _lastTurnUser = '';
  String _lastAssistantCaption = '';
  String _displayAssistantText = '';
  String? _statusHint;
  String? _omniRemoteModel;
  late AppLanguage _voiceLanguage;
  VoicePackStatus _voicePack = VoicePackStatus.empty;
  NeuralSttStatus _sttPack = NeuralSttStatus.empty;
  Timer? _silenceCommitTimer;
  int _lastVoiceActivityMs = 0;

  // Incremental sentence/micro-phrase speech queue during live LLM streaming
  String? _priorAssistantMsgId;
  String? _trackedAssistantMsgId;
  int _spokenCharOffset = 0;
  bool _waitingForTurn = false;
  int _pendingUtterances = 0;
  bool _softDucked = false;
  final List<String> _queuedSpokenChunks = [];
  final StringBuffer _actuallySpokenBuf = StringBuffer();

  // Anti-loop acoustic echo & hands-free retry circuit breaker state
  int _turnEpoch = 0;
  int _lastTtsFinishedAtMs = 0;
  int _lastDispatchedAtMs = 0;
  String _lastDispatchedNorm = '';
  int _consecutiveEmptyOrError = 0;

  Timer? _callClock;
  int _elapsedSec = 0;

  bool get _hasOmniBridge =>
      OmniVoiceClient.normalizeBaseUri(widget.viewModel.omniVoiceUrl) != null;

  /// Only expose Live Vision / Screen Share in Tarkh Voice when the active
  /// model supports native Live Vision (Qwen4-35B / MiniCPM-o 5.5 in embedded
  /// `quanta_core`, or a vision-capable remote server / Pi 5 Omni bridge).
  /// Non-native local models keep Vision in Classic Chat only so Live Voice
  /// never prompts for a Vision package on text-only models.
  bool get _supportsLiveVision =>
      widget.onPickVisionImage != null ||
      _hasOmniBridge ||
      widget.viewModel.supportsNativeLiveVision;

  bool get _showLiveScreenButton =>
      _supportsLiveVision &&
      (widget.showScreenShareButton ?? _liveScreenSupported);

  bool get _hasLiveVisualStream => _liveVideoSession != null || _liveScreenActive;

  String get _voiceLocale => _voiceLanguage.speechLocaleTag;
  String get _voiceLangCode => _isoBadgeFor(_voiceLanguage);

  static String _isoBadgeFor(AppLanguage lang) =>
      lang == AppLanguage.zhHant ? 'TW' : lang.code.split('-').first.toUpperCase();
  bool get _supertonicSupportsActiveLang =>
      !const {'zh', 'th'}.contains(_voiceLanguage.code.toLowerCase());

  Future<T?> _withPausedMicForSheet<T>(Future<T?> Function() openSheet) async {
    final wasListening = _activeSpeechId != null || _phase == VoiceCallPhase.listening;
    _modalSheetOpen = true;
    _silenceCommitTimer?.cancel();
    if (_activeSpeechId != null) {
      _activeSpeechId = null;
      if (mounted) {
        setState(() {
          _audioLevel = 0.0;
          if (_phase == VoiceCallPhase.listening) {
            _phase = _muted ? VoiceCallPhase.muted : VoiceCallPhase.idle;
          }
        });
      }
      unawaited(widget.speech.cancel().catchError((Object _) {}));
    }
    try {
      return await openSheet();
    } finally {
      _modalSheetOpen = false;
      if (NativeEngine.isMobile) {
        unawaited(widget.voiceOutput.stop().catchError((Object _) {}));
      }
      if (mounted && !_disposed && _phase == VoiceCallPhase.speaking) {
        _pendingUtterances = 0;
        setState(() {
          _audioLevel = 0.0;
          _phase = _muted ? VoiceCallPhase.muted : VoiceCallPhase.idle;
        });
      }
      if ((wasListening || _phase == VoiceCallPhase.idle) &&
          mounted &&
          !_disposed &&
          !_muted &&
          !_waitingForTurn &&
          _phase == VoiceCallPhase.idle &&
          (widget.viewModel.canSend || _hasOmniBridge)) {
        Future<void>.delayed(const Duration(milliseconds: 220), () {
          if (mounted &&
              !_disposed &&
              !_modalSheetOpen &&
              !_muted &&
              !_waitingForTurn &&
              _phase == VoiceCallPhase.idle) {
            unawaited(_startListening());
          }
        });
      }
    }
  }

  Future<void> _selectVoiceLanguage(AppLanguage lang) async {
    HapticFeedback.selectionClick();
    if (lang == _voiceLanguage) return;
    setState(() {
      _voiceLanguage = lang;
      _statusHint = null;
    });
    _syncScreenShareOverlay(force: true);
    // Persist language change to global app settings so Tarkh Voice and Chat stay coherent.
    if (widget.viewModel.settings.language != lang) {
      widget.viewModel.updateSettings(
        widget.viewModel.settings.copyWith(language: lang),
      );
    }
    if (_phase == VoiceCallPhase.listening) {
      _silenceCommitTimer?.cancel();
      _activeSpeechId = null;
      unawaited(
        widget.speech.cancel().catchError((Object _) {}).whenComplete(() {
          if (mounted && !_disposed && !_muted) {
            unawaited(_startListening());
          }
        }),
      );
    }
  }

  Future<AppLanguage?> _showVoiceLanguageModal() {
    return showModalBottomSheet<AppLanguage>(
      context: context,
      showDragHandle: true,
      isScrollControlled: true,
      builder: (sheetCtx) {
        final theme = Theme.of(sheetCtx);
        final cs = theme.colorScheme;
        final qc = theme.extension<QuantaColors>()!;
        return SafeArea(
          child: ConstrainedBox(
            constraints: BoxConstraints(
              maxHeight: MediaQuery.of(sheetCtx).size.height * 0.62,
            ),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Padding(
                  padding: const EdgeInsets.fromLTRB(20, 4, 20, 10),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        context.tr('Voice language', 'Langue vocale'),
                        style: theme.textTheme.titleMedium?.copyWith(
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                      const SizedBox(height: 2),
                      Text(
                        context.tr(
                          'Syncs microphone, model reply and spoken voice together.',
                          'Synchronise micro, réponse du modèle et voix parlée ensemble.',
                        ),
                        style: theme.textTheme.bodySmall?.copyWith(
                          color: qc.mutedText,
                        ),
                      ),
                    ],
                  ),
                ),
                Flexible(
                  child: ListView.builder(
                    shrinkWrap: true,
                    padding: const EdgeInsets.fromLTRB(12, 0, 12, 16),
                    itemCount: AppLanguage.values.length,
                    itemBuilder: (_, idx) {
                      final lang = AppLanguage.values[idx];
                      final active = lang == _voiceLanguage;
                      return ListTile(
                        key: Key('voice_lang_opt_${lang.code}'),
                        dense: true,
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(12),
                        ),
                        tileColor: active
                            ? cs.onSurface.withValues(alpha: 0.06)
                            : null,
                        leading: Container(
                          width: 34,
                          height: 26,
                          alignment: Alignment.center,
                          decoration: BoxDecoration(
                            color: active ? cs.onSurface : qc.surfaceMuted,
                            borderRadius: BorderRadius.circular(8),
                          ),
                          child: Text(
                            _isoBadgeFor(lang),
                            style: theme.textTheme.labelSmall?.copyWith(
                              fontWeight: FontWeight.w700,
                              color: active ? cs.surface : cs.onSurface,
                            ),
                          ),
                        ),
                        title: Text(
                          lang.nativeName,
                          style: TextStyle(
                            fontWeight: active
                                ? FontWeight.w700
                                : FontWeight.w500,
                          ),
                        ),
                        subtitle: Text(
                          lang.englishName,
                          style: theme.textTheme.labelSmall?.copyWith(
                            color: qc.mutedText,
                          ),
                        ),
                        trailing: active
                            ? Icon(
                                Icons.check_rounded,
                                size: 18,
                                color: cs.onSurface,
                              )
                            : null,
                        onTap: () => Navigator.of(sheetCtx).pop(lang),
                      );
                    },
                  ),
                ),
              ],
            ),
          ),
        );
      },
    );
  }

  Future<void> _showStudioVoiceModal() async {
    if (NativeEngine.isMobile) {
      unawaited(
        widget.voiceOutput.getVoicePackStatus().then((latest) {
          if (mounted && !_disposed) {
            setState(() => _voicePack = latest);
            _voicePackNotifier.value = latest;
          }
        }),
      );
      unawaited(
        widget.speech.getNeuralSttStatus().then((latest) {
          if (mounted && !_disposed) {
            setState(() => _sttPack = latest);
            _sttPackNotifier.value = latest;
          }
        }),
      );
    }
    if (!mounted) return;
    await showModalBottomSheet<void>(
      context: context,
      showDragHandle: true,
      isScrollControlled: true,
      builder: (sheetCtx) => _StudioVoicePickerSheet(
        initialStatus: _voicePack,
        voiceOutput: widget.voiceOutput,
        languageTag: _voiceLocale,
        statusNotifier: _voicePackNotifier,
        onSelected: (next) {
          if (mounted) setState(() => _voicePack = next);
        },
        initialSttStatus: _sttPack,
        speechInput: widget.speech,
        sttStatusNotifier: _sttPackNotifier,
        onSttUpdated: (next) {
          if (mounted) setState(() => _sttPack = next);
        },
      ),
    );
  }

  /// Opens the exact same Model Switcher modal bottom sheet as classic Chat,
  /// keeping the live microphone cleanly paused while switching or loading a model.
  Future<void> _openModelSwitcher() async {
    HapticFeedback.selectionClick();
    await _withPausedMicForSheet(
      () => showTarkhModelSwitcherModal(
        context,
        viewModel: widget.viewModel,
      ),
    );
  }

  /// Opens the calm unified Voice Options sheet (reply length, voice/Whisper,
  /// language, fast/deep mode, web search, and optional Pi 5 Omni bridge).
  Future<void> _openVoiceOptionsSheet() async {
    HapticFeedback.selectionClick();
    await _withPausedMicForSheet(() async {
      final action = await showQuantaModalSheet<_VoiceOptionsAction>(
        context: context,
        builder: (sheetCtx) => StatefulBuilder(
          builder: (sheetCtx, setSheetState) => ListenableBuilder(
            listenable: widget.viewModel,
            builder: (sheetCtx, _) {
              final theme = Theme.of(sheetCtx);
              final cs = theme.colorScheme;
              final qc = theme.extension<QuantaColors>()!;
              final curLen = widget.viewModel.settings.replyLength;

              void setReplyLength(ReplyLength next) {
                HapticFeedback.selectionClick();
                widget.viewModel.updateSettings(
                  widget.viewModel.settings.copyWith(
                    replyLength: next,
                    maxTokens: next.defaultChatMaxTokens,
                  ),
                );
                final nextToks = next.voiceMaxTokens(
                  next.defaultChatMaxTokens,
                );
                final nextName = switch (next) {
                  ReplyLength.short => context.tr('Short', 'Courtes'),
                  ReplyLength.balanced => context.tr('Normal', 'Normales'),
                  ReplyLength.detailed => context.tr('Detailed', 'Détaillées'),
                };
                if (mounted) {
                  setState(() {
                    _statusHint = context.tr(
                      'Replies: $nextName ($nextToks tok)',
                      'Réponses : $nextName ($nextToks tok)',
                    );
                  });
                }
                setSheetState(() {});
              }

              return SafeArea(
                top: false,
                child: Padding(
                  key: const Key('voice_options_sheet'),
                  padding: const EdgeInsets.fromLTRB(16, 4, 16, 16),
                  child: SingleChildScrollView(
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        QuantaSheetHeader(
                          title: context.tr('Voice options', 'Options vocales'),
                          subtitle: context.tr(
                            'Voice, language, length and live tools',
                            'Voix, langue, longueur et outils en direct',
                          ),
                          closeTooltip: context.tr('Close', 'Fermer'),
                        ),
                        const SizedBox(height: 12),
                        // Reply length segmented selector (synced globally across Chat & Voice)
                        Container(
                          key: const Key('voice_call_length_pill'),
                          padding: const EdgeInsets.all(10),
                          decoration: BoxDecoration(
                            color: qc.surfaceElevated,
                            borderRadius: BorderRadius.circular(14),
                            border: Border.all(color: qc.border),
                          ),
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                context.tr(
                                  'Reply length',
                                  'Longueur des réponses',
                                ),
                                style: theme.textTheme.labelMedium?.copyWith(
                                  fontWeight: FontWeight.w700,
                                  color: cs.onSurface,
                                ),
                              ),
                              const SizedBox(height: 8),
                              Row(
                                children: [
                                  for (final opt in ReplyLength.values)
                                    Expanded(
                                      child: Padding(
                                        padding: EdgeInsets.only(
                                          right: opt == ReplyLength.detailed
                                              ? 0
                                              : 6,
                                        ),
                                        child: InkWell(
                                          key: Key(
                                            'voice_len_opt_${opt.name}',
                                          ),
                                          borderRadius:
                                              BorderRadius.circular(10),
                                          onTap: () => setReplyLength(opt),
                                          child: AnimatedContainer(
                                            duration: const Duration(
                                              milliseconds: 140,
                                            ),
                                            padding: const EdgeInsets.symmetric(
                                              vertical: 9,
                                              horizontal: 6,
                                            ),
                                            alignment: Alignment.center,
                                            decoration: BoxDecoration(
                                              color: curLen == opt
                                                  ? cs.primary
                                                  : qc.surfaceMuted,
                                              borderRadius:
                                                  BorderRadius.circular(10),
                                              border: Border.all(
                                                color: curLen == opt
                                                    ? cs.primary
                                                    : qc.border,
                                              ),
                                            ),
                                            child: Text(
                                              switch (opt) {
                                                ReplyLength.short =>
                                                  context.tr('Short', 'Court'),
                                                ReplyLength.balanced =>
                                                  context.tr(
                                                    'Normal',
                                                    'Normal',
                                                  ),
                                                ReplyLength.detailed =>
                                                  context.tr(
                                                    'Detailed',
                                                    'Détaillé',
                                                  ),
                                              },
                                              maxLines: 1,
                                              overflow: TextOverflow.ellipsis,
                                              style: TextStyle(
                                                fontSize: 12.5,
                                                fontWeight: FontWeight.w700,
                                                color: curLen == opt
                                                    ? cs.onPrimary
                                                    : cs.onSurface,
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
                        const SizedBox(height: 10),
                        // Voice & Whisper STT + Language rows
                        Material(
                          color: qc.surfaceElevated,
                          clipBehavior: Clip.antiAlias,
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(14),
                            side: BorderSide(color: qc.border),
                          ),
                          child: Column(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              ListTile(
                                key: const Key('voice_call_voice_pill'),
                                dense: true,
                                leading: Icon(
                                  _voicePack.installed
                                      ? Icons.graphic_eq_rounded
                                      : Icons.record_voice_over_outlined,
                                  size: 20,
                                  color: _voicePack.installed
                                      ? qc.ok
                                      : cs.onSurface,
                                ),
                                title: Text(
                                  context.tr(
                                    'Voice & transcription',
                                    'Voix et transcription',
                                  ),
                                  style: const TextStyle(
                                    fontSize: 13.5,
                                    fontWeight: FontWeight.w600,
                                  ),
                                ),
                                subtitle: Text(
                                  '${_voicePack.installed ? _voicePack.activePreset.name : context.tr('System voice', 'Voix système')} · ${_sttPack.installed ? 'Whisper' : context.tr('Standard STT', 'STT standard')}',
                                  maxLines: 1,
                                  overflow: TextOverflow.ellipsis,
                                  style: TextStyle(
                                    fontSize: 12,
                                    color: qc.mutedText,
                                  ),
                                ),
                                trailing: Icon(
                                  Icons.chevron_right_rounded,
                                  size: 20,
                                  color: qc.mutedText,
                                ),
                                onTap: () => Navigator.of(sheetCtx)
                                    .pop(_VoiceOptionsAction.voicePack),
                              ),
                              Divider(height: 1, color: qc.border),
                              ListTile(
                                key: const Key('voice_call_lang_pill'),
                                dense: true,
                                leading: Icon(
                                  Icons.translate_rounded,
                                  size: 20,
                                  color: cs.onSurface,
                                ),
                                title: Text(
                                  context.tr('Language', 'Langue'),
                                  style: const TextStyle(
                                    fontSize: 13.5,
                                    fontWeight: FontWeight.w600,
                                  ),
                                ),
                                trailing: Row(
                                  mainAxisSize: MainAxisSize.min,
                                  children: [
                                    Container(
                                      padding: const EdgeInsets.symmetric(
                                        horizontal: 7,
                                        vertical: 3,
                                      ),
                                      decoration: BoxDecoration(
                                        color: qc.surfaceMuted,
                                        borderRadius: BorderRadius.circular(6),
                                      ),
                                      child: Text(
                                        _voiceLangCode,
                                        style: TextStyle(
                                          fontSize: 11.5,
                                          fontWeight: FontWeight.w700,
                                          color: cs.onSurface,
                                        ),
                                      ),
                                    ),
                                    const SizedBox(width: 6),
                                    Text(
                                      _voiceLanguage.nativeName,
                                      style: TextStyle(
                                        fontSize: 12.5,
                                        color: qc.mutedText,
                                      ),
                                    ),
                                    const SizedBox(width: 2),
                                    Icon(
                                      Icons.chevron_right_rounded,
                                      size: 20,
                                      color: qc.mutedText,
                                    ),
                                  ],
                                ),
                                onTap: () => Navigator.of(sheetCtx)
                                    .pop(_VoiceOptionsAction.language),
                              ),
                            ],
                          ),
                        ),
                        const SizedBox(height: 10),
                        // Fast replies & Zero-API Web search switches
                        Material(
                          color: qc.surfaceElevated,
                          clipBehavior: Clip.antiAlias,
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(14),
                            side: BorderSide(color: qc.border),
                          ),
                          child: Column(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              SwitchListTile.adaptive(
                                key: const Key('voice_call_fast_button'),
                                dense: true,
                                secondary: Icon(
                                  _fastVoiceMode
                                      ? Icons.bolt_rounded
                                      : Icons.psychology_outlined,
                                  size: 20,
                                  color: cs.onSurface,
                                ),
                                title: Text(
                                  _fastVoiceMode
                                      ? context.tr(
                                          'Fast replies',
                                          'Réponses rapides',
                                        )
                                      : context.tr(
                                          'Deep reasoning',
                                          'Réflexion profonde',
                                        ),
                                  style: const TextStyle(
                                    fontSize: 13.5,
                                    fontWeight: FontWeight.w600,
                                  ),
                                ),
                                subtitle: Text(
                                  _fastVoiceMode
                                      ? context.tr(
                                          'Low-latency spoken answers',
                                          'Réponses vocales instantanées',
                                        )
                                      : context.tr(
                                          'Extended reasoning before speaking',
                                          'Réflexion approfondie avant de parler',
                                        ),
                                  style: TextStyle(
                                    fontSize: 12,
                                    color: qc.mutedText,
                                  ),
                                ),
                                value: _fastVoiceMode,
                                onChanged: (val) {
                                  HapticFeedback.selectionClick();
                                  if (mounted) {
                                    setState(() => _fastVoiceMode = val);
                                  }
                                  setSheetState(() {});
                                },
                              ),
                              Divider(height: 1, color: qc.border),
                              SwitchListTile.adaptive(
                                key: const Key('voice_call_web_pill'),
                                dense: true,
                                secondary: Icon(
                                  Icons.language_rounded,
                                  size: 20,
                                  color: _voiceWebSearch
                                      ? qc.ok
                                      : qc.mutedText,
                                ),
                                title: Text(
                                  context.tr(
                                    'Web search (zero API)',
                                    'Recherche web (sans API)',
                                  ),
                                  style: const TextStyle(
                                    fontSize: 13.5,
                                    fontWeight: FontWeight.w600,
                                  ),
                                ),
                                subtitle: Text(
                                  context.tr(
                                    'Off by default · Or say "search the web"',
                                    'Désactivée par défaut · Ou dites « recherche web »',
                                  ),
                                  style: TextStyle(
                                    fontSize: 12,
                                    color: qc.mutedText,
                                  ),
                                ),
                                value: _voiceWebSearch,
                                onChanged: (val) {
                                  HapticFeedback.selectionClick();
                                  if (mounted) {
                                    setState(() {
                                      _voiceWebSearch = val;
                                      _statusHint = val
                                          ? context.tr(
                                              'Web search enabled (zero API)',
                                              'Recherche web activée (sans API)',
                                            )
                                          : null;
                                    });
                                  }
                                  setSheetState(() {});
                                },
                              ),
                              Divider(height: 1, color: qc.border),
                              ListTile(
                                key: const Key('voice_omni_bridge_trigger'),
                                dense: true,
                                leading: Icon(
                                  Icons.router_outlined,
                                  size: 20,
                                  color: _hasOmniBridge
                                      ? qc.ok
                                      : qc.mutedText,
                                ),
                                title: Text(
                                  context.tr(
                                    'Pi 5 Omni bridge',
                                    'Pont Pi 5 Omni',
                                  ),
                                  style: const TextStyle(
                                    fontSize: 13.5,
                                    fontWeight: FontWeight.w600,
                                  ),
                                ),
                                subtitle: Text(
                                  _hasOmniBridge
                                      ? widget.viewModel.omniVoiceUrl
                                      : context.tr(
                                          'Optional · 100% on-device by default',
                                          'Optionnel · 100 % sur l’appareil par défaut',
                                        ),
                                  maxLines: 1,
                                  overflow: TextOverflow.ellipsis,
                                  style: TextStyle(
                                    fontSize: 12,
                                    color: _hasOmniBridge
                                        ? qc.ok
                                        : qc.mutedText,
                                  ),
                                ),
                                trailing: Icon(
                                  Icons.chevron_right_rounded,
                                  size: 20,
                                  color: qc.mutedText,
                                ),
                                onTap: () => Navigator.of(sheetCtx)
                                    .pop(_VoiceOptionsAction.omniBridge),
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
          ),
        ),
      );
      if (!mounted || _disposed || action == null) return;
      switch (action) {
        case _VoiceOptionsAction.voicePack:
          await _showStudioVoiceModal();
        case _VoiceOptionsAction.language:
          final picked = await _showVoiceLanguageModal();
          if (picked != null && mounted && !_disposed) {
            await _selectVoiceLanguage(picked);
          }
        case _VoiceOptionsAction.omniBridge:
          await _showOmniBridgeModal();
      }
    });
  }

  final ValueNotifier<VoicePackStatus> _voicePackNotifier =
      ValueNotifier<VoicePackStatus>(VoicePackStatus.empty);
  final ValueNotifier<NeuralSttStatus> _sttPackNotifier =
      ValueNotifier<NeuralSttStatus>(NeuralSttStatus.empty);

  @override
  void initState() {
    super.initState();
    _ownsOmniClient = widget.omniClient == null;
    _omniClient = widget.omniClient ?? OmniVoiceClient();
    // Strictly coherent with global app language; web search stays OFF by default in
    // Tarkh Voice (user taps Web pill or explicitly says "search the web" / "fais une recherche web").
    _voiceLanguage = widget.viewModel.settings.language;
    _voiceWebSearch = false;
    _liveUserTranscript = '';
    _lastTurnUser = widget.initialUserTranscript?.trim() ?? '';
    _lastAssistantCaption = widget.initialAssistantCaption?.trim() ?? '';
    _displayAssistantText = _lastAssistantCaption;
    _liveVideoSession = widget.initialLiveVideoSession;
    _liveScreenActive = widget.initialLiveScreenActive;
    _liveScreenSupported = widget.showScreenShareButton ?? NativeEngine.isAndroid;
    _hydrateSessionHistoryFromChat();
    _wasModelLoading = widget.viewModel.isLoading;
    widget.viewModel.addListener(_onViewModelChanged);

    _callClock = Timer.periodic(const Duration(seconds: 1), (_) {
      if (!mounted) return;
      setState(() => _elapsedSec += 1);
    });

    if (NativeEngine.isAndroid ||
        widget.showScreenShareButton == true ||
        widget.initialLiveScreenActive) {
      widget.liveScreen.listen(
        onSceneChange: _onLiveScreenSceneChange,
        onSceneStabilized: _onLiveScreenSceneStabilized,
        onStopped: _onLiveScreenStopped,
        onOverlayReturnToApp: _onOverlayReturnToApp,
        onOverlayMicOrInterrupt: _onOverlayMicOrInterrupt,
      );
      if (NativeEngine.isAndroid && widget.showScreenShareButton == null) {
        unawaited(
          widget.liveScreen.isSupported().then((ok) {
            if (mounted && !_disposed && ok != _liveScreenSupported) {
              setState(() => _liveScreenSupported = ok);
            }
          }),
        );
      }
      if (_liveScreenActive) {
        _syncScreenShareOverlay(force: true);
      }
    }

    if (NativeEngine.isMobile) {
      widget.speech.listen(
        _onSpeechUpdate,
        onRms: _onMicRms,
        onNotice: _onSpeechNotice,
        onSttPackProgress: _onSttPackProgress,
      );
      widget.voiceOutput.listen(_onVoiceOutputEvent);
      widget.liveCamera.listen(
        _onLiveCameraSceneChange,
        onSceneStabilized: _onLiveCameraSceneStabilized,
      );
      unawaited(widget.voiceOutput.init());
      // Pre-warm exact voice system prompt KV immediately on Voice open (only for empty
      // conversations so we never overwrite an existing multi-turn KV prefix!).
      if (!_hasOmniBridge &&
          widget.viewModel.canSend &&
          !widget.viewModel.isGenerating &&
          widget.viewModel.messages.isEmpty) {
        unawaited(
          widget.viewModel
              .prewarmLiveSession(
                systemPrompt: _buildVoiceSystemPrompt(isDocMode: false),
                responseLanguage: _voiceLanguage,
                disableThink: _fastVoiceMode,
              )
              .catchError((Object _) => false),
        );
      }
      unawaited(
        widget.voiceOutput.getSpeakerphone().then((enabled) {
          if (mounted && !_disposed) {
            setState(() => _speakerOn = enabled);
          }
        }),
      );
      unawaited(
        widget.voiceOutput.getVoicePackStatus().then((st) {
          if (mounted && !_disposed) {
            setState(() => _voicePack = st);
            _voicePackNotifier.value = st;
          }
        }),
      );
      unawaited(
        widget.speech.getNeuralSttStatus().then((st) {
          if (mounted && !_disposed) {
            setState(() => _sttPack = st);
            _sttPackNotifier.value = st;
          }
        }),
      );
      if (widget.autoStartListening &&
          (widget.viewModel.canSend || _hasOmniBridge)) {
        WidgetsBinding.instance.addPostFrameCallback((_) {
          if (mounted && !_muted && !_disposed) {
            unawaited(_startListening());
          }
        });
      }
    }
  }

  @override
  void dispose() {
    _disposed = true;
    _silenceCommitTimer?.cancel();
    _callClock?.cancel();
    _chatScrollController.dispose();
    _voicePackNotifier.dispose();
    _sttPackNotifier.dispose();
    widget.viewModel.removeListener(_onViewModelChanged);
    if (_ownsOmniClient) {
      _omniClient.close();
    }
    if (NativeEngine.isAndroid ||
        widget.showScreenShareButton == true ||
        _liveScreenActive) {
      widget.liveScreen.listen();
      if (_liveScreenActive || NativeEngine.isAndroid) {
        unawaited(
          widget.liveScreen.stop(reason: 'dispose').catchError((Object _) {}),
        );
      }
    }
    if (NativeEngine.isMobile) {
      // Only clear channel handlers if VoiceCallScreen still owns them;
      // ChatScreen re-subscribes immediately upon pop() before dispose() fires!
      widget.speech.listen(null, onlyIfCurrent: _onSpeechUpdate);
      widget.voiceOutput.listen(null, onlyIfCurrent: _onVoiceOutputEvent);
      widget.liveCamera.listen(null);
      unawaited(widget.liveCamera.stop().catchError((Object _) {}));
      unawaited(widget.speech.cancel().catchError((Object _) {}));
      unawaited(widget.speech.setNeuralSttKeepWarm(false).catchError((Object _) {}));
      unawaited(widget.voiceOutput.releaseSessions().catchError((Object _) {}));
      unawaited(widget.viewModel.resetDuplexSession().catchError((Object _) {}));
      // Keep ViT embedding cache hot when the active conversation still holds images
      // so leaving & re-entering Live Voice keeps 0 ms [CACHE HIT] instead of re-encoding!
      final hasChatImages = widget.viewModel.messages.any(
        (m) => m.attachments.any((a) => a.isImage),
      );
      if (!hasChatImages) {
        unawaited(widget.viewModel.unloadVisionCache().catchError((Object _) {}));
      }
    }
    super.dispose();
  }

  QuantaAttachment? get _stagedVisionImage {
    final items = widget.viewModel.attachments;
    for (var i = items.length - 1; i >= 0; i--) {
      if (items[i].isImage && items[i].bytes != null) {
        return items[i];
      }
    }
    return null;
  }

  int get _stagedVisionImageIndex {
    final items = widget.viewModel.attachments;
    for (var i = items.length - 1; i >= 0; i--) {
      if (items[i].isImage && items[i].bytes != null) {
        return i;
      }
    }
    return -1;
  }

  void _onMicRms(int id, double level) {
    if (!mounted ||
        id != _activeSpeechId ||
        _phase != VoiceCallPhase.listening) {
      return;
    }
    if (level >= 0.22) {
      _lastVoiceActivityMs = DateTime.now().millisecondsSinceEpoch;
      // Speech-onset single-frame speculative pre-encode: while the user is actively speaking
      // (all 8 CPU cores idle before Whisper runs), encode ONE frame into
      // quanta_core's LRU Vision Cache -> 0.0 ms perceived ViT latency on turn commit!
      if (_hasLiveVisualStream &&
          _stagedVisionImage == null &&
          !_hasOmniBridge &&
          !_preencodingLiveFrame &&
          _preencodeTriggeredForSpeechId != id &&
          !_waitingForTurn &&
          !widget.viewModel.isGenerating) {
        _preencodeTriggeredForSpeechId = id;
        unawaited(_speculativelyPreencodeLiveFrame(id));
      }
    }
    setState(() => _audioLevel = level);
    _syncScreenShareOverlay();
  }

  void _onSttPackProgress(
    double progress,
    String status,
    bool installed,
    String? activeSource,
  ) {
    if (!mounted) return;
    final next = _sttPack.copyWith(
      installed: installed || _sttPack.installed,
      downloading: status == 'downloading',
      progress: progress,
      status: status,
      activeSource: activeSource ?? _sttPack.activeSource,
    );
    setState(() => _sttPack = next);
    _sttPackNotifier.value = next;
  }

  void _onSpeechNotice(int id, String message) {
    if (!mounted || id != _activeSpeechId) return;
    setState(() => _statusHint = message);
  }

  void _onVoiceOutputEvent(VoiceOutputEvent event) {
    if (!mounted) return;
    if (event.type == 'packProgress') {
      final next = _voicePack.copyWith(
        installed: event.installed || _voicePack.installed,
        downloading: event.status == 'downloading',
        progress: event.progress,
        status: event.status,
        activeSource: event.activeSource ?? _voicePack.activeSource,
      );
      setState(() => _voicePack = next);
      _voicePackNotifier.value = next;
      return;
    }
    if (event.preview) return;
    if (event.type == 'duckState') {
      if (_modalSheetOpen) return;
      setState(() {
        _softDucked = event.ducked;
        if (!event.ducked && _activeSpeechId == null) {
          _liveUserTranscript = '';
        }
      });
      _syncScreenShareOverlay();
      // If TTS finished its last utterance while soft-ducked (e.g. cough/echo check),
      // transition out of speaking and re-arm hands-free listening cleanly!
      if (!event.ducked &&
          _activeSpeechId == null &&
          _phase == VoiceCallPhase.speaking &&
          _pendingUtterances <= 0 &&
          !_waitingForTurn &&
          !widget.viewModel.isGenerating) {
        _lastTtsFinishedAtMs = DateTime.now().millisecondsSinceEpoch;
        final doneEpoch = _turnEpoch;
        setState(() {
          _audioLevel = 0.0;
          _phase = _muted ? VoiceCallPhase.muted : VoiceCallPhase.idle;
        });
        _syncScreenShareOverlay(force: true);
        if (!_muted &&
            _consecutiveEmptyOrError < 3 &&
            (widget.viewModel.canSend || _hasOmniBridge) &&
            NativeEngine.isMobile) {
          Future<void>.delayed(const Duration(milliseconds: 220), () {
            if (mounted &&
                !_disposed &&
                !_modalSheetOpen &&
                doneEpoch == _turnEpoch &&
                !_muted &&
                _phase == VoiceCallPhase.idle &&
                !widget.viewModel.isGenerating) {
              unawaited(_startListening());
            }
          });
        }
      }
      return;
    }
    if (event.type == 'bargeInPartial') {
      if (_muted || _modalSheetOpen || _activeSpeechId != null) return;
      final incoming = event.transcript.trim();
      setState(() {
        _softDucked = event.ducked;
        if (event.ducked) {
          if (incoming.isNotEmpty) {
            _liveUserTranscript = incoming;
          }
          if (event.level > 0.0) {
            _audioLevel = event.level.clamp(0.0, 1.0);
          }
        } else {
          _liveUserTranscript = '';
        }
      });
      if (incoming.isNotEmpty) {
        _scrollChatToBottom();
      }
      _syncScreenShareOverlay();
      return;
    }
    if (event.type == 'bargeIn') {
      if (!_muted && !_modalSheetOpen) {
        if (event.mode == 'audioOnly') {
          _stopAudioKeepText(byWord: event.word);
        } else if (event.mode == 'continuation') {
          _handleAdditiveContinuation(event.transcript);
        } else {
          _interruptAndListen(fromVoiceBargeIn: true, byWord: event.word);
        }
      }
      return;
    }
    if (event.type == 'start') {
      if (_audioMutedForTurn || _activeSpeechId != null || _modalSheetOpen) return;
      if (_queuedSpokenChunks.isNotEmpty) {
        final startedChunk = _queuedSpokenChunks.removeAt(0);
        if (_actuallySpokenBuf.isNotEmpty) _actuallySpokenBuf.write(' ');
        _actuallySpokenBuf.write(startedChunk);
      }
      setState(() {
        _phase = VoiceCallPhase.speaking;
        if (!_softDucked) {
          _audioLevel = 0.58;
        }
      });
      _syncScreenShareOverlay(force: true);
    } else if (event.type == 'pulse' || event.type == 'level') {
      if (_phase == VoiceCallPhase.speaking && !_audioMutedForTurn && !_softDucked) {
        setState(() => _audioLevel = event.level.clamp(0.18, 1.0));
        _syncScreenShareOverlay();
      }
    } else if (event.type == 'done') {
      if (event.cancelled || _audioMutedForTurn) return;
      if (_pendingUtterances > 0) _pendingUtterances -= 1;
      if (_activeSpeechId != null || _modalSheetOpen || _softDucked) return;
      final stillGenerating = widget.viewModel.isGenerating;
      if (_pendingUtterances <= 0 && !stillGenerating) {
        _lastTtsFinishedAtMs = DateTime.now().millisecondsSinceEpoch;
        final doneEpoch = _turnEpoch;
        setState(() {
          _audioLevel = 0.0;
          _phase = _muted ? VoiceCallPhase.muted : VoiceCallPhase.idle;
        });
        _syncScreenShareOverlay(force: true);
        if (!_muted &&
            !_modalSheetOpen &&
            _consecutiveEmptyOrError < 3 &&
            (widget.viewModel.canSend || _hasOmniBridge) &&
            NativeEngine.isMobile) {
          // 280 ms acoustic cooldown lets phone speaker reverb decay before re-arming mic
          Future<void>.delayed(const Duration(milliseconds: 280), () {
            if (mounted &&
                !_disposed &&
                !_modalSheetOpen &&
                doneEpoch == _turnEpoch &&
                !_muted &&
                _phase == VoiceCallPhase.idle &&
                !widget.viewModel.isGenerating) {
              unawaited(_startListening());
            }
          });
        }
      }
    }
  }

  void _onSpeechUpdate(SpeechUpdate update) {
    if (!mounted || update.id != _activeSpeechId) return;
    final words = update.text?.trim() ?? '';
    if (words.isNotEmpty) {
      setState(() {
        _liveUserTranscript = words;
        _statusHint = null;
      });
      _scrollChatToBottom();
      _syncScreenShareOverlay();
      if (!update.finished) {
        // Speech-triggered compressed capture: NEVER run heavy background ViT pre-encode
        // while the user is speaking (competes with Whisper and captures stale frames before
        // the user holds up the object!). Single fresh compressed frame is captured on commit.
        // Speculative Live Web Search Tool Pre-Fetch ONLY when Web pill is explicitly ON
        // or the user explicitly speaks a web-search command ("fais une recherche web", etc.).
        final wantsLiveWeb = _voiceWebSearch ||
            _looksLikeWebSearchRequest(words);
        final deferForScreenRead = _hasLiveVisualStream &&
            ChatViewModel.needsVisualWebQueryExtraction(words);
        if (wantsLiveWeb &&
            !deferForScreenRead &&
            !_hasOmniBridge &&
            !_liveWebPrefetching &&
            !widget.viewModel.isGenerating &&
            words.length >= 10) {
          final nowMs = DateTime.now().millisecondsSinceEpoch;
          if (nowMs - _lastLiveWebPrefetchMs >= 1600) {
            unawaited(_prefetchLiveWebForSpeech(words));
          }
        }
        // When Tarkh Neural STT is active for this language, native acoustic VAD + EOU
        // handles exact silence endpointing with 500 ms pre-roll: never cut off early from Dart!
        final neuralHandlesEndpoint =
            _sttPack.installed && _sttPack.supportsLanguageCode(_voiceLocale);
        if (!neuralHandlesEndpoint) {
          // For system SpeechRecognizer fallback: apply adaptive EOU silence window so
          // mid-sentence thinking pauses get ~1150 ms while complete sentences finish crisply (~620 ms).
          _scheduleAcousticSilenceCommit(
            update.id,
            delayMs: VoiceEndOfUtterance.silenceGraceMs(words),
          );
        }
      }
    }
    if (!update.finished) return;
    _silenceCommitTimer?.cancel();

    final captured = (words.isNotEmpty ? words : _liveUserTranscript).trim();
    setState(() {
      _activeSpeechId = null;
      _audioLevel = 0.0;
    });

    final nowMs = DateTime.now().millisecondsSinceEpoch;
    // Layer-2 Voice Anti-Loop: discard speaker self-echo right after TTS playback
    // and automatically re-arm hands-free listening so the mic NEVER stalls in idle!
    if (captured.isNotEmpty &&
        _lastAssistantCaption.isNotEmpty &&
        (nowMs - _lastTtsFinishedAtMs) < 5500 &&
        LoopGuard.isLikelySpeakerEcho(captured, _lastAssistantCaption)) {
      _consecutiveEmptyOrError += 1;
      final echoEpoch = _turnEpoch;
      final shouldResume = !_muted &&
          !_modalSheetOpen &&
          _consecutiveEmptyOrError < 3 &&
          (widget.viewModel.canSend || _hasOmniBridge) &&
          NativeEngine.isMobile;
      setState(() {
        _liveUserTranscript = '';
        _phase = _muted ? VoiceCallPhase.muted : VoiceCallPhase.idle;
        _statusHint = shouldResume
            ? null
            : context.tr(
                'Echo ignored. Tap the robot to speak.',
                'Écho ignoré. Appuyez sur le robot pour parler.',
              );
      });
      _syncScreenShareOverlay(force: true);
      if (shouldResume) {
        Future<void>.delayed(const Duration(milliseconds: 220), () {
          if (mounted &&
              !_disposed &&
              !_modalSheetOpen &&
              echoEpoch == _turnEpoch &&
              !_muted &&
              _phase == VoiceCallPhase.idle &&
              !widget.viewModel.isGenerating) {
            unawaited(_startListening());
          }
        });
      }
      return;
    }

    // Block accidental identical duplicate re-triggers within 5 seconds
    final normCap = captured.toLowerCase().replaceAll(RegExp(r'\s+'), ' ');
    if (normCap.isNotEmpty &&
        normCap == _lastDispatchedNorm &&
        (nowMs - _lastDispatchedAtMs) < 5000) {
      setState(() {
        _phase = _muted ? VoiceCallPhase.muted : VoiceCallPhase.idle;
      });
      return;
    }

    if (captured.isNotEmpty && (widget.viewModel.canSend || _hasOmniBridge)) {
      _consecutiveEmptyOrError = 0;
      _lastDispatchedNorm = normCap;
      _lastDispatchedAtMs = nowMs;
      unawaited(_dispatchSpokenTurn(captured));
    } else {
      _consecutiveEmptyOrError += 1;
      setState(() {
        _phase = _muted ? VoiceCallPhase.muted : VoiceCallPhase.idle;
        if (_consecutiveEmptyOrError >= 3) {
          _statusHint = context.tr(
            'Listening paused. Tap the robot to resume.',
            'Écoute en pause. Appuyez sur le robot pour reprendre.',
          );
        } else if (update.error != null && update.error!.isNotEmpty) {
          _statusHint = update.error;
        }
      });
    }
  }

  Future<void> _startListening() async {
    if (_muted || !NativeEngine.isMobile) return;
    if (_activeSpeechId != null) return;
    if (widget.viewModel.isGenerating) {
      widget.viewModel.stopGeneration();
    }
    await widget.voiceOutput.stop();
    _pendingUtterances = 0;

    final id = ++_speechSeq;
    setState(() {
      _activeSpeechId = id;
      _liveUserTranscript = '';
      _statusHint = null;
      _phase = VoiceCallPhase.listening;
      _audioLevel = 0.16;
    });
    _syncScreenShareOverlay(force: true);
    try {
      await widget.speech.start(
        id,
        _voiceLocale,
        autoFinish: true,
      );
    } on Exception catch (err) {
      if (!mounted || _activeSpeechId != id) return;
      setState(() {
        _activeSpeechId = null;
        _phase = VoiceCallPhase.idle;
        _audioLevel = 0.0;
        _statusHint = err is PlatformException
            ? err.message
            : context.tr(
                'Microphone unavailable',
                'Micro indisponible',
              );
      });
    }
  }

  void _scheduleAcousticSilenceCommit(int capturedId, {int? delayMs}) {
    final targetMs = delayMs ?? VoiceEndOfUtterance.silenceGraceMs(_liveUserTranscript);
    _silenceCommitTimer?.cancel();
    _silenceCommitTimer = Timer(Duration(milliseconds: targetMs), () {
      if (!mounted ||
          _disposed ||
          _activeSpeechId != capturedId ||
          _phase != VoiceCallPhase.listening ||
          _liveUserTranscript.trim().isEmpty) {
        return;
      }
      final quietForMs =
          DateTime.now().millisecondsSinceEpoch - _lastVoiceActivityMs;
      final minQuietMs = VoiceEndOfUtterance.isLikelyIncomplete(_liveUserTranscript)
          ? 900
          : 520;
      if (_lastVoiceActivityMs > 0 && quietForMs < minQuietMs) {
        // User is still actively speaking while OS partial callbacks are rate-limited: extend cleanly!
        _scheduleAcousticSilenceCommit(
          capturedId,
          delayMs: (minQuietMs - quietForMs).clamp(240, 750),
        );
        return;
      }
      unawaited(_stopListening());
    });
  }

  Future<void> _prefetchLiveWebForSpeech(String partialWords) async {
    if (_liveWebPrefetching || _disposed || !mounted) return;
    _liveWebPrefetching = true;
    _lastLiveWebPrefetchMs = DateTime.now().millisecondsSinceEpoch;
    if (mounted) {
      setState(() {
        _statusHint = context.tr(
          'Searching web live…',
          'Recherche web en direct…',
        );
      });
    }
    try {
      final count = await widget.viewModel.prefetchLiveWebSearch(
        partialWords,
        language: _voiceLanguage,
      );
      if (mounted && !_disposed && _phase == VoiceCallPhase.listening) {
        if (count > 0) {
          setState(() {
            _statusHint = context.tr(
              'Live web ready ($count sources)',
              'Web prêt ($count sources)',
            );
          });
        }
      }
    } finally {
      _liveWebPrefetching = false;
    }
  }

  Future<void> _stopListening() async {
    _silenceCommitTimer?.cancel();
    if (_activeSpeechId == null) return;
    try {
      await widget.speech.stop();
    } catch (_) {
      if (mounted) {
        setState(() {
          _activeSpeechId = null;
          _phase = _muted ? VoiceCallPhase.muted : VoiceCallPhase.idle;
          _audioLevel = 0.0;
        });
      }
    }
  }

  void _scrollChatToBottom({bool force = false}) {
    if (!force && !_autoFollowChat) return;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted || !_chatScrollController.hasClients) return;
      final maxExt = _chatScrollController.position.maxScrollExtent;
      if (maxExt <= 0) return;
      if (force) {
        _chatScrollController.jumpTo(maxExt);
      } else {
        final cur = _chatScrollController.offset;
        if ((maxExt - cur).abs() > 2.0) {
          _chatScrollController.jumpTo(maxExt);
        }
      }
    });
  }

  /// Hydrates recent user+assistant exchanges (including attached photos & live
  /// camera snapshots) from the active ChatViewModel so media sent earlier in
  /// the conversation scrolls seamlessly inside Tarkh Voice too.
  void _hydrateSessionHistoryFromChat() {
    if (_voiceSessionHistory.isNotEmpty ||
        _lastTurnUser.isNotEmpty ||
        _lastAssistantCaption.isNotEmpty) {
      return;
    }
    final msgs = widget.viewModel.messages;
    if (msgs.isEmpty) return;
    final pairs =
        <
          ({
            String user,
            String assistant,
            Uint8List? imageBytes,
            bool isHd,
            bool isScreen,
            List<WebSearchResult> webSources,
          })
        >[];
    String? pendingUser;
    Uint8List? pendingImg;
    bool pendingHd = false;
    bool pendingScreen = false;
    for (final m in msgs) {
      if (m.isError) continue;
      if (m.role == ChatRole.user) {
        pendingUser = m.text.trim();
        pendingImg = null;
        pendingHd = false;
        pendingScreen = false;
        for (final att in m.attachments) {
          if (att.isImage && att.bytes != null && att.bytes!.isNotEmpty) {
            pendingImg = att.bytes;
            pendingHd = att.visionDetail == VoiceVisionPolicy.hdDetail ||
                !att.fastVision;
            pendingScreen = att.name.startsWith('screen_');
            break;
          }
        }
      } else if (m.role == ChatRole.assistant && pendingUser != null) {
        final formatted = _formatDisplayText(
          m.text,
          language: _voiceLanguage,
          userPrompt: pendingUser,
        );
        if (formatted.isNotEmpty || pendingImg != null || m.webSources.isNotEmpty) {
          pairs.add((
            user: pendingUser,
            assistant: formatted,
            imageBytes: pendingImg,
            isHd: pendingHd,
            isScreen: pendingScreen,
            webSources: m.webSources,
          ));
        }
        pendingUser = null;
        pendingImg = null;
        pendingHd = false;
        pendingScreen = false;
      }
    }
    if (pairs.isEmpty) return;
    final start = pairs.length > 20 ? pairs.length - 20 : 0;
    _voiceSessionHistory.addAll(pairs.sublist(start));
  }

  void _showMediaPreviewDialog(Uint8List bytes) {
    if (!mounted) return;
    HapticFeedback.selectionClick();
    unawaited(
      showDialog<void>(
        context: context,
        barrierColor: Colors.black.withValues(alpha: 0.88),
        builder: (dlgCtx) => GestureDetector(
          onTap: () => Navigator.of(dlgCtx).pop(),
          child: Dialog(
            backgroundColor: Colors.transparent,
            insetPadding: const EdgeInsets.all(16),
            child: Stack(
              alignment: Alignment.center,
              children: [
                InteractiveViewer(
                  minScale: 0.8,
                  maxScale: 4.0,
                  child: ClipRRect(
                    borderRadius: BorderRadius.circular(16),
                    child: Image.memory(bytes, fit: BoxFit.contain),
                  ),
                ),
                Positioned(
                  top: 8,
                  right: 8,
                  child: IconButton(
                    onPressed: () => Navigator.of(dlgCtx).pop(),
                    style: IconButton.styleFrom(
                      backgroundColor: Colors.black.withValues(alpha: 0.62),
                    ),
                    icon: const Icon(Icons.close_rounded, color: Colors.white),
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildVoiceMediaThumbnail(
    Uint8List bytes, {
    required bool isHd,
    bool isScreen = false,
    required bool isDark,
    required Color hairline,
  }) {
    return GestureDetector(
      key: const Key('voice_history_media_thumb'),
      onTap: () => _showMediaPreviewDialog(bytes),
      child: ClipRRect(
        borderRadius: BorderRadius.circular(11),
        child: Container(
          constraints: const BoxConstraints(maxHeight: 132, maxWidth: 210),
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(11),
            border: Border.all(color: hairline),
            color: isDark ? const Color(0xFF1A1F29) : const Color(0xFFE9EDF2),
          ),
          child: Stack(
            children: [
              Image.memory(
                bytes,
                fit: BoxFit.cover,
                width: 176,
                height: 112,
                cacheWidth: 480,
                gaplessPlayback: true,
              ),
              Positioned(
                top: 6,
                left: 6,
                child: Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 6,
                    vertical: 2,
                  ),
                  decoration: BoxDecoration(
                    color: Colors.black.withValues(alpha: 0.62),
                    borderRadius: BorderRadius.circular(99),
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Icon(
                        isScreen
                            ? Icons.screen_share_outlined
                            : isHd
                                ? Icons.hd_outlined
                                : Icons.photo_camera_outlined,
                        size: 11,
                        color: Colors.white,
                      ),
                      const SizedBox(width: 3),
                      Text(
                        isScreen
                            ? (isHd ? 'SCREEN HD' : 'SCREEN')
                            : (isHd ? 'HD' : 'LIVE'),
                        style: const TextStyle(
                          color: Colors.white,
                          fontSize: 9.5,
                          fontWeight: FontWeight.w700,
                          letterSpacing: 0.4,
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
    );
  }

  void _openVoiceSourceUrl(String url, {String? title}) {
    final clean = url.trim();
    if (!clean.startsWith('http://') && !clean.startsWith('https://')) return;
    HapticFeedback.selectionClick();
    final isDark = Theme.of(context).brightness == Brightness.dark;
    unawaited(
      widget.viewModel
          .openInAppBrowser(clean, title: title, dark: isDark)
          .then((opened) {
            if (!opened && mounted) {
              Clipboard.setData(ClipboardData(text: clean));
              setState(() {
                _statusHint = context.tr(
                  'Source URL copied',
                  'URL de la source copiée',
                );
              });
            }
          }),
    );
  }

  Widget _buildVoiceWebSourcesRow(
    List<WebSearchResult> sources, {
    required bool isDark,
    required ColorScheme cs,
    required QuantaColors qc,
    bool onGlass = false,
  }) {
    if (sources.isEmpty) return const SizedBox.shrink();
    final accent = onGlass
        ? const Color(0xFF6EE7B7)
        : (isDark ? const Color(0xFF6EE7B7) : const Color(0xFF047857));
    return SingleChildScrollView(
      key: const Key('voice_web_sources_row'),
      scrollDirection: Axis.horizontal,
      physics: const BouncingScrollPhysics(),
      child: Row(
        children: [
          for (var i = 0; i < sources.length; i++) ...[
            if (i > 0) const SizedBox(width: 6),
            Material(
              color: onGlass
                  ? Colors.white.withValues(alpha: 0.14)
                  : qc.surfaceElevated,
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(99),
                side: BorderSide(
                  color: onGlass
                      ? Colors.white.withValues(alpha: 0.24)
                      : qc.border,
                ),
              ),
              clipBehavior: Clip.antiAlias,
              child: InkWell(
                key: Key('voice_web_source_chip_$i'),
                onTap: () => _openVoiceSourceUrl(
                  sources[i].url,
                  title: sources[i].title,
                ),
                child: Padding(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 9,
                    vertical: 5,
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
                          color: accent.withValues(alpha: onGlass ? 0.22 : 0.14),
                          borderRadius: BorderRadius.circular(5),
                        ),
                        child: Text(
                          '${i + 1}',
                          style: TextStyle(
                            fontSize: 10.5,
                            fontWeight: FontWeight.w700,
                            color: accent,
                          ),
                        ),
                      ),
                      const SizedBox(width: 6),
                      ConstrainedBox(
                        constraints: const BoxConstraints(maxWidth: 160),
                        child: Text(
                          sources[i].domain,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(
                            fontSize: 11.5,
                            fontWeight: FontWeight.w600,
                            color: onGlass ? Colors.white : cs.onSurface,
                          ),
                        ),
                      ),
                      const SizedBox(width: 4),
                      Icon(
                        Icons.north_east_rounded,
                        size: 12,
                        color: onGlass
                            ? Colors.white.withValues(alpha: 0.78)
                            : qc.mutedText,
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ],
        ],
      ),
    );
  }

  Future<void> _dispatchSpokenTurn(String text) async {
    if (!mounted) return;
    final turnEpoch = ++_turnEpoch;
    HapticFeedback.lightImpact();
    // Archive completed previous exchange (including any attached photo/camera/screen frame & web sources)
    final prevUser = _lastTurnUser.trim();
    final prevAssistant = _displayAssistantText.trim();
    if (prevAssistant.isNotEmpty &&
        (prevUser.isNotEmpty || _lastTurnImageBytes != null)) {
      _voiceSessionHistory.add((
        user: prevUser,
        assistant: prevAssistant,
        imageBytes: _lastTurnImageBytes,
        isHd: _lastTurnImageIsHd,
        isScreen: _lastTurnImageIsScreen,
        webSources: _lastTurnWebSources,
      ));
      if (_voiceSessionHistory.length > 20) {
        _voiceSessionHistory.removeAt(0);
      }
    }
    final stagedBeforeTurn = _stagedVisionImage;
    final useWebSearch = _voiceWebSearch || _looksLikeWebSearchRequest(text);
    _trackedAssistantMsgId = null;
    _spokenCharOffset = 0;
    _pendingUtterances = 0;
    _softDucked = false;
    _queuedSpokenChunks.clear();
    _actuallySpokenBuf.clear();
    _audioMutedForTurn = false;
    _autoFollowChat = true;
    setState(() {
      _phase = VoiceCallPhase.thinking;
      _lastTurnUser = text;
      _lastTurnImageBytes = stagedBeforeTurn?.bytes;
      _lastTurnImageIsHd = stagedBeforeTurn != null &&
          (stagedBeforeTurn.visionDetail == VoiceVisionPolicy.hdDetail ||
              !stagedBeforeTurn.fastVision);
      _lastTurnImageIsScreen = stagedBeforeTurn != null &&
          stagedBeforeTurn.name.startsWith('screen_');
      _lastTurnWebSources = const [];
      _liveUserTranscript = '';
      _lastAssistantCaption = '';
      _displayAssistantText = '';
      _statusHint = null;
    });
    _scrollChatToBottom(force: true);
    _syncScreenShareOverlay(force: true);
    // Arm word-verified stop monitor while thinking so explicit spoken stop words
    // ("stop", "arrête", "annule", "cancel") work without ever cutting on room noise.
    if (NativeEngine.isMobile && !_muted && !_modalSheetOpen) {
      unawaited(widget.voiceOutput.startThinkingBargeIn(language: _voiceLocale));
    }

    // Speech-Triggered Single-Frame Capture with Smart Context Gating & Adaptive Auto-HD:
    // - In Live Screen Share, always inspects the latest screen frame unless the user is making
    //   a pure verbal correction/follow-up ("Non, c'est un triangle", "Pourquoi ?"), so thin
    //   S-Pen strokes or document scrolls are never missed.
    // - In Live Screen Share + Web Search ("Fais une recherche web sur le bug à l'écran"),
    //   automatically upgrades to HD Screen (1024px high) so stack traces/error codes read crisply!
    if (_hasLiveVisualStream &&
        _stagedVisionImage == null &&
        !_isPureSmallTalkGreeting(text)) {
      final isScreenCapture = _liveScreenActive;
      final shouldCaptureFrame = isScreenCapture
          ? (!_hasLiveVisualContext ||
              useWebSearch ||
              !VoiceVisionPolicy.isPureCorrectionOrFollowUp(text))
          : VoiceVisionPolicy.shouldCaptureFreshLiveFrame(
              text,
              hasVisualContext: _hasLiveVisualContext,
              sceneChanged: _liveSceneChangedSinceLastVisualTurn,
            );
      final nowMs = DateTime.now().millisecondsSinceEpoch;
      final cachedBytes = _preencodedLiveFrameBytes;
      final cachedAgeMs = nowMs - _preencodedLiveFrameAtMs;
      _preencodedLiveFrameBytes = null;
      _preencodedLiveFrameAtMs = 0;
      if (shouldCaptureFrame) {
        final visionProfile = isScreenCapture
            ? (useWebSearch
                  ? (
                      maxDim: VoiceVisionPolicy.screenHdMaxDim,
                      quality: VoiceVisionPolicy.screenHdQuality,
                      detail: VoiceVisionPolicy.screenHdDetail,
                      isHd: true,
                    )
                  : VoiceVisionPolicy.screenProfileForPrompt(text))
            : VoiceVisionPolicy.profileForPrompt(text);
        if (visionProfile.isHd && mounted) {
          setState(() {
            _statusHint = isScreenCapture
                ? context.tr(
                    'HD Screen · Reading document',
                    'Écran HD · Lecture du document',
                  )
                : context.tr(
                    'HD Vision · Reading fine details',
                    'Vision HD · Lecture fine',
                  );
          });
        }
        Uint8List? preencodedReuse;
        if (!visionProfile.isHd &&
            cachedBytes != null &&
            cachedBytes.isNotEmpty &&
            cachedAgeMs >= 0 &&
            cachedAgeMs <= 5000) {
          preencodedReuse = cachedBytes;
        } else if (!visionProfile.isHd &&
            _inFlightPreencodeFuture != null &&
            _inFlightPreencodeBytes != null &&
            (nowMs - _inFlightPreencodeAtMs) >= 0 &&
            (nowMs - _inFlightPreencodeAtMs) <= 5000) {
          // A fresh speech-onset frame is already being encoded on quanta_core:
          // await and reuse it instead of capturing a 2nd frame and paying 2x vision encode!
          final pendingBytes = _inFlightPreencodeBytes!;
          final okPre = await _inFlightPreencodeFuture!.catchError((Object _) => false);
          if (!mounted || _disposed || turnEpoch != _turnEpoch) return;
          if (okPre && pendingBytes.isNotEmpty) {
            preencodedReuse = pendingBytes;
            _preencodedLiveFrameBytes = null;
            _preencodedLiveFrameAtMs = 0;
          }
        }
        final Uint8List? liveJpeg = preencodedReuse ??
            (isScreenCapture
                ? await widget.liveScreen.captureFrame(
                    maxDim: visionProfile.maxDim,
                    quality: visionProfile.quality,
                  )
                : await widget.liveCamera.captureFrame(
                    maxDim: visionProfile.maxDim,
                    quality: visionProfile.quality,
                  ));
        if (!mounted || _disposed || turnEpoch != _turnEpoch) return;
        if (liveJpeg != null && liveJpeg.isNotEmpty) {
          try {
            final ts = DateTime.now().millisecondsSinceEpoch;
            final frameName = isScreenCapture
                ? (visionProfile.isHd ? 'screen_hd_$ts.jpg' : 'screen_$ts.jpg')
                : (visionProfile.isHd ? 'live_hd_$ts.jpg' : 'live_$ts.jpg');
            final frameAtt = QuantaAttachment.fromImageBytes(
              name: frameName,
              mime: 'image/jpeg',
              bytes: liveJpeg,
              fastVision: !visionProfile.isHd,
              visionDetail: visionProfile.detail,
              ephemeralLive: true,
            );
            widget.viewModel.addAttachment(frameAtt, prewarmMedia: false);
            _hasLiveVisualContext = true;
            _liveSceneChangedSinceLastVisualTurn = false;
            if (mounted) {
              setState(() {
                _lastTurnImageBytes = liveJpeg;
                _lastTurnImageIsHd = visionProfile.isHd;
                _lastTurnImageIsScreen = isScreenCapture;
              });
            }
          } catch (_) {}
        }
      }
    } else if (_stagedVisionImage != null) {
      // Adapt staged Voice PiP photo detail to the spoken question ("medium" for objects
      // vs "high" for reading labels/text/code) without re-encoding the JPEG bytes!
      final stagedIdx = _stagedVisionImageIndex;
      if (stagedIdx >= 0 && stagedIdx < widget.viewModel.attachments.length) {
        final staged = widget.viewModel.attachments[stagedIdx];
        final targetDetail = VoiceVisionPolicy.photoDetailForPrompt(text);
        if (staged.visionDetail != targetDetail && staged.bytes != null) {
          final updated = QuantaAttachment.fromImageBytes(
            name: staged.name,
            mime: staged.mime,
            bytes: staged.bytes!,
            fastVision: targetDetail != VoiceVisionPolicy.hdDetail,
            visionDetail: targetDetail,
            ephemeralLive: staged.ephemeralLive,
          );
          widget.viewModel.removeAttachmentAt(stagedIdx);
          widget.viewModel.addAttachment(updated, prewarmMedia: false);
        }
      }
    }

    // Optional Pi 5 `tarkhos-omni` 24 kHz PCM + Vision bridge path
    if (_hasOmniBridge) {
      final stagedIdx = _stagedVisionImageIndex;
      final stagedImg = stagedIdx >= 0
          ? widget.viewModel.attachments[stagedIdx]
          : null;
      try {
        final res = await _omniClient.sendTurn(
          rawUrl: widget.viewModel.omniVoiceUrl,
          prompt: text,
          languageTag: _voiceLocale,
          imageBytes: stagedImg?.bytes,
          imageMime: stagedImg?.mime ?? 'image/jpeg',
        );
        if (!mounted || _disposed || turnEpoch != _turnEpoch) return;
        final checkedOmni = LoopGuard.inspectGeneration(res.text);
        final safeOmniText = checkedOmni.loopDetected
            ? checkedOmni.trimmedText
            : res.text;
        if (stagedIdx >= 0 &&
            stagedIdx < widget.viewModel.attachments.length &&
            widget.viewModel.attachments[stagedIdx] == stagedImg) {
          widget.viewModel.removeAttachmentAt(stagedIdx);
        }
        widget.viewModel.recordExternalVoiceTurn(
          userText: text,
          assistantText: safeOmniText,
          image: stagedImg,
        );
        setState(() {
          _lastAssistantCaption = _cleanSpeechText(
            safeOmniText,
            language: _voiceLanguage,
            userPrompt: text,
          );
          _displayAssistantText = _formatDisplayText(
            safeOmniText,
            language: _voiceLanguage,
            userPrompt: text,
          );
          if (res.model != null && res.model!.isNotEmpty) {
            _omniRemoteModel = res.model;
          }
        });
        _scrollChatToBottom();
        if (res.pcm16 != null &&
            res.pcm16!.length >= 2 &&
            NativeEngine.isMobile) {
          _pendingUtterances = 1;
          setState(() {
            _phase = VoiceCallPhase.speaking;
            _audioLevel = 0.62;
          });
          final played = await widget.voiceOutput.playPcm(
            res.pcm16!,
            sampleRate: res.sampleRate,
          );
          if (!played && mounted) {
            _pendingUtterances = 0;
            _drainSpeakableSentences(_lastAssistantCaption, flushTail: true);
          }
        } else if (_lastAssistantCaption.isNotEmpty) {
          _drainSpeakableSentences(_lastAssistantCaption, flushTail: true);
        } else {
          setState(() {
            _phase = _muted ? VoiceCallPhase.muted : VoiceCallPhase.idle;
            _audioLevel = 0.0;
          });
        }
        return;
      } catch (_) {
        if (!mounted || _disposed || turnEpoch != _turnEpoch) return;
        if (!widget.viewModel.canSend) {
          setState(() {
            _phase = _muted ? VoiceCallPhase.muted : VoiceCallPhase.idle;
            _audioLevel = 0.0;
            _statusHint = context.tr(
              'Omni bridge unreachable. Load a local model or check the URL.',
              'Pont Omni inaccessible. Chargez un modèle local ou vérifiez l’adresse.',
            );
          });
          return;
        }
        // Seamless automatic fallback to 100% On-Device local model
        setState(() {
          _statusHint = context.tr(
            'Omni bridge unreachable, running locally.',
            'Pont Omni inaccessible, bascule en local.',
          );
        });
      }
    }

    // Ensure Vision is enabled automatically when a PiP photo is attached
    if (_stagedVisionImage != null &&
        widget.viewModel.visionStatus == VisionAvailability.availableOff) {
      await widget.viewModel.toggleVision();
      if (!mounted || _disposed || turnEpoch != _turnEpoch) return;
    }

    final isDocMode = _looksLikeFileOrDocRequest(text);
    _currentTurnIsDocMode = isDocMode;
    _lastTurnSavedRichContent = false;

    // Snapshot previous assistant message ID so pre-append notifyListeners()
    // cannot accidentally re-speak Turn N-1.
    _priorAssistantMsgId = null;
    final existingMsgs = widget.viewModel.messages;
    for (var i = existingMsgs.length - 1; i >= 0; i--) {
      if (existingMsgs[i].role == ChatRole.assistant) {
        _priorAssistantMsgId = existingMsgs[i].id;
        break;
      }
    }

    final replyLen = widget.viewModel.settings.replyLength;
    final voiceMaxTokens = isDocMode
        ? (widget.viewModel.settings.maxTokens < 1536
            ? 1536
            : widget.viewModel.settings.maxTokens)
        : replyLen.voiceMaxTokens(widget.viewModel.settings.maxTokens);

    // Keep position-0 system prompt invariant once a live conversation has
    // prior turns so mid-chat file/doc phrases never trigger a cache=0 wipe.
    final voicePrompt = _buildVoiceSystemPrompt(
      isDocMode: isDocMode && widget.viewModel.messages.isEmpty,
    );

    _waitingForTurn = true;
    // Unified ChatML + R3 Preemptible `open_media_prefix` KV Prewarm path:
    // Keeps 100% append-only KV prefix cache hits across turns (~270-350 ms TTFT,
    // 17-31 tok/s on Snapdragon 8 Gen 3), full multi-turn visual memory, and natural
    // acknowledgment of user corrections ("No, it's a graphic card") without `<unit>`
    // 7-token clipping or stubborn visual lock-in.
    final ok = await widget.viewModel.sendMessage(
      text,
      disableThink: _fastVoiceMode && !isDocMode,
      maxTokensOverride: voiceMaxTokens,
      responseLanguageOverride: _voiceLanguage,
      enforceResponseLanguageOverride: false,
      webSearchOverride: useWebSearch,
      allowDeepResearch: false,
      compactVoiceWeb: !isDocMode,
      extraSystemPrompt: voicePrompt,
      repeatPenaltyOverride: 1.12,
    );
    if (!mounted) return;
    if (!ok) {
      _waitingForTurn = false;
      if (NativeEngine.isMobile) {
        unawaited(widget.voiceOutput.stopBargeIn());
      }
      setState(() {
        _phase = _muted ? VoiceCallPhase.muted : VoiceCallPhase.idle;
        _statusHint = context.tr(
          'Load a model first to start talking.',
          'Chargez un modèle pour démarrer l’appel vocal.',
        );
      });
    }
  }

  void _onViewModelChanged() {
    if (!mounted) return;
    final vm = widget.viewModel;
    final loadingNow = vm.isLoading;
    final finishedLoading = _wasModelLoading && !loadingNow;
    _wasModelLoading = loadingNow;

    // Keep Live Vision & Screen Share cleanly synced if the user switched to a text-only model
    if (_liveVideoSession != null && !_supportsLiveVision) {
      unawaited(_stopLiveVideo());
    }
    if (_liveScreenActive && !_supportsLiveVision) {
      unawaited(_stopLiveScreen(reason: 'no_vision'));
    }
    if (!_supportsLiveVision && _stagedVisionImage != null) {
      final idx = _stagedVisionImageIndex;
      if (idx >= 0) {
        widget.viewModel.removeAttachmentAt(idx);
      }
    }
    if (loadingNow) {
      if (_waitingForTurn && !vm.isGenerating) {
        _waitingForTurn = false;
        _pendingUtterances = 0;
        _audioMutedForTurn = false;
        _softDucked = false;
      }
      if (_phase == VoiceCallPhase.thinking || _phase == VoiceCallPhase.speaking) {
        _phase = _muted ? VoiceCallPhase.muted : VoiceCallPhase.idle;
        _audioLevel = 0.0;
      }
      setState(() {});
      return;
    }
    if (finishedLoading) {
      if (vm.canSend) {
        _consecutiveEmptyOrError = 0;
        _statusHint = null;
        if (_phase == VoiceCallPhase.idle &&
            !_muted &&
            !_modalSheetOpen &&
            !_waitingForTurn &&
            NativeEngine.isMobile) {
          final epoch = ++_turnEpoch;
          Future<void>.delayed(const Duration(milliseconds: 180), () {
            if (mounted &&
                !_disposed &&
                !_modalSheetOpen &&
                epoch == _turnEpoch &&
                !_muted &&
                _phase == VoiceCallPhase.idle &&
                widget.viewModel.canSend &&
                !widget.viewModel.isGenerating) {
              unawaited(_startListening());
            }
          });
        }
      } else if (vm.engineError != null && vm.engineError!.isNotEmpty) {
        _statusHint = vm.engineError;
      }
    }
    if (!vm.canSend && !_hasOmniBridge && _activeSpeechId != null) {
      _silenceCommitTimer?.cancel();
      _activeSpeechId = null;
      _audioLevel = 0.0;
      _phase = _muted ? VoiceCallPhase.muted : VoiceCallPhase.idle;
      if (NativeEngine.isMobile) {
        unawaited(widget.speech.cancel().catchError((Object _) {}));
      }
    }

    if (!_waitingForTurn) {
      // Rebuild to reflect model switches, vision capability updates, or staged Vision PiP
      setState(() {});
      return;
    }

    final msgs = widget.viewModel.messages;
    if (msgs.isEmpty) return;

    ChatMessage? lastAssistant;
    for (var i = msgs.length - 1; i >= 0; i--) {
      if (msgs[i].role == ChatRole.assistant) {
        lastAssistant = msgs[i];
        break;
      }
    }
    if (lastAssistant == null) return;

    if (_trackedAssistantMsgId == null) {
      if (lastAssistant.id == _priorAssistantMsgId) {
        // Still waiting for the new streaming assistant turn to be appended
        return;
      }
      _trackedAssistantMsgId = lastAssistant.id;
      _spokenCharOffset = 0;
    } else if (_trackedAssistantMsgId != lastAssistant.id) {
      return;
    }

    final rawText = lastAssistant.text;
    final isErrorMsg = lastAssistant.isError;
    final hasRichContent =
        rawText.contains('```') || (_currentTurnIsDocMode && rawText.length >= 180) || rawText.length >= 380;
    final finished = !widget.viewModel.isGenerating && !lastAssistant.isStreaming;
    if (isErrorMsg) {
      final errDisplay = rawText.trim();
      if (errDisplay.isNotEmpty && errDisplay != _statusHint) {
        setState(() {
          _statusHint = errDisplay;
        });
      }
      if (finished) {
        _waitingForTurn = false;
        setState(() {
          _phase = _muted ? VoiceCallPhase.muted : VoiceCallPhase.idle;
          _audioLevel = 0.0;
        });
        _syncScreenShareOverlay(force: true);
      }
      return;
    }
    final activeUserPrompt =
        _lastTurnUser.isNotEmpty ? _lastTurnUser : _liveUserTranscript;
    var spokenSource = (_currentTurnIsDocMode || rawText.contains('```'))
        ? _extractSpokenIntro(
            rawText,
            language: _voiceLanguage,
            userPrompt: activeUserPrompt,
          )
        : _cleanSpeechText(
            rawText,
            language: _voiceLanguage,
            userPrompt: activeUserPrompt,
          );
    if (finished && spokenSource.isEmpty && hasRichContent) {
      spokenSource = _voiceLanguage == AppLanguage.fr
          ? 'C’est prêt, je l’ai enregistré dans le chat.'
          : 'Done, I saved it in your chat session.';
    }
    final displayText = _formatDisplayText(
      rawText,
      language: _voiceLanguage,
      userPrompt: activeUserPrompt,
    );
    final effectiveDisplay =
        displayText.isNotEmpty ? displayText : spokenSource;
    final incomingSources = lastAssistant.webSources;
    final sourcesChanged = incomingSources.length != _lastTurnWebSources.length ||
        (incomingSources.isNotEmpty &&
            _lastTurnWebSources.isNotEmpty &&
            incomingSources.first.url != _lastTurnWebSources.first.url);
    if (spokenSource != _lastAssistantCaption ||
        effectiveDisplay != _displayAssistantText ||
        hasRichContent != _lastTurnSavedRichContent ||
        sourcesChanged ||
        vm.isSearchingWeb) {
      setState(() {
        _lastAssistantCaption = spokenSource;
        _displayAssistantText = effectiveDisplay;
        _lastTurnSavedRichContent = hasRichContent;
        if (sourcesChanged) {
          _lastTurnWebSources = incomingSources;
        }
      });
      _scrollChatToBottom();
      _syncScreenShareOverlay(force: sourcesChanged || vm.isSearchingWeb);
    }

    if (!_audioMutedForTurn) {
      _drainSpeakableSentences(spokenSource, flushTail: finished);
    }

    if (finished) {
      _waitingForTurn = false;
      if (_pendingUtterances <= 0) {
        final doneEpoch = _turnEpoch;
        setState(() {
          _phase = _muted ? VoiceCallPhase.muted : VoiceCallPhase.idle;
          _audioLevel = 0.0;
        });
        _syncScreenShareOverlay(force: true);
        if (!_muted &&
            _consecutiveEmptyOrError < 3 &&
            (widget.viewModel.canSend || _hasOmniBridge) &&
            NativeEngine.isMobile) {
          final resumeDelayMs = _audioMutedForTurn ? 180 : 280;
          Future<void>.delayed(Duration(milliseconds: resumeDelayMs), () {
            if (mounted &&
                !_disposed &&
                doneEpoch == _turnEpoch &&
                !_muted &&
                _phase == VoiceCallPhase.idle &&
                !widget.viewModel.isGenerating) {
              unawaited(_startListening());
            }
          });
        }
      }
    }
  }

  void _drainSpeakableSentences(String fullText, {required bool flushTail}) {
    if (!NativeEngine.isMobile ||
        _audioMutedForTurn ||
        fullText.length <= _spokenCharOffset) {
      return;
    }
    final extracted = VoiceTtsChunker.extractChunks(
      fullText,
      spokenOffset: _spokenCharOffset,
      flushTail: flushTail,
    );
    _spokenCharOffset = extracted.nextOffset;
    for (final chunk in extracted.chunks) {
      _enqueueSpeak(chunk);
    }
  }

  void _enqueueSpeak(String chunk) {
    if (_audioMutedForTurn || _modalSheetOpen) return;
    final epoch = _turnEpoch;
    _pendingUtterances += 1;
    _queuedSpokenChunks.add(chunk);
    if (_phase != VoiceCallPhase.speaking) {
      setState(() {
        _phase = VoiceCallPhase.speaking;
        if (!_softDucked) {
          _audioLevel = 0.54;
        }
      });
      _syncScreenShareOverlay(force: true);
    }
    unawaited(
      widget.voiceOutput
          .speak(
            chunk,
            language: _voiceLocale,
            rate: 1.04,
            allowBargeIn: !_muted,
          )
          .then((ok) {
            if (!ok && mounted && !_disposed && epoch == _turnEpoch) {
              if (_queuedSpokenChunks.isNotEmpty) {
                _queuedSpokenChunks.removeLast();
              }
              if (_pendingUtterances > 0) _pendingUtterances -= 1;
              if (_pendingUtterances <= 0 && !widget.viewModel.isGenerating) {
                setState(() {
                  _phase = _muted ? VoiceCallPhase.muted : VoiceCallPhase.idle;
                  _audioLevel = 0.0;
                });
              }
            }
          }),
    );
  }

  static final RegExp _strayCjkRe = RegExp(
    r'[\u3000-\u303F\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\uFF00-\uFFEF]+',
  );
  static final RegExp _cjkMentionRe = RegExp(
    r'\b(chinois|chinese|mandarin|japonais|japanese|cor[eé]en|korean|kanji|hanzi)\b',
    caseSensitive: false,
  );
  static final RegExp _pureSmallTalkRe = RegExp(
    r'^[\s¡¿]*(ça va|ca va|comment ça va|bonjour|bonsoir|salut|coucou|merci( beaucoup)?|ok|okay|d’accord|d accord|oui|non|super|génial|parfait|hello|hi|hey|how are you|thanks|thank you|yes|no|hola|gracias)[\s?.!]*$',
    caseSensitive: false,
  );

  static bool _isPureSmallTalkGreeting(String text) =>
      text.trim().length <= 28 && _pureSmallTalkRe.hasMatch(text.trim());

  static String _cleanSpeechText(
    String raw, {
    AppLanguage? language,
    String userPrompt = '',
  }) {
    var cleaned = stripControlTokens(raw)
        .replaceAll(RegExp(r'<think>[\s\S]*?</think>', caseSensitive: false), ' ')
        .replaceAll(RegExp(r'```[\s\S]*?```'), ' ')
        .replaceAllMapped(RegExp(r'`([^`]*)`'), (m) => m[1] ?? '')
        .replaceAll(RegExp(r'\s*\[\d{1,2}\]'), '')
        .replaceAll(RegExp(r'[*_#~>|]+'), ' ');
    final isCjkLang = language == AppLanguage.zh ||
        language == AppLanguage.zhHant ||
        language == AppLanguage.ja ||
        language == AppLanguage.ko;
    if (!isCjkLang &&
        language != null &&
        !_strayCjkRe.hasMatch(userPrompt) &&
        !_cjkMentionRe.hasMatch(userPrompt)) {
      // Strip stray bilingual CJK token leaks (e.g. trailing Chinese char on French replies)
      cleaned = cleaned.replaceAll(_strayCjkRe, ' ');
    }
    return cleaned.replaceAll(RegExp(r'\s+'), ' ').trim();
  }

  /// Preserves readable paragraph line breaks for the live scrolling voice chat
  /// window while stripping `<think>` blocks, noisy markdown markers, and stray
  /// CJK token leaks.
  static String _formatDisplayText(
    String raw, {
    AppLanguage? language,
    String userPrompt = '',
  }) {
    var cleaned = stripControlTokens(raw)
        .replaceAll(RegExp(r'<think>[\s\S]*?</think>', caseSensitive: false), '')
        .replaceAll(RegExp(r'<think>[\s\S]*$', caseSensitive: false), '')
        .replaceAll(RegExp(r'\r\n?'), '\n')
        .replaceAllMapped(RegExp(r'\*\*([^*]+)\*\*'), (m) => m[1] ?? '')
        .replaceAllMapped(RegExp(r'`([^`]+)`'), (m) => m[1] ?? '')
        .replaceAll(RegExp(r'^[ \t]*#{1,6}\s*', multiLine: true), '')
        .replaceAll(RegExp(r'[ \t]{2,}'), ' ')
        .replaceAll(RegExp(r'\n{3,}'), '\n\n');
    final isCjkLang = language == AppLanguage.zh ||
        language == AppLanguage.zhHant ||
        language == AppLanguage.ja ||
        language == AppLanguage.ko;
    if (!isCjkLang &&
        language != null &&
        !_strayCjkRe.hasMatch(userPrompt) &&
        !_cjkMentionRe.hasMatch(userPrompt)) {
      cleaned = cleaned.replaceAll(_strayCjkRe, '');
    }
    return cleaned.trim();
  }

  /// For file/code/document turns, deterministically cap spoken output to the
  /// first paragraph/sentence before any code block so the spoken caption never
  /// shrinks mid-stream and TTS never reads raw code or tables aloud.
  static String _extractSpokenIntro(
    String raw, {
    AppLanguage? language,
    String userPrompt = '',
  }) {
    final withoutThink = raw.replaceAll(
      RegExp(r'<think>[\s\S]*?</think>', caseSensitive: false),
      ' ',
    );
    final fenceIdx = withoutThink.indexOf('```');
    var head = fenceIdx >= 0 ? withoutThink.substring(0, fenceIdx) : withoutThink;
    final paraBreak = head.indexOf('\n\n');
    if (paraBreak >= 0) {
      head = head.substring(0, paraBreak);
    } else {
      final lineBreak = head.indexOf('\n');
      if (lineBreak >= 24) {
        head = head.substring(0, lineBreak);
      }
    }
    final cleaned = _cleanSpeechText(
      head,
      language: language,
      userPrompt: userPrompt,
    );
    final sentenceEnd = RegExp(r'[.!?](?:\s+|$)').firstMatch(cleaned);
    if (sentenceEnd != null && sentenceEnd.end >= 16) {
      return cleaned.substring(0, sentenceEnd.end).trim();
    }
    if (cleaned.length <= 220) return cleaned;
    return '${cleaned.substring(0, 220).trimRight()}…';
  }

  /// Strictly explicit spoken web-search triggers across global languages.
  /// Normal conversational questions (e.g. weather, prices, news) NEVER trigger
  /// background web latency unless the user taps the Web pill OR explicitly asks
  /// for a web search ("fais une recherche web", "search the web", etc.).
  static final RegExp _webSearchIntentRe = RegExp(
    r'('
    r'\bfais[\s-]*(moi\s+)?(une\s+)?recherche\s+(web|sur\s+(le\s+web|internet|google)|en\s+ligne)\b|'
    r'\blances?\s+(une\s+)?recherche\s+(web|sur\s+(le\s+web|internet|google)|en\s+ligne)\b|'
    r'\brecherche(r)?\s+(web|sur\s+(le\s+web|internet|google)|en\s+ligne)\b|'
    r'\bcherche(r)?[\s-]*(moi\s+)?(sur\s+(le\s+web|internet|google)|en\s+ligne)\b|'
    r'\bregarde(r)?\s+(sur\s+(le\s+web|internet|google)|en\s+ligne)\b|'
    r'\bv[eé]rifie(r)?\s+(sur\s+(le\s+web|internet|google)|en\s+ligne)\b|'
    r'\btrouve(r)?[\s-]*(moi\s+)?(sur\s+(le\s+web|internet|google)|en\s+ligne)\b|'
    r'\b(do|run|make|perform)\s+(me\s+)?a\s+(web|internet|online)\s+(search|research)\b|'
    r'\b(do|run|make|perform)\s+(me\s+)?a\s+(search|research)\s+(web|online|on\s+the\s+web|on\s+the\s+internet|on\s+google)\b|'
    r'\b(search|research)\s+(the\s+|on\s+the\s+|on\s+)?(web|internet|online|google)\b|'
    r'\b(web|internet|online)\s+(search|research)\b|'
    r'\bresearch\s+web\b|'
    r'\blook\s+(it\s+|that\s+|this\s+)?up\s+(online|on\s+the\s+web|on\s+the\s+internet|on\s+google)\b|'
    r'\b(check|find)\s+(it\s+|that\s+|this\s+)?(online|on\s+the\s+web|on\s+the\s+internet|on\s+google)\b|'
    r'\bgoogle\s+(this|that|it|for)\b|'
    r'\bbusca(r)?\s+en\s+(internet|la\s+web|google)\b|'
    r'\bsuche?\s+im\s+(internet|web)\b|'
    r'\bcerca\s+su\s+(internet|google|web)\b|'
    r'\bpesquisa(r)?\s+na\s+(internet|web)\b|'
    r'网上搜索|搜索网页|上网搜|'
    r'ウェブ検索|ネットで検索|インターネットで検索|'
    r'웹\s*검색|인터넷\s*검색'
    r')',
    caseSensitive: false,
  );

  static final RegExp _fileOrDocIntentRe = RegExp(
    r'\b('
    r'(cr[eé]e|cr[eé]er|fais|g[eé]n[eè]re|[eé]cris|r[eé]dige)(-moi)?\s+(un|une|le|la|des)?\s*'
    r'(fichier|script|programme|code|page\s+html|rapport|document|tableau|e-?mail|mail|lettre|plan\s+d[eé]taill[eé])|'
    r'(create|write|save|generate|draft)\s+(a|an|me\s+a|the)?\s*'
    r'(file|script|code|html\s+page|report|document|markdown\s+table|email|letter)\b'
    r')',
    caseSensitive: false,
  );

  static bool _looksLikeWebSearchRequest(String text) =>
      _webSearchIntentRe.hasMatch(text);

  static bool _looksLikeFileOrDocRequest(String text) =>
      _fileOrDocIntentRe.hasMatch(text);

  Future<void> _openVisionPicker() async {
    if (_pickingVision) return;
    HapticFeedback.selectionClick();
    if (_liveVideoSession != null) {
      await _stopLiveVideo();
    }
    if (!_supportsLiveVision) {
      setState(() {
        _statusHint = context.tr(
          'Live Vision is available with native vision models (Qwen4-35B / MiniCPM-o 5.5) or the Pi 5 Omni bridge.',
          'La vision en direct est disponible avec les modèles vision natifs (Qwen4-35B / MiniCPM-o 5.5) ou le pont Pi 5 Omni.',
        );
      });
      return;
    }

    // Direct hook path for widget tests or custom integrations
    if (widget.onPickVisionImage != null) {
      _pickingVision = true;
      try {
        final att = await widget.onPickVisionImage!(ImageSource.camera);
        if (att != null && mounted) {
          _stageVisionAttachment(att);
        }
      } finally {
        _pickingVision = false;
      }
      return;
    }

    final source = await _withPausedMicForSheet(
      () => showModalBottomSheet<ImageSource>(
      context: context,
      showDragHandle: true,
      builder: (sheetCtx) {
        final theme = Theme.of(sheetCtx);
        final cs = theme.colorScheme;
        return SafeArea(
          child: Padding(
            padding: const EdgeInsets.fromLTRB(16, 4, 16, 20),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Padding(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 8,
                    vertical: 6,
                  ),
                  child: Text(
                    context.tr('Live Vision', 'Vision en direct'),
                    style: theme.textTheme.titleMedium?.copyWith(
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                ),
                ListTile(
                  key: const Key('voice_vision_pick_camera'),
                  leading: Icon(Icons.photo_camera_outlined, color: cs.onSurface),
                  title: Text(
                    context.tr('Take a photo', 'Prendre une photo'),
                  ),
                  subtitle: Text(
                    context.tr(
                      'Attach a live camera frame to your next spoken question',
                      'Joindre une photo à votre prochaine question vocale',
                    ),
                  ),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(14),
                  ),
                  onTap: () => Navigator.of(sheetCtx).pop(ImageSource.camera),
                ),
                ListTile(
                  key: const Key('voice_vision_pick_gallery'),
                  leading: Icon(
                    Icons.photo_library_outlined,
                    color: cs.onSurface,
                  ),
                  title: Text(
                    context.tr('Choose from gallery', 'Choisir dans la galerie'),
                  ),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(14),
                  ),
                  onTap: () => Navigator.of(sheetCtx).pop(ImageSource.gallery),
                ),
              ],
            ),
          ),
        );
      },
    ));

    if (source == null || !mounted) return;
    await _withPausedMicForSheet(() => _captureVisionImage(source));
  }

  Future<void> _captureVisionImage(ImageSource source) async {
    if (_pickingVision) return;
    _pickingVision = true;
    try {
      // Avoid double JPEG compression: cap extreme camera megapixels without
      // pre-quantizing quality, then let ImageCompressor run ONE clean EXIF pass.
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
          : 'image/jpeg';
      final prepared = await widget.viewModel.prepareCompressedImage(
        name: picked.name,
        fallbackMime: fallbackMime,
        rawBytes: rawBytes,
        maxDim: VoiceVisionPolicy.photoMaxDim,
        quality: VoiceVisionPolicy.photoQuality,
        visionDetail: VoiceVisionPolicy.photoFastDetail,
      );
      if (!mounted) return;
      _stageVisionAttachment(prepared.attachment);
    } on Exception catch (err) {
      if (!mounted) return;
      setState(() {
        _statusHint = err is FormatException
            ? err.message
            : context.tr(
                'Unable to capture image.',
                'Impossible de capturer l’image.',
              );
      });
    } finally {
      _pickingVision = false;
    }
  }

  String _buildVoiceSystemPrompt({required bool isDocMode}) {
    if (isDocMode) {
      return _voiceLanguage == AppLanguage.fr
          ? 'Tu es Tarkh, un assistant serviable. Écris d’abord UNE phrase courte en français confirmant que tu as créé le document dans le chat, puis à la ligne suivante donne le fichier ou code complet.'
          : 'You are Tarkh, a helpful assistant. First write ONE brief sentence confirming you created the requested file or document in the chat session, then on a new line output the complete file, code block, or document.';
    }
    // Keep position-0 system prompt 100% invariant across Voice / Camera / Screen Share
    // toggles so switching screen share ON or OFF mid-conversation NEVER invalidates the
    // multi-turn KV prefix cache!
    final replyLen = widget.viewModel.settings.replyLength;
    return switch (replyLen) {
      ReplyLength.short => _voiceLanguage == AppLanguage.fr
          ? 'Tu es Tarkh, un assistant serviable. Réponds brièvement en 1 à 2 phrases naturelles en français. Reste concentré sur le sujet et la dernière image ou capture d’écran (ignore la barre d’état et les icônes d’outils sauf si demandé) ; si l’utilisateur te corrige, accepte sa correction et reste sur le sujet.'
          : 'You are Tarkh, a helpful assistant. Give brief 1 to 2 sentence answers. Stay focused on the current topic and latest image or screen capture (ignore status bars and app toolbars unless asked); if the user corrects you, accept the correction and stay on topic.',
      ReplyLength.balanced => _voiceLanguage == AppLanguage.fr
          ? 'Tu es Tarkh, un assistant serviable. Réponds naturellement et clairement en français. Reste concentré sur le sujet et la dernière image ou capture d’écran (ignore la barre d’état et les icônes d’outils sauf si demandé) ; si l’utilisateur te corrige, accepte sa correction et reste sur le sujet.'
          : 'You are Tarkh, a helpful assistant. Answer naturally and clearly. Stay focused on the current topic and latest image or screen capture (ignore status bars and app toolbars unless asked); if the user corrects you, accept the correction and stay on topic.',
      ReplyLength.detailed => _voiceLanguage == AppLanguage.fr
          ? 'Tu es Tarkh, un assistant serviable. Donne des réponses claires et détaillées en français. Reste concentré sur le sujet et la dernière image ou capture d’écran (ignore la barre d’état et les icônes d’outils sauf si demandé) ; si l’utilisateur te corrige, accepte sa correction et reste sur le sujet.'
          : 'You are Tarkh, a helpful assistant. Give clear, thorough answers. Stay focused on the current topic and latest image or screen capture (ignore status bars and app toolbars unless asked); if the user corrects you, accept the correction and stay on topic.',
    };
  }

  void _stageVisionAttachment(QuantaAttachment attachment) {
    final existingIdx = _stagedVisionImageIndex;
    if (existingIdx >= 0) {
      widget.viewModel.removeAttachmentAt(existingIdx);
    }
    widget.viewModel.addAttachment(attachment, prewarmMedia: false);
    if (widget.viewModel.visionStatus == VisionAvailability.availableOff) {
      unawaited(widget.viewModel.toggleVision());
    }
    // Pre-encode manually attached PiP photo in background AND prewarm its open-media
    // ChatML KV prefix while the user speaks (~300-400 ms TTFT, 100% prefix cache hit!).
    final imgBytes = attachment.bytes;
    if (!_hasOmniBridge &&
        imgBytes != null &&
        imgBytes.isNotEmpty &&
        !widget.viewModel.isGenerating) {
      final detail = attachment.visionDetail ?? VoiceVisionPolicy.photoFastDetail;
      unawaited(() async {
        final cached = await widget.viewModel
            .preencodeVisionBytes(
              imgBytes,
              mime: attachment.mime,
              detail: detail,
            )
            .catchError((Object _) => false);
        if (!cached ||
            !mounted ||
            _disposed ||
            _waitingForTurn ||
            widget.viewModel.isGenerating ||
            !identical(_stagedVisionImage?.bytes, imgBytes)) {
          return;
        }
        await widget.viewModel
            .prewarmVoiceMediaFrame(
              imgBytes,
              extraSystemPrompt: _buildVoiceSystemPrompt(isDocMode: false),
              responseLanguage: _voiceLanguage,
              disableThink: _fastVoiceMode,
              mime: attachment.mime,
              detail: detail,
            )
            .catchError((Object _) => false);
      }());
    }
    HapticFeedback.lightImpact();
    setState(() {
      _statusHint = null;
    });
  }

  void _dismissStagedVision() {
    final idx = _stagedVisionImageIndex;
    if (idx < 0) return;
    HapticFeedback.selectionClick();
    widget.viewModel.removeAttachmentAt(idx);
    setState(() {});
  }

  void _onLiveCameraSceneStabilized(double delta) {
    if (delta >= 0.12 && _liveVideoSession != null) {
      _liveSceneChangedSinceLastVisualTurn = true;
    }
  }

  void _onLiveScreenSceneStabilized(double delta) {
    if (delta >= 0.03 && _liveScreenActive) {
      _liveSceneChangedSinceLastVisualTurn = true;
    }
  }

  void _onLiveScreenSceneChange(double delta) {
    if (delta >= 0.035 && _liveScreenActive) {
      _liveSceneChangedSinceLastVisualTurn = true;
    }
  }

  void _onLiveScreenStopped(String reason) {
    if (!mounted || _disposed) return;
    final wasActive = _liveScreenActive;
    _preencodedLiveFrameBytes = null;
    _preencodedLiveFrameAtMs = 0;
    _inFlightPreencodeFuture = null;
    _inFlightPreencodeBytes = null;
    _inFlightPreencodeAtMs = 0;
    _hasLiveVisualContext = false;
    _liveSceneChangedSinceLastVisualTurn = false;
    _preencodeTriggeredForSpeechId = -1;
    if (!wasActive) return;
    setState(() {
      _liveScreenActive = false;
      _liveScreenOverlayVisible = false;
      _statusHint = context.tr(
        'Screen share ended · Live voice continues',
        'Partage d’écran arrêté · Voix en direct active',
      );
    });
    _scrollChatToBottom(force: true);
  }

  void _onOverlayReturnToApp() {
    if (!mounted || _disposed) return;
    _scrollChatToBottom(force: true);
  }

  void _onOverlayMicOrInterrupt() {
    if (!mounted || _disposed) return;
    if (_phase == VoiceCallPhase.thinking || _phase == VoiceCallPhase.speaking) {
      _interruptAndListen();
    } else {
      _toggleMute();
    }
  }

  void _syncScreenShareOverlay({bool force = false}) {
    if (!_liveScreenActive || _disposed) return;
    final phaseStr = (_softDucked ? VoiceCallPhase.listening : _phase).name;
    final subtitle = _displayAssistantText.trim();
    final userTx = _liveUserTranscript.trim();
    final lang = _voiceLanguage.code.toLowerCase();
    final searchStatus = widget.viewModel.isSearchingWeb
        ? (widget.viewModel.webSearchStatus?.trim().isNotEmpty == true
              ? widget.viewModel.webSearchStatus!.trim()
              : (_voiceLanguage == AppLanguage.fr
                    ? 'Tarkh · Recherche web…'
                    : 'Tarkh · Searching web…'))
        : null;
    final overlaySources = <Map<String, String>>[
      for (var i = 0; i < _lastTurnWebSources.length && i < 4; i++)
        {
          'index': '${i + 1}',
          'domain': _lastTurnWebSources[i].domain,
          'title': _lastTurnWebSources[i].title,
          'url': _lastTurnWebSources[i].url,
        },
    ];
    final srcSig = overlaySources.map((s) => s['url']).join(',');
    final sig = '$phaseStr|$_muted|$lang|$subtitle|$userTx|${searchStatus ?? ''}|$srcSig';
    final nowMs = DateTime.now().millisecondsSinceEpoch;
    if (!force && sig == _lastOverlaySig && (nowMs - _lastOverlayPushMs) < 65) {
      return;
    }
    _lastOverlaySig = sig;
    _lastOverlayPushMs = nowMs;
    unawaited(
      widget.liveScreen.updateOverlay(
        phase: phaseStr,
        subtitle: subtitle,
        userTranscript: userTx,
        muted: _muted,
        audioLevel: _audioLevel,
        language: lang,
        searchStatus: searchStatus,
        sources: overlaySources,
      ),
    );
  }

  Future<String?> _showOverlayPermissionSheet() {
    return _withPausedMicForSheet(
      () => showQuantaModalSheet<String>(
        context: context,
        builder: (sheetCtx) {
          final theme = Theme.of(sheetCtx);
          final cs = theme.colorScheme;
          final qc = theme.extension<QuantaColors>()!;
          return SafeArea(
            top: false,
            child: Padding(
              key: const Key('voice_screen_overlay_sheet'),
              padding: const EdgeInsets.fromLTRB(20, 4, 20, 20),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  QuantaSheetHeader(
                    title: context.tr(
                      'Floating Tarkh overlay',
                      'Surcouche flottante Tarkh',
                    ),
                    subtitle: context.tr(
                      'Keep the mini Tarkh robot, quick controls and live subtitles visible while sharing another app.',
                      'Affiche le mini robot Tarkh, 2 raccourcis et les sous-titres en direct au-dessus de vos autres apps.',
                    ),
                    closeTooltip: context.tr('Close', 'Fermer'),
                  ),
                  const SizedBox(height: 14),
                  Container(
                    padding: const EdgeInsets.all(12),
                    decoration: BoxDecoration(
                      color: qc.surfaceElevated,
                      borderRadius: BorderRadius.circular(14),
                      border: Border.all(color: qc.border),
                    ),
                    child: Row(
                      children: [
                        Icon(
                          Icons.picture_in_picture_alt_rounded,
                          size: 20,
                          color: cs.onSurface,
                        ),
                        const SizedBox(width: 10),
                        Expanded(
                          child: Text(
                            context.tr(
                              'Takes under 20% of the screen, drags vertically out of the way, and returns to Tarkh in one tap.',
                              'Occupe moins de 20 % de l’écran, se déplace en hauteur et revient dans Tarkh en un toucher.',
                            ),
                            style: theme.textTheme.bodySmall?.copyWith(
                              color: qc.mutedText,
                              height: 1.38,
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 16),
                  FilledButton(
                    key: const Key('voice_screen_allow_overlay_button'),
                    onPressed: () => Navigator.of(sheetCtx).pop('allow'),
                    style: FilledButton.styleFrom(
                      backgroundColor: cs.onSurface,
                      foregroundColor: cs.surface,
                      padding: const EdgeInsets.symmetric(vertical: 13),
                    ),
                    child: Text(
                      context.tr(
                        'Allow floating overlay',
                        'Autoriser la surcouche',
                      ),
                      style: const TextStyle(fontWeight: FontWeight.w700),
                    ),
                  ),
                  const SizedBox(height: 8),
                  OutlinedButton(
                    key: const Key('voice_screen_skip_overlay_button'),
                    onPressed: () => Navigator.of(sheetCtx).pop('skip'),
                    style: OutlinedButton.styleFrom(
                      padding: const EdgeInsets.symmetric(vertical: 12),
                    ),
                    child: Text(
                      context.tr(
                        'Continue without overlay',
                        'Continuer sans surcouche',
                      ),
                    ),
                  ),
                ],
              ),
            ),
          );
        },
      ),
    );
  }

  Future<void> _toggleLiveScreen() async {
    if (_startingLiveScreen) return;
    HapticFeedback.selectionClick();
    if (_liveScreenActive) {
      await _stopLiveScreen();
      return;
    }
    if (!_supportsLiveVision) {
      setState(() {
        _statusHint = context.tr(
          'This model has no Vision module loaded. Enable Vision on Qwen4 or MiniCPM-o 5.5 first.',
          'Ce modèle n’a pas de module Vision chargé. Activez Vision sur Qwen4 ou MiniCPM-o 5.5 d’abord.',
        );
      });
      return;
    }
    if (_liveVideoSession != null) {
      await _stopLiveVideo();
    }
    _startingLiveScreen = true;
    try {
      if (widget.viewModel.visionStatus == VisionAvailability.availableOff) {
        unawaited(widget.viewModel.toggleVision());
      }
      var hasOverlay = await widget.liveScreen.canDrawOverlays();
      if (!mounted || _disposed) return;
      if (!hasOverlay) {
        final choice = await _showOverlayPermissionSheet();
        if (!mounted || _disposed || choice == null) return;
        if (choice == 'allow') {
          hasOverlay = await widget.liveScreen.requestOverlayPermission();
          if (!mounted || _disposed) return;
        }
      }

      // Pause active STT cleanly while Android's system screen-share dialog is displayed.
      final hadActiveSpeech = _activeSpeechId != null;
      if (hadActiveSpeech) {
        _silenceCommitTimer?.cancel();
        _activeSpeechId = null;
        if (NativeEngine.isMobile) {
          unawaited(widget.speech.cancel().catchError((Object _) {}));
        }
      }

      final session = await widget.liveScreen.start(
        minimizeToBackground: true,
        language: _voiceLanguage.code.toLowerCase(),
      );
      if (!mounted || _disposed) {
        await widget.liveScreen.stop(reason: 'disposed');
        return;
      }
      if (session == null) {
        setState(() {
          _statusHint = context.tr(
            'Unable to start live screen sharing.',
            'Impossible de démarrer le partage d’écran.',
          );
        });
        return;
      }

      _preencodedLiveFrameBytes = null;
      _preencodedLiveFrameAtMs = 0;
      _inFlightPreencodeFuture = null;
      _inFlightPreencodeBytes = null;
      _inFlightPreencodeAtMs = 0;
      _hasLiveVisualContext = false;
      _liveSceneChangedSinceLastVisualTurn = true;
      _preencodeTriggeredForSpeechId = -1;
      setState(() {
        _liveScreenActive = true;
        _liveScreenOverlayVisible = session.overlayVisible || hasOverlay;
        _statusHint = context.tr(
          'Screen sharing live · Speak naturally over any app.',
          'Partage d’écran en direct · Parlez au-dessus de vos apps.',
        );
      });
      _syncScreenShareOverlay(force: true);
      unawaited(_warmLiveVisionEncoder());
      if (NativeEngine.isMobile &&
          !_muted &&
          _activeSpeechId == null &&
          !_waitingForTurn &&
          (widget.viewModel.canSend || _hasOmniBridge)) {
        unawaited(_startListening());
      }
    } on PlatformException catch (err) {
      if (!mounted) return;
      setState(() {
        _statusHint = err.message ??
            context.tr(
              'Screen share permission cancelled.',
              'Partage d’écran annulé.',
            );
      });
    } catch (_) {
      if (!mounted) return;
      setState(() {
        _statusHint = context.tr(
          'Unable to start live screen sharing.',
          'Impossible de démarrer le partage d’écran.',
        );
      });
    } finally {
      _startingLiveScreen = false;
    }
  }

  Future<void> _stopLiveScreen({String reason = 'user'}) async {
    _preencodedLiveFrameBytes = null;
    _preencodedLiveFrameAtMs = 0;
    _inFlightPreencodeFuture = null;
    _inFlightPreencodeBytes = null;
    _inFlightPreencodeAtMs = 0;
    _hasLiveVisualContext = false;
    _liveSceneChangedSinceLastVisualTurn = false;
    _preencodeTriggeredForSpeechId = -1;
    final wasActive = _liveScreenActive;
    if (wasActive && mounted) {
      HapticFeedback.selectionClick();
      setState(() {
        _liveScreenActive = false;
        _liveScreenOverlayVisible = false;
        _statusHint = context.tr(
          'Screen share off · Live voice continues',
          'Partage d’écran coupé · Voix en direct active',
        );
      });
      _scrollChatToBottom(force: true);
    } else {
      _liveScreenActive = false;
      _liveScreenOverlayVisible = false;
    }
    await widget.liveScreen.stop(reason: reason);
  }

  /// Captures ONE compressed frame at speech onset while the user is speaking and CPU
  /// is idle, pre-encoding it into quanta_core's LRU Vision Cache so spoken-turn ViT
  /// latency drops to 0.0 ms [CACHE HIT] on turn commit!
  Future<void> _speculativelyPreencodeLiveFrame(int speechId) async {
    if (_preencodingLiveFrame || _hasOmniBridge || !NativeEngine.isMobile) {
      return;
    }
    _preencodingLiveFrame = true;
    try {
      await Future<void>.delayed(const Duration(milliseconds: 120));
      final nowAfterDelay = DateTime.now().millisecondsSinceEpoch;
      if (!mounted ||
          _disposed ||
          !_hasLiveVisualStream ||
          _activeSpeechId != speechId ||
          _phase != VoiceCallPhase.listening ||
          _waitingForTurn ||
          widget.viewModel.isGenerating ||
          (nowAfterDelay - _lastVoiceActivityMs) > 220) {
        return;
      }
      final isScreen = _liveScreenActive;
      final bytes = isScreen
          ? await widget.liveScreen.captureFrame(
              maxDim: VoiceVisionPolicy.screenMaxDim,
              quality: VoiceVisionPolicy.screenQuality,
            )
          : await widget.liveCamera.captureFrame(
              maxDim: VoiceVisionPolicy.fastMaxDim,
              quality: VoiceVisionPolicy.fastQuality,
            );
      if (bytes == null ||
          bytes.isEmpty ||
          !mounted ||
          _disposed ||
          !_hasLiveVisualStream ||
          _waitingForTurn ||
          widget.viewModel.isGenerating) {
        return;
      }
      // Only run lightweight ViT pre-encode (0 MoE reads) during active speech so
      // we get 0.0 ms Vision [CACHE HIT] at commit without starving Whisper STT or thrashing
      // MoE experts in RAM via concurrent 40-layer LLM prefill!
      _inFlightPreencodeBytes = bytes;
      _inFlightPreencodeAtMs = DateTime.now().millisecondsSinceEpoch;
      final future = widget.viewModel.preencodeVisionBytes(
        bytes,
        detail: isScreen
            ? VoiceVisionPolicy.screenDetail
            : VoiceVisionPolicy.fastDetail,
      );
      _inFlightPreencodeFuture = future;
      final cached = await future;
      if (cached && mounted && !_disposed && _hasLiveVisualStream) {
        _preencodedLiveFrameBytes = bytes;
        _preencodedLiveFrameAtMs = DateTime.now().millisecondsSinceEpoch;
      }
    } catch (_) {
      // Best-effort speculative pre-encode only; commit falls back cleanly.
    } finally {
      _preencodingLiveFrame = false;
      _inFlightPreencodeFuture = null;
      _inFlightPreencodeBytes = null;
      _inFlightPreencodeAtMs = 0;
    }
  }

  /// One-shot background warm-up when Live Camera or Live Screen Share opens: loads
  /// lazy mmproj weights (~568 MiB) and (on empty chats only) prewarms the voice prompt.
  Future<void> _warmLiveVisionEncoder() async {
    if (_hasOmniBridge || !NativeEngine.isMobile) return;
    await Future<void>.delayed(const Duration(milliseconds: 350));
    if (!mounted ||
        _disposed ||
        !_hasLiveVisualStream ||
        _waitingForTurn ||
        widget.viewModel.isGenerating) {
      return;
    }
    try {
      final bytes = _liveScreenActive
          ? await widget.liveScreen.captureFrame(
              maxDim: 224,
              quality: 72,
            )
          : await widget.liveCamera.captureFrame(
              maxDim: 224,
              quality: 72,
            );
      if (bytes == null ||
          bytes.isEmpty ||
          !mounted ||
          _disposed ||
          !_hasLiveVisualStream ||
          _waitingForTurn ||
          widget.viewModel.isGenerating) {
        return;
      }
      await widget.viewModel.preencodeVisionBytes(
        bytes,
        detail: 'ultra_low',
      );
      // Only prewarm the bare system prompt when the conversation is empty; never wipe
      // an existing multi-turn KV prefix cache when the user toggles Live Vision mid-chat!
      if (mounted &&
          !_disposed &&
          !_waitingForTurn &&
          !widget.viewModel.isGenerating &&
          widget.viewModel.messages.isEmpty) {
        await widget.viewModel.prewarmLiveSession(
          systemPrompt: _buildVoiceSystemPrompt(isDocMode: false),
          responseLanguage: _voiceLanguage,
          disableThink: _fastVoiceMode,
        );
      }
    } catch (_) {
      // Best-effort warm-up only; Turn 1 still works identically if skipped.
    }
  }

  void _onLiveCameraSceneChange(double delta) {
    if (delta >= 0.12 && _liveVideoSession != null) {
      _liveSceneChangedSinceLastVisualTurn = true;
    }
    if (!mounted ||
        _disposed ||
        !_liveVideoAutoWatch ||
        _liveVideoSession == null ||
        _muted ||
        _modalSheetOpen ||
        _waitingForTurn ||
        widget.viewModel.isGenerating) {
      return;
    }
    if (_phase != VoiceCallPhase.listening && _phase != VoiceCallPhase.idle) {
      return;
    }
    // Never interrupt the user if they have already started speaking
    if (_liveUserTranscript.trim().isNotEmpty) return;
    final nowMs = DateTime.now().millisecondsSinceEpoch;
    if (nowMs - _lastAutoWatchAtMs < 7500) return;
    if (!widget.viewModel.canSend && !_hasOmniBridge) return;
    _lastAutoWatchAtMs = nowMs;

    _silenceCommitTimer?.cancel();
    if (_activeSpeechId != null) {
      _activeSpeechId = null;
      unawaited(widget.speech.cancel().catchError((Object _) {}));
    }
    final watchPrompt = _voiceLanguage == AppLanguage.fr
        ? 'Un nouvel objet ou ingrédient vient d’apparaître devant la caméra en direct. Dis-moi en une phrase courte et utile ce que tu vois.'
        : 'A new object or ingredient just appeared in the live camera feed. Briefly describe what you see in one concise, helpful sentence.';
    setState(() {
      _liveUserTranscript = context.tr(
        'Live video · New scene detected',
        'Vidéo en direct · Nouvel objet détecté',
      );
    });
    unawaited(_dispatchSpokenTurn(watchPrompt));
  }

  Future<void> _toggleLiveVideo() async {
    if (_startingLiveVideo) return;
    HapticFeedback.selectionClick();
    if (_liveVideoSession != null) {
      await _stopLiveVideo();
      return;
    }
    if (_liveScreenActive) {
      await _stopLiveScreen(reason: 'camera_switch');
    }
    if (!_supportsLiveVision) {
      setState(() {
        _statusHint = context.tr(
          'Live Vision is available with native vision models (Qwen4-35B / MiniCPM-o 5.5) or the Pi 5 Omni bridge.',
          'La vision en direct est disponible avec les modèles vision natifs (Qwen4-35B / MiniCPM-o 5.5) ou le pont Pi 5 Omni.',
        );
      });
      return;
    }
    if (!NativeEngine.isMobile) {
      setState(() {
        _statusHint = context.tr(
          'Live video streaming is available on Android and iPhone.',
          'La vidéo en direct est disponible sur Android et iPhone.',
        );
      });
      return;
    }
    _startingLiveVideo = true;
    try {
      if (widget.viewModel.visionStatus == VisionAvailability.availableOff) {
        unawaited(widget.viewModel.toggleVision());
      }
      final session = await widget.liveCamera.start(facing: 'back');
      if (!mounted || _disposed) {
        await widget.liveCamera.stop();
        return;
      }
      if (session == null) {
        setState(() {
          _statusHint = context.tr(
            'Unable to start live camera.',
            'Impossible de démarrer la caméra en direct.',
          );
        });
        return;
      }
      _hasLiveVisualContext = false;
      _liveSceneChangedSinceLastVisualTurn = false;
      setState(() {
        _liveVideoSession = session;
        _liveVideoAutoWatch = false;
        _videoCaptionsVisible = true;
        _statusHint = context.tr(
          'Live video active · Speak to capture instantly.',
          'Vidéo en direct active · Parlez pour analyser l’image en direct.',
        );
      });
      unawaited(_warmLiveVisionEncoder());
    } on PlatformException catch (err) {
      if (!mounted) return;
      setState(() {
        _statusHint = err.message ??
            context.tr(
              'Camera permission required for live video.',
              'Autorisation caméra requise pour la vidéo en direct.',
            );
      });
    } catch (_) {
      if (!mounted) return;
      setState(() {
        _statusHint = context.tr(
          'Unable to start live camera.',
          'Impossible de démarrer la caméra en direct.',
        );
      });
    } finally {
      _startingLiveVideo = false;
    }
  }

  Future<void> _switchLiveCamera() async {
    if (_startingLiveVideo || _liveVideoSession == null) return;
    HapticFeedback.selectionClick();
    _startingLiveVideo = true;
    _preencodedLiveFrameBytes = null;
    _preencodedLiveFrameAtMs = 0;
    _hasLiveVisualContext = false;
    _liveSceneChangedSinceLastVisualTurn = true;
    try {
      final next = await widget.liveCamera.switchCamera();
      if (!mounted || _disposed) return;
      if (next != null) {
        setState(() => _liveVideoSession = next);
      }
    } catch (_) {
      // Keep current session state on error
    } finally {
      _startingLiveVideo = false;
    }
  }

  Future<void> _stopLiveVideo() async {
    _liveVideoAutoWatch = false;
    _preencodedLiveFrameBytes = null;
    _preencodedLiveFrameAtMs = 0;
    _inFlightPreencodeFuture = null;
    _inFlightPreencodeBytes = null;
    _inFlightPreencodeAtMs = 0;
    _hasLiveVisualContext = false;
    _liveSceneChangedSinceLastVisualTurn = false;
    _preencodeTriggeredForSpeechId = -1;
    final wasVideoActive = _liveVideoSession != null;
    if (wasVideoActive && mounted) {
      HapticFeedback.selectionClick();
      setState(() {
        _liveVideoSession = null;
        _statusHint = context.tr(
          'Camera off · Live voice continues',
          'Caméra coupée · Conversation vocale en cours',
        );
      });
      _scrollChatToBottom(force: true);
    } else {
      _liveVideoSession = null;
    }
    if (NativeEngine.isMobile) {
      await widget.liveCamera.stop();
    }
    // Intentionally keep vision_cache_ & KV prefix warm while the live voice
    // call continues so follow-up spoken turns referencing recent camera frames
    // stay 0.0 ms [CACHE HIT] with zero re-encode stall! (dispose() unloads
    // vision cache cleanly when the call ends, and mmproj auto-unloads after TTL.)
  }

  Future<void> _toggleSpeakerphone() async {
    HapticFeedback.selectionClick();
    final next = !_speakerOn;
    setState(() {
      _speakerOn = next;
      _statusHint = next
          ? context.tr('Loudspeaker ON', 'Haut-parleur activé')
          : context.tr('Earpiece mode', 'Mode combiné');
    });
    if (NativeEngine.isMobile) {
      final applied = await widget.voiceOutput.setSpeakerphone(next);
      if (mounted && !_disposed && applied != _speakerOn) {
        setState(() => _speakerOn = applied);
      }
    }
  }

  void _toggleAutoWatch() {
    HapticFeedback.selectionClick();
    setState(() {
      _liveVideoAutoWatch = !_liveVideoAutoWatch;
      _lastAutoWatchAtMs = 0;
      _statusHint = _liveVideoAutoWatch
          ? context.tr(
              'Auto-watch ON · Scans automatically when the scene changes.',
              'Suivi auto ON · Analyse automatiquement quand la scène change.',
            )
          : context.tr(
              'Speech-synced video · Captures live frame when you speak.',
              'Vidéo synchronisée à la voix · Capture en direct quand vous parlez.',
            );
    });
  }

  Future<void> _showOmniBridgeModal() {
    return showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      showDragHandle: true,
      builder: (sheetCtx) => _OmniBridgeSheet(
        initialUrl: widget.viewModel.omniVoiceUrl,
        omniClient: _omniClient,
        onSave: (url) async {
          await widget.viewModel.setOmniVoiceUrl(url);
          if (mounted && url.trim().isEmpty) {
            setState(() => _omniRemoteModel = null);
          }
        },
      ),
    );
  }

  /// Cuts spoken voice output immediately (< 15 ms) while keeping the LLM
  /// response streaming and scrolling smoothly on screen so the user can read it.
  void _stopAudioKeepText({String byWord = ''}) {
    HapticFeedback.lightImpact();
    _audioMutedForTurn = true;
    _softDucked = false;
    _pendingUtterances = 0;
    _queuedSpokenChunks.clear();
    if (NativeEngine.isMobile) {
      unawaited(widget.voiceOutput.stop());
    }
    final stillGenerating = widget.viewModel.isGenerating || _waitingForTurn;
    final wordTag = byWord.trim().isNotEmpty ? ' ("${byWord.trim()}")' : '';
    setState(() {
      _audioLevel = 0.0;
      if (_phase == VoiceCallPhase.speaking) {
        _phase = stillGenerating
            ? VoiceCallPhase.thinking
            : (_muted ? VoiceCallPhase.muted : VoiceCallPhase.idle);
      }
      _statusHint = stillGenerating
          ? context.tr(
              'Audio stopped$wordTag · Reading live reply',
              'Son coupé$wordTag · La réponse défile à l’écran',
            )
          : context.tr(
              'Audio stopped$wordTag',
              'Son coupé$wordTag',
            );
    });
    _syncScreenShareOverlay(force: true);
    if (!stillGenerating &&
        !_muted &&
        !_modalSheetOpen &&
        (widget.viewModel.canSend || _hasOmniBridge) &&
        NativeEngine.isMobile) {
      final epoch = ++_turnEpoch;
      Future<void>.delayed(const Duration(milliseconds: 140), () {
        if (mounted &&
            !_disposed &&
            !_modalSheetOpen &&
            epoch == _turnEpoch &&
            !_muted &&
            _phase == VoiceCallPhase.idle &&
            !widget.viewModel.isGenerating) {
          unawaited(_startListening());
        }
      });
    }
  }

  /// Graceful Gemini-Live additive context continuation after soft-duck capture:
  /// - If the AI was still thinking / early-generating, merges the prior user prompt
  ///   with the new addition cleanly and regenerates one coherent response.
  /// - If the AI already spoke a meaningful partial reply, preserves that spoken
  ///   portion cleanly in history and appends the new utterance as the next turn.
  void _handleAdditiveContinuation(String rawAddition) {
    final addition = rawAddition.trim();
    if (addition.isEmpty) {
      setState(() {
        _softDucked = false;
        _liveUserTranscript = '';
      });
      if (NativeEngine.isMobile) {
        unawaited(widget.voiceOutput.setDucking(false));
      }
      return;
    }

    HapticFeedback.lightImpact();
    _silenceCommitTimer?.cancel();
    _consecutiveEmptyOrError = 0;
    final spokenSoFar = _actuallySpokenBuf.toString().trim();
    final displayedSoFar = _displayAssistantText.trim();
    final wasEarlyOrThinking = _phase == VoiceCallPhase.thinking ||
        (spokenSoFar.length < 40 && displayedSoFar.length < 60);

    _waitingForTurn = false;
    _pendingUtterances = 0;
    _softDucked = false;
    _audioMutedForTurn = false;
    _activeSpeechId = null;
    _queuedSpokenChunks.clear();
    _actuallySpokenBuf.clear();
    widget.viewModel.stopGeneration();
    if (NativeEngine.isMobile) {
      unawaited(widget.voiceOutput.stop());
      unawaited(widget.speech.cancel().catchError((Object _) {}));
    }

    if (wasEarlyOrThinking && _lastTurnUser.trim().isNotEmpty) {
      final prevPrompt =
          widget.viewModel.discardLastTurnForAdditiveMerge(
            preserveEphemeralLive: !_hasLiveVisualStream,
          ) ??
          _lastTurnUser.trim();
      final isPivot = VoiceContinuationHelper.isCorrectionOrPivot(addition);
      final nextPrompt = isPivot
          ? addition
          : VoiceContinuationHelper.mergeAdditivePrompt(prevPrompt, addition);
      setState(() {
        _lastTurnUser = '';
        _displayAssistantText = '';
        _lastAssistantCaption = '';
        _liveUserTranscript = '';
        _statusHint = isPivot
            ? context.tr(
                'Interrupted · Answering new question',
                'Interrompu · Nouvelle question en cours',
              )
            : context.tr(
                'Context added · Updating reply',
                'Contexte ajouté · Réponse mise à jour',
              );
      });
      unawaited(_dispatchSpokenTurn(nextPrompt));
      return;
    }

    // Meaningful partial reply already spoken: preserve spoken portion cleanly
    // in conversation history and append the new user turn right on top.
    final keptSpoken = spokenSoFar.length >= 24 ? spokenSoFar : displayedSoFar;
    widget.viewModel.markLastAssistantInterruptedAt(keptSpoken);
    final markedDisplay = (keptSpoken.isNotEmpty &&
            displayedSoFar.length > keptSpoken.length + 12)
        ? '$keptSpoken ...'
        : displayedSoFar;
    setState(() {
      if (markedDisplay.isNotEmpty) {
        _displayAssistantText = markedDisplay;
        _lastAssistantCaption = keptSpoken;
      }
      _liveUserTranscript = '';
    });
    unawaited(_dispatchSpokenTurn(addition));
  }

  void _interruptAndListen({bool fromVoiceBargeIn = false, String byWord = ''}) {
    HapticFeedback.lightImpact();
    _silenceCommitTimer?.cancel();
    _consecutiveEmptyOrError = 0;
    final epoch = ++_turnEpoch;
    _waitingForTurn = false;
    _pendingUtterances = 0;
    _softDucked = false;
    _audioMutedForTurn = false;
    _activeSpeechId = null;
    _queuedSpokenChunks.clear();
    _actuallySpokenBuf.clear();
    widget.viewModel.stopGeneration();
    unawaited(widget.voiceOutput.stop());
    unawaited(widget.speech.cancel().catchError((Object _) {}));
    final wordTag = byWord.trim().isNotEmpty ? ' ("${byWord.trim()}")' : '';
    setState(() {
      _muted = false;
      _phase = VoiceCallPhase.idle;
      _audioLevel = 0.0;
      _liveUserTranscript = '';
      _statusHint = fromVoiceBargeIn
          ? context.tr(
              'Interrupted$wordTag · Listening...',
              'Interrompu$wordTag · À l’écoute...',
            )
          : null;
    });
    _syncScreenShareOverlay(force: true);
    if (NativeEngine.isMobile) {
      Future<void>.delayed(const Duration(milliseconds: 25), () {
        if (mounted && !_disposed && !_muted && epoch == _turnEpoch) {
          unawaited(_startListening());
        }
      });
    }
  }

  void _handleAvatarTap() {
    HapticFeedback.selectionClick();
    _consecutiveEmptyOrError = 0;
    if (_phase == VoiceCallPhase.speaking ||
        _phase == VoiceCallPhase.thinking) {
      _interruptAndListen();
      return;
    }
    if (_muted) {
      _turnEpoch += 1;
      setState(() {
        _muted = false;
        _phase = VoiceCallPhase.idle;
        _statusHint = null;
      });
      unawaited(_startListening());
      return;
    }
    if (_phase == VoiceCallPhase.listening) {
      if (_liveUserTranscript.trim().isNotEmpty) {
        unawaited(_stopListening());
      } else {
        // Fresh restart of continuous mic session if STT stalled quietly
        _interruptAndListen();
      }
    } else {
      _turnEpoch += 1;
      unawaited(_startListening());
    }
  }

  /// Strictly mutes/unmutes ONLY the user's microphone: NEVER stops the active
  /// prompt generation and NEVER cuts the assistant's spoken audio!
  void _toggleMute() {
    HapticFeedback.selectionClick();
    final nextMuted = !_muted;
    _silenceCommitTimer?.cancel();
    final activelyGenerating =
        widget.viewModel.isGenerating || widget.viewModel.isSearchingWeb;
    final activelySpeaking =
        _phase == VoiceCallPhase.speaking && _pendingUtterances > 0;
    final activelyThinking =
        _phase == VoiceCallPhase.thinking &&
        (activelyGenerating || _waitingForTurn);
    final isBusy = activelyGenerating || activelySpeaking || activelyThinking;
    setState(() {
      _muted = nextMuted;
      if (nextMuted) {
        if (!isBusy) {
          _phase = VoiceCallPhase.muted;
          _audioLevel = 0.0;
        }
        _statusHint = isBusy
            ? context.tr(
                'Mic muted · Reply continues',
                'Micro coupé · La réponse continue',
              )
            : null;
      } else {
        _consecutiveEmptyOrError = 0;
        if (!isBusy) {
          // Self-heal any stale waiting/thinking phase when no request is actually active
          _waitingForTurn = false;
          if (_phase == VoiceCallPhase.muted ||
              _phase == VoiceCallPhase.thinking ||
              _phase == VoiceCallPhase.speaking) {
            _phase = VoiceCallPhase.idle;
            _audioLevel = 0.0;
          }
        }
        _statusHint = null;
      }
    });
    _syncScreenShareOverlay(force: true);
    if (nextMuted) {
      _activeSpeechId = null;
      if (NativeEngine.isMobile) {
        unawaited(widget.voiceOutput.stopBargeIn().catchError((Object _) {}));
        unawaited(widget.speech.cancel().catchError((Object _) {}));
      }
    } else if (!isBusy) {
      unawaited(_startListening());
    } else if (activelyThinking && NativeEngine.isMobile && !_modalSheetOpen) {
      // Re-arm voice barge-in monitor when unmuting mid-thinking
      unawaited(
        widget.voiceOutput
            .startThinkingBargeIn(language: _voiceLocale)
            .catchError((Object _) => false),
      );
    }
  }

  String _formatClock(int seconds) {
    final m = (seconds ~/ 60).toString().padLeft(2, '0');
    final s = (seconds % 60).toString().padLeft(2, '0');
    return '$m:$s';
  }

  String _shortModelLabel() {
    if (_hasOmniBridge) {
      return _omniRemoteModel?.isNotEmpty == true
          ? _omniRemoteModel!
          : 'MiniCPM-o 5.5';
    }
    final raw = widget.viewModel.announcedModel.trim();
    if (raw.isEmpty) {
      return context.tr('No model', 'Aucun modèle');
    }
    return raw.length > 22 ? '${raw.substring(0, 21)}…' : raw;
  }

  String _phaseLabel(BuildContext context) {
    final model = _shortModelLabel();
    if (widget.viewModel.isLoading) {
      return context.tr(
        'Loading $model...',
        'Chargement de $model...',
      );
    }
    if (_softDucked) {
      return _liveUserTranscript.isNotEmpty
          ? context.tr(
              'Listening · Adding context...',
              'À l’écoute · Ajout de contexte...',
            )
          : context.tr(
              'Listening · Audio softly lowered',
              'À l’écoute · Son atténué',
            );
    }
    if (_phase == VoiceCallPhase.thinking && widget.viewModel.isSearchingWeb) {
      return widget.viewModel.webSearchStatus ??
          context.tr('Searching the web...', 'Recherche web en cours...');
    }
    return switch (_phase) {
      VoiceCallPhase.listening => _liveUserTranscript.isNotEmpty
          ? context.tr(
              'Listening · Speak or tap Send',
              'En écoute · Parlez ou Envoyer',
            )
          : context.tr(
              'Listening live',
              'Écoute en direct',
            ),
      VoiceCallPhase.thinking => context.tr(
        'Thinking...',
        'Réflexion...',
      ),
      VoiceCallPhase.speaking => _hasOmniBridge
          ? context.tr(
              'Speaking · Omni Voice',
              'Parle · Voix Omni',
            )
          : (_voicePack.installed && _supertonicSupportsActiveLang)
              ? context.tr(
                  'Speaking · ${_voicePack.activePreset.name}',
                  'Parle · ${_voicePack.activePreset.name}',
                )
              : context.tr(
                  'Speaking · Local',
                  'Parle · Local',
                ),
      VoiceCallPhase.muted => context.tr(
        'Mic muted · Tap mic to speak',
        'Micro coupé · Appuyez sur le micro',
      ),
      VoiceCallPhase.idle =>
        (widget.viewModel.canSend || _hasOmniBridge)
            ? context.tr(
                'Tap robot to speak',
                'Appuyez sur le robot pour parler',
              )
            : context.tr(
                'Select a model above to start',
                'Choisissez un modèle ci-dessus pour démarrer',
              ),
    };
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final cs = theme.colorScheme;
    final qc = theme.extension<QuantaColors>()!;
    final isDark = theme.brightness == Brightness.dark;
    final stagedImage = _stagedVisionImage;

    final statusDotColor = switch (_softDucked ? VoiceCallPhase.listening : _phase) {
      VoiceCallPhase.muted => const Color(0xFFEF4444),
      VoiceCallPhase.thinking => const Color(0xFFF59E0B),
      _ => (widget.viewModel.canSend || _hasOmniBridge)
          ? const Color(0xFF22C55E)
          : qc.mutedText,
    };

    return PopScope(
      // Pressing system Back while Live Camera is open turns off ONLY the camera
      // and returns smoothly to audio Live Voice without hanging up the call.
      canPop: _liveVideoSession == null,
      onPopInvokedWithResult: (didPop, _) {
        if (!didPop && _liveVideoSession != null) {
          unawaited(_stopLiveVideo());
        }
      },
      child: AnimatedSwitcher(
        duration: const Duration(milliseconds: 280),
        reverseDuration: const Duration(milliseconds: 260),
        switchInCurve: Curves.easeOutCubic,
        switchOutCurve: Curves.easeInCubic,
        transitionBuilder: (child, animation) {
          final scale = Tween<double>(begin: 0.975, end: 1.0).animate(
            CurvedAnimation(parent: animation, curve: Curves.easeOutCubic),
          );
          return FadeTransition(
            opacity: animation,
            child: ScaleTransition(scale: scale, child: child),
          );
        },
        child: _liveVideoSession != null
            ? KeyedSubtree(
                key: const ValueKey('voice_video_mode'),
                child: _buildFullScreenVideoScaffold(
                  context: context,
                  theme: theme,
                  session: _liveVideoSession!,
                  statusDotColor: statusDotColor,
                ),
              )
            : KeyedSubtree(
                key: const ValueKey('voice_audio_mode'),
                child: _buildAudioVoiceScaffold(
                  context: context,
                  theme: theme,
                  cs: cs,
                  qc: qc,
                  isDark: isDark,
                  stagedImage: stagedImage,
                  statusDotColor: statusDotColor,
                ),
              ),
      ),
    );
  }

  Widget _buildSpeakerIconButton(
    BuildContext context,
    ColorScheme cs,
    QuantaColors qc,
  ) {
    return IconButton(
      key: const Key('voice_call_speaker_pill'),
      padding: EdgeInsets.zero,
      constraints: const BoxConstraints(minWidth: 44, minHeight: 44),
      tooltip: _speakerOn
          ? context.tr(
              'Loudspeaker ON · Tap for earpiece',
              'Haut-parleur activé · Passer au combiné',
            )
          : context.tr(
              'Earpiece mode · Tap for loudspeaker',
              'Mode combiné · Passer en haut-parleur',
            ),
      onPressed: _toggleSpeakerphone,
      icon: Icon(
        _speakerOn ? Icons.volume_up_rounded : Icons.phone_in_talk_rounded,
        size: 21,
        color: _speakerOn ? cs.onSurface : qc.mutedText,
      ),
    );
  }

  Widget _buildOptionsIconButton(
    BuildContext context,
    ColorScheme cs,
    QuantaColors qc,
  ) {
    final hasActiveBadge = _voiceWebSearch || _hasOmniBridge;
    return IconButton(
      key: const Key('voice_call_options_button'),
      padding: EdgeInsets.zero,
      constraints: const BoxConstraints(minWidth: 44, minHeight: 44),
      tooltip: context.tr('Voice options', 'Options vocales'),
      onPressed: _openVoiceOptionsSheet,
      icon: Stack(
        clipBehavior: Clip.none,
        children: [
          Icon(Icons.tune_rounded, size: 21, color: cs.onSurface),
          if (hasActiveBadge)
            Positioned(
              top: -2,
              right: -2,
              child: Container(
                width: 7,
                height: 7,
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  color: qc.ok,
                ),
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildAudioVoiceScaffold({
    required BuildContext context,
    required ThemeData theme,
    required ColorScheme cs,
    required QuantaColors qc,
    required bool isDark,
    required QuantaAttachment? stagedImage,
    required Color statusDotColor,
  }) {
    final scaffoldBg = theme.scaffoldBackgroundColor;
    final hairline = isDark
        ? const Color(0xFF1F232C)
        : const Color(0xFFE8EAEF);
    final cardBg = isDark
        ? const Color(0xFF13161D)
        : const Color(0xFFFDFEFE);
    final userPillBg = isDark
        ? const Color(0xFF1A2229)
        : const Color(0xFFEEF4F3);

    return Scaffold(
      backgroundColor: scaffoldBg,
      body: SafeArea(
        child: LayoutBuilder(
          builder: (context, constraints) {
            final compact = constraints.maxHeight < 680;
            final isCompactTop = constraints.maxWidth < 640;
            // Keep the 3D Tarkh Robot positioned cleanly high near the top bar so
            // the live scrollable chat window below gets generous reading height.
            final avatarSize = compact ? 116.0 : 146.0;
            final canSilenceAudioOnly = _phase == VoiceCallPhase.speaking ||
                (_waitingForTurn && !_audioMutedForTurn);
            final hasAnyChatContent = _voiceSessionHistory.isNotEmpty ||
                _lastTurnUser.isNotEmpty ||
                _liveUserTranscript.isNotEmpty ||
                _softDucked ||
                _displayAssistantText.isNotEmpty ||
                _lastTurnWebSources.isNotEmpty ||
                widget.viewModel.isSearchingWeb;
            final userFontSize = compact ? 15.0 : 16.5;
            final assistantFontSize = compact ? 16.0 : 18.5;

            return Column(
              children: [
                // 1. Clean Swiss-Minimalist Header Bar (100% ISO with classic Chat)
                Container(
                  decoration: BoxDecoration(
                    border: Border(
                      bottom: BorderSide(
                        color: qc.border.withValues(alpha: 0.55),
                        width: 0.6,
                      ),
                    ),
                  ),
                  child: isCompactTop
                      ? Column(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Padding(
                              padding: const EdgeInsets.fromLTRB(4, 2, 6, 2),
                              child: Row(
                                children: [
                                  IconButton(
                                    key: const Key('voice_call_close_top'),
                                    padding: EdgeInsets.zero,
                                    constraints: const BoxConstraints(
                                      minWidth: 44,
                                      minHeight: 44,
                                    ),
                                    tooltip: context.tr(
                                      'Back to chat',
                                      'Retour au chat',
                                    ),
                                    onPressed: () =>
                                        Navigator.of(context).pop(),
                                    icon: Icon(
                                      Icons.chevron_left_rounded,
                                      size: 26,
                                      color: cs.onSurface,
                                    ),
                                  ),
                                  Expanded(
                                    child: Row(
                                      children: [
                                        Flexible(
                                          child: Text(
                                            'Tarkh Voice',
                                            maxLines: 1,
                                            overflow: TextOverflow.ellipsis,
                                            style: TextStyle(
                                              fontSize: 15.5,
                                              fontWeight: FontWeight.w700,
                                              letterSpacing: -0.35,
                                              color: cs.onSurface,
                                            ),
                                          ),
                                        ),
                                        const SizedBox(width: 8),
                                        Text(
                                          _formatClock(_elapsedSec),
                                          key: const Key('voice_call_clock'),
                                          style: theme.textTheme.labelMedium
                                              ?.copyWith(
                                            fontFeatures: const [
                                              FontFeature.tabularFigures(),
                                            ],
                                            fontWeight: FontWeight.w600,
                                            color: qc.mutedText,
                                            letterSpacing: 0.2,
                                          ),
                                        ),
                                      ],
                                    ),
                                  ),
                                  _buildSpeakerIconButton(context, cs, qc),
                                  _buildOptionsIconButton(context, cs, qc),
                                ],
                              ),
                            ),
                            Padding(
                              padding: const EdgeInsets.fromLTRB(12, 2, 12, 8),
                              child: TarkhModelSelectorPill(
                                viewModel: widget.viewModel,
                                fullWidth: true,
                                onTap: _openModelSwitcher,
                              ),
                            ),
                          ],
                        )
                      : Padding(
                          padding: const EdgeInsets.fromLTRB(6, 4, 10, 6),
                          child: Row(
                            children: [
                              IconButton(
                                key: const Key('voice_call_close_top'),
                                padding: EdgeInsets.zero,
                                constraints: const BoxConstraints(
                                  minWidth: 44,
                                  minHeight: 44,
                                ),
                                tooltip: context.tr(
                                  'Back to chat',
                                  'Retour au chat',
                                ),
                                onPressed: () => Navigator.of(context).pop(),
                                icon: Icon(
                                  Icons.chevron_left_rounded,
                                  size: 26,
                                  color: cs.onSurface,
                                ),
                              ),
                              Text(
                                'Tarkh Voice',
                                style: TextStyle(
                                  fontSize: 15.5,
                                  fontWeight: FontWeight.w700,
                                  letterSpacing: -0.35,
                                  color: cs.onSurface,
                                ),
                              ),
                              const SizedBox(width: 12),
                              Expanded(
                                child: Align(
                                  alignment: AlignmentDirectional.centerStart,
                                  child: ConstrainedBox(
                                    constraints: const BoxConstraints(
                                      maxWidth: 380,
                                    ),
                                    child: TarkhModelSelectorPill(
                                      viewModel: widget.viewModel,
                                      fullWidth: false,
                                      onTap: _openModelSwitcher,
                                    ),
                                  ),
                                ),
                              ),
                              const SizedBox(width: 8),
                              Text(
                                _formatClock(_elapsedSec),
                                key: const Key('voice_call_clock'),
                                style: theme.textTheme.labelMedium?.copyWith(
                                  fontFeatures: const [
                                    FontFeature.tabularFigures(),
                                  ],
                                  fontWeight: FontWeight.w600,
                                  color: qc.mutedText,
                                  letterSpacing: 0.2,
                                ),
                              ),
                              const SizedBox(width: 4),
                              _buildSpeakerIconButton(context, cs, qc),
                              _buildOptionsIconButton(context, cs, qc),
                            ],
                          ),
                        ),
                ),

                // 2. Elevated 3D Tarkh Robot Stage (positioned high right below header)
                Padding(
                  padding: EdgeInsets.fromLTRB(16, compact ? 2 : 4, 16, 4),
                  child: Stack(
                    alignment: Alignment.topCenter,
                    children: [
                      Column(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Semantics(
                            button: true,
                            label: _phaseLabel(context),
                            child: SpectralAvatar3D(
                              key: const Key('voice_call_avatar_3d'),
                              style: VoiceAvatarStyle.spectralOrb,
                              phase: _softDucked
                                  ? VoiceCallPhase.listening
                                  : _phase,
                              level: _audioLevel,
                              size: avatarSize,
                              isSeeing: _liveVideoSession != null ||
                                  _liveScreenActive ||
                                  stagedImage != null,
                              onTap: _handleAvatarTap,
                            ),
                          ),
                          const SizedBox(height: 2),
                          Padding(
                            padding: const EdgeInsets.symmetric(horizontal: 20),
                            child: Text(
                              _phaseLabel(context),
                              key: const Key('voice_call_phase_label'),
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              textAlign: TextAlign.center,
                              style: theme.textTheme.labelMedium?.copyWith(
                                fontWeight: FontWeight.w600,
                                color: qc.mutedText,
                                letterSpacing: 0.1,
                              ),
                            ),
                          ),
                          if (_statusHint != null &&
                              _statusHint!.isNotEmpty) ...[
                            const SizedBox(height: 2),
                            Padding(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 20,
                              ),
                              child: Text(
                                _statusHint!,
                                maxLines: 2,
                                overflow: TextOverflow.ellipsis,
                                textAlign: TextAlign.center,
                                style: theme.textTheme.labelSmall?.copyWith(
                                  color: qc.warn,
                                ),
                              ),
                            ),
                          ],
                        ],
                      ),

                      if (stagedImage != null && stagedImage.bytes != null)
                        Positioned(
                          top: 2,
                          right: 0,
                          child: _VisionPipCard(
                            bytes: stagedImage.bytes!,
                            isDark: isDark,
                            onDismiss: _dismissStagedVision,
                          ),
                        ),
                    ],
                  ),
                ),

                // 2b. Compact Active Screen Share Strip (Minimize back to other app or Stop)
                if (_liveScreenActive)
                  Padding(
                    padding: const EdgeInsets.fromLTRB(14, 2, 14, 4),
                    child: Container(
                      key: const Key('voice_screen_share_banner'),
                      padding: const EdgeInsets.fromLTRB(12, 7, 8, 7),
                      decoration: BoxDecoration(
                        color: isDark
                            ? const Color(0xFF13221E)
                            : const Color(0xFFECFDF5),
                        borderRadius: BorderRadius.circular(14),
                        border: Border.all(
                          color: const Color(0xFF10B981)
                              .withValues(alpha: isDark ? 0.55 : 0.42),
                        ),
                      ),
                      child: Row(
                        children: [
                          const Icon(
                            Icons.screen_share_rounded,
                            size: 16,
                            color: Color(0xFF10B981),
                          ),
                          const SizedBox(width: 8),
                          Expanded(
                            child: Text(
                              _liveScreenOverlayVisible
                                  ? context.tr(
                                      'Screen sharing live',
                                      'Partage d’écran actif',
                                    )
                                  : context.tr(
                                      'Screen live (notification)',
                                      'Écran en direct',
                                    ),
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: theme.textTheme.labelMedium?.copyWith(
                                fontWeight: FontWeight.w700,
                                color: isDark
                                    ? const Color(0xFF6EE7B7)
                                    : const Color(0xFF065F46),
                              ),
                            ),
                          ),
                          const SizedBox(width: 6),
                          InkWell(
                            key: const Key('voice_screen_minimize_button'),
                            borderRadius: BorderRadius.circular(99),
                            onTap: () {
                              HapticFeedback.selectionClick();
                              unawaited(widget.liveScreen.minimizeApp());
                            },
                            child: Container(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 9,
                                vertical: 5,
                              ),
                              decoration: BoxDecoration(
                                color: cs.onSurface,
                                borderRadius: BorderRadius.circular(99),
                              ),
                              child: Text(
                                context.tr('Minimize', 'Réduire'),
                                style: TextStyle(
                                  fontSize: 11.5,
                                  fontWeight: FontWeight.w700,
                                  color: cs.surface,
                                ),
                              ),
                            ),
                          ),
                          const SizedBox(width: 6),
                          InkWell(
                            key: const Key('voice_screen_stop_button'),
                            borderRadius: BorderRadius.circular(99),
                            onTap: () => unawaited(_stopLiveScreen()),
                            child: Container(
                              padding: const EdgeInsets.symmetric(
                                horizontal: 9,
                                vertical: 5,
                              ),
                              decoration: BoxDecoration(
                                color: const Color(0xFFDF3B34)
                                    .withValues(alpha: isDark ? 0.25 : 0.12),
                                borderRadius: BorderRadius.circular(99),
                                border: Border.all(
                                  color: const Color(0xFFDF3B34)
                                      .withValues(alpha: 0.45),
                                ),
                              ),
                              child: Text(
                                context.tr('Stop', 'Arrêter'),
                                style: const TextStyle(
                                  fontSize: 11.5,
                                  fontWeight: FontWeight.w700,
                                  color: Color(0xFFDF3B34),
                                ),
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),

                // 3. Generous, Smoothly Scrollable Live Chat Window (large readable text + 1-tap audio silence)
                Expanded(
                  child: Padding(
                    padding: const EdgeInsets.fromLTRB(14, 4, 14, 8),
                    child: Container(
                      key: const Key('voice_live_caption_card'),
                      width: double.infinity,
                      decoration: BoxDecoration(
                        color: cardBg,
                        borderRadius: BorderRadius.circular(20),
                        border: Border.all(color: hairline),
                        boxShadow: isDark
                            ? const []
                            : [
                                BoxShadow(
                                  color: Colors.black.withValues(alpha: 0.04),
                                  blurRadius: 16,
                                  offset: const Offset(0, 6),
                                ),
                              ],
                      ),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          // Compact Live Chat Header with 1-tap "Cut Audio Only" pill
                          Container(
                            padding: const EdgeInsets.fromLTRB(14, 8, 10, 7),
                            decoration: BoxDecoration(
                              border: Border(
                                bottom: BorderSide(
                                  color: hairline.withValues(alpha: 0.85),
                                ),
                              ),
                            ),
                            child: Row(
                              children: [
                                Container(
                                  width: 7,
                                  height: 7,
                                  decoration: BoxDecoration(
                                    shape: BoxShape.circle,
                                    color: statusDotColor,
                                  ),
                                ),
                                const SizedBox(width: 7),
                                Expanded(
                                  child: Text(
                                    _audioMutedForTurn
                                        ? context.tr(
                                            'Audio muted · Reading reply',
                                            'Son coupé · Lecture du texte',
                                          )
                                        : context.tr(
                                            'Live conversation',
                                            'Conversation en direct',
                                          ),
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    style: theme.textTheme.labelSmall?.copyWith(
                                      fontWeight: FontWeight.w700,
                                      color: qc.mutedText,
                                      letterSpacing: 0.15,
                                    ),
                                  ),
                                ),
                                if (canSilenceAudioOnly)
                                  InkWell(
                                    key: const Key(
                                      'voice_stop_audio_only_button',
                                    ),
                                    borderRadius: BorderRadius.circular(99),
                                    onTap: _stopAudioKeepText,
                                    child: Container(
                                      padding: const EdgeInsets.symmetric(
                                        horizontal: 10,
                                        vertical: 4,
                                      ),
                                      decoration: BoxDecoration(
                                        color: const Color(0xFFEF4444)
                                            .withValues(
                                          alpha: isDark ? 0.22 : 0.11,
                                        ),
                                        borderRadius: BorderRadius.circular(99),
                                        border: Border.all(
                                          color: const Color(0xFFEF4444)
                                              .withValues(alpha: 0.45),
                                        ),
                                      ),
                                      child: Row(
                                        mainAxisSize: MainAxisSize.min,
                                        children: [
                                          const Icon(
                                            Icons.volume_off_rounded,
                                            size: 14,
                                            color: Color(0xFFEF4444),
                                          ),
                                          const SizedBox(width: 4),
                                          Text(
                                            context.tr(
                                              'Mute audio',
                                              'Couper le son',
                                            ),
                                            style: theme.textTheme.labelSmall
                                                ?.copyWith(
                                              fontWeight: FontWeight.w700,
                                              color: const Color(0xFFEF4444),
                                            ),
                                          ),
                                        ],
                                      ),
                                    ),
                                  ),
                              ],
                            ),
                          ),
                          // Smooth Scrollable Conversation Feed
                          Expanded(
                            child: NotificationListener<ScrollNotification>(
                              onNotification: (notification) {
                                if (notification
                                        is UserScrollNotification ||
                                    notification is ScrollUpdateNotification) {
                                  final m = notification.metrics;
                                  final distFromBottom =
                                      m.maxScrollExtent - m.pixels;
                                  if (distFromBottom > 32) {
                                    _autoFollowChat = false;
                                  } else if (distFromBottom < 20) {
                                    _autoFollowChat = true;
                                  }
                                }
                                return false;
                              },
                              child: Scrollbar(
                                controller: _chatScrollController,
                                thumbVisibility: hasAnyChatContent,
                                interactive: true,
                                radius: const Radius.circular(99),
                                child: SingleChildScrollView(
                                  key: const Key('voice_chat_scroll_view'),
                                  controller: _chatScrollController,
                                  physics: const BouncingScrollPhysics(
                                    parent: AlwaysScrollableScrollPhysics(),
                                  ),
                                  padding: const EdgeInsets.fromLTRB(
                                    14,
                                    12,
                                    14,
                                    14,
                                  ),
                                  child: Column(
                                    crossAxisAlignment:
                                        CrossAxisAlignment.start,
                                    children: [
                                      for (final turn
                                          in _voiceSessionHistory) ...[
                                        Container(
                                          width: double.infinity,
                                          padding: const EdgeInsets.symmetric(
                                            horizontal: 12,
                                            vertical: 9,
                                          ),
                                          decoration: BoxDecoration(
                                            color: userPillBg.withValues(
                                              alpha: 0.72,
                                            ),
                                            borderRadius:
                                                BorderRadius.circular(13),
                                          ),
                                          child: Column(
                                            crossAxisAlignment:
                                                CrossAxisAlignment.start,
                                            mainAxisSize: MainAxisSize.min,
                                            children: [
                                              if (turn.imageBytes != null &&
                                                  turn.imageBytes!
                                                      .isNotEmpty) ...[
                                                _buildVoiceMediaThumbnail(
                                                  turn.imageBytes!,
                                                  isHd: turn.isHd,
                                                  isScreen: turn.isScreen,
                                                  isDark: isDark,
                                                  hairline: hairline,
                                                ),
                                                if (turn.user.isNotEmpty)
                                                  const SizedBox(height: 8),
                                              ],
                                              if (turn.user.isNotEmpty)
                                                Text(
                                                  turn.user,
                                                  style: TextStyle(
                                                    fontSize: userFontSize,
                                                    fontWeight: FontWeight.w600,
                                                    color: cs.onSurface
                                                        .withValues(
                                                      alpha: 0.82,
                                                    ),
                                                    height: 1.38,
                                                  ),
                                                ),
                                            ],
                                          ),
                                        ),
                                        const SizedBox(height: 8),
                                        Text(
                                          turn.assistant,
                                          style: TextStyle(
                                            fontSize: assistantFontSize,
                                            fontWeight: FontWeight.w400,
                                            color: isDark
                                                ? const Color(0xFFD6DAE4)
                                                : const Color(0xFF282E38),
                                            height: 1.46,
                                          ),
                                        ),
                                        if (turn.webSources.isNotEmpty) ...[
                                          const SizedBox(height: 8),
                                          _buildVoiceWebSourcesRow(
                                            turn.webSources,
                                            isDark: isDark,
                                            cs: cs,
                                            qc: qc,
                                          ),
                                        ],
                                        Padding(
                                          padding: const EdgeInsets.symmetric(
                                            vertical: 12,
                                          ),
                                          child: Divider(
                                            height: 1,
                                            color: hairline.withValues(
                                              alpha: 0.7,
                                            ),
                                          ),
                                        ),
                                      ],
                                      if (_lastTurnUser.isNotEmpty ||
                                          (_lastTurnImageBytes != null &&
                                              _lastTurnImageBytes!.isNotEmpty))
                                        Container(
                                          width: double.infinity,
                                          padding: const EdgeInsets.symmetric(
                                            horizontal: 12,
                                            vertical: 10,
                                          ),
                                          decoration: BoxDecoration(
                                            color: userPillBg,
                                            borderRadius:
                                                BorderRadius.circular(13),
                                          ),
                                          child: Column(
                                            crossAxisAlignment:
                                                CrossAxisAlignment.start,
                                            mainAxisSize: MainAxisSize.min,
                                            children: [
                                              if (_lastTurnImageBytes != null &&
                                                  _lastTurnImageBytes!
                                                      .isNotEmpty) ...[
                                                _buildVoiceMediaThumbnail(
                                                  _lastTurnImageBytes!,
                                                  isHd: _lastTurnImageIsHd,
                                                  isScreen: _lastTurnImageIsScreen,
                                                  isDark: isDark,
                                                  hairline: hairline,
                                                ),
                                                if (_lastTurnUser.isNotEmpty)
                                                  const SizedBox(height: 8),
                                              ],
                                              if (_lastTurnUser.isNotEmpty)
                                                Text(
                                                  _lastTurnUser,
                                                  style: TextStyle(
                                                    fontSize: userFontSize,
                                                    fontWeight: FontWeight.w600,
                                                    color: cs.onSurface,
                                                    height: 1.38,
                                                  ),
                                                ),
                                            ],
                                          ),
                                        ),
                                      if (_lastTurnUser.isNotEmpty &&
                                          _displayAssistantText.isNotEmpty)
                                        const SizedBox(height: 10),
                                      if (_displayAssistantText.isNotEmpty)
                                        SelectableText(
                                          _displayAssistantText,
                                          style: TextStyle(
                                            fontSize: assistantFontSize,
                                            fontWeight: FontWeight.w400,
                                            color: isDark
                                                ? const Color(0xFFF2F4F9)
                                                : const Color(0xFF141820),
                                            height: 1.48,
                                          ),
                                        ),
                                      if (widget.viewModel.isSearchingWeb) ...[
                                        const SizedBox(height: 8),
                                        Container(
                                          key: const Key('voice_live_web_status_pill'),
                                          padding: const EdgeInsets.symmetric(
                                            horizontal: 10,
                                            vertical: 6,
                                          ),
                                          decoration: BoxDecoration(
                                            color: qc.surfaceElevated,
                                            borderRadius: BorderRadius.circular(99),
                                            border: Border.all(
                                              color: const Color(0xFF10B981)
                                                  .withValues(alpha: 0.45),
                                            ),
                                          ),
                                          child: Row(
                                            mainAxisSize: MainAxisSize.min,
                                            children: [
                                              const Icon(
                                                Icons.language_rounded,
                                                size: 14,
                                                color: Color(0xFF10B981),
                                              ),
                                              const SizedBox(width: 6),
                                              Flexible(
                                                child: Text(
                                                  widget.viewModel.webSearchStatus ??
                                                      context.tr(
                                                        'Searching the web…',
                                                        'Recherche web en cours…',
                                                      ),
                                                  maxLines: 1,
                                                  overflow: TextOverflow.ellipsis,
                                                  style: theme.textTheme.labelSmall
                                                      ?.copyWith(
                                                    fontWeight: FontWeight.w700,
                                                    color: cs.onSurface,
                                                  ),
                                                ),
                                              ),
                                            ],
                                          ),
                                        ),
                                      ],
                                      if (_lastTurnWebSources.isNotEmpty) ...[
                                        const SizedBox(height: 10),
                                        _buildVoiceWebSourcesRow(
                                          _lastTurnWebSources,
                                          isDark: isDark,
                                          cs: cs,
                                          qc: qc,
                                        ),
                                      ],
                                      if (_liveUserTranscript.isNotEmpty ||
                                          _softDucked ||
                                          (_phase == VoiceCallPhase.listening &&
                                              hasAnyChatContent)) ...[
                                        if (_lastTurnUser.isNotEmpty ||
                                            _displayAssistantText.isNotEmpty)
                                          const SizedBox(height: 12),
                                        AnimatedContainer(
                                          key: const Key(
                                            'voice_live_user_bubble',
                                          ),
                                          duration: const Duration(
                                            milliseconds: 140,
                                          ),
                                          curve: Curves.easeOutCubic,
                                          width: double.infinity,
                                          padding: const EdgeInsets.symmetric(
                                            horizontal: 12,
                                            vertical: 10,
                                          ),
                                          decoration: BoxDecoration(
                                            color: userPillBg,
                                            borderRadius:
                                                BorderRadius.circular(14),
                                            border: Border.all(
                                              color: const Color(0xFF10B981)
                                                  .withValues(
                                                alpha: (0.42 +
                                                        _audioLevel * 0.45)
                                                    .clamp(0.42, 0.90),
                                              ),
                                              width: 1.0 + _audioLevel * 0.7,
                                            ),
                                            boxShadow: [
                                              BoxShadow(
                                                color: const Color(0xFF10B981)
                                                    .withValues(
                                                  alpha: (0.06 +
                                                          _audioLevel * 0.14)
                                                      .clamp(0.06, 0.22),
                                                ),
                                                blurRadius:
                                                    8 + _audioLevel * 10,
                                              ),
                                            ],
                                          ),
                                          child: Row(
                                            crossAxisAlignment:
                                                CrossAxisAlignment.center,
                                            children: [
                                              _LiveListeningPulse(
                                                level: _audioLevel,
                                                color: const Color(0xFF10B981),
                                              ),
                                              const SizedBox(width: 10),
                                              Expanded(
                                                child: _liveUserTranscript
                                                        .isNotEmpty
                                                    ? Text(
                                                        _liveUserTranscript,
                                                        style: TextStyle(
                                                          fontSize:
                                                              userFontSize,
                                                          fontWeight:
                                                              FontWeight.w600,
                                                          color: cs.onSurface,
                                                          height: 1.38,
                                                        ),
                                                      )
                                                    : Text(
                                                        _softDucked
                                                            ? context.tr(
                                                                'Listening to your addition...',
                                                                'Écoute de votre ajout...',
                                                              )
                                                            : context.tr(
                                                                'Listening live...',
                                                                'Écoute en direct...',
                                                              ),
                                                        style: TextStyle(
                                                          fontSize:
                                                              userFontSize - 1,
                                                          fontWeight:
                                                              FontWeight.w500,
                                                          color: qc.mutedText,
                                                          height: 1.35,
                                                        ),
                                                      ),
                                              ),
                                              if (_phase ==
                                                      VoiceCallPhase
                                                          .listening &&
                                                  _liveUserTranscript
                                                      .isNotEmpty) ...[
                                                const SizedBox(width: 8),
                                                InkWell(
                                                  key: const Key(
                                                    'voice_send_now_button',
                                                  ),
                                                  borderRadius:
                                                      BorderRadius.circular(99),
                                                  onTap: () => unawaited(
                                                    _stopListening(),
                                                  ),
                                                  child: Container(
                                                    width: 30,
                                                    height: 30,
                                                    decoration: BoxDecoration(
                                                      color: cs.onSurface,
                                                      shape: BoxShape.circle,
                                                    ),
                                                    child: Icon(
                                                      Icons
                                                          .arrow_upward_rounded,
                                                      size: 17,
                                                      color: cs.surface,
                                                    ),
                                                  ),
                                                ),
                                              ],
                                            ],
                                          ),
                                        ),
                                      ],
                                      if (_lastTurnSavedRichContent) ...[
                                        const SizedBox(height: 10),
                                        InkWell(
                                          key: const Key(
                                            'voice_open_chat_doc_pill',
                                          ),
                                          borderRadius:
                                              BorderRadius.circular(99),
                                          onTap: () =>
                                              Navigator.of(context).pop(),
                                          child: Container(
                                            padding: const EdgeInsets.symmetric(
                                              horizontal: 11,
                                              vertical: 6,
                                            ),
                                            decoration: BoxDecoration(
                                              color: isDark
                                                  ? const Color(0xFF1A2229)
                                                  : const Color(0xFFEEF4F3),
                                              borderRadius:
                                                  BorderRadius.circular(99),
                                              border: Border.all(
                                                color: const Color(0xFF10B981)
                                                    .withValues(alpha: 0.45),
                                              ),
                                            ),
                                            child: Row(
                                              mainAxisSize: MainAxisSize.min,
                                              children: [
                                                const Icon(
                                                  Icons.description_outlined,
                                                  size: 14,
                                                  color: Color(0xFF10B981),
                                                ),
                                                const SizedBox(width: 6),
                                                Flexible(
                                                  child: Text(
                                                    context.tr(
                                                      'Saved in chat · Open',
                                                      'Enregistré dans le chat · Ouvrir',
                                                    ),
                                                    maxLines: 1,
                                                    overflow:
                                                        TextOverflow.ellipsis,
                                                    style: theme
                                                        .textTheme.labelSmall
                                                        ?.copyWith(
                                                      fontWeight:
                                                          FontWeight.w700,
                                                      color: cs.onSurface,
                                                    ),
                                                  ),
                                                ),
                                              ],
                                            ),
                                          ),
                                        ),
                                      ],
                                      if (!hasAnyChatContent)
                                        Text(
                                          stagedImage != null
                                              ? context.tr(
                                                  'Photo attached. Ask what you want to know about it.',
                                                  'Photo jointe. Posez votre question à voix haute.',
                                                )
                                              : _supportsLiveVision
                                                  ? context.tr(
                                                      'Live voice ready. Speak naturally, or say "search the web" for online info.',
                                                      'Voix en direct prête. Parlez naturellement, ou dites « fais une recherche web » pour chercher en ligne.',
                                                    )
                                                  : context.tr(
                                                      'Live voice ready. Speak naturally.',
                                                      'Voix en direct prête. Parlez naturellement.',
                                                    ),
                                          style: TextStyle(
                                            fontSize: compact ? 14.5 : 16.0,
                                            color: qc.mutedText,
                                            height: 1.45,
                                          ),
                                        ),
                                    ],
                                  ),
                                ),
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),

                // 4. Floating Swiss Minimalist Bottom Call Dock (responsive zero-overflow at 360dp @ 1.3x)
                Builder(
                  builder: (context) {
                    final showScreenBtn = _showLiveScreenButton;
                    final hasFiveCircles = _supportsLiveVision && showScreenBtn;
                    final narrowDock = constraints.maxWidth < 400;
                    final circleSize =
                        hasFiveCircles ? (narrowDock ? 40.0 : 44.0) : 46.0;
                    final circleIconSize =
                        hasFiveCircles && narrowDock ? 19.0 : 21.0;
                    final dockGap = hasFiveCircles && narrowDock ? 4.0 : 6.0;
                    final dockHPad = hasFiveCircles && narrowDock ? 8.0 : 12.0;

                    return Padding(
                      padding: EdgeInsets.fromLTRB(
                        dockHPad,
                        2,
                        dockHPad,
                        compact ? 12 : 18,
                      ),
                      child: Row(
                        children: [
                          _DockCircleButton(
                            key: const Key('voice_call_mute_button'),
                            icon: _muted
                                ? Icons.mic_off_rounded
                                : Icons.mic_rounded,
                            tooltip: _muted
                                ? context.tr(
                                    'Unmute microphone',
                                    'Réactiver le micro',
                                  )
                                : context.tr(
                                    'Mute microphone',
                                    'Couper le micro',
                                  ),
                            size: circleSize,
                            iconSize: circleIconSize,
                            glowActive:
                                !_muted && _phase == VoiceCallPhase.listening,
                            audioLevel:
                                (!_muted && _phase == VoiceCallPhase.listening)
                                    ? _audioLevel
                                    : 0.0,
                            dangerTint: _muted,
                            isDark: isDark,
                            onTap: _toggleMute,
                          ),
                          if (_supportsLiveVision) ...[
                            SizedBox(width: dockGap),
                            _DockCircleButton(
                              key: const Key('voice_vision_button'),
                              icon: stagedImage != null
                                  ? Icons.center_focus_strong_rounded
                                  : Icons.photo_camera_outlined,
                              tooltip: context.tr(
                                'Snap HD photo',
                                'Prendre une photo HD',
                              ),
                              size: circleSize,
                              iconSize: circleIconSize,
                              glowActive: stagedImage != null,
                              isDark: isDark,
                              onTap: _openVisionPicker,
                            ),
                            SizedBox(width: dockGap),
                            _DockCircleButton(
                              key: const Key('voice_live_video_button'),
                              icon: Icons.videocam_outlined,
                              tooltip: context.tr(
                                'Start full-screen live video',
                                'Activer la vidéo plein écran',
                              ),
                              size: circleSize,
                              iconSize: circleIconSize,
                              isDark: isDark,
                              onTap: _toggleLiveVideo,
                            ),
                            if (showScreenBtn) ...[
                              SizedBox(width: dockGap),
                              _DockCircleButton(
                                key: const Key('voice_live_screen_button'),
                                icon: _liveScreenActive
                                    ? Icons.stop_screen_share_rounded
                                    : Icons.screen_share_outlined,
                                tooltip: _liveScreenActive
                                    ? context.tr(
                                        'Stop live screen share',
                                        'Arrêter le partage d’écran',
                                      )
                                    : context.tr(
                                        'Share Android screen live',
                                        'Partager l’écran en direct',
                                      ),
                                size: circleSize,
                                iconSize: circleIconSize,
                                glowActive: _liveScreenActive,
                                isDark: isDark,
                                onTap: _toggleLiveScreen,
                              ),
                            ],
                          ],
                          SizedBox(width: dockGap),
                          Expanded(
                            child: Builder(
                              builder: (context) {
                                final isBusy = _phase == VoiceCallPhase.thinking ||
                                    _phase == VoiceCallPhase.speaking;
                                final canSendNow =
                                    _phase == VoiceCallPhase.listening &&
                                        _liveUserTranscript.trim().isNotEmpty;
                                final label = isBusy
                                    ? context.tr('Interrupt', 'Interrompre')
                                    : _muted
                                        ? context.tr('Unmute mic', 'Micro')
                                        : canSendNow
                                            ? context.tr('Send now', 'Envoyer')
                                            : _phase == VoiceCallPhase.listening
                                                ? context.tr('Live', 'Continu')
                                                : context.tr('Listen', 'Écouter');
                                final icon = isBusy
                                    ? Icons.stop_rounded
                                    : _muted
                                        ? Icons.mic_rounded
                                        : canSendNow
                                            ? Icons.arrow_upward_rounded
                                            : Icons.graphic_eq_rounded;
                                return _DockModeCapsule(
                                  key: const Key('voice_call_handsfree_button'),
                                  label: label,
                                  icon: icon,
                                  active: !_muted &&
                                      _phase == VoiceCallPhase.listening &&
                                      !canSendNow,
                                  emphasis: isBusy || canSendNow,
                                  isDark: isDark,
                                  onTap: () {
                                    if (isBusy) {
                                      _interruptAndListen();
                                    } else if (_muted) {
                                      _toggleMute();
                                    } else if (canSendNow) {
                                      HapticFeedback.lightImpact();
                                      unawaited(_stopListening());
                                    } else {
                                      _handleAvatarTap();
                                    }
                                  },
                                );
                              },
                            ),
                          ),
                          SizedBox(width: dockGap),
                          _DockCircleButton(
                            key: const Key('voice_call_hangup_button'),
                            icon: Icons.call_end_rounded,
                            tooltip: context.tr('End call', 'Raccrocher'),
                            size: circleSize,
                            iconSize: circleIconSize,
                            solidDanger: true,
                            isDark: isDark,
                            onTap: () {
                              HapticFeedback.mediumImpact();
                              Navigator.of(context).pop();
                            },
                          ),
                        ],
                      ),
                    );
                  },
                ),
              ],
            );
          },
        ),
      ),
    );
  }

  /// Gemini Live-inspired full-screen edge-to-edge video viewfinder with translucent
  /// top/bottom scrims, floating compact 3D mini-spectrum, live streaming AI subtitle
  /// banner, and 52dp thumb-zone controls.
  Widget _buildFullScreenVideoScaffold({
    required BuildContext context,
    required ThemeData theme,
    required LiveCameraSession session,
    required Color statusDotColor,
  }) {
    final isThinking = _phase == VoiceCallPhase.thinking;
    final isBusy = isThinking || _phase == VoiceCallPhase.speaking;
    final canSendNow = _phase == VoiceCallPhase.listening &&
        _liveUserTranscript.trim().isNotEmpty;
    final hasLiveText = _liveUserTranscript.isNotEmpty ||
        _softDucked ||
        _lastAssistantCaption.isNotEmpty ||
        _lastTurnWebSources.isNotEmpty ||
        (_statusHint != null && _statusHint!.isNotEmpty);

    return AnnotatedRegion<SystemUiOverlayStyle>(
      value: SystemUiOverlayStyle.light,
      child: Scaffold(
        backgroundColor: Colors.black,
        body: Stack(
          key: const Key('voice_live_video_pip_card'),
          fit: StackFit.expand,
          children: [
            // Layer 0: Full-bleed edge-to-edge live camera preview (upright & 1:1 ratio)
            Positioned.fill(
              child: _FullScreenCameraFeed(session: session),
            ),

            // Layer 1: Subtle Gemini Live scanning frame glow while analyzing image / thinking
            IgnorePointer(
              child: AnimatedContainer(
                duration: const Duration(milliseconds: 280),
                decoration: BoxDecoration(
                  border: Border.all(
                    color: isThinking
                        ? const Color(0xFF10B981).withValues(alpha: 0.72)
                        : Colors.transparent,
                    width: isThinking ? 2.5 : 0.0,
                  ),
                ),
              ),
            ),

            // Layer 2: Edge contrast scrims (keeps center 65% of live camera crystal clear)
            Positioned(
              top: 0,
              left: 0,
              right: 0,
              height: 128,
              child: IgnorePointer(
                child: DecoratedBox(
                  decoration: BoxDecoration(
                    gradient: LinearGradient(
                      begin: Alignment.topCenter,
                      end: Alignment.bottomCenter,
                      colors: [
                        Colors.black.withValues(alpha: 0.68),
                        Colors.transparent,
                      ],
                    ),
                  ),
                ),
              ),
            ),
            Positioned(
              left: 0,
              right: 0,
              bottom: 0,
              height: 290,
              child: IgnorePointer(
                child: DecoratedBox(
                  decoration: BoxDecoration(
                    gradient: LinearGradient(
                      begin: Alignment.topCenter,
                      end: Alignment.bottomCenter,
                      colors: [
                        Colors.transparent,
                        Colors.black.withValues(alpha: 0.84),
                      ],
                    ),
                  ),
                ),
              ),
            ),

            // Layer 3: Safe-area HUD overlays (Top Bar + Floating Mini-Orb & Live Subtitle + Bottom Dock)
            SafeArea(
              child: Column(
                children: [
                  // Top Frosted Video HUD (zero-overflow on 360dp phones)
                  Padding(
                    padding: const EdgeInsets.fromLTRB(10, 8, 10, 4),
                    child: Row(
                      children: [
                        // 1-tap return to classic Live Voice (cuts camera only, keeps call alive!)
                        Tooltip(
                          message: context.tr(
                            'Turn off camera · Return to live voice',
                            'Couper la caméra · Retour au mode vocal',
                          ),
                          child: GestureDetector(
                            key: const Key('voice_video_back_to_voice_pill'),
                            onTap: _stopLiveVideo,
                            child: ClipRRect(
                              borderRadius: BorderRadius.circular(99),
                              child: BackdropFilter(
                                filter: ImageFilter.blur(sigmaX: 12, sigmaY: 12),
                                child: Container(
                                  height: 36,
                                  padding: const EdgeInsets.fromLTRB(5, 0, 10, 0),
                                  decoration: BoxDecoration(
                                    color: Colors.white.withValues(alpha: 0.92),
                                    borderRadius: BorderRadius.circular(99),
                                    border: Border.all(
                                      color: Colors.white.withValues(alpha: 0.95),
                                    ),
                                  ),
                                  child: Row(
                                    mainAxisSize: MainAxisSize.min,
                                    children: [
                                      const Icon(
                                        Icons.chevron_left_rounded,
                                        size: 20,
                                        color: Color(0xFF0B0E14),
                                      ),
                                      Text(
                                        context.tr('Voice', 'Voix'),
                                        style: const TextStyle(
                                          color: Color(0xFF0B0E14),
                                          fontSize: 12,
                                          fontWeight: FontWeight.w800,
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
                        const SizedBox(width: 6),
                        // Middle status & Auto-Watch pills inside flexible horizontal scroll so
                        // 360dp phones & large font scales never suffer a RenderFlex overflow.
                        Expanded(
                          child: SingleChildScrollView(
                            scrollDirection: Axis.horizontal,
                            physics: const BouncingScrollPhysics(),
                            child: Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                // LIVE + call clock pill
                                ClipRRect(
                                  borderRadius: BorderRadius.circular(99),
                                  child: BackdropFilter(
                                    filter: ImageFilter.blur(
                                      sigmaX: 12,
                                      sigmaY: 12,
                                    ),
                                    child: Container(
                                      height: 36,
                                      padding: const EdgeInsets.symmetric(
                                        horizontal: 8,
                                      ),
                                      decoration: BoxDecoration(
                                        color: const Color(0xFF0B0E14)
                                            .withValues(alpha: 0.56),
                                        borderRadius: BorderRadius.circular(99),
                                        border: Border.all(
                                          color: Colors.white
                                              .withValues(alpha: 0.18),
                                        ),
                                      ),
                                      child: Row(
                                        mainAxisSize: MainAxisSize.min,
                                        children: [
                                          Container(
                                            width: 7,
                                            height: 7,
                                            decoration: BoxDecoration(
                                              shape: BoxShape.circle,
                                              color: _liveVideoAutoWatch
                                                  ? const Color(0xFF10B981)
                                                  : const Color(0xFFEF4444),
                                            ),
                                          ),
                                          const SizedBox(width: 5),
                                          const Text(
                                            'LIVE',
                                            style: TextStyle(
                                              color: Colors.white,
                                              fontSize: 10.5,
                                              fontWeight: FontWeight.w800,
                                              letterSpacing: 0.4,
                                            ),
                                          ),
                                          const SizedBox(width: 5),
                                          Text(
                                            _formatClock(_elapsedSec),
                                            key: const Key('voice_call_clock'),
                                            style: TextStyle(
                                              color: Colors.white.withValues(
                                                alpha: 0.86,
                                              ),
                                              fontSize: 11.5,
                                              fontWeight: FontWeight.w600,
                                              fontFeatures: const [
                                                FontFeature.tabularFigures(),
                                              ],
                                            ),
                                          ),
                                        ],
                                      ),
                                    ),
                                  ),
                                ),
                                const SizedBox(width: 6),
                                // Auto-Watch toggle pill
                                GestureDetector(
                                  key: const Key('voice_live_video_auto_watch'),
                                  onTap: _toggleAutoWatch,
                                  child: ClipRRect(
                                    borderRadius: BorderRadius.circular(99),
                                    child: BackdropFilter(
                                      filter: ImageFilter.blur(
                                        sigmaX: 12,
                                        sigmaY: 12,
                                      ),
                                      child: Container(
                                        height: 36,
                                        padding: const EdgeInsets.symmetric(
                                          horizontal: 8,
                                        ),
                                        alignment: Alignment.center,
                                        decoration: BoxDecoration(
                                          color: _liveVideoAutoWatch
                                              ? const Color(0xFF10B981)
                                                  .withValues(alpha: 0.85)
                                              : const Color(0xFF0B0E14)
                                                  .withValues(alpha: 0.56),
                                          borderRadius:
                                              BorderRadius.circular(99),
                                          border: Border.all(
                                            color: _liveVideoAutoWatch
                                                ? const Color(0xFF6EE7B7)
                                                : Colors.white
                                                    .withValues(alpha: 0.18),
                                          ),
                                        ),
                                        child: Row(
                                          mainAxisSize: MainAxisSize.min,
                                          children: [
                                            Icon(
                                              _liveVideoAutoWatch
                                                  ? Icons.visibility_rounded
                                                  : Icons.visibility_outlined,
                                              size: 13,
                                              color: Colors.white,
                                            ),
                                            const SizedBox(width: 4),
                                            Text(
                                              _liveVideoAutoWatch
                                                  ? 'Auto ON'
                                                  : 'Auto',
                                              style: const TextStyle(
                                                color: Colors.white,
                                                fontSize: 11,
                                                fontWeight: FontWeight.w700,
                                              ),
                                            ),
                                          ],
                                        ),
                                      ),
                                    ),
                                  ),
                                ),
                              ],
                            ),
                          ),
                        ),
                        const SizedBox(width: 6),
                        // Captions show/hide toggle
                        _VideoGlassCircleButton(
                          key: const Key('voice_video_captions_toggle'),
                          icon: _videoCaptionsVisible
                              ? Icons.closed_caption_rounded
                              : Icons.closed_caption_disabled_outlined,
                          tooltip: _videoCaptionsVisible
                              ? context.tr(
                                  'Hide live captions',
                                  'Masquer les sous-titres',
                                )
                              : context.tr(
                                  'Show live captions',
                                  'Afficher les sous-titres',
                                ),
                          size: 36,
                          iconSize: 18,
                          accentActive: _videoCaptionsVisible,
                          onTap: () {
                            HapticFeedback.selectionClick();
                            setState(
                              () =>
                                  _videoCaptionsVisible = !_videoCaptionsVisible,
                            );
                          },
                        ),
                        const SizedBox(width: 6),
                        // 1-Tap Speakerphone / Earpiece Toggle
                        _VideoGlassCircleButton(
                          key: const Key('voice_call_speaker_pill'),
                          icon: _speakerOn
                              ? Icons.volume_up_rounded
                              : Icons.phone_in_talk_rounded,
                          tooltip: _speakerOn
                              ? context.tr(
                                  'Loudspeaker ON · Tap for earpiece',
                                  'Haut-parleur activé · Passer au combiné',
                                )
                              : context.tr(
                                  'Earpiece mode · Tap for loudspeaker',
                                  'Mode combiné · Passer en haut-parleur',
                                ),
                          size: 36,
                          iconSize: 18,
                          accentActive: _speakerOn,
                          onTap: _toggleSpeakerphone,
                        ),
                      ],
                    ),
                  ),

                  // Open unobstructed full-screen viewfinder in center
                  const Spacer(),

                  // Floating Mini 3D Spectrum + Live AI Subtitle Banner
                  Padding(
                    padding: const EdgeInsets.fromLTRB(14, 0, 14, 14),
                    child: Row(
                      crossAxisAlignment: CrossAxisAlignment.end,
                      children: [
                        // Compact 58dp Luminous Mini 3D Spectrum (1-tap interrupt / listen)
                        GestureDetector(
                          onTap: _handleAvatarTap,
                          child: Container(
                            width: 62,
                            height: 62,
                            alignment: Alignment.center,
                            decoration: BoxDecoration(
                              shape: BoxShape.circle,
                              color: const Color(0xFF0B0E14)
                                  .withValues(alpha: 0.56),
                              border: Border.all(
                                color: statusDotColor.withValues(alpha: 0.55),
                                width: 1.2,
                              ),
                              boxShadow: [
                                BoxShadow(
                                  color: Colors.black.withValues(alpha: 0.35),
                                  blurRadius: 14,
                                  offset: const Offset(0, 4),
                                ),
                              ],
                            ),
                            child: Theme(
                              data: ThemeData.dark(useMaterial3: true),
                              child: Semantics(
                                button: true,
                                label: _phaseLabel(context),
                                child: SpectralAvatar3D(
                                  key: const Key('voice_call_avatar_3d'),
                                  style: VoiceAvatarStyle.spectralOrb,
                                  phase: _softDucked
                                      ? VoiceCallPhase.listening
                                      : _phase,
                                  level: _audioLevel,
                                  size: 56,
                                  isSeeing: false,
                                  onTap: _handleAvatarTap,
                                ),
                              ),
                            ),
                          ),
                        ),
                        const SizedBox(width: 10),
                        // Frosted Dark Glass Live Subtitle & Status Banner
                        Expanded(
                          child: GestureDetector(
                            onTap: isBusy ? _interruptAndListen : null,
                            child: ClipRRect(
                              borderRadius: BorderRadius.circular(20),
                              child: BackdropFilter(
                                filter: ImageFilter.blur(
                                  sigmaX: 14,
                                  sigmaY: 14,
                                ),
                                child: Container(
                                  key: const Key('voice_live_caption_card'),
                                  padding: const EdgeInsets.symmetric(
                                    horizontal: 14,
                                    vertical: 11,
                                  ),
                                  decoration: BoxDecoration(
                                    color: const Color(0xFF0B0E14)
                                        .withValues(alpha: 0.62),
                                    borderRadius: BorderRadius.circular(20),
                                    border: Border.all(
                                      color: Colors.white.withValues(
                                        alpha: 0.16,
                                      ),
                                    ),
                                  ),
                                  child: Column(
                                    mainAxisSize: MainAxisSize.min,
                                    crossAxisAlignment:
                                        CrossAxisAlignment.start,
                                    children: [
                                      Row(
                                        children: [
                                          Container(
                                            width: 7,
                                            height: 7,
                                            decoration: BoxDecoration(
                                              shape: BoxShape.circle,
                                              color: statusDotColor,
                                            ),
                                          ),
                                          const SizedBox(width: 6),
                                          Expanded(
                                            child: Text(
                                              _phaseLabel(context),
                                              key: const Key(
                                                'voice_call_phase_label',
                                              ),
                                              maxLines: 1,
                                              overflow: TextOverflow.ellipsis,
                                              style: theme.textTheme.labelSmall
                                                  ?.copyWith(
                                                color: Colors.white.withValues(
                                                  alpha: 0.78,
                                                ),
                                                fontWeight: FontWeight.w600,
                                                letterSpacing: 0.15,
                                              ),
                                            ),
                                          ),
                                          if (isBusy)
                                            Text(
                                              context.tr('Tap to stop', 'Stop'),
                                              style: TextStyle(
                                                color: const Color(0xFF6EE7B7)
                                                    .withValues(alpha: 0.9),
                                                fontSize: 10.5,
                                                fontWeight: FontWeight.w700,
                                              ),
                                            ),
                                        ],
                                      ),
                                      if (_videoCaptionsVisible &&
                                          hasLiveText) ...[
                                        const SizedBox(height: 6),
                                        ConstrainedBox(
                                          constraints: const BoxConstraints(
                                            maxHeight: 96,
                                          ),
                                          child: SingleChildScrollView(
                                            reverse: true,
                                            child: Column(
                                              crossAxisAlignment:
                                                  CrossAxisAlignment.start,
                                              children: [
                                                if (_liveUserTranscript
                                                        .isNotEmpty ||
                                                    _softDucked)
                                                  Padding(
                                                    padding:
                                                        const EdgeInsets.only(
                                                      bottom: 4,
                                                    ),
                                                    child: Row(
                                                      children: [
                                                        _LiveListeningPulse(
                                                          level: _audioLevel,
                                                          color: const Color(
                                                            0xFF6EE7B7,
                                                          ),
                                                          compact: true,
                                                        ),
                                                        const SizedBox(
                                                          width: 7,
                                                        ),
                                                        Expanded(
                                                          child: Text(
                                                            _liveUserTranscript
                                                                    .isNotEmpty
                                                                ? _liveUserTranscript
                                                                : context.tr(
                                                                    'Listening...',
                                                                    'À l’écoute...',
                                                                  ),
                                                            style:
                                                                const TextStyle(
                                                              color: Color(
                                                                0xFFA7F3D0,
                                                              ),
                                                              fontSize: 13,
                                                              fontWeight:
                                                                  FontWeight
                                                                      .w600,
                                                              height: 1.3,
                                                            ),
                                                          ),
                                                        ),
                                                        if (canSendNow) ...[
                                                          const SizedBox(
                                                            width: 6,
                                                          ),
                                                          GestureDetector(
                                                            key: const Key(
                                                              'voice_send_now_button',
                                                            ),
                                                            onTap: () =>
                                                                unawaited(
                                                              _stopListening(),
                                                            ),
                                                            child: Container(
                                                              width: 26,
                                                              height: 26,
                                                              decoration:
                                                                  const BoxDecoration(
                                                                color: Colors
                                                                    .white,
                                                                shape: BoxShape
                                                                    .circle,
                                                              ),
                                                              child: const Icon(
                                                                Icons
                                                                    .arrow_upward_rounded,
                                                                size: 15,
                                                                color: Colors
                                                                    .black,
                                                              ),
                                                            ),
                                                          ),
                                                        ],
                                                      ],
                                                    ),
                                                  ),
                                                if (_lastAssistantCaption
                                                    .isNotEmpty)
                                                  Row(
                                                    crossAxisAlignment:
                                                        CrossAxisAlignment
                                                            .start,
                                                    children: [
                                                      if (_lastTurnImageBytes !=
                                                              null &&
                                                          _lastTurnImageBytes!
                                                              .isNotEmpty) ...[
                                                        GestureDetector(
                                                          key: const Key(
                                                            'voice_video_sent_frame_thumb',
                                                          ),
                                                          onTap: () =>
                                                              _showMediaPreviewDialog(
                                                            _lastTurnImageBytes!,
                                                          ),
                                                          child: ClipRRect(
                                                            borderRadius:
                                                                BorderRadius
                                                                    .circular(8),
                                                            child: Container(
                                                              width: 44,
                                                              height: 44,
                                                              decoration:
                                                                  BoxDecoration(
                                                                borderRadius:
                                                                    BorderRadius
                                                                        .circular(
                                                                  8,
                                                                ),
                                                                border:
                                                                    Border.all(
                                                                  color: Colors
                                                                      .white
                                                                      .withValues(
                                                                    alpha: 0.4,
                                                                  ),
                                                                ),
                                                              ),
                                                              child: Image.memory(
                                                                _lastTurnImageBytes!,
                                                                fit: BoxFit
                                                                    .cover,
                                                                cacheWidth: 160,
                                                                gaplessPlayback:
                                                                    true,
                                                              ),
                                                            ),
                                                          ),
                                                        ),
                                                        const SizedBox(width: 8),
                                                      ],
                                                      Expanded(
                                                        child: Text(
                                                          _lastAssistantCaption,
                                                          style:
                                                              const TextStyle(
                                                            color: Color(
                                                              0xFFF8FAFC,
                                                            ),
                                                            fontSize: 14,
                                                            fontWeight:
                                                                FontWeight.w500,
                                                            height: 1.36,
                                                            shadows: [
                                                              Shadow(
                                                                color: Color(
                                                                  0x66000000,
                                                                ),
                                                                blurRadius: 4,
                                                              ),
                                                            ],
                                                          ),
                                                        ),
                                                      ),
                                                    ],
                                                  ),
                                                if (_lastTurnWebSources.isNotEmpty) ...[
                                                  const SizedBox(height: 6),
                                                  _buildVoiceWebSourcesRow(
                                                    _lastTurnWebSources,
                                                    isDark: true,
                                                    cs: theme.colorScheme,
                                                    qc: theme.extension<QuantaColors>()!,
                                                    onGlass: true,
                                                  ),
                                                ],
                                                if (_lastAssistantCaption
                                                        .isEmpty &&
                                                    _liveUserTranscript
                                                        .isEmpty &&
                                                    _statusHint != null &&
                                                    _statusHint!.isNotEmpty)
                                                  Text(
                                                    _statusHint!,
                                                    style: TextStyle(
                                                      color: Colors.white
                                                          .withValues(
                                                        alpha: 0.78,
                                                      ),
                                                      fontSize: 12.5,
                                                      height: 1.32,
                                                    ),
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
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),

                  // Bottom Gemini Live Thumb-Zone Control Dock (5 crisp 52dp circles)
                  Padding(
                    padding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
                    child: Center(
                      child: ConstrainedBox(
                        constraints: const BoxConstraints(maxWidth: 348),
                        child: Row(
                          mainAxisAlignment: MainAxisAlignment.spaceBetween,
                          children: [
                            // 1. Cut Camera OFF (returns cleanly to Audio Live Voice without ending the call)
                            _VideoGlassCircleButton(
                              key: const Key('voice_live_video_button'),
                              icon: Icons.videocam_off_rounded,
                              tooltip: context.tr(
                                'Turn off camera · Back to live voice',
                                'Couper la caméra · Retour au mode vocal',
                              ),
                              size: 52,
                              iconSize: 23,
                              solidLight: true,
                              onTap: _stopLiveVideo,
                            ),
                            // 2. Flip Front / Back Camera
                            _VideoGlassCircleButton(
                              key: const Key('voice_live_video_flip'),
                              icon: Icons.cameraswitch_rounded,
                              tooltip: context.tr(
                                'Switch camera',
                                'Changer de caméra',
                              ),
                              size: 52,
                              iconSize: 23,
                              onTap: _switchLiveCamera,
                            ),
                            // 3. Audio-Reactive Mic Mute / Unmute (54dp hero mic)
                            _VideoGlassCircleButton(
                              key: const Key('voice_call_mute_button'),
                              icon: _muted
                                  ? Icons.mic_off_rounded
                                  : Icons.mic_rounded,
                              tooltip: _muted
                                  ? context.tr(
                                      'Unmute microphone',
                                      'Réactiver le micro',
                                    )
                                  : context.tr(
                                      'Mute microphone',
                                      'Couper le micro',
                                    ),
                              size: 54,
                              iconSize: 24,
                              glowActive:
                                  !_muted && _phase == VoiceCallPhase.listening,
                              audioLevel: (!_muted &&
                                      _phase == VoiceCallPhase.listening)
                                  ? _audioLevel
                                  : 0.0,
                              dangerTint: _muted,
                              onTap: _toggleMute,
                            ),
                            // 4. Smart Context Button: Interrupt / Send Now / HD Photo Snap
                            _VideoGlassCircleButton(
                              key: const Key('voice_call_handsfree_button'),
                              icon: isBusy
                                  ? Icons.stop_rounded
                                  : canSendNow
                                      ? Icons.arrow_upward_rounded
                                      : Icons.photo_camera_outlined,
                              tooltip: isBusy
                                  ? context.tr('Interrupt', 'Interrompre')
                                  : canSendNow
                                      ? context.tr('Send now', 'Envoyer')
                                      : context.tr(
                                          'Snap HD photo',
                                          'Prendre une photo HD',
                                        ),
                              size: 52,
                              iconSize: 23,
                              solidLight: isBusy || canSendNow,
                              onTap: () {
                                if (isBusy) {
                                  _interruptAndListen();
                                } else if (canSendNow) {
                                  HapticFeedback.lightImpact();
                                  unawaited(_stopListening());
                                } else {
                                  unawaited(_openVisionPicker());
                                }
                              },
                            ),
                            // 5. Matte Crimson End Call Button
                            _VideoGlassCircleButton(
                              key: const Key('voice_call_hangup_button'),
                              icon: Icons.call_end_rounded,
                              tooltip: context.tr('End call', 'Raccrocher'),
                              size: 52,
                              iconSize: 23,
                              solidDanger: true,
                              onTap: () {
                                HapticFeedback.mediumImpact();
                                Navigator.of(context).pop();
                              },
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _VisionPipCard extends StatelessWidget {
  const _VisionPipCard({
    required this.bytes,
    required this.isDark,
    required this.onDismiss,
  });

  final Uint8List bytes;
  final bool isDark;
  final VoidCallback onDismiss;

  @override
  Widget build(BuildContext context) {
    final frameColor = isDark
        ? const Color(0xFF262B36)
        : const Color(0xFFFFFFFF);
    return Container(
      key: const Key('voice_vision_pip_card'),
      width: 102,
      height: 74,
      decoration: BoxDecoration(
        color: frameColor,
        borderRadius: BorderRadius.circular(16),
        border: Border.all(
          color: isDark ? const Color(0xFF333947) : const Color(0xFFE2E6EC),
          width: 1.5,
        ),
        boxShadow: [
          BoxShadow(
            color: Colors.black.withValues(alpha: isDark ? 0.45 : 0.14),
            blurRadius: 16,
            offset: const Offset(0, 6),
          ),
        ],
      ),
      child: ClipRRect(
        borderRadius: BorderRadius.circular(14.5),
        child: Stack(
          fit: StackFit.expand,
          children: [
            Image.memory(
              bytes,
              fit: BoxFit.cover,
              errorBuilder: (_, _, _) => Container(
                color: isDark
                    ? const Color(0xFF1C2029)
                    : const Color(0xFFF1F5F9),
                child: const Icon(Icons.image_outlined, size: 22),
              ),
            ),
            Positioned(
              top: 5,
              left: 5,
              child: Container(
                width: 8,
                height: 8,
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  color: const Color(0xFF10B981),
                  border: Border.all(color: Colors.white, width: 1.2),
                ),
              ),
            ),
            Positioned(
              top: 4,
              right: 4,
              child: GestureDetector(
                key: const Key('voice_vision_pip_remove'),
                onTap: onDismiss,
                child: Container(
                  width: 22,
                  height: 22,
                  decoration: BoxDecoration(
                    shape: BoxShape.circle,
                    color: Colors.black.withValues(alpha: 0.62),
                  ),
                  child: const Icon(
                    Icons.close_rounded,
                    size: 14,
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

class _FullScreenCameraFeed extends StatelessWidget {
  const _FullScreenCameraFeed({required this.session});

  final LiveCameraSession session;

  @override
  Widget build(BuildContext context) {
    final quarterTurns = (((session.sensorOrientation % 360) + 360) % 360) ~/ 90;
    // Native Android (`SurfaceProducer`) & iOS (`AVCaptureVideoDataOutput`) supply the exact
    // pre-rotation texture dimensions `(width, height)` plus any remaining `sensorOrientation`
    // degrees and `mirrorPreview` flag so full-screen preview stays upright and 1:1 proportional.
    final texW = session.width > 0 ? session.width.toDouble() : 480.0;
    final texH = session.height > 0 ? session.height.toDouble() : 640.0;

    Widget preview = SizedBox(
      width: texW,
      height: texH,
      child: Texture(textureId: session.textureId),
    );
    if (quarterTurns != 0) {
      preview = RotatedBox(quarterTurns: quarterTurns, child: preview);
    }
    if (session.mirrorPreview) {
      preview = Transform(
        alignment: Alignment.center,
        transform: Matrix4.diagonal3Values(-1.0, 1.0, 1.0),
        child: preview,
      );
    }
    return FittedBox(
      fit: BoxFit.cover,
      clipBehavior: Clip.hardEdge,
      child: preview,
    );
  }
}

class _VideoGlassCircleButton extends StatelessWidget {
  const _VideoGlassCircleButton({
    super.key,
    required this.icon,
    required this.tooltip,
    required this.onTap,
    this.size = 52,
    this.iconSize = 22,
    this.glowActive = false,
    this.audioLevel = 0.0,
    this.accentActive = false,
    this.solidLight = false,
    this.dangerTint = false,
    this.solidDanger = false,
  });

  final IconData icon;
  final String tooltip;
  final VoidCallback onTap;
  final double size;
  final double iconSize;
  final bool glowActive;
  final double audioLevel;
  final bool accentActive;
  final bool solidLight;
  final bool dangerTint;
  final bool solidDanger;

  @override
  Widget build(BuildContext context) {
    const mintGlow = Color(0xFF10B981);
    const crimson = Color(0xFFDF3B34);
    final level = audioLevel.clamp(0.0, 1.0);

    final Color bg;
    final Color fg;
    final Color border;
    List<BoxShadow> shadows = const [];

    if (solidDanger) {
      bg = crimson;
      fg = Colors.white;
      border = crimson;
      shadows = [
        BoxShadow(
          color: crimson.withValues(alpha: 0.42),
          blurRadius: 14,
          offset: const Offset(0, 4),
        ),
      ];
    } else if (solidLight) {
      bg = Colors.white;
      fg = const Color(0xFF111318);
      border = Colors.white;
      shadows = [
        BoxShadow(
          color: Colors.black.withValues(alpha: 0.25),
          blurRadius: 12,
          offset: const Offset(0, 4),
        ),
      ];
    } else if (dangerTint) {
      bg = crimson.withValues(alpha: 0.36);
      fg = Colors.white;
      border = crimson.withValues(alpha: 0.78);
    } else if (glowActive) {
      bg = Color.lerp(
        const Color(0xFF0E2921).withValues(alpha: 0.80),
        const Color(0xFF059669).withValues(alpha: 0.90),
        level,
      )!;
      fg = const Color(0xFFECFDF5);
      border = mintGlow.withValues(alpha: (0.70 + level * 0.30).clamp(0.0, 1.0));
      shadows = [
        BoxShadow(
          color: mintGlow.withValues(alpha: (0.30 + level * 0.36).clamp(0.0, 1.0)),
          blurRadius: 14 + level * 18,
          spreadRadius: 1 + level * 4.0,
        ),
      ];
    } else if (accentActive) {
      bg = mintGlow.withValues(alpha: 0.26);
      fg = const Color(0xFF6EE7B7);
      border = mintGlow.withValues(alpha: 0.75);
    } else {
      bg = const Color(0xFF0B0E14).withValues(alpha: 0.56);
      fg = Colors.white;
      border = Colors.white.withValues(alpha: 0.20);
    }

    return Tooltip(
      message: tooltip,
      child: Semantics(
        button: true,
        label: tooltip,
        child: GestureDetector(
          onTap: onTap,
          child: AnimatedScale(
            scale: glowActive ? (1.0 + level * 0.12) : 1.0,
            duration: const Duration(milliseconds: 85),
            curve: Curves.easeOut,
            child: ClipOval(
              child: BackdropFilter(
                filter: ImageFilter.blur(sigmaX: 12, sigmaY: 12),
                child: AnimatedContainer(
                  duration: const Duration(milliseconds: 110),
                  width: size,
                  height: size,
                  decoration: BoxDecoration(
                    shape: BoxShape.circle,
                    color: bg,
                    border: Border.all(
                      color: border,
                      width: glowActive ? (1.6 + level * 1.0) : 1.0,
                    ),
                    boxShadow: shadows,
                  ),
                  child: Icon(icon, size: iconSize, color: fg),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _DockCircleButton extends StatelessWidget {
  const _DockCircleButton({
    super.key,
    required this.icon,
    required this.tooltip,
    required this.isDark,
    required this.onTap,
    this.size = 46,
    this.iconSize = 21,
    this.glowActive = false,
    this.audioLevel = 0.0,
    this.dangerTint = false,
    this.solidDanger = false,
  });

  final IconData icon;
  final String tooltip;
  final bool isDark;
  final VoidCallback onTap;
  final double size;
  final double iconSize;
  final bool glowActive;
  final double audioLevel;
  final bool dangerTint;
  final bool solidDanger;

  @override
  Widget build(BuildContext context) {
    const mintGlow = Color(0xFF10B981);
    const crimson = Color(0xFFDF3B34);
    final level = audioLevel.clamp(0.0, 1.0);

    final Color bg;
    final Color fg;
    final Color border;
    List<BoxShadow> shadows = const [];

    if (solidDanger) {
      bg = crimson;
      fg = Colors.white;
      border = crimson;
      shadows = [
        BoxShadow(
          color: crimson.withValues(alpha: isDark ? 0.34 : 0.25),
          blurRadius: 12,
          offset: const Offset(0, 4),
        ),
      ];
    } else if (dangerTint) {
      bg = crimson.withValues(alpha: isDark ? 0.20 : 0.10);
      fg = crimson;
      border = crimson.withValues(alpha: 0.42);
    } else if (glowActive) {
      bg = isDark
          ? Color.lerp(const Color(0xFF14211E), const Color(0xFF0E3A2D), level)!
          : Color.lerp(const Color(0xFFF3FBF8), const Color(0xFFD1FAE5), level)!;
      fg = isDark ? const Color(0xFF6EE7B7) : const Color(0xFF065F46);
      border = mintGlow.withValues(alpha: (0.58 + level * 0.42).clamp(0.0, 1.0));
      shadows = [
        BoxShadow(
          color: mintGlow.withValues(alpha: (0.22 + level * 0.36).clamp(0.0, 1.0)),
          blurRadius: 12 + level * 18,
          spreadRadius: 1 + level * 4.5,
        ),
      ];
    } else {
      bg = isDark ? const Color(0xFF161921) : const Color(0xFFF7F8FA);
      fg = isDark ? const Color(0xFFD4D7E0) : const Color(0xFF1E222B);
      border = isDark ? const Color(0xFF262B36) : const Color(0xFFE5E7EE);
    }

    return Tooltip(
      message: tooltip,
      child: Semantics(
        button: true,
        label: tooltip,
        child: InkWell(
          onTap: onTap,
          borderRadius: BorderRadius.circular(99),
          child: AnimatedScale(
            scale: glowActive ? (1.0 + level * 0.14) : 1.0,
            duration: const Duration(milliseconds: 85),
            curve: Curves.easeOut,
            child: AnimatedContainer(
              duration: const Duration(milliseconds: 110),
              width: size,
              height: size,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: bg,
                border: Border.all(
                  color: border,
                  width: glowActive ? (1.5 + level * 1.1) : 1.0,
                ),
                boxShadow: shadows,
              ),
              child: Icon(icon, size: iconSize, color: fg),
            ),
          ),
        ),
      ),
    );
  }
}

class _DockModeCapsule extends StatelessWidget {
  const _DockModeCapsule({
    super.key,
    required this.label,
    required this.icon,
    required this.active,
    required this.isDark,
    required this.onTap,
    this.emphasis = false,
  });

  final String label;
  final IconData icon;
  final bool active;
  final bool isDark;
  final bool emphasis;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    const mintGlow = Color(0xFF10B981);
    final bg = emphasis
        ? (isDark ? const Color(0xFFF4F5F7) : const Color(0xFF111318))
        : active
            ? (isDark ? const Color(0xFF13221E) : const Color(0xFFF1FBF7))
            : (isDark ? const Color(0xFF1A1E27) : const Color(0xFFF5F6F9));
    final border = emphasis
        ? bg
        : active
            ? mintGlow.withValues(alpha: 0.48)
            : (isDark ? const Color(0xFF2D3340) : const Color(0xFFE1E4EC));
    final fg = emphasis
        ? (isDark ? const Color(0xFF111318) : const Color(0xFFFFFFFF))
        : (isDark ? const Color(0xFFF4F5F7) : const Color(0xFF111318));

    return Semantics(
      button: true,
      label: label,
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(99),
        child: AnimatedContainer(
          duration: const Duration(milliseconds: 160),
          height: 44,
          padding: const EdgeInsets.symmetric(horizontal: 10),
          decoration: BoxDecoration(
            color: bg,
            borderRadius: BorderRadius.circular(99),
            border: Border.all(color: border),
          ),
          child: Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              if (active && !emphasis) ...[
                Container(
                  width: 7,
                  height: 7,
                  decoration: const BoxDecoration(
                    shape: BoxShape.circle,
                    color: mintGlow,
                  ),
                ),
                const SizedBox(width: 7),
              ] else ...[
                Icon(icon, size: 17, color: fg),
                const SizedBox(width: 6),
              ],
              Flexible(
                child: Text(
                  label,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.labelLarge?.copyWith(
                    fontWeight: FontWeight.w600,
                    color: fg,
                    letterSpacing: -0.1,
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _OmniBridgeSheet extends StatefulWidget {
  const _OmniBridgeSheet({
    required this.initialUrl,
    required this.omniClient,
    required this.onSave,
  });

  final String initialUrl;
  final OmniVoiceClient omniClient;
  final Future<void> Function(String url) onSave;

  @override
  State<_OmniBridgeSheet> createState() => _OmniBridgeSheetState();
}

class _OmniBridgeSheetState extends State<_OmniBridgeSheet> {
  late final TextEditingController _ctrl;
  String? _probeMessage;
  bool? _probeOk;
  bool _probing = false;

  @override
  void initState() {
    super.initState();
    _ctrl = TextEditingController(text: widget.initialUrl);
  }

  @override
  void dispose() {
    _ctrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>()!;
    final bottomInset = MediaQuery.of(context).viewInsets.bottom;

    return SafeArea(
      child: Padding(
        padding: EdgeInsets.fromLTRB(20, 4, 20, 20 + bottomInset),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              context.tr('Tarkh Voice Engine', 'Moteur vocal Tarkh'),
              style: theme.textTheme.titleMedium?.copyWith(
                fontWeight: FontWeight.w700,
              ),
            ),
            const SizedBox(height: 6),
            Text(
              context.tr(
                'Runs 100% locally on your phone by default. Optionally connect a Raspberry Pi 5 TarkhOS Omni bridge (24 kHz live voice + vision).',
                'Fonctionne 100% en local sur votre téléphone par défaut. Optionnel : reliez un pont Raspberry Pi 5 TarkhOS Omni (voix 24 kHz + vision).',
              ),
              style: theme.textTheme.bodySmall?.copyWith(
                color: qc.mutedText,
                height: 1.4,
              ),
            ),
            const SizedBox(height: 14),
            TextField(
              key: const Key('voice_omni_url_input'),
              controller: _ctrl,
              keyboardType: TextInputType.url,
              autocorrect: false,
              decoration: InputDecoration(
                labelText: context.tr(
                  'Pi 5 Omni Bridge URL (optional)',
                  'Adresse pont Pi 5 Omni (optionnel)',
                ),
                hintText: 'http://192.168.1.42:8091',
              ),
            ),
            if (_probeMessage != null) ...[
              const SizedBox(height: 10),
              Row(
                children: [
                  Icon(
                    _probeOk == true
                        ? Icons.check_circle_outline_rounded
                        : Icons.info_outline_rounded,
                    size: 16,
                    color: _probeOk == true ? qc.ok : qc.warn,
                  ),
                  const SizedBox(width: 6),
                  Expanded(
                    child: Text(
                      _probeMessage!,
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: _probeOk == true ? qc.ok : qc.warn,
                      ),
                    ),
                  ),
                ],
              ),
            ],
            const SizedBox(height: 16),
            SizedBox(
              width: double.infinity,
              child: Wrap(
                spacing: 8,
                runSpacing: 8,
                alignment: WrapAlignment.end,
                children: [
                  OutlinedButton(
                    key: const Key('voice_omni_local_only_button'),
                    onPressed: () async {
                      await widget.onSave('');
                      if (context.mounted) Navigator.of(context).pop();
                    },
                    child: Text(context.tr('Local only', '100% Local')),
                  ),
                  OutlinedButton(
                    key: const Key('voice_omni_test_button'),
                    onPressed: _probing
                        ? null
                        : () async {
                            setState(() {
                              _probing = true;
                              _probeMessage = null;
                            });
                            final res = await widget.omniClient.probeHealth(
                              _ctrl.text,
                            );
                            if (!mounted) return;
                            setState(() {
                              _probing = false;
                              _probeOk = res.ok;
                              _probeMessage = res.ok
                                  ? context.tr(
                                      'Connected (${res.model ?? 'MiniCPM-o 5.5 · 24 kHz'})',
                                      'Connecté (${res.model ?? 'MiniCPM-o 5.5 · 24 kHz'})',
                                    )
                                  : (res.error ??
                                        context.tr(
                                          'Unreachable',
                                          'Inaccessible',
                                        ));
                            });
                          },
                    child: Text(
                      _probing
                          ? context.tr('Testing...', 'Test...')
                          : context.tr('Test', 'Tester'),
                    ),
                  ),
                  FilledButton(
                    key: const Key('voice_omni_save_button'),
                    onPressed: () async {
                      await widget.onSave(_ctrl.text);
                      if (context.mounted) Navigator.of(context).pop();
                    },
                    child: Text(context.tr('Save', 'Enregistrer')),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _StudioVoicePickerSheet extends StatefulWidget {
  const _StudioVoicePickerSheet({
    required this.initialStatus,
    required this.voiceOutput,
    required this.languageTag,
    required this.statusNotifier,
    required this.onSelected,
    this.initialSttStatus = NeuralSttStatus.empty,
    this.speechInput,
    this.sttStatusNotifier,
    this.onSttUpdated,
  });

  final VoicePackStatus initialStatus;
  final VoiceOutput voiceOutput;
  final String languageTag;
  final ValueNotifier<VoicePackStatus> statusNotifier;
  final ValueChanged<VoicePackStatus> onSelected;
  final NeuralSttStatus initialSttStatus;
  final SpeechInput? speechInput;
  final ValueNotifier<NeuralSttStatus>? sttStatusNotifier;
  final ValueChanged<NeuralSttStatus>? onSttUpdated;

  @override
  State<_StudioVoicePickerSheet> createState() =>
      _StudioVoicePickerSheetState();
}

class _StudioVoicePickerSheetState extends State<_StudioVoicePickerSheet> {
  late VoicePackStatus _st;
  late NeuralSttStatus _stt;
  String? _previewingId;

  @override
  void initState() {
    super.initState();
    _st = widget.initialStatus;
    _stt = widget.initialSttStatus;
    widget.statusNotifier.addListener(_onPackUpdate);
    widget.sttStatusNotifier?.addListener(_onSttUpdate);
  }

  @override
  void dispose() {
    widget.statusNotifier.removeListener(_onPackUpdate);
    widget.sttStatusNotifier?.removeListener(_onSttUpdate);
    super.dispose();
  }

  void _onPackUpdate() {
    if (!mounted) return;
    setState(() => _st = widget.statusNotifier.value);
  }

  void _onSttUpdate() {
    if (!mounted || widget.sttStatusNotifier == null) return;
    setState(() => _stt = widget.sttStatusNotifier!.value);
  }

  Future<void> _startSttDownload() async {
    final sp = widget.speechInput;
    if (sp == null) return;
    HapticFeedback.mediumImpact();
    setState(() {
      _stt = _stt.copyWith(downloading: true, progress: 0.02, status: 'downloading');
    });
    widget.sttStatusNotifier?.value = _stt;
    await sp.downloadNeuralStt();
  }

  Future<void> _deleteSttPack() async {
    final sp = widget.speechInput;
    if (sp == null) return;
    HapticFeedback.selectionClick();
    final updated = await sp.deleteNeuralStt();
    if (!mounted) return;
    setState(() => _stt = updated);
    widget.sttStatusNotifier?.value = updated;
    widget.onSttUpdated?.call(updated);
  }

  Future<void> _pickVoice(String id) async {
    HapticFeedback.selectionClick();
    final updated = await widget.voiceOutput.setVoice(id);
    if (!mounted) return;
    setState(() => _st = updated);
    widget.statusNotifier.value = updated;
    widget.onSelected(updated);
  }

  Future<void> _preview(String id) async {
    HapticFeedback.lightImpact();
    setState(() => _previewingId = id);
    await widget.voiceOutput.previewVoice(id, language: widget.languageTag);
    if (mounted) {
      Future<void>.delayed(const Duration(seconds: 2), () {
        if (mounted && _previewingId == id) {
          setState(() => _previewingId = null);
        }
      });
    }
  }

  Future<void> _startDownload() async {
    HapticFeedback.mediumImpact();
    setState(() {
      _st = _st.copyWith(downloading: true, progress: 0.02, status: 'downloading');
    });
    widget.statusNotifier.value = _st;
    await widget.voiceOutput.downloadVoicePack();
  }

  Future<void> _deletePack() async {
    HapticFeedback.selectionClick();
    final updated = await widget.voiceOutput.deleteVoicePack();
    if (!mounted) return;
    setState(() => _st = updated);
    widget.statusNotifier.value = updated;
    widget.onSelected(updated);
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final cs = theme.colorScheme;
    final qc = theme.extension<QuantaColors>()!;
    final isDark = theme.brightness == Brightness.dark;
    final hairline = isDark ? const Color(0xFF232732) : const Color(0xFFE6E8EE);
    final cardSurface = isDark ? const Color(0xFF141820) : const Color(0xFFF7F8FA);

    final isAppleNativeVoices =
        NativeEngine.isIOS || _st.status == 'apple_native';

    return SafeArea(
      child: ConstrainedBox(
        constraints: BoxConstraints(
          maxHeight: MediaQuery.of(context).size.height * 0.78,
        ),
        child: Padding(
          padding: const EdgeInsets.fromLTRB(18, 2, 18, 20),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          context.tr('Studio Voices', 'Voix Studio'),
                          style: theme.textTheme.titleMedium?.copyWith(
                            fontWeight: FontWeight.w700,
                            letterSpacing: -0.3,
                          ),
                        ),
                        const SizedBox(height: 2),
                        Text(
                          isAppleNativeVoices
                              ? context.tr(
                                  'Built-in Apple Neural voices · offline · all languages',
                                  'Voix Neuronales Apple intégrées · hors ligne · toutes langues',
                                )
                              : context.tr(
                                  '10 offline neural voices · 31 languages · 44.1 kHz',
                                  '10 voix neuronales hors ligne · 31 langues · 44.1 kHz',
                                ),
                          style: theme.textTheme.bodySmall?.copyWith(
                            color: qc.mutedText,
                          ),
                        ),
                      ],
                    ),
                  ),
                  if (_st.installed && !isAppleNativeVoices)
                    IconButton(
                      tooltip: context.tr('Remove pack (138 MB)', 'Supprimer le pack (138 Mo)'),
                      onPressed: _deletePack,
                      icon: Icon(Icons.delete_outline_rounded, size: 20, color: qc.mutedText),
                    ),
                ],
              ),
              const SizedBox(height: 12),
              // Status / Download Banner
              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(12),
                decoration: BoxDecoration(
                  color: cardSurface,
                  borderRadius: BorderRadius.circular(14),
                  border: Border.all(color: hairline),
                ),
                child: _st.installed
                    ? Row(
                        children: [
                          const Icon(
                            Icons.verified_rounded,
                            size: 18,
                            color: Color(0xFF10B981),
                          ),
                          const SizedBox(width: 8),
                          Expanded(
                            child: Text(
                              isAppleNativeVoices
                                  ? context.tr(
                                      'Apple Neural Voices ready (built-in · 0 MB download)',
                                      'Voix Neuronales Apple prêtes (intégrées · 0 Mo)',
                                    )
                                  : context.tr(
                                      'Supertonic 3 Studio Pack ready (138 MB · offline)',
                                      'Pack Studio Supertonic 3 prêt (138 Mo · hors ligne)',
                                    ),
                              style: theme.textTheme.labelMedium?.copyWith(
                                fontWeight: FontWeight.w600,
                              ),
                            ),
                          ),
                        ],
                      )
                    : _st.downloading
                        ? Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                                Row(
                                  children: [
                                    Expanded(
                                      child: Column(
                                        crossAxisAlignment:
                                            CrossAxisAlignment.start,
                                        children: [
                                          Text(
                                            context.tr(
                                              'Downloading Studio Voices (${(_st.progress * 100).round()}%)...',
                                              'Téléchargement des Voix Studio (${(_st.progress * 100).round()}%)...',
                                            ),
                                            style: theme.textTheme.labelMedium
                                                ?.copyWith(
                                                  fontWeight: FontWeight.w600,
                                                ),
                                          ),
                                          if (DownloadSource.formatActiveSource(
                                            _st.activeSource,
                                            context.appLanguage,
                                          ).isNotEmpty)
                                            Text(
                                              context.tr(
                                                'Source: ${DownloadSource.formatActiveSource(_st.activeSource, context.appLanguage)}',
                                                'Source : ${DownloadSource.formatActiveSource(_st.activeSource, context.appLanguage)}',
                                              ),
                                              style: theme.textTheme.labelSmall
                                                  ?.copyWith(
                                                    fontFamily: 'monospace',
                                                    color: qc.mutedText,
                                                  ),
                                            ),
                                        ],
                                      ),
                                    ),
                                    TextButton(
                                      onPressed: () => unawaited(
                                        widget.voiceOutput.cancelVoicePackDownload(),
                                      ),
                                      child: Text(context.tr('Cancel', 'Annuler')),
                                    ),
                                  ],
                                ),
                              const SizedBox(height: 6),
                              ClipRRect(
                                borderRadius: BorderRadius.circular(99),
                                child: LinearProgressIndicator(
                                  value: _st.progress.clamp(0.02, 1.0),
                                  minHeight: 5,
                                  color: cs.onSurface,
                                  backgroundColor: hairline,
                                ),
                              ),
                            ],
                          )
                        : Row(
                            children: [
                              Expanded(
                                child: Column(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    Text(
                                      context.tr(
                                        'Upgrade from robotic system TTS',
                                        'Remplacer la voix système basique',
                                      ),
                                      style: theme.textTheme.labelMedium?.copyWith(
                                        fontWeight: FontWeight.w700,
                                      ),
                                    ),
                                    const SizedBox(height: 2),
                                    Text(
                                      context.tr(
                                        'One 138 MB pack unlocks all 10 studio voices across 31 languages.',
                                        'Un seul pack de 138 Mo débloque les 10 voix studio en 31 langues.',
                                      ),
                                      style: theme.textTheme.labelSmall?.copyWith(
                                        color: qc.mutedText,
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                              const SizedBox(width: 10),
                              FilledButton(
                                key: const Key('voice_pack_download_button'),
                                onPressed: _startDownload,
                                style: FilledButton.styleFrom(
                                  backgroundColor: cs.onSurface,
                                  foregroundColor: cs.surface,
                                  padding: const EdgeInsets.symmetric(
                                    horizontal: 14,
                                    vertical: 10,
                                  ),
                                ),
                                child: Text(
                                  context.tr('Get · 138 MB', '138 Mo'),
                                  style: const TextStyle(fontWeight: FontWeight.w700),
                                ),
                              ),
                            ],
                          ),
              ),
              if (!isAppleNativeVoices && widget.speechInput != null) ...[
                const SizedBox(height: 8),
                Container(
                  width: double.infinity,
                  padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
                  decoration: BoxDecoration(
                    color: cardSurface,
                    borderRadius: BorderRadius.circular(14),
                    border: Border.all(color: hairline),
                  ),
                  child: _stt.installed
                      ? Row(
                          children: [
                            const Icon(
                              Icons.graphic_eq_rounded,
                              size: 18,
                              color: Color(0xFF10B981),
                            ),
                            const SizedBox(width: 8),
                            Expanded(
                              child: Text(
                                context.tr(
                                  'Tarkh Neural STT ready · All 16 languages (${_stt.sizeMb} MB · offline)',
                                  'Dictée Neuronale Tarkh prête · 16 langues (${_stt.sizeMb} Mo · hors ligne)',
                                ),
                                style: theme.textTheme.labelMedium?.copyWith(
                                  fontWeight: FontWeight.w600,
                                ),
                              ),
                            ),
                            IconButton(
                              visualDensity: VisualDensity.compact,
                              tooltip: context.tr('Remove STT pack', 'Supprimer le pack dictée'),
                              onPressed: _deleteSttPack,
                              icon: Icon(Icons.delete_outline_rounded, size: 18, color: qc.mutedText),
                            ),
                          ],
                        )
                      : _stt.downloading
                          ? Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Row(
                                  children: [
                                    Expanded(
                                      child: Column(
                                        crossAxisAlignment:
                                            CrossAxisAlignment.start,
                                        children: [
                                          Text(
                                            context.tr(
                                              'Downloading Neural STT (${(_stt.progress * 100).round()}%)...',
                                              'Téléchargement Dictée Neuronale (${(_stt.progress * 100).round()}%)...',
                                            ),
                                            style: theme.textTheme.labelMedium
                                                ?.copyWith(
                                                  fontWeight: FontWeight.w600,
                                                ),
                                          ),
                                          if (DownloadSource.formatActiveSource(
                                            _stt.activeSource,
                                            context.appLanguage,
                                          ).isNotEmpty)
                                            Text(
                                              context.tr(
                                                'Source: ${DownloadSource.formatActiveSource(_stt.activeSource, context.appLanguage)}',
                                                'Source : ${DownloadSource.formatActiveSource(_stt.activeSource, context.appLanguage)}',
                                              ),
                                              style: theme.textTheme.labelSmall
                                                  ?.copyWith(
                                                    fontFamily: 'monospace',
                                                    color: qc.mutedText,
                                                  ),
                                            ),
                                        ],
                                      ),
                                    ),
                                    TextButton(
                                      onPressed: () => unawaited(
                                        widget.speechInput!.cancelNeuralSttDownload(),
                                      ),
                                      child: Text(context.tr('Cancel', 'Annuler')),
                                    ),
                                  ],
                                ),
                                const SizedBox(height: 6),
                                ClipRRect(
                                  borderRadius: BorderRadius.circular(99),
                                  child: LinearProgressIndicator(
                                    value: _stt.progress.clamp(0.02, 1.0),
                                    minHeight: 5,
                                    color: cs.onSurface,
                                    backgroundColor: hairline,
                                  ),
                                ),
                              ],
                            )
                          : Row(
                              children: [
                                Expanded(
                                  child: Column(
                                    crossAxisAlignment: CrossAxisAlignment.start,
                                    children: [
                                      Text(
                                        context.tr(
                                          'Multilingual Neural Dictation (All 16 languages)',
                                          'Dictée Neuronale Multilingue (16 langues)',
                                        ),
                                        style: theme.textTheme.labelMedium?.copyWith(
                                          fontWeight: FontWeight.w700,
                                        ),
                                      ),
                                      const SizedBox(height: 2),
                                      Text(
                                        context.tr(
                                          'Offline Whisper INT8 · auto-matched to device RAM · language-locked, zero chimes.',
                                          'Whisper INT8 hors ligne · adapté à la RAM · langue verrouillée, zéro bip.',
                                        ),
                                        style: theme.textTheme.labelSmall?.copyWith(
                                          color: qc.mutedText,
                                        ),
                                      ),
                                    ],
                                  ),
                                ),
                                const SizedBox(width: 10),
                                FilledButton(
                                  key: const Key('neural_stt_download_button'),
                                  onPressed: _startSttDownload,
                                  style: FilledButton.styleFrom(
                                    backgroundColor: cs.onSurface,
                                    foregroundColor: cs.surface,
                                    padding: const EdgeInsets.symmetric(
                                      horizontal: 12,
                                      vertical: 8,
                                    ),
                                  ),
                                  child: Text(
                                    context.tr('${_stt.sizeMb} MB', '${_stt.sizeMb} Mo'),
                                    style: const TextStyle(fontWeight: FontWeight.w700),
                                  ),
                                ),
                              ],
                            ),
                ),
              ],
              const SizedBox(height: 14),
              // 2-Column Clean Voice Grid (5 Female + 5 Male)
              Flexible(
                child: SingleChildScrollView(
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      for (var row = 0; row < _st.voices.length; row += 2) ...[
                        if (row > 0) const SizedBox(height: 8),
                        Row(
                          children: [
                            for (var col = 0; col < 2; col++) ...[
                              if (col == 1) const SizedBox(width: 8),
                              Expanded(
                                child: (row + col < _st.voices.length)
                                    ? _buildVoiceTile(
                                        context,
                                        _st.voices[row + col],
                                        isDark: isDark,
                                        hairline: hairline,
                                      )
                                    : const SizedBox.shrink(),
                              ),
                            ],
                          ],
                        ),
                      ],
                    ],
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildVoiceTile(
    BuildContext context,
    NeuralVoicePreset v, {
    required bool isDark,
    required Color hairline,
  }) {
    final theme = Theme.of(context);
    final cs = theme.colorScheme;
    final qc = theme.extension<QuantaColors>()!;
    final selected = v.id.toLowerCase() == _st.voiceId.toLowerCase();
    final previewing = _previewingId == v.id;
    return InkWell(
      key: Key('voice_preset_${v.id}'),
      borderRadius: BorderRadius.circular(14),
      onTap: () => unawaited(_pickVoice(v.id)),
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 160),
        padding: const EdgeInsets.fromLTRB(12, 9, 6, 9),
        decoration: BoxDecoration(
          color: selected
              ? cs.onSurface
              : (isDark ? const Color(0xFF12151C) : Colors.white),
          borderRadius: BorderRadius.circular(14),
          border: Border.all(
            color: selected ? cs.onSurface : hairline,
          ),
        ),
        child: Row(
          children: [
            Expanded(
              child: Column(
                mainAxisAlignment: MainAxisAlignment.center,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      Flexible(
                        child: Text(
                          v.name,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: theme.textTheme.labelLarge?.copyWith(
                            fontWeight: FontWeight.w700,
                            color: selected ? cs.surface : cs.onSurface,
                          ),
                        ),
                      ),
                      const SizedBox(width: 5),
                      Text(
                        v.id,
                        style: theme.textTheme.labelSmall?.copyWith(
                          fontWeight: FontWeight.w600,
                          color: selected
                              ? cs.surface.withValues(alpha: 0.65)
                              : qc.mutedText,
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 2),
                  Text(
                    v.style,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.labelSmall?.copyWith(
                      color: selected
                          ? cs.surface.withValues(alpha: 0.75)
                          : qc.mutedText,
                      fontSize: 10.5,
                    ),
                  ),
                ],
              ),
            ),
            IconButton(
              visualDensity: VisualDensity.compact,
              padding: EdgeInsets.zero,
              constraints: const BoxConstraints.tightFor(
                width: 30,
                height: 30,
              ),
              tooltip: context.tr('Preview', 'Écouter'),
              onPressed: () => unawaited(_preview(v.id)),
              icon: Icon(
                previewing
                    ? Icons.graphic_eq_rounded
                    : Icons.play_arrow_rounded,
                size: 18,
                color: selected ? cs.surface : cs.onSurface,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

/// Compact animated 3-bar acoustic pulse + listening dots widget used inside
/// the live streaming user caption bubble to provide instant kinetic feedback.
class _LiveListeningPulse extends StatefulWidget {
  const _LiveListeningPulse({
    required this.level,
    required this.color,
    this.compact = false,
  });

  final double level;
  final Color color;
  final bool compact;

  @override
  State<_LiveListeningPulse> createState() => _LiveListeningPulseState();
}

class _LiveListeningPulseState extends State<_LiveListeningPulse>
    with SingleTickerProviderStateMixin {
  late final AnimationController _ctrl;

  @override
  void initState() {
    super.initState();
    _ctrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1100),
    )..repeat();
  }

  @override
  void dispose() {
    _ctrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final maxH = widget.compact ? 14.0 : 18.0;
    final minH = widget.compact ? 4.0 : 5.0;
    final barW = widget.compact ? 2.6 : 3.2;
    final lvl = widget.level.clamp(0.0, 1.0);
    return SizedBox(
      width: widget.compact ? 14 : 18,
      height: maxH,
      child: AnimatedBuilder(
        animation: _ctrl,
        builder: (context, _) {
          final phase = _ctrl.value * 2.0 * math.pi;
          return Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            crossAxisAlignment: CrossAxisAlignment.center,
            children: List.generate(3, (i) {
              final wave = 0.5 + 0.5 * math.sin(phase + i * 1.15);
              final centerBoost = i == 1 ? 1.0 : 0.78;
              final energyScale = (0.34 + lvl * 0.66).clamp(0.34, 1.0);
              final h =
                  (minH + (maxH - minH) * wave * centerBoost * energyScale)
                      .clamp(minH, maxH);
              return Container(
                width: barW,
                height: h,
                decoration: BoxDecoration(
                  color: widget.color.withValues(
                    alpha: (0.65 + 0.35 * wave).clamp(0.65, 1.0),
                  ),
                  borderRadius: BorderRadius.circular(99),
                ),
              );
            }),
          );
        },
      ),
    );
  }
}

/// Ultra-low-latency streaming TTS chunker for Tarkh Voice (3-stage progressive ramp):
/// - Stage 1 (Chunk #1, offset == 0): flushes eagerly on first micro-phrase (>= 18 chars
///   on `,`, `:`, `;`, `(` OR >= 4 complete words once >= 22 chars) so voice starts immediately.
/// - Stage 2 (Chunk #2 bridge, 0 < offset < 72): flushes fast on clause >= 28 chars OR
///   clean word boundary >= 52 chars (>= 6 words) so Supertonic finishes synthesizing Chunk #2
///   BEFORE Chunk #1 finishes playing (zero dead silence gap after phrase #1!).
/// - Stage 3 (Chunk #3+, offset >= 72): keeps smooth pipelined 38-74 char clauses (~1.2-2.2s
///   audio / ~0.8-1.2s synth) so no chunk ever bloats into a multi-second synthesis stall.
class VoiceTtsChunker {
  const VoiceTtsChunker._();

  static const int firstClauseMinChars = 12;
  static const int firstWordBoundaryMinChars = 15;
  static const int firstWordBoundaryMinWords = 3;
  static const int secondChunkMaxOffset = 64;
  static const int secondClauseMinChars = 24;
  static const int secondWordBoundaryMinChars = 48;
  static const int secondWordBoundaryMinWords = 6;
  static const int nextClauseMinChars = 38;
  static const int nextWordBoundaryMinChars = 74;
  static const int nextWordBoundaryMinWords = 8;

  static final RegExp _sentenceRe = RegExp(r'([.!?\n。！？]+)(\s+|$)');
  static final RegExp _clausePunctRe = RegExp(r'([,;:)，；：、]+)(\s+|$)');

  static bool _isDecimalDot(String text, int dotIdx) {
    if (dotIdx <= 0 || text[dotIdx] != '.') return false;
    final prev = text.codeUnitAt(dotIdx - 1);
    final prevIsDigit = prev >= 48 && prev <= 57;
    if (!prevIsDigit) return false;
    if (dotIdx + 1 >= text.length) return true;
    final next = text.codeUnitAt(dotIdx + 1);
    return next >= 48 && next <= 57;
  }

  static ({List<String> chunks, int nextOffset}) extractChunks(
    String fullText, {
    required int spokenOffset,
    required bool flushTail,
  }) {
    final chunks = <String>[];
    var offset = spokenOffset.clamp(0, fullText.length);
    if (offset >= fullText.length) {
      return (chunks: chunks, nextOffset: offset);
    }

    while (offset < fullText.length) {
      final remaining = fullText.substring(offset);
      if (remaining.trim().isEmpty) break;
      final isFirst = offset == 0 && chunks.isEmpty;

      // 1. Check complete sentence boundaries (. ! ? \n and CJK terminators)
      var matchedSentence = false;
      for (final m in _sentenceRe.allMatches(remaining)) {
        final punct = m.group(1) ?? '';
        final trailing = m.group(2) ?? '';
        // Protect decimal numbers (e.g. "3.14", "2.5") and trailing bare "." while still streaming
        if (punct == '.' && _isDecimalDot(remaining, m.start)) {
          continue;
        }
        if (!flushTail && punct == '.' && trailing.isEmpty) {
          // Wait 1 token on bare trailing "." in case it is an abbreviation or decimal
          continue;
        }
        final piece = remaining.substring(0, m.end).trim();
        // Avoid firing an entire 5-step Supertonic diffusion pass on a tiny 4-10 char
        // mid-stream sentence tail (e.g. "now." after a comma split); merge it into the
        // next sentence unless this is chunk #1 or final flushTail.
        final minSentenceChars = (!isFirst && !flushTail) ? 14 : 2;
        if (piece.length >= minSentenceChars) {
          chunks.add(piece);
          offset += m.end;
          matchedSentence = true;
          break;
        }
      }
      if (matchedSentence) {
        continue;
      }

      if (flushTail) {
        final tail = remaining.trim();
        if (tail.isNotEmpty) {
          chunks.add(tail);
        }
        offset = fullText.length;
        break;
      }

      // 2. Streaming mid-sentence micro-phrase / clause flushing
      if (isFirst) {
        // 2a. Natural micro-phrase punctuation (, : ; ) or right before ()
        var bestCut = -1;
        for (final m in _clausePunctRe.allMatches(remaining)) {
          final trailing = m.group(2) ?? '';
          if (trailing.isEmpty && !remaining.substring(m.start, m.end).contains(RegExp(r'[，；：、]'))) {
            continue;
          }
          final piece = remaining.substring(0, m.end).trim();
          if (piece.length >= firstClauseMinChars) {
            bestCut = m.end;
            break;
          }
        }
        final openParenIdx = remaining.indexOf('(');
        if (openParenIdx >= firstClauseMinChars) {
          final beforeParen = remaining.substring(0, openParenIdx).trim();
          if (beforeParen.length >= firstClauseMinChars &&
              (bestCut < 0 || openParenIdx < bestCut)) {
            bestCut = openParenIdx;
          }
        }
        if (bestCut > 0) {
          final piece = remaining.substring(0, bestCut).trim();
          if (piece.isNotEmpty) {
            chunks.add(piece);
            offset += bestCut;
            continue;
          }
        }

        // 2b. Clean word boundary once >= 4 complete words AND >= 22 chars
        final lastSpace = remaining.lastIndexOf(' ');
        if (lastSpace >= firstWordBoundaryMinChars) {
          // Walk forward from index 0 to find the earliest clean word boundary that
          // satisfies BOTH >= 4 complete words AND >= 22 chars (keeps chunk #1 ultra-crisp).
          var wordCount = 0;
          var inWord = false;
          var chosenCut = -1;
          for (var i = 0; i < remaining.length; i++) {
            final isWs = remaining.codeUnitAt(i) <= 32;
            if (!isWs && !inWord) {
              inWord = true;
            } else if (isWs && inWord) {
              inWord = false;
              wordCount += 1;
              final cand = remaining.substring(0, i).trim();
              if (wordCount >= firstWordBoundaryMinWords &&
                  cand.length >= firstWordBoundaryMinChars) {
                chosenCut = i + 1;
                break;
              }
            }
          }
          if (chosenCut > 0) {
            final piece = remaining.substring(0, chosenCut).trim();
            if (piece.isNotEmpty) {
              chunks.add(piece);
              offset += chosenCut;
              continue;
            }
          }
        }
        break;
      } else {
        // Stage 2 (Chunk #2 bridge) vs Stage 3 (Chunk #3+ steady-state):
        // Keep Chunk #2 fast (28/52 chars) so it finishes synthesizing while Chunk #1 is still
        // playing, and cap Chunk #3+ at 38/74 chars to avoid 5s+ single-chunk synth stalls.
        final isSecondStage = offset < secondChunkMaxOffset;
        final clauseMin = isSecondStage ? secondClauseMinChars : nextClauseMinChars;
        final wordMinChars =
            isSecondStage ? secondWordBoundaryMinChars : nextWordBoundaryMinChars;
        final wordMinWords =
            isSecondStage ? secondWordBoundaryMinWords : nextWordBoundaryMinWords;
        var clauseCut = -1;
        for (final m in _clausePunctRe.allMatches(remaining)) {
          final trailing = m.group(2) ?? '';
          if (trailing.isEmpty && !remaining.substring(m.start, m.end).contains(RegExp(r'[，；：、]'))) {
            continue;
          }
          final piece = remaining.substring(0, m.end).trim();
          if (piece.length >= clauseMin) {
            clauseCut = m.end;
            break;
          }
        }
        if (clauseCut > 0) {
          final piece = remaining.substring(0, clauseCut).trim();
          if (piece.isNotEmpty) {
            chunks.add(piece);
            offset += clauseCut;
            continue;
          }
        }
        if (remaining.length >= wordMinChars + 4) {
          // Pick the earliest clean word boundary meeting both char & word thresholds
          // so progressive chunks stay crisp and never bloat past ~74 chars.
          var wordCount = 0;
          var inWord = false;
          var chosenCut = -1;
          for (var i = 0; i < remaining.length; i++) {
            final isWs = remaining.codeUnitAt(i) <= 32;
            if (!isWs && !inWord) {
              inWord = true;
            } else if (isWs && inWord) {
              inWord = false;
              wordCount += 1;
              final cand = remaining.substring(0, i).trim();
              if (wordCount >= wordMinWords && cand.length >= wordMinChars) {
                chosenCut = i + 1;
                break;
              }
            }
          }
          if (chosenCut > 0) {
            final piece = remaining.substring(0, chosenCut).trim();
            if (piece.isNotEmpty) {
              chunks.add(piece);
              offset += chosenCut;
              continue;
            }
          }
        }
        break;
      }
    }

    return (chunks: chunks, nextOffset: offset);
  }
}

/// Lightweight multilingual End-of-Utterance (EOU) turn-taking heuristic mirroring
/// native Android `EndOfUtteranceHeuristic` for both live STT fallback and unit tests.
class VoiceEndOfUtterance {
  const VoiceEndOfUtterance._();

  static const int completeSilenceMs = 620;
  static const int neutralSilenceMs = 800;
  static const int incompleteSilenceMs = 1150;

  static const Set<String> _continuationWords = {
    // English
    'and', 'or', 'but', 'so', 'because', 'that', 'which', 'who',
    'with', 'for', 'to', 'of', 'in', 'on', 'at', 'from', 'if',
    'when', 'while', 'like', 'about', 'the', 'a', 'an',
    // French
    'et', 'ou', 'où', 'mais', 'donc', 'car', 'parce', 'que', 'qui',
    'dont', 'avec', 'pour', 'de', 'du', 'des', 'le', 'la', 'les',
    'un', 'une', 'dans', 'sur', 'par', 'si', 'quand', 'comme', 'en',
    'à', 'au', 'aux',
    // Elided trailing French stems
    'qu', 'd', 'l', 'j', 'n', 's', 'c',
  };

  static const Set<String> _openerWords = {
    // English 1-word conversational openers/corrections
    'no', 'nope', 'yes', 'yeah', 'yep', 'wait', 'actually', 'well', 'so', 'then',
    'hey', 'ok', 'okay', 'sorry', 'excuse', 'hmm', 'uh', 'um',
    // French 1-word conversational openers/corrections
    'non', 'oui', 'ouais', 'attends', 'attendez', 'alors', 'donc', 'mais', 'bon',
    'ben', 'eh', 'euh', 'salut', 'pardon', 'voila', 'voilà', 'daccord',
  };

  static final RegExp _spaceRe = RegExp(r'\s+');
  static final RegExp _trimPunctRe = RegExp(
    r'^[.,!?;:()\[\]"«»“”‘’…\-]+|[.,!?;:()\[\]"«»“”‘’…\-]+$',
  );

  static bool isLikelyIncomplete(String rawPartial) =>
      silenceGraceMs(rawPartial) == incompleteSilenceMs;

  static int silenceGraceMs(String rawPartial) {
    final text = rawPartial.trim();
    if (text.isEmpty) return neutralSilenceMs;

    if (text.endsWith('...') ||
        text.endsWith('…') ||
        text.endsWith(',') ||
        text.endsWith(':') ||
        text.endsWith(';') ||
        text.endsWith('،') ||
        text.endsWith('、') ||
        text.endsWith('，') ||
        text.endsWith('：') ||
        text.endsWith('；') ||
        text.endsWith("'") ||
        text.endsWith('’')) {
      return incompleteSilenceMs;
    }

    final lastChar = text[text.length - 1];
    final isQuestion = lastChar == '?' || lastChar == '？';
    final hasTerminalPunct = lastChar == '.' ||
        lastChar == '!' ||
        isQuestion ||
        lastChar == '。' ||
        lastChar == '！';

    final rawTokens = text.split(_spaceRe).where((w) => w.isNotEmpty).toList();
    if (rawTokens.isEmpty) return neutralSilenceMs;
    final words = rawTokens
        .map((w) => w.replaceAll(_trimPunctRe, '').toLowerCase())
        .where((w) => w.isNotEmpty)
        .toList();
    if (words.isEmpty) return neutralSilenceMs;

    final lastWord = words.last;
    if (!isQuestion && _continuationWords.contains(lastWord)) {
      return incompleteSilenceMs;
    }
    if (words.length == 1 && !isQuestion && _openerWords.contains(words.first)) {
      return incompleteSilenceMs;
    }
    if (words.length == 2 &&
        !isQuestion &&
        ((words[0] == 'en' && words[1] == 'fait') ||
            (words[0] == 'yes' && words[1] == 'but') ||
            (words[0] == 'oui' && words[1] == 'mais') ||
            (words[0] == 'no' && words[1] == 'but') ||
            (words[0] == 'non' && words[1] == 'mais') ||
            (words[0] == 'no' && words[1] == 'wait') ||
            (words[0] == 'non' && words[1] == 'attends'))) {
      return incompleteSilenceMs;
    }
    final rawLast = rawTokens.last;
    if (rawLast.endsWith("'") || rawLast.endsWith('’')) {
      return incompleteSilenceMs;
    }

    if (hasTerminalPunct) {
      return completeSilenceMs;
    }
    if (words.length <= 2) {
      return incompleteSilenceMs;
    }
    if (words.length >= 4) {
      return completeSilenceMs;
    }
    return neutralSilenceMs;
  }
}

/// Helper for merging additive conversational continuations cleanly, while
/// replacing interrupted prompts when the user pivots or corrects their question.
class VoiceContinuationHelper {
  const VoiceContinuationHelper._();

  static final RegExp _pivotOrCorrectionRe = RegExp(
    r'^(?:'
    r'non|no|nope|nah|plut[oô]t|en\s+fait|finalement|actually|instead|'
    r'oublie|forget|laisse\s+tomber|never\s*mind|pas\s+[cç]a|not\s+that|'
    r'qu[\x27’]est[\s-]ce|quel(?:le)?s?|comment|pourquoi|o[uù]\s+est|qui\s+est|'
    r'est[\s-]ce\s+que|peux[\s-]tu|pouvez[\s-]vous|dis[\s-]moi|lis[\s-]moi|lis|'
    r'd[eé]cris|regarde|montre|fais[\s-]moi|cherche|recherche|'
    r'what(?:\s+is|\x27s|\s+are|\s+about)?|which|where|who|how|why|'
    r'can\s+you|could\s+you|tell\s+me|read|describe|show\s+me|look\s+at|'
    r'search|do\s+a|check'
    r')\b',
    caseSensitive: false,
  );

  /// Returns true when [addition] is a correction, pivot, or fresh standalone
  /// question (e.g. "Non, qu'est-ce qui est écrit en bleu ?") that should
  /// replace an early-interrupted prompt instead of concatenating onto it.
  static bool isCorrectionOrPivot(String addition) {
    final clean = addition.trim();
    if (clean.isEmpty) return false;
    return _pivotOrCorrectionRe.hasMatch(clean);
  }

  static String mergeAdditivePrompt(String previousUser, String addition) {
    final prev = previousUser.trim().replaceAll(RegExp(r'(\.\.\.|…)+$'), '').trim();
    final add = addition.trim();
    if (prev.isEmpty) return add;
    if (add.isEmpty) return prev;
    if (isCorrectionOrPivot(add)) return add;
    if (prev.toLowerCase().endsWith(add.toLowerCase())) return prev;
    return '$prev $add';
  }
}

/// Adaptive Live Video & Photo resolution and smart frame-gating policy.
class VoiceVisionPolicy {
  const VoiceVisionPolicy._();

  static const int fastMaxDim = 448;
  static const int fastQuality = 82;
  static const String fastDetail = 'low';

  static const int hdMaxDim = 768;
  static const int hdQuality = 86;
  static const String hdDetail = 'high';

  static const int photoMaxDim = 1024;
  static const int photoQuality = 84;
  static const String photoFastDetail = 'medium';

  static const int screenMaxDim = 784;
  static const int screenQuality = 88;
  static const String screenDetail = 'medium';

  static const int screenHdMaxDim = 1024;
  static const int screenHdQuality = 90;
  static const String screenHdDetail = 'high';

  static final RegExp _screenHdKeywordRe = RegExp(
    r'\b('
    r'document|documents|note|notes|bloc|page|pages|paragraphe|paragraphes|'
    r'article|rapport|email|mail|lettre|contrat|facture|tableau|table|ligne|lignes|'
    r'avis|penses|critique|corrige|corriger|correction|orthographe|faute|fautes|'
    r'resume|resumer|resumes|synthese|synthetise|relis|relire|analyse|analyser|'
    r'review|feedback|proofread|summarize|summary|typo|typos|grammar|paragraph|essay|doc|pdf'
    r')\b',
  );

  static final RegExp _hdKeywordRe = RegExp(
    r'\b('
    r'lis|lire|lisez|ecrit|ecrite|ecrits|ecrites|ecriture|inscrit|inscrite|'
    r'texte|textes|etiquette|etiquettes|code|codes|numero|numeros|'
    r'chiffre|chiffres|prix|ingredient|ingredients|ecran|ecrans|'
    r'detail|details|detaille|detaillee|zoom|zoome|zoomer|agrandi|agrandis|agrandir|'
    r'petit\s+texte|en\s+petit|petites?\s+lettres?|marque|quel\s+modele|de\s+plus\s+pres|'
    r'read|reading|text|written|label|labels|number|numbers|'
    r'price|prices|screen|screens|small|zoom|zoomed|zooming|closer|look\s+closer|'
    r'brand|what\s+model|which\s+model|'
    r'detailed|fine\s+print|caption|captions|subtitle|subtitles|serial|barcode|qr'
    r')\b',
  );

  static final RegExp _explicitVisualCueRe = RegExp(
    r'\b('
    r'look|see|seeing|show|showing|watch|holding|camera|frame|screen|photo|picture|'
    r'draw|drawing|drew|sketch|shape|shapes|document|note|notes|notepad|page|review|feedback|'
    r'what\s+is\s+this|what\s+is\s+that|whats\s+this|whats\s+that|'
    r'this\s+one|that\s+one|new\s+one|another\s+one|next\s+one|now\s+look|here\s+is|'
    r'color|colour|background|around|behind|front|left|right|top|bottom|'
    r'regarde|regardez|vois|voyez|montre|montrer|camera|ecran|image|photo|'
    r'dessin|dessine|dessiner|forme|formes|croquis|schema|bloc|note|notes|document|page|avis|penses|critique|corrige|'
    r'c\s*est\s+quoi|qu\s*est\s+ce\s+que|celui\s+la|celle\s+la|nouveau|nouvelle|autre|'
    r'maintenant|voici|tiens|devant|derriere|couleur|autour'
    r')\b',
  );

  static final RegExp _correctionOrFollowUpRe = RegExp(
    r'^(?:'
    r'no|nope|nah|actually|yes\s+but|yeah\s+but|wait|sorry|not\s+a|it\s*s\s+a|it\s+is\s+a|'
    r'that\s*s\s+a|that\s+is\s+a|it\s*s\s+not|it\s+is\s+not|why|how|explain|remember|'
    r'tell\s+me\s+more|what\s+did\s+i|i\s+said|i\s+told\s+you|'
    r'non|en\s+fait|oui\s+mais|attends|attendez|pardon|pas\s+un|pas\s+une|'
    r'c\s*est\s+un|c\s*est\s+une|ce\s+n\s*est\s+pas|pourquoi|comment|explique|rappelle|'
    r'dis\s+moi\s+plus|je\s+t\s*ai\s+dit|j\s*ai\s+dit'
    r')\b',
  );

  static String _foldDiacritics(String input) {
    final lower = input.toLowerCase();
    final buf = StringBuffer();
    for (var i = 0; i < lower.length; i++) {
      final ch = lower[i];
      switch (ch) {
        case 'à':
        case 'â':
        case 'ä':
        case 'á':
        case 'ã':
          buf.write('a');
        case 'é':
        case 'è':
        case 'ê':
        case 'ë':
          buf.write('e');
        case 'î':
        case 'ï':
        case 'í':
        case 'ì':
          buf.write('i');
        case 'ô':
        case 'ö':
        case 'ó':
        case 'ò':
        case 'õ':
          buf.write('o');
        case 'ù':
        case 'û':
        case 'ü':
        case 'ú':
          buf.write('u');
        case 'ç':
          buf.write('c');
        case 'œ':
          buf.write('oe');
        case 'æ':
          buf.write('ae');
        default:
          buf.write(ch);
      }
    }
    return buf.toString();
  }

  static String _normalizeForIntent(String input) => _foldDiacritics(input)
      .replaceAll(RegExp(r"[’']"), ' ')
      .replaceAll(RegExp(r'[^a-z0-9\s]+'), ' ')
      .replaceAll(RegExp(r'\s+'), ' ')
      .trim();

  static bool needsHdDetail(String text) {
    final trimmed = text.trim();
    if (trimmed.isEmpty) return false;
    final folded = _normalizeForIntent(trimmed);
    return _hdKeywordRe.hasMatch(folded);
  }

  static bool needsScreenHdDetail(String text) {
    final trimmed = text.trim();
    if (trimmed.isEmpty) return false;
    final folded = _normalizeForIntent(trimmed);
    return _hdKeywordRe.hasMatch(folded) || _screenHdKeywordRe.hasMatch(folded);
  }

  static ({int maxDim, int quality, String detail, bool isHd})
      screenProfileForPrompt(String text) {
    if (needsScreenHdDetail(text)) {
      return (
        maxDim: screenHdMaxDim,
        quality: screenHdQuality,
        detail: screenHdDetail,
        isHd: true,
      );
    }
    return (
      maxDim: screenMaxDim,
      quality: screenQuality,
      detail: screenDetail,
      isHd: false,
    );
  }

  static bool hasExplicitVisualCue(String text) {
    final norm = _normalizeForIntent(text);
    if (norm.isEmpty) return false;
    return _explicitVisualCueRe.hasMatch(norm);
  }

  static bool isPureCorrectionOrFollowUp(String text) {
    final norm = _normalizeForIntent(text);
    if (norm.isEmpty) return false;
    return _correctionOrFollowUpRe.hasMatch(norm) && !hasExplicitVisualCue(text) && !needsHdDetail(text);
  }

  /// Decides whether a Live Video voice turn should capture and attach a fresh camera frame
  /// or stay locked on the active image already in KV cache:
  /// - Always captures on the first visual turn, HD detail requests, or explicit visual cues.
  /// - Skips redundant/shaky capture on pure user corrections & follow-ups ("No, it's a graphic card",
  ///   "Yes, but...", "Why?") so lowering/tilting the phone never overwrites the subject with the desk.
  static bool shouldCaptureFreshLiveFrame(
    String text, {
    required bool hasVisualContext,
    required bool sceneChanged,
  }) {
    if (!hasVisualContext) return true;
    if (needsHdDetail(text) || hasExplicitVisualCue(text)) return true;
    if (isPureCorrectionOrFollowUp(text)) return false;
    return sceneChanged;
  }

  static String photoDetailForPrompt(String text) =>
      needsHdDetail(text) ? hdDetail : photoFastDetail;

  static ({int maxDim, int quality, String detail, bool isHd}) profileForPrompt(
    String text,
  ) {
    if (needsHdDetail(text)) {
      return (
        maxDim: hdMaxDim,
        quality: hdQuality,
        detail: hdDetail,
        isHd: true,
      );
    }
    return (
      maxDim: fastMaxDim,
      quality: fastQuality,
      detail: fastDetail,
      isHd: false,
    );
  }
}
