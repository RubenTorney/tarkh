import 'dart:async';
import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter/foundation.dart' show defaultTargetPlatform, TargetPlatform;
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:http/http.dart' as http;

import '../../../data/services/app_update_service.dart';
import '../../../data/services/bench_parser.dart';
import '../../../data/services/chat_archive.dart';
import '../../../data/services/context_benchmark.dart';
import '../../../data/services/github_report.dart';
import '../../../data/services/llama_client.dart';
import '../../../data/services/loop_guard.dart';
import '../../../data/services/native_engine.dart';
import '../../../data/services/prefs_store.dart';
import '../../../data/services/web_search.dart';
import '../../../domain/models/app_changelog.dart';
import '../../../domain/models/app_distribution.dart';
import '../../../domain/models/app_language.dart';
import '../../../domain/models/app_update_info.dart';
import '../../../domain/models/attachment.dart';
import '../../../domain/models/chat_message.dart';
import '../../../domain/models/chat_settings.dart';
import '../../../domain/models/download_source.dart';
import '../../../domain/models/exposure_policy.dart';
import '../../../domain/models/model_catalog.dart';
import '../../../domain/models/peer_pairing.dart';

enum EngineConnectionState { idle, checking, connected, offline, locked }

enum VisionAvailability { active, availableOff, unavailable }

enum TarkhDeviceRole { local, host, client }

/// Typed UI error channels so download, pairing/share, generation, storage,
/// network, general, and engine startup failures never cross-contaminate titles
/// or retry actions.
enum UiErrorKind {
  engineStart,
  download,
  share,
  generation,
  storage,
  network,
  general,
}

class UiError {
  const UiError({required this.kind, required this.message});
  final UiErrorKind kind;
  final String message;
}

class ChatViewModel extends ChangeNotifier {
  ChatViewModel({
    LlamaClient? client,
    PrefsStore? prefsStore,
    NativeEngine? nativeEngine,
    WebSearchService? webSearchService,
    ChatArchive? chatArchive,
    AppUpdateService? appUpdateService,
    bool? autoCheckUpdates,
    http.Client Function()? continuityClientFactory,
  }) : _client = client ?? LlamaClient(),
       _prefsStore = prefsStore ?? PrefsStore(),
       _native = nativeEngine ?? NativeEngine(),
       _webSearch = webSearchService ?? WebSearchService(),
       _archive = chatArchive,
       _appUpdateService = appUpdateService ?? AppUpdateService(),
       _autoCheckUpdatesOnInit =
           autoCheckUpdates ??
           (appUpdateService != null ||
               (client == null && nativeEngine == null)),
       _continuityClientFactory =
           continuityClientFactory ??
           (client == null ? http.Client.new : null);

  final LlamaClient _client;
  final PrefsStore _prefsStore;
  final NativeEngine _native;
  final WebSearchService _webSearch;
  final AppUpdateService _appUpdateService;
  final bool _autoCheckUpdatesOnInit;
  final http.Client Function()? _continuityClientFactory;
  Future<void> _pendingSave = Future.value();
  Future<void> _pendingArchive = Future.value();
  // The embedded server has one slot shared by chat and benchmarks.
  Future<void> _pendingSlotSave = Future.value();
  ChatArchive? _archive;
  String? _chatId;
  bool get hasChatArchive => _archive != null;

  ChatSettings _settings = const ChatSettings();
  ChatSettings get settings => _settings;
  String _t(String english, String french) =>
      _settings.language.text(english, french);
  bool _initialized = false;
  bool get initialized => _initialized;

  String _appVersion = AppUpdateService.defaultAppVersion;
  String get appVersion => _appVersion;
  AppUpdateInfo? _appUpdateInfo;
  AppUpdateInfo? get appUpdateInfo => _appUpdateInfo;
  String? _appUpdateError;
  String? get appUpdateError => _appUpdateError;
  DateTime? _appUpdateLastCheckedAt;
  DateTime? get appUpdateCheckedAt =>
      _appUpdateInfo?.checkedAt ?? _appUpdateLastCheckedAt;
  bool _isCheckingAppUpdate = false;
  bool get isCheckingAppUpdate => _isCheckingAppUpdate;
  String? _dismissedUpdateVersion;
  AppUpdateDownloadState _appUpdateDownloadState =
      const AppUpdateDownloadState();
  AppUpdateDownloadState get appUpdateDownloadState => _appUpdateDownloadState;

  bool _onboardingCompleted = true;
  bool get onboardingCompleted => _onboardingCompleted;

  String _voiceAvatarStyle = 'spectralOrb';
  String get voiceAvatarStyle => _voiceAvatarStyle;

  String _omniVoiceUrl = '';
  String get omniVoiceUrl => _omniVoiceUrl;

  Future<void> setVoiceAvatarStyle(String style) async {
    final next = style.trim().isEmpty ? 'spectralOrb' : style.trim();
    if (_voiceAvatarStyle == next) return;
    _voiceAvatarStyle = next;
    _notify();
    await _prefsStore.saveVoiceAvatarStyle(next);
  }

  Future<void> setOmniVoiceUrl(String url) async {
    final next = url.trim();
    if (_omniVoiceUrl == next) return;
    _omniVoiceUrl = next;
    _notify();
    await _prefsStore.saveOmniVoiceUrl(next);
  }
  bool get shouldShowOnboarding =>
      _initialized &&
      !_onboardingCompleted &&
      _nativeAvailable &&
      _localFiles.isEmpty;

  Future<void> completeOnboarding() async {
    if (!_onboardingCompleted) {
      _onboardingCompleted = true;
      _notify();
    }
    await _prefsStore.saveOnboardingCompleted(true);
  }

  Future<void> resetOnboarding() async {
    _onboardingCompleted = false;
    _notify();
    await _prefsStore.saveOnboardingCompleted(false);
  }

  bool get allowSelfUpdate => TarkhDistribution.allowSelfUpdate;
  bool get hasAvailableAppUpdate =>
      allowSelfUpdate && _appUpdateInfo?.hasUpdate == true;
  bool get showAppUpdateBanner =>
      allowSelfUpdate &&
      hasAvailableAppUpdate &&
      _dismissedUpdateVersion != _appUpdateInfo!.latestVersion;
  bool get isDownloadingAppUpdate => _appUpdateDownloadState.isActive;

  List<ReleasePatchEntry> _releaseHistory = kBundledTarkhChangelog;
  List<ReleasePatchEntry> get releaseHistory => _releaseHistory;
  bool _isLoadingReleaseHistory = false;
  bool get isLoadingReleaseHistory => _isLoadingReleaseHistory;

  Future<List<ReleasePatchEntry>> loadReleaseHistory({
    bool forceRefresh = false,
  }) async {
    if (_disposed) return _releaseHistory;
    if (_isLoadingReleaseHistory && !forceRefresh) return _releaseHistory;
    _isLoadingReleaseHistory = true;
    _notify();
    try {
      final merged = await _appUpdateService.fetchReleaseHistory(
        currentVersion: _appVersion,
        forceRefresh: forceRefresh,
      );
      if (_disposed) return _releaseHistory;
      _releaseHistory = merged;
      return _releaseHistory;
    } catch (_) {
      return _releaseHistory;
    } finally {
      _isLoadingReleaseHistory = false;
      _notify();
    }
  }

  SteerStatus? get steerStatus => _steerStatus;
  bool get togglingSteer => _togglingSteer;
  Set<String> get uncensoredModels => _uncensoredModels;

  Future<void> _persistModelUncensored(String modelId, bool enabled) async {
    final id = modelId.trim();
    if (id.isEmpty) return;
    final next = Set<String>.from(_uncensoredModels);
    if (enabled) {
      next.add(id);
    } else {
      next.remove(id);
    }
    _uncensoredModels = Set.unmodifiable(next);
    if (!_disposed) _notify();
    await _prefsStore.saveUncensoredModels(_uncensoredModels);
  }

  Future<void> refreshSteerStatus() async {
    final current = policy;
    if (!current.allowed || _disposed) return;
    final key = _settings.useEmbedded
        ? (_nativeSession?.key ?? '')
        : _settings.apiKey;
    final st = await _client.fetchSteerStatus(current, key);
    if (_disposed) return;
    _steerStatus = st;
    _notify();
  }

  /// Speculatively pre-encodes a live video frame into quanta_core's 4-slot LRU Vision Cache
  /// while the user is still speaking, yielding ~0 ms perceived Vision latency at turn commit!
  Future<bool> preencodeVisionBytes(
    Uint8List imageBytes, {
    String mime = 'image/jpeg',
    String detail = 'low',
  }) async {
    final current = policy;
    if (!current.allowed || _disposed || _isGenerating || imageBytes.isEmpty) {
      return false;
    }
    final key = _settings.useEmbedded
        ? (_nativeSession?.key ?? '')
        : _settings.apiKey;
    final dataUrl = 'data:$mime;base64,${base64Encode(imageBytes)}';
    return _client.preencodeVisionFrame(
      current,
      key,
      dataUrl: dataUrl,
      detail: detail,
    );
  }

  /// Immediately releases lazy-loaded mmproj Vision weights (~687 MiB) back to the OS
  /// when closing Tarkh Voice / Live Video.
  Future<void> unloadVisionCache() async {
    final current = policy;
    if (!current.allowed || _disposed) return;
    final key = _settings.useEmbedded
        ? (_nativeSession?.key ?? '')
        : _settings.apiKey;
    await _client.unloadVision(current, key);
  }

  /// Pre-warms the exact ChatML system-prompt KV prefix cache (`/v1/kv/prewarm`) as soon
  /// as Tarkh Voice / Live Video opens so Turn 1 hits 100% system prefix cache with zero
  /// re-prefill.
  Future<bool> prewarmLiveSession({
    required String systemPrompt,
    AppLanguage? responseLanguage,
    bool disableThink = true,
  }) async {
    final current = policy;
    if (!current.allowed || _disposed || _isGenerating || systemPrompt.trim().isEmpty) {
      return false;
    }
    final key = _settings.useEmbedded
        ? (_nativeSession?.key ?? '')
        : _settings.apiKey;
    final body = buildChatRequest(
      settings: requestSettings,
      text: ' ',
      attachments: const [],
      history: const [],
      stream: false,
      capabilities: _caps,
      disableThink: disableThink,
      enforceResponseLanguage: false,
      responseLanguageOverride: responseLanguage,
      extraSystemPrompt: systemPrompt,
    );
    final rawMsgs = body['messages'];
    if (rawMsgs is! List || rawMsgs.isEmpty) return false;
    final sysMsg = rawMsgs.first;
    if (sysMsg is! Map<String, dynamic>) return false;
    return _client.prewarmKv(
      current,
      key,
      messages: [sysMsg],
    );
  }

  /// Speculatively encodes and prefills a live camera frame or staged Voice PiP photo
  /// into the live ChatML KV + DeltaNet cache using preemptible `open_media_prefix: true`,
  /// matching `sendMessage`'s exact system prompt & history so Turn N gets 100% bit-exact
  /// KV prefix cache reuse (~270-350 ms TTFT, 17-31 tok/s, full multi-turn visual memory!).
  Future<bool> prewarmVoiceMediaFrame(
    Uint8List imageBytes, {
    required String extraSystemPrompt,
    required AppLanguage responseLanguage,
    bool disableThink = true,
    String mime = 'image/jpeg',
    String detail = 'low',
  }) async {
    if (_disposed || _isGenerating || imageBytes.isEmpty || !canSend) {
      return false;
    }
    final current = policy;
    if (!current.allowed) return false;
    final key = _settings.useEmbedded
        ? (_nativeSession?.key ?? '')
        : _settings.apiKey;
    try {
      final frameAtt = QuantaAttachment.fromImageBytes(
        name: 'voice_prewarm.jpg',
        mime: mime,
        bytes: imageBytes,
        fastVision: detail != 'high',
        visionDetail: detail,
        ephemeralLive: true,
      );
      final wireHistory = sanitizeHistoryForNewTurn(
        _history,
        hasNewImage: true,
      );
      final body = buildChatRequest(
        settings: requestSettings,
        text: ' ',
        attachments: [frameAtt],
        history: wireHistory,
        stream: false,
        capabilities: _caps,
        disableThink: disableThink,
        enforceResponseLanguage: false,
        responseLanguageOverride: responseLanguage,
        extraSystemPrompt: extraSystemPrompt,
      );
      final rawMsgs = body['messages'];
      if (rawMsgs is! List || rawMsgs.isEmpty) return false;
      final messages = rawMsgs
          .whereType<Map<String, dynamic>>()
          .toList(growable: false);
      if (messages.isEmpty || _disposed || _isGenerating) return false;
      return await _client.prewarmKv(
        current,
        key,
        messages: messages,
        openMediaPrefix: true,
      );
    } catch (_) {
      return false;
    }
  }

  /// Cleanly resets MiniCPM-o 5.5 `<unit>` Full-Duplex state when leaving Live Voice/Video.
  Future<void> resetDuplexSession() async {
    final wasActive = _duplexSessionActive;
    _duplexSessionActive = false;
    _lastDuplexReply = '';
    _duplexRepeatCount = 0;
    if (!wasActive || _disposed) return;
    final current = policy;
    if (!current.allowed) return;
    final key = _settings.useEmbedded
        ? (_nativeSession?.key ?? '')
        : _settings.apiKey;
    await _client.duplexReset(current, key);
  }

  /// Speculatively prefills a pre-encoded live camera frame (or newly staged PiP photo)
  /// into MiniCPM-o 5.5's append-only `<unit>` DeltaNet + KV cache via `force_listen: true`
  /// WHILE the user is still speaking (eliminates vision prefill from spoken-turn TTFT!).
  Future<bool> prefillDuplexVisionFrame(
    Uint8List imageBytes, {
    required String systemPrompt,
    String mime = 'image/jpeg',
    String detail = 'low',
    bool resetFirst = false,
  }) async {
    if (!supportsDuplex || _disposed || _isGenerating || imageBytes.isEmpty) {
      return false;
    }
    final current = policy;
    if (!current.allowed) return false;
    final key = _settings.useEmbedded
        ? (_nativeSession?.key ?? '')
        : _settings.apiKey;
    if (resetFirst && _duplexSessionActive) {
      await resetDuplexSession();
      if (_disposed || _isGenerating) return false;
    }
    if (!_duplexSessionActive) {
      final inited = await _client.duplexInit(
        current,
        key,
        systemPrompt: systemPrompt,
      );
      if (!inited || _disposed || _isGenerating) return false;
      _duplexSessionActive = true;
    }
    final dataUrl = 'data:$mime;base64,${base64Encode(imageBytes)}';
    return _client.duplexListenUnit(
      current,
      key,
      imageDataUrl: dataUrl,
      detail: detail,
      systemPrompt: systemPrompt,
    );
  }

  /// Executes one append-only `<unit>` turn through MiniCPM-o 5.5's native full-duplex endpoint,
  /// streaming spoken deltas directly into `_messages` so Tarkh Voice TTS speaks word-by-word
  /// while cutting live video & barge-in TTFT to ~260-800 ms on mobile.
  Future<bool> sendDuplexVoiceTurn(
    String rawText, {
    required String systemPrompt,
    int maxTokens = 96,
    bool forceListen = false,
    bool skipImageInDuplexUnit = false,
  }) async {
    final text = rawText.trim();
    if (!canSend || _isGenerating || !supportsDuplex) return false;
    final current = policy;
    if (!current.allowed) return false;
    final key = _settings.useEmbedded
        ? (_nativeSession?.key ?? '')
        : _settings.apiKey;

    // Extract optional staged/live image attachment (mirrors sendMessage ephemeral handling)
    QuantaAttachment? imgAtt;
    for (final att in _attachments) {
      if (att.isImage && att.bytes != null && att.bytes!.isNotEmpty) {
        imgAtt = att;
        break;
      }
    }
    if (text.isEmpty && imgAtt == null) return false;
    final consumedAtts = List<QuantaAttachment>.from(_attachments);
    _attachments.clear();

    // Break media lock-in / verbatim repetition loops inside append-only Duplex KV:
    // whenever a brand-new manually picked photo arrives (and was not ALREADY freshly
    // reset+prefilled into Duplex in the background) OR the previous Duplex turn
    // already repeated verbatim, reset the Duplex KV session so the model attends
    // freshly to the new visual input instead of parroting an earlier frame.
    final isFreshManualPhoto =
        imgAtt != null && !imgAtt.ephemeralLive && !skipImageInDuplexUnit;
    if (_duplexSessionActive && (isFreshManualPhoto || _duplexRepeatCount >= 1)) {
      await resetDuplexSession();
      if (_disposed) {
        _attachments.addAll(consumedAtts);
        return false;
      }
    }

    if (!_duplexSessionActive) {
      final inited = await _client.duplexInit(
        current,
        key,
        systemPrompt: systemPrompt,
      );
      if (!inited || _disposed) {
        // Restore attachments so caller can fall back cleanly to simplex sendMessage!
        _attachments.addAll(consumedAtts);
        return false;
      }
      _duplexSessionActive = true;
    }

    final userMsg = ChatMessage(
      id: 'msg-${++_idCounter}',
      role: ChatRole.user,
      text: text,
      attachments: imgAtt != null ? <QuantaAttachment>[imgAtt] : const [],
    );
    final asstMsg = ChatMessage(
      id: 'msg-${++_idCounter}',
      role: ChatRole.assistant,
      text: '',
      isStreaming: true,
    );
    _messages.add(userMsg);
    _messages.add(asstMsg);
    final asstIdx = _messages.length - 1;
    _activeUserMessagePayload = {'role': 'user', 'content': text};
    _isGenerating = true;
    _syncKeepAwake();
    _notify();

    final reqClient = http.Client();
    _activeRequestClient = reqClient;
    final buf = StringBuffer();
    String? stats;
    String? finishReason;

    try {
      final String? imageDataUrl = (!skipImageInDuplexUnit && imgAtt != null)
          ? 'data:${imgAtt.mime};base64,${base64Encode(imgAtt.bytes!)}'
          : null;
      final detail = imgAtt?.visionDetail ?? (imgAtt?.fastVision == true ? 'low' : 'medium');

      await for (final ev in _client.streamDuplexUnit(
        policy: current,
        apiKey: key,
        requestClient: reqClient,
        imageDataUrl: imageDataUrl,
        detail: detail,
        text: text.isNotEmpty ? text : null,
        systemPrompt: systemPrompt,
        maxTokens: maxTokens,
        forceSpeak: !forceListen,
        forceListen: forceListen,
        finishTurn: true,
        temperature: 0.25,
      )) {
        if (_disposed || !_isGenerating) break;
        if (ev.contentDelta.isNotEmpty) {
          buf.write(ev.contentDelta);
          _messages[asstIdx] = _messages[asstIdx].copyWith(
            text: buf.toString(),
          );
          _notify();
        }
        if (ev.finishReason != null) finishReason = ev.finishReason;
        if (ev.tokensPerSecond != null && ev.tokensPerSecond! > 0) {
          final tpsStr = '${ev.tokensPerSecond!.toStringAsFixed(1)} tok/s';
          stats = (ev.specAccepted != null && ev.specDrafted != null && ev.specDrafted! > 0)
              ? '$tpsStr · DSpark ${ev.specAccepted}/${ev.specDrafted}'
              : tpsStr;
        }
      }
      if (!_disposed && _isGenerating) {
        final finalText = buf.toString().trim();
        if (finalText.isEmpty && !forceListen) {
          // Guard against degenerate 0-token Duplex responses: cleanly roll back the
          // empty bubbles, reset Duplex state, and return false so the caller falls
          // back seamlessly to simplex `/v1/chat/completions` with the attached image!
          if (asstIdx >= 1 && asstIdx < _messages.length) {
            _messages.removeRange(asstIdx - 1, asstIdx + 1);
          }
          _attachments.addAll(consumedAtts);
          _duplexSessionActive = false;
          _isGenerating = false;
          _activeUserMessagePayload = null;
          _syncKeepAwake();
          _notify();
          return false;
        }
        final normReply = finalText.toLowerCase().replaceAll(RegExp(r'\s+'), ' ');
        if (normReply.isNotEmpty && normReply == _lastDuplexReply) {
          _duplexRepeatCount += 1;
        } else {
          _duplexRepeatCount = 0;
          _lastDuplexReply = normReply;
        }
        _messages[asstIdx] = _messages[asstIdx].copyWith(
          text: finalText,
          isStreaming: false,
          inContext: finalText.isNotEmpty,
          stats: stats,
          finishReason: finishReason,
        );
        if (finalText.isNotEmpty) {
          // Preserve visual context in `_history` so returning to Classic Chat
          // never turns past Duplex photo/camera Q&A into bare text-only
          // few-shot pairs that hijack brand-new photos!
          final Map<String, dynamic> histUserMsg;
          if (imgAtt != null && !imgAtt.ephemeralLive && imgAtt.dataUrl != null) {
            histUserMsg = {
              'role': 'user',
              'content': [
                {
                  'type': 'image_url',
                  'image_url': {'url': imgAtt.dataUrl!, 'detail': detail},
                },
                if (text.isNotEmpty) {'type': 'text', 'text': text},
              ],
            };
          } else if (imgAtt != null && imgAtt.ephemeralLive) {
            histUserMsg = {
              'role': 'user',
              'content': text.isNotEmpty
                  ? '[Live camera frame] $text'
                  : '[Live camera frame]',
            };
          } else {
            histUserMsg = {'role': 'user', 'content': text};
          }
          _history.add(histUserMsg);
          _history.add({'role': 'assistant', 'content': finalText});
        }
        _isGenerating = false;
        _activeUserMessagePayload = null;
        _syncKeepAwake();
        _archiveConversation();
        _notify();
      }
      return true;
    } catch (_) {
      if (!_disposed && _isGenerating) {
        final partial = buf.toString().trim();
        if (partial.isEmpty) {
          // Clean rollback so caller can seamlessly fall back to simplex sendMessage!
          _messages.removeRange(_messages.length - 2, _messages.length);
          _attachments.addAll(consumedAtts);
          _duplexSessionActive = false;
          _isGenerating = false;
          _activeUserMessagePayload = null;
          _syncKeepAwake();
          _notify();
          return false;
        }
        _messages[asstIdx] = _messages[asstIdx].copyWith(
          text: partial,
          isStreaming: false,
          inContext: true,
          stats: stats,
          finishReason: finishReason ?? 'interrupted',
        );
        _history.add({'role': 'user', 'content': text});
        _history.add({'role': 'assistant', 'content': partial});
        _isGenerating = false;
        _activeUserMessagePayload = null;
        _syncKeepAwake();
        _archiveConversation();
        _notify();
      }
      return true;
    } finally {
      if (identical(_activeRequestClient, reqClient)) {
        _activeRequestClient = null;
      }
      reqClient.close();
    }
  }

  Future<void> setSteerEnabled(bool enabled) async {
    final current = policy;
    if (!current.allowed || _togglingSteer || _disposed) return;
    final key = _settings.useEmbedded
        ? (_nativeSession?.key ?? '')
        : _settings.apiKey;
    _togglingSteer = true;
    _notify();
    try {
      final st = await _client.setSteerEnabled(
        current,
        key,
        enabled: enabled,
      );
      if (!_disposed && st != null) {
        _steerStatus = st;
        if (_settings.useEmbedded && _localModel != null) {
          await _persistModelUncensored(_localModel!.id, st.enabled);
        }
      }
    } catch (_) {
      // Best-effort live toggle
    } finally {
      _togglingSteer = false;
      if (!_disposed) _notify();
    }
  }

  /// Per-model opt-in Uncensored toggle (Issue #50):
  /// - OFF by default, persisted strictly per [model.id]
  /// - Auto-downloads the tiny 81-163 KiB `.steer` sidecar if missing
  /// - Live-switches in <10 ms if [model] is currently loaded with `.steer`
  /// - Never double-steers baked Abliterated models
  Future<bool> setModelUncensored(LocalModel model, bool enabled) async {
    if (isBakedAbliteratedModel(model)) return true;
    if (!modelSupportsUncensored(model)) return false;
    await _persistModelUncensored(model.id, enabled);

    final isLoadedModel = _settings.useEmbedded && _localModel?.id == model.id;
    if (isLoadedModel) {
      if (_steerStatus?.available == true) {
        await setSteerEnabled(enabled);
        return _steerStatus?.enabled == enabled;
      }
      if (!enabled) return true;
      if (hasMatchingSteerFor(model)) {
        await loadModel(model);
        return _steerStatus?.enabled == true ||
            _uncensoredModels.contains(model.id);
      }
      final ok = await downloadSteerModule(
        forModel: model,
        autoReloadAndEnable: true,
      );
      if (!ok) {
        await _persistModelUncensored(model.id, false);
      }
      return ok;
    }

    if (enabled && _nativeAvailable && !hasMatchingSteerFor(model)) {
      final ok = await downloadSteerModule(
        forModel: model,
        autoReloadAndEnable: false,
      );
      if (!ok) {
        await _persistModelUncensored(model.id, false);
      }
      return ok;
    }
    return true;
  }

  Future<void> _syncSteerAfterLoad(LocalModel model, int turn) async {
    await refreshSteerStatus();
    if (turn != _engineEpoch || _disposed) return;
    if (!isBakedAbliteratedModel(model) &&
        _uncensoredModels.contains(model.id) &&
        _steerStatus?.available == true &&
        !(_steerStatus?.enabled ?? false)) {
      await setSteerEnabled(true);
    }
  }

  Future<AppUpdateInfo?> checkForAppUpdate({
    bool forceRefresh = false,
    bool silent = false,
  }) async {
    if (!TarkhDistribution.allowSelfUpdate) return null;
    if (_disposed || _isCheckingAppUpdate) return _appUpdateInfo;
    _isCheckingAppUpdate = true;
    if (!silent) {
      _appUpdateError = null;
      _notify();
    }
    try {
      final result = await _appUpdateService.checkForUpdate(
        currentVersion: _appVersion,
        forceRefresh: forceRefresh,
      );
      if (_disposed) return null;
      if (result.error != null) {
        if (!silent) {
          _appUpdateError = result.error;
          _appUpdateLastCheckedAt = result.checkedAt;
        }
        return result;
      }
      _appUpdateError = null;
      _appUpdateInfo = result;
      _appUpdateLastCheckedAt = result.checkedAt;
      if (result.hasUpdate &&
          _dismissedUpdateVersion != null &&
          _dismissedUpdateVersion != result.latestVersion) {
        _dismissedUpdateVersion = null;
      }
      return result;
    } finally {
      _isCheckingAppUpdate = false;
      _notify();
    }
  }

  Future<void> dismissAppUpdateBanner() async {
    final version = _appUpdateInfo?.latestVersion;
    if (version == null || version.isEmpty) return;
    _dismissedUpdateVersion = version;
    _notify();
    await _prefsStore.saveDismissedUpdateVersion(version);
  }

  Future<AppUpdateDownloadState?> downloadAndInstallAppUpdate() async {
    if (!TarkhDistribution.allowSelfUpdate) return null;
    final info = _appUpdateInfo;
    if (info == null || !info.hasUpdate) return null;
    final apkUrl = info.apkDownloadUrl;
    if (NativeEngine.isAndroid && apkUrl != null && apkUrl.isNotEmpty) {
      final fileName =
          info.apkAssetName ?? 'Tarkh-${info.latestVersionTag}-arm64.apk';
      _appUpdateDownloadState = AppUpdateDownloadState(
        phase: AppUpdateDownloadPhase.downloading,
        fileName: fileName,
      );
      _notify();
      final outcome = await _native.downloadAndInstallUpdate(
        apkUrl: apkUrl,
        fileName: fileName,
        expectedSha256: info.expectedSha256,
      );
      if (_disposed) return null;
      if (outcome != null) {
        _appUpdateDownloadState = outcome;
        _notify();
        return outcome;
      }
      _appUpdateDownloadState = const AppUpdateDownloadState();
      _notify();
    }
    await openAppUpdateReleasePage();
    return null;
  }

  Future<void> cancelAppUpdateDownload() async {
    await _native.cancelUpdateDownload();
    if (_disposed) return;
    _appUpdateDownloadState = const AppUpdateDownloadState();
    _notify();
  }

  Future<bool> openAppUpdateReleasePage() {
    final url = _appUpdateInfo?.releaseUrl ?? AppUpdateService.releasesPageUrl;
    return openUrl(url);
  }

  Future<bool> openReleaseNotesUrl(String url) {
    final target = isTrustedTarkhReleaseUrl(url)
        ? url
        : AppUpdateService.releasesPageUrl;
    return openUrl(target);
  }

  EngineMemory? _memory;
  EngineMemory? get memory => _memory;
  StorageStats? _storageStats;
  StorageStats? get storageStats => _storageStats;
  bool _readingMemory = false;

  DeviceCalibration? _calibration;
  DeviceCalibration? get calibration => _calibration;
  bool _isCalibrating = false;
  bool get isCalibrating => _isCalibrating;

  Future<void> runCalibration() async {
    if (!_nativeAvailable || _isCalibrating || _isLoading || _isImporting) {
      return;
    }
    _isCalibrating = true;
    _clearError(UiErrorKind.general);
    _notify();
    try {
      _calibration = await _native.calibrate();
    } on Exception catch (error) {
      _setError(UiErrorKind.general, _message(error));
    } finally {
      _isCalibrating = false;
      _notify();
    }
  }

  void applyCalibration(DeviceCalibration cal) {
    final safeCtx = const [
      512,
      1024,
      2048,
      4096,
      8192,
      12288,
      16384,
      32768,
      65536,
      131072,
      262144,
    ].contains(cal.recommendCtx)
        ? cal.recommendCtx
        : 8192;
    updateSettings(
      _settings.copyWith(
        threads: cal.bestThreads.clamp(1, 16),
        contextSize: safeCtx,
        // Keep CPU-only default unless user toggles GPU prefill manually, or honor recommendation
        useGpuPrefill: cal.recommendGpuPrefill,
      ),
    );
  }

  Future<ExportedDeliverable> exportDeliverable({
    required String format,
    required String title,
    required String content,
    String? language,
  }) => _native.exportDeliverable(
    format: format,
    title: title,
    content: content,
    language: language,
  );

  Future<void> refreshMemory() async {
    if ((!_nativeAvailable && !NativeEngine.isIOS) ||
        _readingMemory ||
        _isImporting) {
      return;
    }
    _readingMemory = true;
    try {
      _memory = await _native.memory();
    } catch (_) {
      if (_nativeAvailable) _memory = null;
    }
    if (_nativeAvailable) {
      try {
        final stats = await _native.storageStats();
        if (stats != null) _storageStats = stats;
      } catch (_) {}
    }
    _readingMemory = false;
    _notify();
  }

  bool _nativeAvailable = false;
  bool get nativeAvailable => _nativeAvailable;
  bool get showLocalLibrary => NativeEngine.isAndroid && _initialized;
  List<LocalModel> _localFiles = const [];
  List<LocalModel> get localFiles => _localFiles;
  ModelDirectories? _modelDirectories;
  ModelDirectories? get modelDirectories => _modelDirectories;
  bool _purgingRam = false;
  bool get purgingRam => _purgingRam;
  String? get activeChatId => _chatId;
  LocalModel? _localModel;
  LocalModel? get localModel => _localModel;
  LocalModel? _lastAttemptedModel;
  LocalModel? get lastAttemptedModel => _lastAttemptedModel;
  String? _lastLoadedModelId;
  String? get lastLoadedModelId => _lastLoadedModelId;
  Map<String, int> _modelLastUsedMs = const {};
  Map<String, int> get modelLastUsedMs => _modelLastUsedMs;
  int? _loadedContextSize;
  EngineSession? _nativeSession;

  List<LocalModel> get installedBaseModels => _localFiles
      .where((f) => !f.isProjector && !f.isCompanion)
      .toList(growable: false);

  /// Installed local models sorted by active first, then most recently used,
  /// keeping Tier-1 `.tarkh` champions ahead of ties.
  List<LocalModel> get modelsSortedByLastUsed {
    final list = List<LocalModel>.from(installedBaseModels);
    final activeId = _localModel?.id;
    list.sort((a, b) {
      final aActive =
          activeId != null &&
          a.id == activeId &&
          (_isLoading || _connectionState == EngineConnectionState.connected);
      final bActive =
          activeId != null &&
          b.id == activeId &&
          (_isLoading || _connectionState == EngineConnectionState.connected);
      if (aActive != bActive) return aActive ? -1 : 1;
      final aTs = _modelLastUsedMs[a.id] ?? 0;
      final bTs = _modelLastUsedMs[b.id] ?? 0;
      if (aTs != bTs) return bTs.compareTo(aTs);
      final tierCmp = a.tier().sortOrder.compareTo(b.tier().sortOrder);
      if (tierCmp != 0) return tierCmp;
      return a.displayName.toLowerCase().compareTo(b.displayName.toLowerCase());
    });
    return list;
  }

  int get effectiveContextSize {
    if (_settings.useEmbedded) {
      return _loadedContextSize ?? _settings.contextSize;
    }
    final advertised = _caps?.contextSize ?? _servedModel?.contextSize;
    if (advertised != null) return advertised;
    // Hosted APIs (Groq, OpenAI, ...) expose far larger windows than the
    // 4K local default; without an advertised size, assume at least 32K
    // instead of flagging the conversation as over context immediately.
    if (!policy.loopback) return math.max(_settings.contextSize, 32768);
    return _settings.contextSize;
  }

  String get activeContextLabel => formatCompactTokens(effectiveContextSize);

  static int _estimateTokens(String text) {
    final trimmed = text.trim();
    if (trimmed.isEmpty) return 0;
    return (trimmed.length / 4.0).ceil();
  }

  /// Estimated tokens currently occupying the conversation context window.
  int get estimatedUsedContextTokens {
    if (_messages.isEmpty) return 0;
    var lastReportedIdx = -1;
    var total = 0;
    for (var i = _messages.length - 1; i >= 0; i--) {
      final m = _messages[i];
      if (m.role == ChatRole.assistant &&
          m.promptTokens != null &&
          m.promptTokens! > 0) {
        lastReportedIdx = i;
        final comp =
            m.completionTokens ??
            (_estimateTokens(m.text) + _estimateTokens(m.reasoning));
        total = m.promptTokens! + comp;
        break;
      }
    }
    if (lastReportedIdx == -1) {
      total = _estimateTokens(_settings.systemPrompt);
      for (final m in _messages) {
        if (m.isError) continue;
        total +=
            _estimateTokens(m.contextText ?? m.text) +
            _estimateTokens(m.reasoning);
      }
      return total;
    }
    for (var i = lastReportedIdx + 1; i < _messages.length; i++) {
      final m = _messages[i];
      if (m.isError) continue;
      total +=
          _estimateTokens(m.contextText ?? m.text) +
          _estimateTokens(m.reasoning);
    }
    return total;
  }

  double get contextUsageRatio {
    final max = effectiveContextSize;
    if (max <= 0) return 0.0;
    return (estimatedUsedContextTokens / max).clamp(0.0, 1.0);
  }

  bool get isContextNearLimit => contextUsageRatio >= 0.80;

  static String formatCompactTokens(int tokens, {bool useCommaDecimal = false}) {
    if (tokens < 1000) return '$tokens';
    if (tokens >= 1024 && tokens % 1024 == 0) {
      return '${tokens ~/ 1024}K';
    }
    final k = tokens / 1000.0;
    final raw = k >= 100
        ? k.round().toString()
        : k.toStringAsFixed(1).replaceAll(RegExp(r'\.0$'), '');
    return '${useCommaDecimal ? raw.replaceAll('.', ',') : raw}K';
  }

  /// Safety guard before auto-reloading the last used local model on startup.
  /// Checks **currently available RAM** (not only total RAM) and fails safe
  /// (returns false) whenever RAM telemetry is unavailable.
  bool canSafelyAutoReload(LocalModel model, EngineMemory? mem) {
    if (mem == null ||
        mem.total < 1024 * 1024 * 1024 ||
        mem.available <= 0) {
      return false;
    }
    final nominalGb = RamTier.nominalDeviceRamGb(mem.total);
    for (final entry in ModelCatalog.all) {
      if (entry.matchInstalled([model]) != null) {
        if (nominalGb < entry.minRamGb) return false;
        break;
      }
    }
    final totalMb = mem.total ~/ (1024 * 1024);
    final budget = KvRamBudget.compute(
      deviceTotalRamMb: totalMb,
      modelName: model.displayName,
      modelFileBytes: model.bytes,
      kvCacheFormat: _settings.kvCacheFormat,
      ramReserveGib: _settings.ramReserveGib,
      isAndroid: true,
      isTarkhNative: model.isTarkhNativeFormat,
    );
    if (budget.activeWeightsMib + budget.osReserveMib > budget.totalRamMib) {
      return false;
    }
    final availableMib = mem.available / (1024.0 * 1024.0);
    if (availableMib < budget.activeWeightsMib + 512.0) {
      return false;
    }
    return true;
  }

  LocalModel? _skippedAutoReloadModel;
  LocalModel? get skippedAutoReloadModel => _skippedAutoReloadModel;

  void dismissSkippedAutoReload() {
    if (_skippedAutoReloadModel == null) return;
    _skippedAutoReloadModel = null;
    _notify();
  }

  Future<void> loadSkippedAutoReloadModel() async {
    final model = _skippedAutoReloadModel;
    if (model == null) return;
    _skippedAutoReloadModel = null;
    _notify();
    await loadModel(model);
  }

  static const int downloadHeadroomBytes = 512 * 1024 * 1024;

  /// True when currently known free storage can hold the remaining bundle bytes
  /// (subtracting any existing `.part` files already on disk) plus 512 MiB
  /// safety headroom. Returns true if storage telemetry has not yet loaded
  /// (native pre-check still guards before starting any transfer).
  bool hasEnoughSpaceForCatalogBundle(CatalogModel model) {
    final stats = _storageStats;
    if (stats == null || stats.availableBytes <= 0) return true;
    var completedBytes = 0;
    final remainingPartFileNames = <String>[];
    for (final file in model.bundleDownloadFiles) {
      final safeTarget = file.fileName
          .split(RegExp(r'[/\\]'))
          .last
          .replaceAll(RegExp(r'[^A-Za-z0-9._-]'), '_')
          .toLowerCase();
      LocalModel? completed;
      for (final local in _localFiles) {
        final localName =
            (local.fileName.isNotEmpty ? local.fileName : local.name)
                .split(RegExp(r'[/\\]'))
                .last
                .replaceAll(RegExp(r'[^A-Za-z0-9._-]'), '_')
                .toLowerCase();
        if (localName == safeTarget && local.bytes > 0) {
          completed = local;
          break;
        }
      }
      if (completed != null) {
        completedBytes += math.min(completed.bytes, file.expectedBytes);
      } else {
        remainingPartFileNames.add(file.fileName);
      }
    }
    final existingPartBytes = stats.existingPartBytesForFiles(
      remainingPartFileNames,
    );
    final remainingBytes =
        (model.bundleTotalBytes - completedBytes - existingPartBytes).clamp(
          0,
          model.bundleTotalBytes,
        );
    final requiredBytes = remainingBytes + downloadHeadroomBytes;
    return stats.availableBytes >= requiredBytes;
  }
  String? _residentChat;
  bool _purgingContext = false;
  bool get purgingContext => _purgingContext;
  bool get canPurgeContext =>
      _nativeAvailable &&
      !_purgingContext &&
      !_isGenerating &&
      !_isLoading &&
      !_isBenchmarking;
  ({int processed, int total})? _prefillProgress;
  ({int processed, int total})? get prefillProgress => _prefillProgress;
  bool _isSearchingWeb = false;
  bool get isSearchingWeb => _isSearchingWeb;
  String? _webSearchStatus;
  String? get webSearchStatus => _webSearchStatus;

  // Speculative Live Voice Web Search Pre-Fetch cache: fires while user is still speaking
  // so live web tool calls land in ~0 ms when the user finishes their sentence!
  String _livePrefetchQuery = '';
  int _livePrefetchAtMs = 0;
  List<WebSearchResult>? _livePrefetchResults;
  Future<List<WebSearchResult>>? _livePrefetchInFlight;

  static Set<String> _webQueryTokens(String q) => q
      .toLowerCase()
      .replaceAll(RegExp(r"[^\p{L}\p{N}\s]", unicode: true), ' ')
      .split(RegExp(r'\s+'))
      .where((w) => w.length >= 3)
      .toSet();

  static bool _queriesOverlap(String a, String b) {
    final ta = _webQueryTokens(a);
    final tb = _webQueryTokens(b);
    if (ta.isEmpty || tb.isEmpty) return false;
    final inter = ta.intersection(tb).length;
    final minLen = math.min(ta.length, tb.length);
    return inter >= math.max(2, (minLen * 0.5).ceil());
  }

  /// Launches a non-blocking speculative federated web search while the user is speaking.
  /// Returns the number of cached sources once ready (0 on failure or stale superseding query).
  Future<int> prefetchLiveWebSearch(
    String rawQuery, {
    AppLanguage? language,
  }) async {
    final q = rawQuery.trim();
    if (q.length < 10) return 0;
    final nowMs = DateTime.now().millisecondsSinceEpoch;
    if (_livePrefetchResults != null &&
        (nowMs - _livePrefetchAtMs) < 12000 &&
        _queriesOverlap(_livePrefetchQuery, q)) {
      return _livePrefetchResults!.length;
    }
    if (_livePrefetchInFlight != null && _queriesOverlap(_livePrefetchQuery, q)) {
      try {
        return (await _livePrefetchInFlight!).length;
      } catch (_) {
        return 0;
      }
    }
    final activeLang = language ?? _settings.language;
    final searxUrl = _settings.searxngUrl.trim();
    _livePrefetchQuery = q;
    _livePrefetchAtMs = nowMs;
    _livePrefetchResults = null;
    final fut = (_webSearch.runtimeType != WebSearchService && searxUrl.isEmpty)
        ? _webSearch.search(
            q,
            language: activeLang,
            limit: 4,
          )
        : _webSearch.searchFederated(
            q,
            language: activeLang,
            limit: 4,
            deepResearch: false,
            searxngUrl: searxUrl,
            fetchFullPages: false,
          );
    _livePrefetchInFlight = fut;
    try {
      final res = await fut;
      if (_livePrefetchInFlight == fut && !_disposed) {
        _livePrefetchResults = res;
        _livePrefetchAtMs = DateTime.now().millisecondsSinceEpoch;
      }
      return res.length;
    } catch (_) {
      return 0;
    } finally {
      if (_livePrefetchInFlight == fut) {
        _livePrefetchInFlight = null;
      }
    }
  }

  static const double autoCompactThreshold = 0.80;
  static const int minMessagesForCompaction = 6;
  static const int keptRecentMessages = 4;

  bool _isCompacting = false;
  bool get isCompacting => _isCompacting;
  String? _compactionNotice;
  String? get compactionNotice => _compactionNotice;

  String? consumeCompactionNotice() {
    final msg = _compactionNotice;
    _compactionNotice = null;
    return msg;
  }

  bool get canCompactConversation =>
      !_isGenerating &&
      !_isCompacting &&
      !_isLoading &&
      !_isBenchmarking &&
      _messages.where((m) => !m.isError).length >= minMessagesForCompaction;

  final List<String> _engineLogs = [];
  List<String> get engineDiagnosticLogs => List.unmodifiable(_engineLogs);

  void _recordDiagnosticLog(String entry) {
    final clean = entry.replaceAll(RegExp(r'[\r\n]+'), ' ').trim();
    if (clean.isEmpty) return;
    final ts = DateTime.now().toIso8601String().split('.').first;
    _engineLogs.add('[$ts] $clean');
    if (_engineLogs.length > 60) {
      _engineLogs.removeRange(0, _engineLogs.length - 60);
    }
  }

  double? _lastBenchDecodeTps;
  double? _lastBenchPrefillTps;
  double? _lastBenchTtftMs;
  double? _lastBenchPrefillMs;
  double? _lastBenchDecodeMs;
  double? _lastBenchSpecAccPct;
  double? _lastBenchSpecMeanLen;
  double? _benchTempStartC;
  double? _benchTempPeakC;
  double? _benchTempEndC;
  double? _benchCpuDieTempPeakC;
  int? _benchThermalStatusPeak;
  int? _benchCpuMaxMhzStart;
  int? _benchCpuMaxMhzEnd;
  int? _benchCpuCurMhz;
  int? _benchBatteryPctStart;
  int? _benchBatteryPctEnd;
  double? _benchBatteryWattsPeak;
  int? _lastBenchKvUsedTokens;
  int? _lastBenchKvMaxTokens;
  double? _lastBenchKvRamMib;
  double? _lastBenchKvSpillMib;
  double? _lastBenchKvPrefixCacheHitPct;
  bool? _lastBenchMflashEnabled;
  double? _lastBenchMflashHitPct;
  double? _lastBenchExpertPoolMib;
  double? _lastBenchExpertPoolHitPct;
  int? _lastBenchSwapUsedMib;
  EngineTelemetry? _lastEngineTelemetry;

  // Live chat turn fallback metrics when sharing right after a normal turn.
  double? _lastTurnDecodeTps;
  double? _lastTurnPrefillTps;
  double? _lastTurnTtftMs;
  double? _lastTurnPrefillMs;
  double? _lastTurnDecodeMs;
  double? _lastTurnSpecAccPct;
  double? _lastTurnSpecMeanLen;
  int? _lastTurnKvUsedTokens;
  double? _lastTurnKvPrefixCacheHitPct;
  double? _lastTurnTempStartC;
  double? _lastTurnTempPeakC;
  double? _lastTurnTempEndC;
  double? _lastTurnCpuDieTempPeakC;
  int? _lastTurnThermalStatusPeak;
  int? _lastTurnBatteryPctStart;
  int? _lastTurnBatteryPctEnd;
  int? _lastTurnCpuMaxMhzStart;
  int? _lastTurnCpuMaxMhzEnd;

  double? get lastBenchDecodeTps => _lastBenchDecodeTps;
  double? get lastBenchPrefillTps => _lastBenchPrefillTps;
  double? get lastBenchTtftMs => _lastBenchTtftMs;

  Future<EngineMemory?> _sampleMemoryBestEffort() async {
    if (_nativeAvailable || NativeEngine.isIOS) {
      try {
        _memory = await _native.memory();
      } catch (_) {}
    }
    return _memory;
  }

  void _resetBenchEnvelope(EngineMemory? startMem, EngineTelemetry? startTel) {
    _lastBenchPrefillMs = null;
    _lastBenchDecodeMs = null;
    _lastBenchSpecAccPct = null;
    _lastBenchSpecMeanLen = null;
    _benchTempStartC = startMem?.batteryTempC;
    _benchTempPeakC = startMem?.batteryTempC;
    _benchTempEndC = startMem?.batteryTempC;
    _benchCpuDieTempPeakC = startMem?.cpuDieTempC ?? startTel?.tempC;
    _benchThermalStatusPeak = startMem?.thermalStatus;
    _benchCpuMaxMhzStart = startMem?.cpuMaxFreqMhz;
    _benchCpuMaxMhzEnd = startMem?.cpuMaxFreqMhz;
    _benchCpuCurMhz = startMem?.cpuCurFreqMhz;
    _benchBatteryPctStart = startMem?.batteryPct;
    _benchBatteryPctEnd = startMem?.batteryPct;
    _benchBatteryWattsPeak = startMem?.batteryWatts ?? startTel?.powerW;
    _lastBenchKvUsedTokens = startTel?.kvUsedTokens;
    _lastBenchKvMaxTokens = startTel?.kvMaxTokens;
    _lastBenchKvRamMib = startTel?.kvRamMib;
    _lastBenchKvSpillMib = startTel?.kvSpillMib;
    _lastBenchKvPrefixCacheHitPct = null;
    _lastBenchMflashEnabled = startTel?.mflashEnabled;
    _lastBenchMflashHitPct = startTel?.mflashHitPct;
    _lastBenchExpertPoolMib = startTel?.expertPoolMib;
    _lastBenchExpertPoolHitPct = startTel?.expertPoolHitPct;
    _lastBenchSwapUsedMib = startTel?.swapUsedMib ??
        (startMem != null ? startMem.swapUsed ~/ (1024 * 1024) : null);
    if (startTel != null) _lastEngineTelemetry = startTel;
  }

  void _observeBenchEnvelope(
    EngineMemory? mem,
    EngineTelemetry? tel, {
    bool isEnd = false,
  }) {
    if (tel != null) _lastEngineTelemetry = tel;
    final batTemp = mem?.batteryTempC;
    if (batTemp != null && batTemp.isFinite) {
      _benchTempStartC ??= batTemp;
      if (_benchTempPeakC == null || batTemp > _benchTempPeakC!) {
        _benchTempPeakC = batTemp;
      }
      _benchTempEndC = batTemp;
    }
    final dieTemp = mem?.cpuDieTempC ?? tel?.tempC;
    if (dieTemp != null && dieTemp.isFinite) {
      if (_benchCpuDieTempPeakC == null || dieTemp > _benchCpuDieTempPeakC!) {
        _benchCpuDieTempPeakC = dieTemp;
      }
    }
    final status = mem?.thermalStatus;
    if (status != null) {
      if (_benchThermalStatusPeak == null ||
          status > _benchThermalStatusPeak!) {
        _benchThermalStatusPeak = status;
      }
    }
    final maxMhz = mem?.cpuMaxFreqMhz;
    if (maxMhz != null && maxMhz > 0) {
      _benchCpuMaxMhzStart ??= maxMhz;
      _benchCpuMaxMhzEnd = maxMhz;
    }
    final curMhz = mem?.cpuCurFreqMhz;
    if (curMhz != null && curMhz > 0) {
      _benchCpuCurMhz = curMhz;
    }
    final pct = mem?.batteryPct;
    if (pct != null) {
      _benchBatteryPctStart ??= pct;
      _benchBatteryPctEnd = pct;
    }
    final watts = mem?.batteryWatts ?? tel?.powerW;
    if (watts != null && watts.isFinite && watts > 0) {
      if (_benchBatteryWattsPeak == null || watts > _benchBatteryWattsPeak!) {
        _benchBatteryWattsPeak = watts;
      }
    }
    if (tel != null) {
      if (tel.kvUsedTokens != null) _lastBenchKvUsedTokens = tel.kvUsedTokens;
      if (tel.kvMaxTokens != null) _lastBenchKvMaxTokens = tel.kvMaxTokens;
      if (tel.kvRamMib != null) _lastBenchKvRamMib = tel.kvRamMib;
      if (tel.kvSpillMib != null) _lastBenchKvSpillMib = tel.kvSpillMib;
      if (tel.mflashEnabled != null) _lastBenchMflashEnabled = tel.mflashEnabled;
      if (tel.mflashHitPct != null) _lastBenchMflashHitPct = tel.mflashHitPct;
      if (tel.expertPoolMib != null) _lastBenchExpertPoolMib = tel.expertPoolMib;
      if (tel.expertPoolHitPct != null) {
        _lastBenchExpertPoolHitPct = tel.expertPoolHitPct;
      }
      if (tel.specAccPct != null) _lastBenchSpecAccPct = tel.specAccPct;
      if (tel.specMeanLen != null) _lastBenchSpecMeanLen = tel.specMeanLen;
      if (tel.swapUsedMib != null) _lastBenchSwapUsedMib = tel.swapUsedMib;
    }
    if (mem != null && _lastBenchSwapUsedMib == null) {
      _lastBenchSwapUsedMib = mem.swapUsed ~/ (1024 * 1024);
    }
    if (isEnd && mem != null) {
      if (mem.batteryTempC != null) _benchTempEndC = mem.batteryTempC;
      if (mem.batteryPct != null) _benchBatteryPctEnd = mem.batteryPct;
      if (mem.cpuMaxFreqMhz != null) _benchCpuMaxMhzEnd = mem.cpuMaxFreqMhz;
    }
  }

  static String? _formatManufacturer(String? raw) {
    final clean = GitHubReportService.sanitizeHardwareField(raw);
    if (clean == null) return null;
    if (clean.length <= 3) return clean.toUpperCase();
    final isUniformCase =
        clean == clean.toLowerCase() || clean == clean.toUpperCase();
    if (!isUniformCase) return clean;
    return '${clean[0].toUpperCase()}${clean.substring(1).toLowerCase()}';
  }

  void _recordLiveTurnTelemetry({
    required double elapsedSeconds,
    required double? decodeTps,
    required int? decodeTokens,
    required double? firstTokenSeconds,
    required double? prefillMilliseconds,
    required double? prefillTps,
    required double? decodeMilliseconds,
    required int? cachedPromptTokens,
    required int? totalPromptTokens,
    required double? specAccPct,
    required double? specMeanLen,
    required EngineMemory? startMem,
  }) {
    final derivedDecodeTps =
        decodeTps ??
        ((decodeTokens != null && decodeTokens > 0 && elapsedSeconds > 0)
            ? (decodeTokens / elapsedSeconds)
            : null);
    final derivedTtftMs =
        prefillMilliseconds ??
        (firstTokenSeconds != null ? firstTokenSeconds * 1000.0 : null);
    final derivedDecodeMs =
        decodeMilliseconds ??
        ((decodeTokens != null &&
                decodeTokens > 0 &&
                derivedDecodeTps != null &&
                derivedDecodeTps > 0)
            ? (decodeTokens * 1000.0 / derivedDecodeTps)
            : null);
    _lastTurnDecodeTps = derivedDecodeTps;
    _lastTurnPrefillTps = prefillTps;
    _lastTurnTtftMs = derivedTtftMs;
    _lastTurnPrefillMs = prefillMilliseconds ?? derivedTtftMs;
    _lastTurnDecodeMs = derivedDecodeMs;
    _lastTurnSpecAccPct = specAccPct;
    _lastTurnSpecMeanLen = specMeanLen;
    _lastTurnKvUsedTokens = (totalPromptTokens != null || decodeTokens != null)
        ? (totalPromptTokens ?? 0) + (decodeTokens ?? 0)
        : null;
    _lastTurnKvPrefixCacheHitPct =
        (totalPromptTokens != null &&
            totalPromptTokens > 0 &&
            cachedPromptTokens != null)
        ? (100.0 * cachedPromptTokens / totalPromptTokens)
        : null;
    final endMem = _memory;
    _lastTurnTempStartC = startMem?.batteryTempC ?? endMem?.batteryTempC;
    _lastTurnTempEndC = endMem?.batteryTempC ?? startMem?.batteryTempC;
    _lastTurnTempPeakC =
        (_lastTurnTempStartC != null && _lastTurnTempEndC != null)
        ? math.max(_lastTurnTempStartC!, _lastTurnTempEndC!)
        : (_lastTurnTempEndC ?? _lastTurnTempStartC);
    _lastTurnCpuDieTempPeakC = endMem?.cpuDieTempC ?? startMem?.cpuDieTempC;
    _lastTurnThermalStatusPeak = math.max(
      startMem?.thermalStatus ?? 0,
      endMem?.thermalStatus ?? 0,
    );
    _lastTurnBatteryPctStart = startMem?.batteryPct ?? endMem?.batteryPct;
    _lastTurnBatteryPctEnd = endMem?.batteryPct ?? startMem?.batteryPct;
    _lastTurnCpuMaxMhzStart = startMem?.cpuMaxFreqMhz ?? endMem?.cpuMaxFreqMhz;
    _lastTurnCpuMaxMhzEnd = endMem?.cpuMaxFreqMhz ?? startMem?.cpuMaxFreqMhz;
  }

  String? get activeDrafterName {
    final active = _localModel;
    if (active == null) return null;
    final lower = active.displayName.toLowerCase();
    for (final file in _localFiles) {
      if (!file.isCompanion) continue;
      final fn = file.name.toLowerCase();
      if (fn.contains('_ple.') ||
          fn.contains('-ple.') ||
          fn.startsWith('ple_') ||
          fn.startsWith('ple-') ||
          fn.endsWith('.ple')) {
        continue;
      }
      if (lower.contains('qwen4') &&
          (fn.contains('qwen4') || fn.contains('qwen-4'))) {
        return GitHubReportService.sanitizeBasename(file.name);
      }
      if (lower.contains('minicpm5') &&
          (fn.contains('minicpm5') || fn.contains('prefetch'))) {
        return GitHubReportService.sanitizeBasename(file.name);
      }
      if (lower.contains('nanbeige') && fn.contains('nanbeige')) {
        return GitHubReportService.sanitizeBasename(file.name);
      }
      if (lower.contains('inkling') &&
          (fn.contains('inkling') || fn.contains('eagle3'))) {
        return GitHubReportService.sanitizeBasename(file.name);
      }
    }
    return null;
  }

  String _platformOsTag() => switch (defaultTargetPlatform) {
    TargetPlatform.android => 'android',
    TargetPlatform.iOS => 'ios',
    TargetPlatform.macOS => 'macos',
    TargetPlatform.linux => 'linux',
    TargetPlatform.windows => 'windows',
    TargetPlatform.fuchsia => 'fuchsia',
  };

  String _anonymizedDeviceLabel() {
    final osLabel = switch (defaultTargetPlatform) {
      TargetPlatform.android => 'Android',
      TargetPlatform.iOS => 'iOS',
      TargetPlatform.macOS => 'macOS',
      TargetPlatform.linux => 'Linux',
      TargetPlatform.windows => 'Windows',
      TargetPlatform.fuchsia => 'Fuchsia',
    };
    final isa = _memory?.quantaCoreIsa ?? 'arm64';
    final totalGb = _memory != null && _memory!.total > 0
        ? '${(_memory!.total / 1073741824).round()} GB'
        : null;
    final mfg = _formatManufacturer(_memory?.deviceManufacturer);
    final modelCode = GitHubReportService.sanitizeHardwareField(
      _memory?.deviceModel,
    );
    final soc = GitHubReportService.sanitizeHardwareField(
      _memory?.socModel ?? _lastEngineTelemetry?.socName,
    );
    final gpu = GitHubReportService.sanitizeHardwareField(
      _calibration?.gpuName,
    );

    String primaryLabel;
    if (modelCode != null) {
      if (mfg != null &&
          !modelCode.toLowerCase().startsWith(mfg.toLowerCase())) {
        primaryLabel = '$mfg $modelCode';
      } else {
        primaryLabel = modelCode;
      }
    } else {
      primaryLabel = '$osLabel ($isa)';
    }

    final parts = <String>[
      primaryLabel,
      if (soc != null && soc.toLowerCase() != primaryLabel.toLowerCase()) soc,
      if (gpu != null && gpu.toLowerCase() != (soc?.toLowerCase() ?? '')) gpu,
      ?totalGb,
    ];
    return parts.join(' · ');
  }

  String _activeModelBasenameForReport() {
    if (_settings.useEmbedded && _localModel != null) {
      return GitHubReportService.sanitizeBasename(_localModel!.displayName);
    }
    if (_servedModel != null) {
      return GitHubReportService.sanitizeBasename(_servedModel!.id);
    }
    return GitHubReportService.sanitizeBasename(
      _settings.model,
      fallback: 'unloaded',
    );
  }

  String buildBenchmarkReportJson() {
    final measuredSpans = _contextResults
        .where((r) => r.prefillRate != null || r.decodeRate != null)
        .toList(growable: false);
    final hasExplicitBench =
        _lastBenchPrefillTps != null ||
        _lastBenchDecodeTps != null ||
        measuredSpans.isNotEmpty;
    final prefillTps =
        _lastBenchPrefillTps ??
        (measuredSpans.isNotEmpty ? measuredSpans.first.prefillRate : null) ??
        _lastTurnPrefillTps ??
        _lastEngineTelemetry?.lastPpTps;
    final decodeTps =
        _lastBenchDecodeTps ??
        (measuredSpans.isNotEmpty ? measuredSpans.first.decodeRate : null) ??
        _lastTurnDecodeTps ??
        _lastEngineTelemetry?.lastTgTps;
    final ttftMs =
        _lastBenchTtftMs ??
        (measuredSpans.isNotEmpty ? measuredSpans.first.ttftMs : null) ??
        _lastTurnTtftMs;
    final prefillMs =
        _lastBenchPrefillMs ??
        (measuredSpans.isNotEmpty ? measuredSpans.first.prefillMs : null) ??
        _lastTurnPrefillMs ??
        ttftMs;
    final decodeMs =
        _lastBenchDecodeMs ??
        (measuredSpans.isNotEmpty ? measuredSpans.first.decodeMs : null) ??
        _lastTurnDecodeMs;
    final specAccPct =
        _lastBenchSpecAccPct ??
        (measuredSpans.isNotEmpty ? measuredSpans.last.specAccPct : null) ??
        _lastTurnSpecAccPct ??
        _lastEngineTelemetry?.specAccPct;
    final specMeanLen =
        _lastBenchSpecMeanLen ??
        (measuredSpans.isNotEmpty ? measuredSpans.last.specMeanLen : null) ??
        _lastTurnSpecMeanLen ??
        _lastEngineTelemetry?.specMeanLen;

    final totalMib = _memory != null && _memory!.total > 0
        ? _memory!.total ~/ (1024 * 1024)
        : (_lastEngineTelemetry?.memTotalMib ?? 0);
    final availMib = _memory != null && _memory!.available > 0
        ? _memory!.available ~/ (1024 * 1024)
        : _lastEngineTelemetry?.memAvailMib;
    final swapUsedMib =
        _lastBenchSwapUsedMib ??
        _lastEngineTelemetry?.swapUsedMib ??
        (_memory != null ? _memory!.swapUsed ~/ (1024 * 1024) : null);

    final tempStartC = hasExplicitBench
        ? (_benchTempStartC ?? _memory?.batteryTempC)
        : (_lastTurnTempStartC ?? _benchTempStartC ?? _memory?.batteryTempC);
    final tempPeakC = hasExplicitBench
        ? (_benchTempPeakC ?? _memory?.batteryTempC)
        : (_lastTurnTempPeakC ?? _benchTempPeakC ?? _memory?.batteryTempC);
    final tempEndC = hasExplicitBench
        ? (_benchTempEndC ?? _memory?.batteryTempC)
        : (_lastTurnTempEndC ?? _benchTempEndC ?? _memory?.batteryTempC);
    final cpuDieTempC = hasExplicitBench
        ? (_benchCpuDieTempPeakC ??
              _memory?.cpuDieTempC ??
              _lastEngineTelemetry?.tempC)
        : (_lastTurnCpuDieTempPeakC ??
              _benchCpuDieTempPeakC ??
              _memory?.cpuDieTempC ??
              _lastEngineTelemetry?.tempC);
    final thermalStatusPeak = hasExplicitBench
        ? (_benchThermalStatusPeak ?? _memory?.thermalStatus)
        : (_lastTurnThermalStatusPeak ??
              _benchThermalStatusPeak ??
              _memory?.thermalStatus);
    final batteryPctStart = hasExplicitBench
        ? (_benchBatteryPctStart ?? _memory?.batteryPct)
        : (_lastTurnBatteryPctStart ??
              _benchBatteryPctStart ??
              _memory?.batteryPct);
    final batteryPctEnd = hasExplicitBench
        ? (_benchBatteryPctEnd ?? _memory?.batteryPct)
        : (_lastTurnBatteryPctEnd ??
              _benchBatteryPctEnd ??
              _memory?.batteryPct);
    final cpuMaxCapStartMhz = hasExplicitBench
        ? (_benchCpuMaxMhzStart ?? _memory?.cpuMaxFreqMhz)
        : (_lastTurnCpuMaxMhzStart ??
              _benchCpuMaxMhzStart ??
              _memory?.cpuMaxFreqMhz);
    final cpuMaxCapEndMhz = hasExplicitBench
        ? (_benchCpuMaxMhzEnd ?? _memory?.cpuMaxFreqMhz)
        : (_lastTurnCpuMaxMhzEnd ??
              _benchCpuMaxMhzEnd ??
              _memory?.cpuMaxFreqMhz);
    final cpuCurMhz = _memory?.cpuCurFreqMhz ?? _benchCpuCurMhz;
    final batteryWatts =
        _memory?.batteryWatts ??
        _benchBatteryWattsPeak ??
        _lastEngineTelemetry?.powerW;

    final ctxSize = _benchmarkContextSize ?? effectiveContextSize;
    final kvUsedTokens =
        _lastBenchKvUsedTokens ??
        (measuredSpans.isNotEmpty
            ? measuredSpans.last.promptTokens +
                  (measuredSpans.last.decodeTokens ?? 0)
            : null) ??
        _lastTurnKvUsedTokens ??
        _lastEngineTelemetry?.kvUsedTokens;
    final kvMaxTokens =
        _lastBenchKvMaxTokens ?? _lastEngineTelemetry?.kvMaxTokens ?? ctxSize;
    final kvRamMib =
        _lastBenchKvRamMib ??
        (measuredSpans.isNotEmpty ? measuredSpans.last.kvRamMib : null) ??
        _lastEngineTelemetry?.kvRamMib;
    final kvSpillMib =
        _lastBenchKvSpillMib ??
        (measuredSpans.isNotEmpty ? measuredSpans.last.kvSpillMib : null) ??
        _lastEngineTelemetry?.kvSpillMib;
    final kvPrefixHitPct =
        _lastBenchKvPrefixCacheHitPct ??
        (measuredSpans.any((r) => r.cacheHitTokens > 0)
            ? measuredSpans
                  .lastWhere((r) => r.cacheHitTokens > 0)
                  .cacheHitPercent
            : null) ??
        _lastTurnKvPrefixCacheHitPct;
    final mflashHitPct =
        _lastBenchMflashHitPct ??
        (measuredSpans.isNotEmpty ? measuredSpans.last.mflashHitPct : null) ??
        _lastEngineTelemetry?.mflashHitPct;
    final mflashEnabled =
        _lastBenchMflashEnabled ??
        _lastEngineTelemetry?.mflashEnabled ??
        (mflashHitPct != null ? true : null);
    final expertPoolMib =
        _lastBenchExpertPoolMib ?? _lastEngineTelemetry?.expertPoolMib;
    final expertPoolHitPct =
        _lastBenchExpertPoolHitPct ?? _lastEngineTelemetry?.expertPoolHitPct;

    return GitHubReportService.buildBenchmarkReportJson(
      device: _anonymizedDeviceLabel(),
      os: _platformOsTag(),
      ramTotalMib: totalMib,
      ramAvailMib: availMib,
      isa: _memory?.quantaCoreIsa ?? _lastEngineTelemetry?.isa ?? 'portable',
      modelBasename: _activeModelBasenameForReport(),
      drafterBasename: activeDrafterName,
      useGpuPrefill: _settings.useGpuPrefill,
      threads: _settings.threads,
      contextSize: ctxSize,
      kvFormat: _settings.kvCacheFormat.name,
      powerProfile: _settings.powerProfile.name,
      prefillTps: prefillTps,
      decodeTps: decodeTps,
      ttftMs: ttftMs,
      prefillMs: prefillMs,
      decodeMs: decodeMs,
      specAccPct: specAccPct,
      specMeanLen: specMeanLen,
      tempC: _memory?.batteryTempC ?? tempEndC,
      tempStartC: tempStartC,
      tempPeakC: tempPeakC,
      tempEndC: tempEndC,
      cpuDieTempC: cpuDieTempC,
      thermalStatusPeak: thermalStatusPeak,
      batteryPctStart: batteryPctStart,
      batteryPctEnd: batteryPctEnd,
      batteryPct: _memory?.batteryPct ?? batteryPctEnd,
      isCharging: _memory?.isCharging,
      batteryWatts: batteryWatts,
      cpuMaxCapStartMhz: cpuMaxCapStartMhz,
      cpuMaxCapEndMhz: cpuMaxCapEndMhz,
      cpuCurMhz: cpuCurMhz,
      deviceManufacturer: _formatManufacturer(_memory?.deviceManufacturer),
      deviceModel: _memory?.deviceModel,
      socModel: _memory?.socModel ?? _lastEngineTelemetry?.socName,
      gpuName: _calibration?.gpuName,
      osVersion: _memory?.osVersion,
      cpuCores: _memory?.cpuCores ?? _calibration?.totalCpus,
      kvUsedTokens: kvUsedTokens,
      kvMaxTokens: kvMaxTokens,
      kvRamMib: kvRamMib,
      kvSpillMib: kvSpillMib,
      kvPrefixCacheHitPct: kvPrefixHitPct,
      mflashEnabled: mflashEnabled,
      mflashHitPct: mflashHitPct,
      expertPoolMib: expertPoolMib,
      expertPoolHitPct: expertPoolHitPct,
      swapUsedMib: swapUsedMib,
      contextSpans: measuredSpans,
    );
  }

  ({Uri uri, String fullJson, bool truncatedInUrl})
  prepareBenchmarkGitHubIssue() {
    final json = buildBenchmarkReportJson();
    return GitHubReportService.buildBenchmarkIssueUri(
      device: _anonymizedDeviceLabel(),
      modelBasename: _activeModelBasenameForReport(),
      jsonReport: json,
      useGpuPrefill: _settings.useGpuPrefill,
    );
  }

  ({Uri uri, String diagnosticText}) prepareBugReportGitHubIssue({
    List<String> extraNativeLogs = const [],
  }) {
    final logs = <String>[
      ..._engineLogs,
      ...extraNativeLogs,
      if (_uiError != null) 'ui_error(${_uiError!.kind.name}): ${_uiError!.message}',
    ];
    return GitHubReportService.buildBugReportIssueUri(
      platform: _anonymizedDeviceLabel(),
      appVersion: _appVersion,
      loadedModel: _activeModelBasenameForReport(),
      contextSize: effectiveContextSize,
      kvFormat: _settings.kvCacheFormat.name,
      powerProfile: _settings.powerProfile.name,
      isa: _memory?.quantaCoreIsa ?? 'portable',
      ramAvailBytes: _memory?.available,
      ramTotalBytes: _memory?.total,
      swapUsedBytes: _memory?.swapUsed,
      thermalStatus: _memory?.thermalStatus,
      batteryTempC: _memory?.batteryTempC,
      engineLogs: logs,
    );
  }

  Future<({bool opened, bool truncatedInUrl})> shareBenchmarkToGitHub() async {
    final prepared = prepareBenchmarkGitHubIssue();
    unawaited(
      Clipboard.setData(
        ClipboardData(text: prepared.fullJson),
      ).catchError((Object _) {}),
    );
    final opened = await openUrl(prepared.uri.toString());
    return (opened: opened, truncatedInUrl: prepared.truncatedInUrl);
  }

  Future<List<String>> fetchEngineLogs({int limit = 300}) async {
    final nativeLogs = await _native.engineLogs(limit: limit);
    final combined = <String>[
      ..._engineLogs,
      if (_uiError != null) 'ui_error(${_uiError!.kind.name}): ${_uiError!.message}',
      if (nativeLogs.isNotEmpty) '--- quanta_core ---',
      ...nativeLogs,
    ];
    return combined;
  }

  Future<bool> reportBugToGitHub() async {
    final nativeLogs = await _native.engineLogs(limit: 120);
    final prepared = prepareBugReportGitHubIssue(extraNativeLogs: nativeLogs);
    unawaited(
      Clipboard.setData(
        ClipboardData(text: prepared.diagnosticText),
      ).catchError((Object _) {}),
    );
    return openUrl(prepared.uri.toString());
  }
  EngineSession? get usbSession =>
      _settings.useEmbedded &&
          _connectionState == EngineConnectionState.connected
      ? _nativeSession
      : null;

  int? get loadedContextSize => _loadedContextSize;

  /// Keeps the screen awake while serving USB-C / Bluetooth compute so OEM
  /// schedulers (e.g. Samsung One UI cpuset:/moderate on screen-off) never clamp
  /// quanta_core onto a single little core.
  bool _keepScreenAwakeForServer = true;
  bool get keepScreenAwakeForServer => _keepScreenAwakeForServer;

  /// Pure #000000 OLED server lock mode: turns OLED pixels off (~0.1 W) and dims
  /// backlight to minimum while keeping Android in cpuset:/top-app (full Cortex-X4
  /// + UFS speed) with accidental-touch protection.
  bool _oledServerLock = false;
  bool get isOledServerLocked => _oledServerLock && usbSession != null;

  /// Incremented when the Android foreground notification's "Stop server" action
  /// asks the UI to show the confirmation dialog before shutting down the server.
  int _confirmStopServerNonce = 0;
  int get confirmStopServerNonce => _confirmStopServerNonce;

  /// True whenever the embedded compute server (:8080) is running and should ask
  /// confirmation before stopping or exiting Tarkh.
  bool get hasActiveServerToProtect => usbSession != null;

  bool get isServerKeepAwakeActive =>
      (_keepScreenAwakeForServer || _oledServerLock) &&
      usbSession != null &&
      (_oledServerLock ||
          _remoteBridge.pairedClientsCount > 0 ||
          _remoteBridge.btEnabled ||
          _remoteBridge.wifiEnabled ||
          _remoteBridge.continuityClients > 0);

  void setKeepScreenAwakeForServer(bool enabled) {
    if (_keepScreenAwakeForServer == enabled) return;
    _keepScreenAwakeForServer = enabled;
    _syncKeepAwake();
    _notify();
  }

  void setOledServerLock(bool enabled) {
    final next = enabled && usbSession != null;
    if (_oledServerLock == next) return;
    _oledServerLock = next;
    if (next) _keepScreenAwakeForServer = true;
    unawaited(NativeEngine.setOledServerLock(next).catchError((Object _) {}));
    _syncKeepAwake();
    _notify();
  }

  void requestStopServerConfirmation() {
    if (!hasActiveServerToProtect || _disposed) return;
    _confirmStopServerNonce++;
    _notify();
  }

  void _syncKeepAwake() {
    if (!_nativeAvailable || _disposed) return;
    final active =
        _isLoading ||
        _isGenerating ||
        _isBenchmarking ||
        _oledServerLock ||
        isServerKeepAwakeActive;
    unawaited(_native.keepAwake(active).catchError((Object _) {}));
  }

  /// Builds a production-ready OpenCode v2 configuration pointing both `model`
  /// and `small_model` at Tarkh's local USB-C endpoint (so OpenCode never tries
  /// to call a cloud provider for titles/summaries).
  static String buildOpenCodeConfigJson({
    required String baseUrl,
    required String apiKey,
    String? modelDisplayName,
    int contextLimit = 131072,
  }) {
    final safeContext = contextLimit.clamp(4096, 262144);
    final label = (modelDisplayName ?? '').trim().isNotEmpty
        ? '${modelDisplayName!.trim()} (Tarkh USB-C)'
        : 'Tarkh Phone Compute (USB-C)';
    final doc = <String, dynamic>{
      r'$schema': 'https://opencode.ai/config.json',
      'provider': {
        'tarkh-phone': {
          'npm': '@ai-sdk/openai-compatible',
          'name': 'Tarkh USB-C Compute',
          'options': {
            'baseURL': baseUrl,
            'apiKey': apiKey,
            'timeout': 300000,
          },
          'models': {
            'quanta-local': {
              'name': label,
              'tool_call': true,
              'limit': {
                'context': safeContext,
                'output': 16384,
              },
            },
          },
        },
      },
      'model': 'tarkh-phone/quanta-local',
      'small_model': 'tarkh-phone/quanta-local',
    };
    return const JsonEncoder.withIndent('  ').convert(doc);
  }

  /// Builds a ready-to-paste Pi coding agent (`~/.pi/agent/models.json`) config
  /// pointing at Tarkh's local OpenAI-compatible endpoint (works identically over USB-C or Bluetooth).
  static String buildPiConfigJson({
    required String baseUrl,
    required String apiKey,
    String? modelDisplayName,
    int contextLimit = 131072,
  }) {
    final safeContext = contextLimit.clamp(4096, 262144);
    final label = (modelDisplayName ?? '').trim().isNotEmpty
        ? '${modelDisplayName!.trim()} (Tarkh)'
        : 'Tarkh Phone Compute';
    final doc = <String, dynamic>{
      'providers': {
        'tarkh-phone': {
          'baseUrl': baseUrl,
          'apiKey': apiKey,
          'api': 'openai-completions',
          'models': [
            {
              'id': 'quanta-local',
              'name': label,
              'reasoning': true,
              'contextWindow': safeContext,
              'maxTokens': 16384,
              'cost': {'input': 0, 'output': 0, 'cacheRead': 0, 'cacheWrite': 0},
              'compat': {'supportsDeveloperRole': false},
            },
          ],
        },
      },
    };
    return const JsonEncoder.withIndent('  ').convert(doc);
  }

  /// Builds a ready-to-run Hermes / OpenAI-compatible shell setup snippet for USB-C, Wi-Fi / LAN, or Bluetooth.
  static String buildHermesSnippet({
    required String baseUrl,
    required String apiKey,
    required bool bluetooth,
    bool lan = false,
    String? tunnelCommand,
  }) {
    final transportLine = lan
        ? '# Direct Wi-Fi / LAN endpoint (same trusted network, Bearer auth required):\n'
        : bluetooth
        ? '# 1. Start Bluetooth bridge on your PC (exposes $baseUrl):\n'
              '${tunnelCommand ?? 'python3 bin/tarkh-bridge.py --bt'}\n\n'
        : '# 1. Forward USB-C port on your PC:\n'
              '${tunnelCommand ?? 'adb -d forward tcp:8080 tcp:8080'}\n\n';
    return '$transportLine'
        '# ${lan ? 'Point' : '2. Point'} Hermes (or any OpenAI-compatible agent) at your phone:\n'
        'export OPENAI_BASE_URL="$baseUrl"\n'
        'export OPENAI_API_KEY="$apiKey"\n'
        'export OPENAI_MODEL="quanta-local"';
  }

  bool get canBenchmarkContext =>
      _settings.useEmbedded || _servedModel?.isLlamaCpp == true;
  final List<ContextBenchResult> _contextResults = [];
  List<ContextBenchResult> get contextResults =>
      List.unmodifiable(_contextResults);
  String? _benchmarkModelLabel;
  String? get benchmarkModelLabel => _benchmarkModelLabel;
  bool get hasContextBenchmarkStatus => _benchmarkModelLabel != null;
  int? _benchmarkingSpan;
  int? get benchmarkingSpan => _benchmarkingSpan;
  int? _benchmarkContextSize;
  int? get benchmarkContextSize => _benchmarkContextSize;
  http.Client? _contextBenchClient;
  String? get projector => _nativeSession?.projector;
  bool _isLoading = false;
  bool get isLoading => _isLoading;
  bool _isImporting = false;
  bool get isImporting => _isImporting;
  ImportProgress? _importProgress;
  ImportProgress? get importProgress => _importProgress;
  bool _isDownloadingBundle = false;
  bool get isDownloadingBundle => _isDownloadingBundle;
  BundleDownloadProgress? _bundleDownloadProgress;
  BundleDownloadProgress? get bundleDownloadProgress => _bundleDownloadProgress;
  bool _bundleOpBusy = false;
  bool get bundleOpBusy => _bundleOpBusy;
  UiError? _uiError;
  UiError? get uiError => _uiError;
  String? get engineError => _uiError?.message;
  CatalogModel? _lastFailedDownloadModel;
  CatalogModel? _missingBundleModelForRepair;
  CatalogModel? get missingBundleModelForRepair => _missingBundleModelForRepair;

  /// Resolves the matching catalog bundle for an installed [local] model.
  CatalogModel? catalogEntryForLocal(LocalModel local) =>
      ModelCatalog.matchCatalogForLocal(local);

  /// Returns all bundle companion files (PLE table, speculative drafter,
  /// vision projector) missing from disk for [local].
  List<BundleCompanionFile> missingCompanionsForLocal(LocalModel local) {
    final entry = catalogEntryForLocal(local);
    if (entry == null) return const [];
    return entry.missingCompanions(_localFiles, lang: _settings.language);
  }

  /// Returns mandatory architectural companion files (e.g. `qwen4_ple.tarkh`)
  /// missing from disk for [local]. Loading MUST be blocked until installed.
  List<BundleCompanionFile> missingRequiredCompanionsForLocal(LocalModel local) {
    final entry = catalogEntryForLocal(local);
    if (entry == null) return const [];
    return entry.missingRequiredCompanions(_localFiles, lang: _settings.language);
  }

  void _setError(UiErrorKind kind, String message) {
    _uiError = UiError(kind: kind, message: message);
    _recordDiagnosticLog('error[${kind.name}]: $message');
  }

  void _clearError([UiErrorKind? kind]) {
    if (kind == null || _uiError?.kind == kind) {
      _uiError = null;
    }
  }

  IncomingPairingRequest? _pendingPairingRequest;
  IncomingPairingRequest? get pendingPairingRequest => _pendingPairingRequest;
  Timer? _pairingExpiryTimer;

  void _handleIncomingPairingRequest(IncomingPairingRequest req) {
    if (_disposed) return;
    // Never silently overwrite an active unconfirmed pending pairing request!
    final current = _pendingPairingRequest;
    if (current != null && current.requestId != req.requestId) {
      return;
    }
    _pairingExpiryTimer?.cancel();
    _pendingPairingRequest = req;
    final ttlSec = req.expiresInSeconds.clamp(10, 120);
    _pairingExpiryTimer = Timer(Duration(seconds: ttlSec), () {
      if (_pendingPairingRequest?.requestId == req.requestId) {
        _pendingPairingRequest = null;
        _notify();
      }
    });
    _notify();
  }

  Future<bool> respondToPairingRequest(
    bool approved, {
    String? requestId,
    String? code,
  }) async {
    final req = _pendingPairingRequest;
    if (req == null) return false;
    if (requestId != null && requestId != req.requestId) return false;
    final expectedCode = req.code.isNotEmpty ? req.code : req.displayCode;
    if (code != null &&
        code.replaceAll('-', '').trim() !=
            expectedCode.replaceAll('-', '').trim()) {
      return false;
    }
    _pairingExpiryTimer?.cancel();
    _pairingExpiryTimer = null;
    _pendingPairingRequest = null;
    _notify();
    try {
      final ok = await _native.respondPairingRequest(
        requestId: req.requestId,
        approved: approved,
        code: expectedCode,
      );
      if (_nativeAvailable) {
        _remoteBridge = await _native.bridgeStatus();
      }
      _continuityNotice = approved
          ? _t(
              'Paired with ${req.clientName}.',
              'Appairé avec ${req.clientName}.',
            )
          : _t(
              'Connection denied for ${req.clientName}.',
              'Connexion refusée pour ${req.clientName}.',
            );
      _syncKeepAwake();
      _notify();
      return ok;
    } on Exception catch (error) {
      _setError(UiErrorKind.share, _message(error));
      _notify();
      return false;
    }
  }

  Future<void> revokePairedClient(String id, {String? clientName}) async {
    if (id.trim().isEmpty) return;
    try {
      _remoteBridge = await _native.revokePairedClient(id);
      if (id.trim() == _activeLanTokenId || _remoteBridge.lanTokensCount == 0) {
        _activeLanToken = null;
        _activeLanTokenId = null;
      }
      final label = (clientName ?? '').trim();
      _continuityNotice = label.isNotEmpty
          ? _t('Revoked $label.', '$label révoqué.')
          : _t('Paired PC revoked.', 'PC appairé révoqué.');
    } on Exception catch (error) {
      _setError(UiErrorKind.share, _message(error));
    }
    _syncKeepAwake();
    _notify();
  }

  Future<void> revokePairedClients() async {
    _pairingExpiryTimer?.cancel();
    _pairingExpiryTimer = null;
    _pendingPairingRequest = null;
    try {
      _remoteBridge = await _native.revokePairedClients();
      _activeLanToken = null;
      _activeLanTokenId = null;
      _continuityNotice = _t(
        'All paired PCs have been revoked.',
        'Tous les PC appairés ont été révoqués.',
      );
    } on Exception catch (error) {
      _setError(UiErrorKind.share, _message(error));
    }
    _syncKeepAwake();
    _notify();
  }
  List<ServedModel> _remoteModels = const [];
  List<ServedModel> get remoteModels => _remoteModels;
  ServedModel? _servedModel;
  LlamaCapabilities? _caps;
  SteerStatus? _steerStatus;
  bool _togglingSteer = false;
  Set<String> _uncensoredModels = const {};
  int _engineEpoch = 0;
  bool _disposed = false;

  ExposurePolicy get policy {
    final session = _nativeSession;
    if (_settings.useEmbedded) {
      return ExposurePolicy.evaluate(
        host: session == null ? '' : '127.0.0.1',
        port: session?.port ?? 8080,
        apiKey: session?.key ?? '',
      );
    }
    return ExposurePolicy.evaluate(
      host: _settings.host,
      port: _settings.port,
      apiKey: _settings.apiKey,
      endpoint: _settings.endpoint,
      language: _settings.language,
    );
  }

  ChatSettings get requestSettings {
    final auto = _settings.useEmbedded || _servedModel?.isLlamaCpp == true;
    final protocol = _settings.reasoningProtocol == ReasoningProtocol.automatic
        ? auto
              ? ReasoningProtocol.llamaCpp
              : ReasoningProtocol.standard
        : _settings.reasoningProtocol;
    final session = _nativeSession;
    final efforts = availableEfforts;
    final effort = efforts.contains(_settings.effort)
        ? _settings.effort
        : efforts.contains('medium')
        ? 'medium'
        : efforts.last;
    final effectiveThink =
        _settings.think && protocol != ReasoningProtocol.standard;
    final effectiveMaxTokens = effectiveThink && _settings.maxTokens < 4096
        ? 4096
        : _settings.maxTokens;
    final activeLower = _activeModelBasenameForReport().toLowerCase();
    final isQwen4Family =
        activeLower.contains('qwen4') || activeLower.contains('qwen3.5');
    final autoPresence = (isQwen4Family && _settings.temperature > 0)
        ? (effectiveThink ? 1.0 : 0.6)
        : 0.0;
    final effectivePresence = _settings.presencePenalty < 0
        ? autoPresence
        : _settings.presencePenalty.clamp(0.0, 2.0);
    final autoThinkingBudget = ChatSettings.resolveAutoThinkingBudget(
      effectiveMaxTokens,
    );
    final effectiveThinkingBudget = !effectiveThink
        ? 0
        : (_settings.thinkingBudget < 0
              ? autoThinkingBudget
              : _settings.thinkingBudget);
    return _settings.copyWith(
      model: _settings.useEmbedded ? 'quanta-local' : _remoteModelId,
      apiKey: _settings.useEmbedded ? session?.key ?? '' : _settings.apiKey,
      reasoningProtocol: protocol,
      effort: effort,
      think: effectiveThink,
      thinkingBudget: effectiveThinkingBudget,
      maxTokens: effectiveMaxTokens,
      presencePenalty: effectivePresence,
    );
  }

  String get _remoteModelId =>
      _settings.model.trim().isEmpty || _settings.model.trim() == 'local'
      ? _remoteModels.firstOrNull?.id ?? 'local'
      : _settings.model.trim();

  List<String> get availableEfforts {
    final detected = _caps?.efforts?.where(effortLevels.contains).toList();
    return detected == null || detected.isEmpty
        ? effortLevels
        : ['none', ...detected.where((effort) => effort != 'none')];
  }

  bool? get supportsVision => _caps?.vision ?? _servedModel?.vision;

  bool get supportsDuplex => (_caps?.duplex ?? _servedModel?.duplex) == true;

  bool _duplexSessionActive = false;
  bool get isDuplexSessionActive => _duplexSessionActive;
  String _lastDuplexReply = '';
  int _duplexRepeatCount = 0;

  /// Caps retained multimodal user turns in `_history` so multi-turn live video
  /// sessions keep full visual memory AND 100% append-only KV prefix cache hits
  /// for recent objects while keeping RAM bounded on very long sessions.
  void _trimExcessLiveImagesInHistory({int maxRetainedImages = 8}) {
    final imgIndices = <int>[];
    for (var i = 0; i < _history.length; i++) {
      final content = _history[i]['content'];
      if (content is List &&
          content.any((p) => p is Map && p['type'] == 'image_url')) {
        imgIndices.add(i);
      }
    }
    if (imgIndices.length <= maxRetainedImages) return;
    final dropCount = imgIndices.length - maxRetainedImages;
    for (var k = 0; k < dropCount; k++) {
      final idx = imgIndices[k];
      final content = _history[idx]['content'];
      if (content is List) {
        final texts = content
            .whereType<Map>()
            .where((p) => p['type'] == 'text')
            .map((p) => (p['text'] ?? '').toString().trim())
            .where((s) => s.isNotEmpty)
            .toList(growable: false);
        _history[idx] = {
          'role': _history[idx]['role'] ?? 'user',
          'content': texts.isNotEmpty ? texts.join('\n') : '[Previous camera frame]',
        };
      }
    }
  }

  /// Removes consecutive verbatim-duplicated `(user, assistant)` loop turns from
  /// wire history (and strips trailing looped replies when a brand-new image is
  /// attached) so an earlier media loop can never hijack a fresh photo in Classic Chat.
  /// When [stripHistoricalImages] is true (e.g. after switching from a Vision model
  /// to a text-only model in the same chat), `image_url` parts are replaced with
  /// their text caption (or `[Previous image]`) so text-only engines never fail with
  /// HTTP 400 `--mmproj is not loaded`.
  static List<Map<String, dynamic>> sanitizeHistoryForNewTurn(
    List<Map<String, dynamic>> history, {
    required bool hasNewImage,
    bool stripHistoricalImages = false,
  }) {
    List<Map<String, dynamic>> applyImageStrip(
      List<Map<String, dynamic>> items,
    ) {
      if (!stripHistoricalImages) return items;
      var changed = false;
      final stripped = <Map<String, dynamic>>[];
      for (final msg in items) {
        final content = msg['content'];
        if (content is List &&
            content.any((p) => p is Map && p['type'] == 'image_url')) {
          changed = true;
          final texts = content
              .whereType<Map>()
              .where((p) => p['type'] == 'text')
              .map((p) => (p['text'] ?? '').toString().trim())
              .where((s) => s.isNotEmpty)
              .toList(growable: false);
          stripped.add({
            ...msg,
            'content': texts.isNotEmpty ? texts.join('\n') : '[Previous image]',
          });
        } else {
          stripped.add(msg);
        }
      }
      return changed ? stripped : items;
    }

    if (history.length < 4) return applyImageStrip(history);
    String normAsst(Object? content) {
      if (content is! String) return '';
      return content.trim().toLowerCase().replaceAll(RegExp(r'\s+'), ' ');
    }

    // Group into (user, assistant) pairs when alternating; preserve non-pair items verbatim.
    final out = <Map<String, dynamic>>[];
    String lastKeptAsst = '';
    int consecutiveDupes = 0;
    var i = 0;
    while (i < history.length) {
      if (i + 1 < history.length &&
          history[i]['role'] == 'user' &&
          history[i + 1]['role'] == 'assistant') {
        final aNorm = normAsst(history[i + 1]['content']);
        if (aNorm.isNotEmpty && aNorm == lastKeptAsst) {
          consecutiveDupes += 1;
          // Drop repeated verbatim loop turns from the wire prompt.
          i += 2;
          continue;
        }
        // If we just skipped a multi-turn loop and we're sending a brand-new
        // photo, also drop the seed pair of that loop so it cannot anchor the
        // new photo to the old object.
        if (hasNewImage && consecutiveDupes > 0 && out.length >= 2) {
          out.removeRange(out.length - 2, out.length);
        }
        consecutiveDupes = 0;
        lastKeptAsst = aNorm;
        out.add(history[i]);
        out.add(history[i + 1]);
        i += 2;
      } else {
        out.add(history[i]);
        i += 1;
      }
    }
    if (hasNewImage && consecutiveDupes > 0 && out.length >= 2) {
      out.removeRange(out.length - 2, out.length);
    }
    return applyImageStrip(out);
  }

  bool get hasLocalProjector => _localFiles.any((file) => file.isProjector);

  static String _normVisionKey(String raw) => raw
      .toLowerCase()
      .replaceAll(
        RegExp(
          r'(?:^|[-_. ])(?:mmproj|ud|iq[1-8][a-z0-9_]*|q[1-8][a-z0-9_]*|bf16|f16|f32|fp16|fp32)(?=[-_. ]|$)',
        ),
        '',
      )
      .replaceAll(RegExp(r'[^a-z0-9]+'), '');

  /// True when a compatible `mmproj-*.gguf` projector is already installed for [model].
  bool hasMatchingProjectorFor(LocalModel model) {
    if (!model.supportsLocalVision) return false;
    final projectors = _localFiles
        .where((f) => f.isProjector && !f.isCompanion)
        .toList();
    if (projectors.isEmpty) return false;
    if (model.supportsQuantaCoreVision) {
      final mLow = model.displayName.toLowerCase();
      final isMiniCpmO =
          mLow.contains('minicpm-o') ||
          mLow.contains('minicpm_o') ||
          mLow.contains('minicpmo');
      return projectors.any((p) {
        final low = p.name.toLowerCase();
        if (isMiniCpmO) {
          return low.contains('minicpm-o') ||
              low.contains('minicpm_o') ||
              low.contains('minicpmo') ||
              (low.contains('minicpm') &&
                  (low.contains('vision') || low.contains('mmproj')));
        }
        return low.contains('qwen4') ||
            low.contains('qwen-4') ||
            low.contains('qwen_4') ||
            (p.directory.isNotEmpty &&
                p.directory == model.directory &&
                !low.contains('minicpm') &&
                !low.contains('gemma') &&
                !low.contains('ministral') &&
                !low.contains('qwen3') &&
                !low.contains('llama'));
      });
    }
    final mk = _normVisionKey(model.displayName);
    for (final p in projectors) {
      if (p.directory.isNotEmpty && p.directory == model.directory) {
        return true;
      }
      final pk = _normVisionKey(p.name);
      if (pk.isNotEmpty &&
          mk.isNotEmpty &&
          (pk == mk ||
              (pk.length >= 6 && (mk.startsWith(pk) || pk.startsWith(mk))))) {
        return true;
      }
    }
    return false;
  }

  /// Returns a 1-tap downloadable `mmproj` Vision module for [model] when it
  /// supports Vision via an external projector that is not installed yet.
  BundleCompanionFile? visionCompanionForModel(LocalModel model) {
    if (!model.supportsLocalVision) return null;
    if (hasMatchingProjectorFor(model)) return null;
    return ModelCatalog.visionCompanionFor(model.displayName);
  }

  /// Non-null when the active local model supports Vision via a downloadable
  /// `mmproj` module that is not installed yet.
  BundleCompanionFile? get missingVisionCompanion {
    if (!_settings.useEmbedded || _localModel == null) return null;
    if (supportsVision == true) return null;
    return visionCompanionForModel(_localModel!);
  }

  bool get isDownloadingVision =>
      _isDownloadingBundle &&
      (_bundleDownloadProgress?.modelId.startsWith('vision:') ?? false);

  bool get isDownloadingSteer =>
      _isDownloadingBundle &&
      (_bundleDownloadProgress?.modelId.startsWith('steer:') ?? false);

  /// True when [model] is a standalone baked Abliterated / Uncensored model.
  bool isBakedAbliteratedModel(LocalModel model) {
    final low = '${model.displayName} ${model.fileName}'.toLowerCase();
    return low.contains('abliterated') || low.contains('uncensored');
  }

  /// True when [model] supports Uncensored mode (either natively baked or via
  /// an opt-in lightweight `.steer` vector).
  bool modelSupportsUncensored(LocalModel model) =>
      isBakedAbliteratedModel(model) ||
      ModelCatalog.steerCompanionFor('${model.displayName} ${model.fileName}') !=
          null;

  /// Per-model Uncensored state (Issue #50): always OFF by default for stock
  /// models, always ON for baked Abliterated models, persisted per model ID.
  bool isModelUncensored(LocalModel model) {
    if (isBakedAbliteratedModel(model)) return true;
    if (_settings.useEmbedded &&
        _localModel?.id == model.id &&
        _steerStatus?.available == true) {
      return _steerStatus!.enabled;
    }
    return _uncensoredModels.contains(model.id);
  }

  /// True when the active loaded model is a standalone baked Abliterated
  /// (Uncensored) model (never double-steered by a `.steer` sidecar).
  bool get isActiveModelBakedAbliterated {
    final label = _settings.useEmbedded
        ? '${_localModel?.displayName ?? ''} ${_localModel?.fileName ?? ''}'
        : (_servedModel?.id ?? '');
    final low = label.toLowerCase();
    return low.contains('abliterated') || low.contains('uncensored');
  }

  /// True when the currently active (or pending) model supports Uncensored mode.
  bool get activeModelSupportsUncensored {
    if (isActiveModelBakedAbliterated) return true;
    if (_steerStatus?.available == true) return true;
    if (missingSteerCompanion != null) return true;
    final target = _localModel ?? _skippedAutoReloadModel;
    if (_settings.useEmbedded && target != null) {
      return modelSupportsUncensored(target);
    }
    return false;
  }

  /// True when Uncensored mode is currently active on the loaded/pending model.
  bool get isActiveModelUncensored {
    if (isActiveModelBakedAbliterated) return true;
    if (_steerStatus?.available == true) return _steerStatus!.enabled;
    final target = _localModel ?? _skippedAutoReloadModel;
    if (_settings.useEmbedded && target != null) {
      return _uncensoredModels.contains(target.id);
    }
    return false;
  }

  bool hasMatchingSteerFor(LocalModel model) {
    final comp = ModelCatalog.steerCompanionFor(
      '${model.displayName} ${model.fileName}',
    );
    if (comp == null) return false;
    if (CatalogModel.isBundleFilePresent(
      comp.fileName,
      comp.estimatedBytes,
      _localFiles,
    )) {
      return true;
    }
    final low = '${model.displayName} ${model.fileName}'.toLowerCase();
    final family = low.contains('qwen4') || low.contains('qwen-4')
        ? 'qwen4'
        : low.contains('minicpm-o') ||
              low.contains('minicpm_o') ||
              low.contains('minicpmo')
        ? 'minicpm-o'
        : low.contains('minicpm5') || low.contains('minicpm-5')
        ? 'minicpm5'
        : low.contains('inkling')
        ? 'inkling'
        : '';
    if (family.isEmpty) return false;
    return _localFiles.any((f) {
      final fn = (f.fileName.isNotEmpty ? f.fileName : f.name).toLowerCase();
      return fn.endsWith('.steer') && fn.contains(family) && f.bytes >= 64;
    });
  }

  /// Non-null when the active (or pending auto-reload) local model supports live
  /// `.steer` uncensored switching via a tiny 81-163 KiB sidecar not yet on disk.
  BundleCompanionFile? get missingSteerCompanion {
    if (!_settings.useEmbedded) return null;
    final target = _localModel ?? _skippedAutoReloadModel;
    if (target == null) return null;
    final targetLow = '${target.displayName} ${target.fileName}'.toLowerCase();
    if (targetLow.contains('abliterated') || targetLow.contains('uncensored')) {
      return null;
    }
    if (_steerStatus?.available == true) return null;
    if (hasMatchingSteerFor(target)) return null;
    return ModelCatalog.steerCompanionFor(
      '${target.displayName} ${target.fileName}',
    );
  }

  /// True when a local Quanta Core model (e.g. MiniCPM5 / Inkling) runs
  /// text-only without native mmproj Vision support in the engine.
  bool get isLocalQuantaCoreTextOnly =>
      _settings.useEmbedded &&
      (_localModel?.requiresQuantaCore ?? false) &&
      !(_localModel?.supportsLocalVision ?? false) &&
      supportsVision != true;

  VisionAvailability get visionStatus {
    final supported = supportsVision == true;
    if (supported) {
      return _settings.visionEnabled
          ? VisionAvailability.active
          : VisionAvailability.availableOff;
    }
    if (_settings.useEmbedded &&
        _localModel != null &&
        hasMatchingProjectorFor(_localModel!)) {
      return VisionAvailability.availableOff;
    }
    return VisionAvailability.unavailable;
  }

  bool get effectiveVisionActive => visionStatus == VisionAvailability.active;

  /// True when the active model supports native Live Vision (Qwen4-35B or
  /// MiniCPM-o 5.5 in embedded `quanta_core`, or a vision-capable remote server).
  /// Non-native local models keep Vision in Classic Chat only so Live Voice never
  /// prompts for a Vision package on text-only or external-mmproj models.
  bool get supportsNativeLiveVision {
    if (_settings.useEmbedded) {
      final local = _localModel;
      if (local == null || !local.supportsQuantaCoreVision) return false;
      return supportsVision == true ||
          visionStatus == VisionAvailability.availableOff;
    }
    return supportsVision == true;
  }

  Future<void> toggleVision() async {
    final nextEnabled = !_settings.visionEnabled;
    updateSettings(_settings.copyWith(visionEnabled: nextEnabled));
    if (!nextEnabled) {
      _attachments.removeWhere((att) => att.isImage);
      _notify();
    }
    if (_settings.useEmbedded &&
        _localModel != null &&
        hasMatchingProjectorFor(_localModel!) &&
        !_isLoading &&
        !_isGenerating &&
        !_isBenchmarking) {
      await loadModel(_localModel!, projectorId: nextEnabled ? null : '');
    }
  }

  Future<void> requestBatteryPriority() async {
    if (!_nativeAvailable) return;
    await _native.requestIgnoreBatteryOptimizations();
    await Future<void>.delayed(const Duration(milliseconds: 600));
    await refreshMemory();
  }
  bool get canSend =>
      _initialized &&
      policy.allowed &&
      !_isLoading &&
      !_isCompacting &&
      !_isBenchmarking &&
      !_purgingContext &&
      (!_settings.useEmbedded ||
          _connectionState == EngineConnectionState.connected);

  EngineConnectionState _connectionState = EngineConnectionState.checking;
  EngineConnectionState get connectionState => _connectionState;

  String get announcedModel {
    if (_isLoading) {
      final model = _localModel?.displayName;
      return _t(
        'Loading ${model ?? 'model'}…',
        'Chargement de ${model ?? 'modèle'}…',
      );
    }
    return switch (_connectionState) {
      EngineConnectionState.idle =>
        _settings.useEmbedded
            ? _t('Choose a model', 'Choisir un modèle')
            : _t('Connect to a server', 'Connexion au serveur'),
      EngineConnectionState.checking => _t(
        'Connecting…',
        'Connexion en cours…',
      ),
      EngineConnectionState.connected =>
        _settings.useEmbedded
            ? _localModel?.displayName ?? _t('Embedded engine', 'Moteur embarqué')
            : _servedModel?.id ?? _t('Server connected', 'Serveur connecté'),
      EngineConnectionState.offline =>
        _settings.useEmbedded
            ? _t('Embedded engine stopped', 'Moteur embarqué arrêté')
            : _t('Server unreachable', 'Serveur injoignable'),
      EngineConnectionState.locked =>
        policy.error ?? _t('Connection unavailable', 'Connexion indisponible'),
    };
  }

  final List<ChatMessage> _messages = [];
  List<ChatMessage> get messages => List.unmodifiable(_messages);

  final List<Map<String, dynamic>> _history = [];

  final List<QuantaAttachment> _attachments = [];
  List<QuantaAttachment> get attachments => List.unmodifiable(_attachments);

  bool _isGenerating = false;
  bool get isGenerating => _isGenerating;

  bool _isBenchmarking = false;
  bool get isBenchmarking => _isBenchmarking;

  String? _benchResultText;
  String get benchResultText =>
      _benchResultText ?? _t('No measurements yet.', 'Pas encore mesuré.');

  http.Client? _activeRequestClient;
  Map<String, dynamic>? _activeUserMessagePayload;
  Map<String, dynamic>? _truncatedTurnUserPayload;
  String? _truncatedTurnAssistantId;
  int _idCounter = 0;

  /// Keeps position-0 `enforceResponseLanguage` strictly invariant across the
  /// entire lifetime of a conversation (including speculative photo prewarm,
  /// captionless image sends, text follow-ups, and Continue) so the system
  /// prompt never mutates mid-chat and invalidates KV prefix reuse.
  bool _conversationUsesImageLanguageMode({required bool currentHasImage}) {
    for (final msg in _history) {
      if (msg['role'] == 'user') {
        final content = msg['content'];
        if (content is List) {
          for (final part in content) {
            if (part is Map && part['type'] == 'image_url') return true;
          }
        }
        return false;
      }
    }
    return currentHasImage;
  }

  Set<String> _favoriteModels = const {};
  Set<String> get favoriteModels => _favoriteModels;

  bool isFavoriteModel(String key, {String? linkedKey}) =>
      _favoriteModels.contains(key) ||
      (linkedKey != null &&
          linkedKey.isNotEmpty &&
          _favoriteModels.contains(linkedKey));

  Future<void> toggleFavoriteModel(String key, {String? linkedKey}) async {
    final k = key.trim();
    if (k.isEmpty) return;
    final linked = linkedKey?.trim();
    final next = Set<String>.from(_favoriteModels);
    final currently =
        next.contains(k) ||
        (linked != null && linked.isNotEmpty && next.contains(linked));
    if (currently) {
      next.remove(k);
      if (linked != null && linked.isNotEmpty) next.remove(linked);
    } else {
      next.add(k);
    }
    _favoriteModels = Set.unmodifiable(next);
    _notify();
    await _prefsStore.saveFavoriteModels(_favoriteModels);
  }

  Future<void> init() async {
    _settings = await _prefsStore.load();
    _savedPeers = List.unmodifiable(await _prefsStore.loadSavedPeers());
    _favoriteModels = Set.unmodifiable(await _prefsStore.loadFavoriteModels());
    // Uncensored (.steer) mode is strictly OFF by default on every app launch so
    // stock models always start clean with the toggle unchecked unless explicitly
    // enabled by the user during the active session.
    _uncensoredModels = const {};
    _lastLoadedModelId = await _prefsStore.loadLastLoadedModelId();
    _modelLastUsedMs = Map.unmodifiable(await _prefsStore.loadModelLastUsed());
    _autoUnloadOnExit = await _prefsStore.loadAutoUnloadOnExit();
    _dismissedUpdateVersion = await _prefsStore.loadDismissedUpdateVersion();
    _onboardingCompleted = await _prefsStore.loadOnboardingCompleted();
    _voiceAvatarStyle = await _prefsStore.loadVoiceAvatarStyle();
    _omniVoiceUrl = await _prefsStore.loadOmniVoiceUrl();
    _nativeAvailable = await _native.available();
    if (_disposed) return;
    if (NativeEngine.isAndroid || _nativeAvailable) {
      try {
        final nativeVer = await _native.getAppVersion();
        if (nativeVer != null && nativeVer.versionName.isNotEmpty) {
          _appVersion =
              parseVersion(nativeVer.versionName)?.normalized ??
              nativeVer.versionName;
        }
      } catch (_) {}
      _native.onUpdateDownloadProgress((state) {
        if (_disposed) return;
        _appUpdateDownloadState = state;
        _notify();
      });
    }
    if (NativeEngine.isAndroid) {
      try {
        final directory = await _native.chatDirectory();
        if (directory != null) _archive = ChatArchive(directory);
      } on MissingPluginException {
        // The desktop and web clients keep their conversation in memory.
      }
      _native.onContinuityEvents(
        onRemoteShutdown: _handleRemoteShutdownEvent,
        onBridgeChanged: (status) {
          _remoteBridge = status;
          _syncKeepAwake();
          _notify();
        },
        onDeepLink: (uri) {
          unawaited(handleDeepLink(uri));
        },
        onPairingRequest: _handleIncomingPairingRequest,
      );
    }
    if (_nativeAvailable) {
      _native.onImportProgress((progress) {
        _importProgress = progress;
        _notify();
      });
      _native.onBundleDownloadProgress((progress) {
        final wasActive = _isDownloadingBundle;
        _bundleDownloadProgress = progress.active ? progress : null;
        _isDownloadingBundle = progress.active;
        if (!progress.active) {
          if (progress.error != null && progress.error!.isNotEmpty) {
            _setError(UiErrorKind.download, progress.error!);
          } else if (progress.overallFraction >= 1.0) {
            _clearError(UiErrorKind.download);
            _lastFailedDownloadModel = null;
          } else if (wasActive) {
            _clearError(UiErrorKind.download);
          }
          unawaited(_refreshLibraryAndStorageAfterDownload());
        }
        _notify();
      });
      NativeEngine.setConfirmStopServerListener(requestStopServerConfirmation);
      _native.onAppResumed(() {
        unawaited(reconcileDownloadState());
        unawaited(bridgeStatus().catchError((Object _) => _remoteBridge));
        _syncKeepAwake();
      });
      if (!NativeEngine.isAndroid) {
        _native.onContinuityEvents(
          onRemoteShutdown: _handleRemoteShutdownEvent,
          onBridgeChanged: (status) {
            _remoteBridge = status;
            _syncKeepAwake();
            _notify();
          },
          onDeepLink: (uri) {
            unawaited(handleDeepLink(uri));
          },
          onPairingRequest: _handleIncomingPairingRequest,
        );
      }
      try {
        await _native.setLanguage(_settings.language);
        await _native.setDownloadSource(_settings.downloadSource);
        _localFiles = List.unmodifiable(await _native.list());
        _remoteBridge = await _native.bridgeStatus();
        await _native.setAutoUnloadOnExit(_autoUnloadOnExit);
      } on Exception catch (error) {
        _setError(UiErrorKind.general, _message(error));
      }
      try {
        _memory = await _native.memory();
      } catch (_) {}
      try {
        _storageStats = await _native.storageStats();
      } catch (_) {}
      await reconcileDownloadState();
    } else if (NativeEngine.isIOS) {
      try {
        _memory = await _native.memory();
      } catch (_) {}
    }
    _initialized = true;
    if (_autoCheckUpdatesOnInit) {
      unawaited(checkForAppUpdate(silent: true));
    }
    final initialLink = (NativeEngine.isAndroid || _nativeAvailable)
        ? await _native.getInitialDeepLink()
        : null;
    if (initialLink != null && initialLink.isNotEmpty) {
      await handleDeepLink(initialLink);
      return;
    }
    if (_settings.useEmbedded) {
      _connectionState = EngineConnectionState.idle;
      final lastId = _lastLoadedModelId;
      if (_nativeAvailable && lastId != null && lastId.isNotEmpty) {
        final candidate = _localFiles
            .where((f) => !f.isProjector && !f.isCompanion && f.id == lastId)
            .firstOrNull;
        if (candidate != null) {
          if (canSafelyAutoReload(candidate, _memory)) {
            _skippedAutoReloadModel = null;
            _notify();
            unawaited(loadModel(candidate));
          } else {
            _skippedAutoReloadModel = candidate;
            _notify();
          }
          return;
        }
      }
      _notify();
    } else {
      if (_isDeadEphemeralPeerLoopback()) {
        if (_nativeAvailable) {
          try {
            _peerTunnel = await _native.peerTunnelStatus();
          } catch (_) {}
        }
        if (_disposed) return;
      }
      if (_isDeadEphemeralPeerLoopback()) {
        final btPeer = _preferredBluetoothPeer;
        if (btPeer != null) {
          final ok = await connectToSavedPeer(btPeer, animateArrival: false);
          if (!ok && !_disposed && _uiError == null) {
            _connectionState = EngineConnectionState.offline;
            _setError(
              UiErrorKind.share,
              _t(
                'Previous Bluetooth session with ${btPeer.name} ended. Tap Retry or open Pair to reconnect.',
                'La session Bluetooth précédente avec ${btPeer.name} est fermée. Touchez Réessayer ou ouvrez Appairer pour vous reconnecter.',
              ),
            );
            _notify();
          }
          return;
        }
        await refreshModel(recoverStaleLoopbackToLocal: true);
        if (!_disposed && !_settings.useEmbedded) {
          _startClientContinuityListener();
        }
        return;
      }
      await refreshModel();
      _startClientContinuityListener();
    }
  }

  void updateSettings(ChatSettings next) {
    final changedEndpoint =
        _settings.useEmbedded != next.useEmbedded ||
        _settings.endpoint != next.endpoint ||
        _settings.host != next.host ||
        _settings.port != next.port ||
        _settings.apiKey != next.apiKey;
    final changedRemoteModel =
        !next.useEmbedded && _settings.model != next.model;
    final languageChanged = _settings.language != next.language;
    final downloadSourceChanged =
        _settings.downloadSource != next.downloadSource;
    final deepResearchEnabled = !_settings.deepResearch && next.deepResearch;
    _settings = next;
    if (_nativeAvailable && languageChanged) {
      unawaited(_native.setLanguage(next.language).catchError((Object _) {}));
    }
    if (_nativeAvailable && downloadSourceChanged) {
      unawaited(
        _native
            .setDownloadSource(next.downloadSource)
            .catchError((Object _) {}),
      );
    }
    if (_nativeAvailable && deepResearchEnabled) {
      unawaited(
        _native.requestNotificationPermission().catchError((Object _) => false),
      );
    }
    if (changedEndpoint || changedRemoteModel) {
      _engineEpoch++;
      stopContextBenchmark();
      stopGeneration();
      _caps = null;
      _steerStatus = null;
      _clearError();
      if (changedEndpoint) {
        _stopClientContinuityListener();
        _remoteModels = const [];
        _nativeSession = null;
        _residentChat = null;
        _localModel = null;
        _remoteBridge = _clearActiveBridgeFlags(_remoteBridge);
        if (_nativeAvailable) {
          unawaited(
            _native.stop().then((_) async {
              if (!_disposed) {
                _remoteBridge = await _native.bridgeStatus();
                _notify();
              }
            }).catchError((Object _) {}),
          );
        }
        if (_peerTunnel.connected &&
            (next.useEmbedded || next.endpoint.trim() != _peerTunnel.endpoint)) {
          _peerTunnel = const PeerTunnelStatus();
          unawaited(_native.disconnectPeerTunnel().catchError((Object _) => const PeerTunnelStatus()));
        }
        _isLoading = false;
        _connectionState = next.useEmbedded || policy.allowed
            ? EngineConnectionState.idle
            : EngineConnectionState.locked;
      }
      _servedModel = _remoteModels
          .where((model) => model.id == _remoteModelId)
          .firstOrNull;
    }
    _notify();
    _pendingSave = _pendingSave.then((_) => _prefsStore.save(next)).catchError((
      Object error,
    ) {
      debugPrint('Quanta: échec de sauvegarde des réglages.');
    });
  }

  void toggleTheme([Brightness? currentBrightness]) {
    final nextMode = currentBrightness != null
        ? (currentBrightness == Brightness.dark
              ? ThemeMode.light
              : ThemeMode.dark)
        : switch (_settings.themeMode) {
            ThemeMode.dark => ThemeMode.light,
            ThemeMode.light => ThemeMode.dark,
            ThemeMode.system => ThemeMode.light,
          };
    updateSettings(_settings.copyWith(themeMode: nextMode));
  }

  void applyPowerProfile(
    PowerProfile profile, {
    bool applyImmediately = false,
  }) {
    final (cpuCap, gpuCap) = switch (profile) {
      PowerProfile.eco => (60, 40),
      PowerProfile.sweetSpot => (85, 80),
      PowerProfile.max => (100, 100),
    };
    final changed =
        _settings.powerProfile != profile ||
        _settings.cpuCapPercent != cpuCap ||
        _settings.gpuCapPercent != gpuCap;
    updateSettings(
      _settings.copyWith(
        powerProfile: profile,
        cpuCapPercent: cpuCap,
        gpuCapPercent: gpuCap,
      ),
    );
    if (applyImmediately && _nativeAvailable && _settings.useEmbedded) {
      final activeModel = _localModel;
      if (activeModel != null && !_isLoading && !_isBenchmarking) {
        if (_isGenerating) stopGeneration();
        _continuityNotice = profile == PowerProfile.eco
            ? _t(
                'Eco mode active: throttling engine to cool down.',
                'Mode Éco actif : refroidissement du moteur en cours.',
              )
            : _t(
                'Power profile applied.',
                'Profil de puissance appliqué.',
              );
        _notify();
        if (changed || _nativeSession != null) {
          unawaited(loadModel(activeModel));
        }
      } else if (profile == PowerProfile.eco) {
        _continuityNotice = _t(
          'Eco mode enabled for next model run.',
          'Mode Éco activé pour le prochain chargement.',
        );
        _notify();
      }
    }
  }

  void applyPreset(String preset) {
    switch (preset) {
      case 'fast':
        updateSettings(
          _settings.copyWith(
            think: false,
            effort: 'none',
            temperature: 0.2,
            maxTokens: 1024,
            replyLength: ReplyLength.short,
          ),
        );
      case 'balanced':
        updateSettings(
          _settings.copyWith(
            think: true,
            effort: 'medium',
            temperature: 0.6,
            maxTokens: 2048,
            replyLength: ReplyLength.balanced,
          ),
        );
      case 'deep':
        updateSettings(
          _settings.copyWith(
            think: true,
            effort: 'max',
            temperature: 0.7,
            maxTokens: 4096,
            replyLength: ReplyLength.detailed,
          ),
        );
    }
  }

  /// True when Client mode points at an ephemeral `127.0.0.1:<port>` loopback
  /// endpoint created by a previous Bluetooth `PeerClientBridge` session
  /// (`ServerSocket(0)`) whose local tunnel is no longer active.
  bool _isDeadEphemeralPeerLoopback() {
    if (_settings.useEmbedded || _peerTunnel.connected) return false;
    final raw = _settings.endpoint.trim();
    if (raw.isEmpty) return false;
    final uri = Uri.tryParse(raw.contains('://') ? raw : 'http://$raw');
    if (uri == null || !uri.hasPort) return false;
    final host = uri.host.toLowerCase();
    if (host != '127.0.0.1' && host != 'localhost' && host != '::1') {
      return false;
    }
    final port = uri.port;
    if (port == 8080 || port == 11434 || port == 18080 || port == 18081) {
      return false;
    }
    return port > 1024;
  }

  SavedPeer? get _preferredBluetoothPeer =>
      _savedPeers.where((p) => p.hasBluetooth).firstOrNull;

  bool _isConnectionRefusedError(Object error) {
    final s = error.toString().toLowerCase();
    return s.contains('connection refused') || s.contains('errno = 111');
  }

  Future<void> refreshModel({bool recoverStaleLoopbackToLocal = false}) async {
    if (_settings.useEmbedded) {
      final session = _nativeSession;
      if (session == null || _isLoading) return;
      try {
        final status = await _native.status();
        if (status.running || session != _nativeSession) return;
        _connectionState = EngineConnectionState.offline;
        _nativeSession = null;
        _residentChat = null;
        _servedModel = null;
        _caps = null;
        _steerStatus = null;
        _setError(
          UiErrorKind.engineStart,
          status.error ??
              _t('Reload the local model.', 'Rechargez le modèle local.'),
        );
      } on Exception catch (error) {
        if (session != _nativeSession) return;
        _setError(UiErrorKind.engineStart, _message(error));
      }
      _notify();
      return;
    }
    final current = policy;
    final turn = ++_engineEpoch;
    final key = _settings.apiKey;
    if (current.error != null) {
      _setError(UiErrorKind.share, current.error!);
    } else {
      _clearError(UiErrorKind.share);
    }
    _connectionState = current.allowed
        ? EngineConnectionState.checking
        : EngineConnectionState.locked;
    _notify();
    if (!current.allowed) return;

    try {
      final models = await _client.fetchModels(current, key);
      if (turn != _engineEpoch || _disposed) return;
      _remoteModels = List.unmodifiable(models);
      _servedModel = models
          .where((model) => model.id == _remoteModelId)
          .firstOrNull;
      _caps = _servedModel?.isLlamaCpp == true && models.length == 1
          ? await _client.fetchLlamaCapabilities(current, key)
          : null;
      if (turn != _engineEpoch || _disposed) return;
      _connectionState = EngineConnectionState.connected;
      unawaited(refreshSteerStatus());
    } on Exception catch (error) {
      if (turn != _engineEpoch || _disposed) return;
      if (recoverStaleLoopbackToLocal &&
          _isDeadEphemeralPeerLoopback() &&
          _isConnectionRefusedError(error)) {
        updateSettings(_settings.copyWith(useEmbedded: true, endpoint: ''));
        return;
      }
      _connectionState = EngineConnectionState.offline;
      _setError(UiErrorKind.share, _message(error));
    }
    _notify();
  }

  Future<void> refreshLocalModels() async {
    if (!_nativeAvailable || _isImporting) return;
    try {
      _localFiles = List.unmodifiable(await _native.list());
      _modelDirectories ??= await _native.modelDirectories();
      final stats = await _native.storageStats();
      if (stats != null) _storageStats = stats;
      _clearError(UiErrorKind.storage);
    } on Exception catch (error) {
      _setError(UiErrorKind.storage, _message(error));
    }
    _notify();
  }

  Future<RamPurgeResult?> purgeRam() async {
    if (!_nativeAvailable || _purgingRam) return null;
    _purgingRam = true;
    _clearError(UiErrorKind.general);
    _notify();
    try {
      final result = await _native.purgeRam();
      await refreshMemory();
      return result;
    } on Exception catch (error) {
      _setError(UiErrorKind.general, _message(error));
      return null;
    } finally {
      _purgingRam = false;
      _notify();
    }
  }

  Future<bool> openAirplaneSettings() => _native.openAirplaneSettings();

  Future<String?> rotateUsbApiKey() => _native.rotateApiKey();

  RemoteBridgeStatus _remoteBridge = const RemoteBridgeStatus();
  RemoteBridgeStatus get remoteBridge => _remoteBridge;

  // Session-only in-memory plaintext of the latest generated/rotated LAN Bearer token.
  // Never persisted to disk; cleared immediately on revoke.
  String? _activeLanToken;
  String? _activeLanTokenId;
  String? get activeLanToken => _activeLanToken;
  String? get activeLanTokenId => _activeLanTokenId;

  List<SavedPeer> _savedPeers = const [];
  List<SavedPeer> get savedPeers => _savedPeers;

  bool _autoUnloadOnExit = true;
  bool get autoUnloadOnExit => _autoUnloadOnExit;

  int _arrivalMotionNonce = 0;
  int get arrivalMotionNonce => _arrivalMotionNonce;
  String? _arrivalFromDevice;
  String? get arrivalFromDevice => _arrivalFromDevice;

  String? _activePeerName;
  String? get activePeerName => _activePeerName ?? _peerTunnel.peerName;

  String? _continuityNotice;
  String? get continuityNotice => _continuityNotice;

  http.Client? _continuitySseClient;
  Timer? _continuityReconnectTimer;
  int _continuitySseEpoch = 0;
  int _lastSeenHandoffSeq = 0;

  /// Best known target name for 1-gesture swipe handoff on the host device
  /// (either a saved peer, an active Bluetooth peer, or the last connected Continuity client).
  String? get suggestedHandoffTargetName =>
      _remoteBridge.handoffTargetName ??
      _remoteBridge.lastClientName ??
      _remoteBridge.btPeerName ??
      (_savedPeers.isNotEmpty ? _savedPeers.first.name : null);

  RemoteBridgeStatus _clearActiveBridgeFlags(RemoteBridgeStatus cur) =>
      RemoteBridgeStatus(
        enginePort: cur.enginePort,
        usbPort: 0,
        lanIp: cur.lanIp,
        wifiEnabled: false,
        wifiBindHost: '127.0.0.1',
        lanRequestedPort: cur.lanRequestedPort,
        lanAllowlist: cur.lanAllowlist,
        lanTokensCount: cur.lanTokensCount,
        lanTokenHint: cur.lanTokenHint,
        btSupported: cur.btSupported,
        btAdapterOn: cur.btAdapterOn,
        btPermissionGranted: cur.btPermissionGranted,
        btDeviceName: cur.btDeviceName,
        btUuid: cur.btUuid,
        btStandardSppUuid: cur.btStandardSppUuid,
        lastClientName: cur.lastClientName,
        autoUnloadOnExit: cur.autoUnloadOnExit,
        pairedClientsCount: cur.pairedClientsCount,
        pairedClients: cur.pairedClients,
      );

  TarkhDeviceRole get deviceRole {
    if (!_settings.useEmbedded) return TarkhDeviceRole.client;
    if (_remoteBridge.isHosting) return TarkhDeviceRole.host;
    return TarkhDeviceRole.local;
  }

  String? consumeContinuityNotice() {
    final msg = _continuityNotice;
    _continuityNotice = null;
    return msg;
  }

  Future<RemoteBridgeStatus> bridgeStatus() async {
    _remoteBridge = await _native.bridgeStatus();
    if (_remoteBridge.lanTokensCount == 0) {
      _activeLanToken = null;
      _activeLanTokenId = null;
    }
    _syncKeepAwake();
    _notify();
    return _remoteBridge;
  }

  Future<RemoteBridgeStatus> setWifiBridge(
    bool enabled, {
    int? port,
    String? allowlist,
  }) async {
    final next = await _native.setWifiBridge(
      enabled,
      port: port,
      allowlist: allowlist,
    );
    _remoteBridge = next;
    final minted = next.generatedLanToken;
    if (minted != null && minted.isNotEmpty) {
      _activeLanToken = minted;
      _activeLanTokenId = next.generatedLanTokenId;
    } else if (_remoteBridge.lanTokensCount == 0) {
      _activeLanToken = null;
      _activeLanTokenId = null;
    }
    _syncKeepAwake();
    _notify();
    return _remoteBridge;
  }

  Future<RemoteBridgeStatus> updateLanConfig({
    required int port,
    required String allowlist,
  }) async {
    _remoteBridge = await _native.updateLanConfig(
      port: port,
      allowlist: allowlist,
    );
    _syncKeepAwake();
    _notify();
    return _remoteBridge;
  }

  Future<String?> generateLanToken({
    String label = 'Wi-Fi / LAN API',
    bool rotate = false,
  }) async {
    final res = await _native.generateLanToken(label: label, rotate: rotate);
    if (res == null) return null;
    _activeLanToken = res.token;
    _activeLanTokenId = res.id;
    _remoteBridge = res.status;
    _syncKeepAwake();
    _notify();
    return res.token;
  }

  Future<RemoteBridgeStatus> revokeLanTokens() async {
    _remoteBridge = await _native.revokeLanTokens();
    _activeLanToken = null;
    _activeLanTokenId = null;
    _syncKeepAwake();
    _notify();
    return _remoteBridge;
  }

  Future<RemoteBridgeStatus> setBluetoothBridge(bool enabled) async {
    _remoteBridge = await _native.setBluetoothBridge(enabled);
    _syncKeepAwake();
    _notify();
    return _remoteBridge;
  }

  Future<void> setAutoUnloadOnExit(bool enabled) async {
    _autoUnloadOnExit = enabled;
    _notify();
    unawaited(_prefsStore.saveAutoUnloadOnExit(enabled));
    if (_nativeAvailable) {
      _remoteBridge = await _native.setAutoUnloadOnExit(enabled);
      _notify();
    }
  }

  Future<void> rememberPeer(SavedPeer peer) async {
    final id = peer.id.trim();
    if (id.isEmpty) return;
    final stamped = peer.copyWith(
      lastUsedMs: DateTime.now().millisecondsSinceEpoch,
    );
    final next = [
      stamped,
      ..._savedPeers.where((p) => p.id != id),
    ].take(8).toList(growable: false);
    _savedPeers = List.unmodifiable(next);
    _notify();
    await _prefsStore.saveSavedPeers(_savedPeers);
  }

  Future<void> removeSavedPeer(String id) async {
    _savedPeers = List.unmodifiable(
      _savedPeers.where((p) => p.id != id).toList(growable: false),
    );
    _notify();
    await _prefsStore.saveSavedPeers(_savedPeers);
  }

  void triggerArrivalAnimation(String? fromDevice) {
    _arrivalFromDevice = fromDevice;
    _arrivalMotionNonce++;
    _notify();
  }

  void _handleRemoteShutdownEvent(String reason) {
    stopContextBenchmark();
    ++_engineEpoch;
    stopGeneration();
    _nativeSession = null;
    _residentChat = null;
    _servedModel = null;
    _caps = null;
    _steerStatus = null;
    _localModel = null;
    _isLoading = false;
    _remoteBridge = _clearActiveBridgeFlags(_remoteBridge);
    _connectionState = EngineConnectionState.idle;
    _continuityNotice = reason == 'web_closed' || reason == 'client_disconnected'
        ? _t(
            'Web session closed: server unloaded & phone RAM freed.',
            'Fenêtre web fermée : serveur déchargé et RAM libérée.',
          )
        : _t(
            'Server unloaded remotely: phone RAM freed.',
            'Serveur éteint à distance : mémoire du téléphone libérée.',
          );
    _notify();
    if (_nativeAvailable) {
      unawaited(
        _native.bridgeStatus().then((st) {
          if (!_disposed) {
            _remoteBridge = st;
            _notify();
          }
        }).catchError((Object _) {}),
      );
    }
    unawaited(refreshMemory());
  }

  /// Ensures a local model is loaded before triggering a 1-gesture handoff.
  /// Returns true when the local engine is ready to host.
  Future<bool> ensureHostEngineReady() async {
    _clearError(UiErrorKind.share);
    if (!_nativeAvailable) {
      _continuityNotice = _t(
        'Hosting requires an Android ARM64 device.',
        'L’hébergement nécessite un appareil Android ARM64.',
      );
      _notify();
      return false;
    }
    if (!_settings.useEmbedded) {
      updateSettings(_settings.copyWith(useEmbedded: true));
    }
    if (_nativeSession != null) return true;
    if (_isLoading) return false;
    final candidate =
        _localModel ??
        _localFiles.where((f) => !f.isProjector && !f.isCompanion).firstOrNull;
    if (candidate == null) {
      _continuityNotice = _t(
        'Import a GGUF model first to host a session.',
        'Importez d’abord un modèle GGUF pour héberger une session.',
      );
      _notify();
      return false;
    }
    await loadModel(candidate);
    return _nativeSession != null;
  }

  /// One-gesture Continuity Handoff: ensures the phone engine & wireless bridge
  /// are running, broadcasts the active session to any waiting tablet/web/client,
  /// and arms automatic RAM unload when the remote window closes.
  Future<RemoteBridgeStatus> handoffToPeer({
    SavedPeer? target,
    bool enableWifi = false,
    bool enableBluetooth = true,
  }) async {
    final ready = await ensureHostEngineReady();
    if (!ready) return _remoteBridge;

    final wantBt = enableBluetooth || (target?.hasBluetooth == true && !(target?.hasWifi ?? false));
    if (enableWifi) {
      _remoteBridge = await _native.setWifiBridge(true);
    }
    if (wantBt || (_remoteBridge.wifiError != null && !_remoteBridge.wifiEnabled && _remoteBridge.btSupported)) {
      _remoteBridge = await _native.setBluetoothBridge(true);
    }
    if (!_remoteBridge.isHosting) {
      _continuityNotice = _remoteBridge.wifiError ??
          _remoteBridge.btError ??
          _t(
            'Could not start Bluetooth bridge.',
            'Impossible de démarrer le pont Bluetooth.',
          );
      _notify();
      return _remoteBridge;
    }

    final title = _messages
            .where((m) => m.role == ChatRole.user)
            .firstOrNull
            ?.text
            .trim() ??
        'Tarkh';
    final shortTitle = title.length > 48 ? title.substring(0, 48) : title;
    final serialized = jsonEncode(
      _messages
          .map(
            (m) => {
              'role': m.role == ChatRole.user ? 'user' : 'assistant',
              'content': m.text,
              'reasoning': m.reasoning,
              'meta': m.stats ?? '',
            },
          )
          .toList(),
    );
    final label = target?.name ?? suggestedHandoffTargetName;
    _remoteBridge = await _native.triggerHandoff(
      title: shortTitle.isEmpty ? 'Tarkh' : shortTitle,
      messagesJson: serialized,
      targetName: label,
      autoUnload: _autoUnloadOnExit,
    );
    _continuityNotice = label != null
        ? _t(
            'Sent to $label · phone hosting ready',
            'Envoyé vers $label · serveur actif',
          )
        : _t(
            'Handoff active · ready on your tablet or browser',
            'Swap actif · prêt sur votre tablette ou navigateur',
          );
    _notify();
    return _remoteBridge;
  }

  Future<void> reclaimFromPeer() async {
    if (_nativeAvailable) {
      _remoteBridge = await _native.reclaimHandoff();
    }
    _continuityNotice = _t(
      'Session resumed locally on this device.',
      'Session reprise en local sur cet appareil.',
    );
    _notify();
  }

  void _notifyRemoteDisconnectBestEffort() {
    final factory = _continuityClientFactory;
    if (factory == null || _settings.useEmbedded) return;
    final base = _continuityBaseUrl();
    if (base == null) return;
    final key = _settings.apiKey.trim();
    final client = factory();
    unawaited(
      client
          .post(
            Uri.parse('$base/tarkh/control/disconnect'),
            headers: {
              if (key.isNotEmpty) 'Authorization': 'Bearer $key',
            },
          )
          .timeout(const Duration(seconds: 2))
          .catchError((Object _) => http.Response('', 500))
          .whenComplete(client.close),
    );
  }

  /// Switch cleanly back to autonomous on-device execution.
  Future<void> switchToLocalMode() async {
    _notifyRemoteDisconnectBestEffort();
    _stopClientContinuityListener();
    _activePeerName = null;
    if (_peerTunnel.connected) {
      await disconnectPeerTunnel();
    }
    if (!_settings.useEmbedded) {
      updateSettings(_settings.copyWith(useEmbedded: true));
    }
    if (_nativeAvailable && _remoteBridge.handoffActive) {
      _remoteBridge = await _native.reclaimHandoff();
    }
    _notify();
  }

  /// Connect as heavy client to a saved peer (Wi-Fi or Bluetooth), persisting
  /// chats locally on this client device and listening for live Handoff events.
  Future<bool> connectToSavedPeer(
    SavedPeer peer, {
    bool animateArrival = true,
  }) async {
    _stopClientContinuityListener();
    _activePeerName = peer.name;
    SavedPeer effectivePeer = peer;
    await rememberPeer(effectivePeer);

    Future<bool> tryWifi() async {
      if (!effectivePeer.hasWifi) return false;
      updateSettings(
        _settings.copyWith(
          useEmbedded: false,
          endpoint: effectivePeer.wifiEndpoint!,
          apiKey: effectivePeer.apiKey,
          model: effectivePeer.model,
        ),
      );
      await refreshModel();
      return _connectionState == EngineConnectionState.connected;
    }

    Future<bool> tryBluetooth() async {
      if (!effectivePeer.hasBluetooth) return false;
      String? resolvedAddress = effectivePeer.btAddress;
      if ((resolvedAddress == null || resolvedAddress.isEmpty) &&
          effectivePeer.btName != null &&
          effectivePeer.btName!.trim().isNotEmpty) {
        final listing = await listBluetoothPeers();
        final needle = effectivePeer.btName!.trim().toLowerCase();
        final match = listing.peers
            .where((p) => p.name.trim().toLowerCase() == needle)
            .firstOrNull;
        if (match != null) {
          resolvedAddress = match.address;
          effectivePeer = effectivePeer.copyWith(btAddress: resolvedAddress);
          await rememberPeer(effectivePeer);
        }
      }
      if (resolvedAddress == null || resolvedAddress.isEmpty) {
        _setError(
          UiErrorKind.share,
          _t(
            'Pair "${effectivePeer.btName ?? effectivePeer.name}" in Android Bluetooth settings first.',
            'Appairez d’abord « ${effectivePeer.btName ?? effectivePeer.name} » dans les réglages Bluetooth Android.',
          ),
        );
        _notify();
        return false;
      }
      await connectBluetoothPeer(
        address: resolvedAddress,
        transport: effectivePeer.transport == 'ble_l2cap' ? 'ble_l2cap' : 'auto',
        psm: effectivePeer.btBlePsm,
        apiKey: effectivePeer.apiKey,
        model: effectivePeer.model,
      );
      return _connectionState == EngineConnectionState.connected;
    }

    bool ok = false;
    if (effectivePeer.transport == 'wifi' && effectivePeer.hasWifi) {
      ok = await tryWifi();
      if (!ok && effectivePeer.hasBluetooth) ok = await tryBluetooth();
    } else if (effectivePeer.hasBluetooth) {
      ok = await tryBluetooth();
      if (!ok && effectivePeer.hasWifi) ok = await tryWifi();
    } else if (effectivePeer.hasWifi) {
      ok = await tryWifi();
    }

    if (ok) {
      if (animateArrival) triggerArrivalAnimation(effectivePeer.name);
      _startClientContinuityListener();
    }
    return ok;
  }

  /// One-tap remote shutdown of the phone compute server from this client app.
  Future<bool> shutdownRemoteHost() async {
    if (_settings.useEmbedded) {
      await unloadModel();
      return true;
    }
    final base = _continuityBaseUrl();
    if (base == null) return false;
    final key = _settings.apiKey.trim();
    try {
      final res = await http
          .post(
            Uri.parse('$base/tarkh/control/shutdown'),
            headers: {
              if (key.isNotEmpty) 'Authorization': 'Bearer $key',
            },
          )
          .timeout(const Duration(seconds: 5));
      if (res.statusCode >= 200 && res.statusCode < 300) {
        _stopClientContinuityListener();
        _connectionState = EngineConnectionState.offline;
        _continuityNotice = _t(
          'Phone server unloaded · RAM freed.',
          'Serveur téléphone éteint · RAM libérée.',
        );
        _notify();
        return true;
      }
    } catch (_) {}
    return false;
  }

  /// Approves a pending local USB-C pairing request directly from a scanned
  /// `tarkh://approve?id=<request_id>&code=<6-digit>` QR code (works even if
  /// the inline banner was not visible yet while the camera scanner was open).
  Future<bool> approvePairingQr(TarkhPairingApproval approval) async {
    if (!_nativeAvailable) return false;
    final matchingPending = _pendingPairingRequest;
    if (matchingPending != null &&
        matchingPending.requestId == approval.requestId) {
      _pairingExpiryTimer?.cancel();
      _pairingExpiryTimer = null;
      _pendingPairingRequest = null;
    }
    try {
      final ok = await _native.respondPairingRequest(
        requestId: approval.requestId,
        approved: true,
        code: approval.code,
      );
      _remoteBridge = await _native.bridgeStatus();
      final label = approval.clientName ??
          matchingPending?.clientName ??
          _t('PC', 'PC');
      _continuityNotice = ok
          ? _t(
              'Paired with $label via QR.',
              'Appairé avec $label par QR code.',
            )
          : _t(
              'QR pairing code expired or invalid. Generate a fresh QR on your PC.',
              'QR code expiré ou invalide. Générez un nouveau QR sur votre PC.',
            );
      _syncKeepAwake();
      _notify();
      return ok;
    } on Exception catch (error) {
      _setError(UiErrorKind.share, _message(error));
      _notify();
      return false;
    }
  }

  /// Handle incoming `tarkh://approve?...`, `tarkh://pair?...`, or `tarkh://handoff?...` deep links.
  Future<bool> handleDeepLink(String rawUri) async {
    final approval = TarkhPairingApproval.tryParse(rawUri);
    if (approval != null) {
      return approvePairingQr(approval);
    }
    final parsed = TarkhPeerPairing.tryParse(rawUri);
    if (parsed == null) return false;
    final peerId = parsed.wifiEndpoint ??
        parsed.btAddress ??
        parsed.btName ??
        'peer-${DateTime.now().millisecondsSinceEpoch}';
    final peer = SavedPeer(
      id: peerId,
      name: parsed.deviceName.isNotEmpty ? parsed.deviceName : 'Tarkh',
      transport: parsed.hasWifi
          ? 'wifi'
          : (parsed.btBlePsm > 0 ? 'ble_l2cap' : 'bluetooth'),
      wifiEndpoint: parsed.wifiEndpoint,
      btName: parsed.btName,
      btAddress: parsed.btAddress,
      btBlePsm: parsed.btBlePsm,
      apiKey: parsed.apiKey,
      model: parsed.model,
    );
    return connectToSavedPeer(peer, animateArrival: true);
  }

  String? _continuityBaseUrl() {
    final base = policy.openaiBaseUrl.trim();
    if (base.isEmpty) return null;
    return base.endsWith('/v1') ? base.substring(0, base.length - 3) : base;
  }

  void _stopClientContinuityListener() {
    _continuitySseEpoch++;
    _continuityReconnectTimer?.cancel();
    _continuityReconnectTimer = null;
    _continuitySseClient?.close();
    _continuitySseClient = null;
  }

  void _startClientContinuityListener() {
    _stopClientContinuityListener();
    final factory = _continuityClientFactory;
    if (factory == null || _settings.useEmbedded || _disposed) return;
    final base = _continuityBaseUrl();
    if (base == null) return;
    final myEpoch = _continuitySseEpoch;
    final key = _settings.apiKey.trim();
    final qp = <String, String>{'client': 'Tarkh App'};
    final uri = Uri.parse('$base/tarkh/events').replace(queryParameters: qp);
    final client = factory();
    _continuitySseClient = client;
    unawaited(() async {
      var sawStream = false;
      try {
        final req = http.Request('GET', uri);
        req.headers['Accept'] = 'text/event-stream';
        req.headers['Accept-Encoding'] = 'identity';
        if (key.isNotEmpty) req.headers['Authorization'] = 'Bearer $key';
        final resp = await client.send(req);
        if (resp.statusCode != 200 || _continuitySseEpoch != myEpoch) return;
        sawStream = true;
        if (_connectionState != EngineConnectionState.connected && !_disposed) {
          _connectionState = EngineConnectionState.connected;
          _notify();
        }
        String eventName = 'message';
        await for (final line in resp.stream
            .transform(const Utf8Decoder(allowMalformed: true))
            .transform(const LineSplitter())) {
          if (_disposed || _continuitySseEpoch != myEpoch) break;
          if (line.startsWith('event:')) {
            eventName = line.substring(6).trim();
          } else if (line.startsWith('data:')) {
            final data = line.substring(5).trim();
            _onClientContinuitySse(eventName, data);
          } else if (line.isEmpty) {
            eventName = 'message';
          }
        }
      } catch (_) {
        // Silent: non-Tarkh OpenAI servers or sleeping hosts simply close/refuse /tarkh/events.
      } finally {
        if (_continuitySseClient == client) {
          _continuitySseClient = null;
        }
        client.close();
        // Auto-reconnect when in live client mode against a real Tarkh Continuity host.
        if (sawStream &&
            !_disposed &&
            !_settings.useEmbedded &&
            _continuitySseEpoch == myEpoch) {
          _continuityReconnectTimer?.cancel();
          _continuityReconnectTimer = Timer(const Duration(seconds: 3), () {
            if (!_disposed &&
                !_settings.useEmbedded &&
                _continuitySseEpoch == myEpoch) {
              _startClientContinuityListener();
            }
          });
        }
      }
    }());
  }

  void _onClientContinuitySse(String eventName, String rawData) {
    if (_disposed) return;
    try {
      final decoded = jsonDecode(rawData);
      if (decoded is! Map<String, dynamic>) return;
      if (eventName == 'handoff') {
        final seq = (decoded['seq'] as num?)?.toInt() ?? 0;
        if (seq > 0 && seq <= _lastSeenHandoffSeq) return;
        if (seq > 0) _lastSeenHandoffSeq = seq;
        final from = (decoded['deviceName'] as String?) ?? activePeerName ?? 'Tarkh';
        final incoming = decoded['messages'];
        if (incoming is List && incoming.isNotEmpty) {
          stopGeneration();
          _editingMessageIndex = null;
          _preEditAttachments = null;
          _attachments.clear();
          _messages.clear();
          _history.clear();
          for (final item in incoming.whereType<Map>()) {
            final roleStr = (item['role'] ?? 'user').toString();
            final content = (item['content'] ?? '').toString();
            final reasoning = (item['reasoning'] ?? '').toString();
            final meta = (item['meta'] ?? '').toString();
            final isUser = roleStr == 'user';
            _messages.add(
              ChatMessage(
                id: 'ho-${++_idCounter}',
                role: isUser ? ChatRole.user : ChatRole.assistant,
                text: content,
                reasoning: reasoning,
                stats: meta.isEmpty ? null : meta,
                inContext: content.isNotEmpty,
              ),
            );
            _history.add({'role': isUser ? 'user' : 'assistant', 'content': content});
          }
          // Heavy client saves the handed-off session under a fresh numeric archive ID
          // so existing local chats are never overwritten and ChatArchive persists cleanly.
          _chatId = DateTime.now().microsecondsSinceEpoch.toString();
          _archiveConversation();
        }
        _continuityNotice = _t(
          'Received session from $from (saved locally).',
          'Session reçue depuis $from (enregistrée sur cet appareil).',
        );
        triggerArrivalAnimation(from);
      } else if (eventName == 'reclaimed') {
        final from = (decoded['deviceName'] as String?) ?? activePeerName ?? 'Tarkh';
        _continuityNotice = _t(
          'Session reclaimed on $from.',
          'Session reprise sur $from.',
        );
        _notify();
      } else if (eventName == 'shutdown') {
        _connectionState = EngineConnectionState.offline;
        _continuityNotice = _t(
          'Phone server unloaded · RAM freed.',
          'Serveur téléphone déchargé · RAM libérée.',
        );
        _notify();
      }
    } catch (_) {}
  }

  Future<bool> openBluetoothSettings() => _native.openBluetoothSettings();

  Future<bool> requestBluetoothDiscoverable({int durationSeconds = 120}) async {
    final ok = await _native.requestBluetoothDiscoverable(
      durationSeconds: durationSeconds,
    );
    if (_nativeAvailable && !_disposed) {
      unawaited(bridgeStatus().catchError((Object _) => _remoteBridge));
    }
    return ok;
  }

  Future<bool> requestEnableBluetooth() async {
    final ok = await _native.requestEnableBluetooth();
    if (_nativeAvailable && !_disposed) {
      unawaited(bridgeStatus().catchError((Object _) => _remoteBridge));
    }
    return ok;
  }

  Future<bool> openUrl(String url) => _native.openUrl(url);

  Future<bool> openInAppBrowser(
    String url, {
    String? title,
    bool dark = false,
  }) => _native.openInAppBrowser(url, title: title, dark: dark);

  Future<bool> shareText(String text, {String subject = 'Tarkh'}) =>
      _native.shareText(text, subject: subject);

  PeerTunnelStatus _peerTunnel = const PeerTunnelStatus();
  PeerTunnelStatus get peerTunnel => _peerTunnel;

  Future<List<DiscoveredWifiPeer>> discoverWifiPeers() =>
      _native.discoverWifiPeers();

  Future<BluetoothPeersListing> listBluetoothPeers() =>
      _native.listBluetoothPeers();

  Future<PeerTunnelStatus> refreshPeerTunnel() async {
    _peerTunnel = await _native.peerTunnelStatus();
    _notify();
    return _peerTunnel;
  }

  /// Connects this Tarkh client app (tablet / second phone) to another Tarkh
  /// server phone directly over Bluetooth (RFCOMM Android<->Android or BLE L2CAP
  /// Android<->iPhone/iPad) and routes `LlamaClient` through the local loopback tunnel.
  Future<PeerTunnelStatus> connectBluetoothPeer({
    required String address,
    String transport = 'auto',
    int psm = 0,
    required String apiKey,
    String model = '',
  }) async {
    _clearError(UiErrorKind.share);
    _notify();
    final st = await _native.connectBluetoothPeer(
      address: address,
      transport: transport,
      psm: psm,
    );
    _peerTunnel = st;
    if (st.connected && st.endpoint != null) {
      updateSettings(
        _settings.copyWith(
          useEmbedded: false,
          endpoint: st.endpoint!,
          apiKey: apiKey.trim(),
          model: model.trim(),
        ),
      );
      await refreshModel();
    } else if (st.error != null) {
      _setError(UiErrorKind.share, st.error!);
      _notify();
    }
    return st;
  }

  Future<void> disconnectPeerTunnel() async {
    _peerTunnel = await _native.disconnectPeerTunnel();
    _notify();
  }

  Future<List<LocalModel>> importModels() async {
    if (!_nativeAvailable || _isImporting || _isLoading) return const [];
    _isImporting = true;
    _clearError(UiErrorKind.download);
    _notify();
    try {
      final imported = await _native.import();
      _localFiles = List.unmodifiable(await _native.list());
      return imported;
    } on Exception catch (error) {
      _setError(UiErrorKind.download, _message(error));
      return const [];
    } finally {
      _isImporting = false;
      _importProgress = null;
      _notify();
    }
  }

  Future<void> cancelImport() => _native.cancelImport();

  Future<void> deleteModel(LocalModel file) async {
    if (_isImporting || _isLoading || _bundleOpBusy) return;
    try {
      await _native.delete(file.id);
      _localFiles = List.unmodifiable(await _native.list());
      _clearError(UiErrorKind.storage);
    } on Exception catch (error) {
      _setError(UiErrorKind.storage, _message(error));
    }
    _notify();
  }

  Future<BundleDeleteResult?> deleteBundle(LocalModel file) async {
    if (!_nativeAvailable || _isImporting || _isLoading || _bundleOpBusy) {
      return null;
    }
    _bundleOpBusy = true;
    _clearError(UiErrorKind.storage);
    _notify();
    try {
      final res = await _native.deleteBundle(file.id);
      _localFiles = List.unmodifiable(await _native.list());
      unawaited(refreshMemory());
      return res;
    } on Exception catch (error) {
      _setError(UiErrorKind.storage, _message(error));
      return null;
    } finally {
      _bundleOpBusy = false;
      _notify();
    }
  }

  Future<OrphanCleanupResult?> cleanupOrphans({bool dryRun = false}) async {
    if (!_nativeAvailable || _isImporting || _isLoading || _bundleOpBusy) {
      return null;
    }
    _bundleOpBusy = true;
    _clearError(UiErrorKind.storage);
    _notify();
    try {
      final res = await _native.cleanupOrphans(dryRun: dryRun);
      if (!dryRun) {
        _localFiles = List.unmodifiable(await _native.list());
        try {
          final stats = await _native.storageStats();
          if (stats != null) _storageStats = stats;
        } catch (_) {}
      }
      return res;
    } on Exception catch (error) {
      _setError(UiErrorKind.storage, _message(error));
      return null;
    } finally {
      _bundleOpBusy = false;
      _notify();
    }
  }

  Future<void> _refreshLibraryAndStorageAfterDownload() async {
    if (!_nativeAvailable || _disposed) return;
    try {
      _localFiles = List.unmodifiable(await _native.list());
    } catch (_) {}
    try {
      final stats = await _native.storageStats();
      if (stats != null) _storageStats = stats;
    } catch (_) {}
    _notify();
  }

  /// Reconciles active or recently completed/failed/cancelled foreground
  /// downloads when the app starts, resumes from background, or recreates its
  /// Activity.
  Future<void> reconcileDownloadState() async {
    if (!_nativeAvailable || _disposed) return;
    try {
      final activeDl = await _native.activeDownloadProgress();
      if (activeDl != null && activeDl.active) {
        _bundleDownloadProgress = activeDl;
        _isDownloadingBundle = true;
        _notify();
        return;
      }
    } catch (_) {}
    TerminalDownloadState? terminal;
    try {
      terminal = await _native.consumeTerminalDownloadState();
    } catch (_) {}
    if (_disposed) return;
    if (terminal != null) {
      _isDownloadingBundle = false;
      _bundleDownloadProgress = null;
      if (terminal.status == 'completed') {
        _clearError(UiErrorKind.download);
        _lastFailedDownloadModel = null;
      } else if (terminal.status == 'failed') {
        if (terminal.modelId.isNotEmpty) {
          _lastFailedDownloadModel ??= ModelCatalog.all
              .where((m) => m.id == terminal!.modelId)
              .firstOrNull;
        }
        _setError(
          UiErrorKind.download,
          terminal.error ??
              _t(
                'Model download failed. Tap to retry.',
                'Échec du téléchargement du modèle. Touchez pour réessayer.',
              ),
        );
      } else if (terminal.status == 'cancelled') {
        _clearError(UiErrorKind.download);
      }
      await _refreshLibraryAndStorageAfterDownload();
      return;
    }
    if (_isDownloadingBundle) {
      _isDownloadingBundle = false;
      _bundleDownloadProgress = null;
      await _refreshLibraryAndStorageAfterDownload();
    }
  }

  bool get prefersChinaMirrors {
    String? country;
    try {
      country = WidgetsBinding.instance.platformDispatcher.locale.countryCode;
    } catch (_) {
      country = null;
    }
    return DownloadSourceResolver.prefersChinaMirrors(
      language: _settings.language,
      countryCode: country,
      timeZoneName: DateTime.now().timeZoneName,
    );
  }

  String get expectedActiveDownloadSourceCode =>
      DownloadSourceResolver.primarySourceFor(
        _settings.downloadSource,
        preferChinaMirrors: prefersChinaMirrors,
      ).code;

  String resolveDownloadUrlForBrowser(String rawUrl) =>
      DownloadSourceResolver.resolveBrowserUrl(
        rawUrl,
        preference: _settings.downloadSource,
        preferChinaMirrors: prefersChinaMirrors,
      );

  Future<BundleDownloadResult?> downloadCatalogBundle(
    CatalogModel model, {
    bool companionsOnly = false,
  }) async {
    if (!_nativeAvailable || !model.supportsDirectDownload) {
      await openUrl(resolveDownloadUrlForBrowser(model.downloadUrl));
      return null;
    }
    if (_isDownloadingBundle || _isImporting) return null;
    _lastFailedDownloadModel = model;

    // Strictly idempotent 1-click install / upgrade: skip any base or companion
    // file already present & complete locally so we NEVER overwrite or re-download!
    final files = companionsOnly
        ? [
            for (final c in model.missingCompanions(
              _localFiles,
              lang: _settings.language,
            ))
              (
                fileName: c.fileName,
                url: c.downloadUrl,
                expectedBytes: c.estimatedBytes,
              ),
          ]
        : model.missingBundleFiles(
            _localFiles,
            lang: _settings.language,
          );
    if (files.isEmpty) {
      _lastFailedDownloadModel = null;
      _missingBundleModelForRepair = null;
      return (ok: true, downloadedCount: 0, totalBytes: 0);
    }
    final remainingEstimatedBytes = files.fold<int>(
      0,
      (sum, f) => sum + f.expectedBytes,
    );
    final space = await _native.hasEnoughSpaceForBundle(
      remainingEstimatedBytes,
      fileNames: [for (final f in files) f.fileName],
    );
    if (!space.hasEnoughSpace) {
      final needGib =
          (space.requiredBytes / (1024 * 1024 * 1024)).toStringAsFixed(1);
      final freeGib =
          (space.availableBytes / (1024 * 1024 * 1024)).toStringAsFixed(1);
      _setError(
        UiErrorKind.download,
        _t(
          'Not enough storage: need $needGib GiB free (including 0.5 GiB safety margin), $freeGib GiB available.',
          'Espace insuffisant : $needGib Gio requis (marge 0,5 Gio incluse), $freeGib Gio disponibles.',
        ),
      );
      _notify();
      return null;
    }

    _isDownloadingBundle = true;
    _clearError(UiErrorKind.download);
    _bundleDownloadProgress = (
      active: true,
      modelId: model.id,
      fileIndex: 1,
      fileCount: files.length,
      fileName: files.first.fileName,
      fileBytes: 0,
      fileTotal: 0,
      overallFraction: 0.0,
      bytesPerSecond: null,
      etaSeconds: null,
      resumedBytes: 0,
      error: null,
      activeSource: expectedActiveDownloadSourceCode,
    );
    _notify();
    try {
      final res = await _native.downloadBundle(
        modelId: model.id,
        modelName: model.name,
        files: files,
        downloadSource: _settings.downloadSource,
      );
      await _native.consumeTerminalDownloadState().catchError((Object _) => null);
      _localFiles = List.unmodifiable(await _native.list());
      try {
        final stats = await _native.storageStats();
        if (stats != null) _storageStats = stats;
      } catch (_) {}
      _lastFailedDownloadModel = null;
      _missingBundleModelForRepair = null;
      return res;
    } on PlatformException catch (error) {
      await _native.consumeTerminalDownloadState().catchError((Object _) => null);
      if (error.code != 'cancelled') {
        _setError(UiErrorKind.download, _message(error));
      }
      try {
        final stats = await _native.storageStats();
        if (stats != null) _storageStats = stats;
      } catch (_) {}
      return null;
    } on Exception catch (error) {
      await _native.consumeTerminalDownloadState().catchError((Object _) => null);
      _setError(UiErrorKind.download, _message(error));
      return null;
    } finally {
      _isDownloadingBundle = false;
      _bundleDownloadProgress = null;
      _notify();
    }
  }

  Future<void> cancelBundleDownload() async {
    if (!_nativeAvailable) return;
    await _native.cancelBundleDownload().catchError((Object _) => false);
  }

  /// 1-tap resumable foreground download of the external Vision module
  /// (`mmproj-*.gguf`) for [forModel] (or the currently loaded model), with
  /// optional automatic reload so Vision turns on immediately once installed.
  Future<bool> downloadVisionModule({
    LocalModel? forModel,
    bool autoReload = true,
  }) async {
    final target = forModel ?? _localModel;
    if (!_nativeAvailable || target == null) return false;
    final companion = visionCompanionForModel(target);
    if (companion == null) return false;
    if (_isDownloadingBundle || _isImporting) return false;

    final space = await _native.hasEnoughSpaceForBundle(
      companion.estimatedBytes,
      fileNames: [companion.fileName],
    );
    if (!space.hasEnoughSpace) {
      final needGib =
          (space.requiredBytes / (1024 * 1024 * 1024)).toStringAsFixed(1);
      final freeGib =
          (space.availableBytes / (1024 * 1024 * 1024)).toStringAsFixed(1);
      _setError(
        UiErrorKind.download,
        _t(
          'Not enough storage for Vision module: need $needGib GiB free, $freeGib GiB available.',
          'Espace insuffisant pour le module Vision : $needGib Gio requis, $freeGib Gio disponibles.',
        ),
      );
      _notify();
      return false;
    }

    _isDownloadingBundle = true;
    _clearError(UiErrorKind.download);
    final downloadId = 'vision:${companion.fileName}';
    _bundleDownloadProgress = (
      active: true,
      modelId: downloadId,
      fileIndex: 1,
      fileCount: 1,
      fileName: companion.fileName,
      fileBytes: 0,
      fileTotal: companion.estimatedBytes,
      overallFraction: 0.0,
      bytesPerSecond: null,
      etaSeconds: null,
      resumedBytes: 0,
      error: null,
      activeSource: expectedActiveDownloadSourceCode,
    );
    _notify();
    var ok = false;
    try {
      await _native.downloadBundle(
        modelId: downloadId,
        modelName: companion.label(_settings.language),
        downloadSource: _settings.downloadSource,
        files: [
          (
            fileName: companion.fileName,
            url: companion.downloadUrl,
            expectedBytes: companion.estimatedBytes,
          ),
        ],
      );
      await _native.consumeTerminalDownloadState().catchError((Object _) => null);
      _localFiles = List.unmodifiable(await _native.list());
      try {
        final stats = await _native.storageStats();
        if (stats != null) _storageStats = stats;
      } catch (_) {}
      if (!_settings.visionEnabled) {
        updateSettings(_settings.copyWith(visionEnabled: true));
      }
      ok = true;
    } on PlatformException catch (error) {
      await _native.consumeTerminalDownloadState().catchError((Object _) => null);
      if (error.code != 'cancelled') {
        _setError(UiErrorKind.download, _message(error));
      }
      try {
        final stats = await _native.storageStats();
        if (stats != null) _storageStats = stats;
      } catch (_) {}
    } on Exception catch (error) {
      await _native.consumeTerminalDownloadState().catchError((Object _) => null);
      _setError(UiErrorKind.download, _message(error));
    } finally {
      _isDownloadingBundle = false;
      _bundleDownloadProgress = null;
      _notify();
    }
    if (ok &&
        autoReload &&
        _settings.useEmbedded &&
        _localModel?.id == target.id &&
        !_isLoading &&
        !_isGenerating) {
      await loadModel(target, projectorId: null);
    }
    return ok;
  }

  /// 1-tap foreground download of the tiny 81-163 KiB `.steer` live toggle
  /// sidecar for [forModel] (or the currently loaded model), followed by an
  /// automatic reload + live enable so the user gets 1-tap uncensored mode.
  Future<bool> downloadSteerModule({
    LocalModel? forModel,
    bool autoReloadAndEnable = true,
  }) async {
    final target = forModel ?? _localModel ?? _skippedAutoReloadModel;
    if (!_nativeAvailable || target == null) return false;
    final companion = ModelCatalog.steerCompanionFor(
      '${target.displayName} ${target.fileName}',
    );
    if (companion == null) return false;
    if (_isDownloadingBundle || _isImporting) return false;

    _isDownloadingBundle = true;
    _clearError(UiErrorKind.download);
    final downloadId = 'steer:${companion.fileName}';
    _bundleDownloadProgress = (
      active: true,
      modelId: downloadId,
      fileIndex: 1,
      fileCount: 1,
      fileName: companion.fileName,
      fileBytes: 0,
      fileTotal: companion.estimatedBytes,
      overallFraction: 0.0,
      bytesPerSecond: null,
      etaSeconds: null,
      resumedBytes: 0,
      error: null,
      activeSource: expectedActiveDownloadSourceCode,
    );
    _notify();
    var ok = false;
    try {
      await _native.downloadBundle(
        modelId: downloadId,
        modelName: companion.label(_settings.language),
        downloadSource: _settings.downloadSource,
        files: [
          (
            fileName: companion.fileName,
            url: companion.downloadUrl,
            expectedBytes: companion.estimatedBytes,
          ),
        ],
      );
      await _native.consumeTerminalDownloadState().catchError((Object _) => null);
      _localFiles = List.unmodifiable(await _native.list());
      ok = true;
    } on PlatformException catch (error) {
      await _native.consumeTerminalDownloadState().catchError((Object _) => null);
      if (error.code != 'cancelled') {
        _setError(UiErrorKind.download, _message(error));
      }
    } on Exception catch (error) {
      await _native.consumeTerminalDownloadState().catchError((Object _) => null);
      _setError(UiErrorKind.download, _message(error));
    } finally {
      _isDownloadingBundle = false;
      _bundleDownloadProgress = null;
      _notify();
    }
    if (ok &&
        autoReloadAndEnable &&
        _settings.useEmbedded &&
        (_localModel?.id == target.id || _localModel == null) &&
        !_isLoading &&
        !_isGenerating) {
      await _persistModelUncensored(target.id, true);
      await loadModel(target);
      await refreshSteerStatus();
      if (_steerStatus?.available == true && !(_steerStatus?.enabled ?? false)) {
        await setSteerEnabled(true);
      }
    }
    return ok;
  }

  Future<void> loadModel(LocalModel model, {String? projectorId}) async {
    if (!_nativeAvailable || _isLoading || _isImporting || _isBenchmarking) {
      return;
    }
    if (!_settings.useEmbedded) {
      updateSettings(_settings.copyWith(useEmbedded: true));
    }
    if (projectorId != null && projectorId.isNotEmpty && !_settings.visionEnabled) {
      updateSettings(_settings.copyWith(visionEnabled: true));
    }
    final turn = ++_engineEpoch;
    stopGeneration();
    _skippedAutoReloadModel = null;
    _missingBundleModelForRepair = null;

    // Hard architectural companion guard: NEVER boot a Qwen4 .tarkh model
    // without its mandatory qwen4_ple.tarkh (5.07 GB) companion, otherwise the
    // model silently degrades into incoherent output loops.
    final missingReq = missingRequiredCompanionsForLocal(model);
    if (missingReq.isNotEmpty) {
      final repairCatalog = catalogEntryForLocal(model);
      final missingNames = missingReq
          .map((c) => '${c.fileName} (${c.sizeLabelFor(_settings.language)})')
          .join(', ');
      _localModel = model;
      _lastAttemptedModel = model;
      _missingBundleModelForRepair = repairCatalog;
      _lastFailedDownloadModel = repairCatalog;
      _connectionState = EngineConnectionState.offline;
      _setError(
        UiErrorKind.download,
        _t(
          'Missing required companion file: $missingNames. Tap "Download missing files" to complete the pack (existing files are kept).',
          'Fichier compagnon obligatoire manquant : $missingNames. Appuyez sur « Télécharger les fichiers manquants » pour compléter le pack (sans écraser les fichiers existants).',
        ),
      );
      _notify();
      return;
    }

    _localModel = model;
    _lastAttemptedModel = model;
    _nativeSession = null;
    _loadedContextSize = null;
    _residentChat = null;
    _servedModel = null;
    _caps = null;
    _steerStatus = null;
    _clearError(UiErrorKind.engineStart);
    _isLoading = true;
    _connectionState = EngineConnectionState.checking;
    _notify();
    if (_nativeAvailable) unawaited(_native.keepAwake(true).catchError((Object _) {}));

    try {
      // Reclaim Flutter decoded image cache before allocating native model RAM
      try {
        PaintingBinding.instance.imageCache.clear();
        PaintingBinding.instance.imageCache.clearLiveImages();
      } catch (_) {}
      final effectiveProjector =
          projectorId ?? (_settings.visionEnabled ? null : '');
      final totalRamMb = ((_memory?.total ?? 0) ~/ (1024 * 1024));
      final kvBudget = KvRamBudget.compute(
        deviceTotalRamMb: totalRamMb > 0 ? totalRamMb : 8192,
        modelName: model.displayName,
        modelFileBytes: model.bytes,
        kvCacheFormat: _settings.kvCacheFormat,
        ramReserveGib: _settings.ramReserveGib,
        isAndroid: NativeEngine.isAndroid || totalRamMb <= 16384,
        isTarkhNative: model.isTarkhNativeFormat,
      );
      final safeLaunchCtx = _settings.contextSize.clamp(
        512,
        kvBudget.maxAllowedCtx,
      );
      _recordDiagnosticLog(
        'loadModel: ${GitHubReportService.sanitizeBasename(model.displayName)} '
        'ctx=$safeLaunchCtx threads=${_settings.threads} kv=${_settings.kvCacheFormat.name} '
        'profile=${_settings.powerProfile.name}',
      );
      final session = await _native.start(
        id: model.id,
        projectorId: effectiveProjector,
        contextSize: safeLaunchCtx,
        threads: _settings.threads,
        prefillThreads: _settings.prefillThreads,
        kvCacheFormat: _settings.kvCacheFormat,
        useGpuPrefill: _settings.useGpuPrefill,
        useVkDecode: _settings.useVkDecode,
        longContextTurbo: _settings.longContextTurbo,
        codecSpec: _settings.codecSpec,
        ramReserveGib: _settings.ramReserveGib,
        powerProfile: _settings.powerProfile,
        cpuCapPercent: _settings.cpuCapPercent,
        gpuCapPercent: _settings.gpuCapPercent,
        adaptiveSpeculative: _settings.adaptiveSpeculative,
        adaptiveThermal: _settings.adaptiveThermal,
      );
      final current = ExposurePolicy.evaluate(
        host: '127.0.0.1',
        port: session.port,
        apiKey: session.key,
      );
      final deadline = DateTime.now().add(const Duration(minutes: 6));
      while (turn == _engineEpoch && !_disposed) {
        final status = await _native.status();
        if (!status.running) {
          throw LlamaException(
            status.error ??
                _t(
                  'The engine stopped during loading.',
                  'Le moteur a quitté le chargement.',
                ),
          );
        }
        try {
          final models = await _client.fetchModels(
            current,
            session.key,
            timeout: const Duration(seconds: 2),
          );
          final served = models
              .where((model) => model.id == 'quanta-local')
              .firstOrNull;
          if (served == null) {
            throw LlamaException(
              _t(
                'The engine is still preparing the model.',
                'Le moteur prépare encore le modèle.',
              ),
            );
          }
          final caps = await _client.fetchLlamaCapabilities(
            current,
            session.key,
          );
          if (turn != _engineEpoch || _disposed) return;
          _nativeSession = session;
          _loadedContextSize = safeLaunchCtx;
          _servedModel = served;
          _caps = caps;
          _connectionState = EngineConnectionState.connected;
          unawaited(_syncSteerAfterLoad(model, turn));
          _lastLoadedModelId = model.id;
          _modelLastUsedMs = Map.unmodifiable({
            ..._modelLastUsedMs,
            model.id: DateTime.now().millisecondsSinceEpoch,
          });
          unawaited(_prefsStore.saveLastLoadedModelId(model.id));
          unawaited(_prefsStore.saveModelLastUsed(_modelLastUsedMs));
          unawaited(bridgeStatus().catchError((Object _) => _remoteBridge));
          unawaited(
            NativeEngine.consumeConfirmStopServer()
                .then((pending) {
                  if (pending) requestStopServerConfirmation();
                })
                .catchError((Object _) {}),
          );
          return;
        } on Exception {
          if (DateTime.now().isAfter(deadline)) {
            throw LlamaException(
              _t(
                'Loading exceeded six minutes. Try a shorter context or smaller model.',
                'Le chargement a dépassé six minutes. Essayez un contexte plus court ou un modèle plus léger.',
              ),
            );
          }
          await Future<void>.delayed(const Duration(milliseconds: 450));
        }
      }
    } on Object catch (error) {
      if (turn != _engineEpoch || _disposed) return;
      _connectionState = EngineConnectionState.offline;
      _setError(UiErrorKind.engineStart, _message(error));
      await _native.stop().catchError((Object _) {});
    } finally {
      if (turn == _engineEpoch) {
        _isLoading = false;
        _syncKeepAwake();
        _notify();
        unawaited(refreshMemory());
      }
    }
  }

  Future<void> unloadModel() async {
    stopContextBenchmark();
    ++_engineEpoch;
    stopGeneration();
    _isLoading = false;
    _localModel = null;
    _nativeSession = null;
    _loadedContextSize = null;
    _lastLoadedModelId = null;
    unawaited(_prefsStore.saveLastLoadedModelId(null));
    _residentChat = null;
    _servedModel = null;
    _caps = null;
    _steerStatus = null;
    _clearError(UiErrorKind.engineStart);
    _remoteBridge = _clearActiveBridgeFlags(_remoteBridge);
    _connectionState = EngineConnectionState.idle;
    try {
      if (_oledServerLock) {
        _oledServerLock = false;
        unawaited(NativeEngine.setOledServerLock(false).catchError((Object _) {}));
      }
      await _native.stop();
      if (_nativeAvailable) {
        _remoteBridge = await _native.bridgeStatus();
      }
    } on Exception catch (error) {
      _setError(UiErrorKind.general, _message(error));
    }
    _syncKeepAwake();
    _notify();
    await refreshMemory();
  }

  Future<void> retryCurrentError() async {
    final kind = _uiError?.kind;
    _uiError = null;
    _notify();
    switch (kind) {
      case UiErrorKind.download:
        final failedModel = _lastFailedDownloadModel;
        if (failedModel != null) {
          await downloadCatalogBundle(failedModel);
        }
      case UiErrorKind.share:
      case UiErrorKind.network:
        if (!_settings.useEmbedded) {
          if (_isDeadEphemeralPeerLoopback()) {
            final btPeer = _preferredBluetoothPeer;
            if (btPeer != null) {
              await connectToSavedPeer(btPeer, animateArrival: false);
              return;
            }
            await refreshModel(recoverStaleLoopbackToLocal: true);
            return;
          }
          await refreshModel();
        }
      case UiErrorKind.generation:
        if (canContinueLast) {
          await continueLastResponse();
        } else if (canRegenerate) {
          await regenerateLast();
        }
      case UiErrorKind.storage:
        await refreshLocalModels();
      case UiErrorKind.general:
        break;
      case UiErrorKind.engineStart:
      case null:
        if (_settings.useEmbedded) {
          final target =
              _lastAttemptedModel ??
              _localModel ??
              modelsSortedByLastUsed.firstOrNull;
          if (target != null) {
            await loadModel(target);
          }
        } else if (_isDeadEphemeralPeerLoopback() &&
            _preferredBluetoothPeer != null) {
          await connectToSavedPeer(
            _preferredBluetoothPeer!,
            animateArrival: false,
          );
        } else {
          await refreshModel();
        }
    }
  }

  Future<void> retryLastEngineAction() => retryCurrentError();

  void dismissEngineError() {
    if (_uiError == null && _missingBundleModelForRepair == null) return;
    _uiError = null;
    _missingBundleModelForRepair = null;
    _notify();
  }

  String _message(Object error) {
    if (error is LlamaException) return error.localized(_settings.language);
    if (error is PlatformException) return error.message ?? error.code;
    if (error is TimeoutException) {
      return _t(
        'The engine took too long to respond.',
        'Le moteur a mis trop de temps à répondre.',
      );
    }
    if (error is FormatException) return error.message;
    final raw = error.toString();
    final low = raw.toLowerCase();
    if (low.contains('connection refused') || low.contains('errno = 111')) {
      final hostPort = (error is http.ClientException && error.uri != null)
          ? '${error.uri!.host}:${error.uri!.port}'
          : _settings.endpoint.trim();
      if (_isDeadEphemeralPeerLoopback()) {
        return _t(
          'Bluetooth tunnel disconnected. Open Connect / Pair to reconnect to your phone.',
          'Tunnel Bluetooth déconnecté. Ouvrez Connecter / Appairer pour vous reconnecter à votre téléphone.',
        );
      }
      return _t(
        'Could not connect to $hostPort. Make sure the Tarkh server is running.',
        'Impossible de se connecter à $hostPort. Vérifiez que le serveur Tarkh est démarré.',
      );
    }
    if (low.contains('failed host lookup') ||
        low.contains('network is unreachable') ||
        low.contains('no route to host')) {
      return _t(
        'Remote host is unreachable. Check Wi-Fi, Bluetooth, or your server address.',
        'Hôte distant injoignable. Vérifiez le Wi-Fi, le Bluetooth ou l’adresse du serveur.',
      );
    }
    return raw;
  }

  Future<QuantaAttachment> extractDocument({
    required String name,
    required Uint8List bytes,
    required String extension,
  }) async {
    final text = await _native.extractDocument(bytes, extension);
    return QuantaAttachment(
      name: name,
      mime: switch (extension) {
        'pdf' => 'application/pdf',
        'pptx' =>
          'application/vnd.openxmlformats-officedocument.presentationml.presentation',
        'xlsx' =>
          'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        _ =>
          'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
      },
      size: bytes.lengthInBytes,
      text: text,
    );
  }

  Future<({QuantaAttachment attachment, int originalBytes, int width, int height})>
      prepareCompressedImage({
    required String name,
    required String fallbackMime,
    required Uint8List rawBytes,
    int maxDim = 1024,
    int quality = 82,
    String? visionDetail,
  }) async {
    final res = await _native.compressImage(
      rawBytes,
      maxDim: maxDim,
      quality: quality,
    );
    final useCompressed = res.bytes.isNotEmpty &&
        (res.bytes.lengthInBytes < rawBytes.lengthInBytes ||
            res.width > 0);
    final outBytes = useCompressed ? res.bytes : rawBytes;
    final outMime = useCompressed ? res.mime : fallbackMime;
    final cleanName = useCompressed && !name.toLowerCase().endsWith('.jpg') &&
            !name.toLowerCase().endsWith('.jpeg')
        ? '${name.replaceAll(RegExp(r'\.[^.]+$'), '')}.jpg'
        : name;
    final attachment = QuantaAttachment.fromImageBytes(
      name: cleanName,
      mime: outMime,
      bytes: outBytes,
      visionDetail: visionDetail,
    );
    return (
      attachment: attachment,
      originalBytes: res.originalBytes,
      width: res.width,
      height: res.height,
    );
  }

  void addAttachment(QuantaAttachment attachment, {bool prewarmMedia = true}) {
    final total = _attachments.fold(
      attachment.size,
      (total, item) => total + item.size,
    );
    if (total > maxMessageAttachmentBytes) {
      throw FormatException(
        _t(
          'Attachments exceed 24 MiB in total.',
          'La taille totale des pièces jointes dépasse 24 Mio.',
        ),
      );
    }
    _attachments.add(attachment);
    _notify();
    if (prewarmMedia &&
        attachment.isImage &&
        !attachment.ephemeralLive &&
        !_isGenerating &&
        !_disposed &&
        effectiveVisionActive &&
        canSend) {
      unawaited(_prewarmAttachedImages());
    }
  }

  /// Speculatively encodes attached image(s) and prefills the open-media prefix
  /// (`<image>...</image>` / `<|vision_start|>...<|vision_end|>`) into KV + DeltaNet
  /// while the user types their question in Classic Chat (~80-90% perceived TTFT drop).
  /// Preemptible per-layer if the user hits Send early, and preserves pre-media checkpoint
  /// if the user removes the attachment.
  Future<void> _prewarmAttachedImages() async {
    if (_disposed || _isGenerating || !effectiveVisionActive || !canSend) {
      return;
    }
    final imageAtts = _attachments
        .where((a) => a.isImage && a.bytes != null && a.bytes!.isNotEmpty)
        .toList(growable: false);
    if (imageAtts.isEmpty) return;
    final current = policy;
    if (!current.allowed) return;
    final key = _settings.useEmbedded
        ? (_nativeSession?.key ?? '')
        : _settings.apiKey;
    try {
      final wireHistory = sanitizeHistoryForNewTurn(
        _history,
        hasNewImage: true,
      );
      final body = buildChatRequest(
        settings: requestSettings,
        text: ' ',
        attachments: imageAtts,
        history: wireHistory,
        stream: false,
        capabilities: _caps,
        enforceResponseLanguage: !_conversationUsesImageLanguageMode(
          currentHasImage: true,
        ),
      );
      final rawMsgs = body['messages'];
      if (rawMsgs is! List || rawMsgs.isEmpty) return;
      final messages = rawMsgs
          .whereType<Map<String, dynamic>>()
          .toList(growable: false);
      if (messages.isEmpty || _disposed || _isGenerating) return;
      await _client.prewarmKv(
        current,
        key,
        messages: messages,
        openMediaPrefix: true,
      );
    } catch (_) {
      // Best-effort speculative prewarm only; normal Send path works identically without it.
    }
  }

  void removeAttachmentAt(int index) {
    if (index < 0 || index >= _attachments.length) return;
    _attachments.removeAt(index);
    _notify();
  }

  List<ChatMessage>? _undoMessages;
  List<Map<String, dynamic>>? _undoHistory;
  List<QuantaAttachment>? _undoAttachments;
  String? _undoChatId;

  bool get canUndoClearChat =>
      _undoMessages != null && _undoMessages!.isNotEmpty;

  void clearChat({bool allowUndo = false}) {
    stopGeneration();
    if (allowUndo && _messages.isNotEmpty) {
      _undoMessages = List<ChatMessage>.from(_messages);
      _undoHistory = [
        for (final h in _history) Map<String, dynamic>.from(h),
      ];
      _undoAttachments = List<QuantaAttachment>.from(_attachments);
      _undoChatId = _chatId;
    } else if (!allowUndo) {
      _undoMessages = null;
      _undoHistory = null;
      _undoAttachments = null;
      _undoChatId = null;
    }
    _messages.clear();
    _history.clear();
    _attachments.clear();
    _editingMessageIndex = null;
    _preEditAttachments = null;
    _chatId = null;
    _notify();
  }

  bool undoClearChat() {
    final prevMsgs = _undoMessages;
    if (prevMsgs == null || prevMsgs.isEmpty) return false;
    stopGeneration();
    _messages
      ..clear()
      ..addAll(prevMsgs);
    _history
      ..clear()
      ..addAll(_undoHistory ?? const []);
    _attachments
      ..clear()
      ..addAll(_undoAttachments ?? const []);
    _chatId = _undoChatId;
    _undoMessages = null;
    _undoHistory = null;
    _undoAttachments = null;
    _undoChatId = null;
    _notify();
    return true;
  }

  Future<List<SavedChat>> listChats() async {
    await _pendingArchive;
    return await _archive?.list() ?? const [];
  }

  List<Map<String, dynamic>> _rebuildHistoryFromMessages(
    List<ChatMessage> source,
  ) {
    final rebuilt = <Map<String, dynamic>>[];
    ChatMessage? user;
    for (final message in source) {
      if (message.isCompacted && message.inContext) {
        rebuilt.add({'role': 'user', 'content': message.text});
        rebuilt.add({
          'role': 'assistant',
          'content': _t(
            'Compacted context retained. Continuing seamlessly.',
            'Mémoire compactée conservée. Suite de la discussion.',
          ),
        });
        user = null;
      } else if (message.role == ChatRole.user) {
        user = message;
      } else if (message.inContext && user != null) {
        final effectiveUserText =
            (user.contextText != null && user.contextText!.isNotEmpty)
            ? user.contextText!
            : message.webSources.isNotEmpty
            ? WebSearchService.formatSearchContext(
                userPrompt: user.text,
                results: message.webSources,
                language: _settings.language,
                hasHistory: rebuilt.isNotEmpty,
              )
            : user.text;
        final request = buildChatRequest(
          settings: ChatSettings(language: _settings.language),
          text: effectiveUserText,
          // Never re-encode expired ephemeral live-video frames in restored history
          attachments: user.attachments
              .where((a) => !a.isEphemeralLive)
              .toList(growable: false),
        );
        rebuilt.add(
          (request['messages'] as List).last as Map<String, dynamic>,
        );
        rebuilt.add({'role': 'assistant', 'content': message.text});
        user = null;
      }
    }
    return rebuilt;
  }

  Future<void> openChat(String id) async {
    await _pendingArchive;
    final saved = await _archive?.open(id);
    if (saved == null || _disposed) return;
    clearChat();
    _chatId = id;
    _messages.addAll(saved);
    for (final message in saved) {
      final sequence = int.tryParse(message.id.split('-').last) ?? 0;
      if (sequence > _idCounter) _idCounter = sequence;
    }
    _history.addAll(_rebuildHistoryFromMessages(saved));
    _notify();
  }

  Future<void> deleteChat(String id) async {
    if (_chatId == id) clearChat();
    await _pendingArchive;
    await _archive?.delete(id);
    if (_nativeAvailable) {
      await _native.deleteChatCache(id).catchError((Object _) {});
      unawaited(refreshMemory());
    }
  }

  Future<void> deleteChats(Iterable<String> ids) async {
    final target = ids.toList();
    if (target.isEmpty) return;
    if (_chatId != null && target.contains(_chatId)) clearChat();
    await _pendingArchive;
    await _archive?.deleteMany(target);
    if (_nativeAvailable) {
      for (final id in target) {
        await _native.deleteChatCache(id).catchError((Object _) {});
      }
      unawaited(refreshMemory());
    }
  }

  Future<void> purgeAllChats() async {
    clearChat();
    await _pendingArchive;
    await _archive?.deleteAll();
    if (_nativeAvailable) {
      await _native.purgeCache().catchError((Object _) {});
      unawaited(refreshMemory());
    }
  }

  Future<void> purgeContextCache() async {
    if (!canPurgeContext) return;
    _purgingContext = true;
    _residentChat = null;
    _clearError(UiErrorKind.storage);
    _notify();
    try {
      await _native.purgeCache();
    } on Exception catch (error) {
      _setError(UiErrorKind.storage, _message(error));
    } finally {
      _purgingContext = false;
      await refreshMemory();
      _notify();
    }
  }

  /// Persists a completed spoken turn (e.g. from the optional Pi 5 Omni voice
  /// bridge) directly inside the active Tarkh chat session and archive so voice
  /// and text conversations share one unified history.
  void recordExternalVoiceTurn({
    required String userText,
    required String assistantText,
    QuantaAttachment? image,
    String? stats,
    String? finishReason,
    List<WebSearchResult> webSources = const [],
  }) {
    final cleanUser = userText.trim();
    final cleanAssistant = assistantText.trim();
    if (cleanUser.isEmpty && cleanAssistant.isEmpty) return;

    final userAtts = image != null
        ? <QuantaAttachment>[image]
        : const <QuantaAttachment>[];
    if (cleanUser.isNotEmpty || userAtts.isNotEmpty) {
      _messages.add(
        ChatMessage(
          id: 'msg-${++_idCounter}',
          role: ChatRole.user,
          text: cleanUser,
          attachments: userAtts,
        ),
      );
      _history.add({'role': 'user', 'content': cleanUser});
    }
    if (cleanAssistant.isNotEmpty) {
      _messages.add(
        ChatMessage(
          id: 'msg-${++_idCounter}',
          role: ChatRole.assistant,
          text: cleanAssistant,
          stats: stats,
          finishReason: finishReason,
          webSources: webSources,
        ),
      );
      _history.add({'role': 'assistant', 'content': cleanAssistant});
    }
    _archiveConversation();
    _notify();
  }

  void _archiveConversation() {
    final archive = _archive;
    if (archive == null ||
        !_messages.any((message) => message.role == ChatRole.user)) {
      return;
    }
    final id = _chatId ??= DateTime.now().microsecondsSinceEpoch.toString();
    final snapshot = _messages
        .where((message) => !message.isStreaming)
        .toList();
    _pendingArchive = _pendingArchive
        .then((_) => archive.save(id, snapshot))
        .catchError((Object _) {
          debugPrint('Quanta: impossible de sauvegarder la discussion.');
        });
  }

  void stopGeneration() {
    if (_duplexSessionActive && _isGenerating) {
      final current = policy;
      if (current.allowed) {
        final key = _settings.useEmbedded
            ? (_nativeSession?.key ?? '')
            : _settings.apiKey;
        // Fire lock-free <1ms /v1/duplex/interrupt so engine seals <|turn_eos|></ai_spoken_slot></unit>
        // cleanly on the very next token and is ready for instant barge-in!
        unawaited(_client.duplexInterrupt(current, key));
      }
    }
    _activeRequestClient?.close();
    _activeRequestClient = null;
    final pendingUserPayload = _activeUserMessagePayload;
    _activeUserMessagePayload = null;
    _prefillProgress = null;
    _isSearchingWeb = false;
    _webSearchStatus = null;
    if (_isGenerating) {
      _isGenerating = false;
      _syncKeepAwake();
      if (_messages.isNotEmpty && _messages.last.isStreaming) {
        final partial = _messages.last.text;
        final hasPartial = partial.trim().isNotEmpty;
        _messages[_messages.length - 1] = _messages.last.copyWith(
          isStreaming: false,
          inContext: hasPartial,
          text: partial.isEmpty
              ? _t('Generation stopped.', 'Génération interrompue.')
              : partial,
        );
        if (hasPartial && pendingUserPayload != null) {
          _history.add(pendingUserPayload);
          _history.add({'role': 'assistant', 'content': partial});
        } else if (hasPartial &&
            pendingUserPayload == null &&
            _history.isNotEmpty &&
            _history.last['role'] == 'assistant') {
          _history[_history.length - 1] = {
            'role': 'assistant',
            'content': partial,
          };
        }
      }
      _archiveConversation();
      _notify();
    }
  }

  /// Rewinds an interrupted early voice turn (user + empty/early assistant)
  /// so an additive user continuation merges cleanly into one coherent prompt.
  String? discardLastTurnForAdditiveMerge({bool preserveEphemeralLive = true}) {
    if (_isGenerating) stopGeneration();
    if (_messages.length >= 2 &&
        _messages.last.role == ChatRole.assistant &&
        _messages[_messages.length - 2].role == ChatRole.user) {
      final prevUser = _messages[_messages.length - 2];
      if (_attachments.isEmpty && prevUser.attachments.isNotEmpty) {
        final kept = preserveEphemeralLive
            ? prevUser.attachments
            : prevUser.attachments.where((a) => !a.ephemeralLive).toList();
        if (kept.isNotEmpty) {
          _attachments.addAll(kept);
        }
      }
      _messages.removeRange(_messages.length - 2, _messages.length);
      _history
        ..clear()
        ..addAll(_rebuildHistoryFromMessages(_messages));
      _archiveConversation();
      _notify();
      return prevUser.text;
    }
    return null;
  }

  /// Preserves the already-spoken portion of an interrupted assistant turn in
  /// both visible transcript and LLM history before appending a follow-up turn.
  void markLastAssistantInterruptedAt(String spokenPortion) {
    if (_isGenerating) stopGeneration();
    if (_messages.isEmpty || _messages.last.role != ChatRole.assistant) return;
    final current = _messages.last;
    final cleanSpoken = spokenPortion.trim();
    final currentText = current.text.trim();
    final effective = cleanSpoken.isNotEmpty
        ? (currentText.length > cleanSpoken.length + 12
            ? '$cleanSpoken ...'
            : (currentText.isNotEmpty ? currentText : cleanSpoken))
        : currentText;
    if (effective.isEmpty) return;
    _messages[_messages.length - 1] = current.copyWith(
      text: effective,
      isStreaming: false,
      inContext: true,
      finishReason: 'interrupted',
    );
    _history
      ..clear()
      ..addAll(_rebuildHistoryFromMessages(_messages));
    _archiveConversation();
    _notify();
  }

  /// Deterministic local extractive summary fallback preserving filenames,
  /// code symbols, key constraints, and turn takeaways without needing an LLM.
  static String buildExtractiveSummary(
    List<ChatMessage> olderMessages, {
    required AppLanguage language,
    int maxChars = 1400,
  }) {
    if (olderMessages.isEmpty) return '';
    final files = <String>[];
    final seenFiles = <String>{};
    final symbols = <String>[];
    final seenSymbols = <String>{};
    final fileRe = RegExp(
      r'\b[\w./-]+\.(?:dart|kt|java|swift|cpp|hpp|c|h|py|rs|ts|tsx|js|jsx|json|ya?ml|md|sh|toml|gradle|tarkh|gguf|pack)\b',
      caseSensitive: false,
    );
    final symbolRe = RegExp(r'`([^`\n]{2,48})`');

    for (final m in olderMessages) {
      final raw = m.text;
      for (final f in fileRe.allMatches(raw)) {
        final v = f.group(0)!;
        if (seenFiles.add(v.toLowerCase()) && files.length < 10) {
          files.add(v);
        }
      }
      for (final s in symbolRe.allMatches(raw)) {
        final v = s.group(1)!.trim();
        if (v.isNotEmpty &&
            seenSymbols.add(v.toLowerCase()) &&
            symbols.length < 12) {
          symbols.add('`$v`');
        }
      }
    }

    String firstSentence(String raw, int cap) {
      final clean = raw
          .replaceAll(RegExp(r'```[\s\S]*?```'), '[code]')
          .replaceAll(RegExp(r'\s+'), ' ')
          .trim();
      if (clean.isEmpty) return '';
      final cut = clean.length > cap ? '${clean.substring(0, cap).trimRight()}…' : clean;
      return cut;
    }

    final buf = StringBuffer();
    if (files.isNotEmpty) {
      buf.writeln(
        language == AppLanguage.fr
            ? '- Fichiers : ${files.join(', ')}'
            : '- Files: ${files.join(', ')}',
      );
    }
    if (symbols.isNotEmpty) {
      buf.writeln(
        language == AppLanguage.fr
            ? '- Symboles : ${symbols.join(', ')}'
            : '- Symbols: ${symbols.join(', ')}',
      );
    }

    final seenBullets = <String>{};
    for (final m in olderMessages) {
      if (buf.length >= maxChars - 120) break;
      final excerpt = firstSentence(m.text, 140);
      if (excerpt.isEmpty) continue;
      if (!seenBullets.add(excerpt.toLowerCase())) continue;
      final prefix = m.isCompacted
          ? (language == AppLanguage.fr ? '- Contexte antérieur : ' : '- Prior memory: ')
          : m.role == ChatRole.user
          ? (language == AppLanguage.fr ? '- Demande : ' : '- User goal: ')
          : (language == AppLanguage.fr ? '- Décision : ' : '- Decision: ');
      buf.writeln('$prefix$excerpt');
    }

    final out = buf.toString().trim();
    if (out.length <= maxChars) return out;
    return '${out.substring(0, maxChars).trimRight()}…';
  }

  /// Summarizes older turns (everything except the last 2 turns = 4 messages)
  /// into a concise structured memory block (`[Mémoire compactée]` /
  /// `[Compacted Context]`) preserving coding decisions, filenames, symbols,
  /// constraints, and open tasks. Uses the local/active engine when connected,
  /// with a deterministic extractive fallback if unavailable or failing.
  Future<bool> compactConversation({bool automatic = false}) async {
    if (_isCompacting || _isLoading || _isBenchmarking) return false;
    if (!automatic && _isGenerating) return false;

    final valid = _messages.where((m) => !m.isError).toList();
    if (valid.length < minMessagesForCompaction) return false;

    final splitIndex = valid.length - keptRecentMessages;
    if (splitIndex <= 0) return false;
    final older = valid.sublist(0, splitIndex);
    final recent = valid.sublist(splitIndex);

    final beforeTokens = estimatedUsedContextTokens;
    _isCompacting = true;
    _notify();

    try {
      final targetSummaryChars =
          (effectiveContextSize * 0.10 * 4).round().clamp(320, 1800);
      final transcriptBuf = StringBuffer();
      for (final m in older) {
        final roleTag = m.isCompacted
            ? 'MEMORY'
            : (m.role == ChatRole.user ? 'USER' : 'ASSISTANT');
        final content = m.text.trim();
        if (content.isEmpty) continue;
        final trimmed =
            content.length > 800 ? '${content.substring(0, 800)}…' : content;
        transcriptBuf.writeln('$roleTag: $trimmed');
        if (transcriptBuf.length >= 6000) break;
      }
      final transcript = transcriptBuf.toString().trim();

      String summary = '';
      final canUseModel =
          policy.allowed &&
          (!_settings.useEmbedded ||
              _connectionState == EngineConnectionState.connected);
      if (canUseModel && transcript.isNotEmpty) {
        final compactClient = http.Client();
        try {
          final request = requestSettings.copyWith(
            systemPrompt: '',
            temperature: 0.2,
            think: false,
            effort: 'none',
          );
          final compactPrompt = _settings.language == AppLanguage.fr
              ? 'Compresse ces anciens tours de conversation en un bloc mémoire ultra-dense '
                    '(puces courtes, maximum $targetSummaryChars caractères). '
                    'Préserve impérativement : décisions techniques/code, noms de fichiers, '
                    'symboles/identifiants, contraintes utilisateur et tâches en cours. '
                    'Réponds uniquement par les puces sans introduction.\n\n$transcript'
              : 'Compress these older conversation turns into an ultra-dense structured '
                    'memory block (short bullet points, max $targetSummaryChars chars). '
                    'Strictly preserve: coding/architecture decisions, filenames, '
                    'symbols/identifiers, user constraints, and open tasks. '
                    'Output only the bullet points with no preamble.\n\n$transcript';
          final body = buildChatRequest(
            settings: request,
            text: compactPrompt,
            stream: true,
            capabilities: _caps,
            disableThink: true,
            maxTokensOverride: 384,
          );
          final rawBuf = StringBuffer();
          var rawReasoning = '';
          Future<void> collectCompaction() async {
            await for (final ev in _client.streamCompletion(
              policy: policy,
              apiKey: request.apiKey,
              body: prepareInklingTextChat(body, _caps),
              requestClient: compactClient,
            )) {
              rawBuf.write(ev.contentDelta);
              rawReasoning += ev.reasoningDelta;
            }
          }

          await collectCompaction().timeout(const Duration(seconds: 20));
          final split = splitThinkTags(rawBuf.toString(), rawReasoning);
          final candidate = split.content.trim();
          if (candidate.isNotEmpty && candidate.length < transcript.length) {
            summary = candidate.length > targetSummaryChars
                ? '${candidate.substring(0, targetSummaryChars).trimRight()}…'
                : candidate;
          }
        } catch (_) {
          // Fall back cleanly to deterministic local extractive summary.
        } finally {
          compactClient.close();
        }
      }

      if (summary.isEmpty) {
        summary = buildExtractiveSummary(
          older,
          language: _settings.language,
          maxChars: targetSummaryChars,
        );
      }
      if (summary.isEmpty) return false;

      final header = _settings.language == AppLanguage.fr
          ? '[Mémoire compactée]'
          : '[Compacted Context]';
      final memoryBlock = '$header\n$summary';

      final compactedMsg = ChatMessage(
        id: 'compact-${++_idCounter}',
        role: ChatRole.assistant,
        text: memoryBlock,
        inContext: true,
        isCompacted: true,
      );

      // Clear stale pre-compaction promptTokens/cachedTokens on kept turns so
      // context usage pressure smoothly recalculates from compacted memory.
      final keptClean = recent
          .map(
            (m) => m.copyWith(
              promptTokens: null,
              cachedTokens: null,
            ),
          )
          .toList(growable: false);

      _messages
        ..clear()
        ..add(compactedMsg)
        ..addAll(keptClean);

      _history
        ..clear()
        ..add({'role': 'user', 'content': memoryBlock})
        ..add({
          'role': 'assistant',
          'content': _t(
            'Compacted context retained. Continuing seamlessly.',
            'Mémoire compactée conservée. Suite de la discussion.',
          ),
        });

      ChatMessage? pendingUser;
      for (final m in keptClean) {
        if (m.role == ChatRole.user) {
          pendingUser = m;
        } else if (m.inContext && pendingUser != null) {
          final effectiveUserText =
              (pendingUser.contextText != null &&
                  pendingUser.contextText!.isNotEmpty)
              ? pendingUser.contextText!
              : pendingUser.text;
          final req = buildChatRequest(
            settings: ChatSettings(language: _settings.language),
            text: effectiveUserText,
            attachments: pendingUser.attachments,
          );
          _history.add((req['messages'] as List).last as Map<String, dynamic>);
          _history.add({'role': 'assistant', 'content': m.text});
          pendingUser = null;
        }
      }

      _residentChat = null;
      final afterTokens = estimatedUsedContextTokens;
      final savedPct = beforeTokens > 0
          ? (((beforeTokens - afterTokens) / beforeTokens) * 100)
                .round()
                .clamp(0, 99)
          : 0;
      _compactionNotice = _t(
        'Context compacted · -$savedPct%',
        'Contexte compacté · -$savedPct%',
      );
      _recordDiagnosticLog(
        'compact(${automatic ? 'auto' : 'manual'}): $beforeTokens -> $afterTokens tok (-$savedPct%)',
      );
      _archiveConversation();
      return true;
    } finally {
      _isCompacting = false;
      _notify();
    }
  }

  int _webContextCharBudget({
    required bool deepResearch,
    bool compactVoice = false,
  }) {
    if (compactVoice && !deepResearch) {
      // Live voice calls need ultra-fast prefill: top 4-5 crisp snippets (~380-450 tokens)
      // instead of 8 long scraped articles (~2,300 tokens).
      return 1600;
    }
    final availableTokens =
        (effectiveContextSize - estimatedUsedContextTokens - 512).clamp(
          1024,
          effectiveContextSize,
        );
    final raw = (availableTokens * 2.4).round();
    // On embedded mobile silicon, Harness V2 already extracts query-focused
    // passages (stripping boilerplate), so keeping prompts concise (~1.5K quick /
    // ~2.7K deep) cuts prefill latency & phone heat by ~2.5x while improving focus.
    final cap = _settings.useEmbedded
        ? (deepResearch ? 9600 : 5400)
        : (deepResearch ? 16000 : 10000);
    return raw.clamp(3200, cap);
  }

  Future<List<String>> _planDeepResearchQueries(
    String searchQuery, {
    required ExposurePolicy current,
    required ChatSettings request,
    required http.Client activeReqClient,
    AppLanguage? searchLanguage,
  }) async {
    final activeLang = searchLanguage ?? _settings.language;
    final fallback = WebSearchService.deriveFallbackSubQueries(
      searchQuery,
      language: activeLang,
    );
    final canAskModel =
        current.allowed &&
        (!_settings.useEmbedded ||
            _connectionState == EngineConnectionState.connected);
    if (!canAskModel) return fallback;

    final planClient = http.Client();
    try {
      final planSettings = request.copyWith(
        systemPrompt: '',
        temperature: 0.2,
        think: false,
        effort: 'none',
      );
      final planPrompt =
          'Generate 3 complementary, tightly focused web search queries as a pure JSON '
          'string array ["query1", "query2", "query3"] strictly about the exact topic below. '
          'Preserve all proper nouns, product names, numbers, and dates; do NOT drift to '
          'unrelated subjects; stay in the user language (add concise English technical terms '
          'only if the topic is tech/science). Output ONLY the JSON array.\n\nTopic: $searchQuery';
      final planBody = buildChatRequest(
        settings: planSettings,
        text: planPrompt,
        stream: true,
        capabilities: _caps,
        disableThink: true,
        maxTokensOverride: 112,
      );
      final buf = StringBuffer();
      Future<void> collectPlan() async {
        await for (final ev in _client.streamCompletion(
          policy: current,
          apiKey: planSettings.apiKey,
          body: prepareInklingTextChat(planBody, _caps),
          requestClient: planClient,
        )) {
          if (_activeRequestClient != activeReqClient || _disposed) {
            return;
          }
          buf.write(ev.contentDelta);
        }
      }

      await collectPlan().timeout(const Duration(seconds: 15));
      if (_activeRequestClient != activeReqClient || _disposed) {
        return fallback;
      }
      return WebSearchService.parsePlannedSubQueries(
        buf.toString(),
        searchQuery,
        language: activeLang,
      );
    } catch (_) {
      return fallback;
    } finally {
      planClient.close();
    }
  }

  static final RegExp _visualWebRefRe = RegExp(
    r'\b('
    r'[eé]cran|screen|bug|erreur|error|exception|crash|stack\s*trace|log|logs|'
    r'code|ligne|message|fen[eê]tre|page|document|note|bloc|image|photo|'
    r'application|app|appli|logiciel|site|website|interface|'
    r'ce\s+que\s+tu\s+vois|ce\s+qu\s*on\s+voit|ce\s+qu\s*il\s+y\s+a|'
    r'que\s+j\s*ai\s+[aà]\s+l\s*[eé]cran|sur\s+mon\s+[eé]cran|[aà]\s+l\s*[eé]cran|'
    r'ce\s+bug|cette\s+erreur|ce\s+probl[eè]me|cet\s+objet|ce\s+produit|cette\s+chose|'
    r'what\s+i\s+have\s+on\s+(?:my\s+)?screen|on\s+(?:my\s+|the\s+)?screen|'
    r'this\s+(?:bug|error|issue|problem|code|crash|object|product|item|thing|page|doc)|'
    r'that\s+(?:bug|error|issue|problem|object|product|thing)|'
    r'shown\s+(?:here|on\s+screen)|visible\s+here'
    r')\b',
    caseSensitive: false,
  );

  /// Returns true when a web-search request paired with an image/screen capture
  /// references something visible on screen/camera so the VLM must extract the
  /// exact error code, bug, product, or entity before querying search engines.
  static bool needsVisualWebQueryExtraction(String promptText) {
    final trimmed = promptText.trim();
    if (trimmed.isEmpty) return true;
    if (WebSearchService.extractUrls(trimmed).isNotEmpty) return false;
    if (_visualWebRefRe.hasMatch(trimmed)) return true;
    final cleaned = WebSearchService.cleanSearchQuery(trimmed);
    final words = cleaned
        .split(RegExp(r'\s+'))
        .where((w) => w.length >= 3)
        .toList();
    return words.length <= 2;
  }

  /// Cleans the 1-line vision-extracted search query returned by the local VLM.
  static String sanitizeExtractedSearchQuery(String raw) {
    var s = stripControlTokens(raw)
        .replaceAll(RegExp(r'<think>[\s\S]*?</think>', caseSensitive: false), '')
        .replaceAll(RegExp(r'<think>[\s\S]*$', caseSensitive: false), '')
        .replaceAll(RegExp(r'[\r\n]+'), ' ')
        .trim()
        .replaceAll(RegExp(r'^(?:query|search|requ[eê]te)\s*[:=-]\s*', caseSensitive: false), '')
        .trim()
        .replaceAll(RegExp(r'^["`«“\x27]+|["`»”\x27]+$'), '')
        .replaceAll(RegExp(r'\s+'), ' ')
        .trim();
    if (s.length > 120) {
      final cut = s.substring(0, 120);
      final sp = cut.lastIndexOf(' ');
      s = (sp >= 60 ? cut.substring(0, sp) : cut).trim();
    }
    return s;
  }

  Future<String?> _extractVisualWebSearchQuery({
    required String userPrompt,
    required List<QuantaAttachment> attachments,
    required List<Map<String, dynamic>> wireHistory,
    required ExposurePolicy current,
    required ChatSettings request,
    required http.Client activeReqClient,
    required bool enforceResponseLanguage,
    AppLanguage? responseLanguageOverride,
    String? extraSystemPrompt,
  }) async {
    final canAskModel =
        current.allowed &&
        (!_settings.useEmbedded ||
            _connectionState == EngineConnectionState.connected);
    if (!canAskModel) return null;
    final imageAtts = attachments.where((a) => a.isImage).toList();
    if (imageAtts.isEmpty) return null;

    final extractClient = http.Client();
    try {
      // CRITICAL KV PREFIX PRESERVATION: reuse the EXACT same system prompt +
      // wireHistory prefix as the upcoming web-grounded turn so quanta_core hits
      // 100% of the active KV prefix cache on Pass 1 AND restores `q4_pre_media_ckpt_`
      // in ~2 ms on Pass 2 instead of wiping the entire session KV cache!
      final extractSettings = request.copyWith(
        temperature: 0.1,
        think: false,
        effort: 'none',
      );
      final extractPrompt =
          'Inspect the latest image and the user request below. Output ONLY one short, precise web '
          'search query (4 to 10 keywords: exact error code, bug message, library/app name, '
          'or object visible on screen) that will find the best fix or answer online. '
          'Output ONLY the raw search query, with no quotes, numbering, or explanation.\n\n'
          'User request: $userPrompt';
      final body = buildChatRequest(
        settings: extractSettings,
        text: extractPrompt,
        attachments: imageAtts,
        history: wireHistory,
        stream: true,
        capabilities: _caps,
        disableThink: true,
        maxTokensOverride: 28,
        enforceResponseLanguage: enforceResponseLanguage,
        responseLanguageOverride: responseLanguageOverride,
        extraSystemPrompt: extraSystemPrompt,
      );
      final buf = StringBuffer();
      Future<void> collect() async {
        await for (final ev in _client.streamCompletion(
          policy: current,
          apiKey: extractSettings.apiKey,
          body: prepareInklingTextChat(body, _caps),
          requestClient: extractClient,
        )) {
          if (_activeRequestClient != activeReqClient || _disposed) return;
          buf.write(ev.contentDelta);
        }
      }

      await collect().timeout(const Duration(seconds: 14));
      if (_activeRequestClient != activeReqClient || _disposed) return null;
      final cleaned = sanitizeExtractedSearchQuery(buf.toString());
      return cleaned.length >= 4 ? cleaned : null;
    } catch (_) {
      return null;
    } finally {
      extractClient.close();
    }
  }

  Future<List<WebSearchResult>> _executeWebResearch({
    required String searchQuery,
    required bool deepResearch,
    required ExposurePolicy current,
    required ChatSettings request,
    required http.Client reqClient,
    AppLanguage? searchLanguage,
    bool compactVoice = false,
  }) async {
    final activeLang = searchLanguage ?? _settings.language;
    final searxUrl = _settings.searxngUrl.trim();
    if (!deepResearch) {
      // Reuse speculative live-voice prefetched web search (~0 ms wait!) when fresh & overlapping.
      final nowMs = DateTime.now().millisecondsSinceEpoch;
      if ((nowMs - _livePrefetchAtMs) < 18000 &&
          _queriesOverlap(_livePrefetchQuery, searchQuery)) {
        List<WebSearchResult>? cached = _livePrefetchResults;
        if (cached == null && _livePrefetchInFlight != null) {
          _webSearchStatus = _t(
            'Web search · finishing live lookup…',
            'Recherche web · finalisation en direct…',
          );
          _notify();
          try {
            cached = await _livePrefetchInFlight;
          } catch (_) {
            cached = null;
          }
        }
        if (cached != null && cached.isNotEmpty) {
          _livePrefetchResults = null;
          _livePrefetchQuery = '';
          _webSearchStatus = _t(
            'Live web · ${cached.length} sources',
            'Web en direct · ${cached.length} sources',
          );
          _notify();
          return cached;
        }
      }
      // Preserve legacy test subclass override behavior when running plain quick
      // search without SearXNG; real WebSearchService executes federated 8-source
      // search + Deep Reader automatically.
      final quickLimit = compactVoice ? 5 : WebSearchService.defaultQuickLimit;
      if (_webSearch.runtimeType != WebSearchService && searxUrl.isEmpty) {
        _webSearchStatus = _t(
          'Web search · searching…',
          'Recherche web · en cours…',
        );
        _notify();
        final quick = await _webSearch.search(
          searchQuery,
          language: activeLang,
          limit: quickLimit,
        );
        if (quick.isNotEmpty) {
          _webSearchStatus = _t(
            'Web search · ${quick.length} sources',
            'Recherche web · ${quick.length} sources',
          );
          _notify();
        }
        return quick;
      }

      final shortLabel = searchQuery.length > 42
          ? '${searchQuery.substring(0, 41)}…'
          : searchQuery;
      _webSearchStatus = compactVoice
          ? _t('Web · $shortLabel', 'Web · $shortLabel')
          : _t('Web search · searching…', 'Recherche web · en cours…');
      _notify();
      final quick = await _webSearch.searchFederated(
        searchQuery,
        language: activeLang,
        limit: quickLimit,
        deepResearch: false,
        searxngUrl: searxUrl,
        fetchFullPages: !compactVoice,
        onProgress: (status) {
          if (_activeRequestClient == reqClient && !_disposed) {
            _webSearchStatus = status;
            _notify();
          }
        },
      );
      if (_activeRequestClient == reqClient && !_disposed && quick.isNotEmpty) {
        _webSearchStatus = _t(
          'Web search · ${quick.length} sources',
          'Recherche web · ${quick.length} sources',
        );
        _notify();
      }
      return quick;
    }

    // Multi-round Agentic Deep Research loop:
    // (a) Plan 2–3 complementary search sub-queries
    _webSearchStatus = _t(
      'Deep Research · planning queries…',
      'Deep Research · planification…',
    );
    _notify();
    final cleanQuery = WebSearchService.cleanSearchQuery(searchQuery);
    final effectiveQuery = cleanQuery.isNotEmpty ? cleanQuery : searchQuery;
    final subQueries = await _planDeepResearchQueries(
      effectiveQuery,
      current: current,
      request: request,
      activeReqClient: reqClient,
      searchLanguage: activeLang,
    );
    if (_activeRequestClient != reqClient || _disposed) return const [];

    // (b) Parallel federated search across all sub-queries
    _webSearchStatus = _t(
      'Deep Research · ${subQueries.length} queries…',
      'Deep Research · ${subQueries.length} requêtes…',
    );
    _notify();
    final round1Buckets = await Future.wait(
      subQueries.map(
        (q) => _webSearch.searchFederated(
          q,
          language: activeLang,
          limit: 10,
          deepResearch: true,
          searxngUrl: searxUrl,
          fetchFullPages: false,
        ),
      ),
    );
    if (_activeRequestClient != reqClient || _disposed) return const [];

    var merged = WebSearchService.mergeAndDeduplicate(
      round1Buckets,
      limit: WebSearchService.maxDeepLimit,
      relevanceQuery: effectiveQuery,
    );

    // (c) Optional 2nd targeted follow-up query if sources < 8
    if (merged.length < 8) {
      final followUp = WebSearchService.buildFollowUpQuery(
        effectiveQuery,
        merged,
        language: activeLang,
      );
      if (followUp.isNotEmpty &&
          !subQueries.any((q) => q.toLowerCase() == followUp.toLowerCase())) {
        _webSearchStatus = _t(
          'Deep Research · ${merged.length} sources · follow-up search…',
          'Deep Research · ${merged.length} sources · approfondissement…',
        );
        _notify();
        final round2 = await _webSearch.searchFederated(
          followUp,
          language: activeLang,
          limit: 10,
          deepResearch: true,
          searxngUrl: searxUrl,
          fetchFullPages: false,
        );
        if (_activeRequestClient != reqClient || _disposed) return const [];
        merged = WebSearchService.mergeAndDeduplicate(
          [merged, round2],
          limit: WebSearchService.maxDeepLimit,
          relevanceQuery: effectiveQuery,
        );
      }
    }

    if (merged.isEmpty) return const [];

    // (d) Query-focused Full-Page Readability Extraction ("Deep Reader") on top 5 sources
    _webSearchStatus = _t(
      'Deep Research · ${merged.length} sources · reading pages…',
      'Deep Research · ${merged.length} sources · lecture pages…',
    );
    _notify();
    final enriched = await _webSearch.enrichWithFullPageRead(
      merged,
      maxPages: WebSearchService.deepFullPageCount,
      maxCharsPerPage: WebSearchService.deepReadMaxChars,
      query: effectiveQuery,
    );
    if (_activeRequestClient == reqClient && !_disposed) {
      _webSearchStatus = _t(
        'Deep Research · ${enriched.length} sources',
        'Deep Research · ${enriched.length} sources',
      );
      _notify();
    }
    return enriched;
  }

  Future<bool> sendMessage(
    String promptText, {
    bool disableThink = false,
    int? maxTokensOverride,
    AppLanguage? responseLanguageOverride,
    String? extraSystemPrompt,
    bool? enforceResponseLanguageOverride,
    bool? webSearchOverride,
    bool allowDeepResearch = true,
    bool compactVoiceWeb = false,
    double? repeatPenaltyOverride,
  }) async {
    final current = policy;
    if (!canSend || _isGenerating) return false;
    _duplexSessionActive = false;
    final request = requestSettings;

    final sentAttachments = List<QuantaAttachment>.from(_attachments);
    final editIdx = _editingMessageIndex;
    final hasValidEdit =
        editIdx != null && editIdx >= 0 && editIdx < _messages.length;
    final effectiveHistoryForValidation = hasValidEdit
        ? _rebuildHistoryFromMessages(_messages.sublist(0, editIdx))
        : _history;
    try {
      if (!effectiveVisionActive &&
          sentAttachments.any((file) => file.isImage)) {
        throw FormatException(
          visionStatus == VisionAvailability.availableOff
              ? _t(
                  'Vision is turned off. Tap the Vision icon to enable it.',
                  'La vision est désactivée. Appuyez sur l’icône Vision pour l’activer.',
                )
              : _t(
                  'This model has no Vision module loaded yet. Install its Vision companion or switch to MiniCPM-o 5.5 / Qwen4-35B (with Vision mmproj) to analyze images.',
                  'Ce modèle n’a pas encore de module Vision chargé. Installez son compagnon Vision ou passez sur MiniCPM-o 5.5 / Qwen4-35B (avec mmproj Vision) pour analyser des images.',
                ),
        );
      }
      // Validate user message + attachments upfront before starting streaming.
      final validationHistory = effectiveVisionActive
          ? effectiveHistoryForValidation
          : sanitizeHistoryForNewTurn(
              effectiveHistoryForValidation,
              hasNewImage: false,
              stripHistoricalImages: true,
            );
      buildChatRequest(
        settings: request,
        text: promptText,
        attachments: sentAttachments,
        history: validationHistory,
        stream: true,
        capabilities: _caps,
        disableThink: disableThink,
        maxTokensOverride: maxTokensOverride,
        responseLanguageOverride: responseLanguageOverride,
        extraSystemPrompt: extraSystemPrompt,
      );
    } on FormatException catch (err) {
      _messages.add(
        ChatMessage(
          id: 'err-${++_idCounter}',
          role: ChatRole.assistant,
          text: err.message,
          isError: true,
        ),
      );
      _notify();
      return false;
    }

    // Commit non-destructive edit atomically right before appending the new turn,
    // so `_messages` never becomes empty (never bounces back to the welcome screen!).
    if (hasValidEdit) {
      _editingMessageIndex = null;
      _preEditAttachments = null;
      _messages.removeRange(editIdx, _messages.length);
      _history
        ..clear()
        ..addAll(effectiveHistoryForValidation);
    } else if (_editingMessageIndex != null) {
      _editingMessageIndex = null;
      _preEditAttachments = null;
    }

    // Conversation Auto-Compaction: automatically compact older turns before
    // sending a new turn when context fill >= 80% and >= 6 messages (3+ turns).
    if (_settings.autoCompact &&
        contextUsageRatio >= autoCompactThreshold &&
        _messages.where((m) => !m.isError).length >= minMessagesForCompaction) {
      await compactConversation(automatic: true);
      if (_disposed) return false;
    }

    _undoMessages = null;
    _undoHistory = null;
    _undoAttachments = null;
    _undoChatId = null;

    final priorUserPrompts = _messages
        .where((m) => m.role == ChatRole.user && m.text.trim().isNotEmpty)
        .map((m) => m.text)
        .toList(growable: false);
    final userMsgId = 'u-${++_idCounter}';
    _messages.add(
      ChatMessage(
        id: userMsgId,
        role: ChatRole.user,
        text: promptText,
        attachments: sentAttachments,
      ),
    );
    _attachments.clear();

    _archiveConversation();
    final assistantId = 'a-${++_idCounter}';
    _messages.add(
      ChatMessage(
        id: assistantId,
        role: ChatRole.assistant,
        text: '',
        isStreaming: true,
      ),
    );
    final hasPriorHistory = _history.isNotEmpty;
    final deepResearchActive = allowDeepResearch &&
        _settings.deepResearch &&
        webSearchOverride != false;
    final explicitWebOn = webSearchOverride == true;
    final webAllowed = webSearchOverride ?? (_settings.webSearch || deepResearchActive);
    final doWebSearch =
        webAllowed &&
        promptText.trim().isNotEmpty &&
        (explicitWebOn ||
            !WebSearchService.shouldSkipSearchForFollowUp(
              promptText,
              hasHistory: hasPriorHistory,
            ));

    final sw = Stopwatch();
    final cacheChat = _settings.useEmbedded ? _chatId : null;
    final activeModelBasename = _activeModelBasenameForReport().toLowerCase();
    final activeIsNativeTarkh =
        activeModelBasename.endsWith('.tarkh') ||
        (_localModel?.name.toLowerCase().endsWith('.tarkh') == true);
    // Native .tarkh models already persist exact prefix .kvcache automatically inside quanta_core
    // via --kv-cache-dir; skip redundant /slots/0?action=save dumps that lock infer_mu_ between turns.
    final useDiskCache =
        _settings.persistContext && cacheChat != null && !activeIsNativeTarkh;

    var webSources = const <WebSearchResult>[];
    var effectivePrompt = promptText;
    final rawContentBuf = StringBuffer();
    final rawReasoningBuf = StringBuffer();
    double? lastTps;
    int? lastTokens;
    double? firstTokenSeconds;
    double? firstTextSeconds;
    double? prefillMilliseconds;
    double? lastPrefillTps;
    double? lastDecodeMilliseconds;
    int? cachedPromptTokens;
    int? totalPromptTokens;
    double? lastSpecAccPct;
    double? lastSpecMeanLen;
    String? finishReason;
    final turnStartMem = _memory;

    final reqClient = http.Client();
    try {
      _activeRequestClient = reqClient;
      _prefillProgress = null;
      _isGenerating = true;
      _isSearchingWeb = doWebSearch;
      _webSearchStatus = doWebSearch
          ? (deepResearchActive
                ? _t(
                    'Deep Research · starting…',
                    'Deep Research · démarrage…',
                  )
                : _t('Web search · searching…', 'Recherche web · en cours…'))
          : null;
      _notify();
      if (_nativeAvailable) {
        unawaited(_native.keepAwake(true).catchError((Object _) {}));
      }

      // Keep position-0 UI language lock strictly invariant across the whole chat:
      // photo-started chats keep `enforceResponseLanguage = false` across prewarm,
      // captioned or captionless photos, follow-ups, and Continue so KV stays 100% warm.
      final hasImageAttachments = sentAttachments.any((a) => a.isImage);
      final enforceUiLang =
          enforceResponseLanguageOverride ??
          (doWebSearch ||
              !_conversationUsesImageLanguageMode(
                currentHasImage: hasImageAttachments,
              ));
      final wireHistory = sanitizeHistoryForNewTurn(
        _history,
        hasNewImage: hasImageAttachments,
        stripHistoricalImages: !effectiveVisionActive,
      );

      if (doWebSearch) {
        var searchQuery = WebSearchService.buildContextualQuery(
          promptText,
          priorUserPrompts: priorUserPrompts,
        );
        if (hasImageAttachments &&
            needsVisualWebQueryExtraction(promptText)) {
          _webSearchStatus = _t(
            'Reading screen for web search…',
            'Lecture de l’écran pour la recherche…',
          );
          _notify();
          final visualQuery = await _extractVisualWebSearchQuery(
            userPrompt: promptText,
            attachments: sentAttachments,
            wireHistory: wireHistory,
            current: current,
            request: request,
            activeReqClient: reqClient,
            enforceResponseLanguage: enforceUiLang,
            responseLanguageOverride: responseLanguageOverride,
            extraSystemPrompt: extraSystemPrompt,
          );
          if (_activeRequestClient != reqClient || _disposed) return true;
          if (visualQuery != null && visualQuery.isNotEmpty) {
            searchQuery = visualQuery;
          }
        }
        final useCompactVoice = compactVoiceWeb ||
            (!deepResearchActive &&
                maxTokensOverride != null &&
                maxTokensOverride <= 384 &&
                extraSystemPrompt != null);
        webSources = await _executeWebResearch(
          searchQuery: searchQuery,
          deepResearch: deepResearchActive,
          current: current,
          request: request,
          reqClient: reqClient,
          searchLanguage: responseLanguageOverride ?? _settings.language,
          compactVoice: useCompactVoice,
        );
        _isSearchingWeb = false;
        _webSearchStatus = null;
        if (_activeRequestClient != reqClient || _disposed) return true;
        if (webSources.isNotEmpty) {
          final visibleSources =
              useCompactVoice ? webSources.take(5).toList() : webSources;
          effectivePrompt = WebSearchService.formatSearchContext(
            userPrompt: promptText,
            results: visibleSources,
            language: responseLanguageOverride ?? _settings.language,
            hasHistory: hasPriorHistory,
            deepResearch: deepResearchActive,
            maxTotalChars: _webContextCharBudget(
              deepResearch: deepResearchActive,
              compactVoice: useCompactVoice,
            ),
          );
          final uIdx = _messages.indexWhere((m) => m.id == userMsgId);
          if (uIdx != -1) {
            _messages[uIdx] = _messages[uIdx].copyWith(
              contextText: effectivePrompt,
            );
          }
          final idx = _messages.length - 1;
          if (idx >= 0 && _messages[idx].id == assistantId) {
            _messages[idx] = _messages[idx].copyWith(webSources: visibleSources);
          }
        }
        _notify();
      }

      final body = buildChatRequest(
        settings: request,
        text: effectivePrompt,
        attachments: sentAttachments,
        history: wireHistory,
        stream: true,
        capabilities: _caps,
        disableThink: disableThink,
        maxTokensOverride: maxTokensOverride,
        enforceResponseLanguage: enforceUiLang,
        responseLanguageOverride: responseLanguageOverride,
        extraSystemPrompt: extraSystemPrompt,
        repeatPenaltyOverride: repeatPenaltyOverride,
      );
      if (_settings.useEmbedded) body['return_progress'] = true;

      // Preserve the exact user payload sent to the model (including web context
      // when active) so subsequent turns keep grounded facts AND hit the KV cache.
      final userMessagePayload = Map<String, dynamic>.from(
        (body['messages'] as List<dynamic>).last as Map<String, dynamic>,
      );
      _activeUserMessagePayload = userMessagePayload;
      sw.start();
      if (_settings.useEmbedded) {
        await _pendingSlotSave;
        if (_activeRequestClient != reqClient) return true;
      }
      if (useDiskCache && cacheChat != _residentChat) {
        await _native.restoreCache(cacheChat).catchError((Object _) => false);
        if (_activeRequestClient != reqClient) return true;
      }
      if (_settings.useEmbedded) _residentChat = cacheChat;
      var streamUiDirty = false;
      void flushStreamUi() {
        if (!streamUiDirty || _activeRequestClient != reqClient) return;
        streamUiDirty = false;
        final split = splitThinkTags(
          rawContentBuf.toString(),
          rawReasoningBuf.toString(),
        );
        if (firstTextSeconds == null && split.content.trim().isNotEmpty) {
          firstTextSeconds =
              sw.elapsedMicroseconds / Duration.microsecondsPerSecond;
        }
        final idx = _messages.length - 1;
        if (idx >= 0 && _messages[idx].id == assistantId) {
          _messages[idx] = _messages[idx].copyWith(
            text: split.content,
            reasoning: split.reasoning,
          );
          _notify();
        }
      }

      var emittedFirstTokenUi = false;
      var loopCharsSinceCheck = 0;
      var loopGuardTriggered = false;
      await for (final event in _client.streamCompletion(
        policy: current,
        apiKey: request.apiKey,
        body: prepareInklingTextChat(body, _caps),
        requestClient: reqClient,
      )) {
        if (_activeRequestClient != reqClient) break;
        if (event.contentDelta.isNotEmpty || event.reasoningDelta.isNotEmpty) {
          firstTokenSeconds ??=
              sw.elapsedMicroseconds / Duration.microsecondsPerSecond;
        }
        if (event.contentDelta.isNotEmpty) {
          rawContentBuf.write(event.contentDelta);
          loopCharsSinceCheck += event.contentDelta.length;
        }
        if (event.reasoningDelta.isNotEmpty) {
          rawReasoningBuf.write(event.reasoningDelta);
          loopCharsSinceCheck += event.reasoningDelta.length;
        }
        if (event.tokensPerSecond != null) lastTps = event.tokensPerSecond;
        if (event.tokens != null) lastTokens = event.tokens;
        if (event.prefillMilliseconds != null) {
          prefillMilliseconds = event.prefillMilliseconds;
        }
        if (event.prefillTokensPerSecond != null) {
          lastPrefillTps = event.prefillTokensPerSecond;
        }
        if (event.decodeMilliseconds != null) {
          lastDecodeMilliseconds = event.decodeMilliseconds;
        }
        if (event.cachedPromptTokens != null) {
          cachedPromptTokens = event.cachedPromptTokens;
        }
        if (event.promptTokens != null) {
          totalPromptTokens = event.promptTokens;
        }
        if (event.specAccPct != null) {
          lastSpecAccPct = event.specAccPct;
        }
        if (event.specMeanLen != null) {
          lastSpecMeanLen = event.specMeanLen;
        }
        if (event.finishReason != null && event.finishReason!.isNotEmpty) {
          finishReason = event.finishReason;
        }
        if (event.prefillProgress case final progress?) {
          _prefillProgress = progress;
          _notify();
        }
        if (event.contentDelta.isEmpty && event.reasoningDelta.isEmpty) {
          continue;
        }
        // Layer-1 real-time anti-loop protection: break degenerate repetition
        // cycles immediately and trim the repeated tail cleanly.
        if (loopCharsSinceCheck >= 24) {
          loopCharsSinceCheck = 0;
          final splitNow = splitThinkTags(
            rawContentBuf.toString(),
            rawReasoningBuf.toString(),
          );
          final contentCheck = LoopGuard.inspectGeneration(splitNow.content);
          final reasonCheck = contentCheck.loopDetected
              ? null
              : LoopGuard.inspectGeneration(splitNow.reasoning);
          if (contentCheck.loopDetected) {
            loopGuardTriggered = true;
            finishReason = 'loop_guard';
            rawContentBuf
              ..clear()
              ..write(contentCheck.trimmedText);
            rawReasoningBuf
              ..clear()
              ..write(splitNow.reasoning);
            _recordDiagnosticLog('loopGuard: stopped content (${contentCheck.reason})');
            reqClient.close();
            streamUiDirty = true;
            break;
          } else if (reasonCheck != null && reasonCheck.loopDetected) {
            loopGuardTriggered = true;
            finishReason = 'loop_guard';
            rawReasoningBuf
              ..clear()
              ..write(reasonCheck.trimmedText);
            _recordDiagnosticLog('loopGuard: stopped reasoning (${reasonCheck.reason})');
            reqClient.close();
            streamUiDirty = true;
            break;
          }
        }
        streamUiDirty = true;
        if (!emittedFirstTokenUi) {
          emittedFirstTokenUi = true;
          flushStreamUi();
        } else {
          _scheduleStreamUiFlush(flushStreamUi);
        }
      }
      _cancelStreamUiFlush();
      flushStreamUi();

      sw.stop();
      if (_activeRequestClient == reqClient) {
        var split = splitThinkTags(
          rawContentBuf.toString(),
          rawReasoningBuf.toString(),
        );
        if (!loopGuardTriggered) {
          final finalCheck = LoopGuard.inspectGeneration(split.content);
          if (finalCheck.loopDetected) {
            finishReason = 'loop_guard';
            _recordDiagnosticLog('loopGuard: trimmed tail (${finalCheck.reason})');
            split = (content: finalCheck.trimmedText, reasoning: split.reasoning);
          }
        }
        final finalText = split.content;
        final elapsed = sw.elapsedMilliseconds / 1000.0;
        _recordLiveTurnTelemetry(
          elapsedSeconds: elapsed,
          decodeTps: lastTps,
          decodeTokens: lastTokens,
          firstTokenSeconds: firstTokenSeconds,
          prefillMilliseconds: prefillMilliseconds,
          prefillTps: lastPrefillTps,
          decodeMilliseconds: lastDecodeMilliseconds,
          cachedPromptTokens: cachedPromptTokens,
          totalPromptTokens: totalPromptTokens,
          specAccPct: lastSpecAccPct,
          specMeanLen: lastSpecMeanLen,
          startMem: turnStartMem,
        );
        final stats = _formatStats(
          elapsed,
          lastTps,
          lastTokens,
          firstTokenSeconds,
          firstTextSeconds,
          prefillMilliseconds,
          cachedPromptTokens,
        );

        final idx = _messages.indexWhere((m) => m.id == assistantId);
        if (idx != -1) {
          _messages[idx] = _messages[idx].copyWith(
            text: finalText.isNotEmpty || split.reasoning.isNotEmpty
                ? finalText
                : _t(
                    'The engine returned an empty response.',
                    'Le moteur a renvoyé une réponse vide.',
                  ),
            reasoning: split.reasoning,
            isStreaming: false,
            inContext: finalText.isNotEmpty,
            stats: stats,
            cachedTokens: cachedPromptTokens,
            promptTokens: totalPromptTokens,
            completionTokens: lastTokens,
            finishReason: finishReason,
          );
        }
        if (finalText.isNotEmpty) {
          _truncatedTurnUserPayload = null;
          _truncatedTurnAssistantId = null;
          // Retain up to 4 recent live camera frames in `_history` WITH their `image_url`
          // so multi-turn visual follow-ups & user corrections ("No, it's a graphic card")
          // keep 100% visual memory AND 100% append-only KV prefix cache reuse!
          // Only strip images from older live frames beyond the 4-frame sliding window.
          _history.add(userMessagePayload);
          _trimExcessLiveImagesInHistory(maxRetainedImages: 8);
          _history.add({'role': 'assistant', 'content': finalText});
          if (deepResearchActive && doWebSearch) {
            final cleanPreview = finalText
                .replaceAll(RegExp(r'```[\s\S]*?```'), ' ')
                .replaceAll(RegExp(r'[#*_`>\[\]]+'), ' ')
                .replaceAll(RegExp(r'\s+'), ' ')
                .trim();
            final preview = cleanPreview.isEmpty
                ? promptText.trim()
                : (cleanPreview.length > 140
                      ? '${cleanPreview.substring(0, 140).trimRight()}…'
                      : cleanPreview);
            final srcNote = webSources.isNotEmpty
                ? ' (${webSources.length} sources)'
                : '';
            unawaited(
              _native
                  .showResearchReadyNotification(
                    title:
                        '${_t('Deep Research ready', 'Deep Research terminée')}$srcNote',
                    body: preview,
                  )
                  .catchError((Object _) => false),
            );
          }
          if (useDiskCache && _settings.persistContext) {
            _pendingSlotSave = _native
                .saveCache(cacheChat)
                .catchError((Object _) {});
            unawaited(_pendingSlotSave.then((_) => refreshMemory()));
          }
        } else if (split.reasoning.isNotEmpty && finishReason == 'length') {
          // Preserve the exact user turn payload when truncated inside <think>
          // so Continue can close `</think>` in-place with full KV reuse instead
          // of dropping the entire reasoning draft and restarting from scratch.
          _truncatedTurnUserPayload = userMessagePayload;
          _truncatedTurnAssistantId = assistantId;
        }
        if (_connectionState != EngineConnectionState.connected) {
          _connectionState = EngineConnectionState.connected;
        }
      }
    } catch (err) {
      if (_activeRequestClient == reqClient) {
        final idx = _messages.indexWhere((m) => m.id == assistantId);
        if (idx != -1) {
          _messages[idx] = _messages[idx].copyWith(
            text: _message(err),
            isStreaming: false,
            isError: true,
          );
        }
      }
    } finally {
      reqClient.close();
      if (_activeRequestClient == reqClient) {
        _activeRequestClient = null;
        _activeUserMessagePayload = null;
        _prefillProgress = null;
        _isSearchingWeb = false;
        _webSearchStatus = null;
        _isGenerating = false;
        _syncKeepAwake();
        _archiveConversation();
        _notify();
        if (_settings.useEmbedded) unawaited(refreshModel());
      }
    }
    return true;
  }

  bool get canContinueLast =>
      canSend &&
      !_isGenerating &&
      _messages.isNotEmpty &&
      _messages.last.role == ChatRole.assistant &&
      _messages.last.isTruncated &&
      !_messages.last.isError;

  static String _joinContinuation(String prefix, String suffix) {
    if (suffix.isEmpty) return prefix;
    if (prefix.isEmpty) return suffix;
    if (prefix.endsWith(' ') ||
        prefix.endsWith('\n') ||
        suffix.startsWith(' ') ||
        suffix.startsWith('\n') ||
        RegExp(r'^[.,;:!?\)\]\}]').hasMatch(suffix)) {
      return '$prefix$suffix';
    }
    return '$prefix $suffix';
  }

  /// Seamlessly continues a truncated assistant response (`finish_reason == "length"`)
  /// without injecting a fake user prompt and without mutating `_settings.think`.
  Future<bool> continueLastResponse() async {
    final current = policy;
    if (!canContinueLast) return false;

    final lastIdx = _messages.length - 1;
    final existing = _messages[lastIdx];
    final existingText = existing.text;
    final existingReasoning = existing.reasoning;
    final existingCompTokens = existing.completionTokens ?? 0;

    final request = requestSettings;
    final endpointHost = request.endpoint.trim().isEmpty
        ? request.host
        : (Uri.tryParse(request.endpoint.trim())?.host ?? '');
    final supportsInPlaceContinue =
        request.useEmbedded ||
        isLoopbackHost(endpointHost) ||
        _caps != null ||
        request.reasoningProtocol == ReasoningProtocol.llamaCpp;
    final truncatedInThink =
        existingText.trim().isEmpty && existingReasoning.trim().isNotEmpty;
    final boostedMax = truncatedInThink
        ? math.min(math.max(request.maxTokens * 2, 4096), 16384)
        : null;

    // Hosted OpenAI-compatible APIs reject `continue_final_message`; fall back
    // to a clean no-think retry there. On local/embedded Tarkh & llama.cpp,
    // continue IN-PLACE by closing `<think>{existingReasoning}\n</think>\n\n`
    // so 100% of the thinking draft and KV cache are preserved!
    if (truncatedInThink &&
        !supportsInPlaceContinue &&
        _messages.length >= 2 &&
        _messages[lastIdx - 1].role == ChatRole.user) {
      return regenerateLast(
        disableThink: true,
        maxTokensOverride: boostedMax,
      );
    }

    // Ensure `continuationHistory` ends with the exact user turn (when truncated
    // inside <think> before `_history` recorded the turn) + assistant partial
    // prefix (including `reasoning_content` for 100% KV prefix cache reuse).
    final continuationHistory = [
      for (final h in _history) Map<String, dynamic>.from(h),
    ];
    Map<String, dynamic>? pendingTruncatedUserPayload;
    if (truncatedInThink &&
        (continuationHistory.isEmpty ||
            continuationHistory.last['role'] != 'user')) {
      final savedPayload = _truncatedTurnAssistantId == existing.id
          ? _truncatedTurnUserPayload
          : null;
      if (savedPayload != null) {
        pendingTruncatedUserPayload = Map<String, dynamic>.from(savedPayload);
      } else if (_messages.length >= 2 &&
          _messages[lastIdx - 1].role == ChatRole.user) {
        pendingTruncatedUserPayload = {
          'role': 'user',
          'content': _messages[lastIdx - 1].text,
        };
      }
      if (pendingTruncatedUserPayload != null) {
        continuationHistory.add(pendingTruncatedUserPayload);
      }
    }
    final assistantContinuationTurn = <String, dynamic>{
      'role': 'assistant',
      'content': existingText,
      if (existingReasoning.trim().isNotEmpty)
        'reasoning_content': existingReasoning,
    };
    if (continuationHistory.isEmpty ||
        continuationHistory.last['role'] != 'assistant') {
      continuationHistory.add(assistantContinuationTurn);
    } else {
      continuationHistory[continuationHistory.length - 1] =
          assistantContinuationTurn;
    }

    final lastUserHasImage =
        _messages.length >= 2 &&
        _messages[lastIdx - 1].role == ChatRole.user &&
        _messages[lastIdx - 1].attachments.any((a) => a.isImage);
    final enforceUiLang = !_conversationUsesImageLanguageMode(
      currentHasImage: lastUserHasImage,
    );
    final safeContinuationHistory = effectiveVisionActive
        ? continuationHistory
        : sanitizeHistoryForNewTurn(
            continuationHistory,
            hasNewImage: false,
            stripHistoricalImages: true,
          );
    final body = buildChatRequest(
      settings: request,
      text: '',
      history: safeContinuationHistory,
      stream: true,
      capabilities: _caps,
      disableThink: true,
      continueFinalMessage: true,
      maxTokensOverride: boostedMax,
      enforceResponseLanguage: enforceUiLang,
    );
    if (_settings.useEmbedded) body['return_progress'] = true;

    _clearError(UiErrorKind.generation);
    _messages[lastIdx] = existing.copyWith(
      isStreaming: true,
      finishReason: null,
    );
    _prefillProgress = null;
    _isGenerating = true;
    _activeUserMessagePayload = null;
    _notify();
    if (_nativeAvailable) {
      unawaited(_native.keepAwake(true).catchError((Object _) {}));
    }

    final reqClient = http.Client();
    _activeRequestClient = reqClient;
    final sw = Stopwatch()..start();
    final cacheChat = _settings.useEmbedded ? _chatId : null;
    final useDiskCache = _settings.persistContext && cacheChat != null;

    final rawContentBuf = StringBuffer();
    final rawReasoningBuf = StringBuffer();
    double? lastTps;
    int? lastTokens;
    double? firstTokenSeconds;
    double? firstTextSeconds;
    double? prefillMilliseconds;
    double? lastPrefillTps;
    double? lastDecodeMilliseconds;
    int? cachedPromptTokens;
    int? totalPromptTokens;
    double? lastSpecAccPct;
    double? lastSpecMeanLen;
    String? finishReason;
    final turnStartMem = _memory;

    try {
      if (_settings.useEmbedded) {
        await _pendingSlotSave;
        if (_activeRequestClient != reqClient) return true;
      }
      if (useDiskCache && cacheChat != _residentChat) {
        await _native.restoreCache(cacheChat).catchError((Object _) => false);
        if (_activeRequestClient != reqClient) return true;
      }
      if (_settings.useEmbedded) _residentChat = cacheChat;

      var contStreamDirty = false;
      void flushContUi() {
        if (!contStreamDirty || _activeRequestClient != reqClient) return;
        contStreamDirty = false;
        final split = splitThinkTags(
          rawContentBuf.toString(),
          rawReasoningBuf.toString(),
        );
        if (firstTextSeconds == null && split.content.trim().isNotEmpty) {
          firstTextSeconds =
              sw.elapsedMicroseconds / Duration.microsecondsPerSecond;
        }
        final idx = _messages.indexWhere((m) => m.id == existing.id);
        if (idx != -1) {
          _messages[idx] = _messages[idx].copyWith(
            text: _joinContinuation(existingText, split.content),
            reasoning: split.reasoning.isEmpty
                ? existingReasoning
                : (existingReasoning.isEmpty
                      ? split.reasoning
                      : '$existingReasoning\n${split.reasoning}'),
          );
          _notify();
        }
      }

      var emittedFirstContUi = false;
      await for (final event in _client.streamCompletion(
        policy: current,
        apiKey: request.apiKey,
        body: prepareInklingTextChat(body, _caps),
        requestClient: reqClient,
      )) {
        if (_activeRequestClient != reqClient) break;
        if (event.contentDelta.isNotEmpty || event.reasoningDelta.isNotEmpty) {
          firstTokenSeconds ??=
              sw.elapsedMicroseconds / Duration.microsecondsPerSecond;
        }
        if (event.contentDelta.isNotEmpty) {
          rawContentBuf.write(event.contentDelta);
        }
        if (event.reasoningDelta.isNotEmpty) {
          rawReasoningBuf.write(event.reasoningDelta);
        }
        if (event.tokensPerSecond != null) lastTps = event.tokensPerSecond;
        if (event.tokens != null) lastTokens = event.tokens;
        if (event.prefillMilliseconds != null) {
          prefillMilliseconds = event.prefillMilliseconds;
        }
        if (event.prefillTokensPerSecond != null) {
          lastPrefillTps = event.prefillTokensPerSecond;
        }
        if (event.decodeMilliseconds != null) {
          lastDecodeMilliseconds = event.decodeMilliseconds;
        }
        if (event.cachedPromptTokens != null) {
          cachedPromptTokens = event.cachedPromptTokens;
        }
        if (event.promptTokens != null) {
          totalPromptTokens = event.promptTokens;
        }
        if (event.specAccPct != null) {
          lastSpecAccPct = event.specAccPct;
        }
        if (event.specMeanLen != null) {
          lastSpecMeanLen = event.specMeanLen;
        }
        if (event.finishReason != null && event.finishReason!.isNotEmpty) {
          finishReason = event.finishReason;
        }
        if (event.prefillProgress case final progress?) {
          _prefillProgress = progress;
          _notify();
        }
        if (event.contentDelta.isEmpty && event.reasoningDelta.isEmpty) {
          continue;
        }
        contStreamDirty = true;
        if (!emittedFirstContUi) {
          emittedFirstContUi = true;
          flushContUi();
        } else {
          _scheduleStreamUiFlush(flushContUi);
        }
      }
      _cancelStreamUiFlush();
      flushContUi();

      sw.stop();
      if (_activeRequestClient == reqClient) {
        final split = splitThinkTags(
          rawContentBuf.toString(),
          rawReasoningBuf.toString(),
        );
        final combinedText = _joinContinuation(existingText, split.content);
        final combinedReasoning = split.reasoning.isEmpty
            ? existingReasoning
            : (existingReasoning.isEmpty
                  ? split.reasoning
                  : '$existingReasoning\n${split.reasoning}');
        final elapsed = sw.elapsedMilliseconds / 1000.0;
        _recordLiveTurnTelemetry(
          elapsedSeconds: elapsed,
          decodeTps: lastTps,
          decodeTokens: lastTokens,
          firstTokenSeconds: firstTokenSeconds,
          prefillMilliseconds: prefillMilliseconds,
          prefillTps: lastPrefillTps,
          decodeMilliseconds: lastDecodeMilliseconds,
          cachedPromptTokens: cachedPromptTokens,
          totalPromptTokens: totalPromptTokens,
          specAccPct: lastSpecAccPct,
          specMeanLen: lastSpecMeanLen,
          startMem: turnStartMem,
        );
        final stats = _formatStats(
          elapsed,
          lastTps,
          lastTokens,
          firstTokenSeconds,
          firstTextSeconds,
          prefillMilliseconds,
          cachedPromptTokens,
        );
        final idx = _messages.indexWhere((m) => m.id == existing.id);
        if (idx != -1) {
          _messages[idx] = _messages[idx].copyWith(
            text: combinedText,
            reasoning: combinedReasoning,
            isStreaming: false,
            inContext: combinedText.isNotEmpty,
            stats: stats,
            cachedTokens: cachedPromptTokens ?? existing.cachedTokens,
            promptTokens: totalPromptTokens ?? existing.promptTokens,
            completionTokens: existingCompTokens + (lastTokens ?? 0),
            finishReason: finishReason,
          );
        }
        if (combinedText.isNotEmpty) {
          _truncatedTurnUserPayload = null;
          _truncatedTurnAssistantId = null;
          if (pendingTruncatedUserPayload != null) {
            _history.add(pendingTruncatedUserPayload);
          }
          if (_history.isNotEmpty && _history.last['role'] == 'assistant') {
            _history[_history.length - 1] = {
              'role': 'assistant',
              'content': combinedText,
            };
          } else {
            _history.add({'role': 'assistant', 'content': combinedText});
          }
          if (useDiskCache && _settings.persistContext) {
            _pendingSlotSave = _native
                .saveCache(cacheChat)
                .catchError((Object _) {});
            unawaited(_pendingSlotSave.then((_) => refreshMemory()));
          }
        }
      }
    } catch (err) {
      if (_activeRequestClient == reqClient) {
        final idx = _messages.indexWhere((m) => m.id == existing.id);
        if (idx != -1) {
          _messages[idx] = _messages[idx].copyWith(
            text: _messages[idx].text.isNotEmpty
                ? _messages[idx].text
                : existingText,
            isStreaming: false,
            finishReason: 'length',
          );
        }
        _setError(UiErrorKind.generation, _message(err));
      }
    } finally {
      reqClient.close();
      if (_activeRequestClient == reqClient) {
        _activeRequestClient = null;
        _activeUserMessagePayload = null;
        _prefillProgress = null;
        _isSearchingWeb = false;
        _webSearchStatus = null;
        _isGenerating = false;
        _syncKeepAwake();
        _archiveConversation();
        _notify();
        if (_settings.useEmbedded) unawaited(refreshModel());
      }
    }
    return true;
  }

  int? _editingMessageIndex;
  List<QuantaAttachment>? _preEditAttachments;

  int? get editingMessageIndex => _editingMessageIndex;
  bool get isEditingMessage => _editingMessageIndex != null;
  ChatMessage? get editingMessage =>
      (_editingMessageIndex != null &&
          _editingMessageIndex! >= 0 &&
          _editingMessageIndex! < _messages.length)
      ? _messages[_editingMessageIndex!]
      : null;

  bool get canRegenerate =>
      canSend &&
      !_isGenerating &&
      _messages.length >= 2 &&
      _messages.last.role == ChatRole.assistant &&
      _messages[_messages.length - 2].role == ChatRole.user;

  bool get canEditLastUser => canRegenerate;

  bool canEditUserMessageAt(int index) =>
      canSend &&
      !_isGenerating &&
      index >= 0 &&
      index < _messages.length &&
      _messages[index].role == ChatRole.user &&
      !_messages[index].isCompacted;

  /// Enters non-destructive edit mode for any user message without removing
  /// messages from the transcript (prevents bouncing back to the home screen
  /// when editing the first message, and preserves the chat if canceled).
  String? startEditingUserMessage(int index) {
    if (!canEditUserMessageAt(index)) return null;
    if (_editingMessageIndex == null) {
      _preEditAttachments = List<QuantaAttachment>.from(_attachments);
    }
    final target = _messages[index];
    _editingMessageIndex = index;
    _attachments
      ..clear()
      ..addAll(target.attachments);
    _notify();
    return target.text;
  }

  void cancelEditingMessage() {
    if (_editingMessageIndex == null) return;
    _editingMessageIndex = null;
    if (_preEditAttachments != null) {
      _attachments
        ..clear()
        ..addAll(_preEditAttachments!);
      _preEditAttachments = null;
    }
    _notify();
  }

  /// Backward-compatible helper that opens non-destructive edit mode for the
  /// last user prompt.
  String? prepareEditLastUser() {
    if (!canEditLastUser) return null;
    return startEditingUserMessage(_messages.length - 2);
  }

  Future<bool> regenerateLast({
    bool disableThink = false,
    int? maxTokensOverride,
  }) async {
    if (!canRegenerate) return false;
    final lastAssistant = _messages.removeLast();
    final lastUser = _messages.removeLast();
    if (lastAssistant.inContext && _history.length >= 2) {
      _history.removeRange(_history.length - 2, _history.length);
    }
    _attachments
      ..clear()
      ..addAll(lastUser.attachments);
    _notify();
    return sendMessage(
      lastUser.text,
      disableThink: disableThink,
      maxTokensOverride: maxTokensOverride,
    );
  }

  Future<void> runContextBenchmark(
    List<int> spans,
    int decodeTokens, {
    bool reuseCache = true,
  }) async {
    if (!canSend || _isGenerating || !canBenchmarkContext || spans.isEmpty) {
      return;
    }
    final points =
        spans
            .where((span) => span >= 1 && span <= maxExtendedBenchmarkPrompt)
            .toSet()
            .toList()
          ..sort();
    if (points.isEmpty) return;
    _residentChat = null;
    final target = decodeTokens.clamp(1, 2048);
    final settings = requestSettings;
    final client = http.Client();
    final benchmark = ContextBenchmark(
      client,
      policy.openaiBaseUrl,
      settings.apiKey,
      settings.model,
    );
    _contextBenchClient = client;
    _benchmarkModelLabel = announcedModel;
    _contextResults.clear();
    _benchmarkContextSize = null;
    _isBenchmarking = true;
    _benchResultText = _t('Preparing benchmark…', 'Préparation des mesures…');
    _notify();
    if (_nativeAvailable) unawaited(_native.keepAwake(true).catchError((Object _) {}));

    try {
      if (_settings.useEmbedded) {
        await _pendingSlotSave;
        if (_contextBenchClient != client) return;
      }
      final context = await benchmark.contextSize();
      if (_contextBenchClient != client) return;
      _benchmarkContextSize = context;
      final maxSpan = points.last.clamp(2048, maxExtendedBenchmarkPrompt);
      final tokens = await benchmark.tokens(targetTokens: maxSpan);
      if (_contextBenchClient != client) return;
      final startMem = await _sampleMemoryBestEffort();
      final startTel = await benchmark.fetchTelemetry();
      if (_contextBenchClient != client) return;
      _resetBenchEnvelope(startMem, startTel);
      for (final point in points) {
        _benchmarkingSpan = point;
        _notify();
        if (point + target >= context) {
          _contextResults.add(
            ContextBenchResult(
              promptTokens: point,
              detail: _t(
                'The context is too short to fit both input and output tokens.',
                'Contexte insuffisant pour le préremplissage et le décodage.',
              ),
            ),
          );
          continue;
        }
        try {
          final rawResult = await benchmark.measure(
            tokens,
            promptTokens: point,
            decodeTokens: target,
            reuseCache: reuseCache,
          );
          if (_contextBenchClient != client) return;
          final spanMem = await _sampleMemoryBestEffort();
          final spanTel = await benchmark.fetchTelemetry();
          if (_contextBenchClient != client) return;
          _observeBenchEnvelope(spanMem, spanTel);
          final enriched = rawResult.copyWith(
            kvRamMib: rawResult.kvRamMib ?? spanTel?.kvRamMib,
            kvSpillMib: rawResult.kvSpillMib ?? spanTel?.kvSpillMib,
            tempC: spanMem?.batteryTempC,
            cpuDieTempC: spanMem?.cpuDieTempC ?? spanTel?.tempC,
            thermalStatus: spanMem?.thermalStatus,
            cpuMaxFreqMhz: spanMem?.cpuMaxFreqMhz,
            batteryPct: spanMem?.batteryPct,
            specAccPct: rawResult.specAccPct ?? spanTel?.specAccPct,
            specMeanLen: rawResult.specMeanLen ?? spanTel?.specMeanLen,
            mflashHitPct: rawResult.mflashHitPct ?? spanTel?.mflashHitPct,
          );
          _contextResults.add(enriched);
        } on Exception catch (error) {
          if (_contextBenchClient != client) return;
          _contextResults.add(
            ContextBenchResult(promptTokens: point, detail: _message(error)),
          );
        }
        _notify();
      }
      final endMem = await _sampleMemoryBestEffort();
      final endTel = await benchmark.fetchTelemetry();
      _observeBenchEnvelope(endMem, endTel, isEnd: true);
      final measured = _contextResults
          .where((result) => result.prefillRate != null)
          .toList(growable: false);
      if (measured.isNotEmpty) {
        _lastBenchPrefillTps = measured.first.prefillRate;
        _lastBenchDecodeTps = measured.first.decodeRate;
        _lastBenchTtftMs = measured.first.ttftMs;
        _lastBenchPrefillMs = measured.first.prefillMs;
        _lastBenchDecodeMs = measured.first.decodeMs;
        final cachedSpan = measured.where((r) => r.cacheHitTokens > 0).lastOrNull;
        if (cachedSpan != null) {
          _lastBenchKvPrefixCacheHitPct = cachedSpan.cacheHitPercent;
        }
        _lastBenchKvUsedTokens ??=
            measured.last.promptTokens + (measured.last.decodeTokens ?? 0);
        _lastBenchKvMaxTokens ??= context;
        _recordDiagnosticLog(
          'contextBench: ${measured.length} spans '
          'pp=${measured.first.prefillRate?.toStringAsFixed(1)} '
          'tg=${measured.first.decodeRate?.toStringAsFixed(1)}',
        );
      }
      final count = measured.length;
      _benchResultText = _t(
        '$count measurement(s) completed.',
        '$count mesure(s) terminée(s).',
      );
    } on Exception catch (error) {
      if (_contextBenchClient == client) _benchResultText = _message(error);
    } finally {
      client.close();
      if (_contextBenchClient == client) {
        _contextBenchClient = null;
        _benchmarkingSpan = null;
        _isBenchmarking = false;
        _syncKeepAwake();
        _notify();
        if (_settings.useEmbedded) unawaited(refreshModel());
      }
    }
  }

  void stopContextBenchmark() {
    final client = _contextBenchClient;
    if (client == null) return;
    _contextBenchClient = null;
    client.close();
    _benchmarkingSpan = null;
    _isBenchmarking = false;
    _benchResultText = _t('Benchmark stopped.', 'Benchmark interrompu.');
    _notify();
  }

  Future<void> runBenchmark(int tokens) async {
    final current = policy;
    if (!canSend || _isGenerating) return;

    _residentChat = null;
    _isBenchmarking = true;
    _benchResultText = _t('Measuring…', 'mesure en cours…');
    _notify();

    try {
      if (_settings.useEmbedded) await _pendingSlotSave;
      final startMem = await _sampleMemoryBestEffort();
      _resetBenchEnvelope(startMem, null);
      final res = await _client.measureThroughput(
        policy: current,
        settings: requestSettings,
        benchTokens: tokens.clamp(8, 256),
        capabilities: _caps,
      );
      final endMem = await _sampleMemoryBestEffort();
      final endTel = await _client.fetchTelemetry(
        current,
        requestSettings.apiKey,
      );
      _observeBenchEnvelope(endMem, endTel, isEnd: true);
      _lastBenchDecodeTps = res.tokensPerSecond;
      _lastBenchPrefillTps = res.prefillTokensPerSecond;
      _lastBenchTtftMs = res.ttftMs ?? (res.elapsedSeconds * 1000.0);
      _lastBenchPrefillMs = res.prefillMs ?? res.ttftMs;
      _lastBenchDecodeMs = res.decodeMs;
      if (res.specAccPct != null) _lastBenchSpecAccPct = res.specAccPct;
      if (res.specMeanLen != null) _lastBenchSpecMeanLen = res.specMeanLen;
      if (res.promptTokens != null &&
          res.promptTokens! > 0 &&
          res.cachedPromptTokens != null) {
        _lastBenchKvPrefixCacheHitPct =
            100.0 * res.cachedPromptTokens! / res.promptTokens!;
      }
      _lastBenchKvUsedTokens ??= (res.promptTokens != null || res.tokens != null)
          ? (res.promptTokens ?? 0) + (res.tokens ?? 0)
          : null;
      final ppPart = res.prefillTokensPerSecond != null
          ? ' · pp ${res.prefillTokensPerSecond!.toStringAsFixed(1)}'
          : '';
      _benchResultText = '${res.tokensPerSecond.toStringAsFixed(2)} tok/s$ppPart';
      _recordDiagnosticLog(
        'bench: ${res.tokensPerSecond.toStringAsFixed(2)} tok/s (${res.tokens ?? tokens} tok)',
      );
    } catch (err) {
      _benchResultText = _message(err);
    } finally {
      _isBenchmarking = false;
      _notify();
    }
  }

  void parseBenchOutput(String raw) {
    try {
      final value = parseLlamaBench(raw);
      _lastBenchDecodeTps = value;
      _benchResultText = '${value.toStringAsFixed(2)} tok/s (llama-bench)';
      _recordDiagnosticLog('bench(parsed): ${value.toStringAsFixed(2)} tok/s');
    } on FormatException catch (err) {
      _benchResultText = err.message;
    }
    _notify();
  }

  String _formatStats(
    double elapsedSec,
    double? tps,
    int? tokens,
    double? firstTokenSeconds,
    double? firstTextSeconds,
    double? prefillMilliseconds,
    int? cachedPromptTokens,
  ) {
    final parts = <String>[];
    // Speed always comes FIRST so narrow mobile screens never truncate tok/s.
    if (tps != null && tps.isFinite && tps > 0) {
      parts.add('${tps.toStringAsFixed(1)} tok/s');
    } else if (tokens != null && tokens > 0 && elapsedSec > 0) {
      parts.add('${(tokens / elapsedSec).toStringAsFixed(1)} tok/s');
    }
    if (tokens != null && tokens > 0) {
      parts.add('$tokens tok');
    }
    if (firstTokenSeconds != null) {
      parts.add('TTFT ${firstTokenSeconds.toStringAsFixed(1)}s');
    } else if (prefillMilliseconds != null &&
        prefillMilliseconds.isFinite &&
        prefillMilliseconds >= 0) {
      parts.add('PP ${(prefillMilliseconds / 1000).toStringAsFixed(1)}s');
    }
    parts.add('${elapsedSec.toStringAsFixed(1)}s');
    return parts.join(' · ');
  }

  static const Duration _streamUiInterval = Duration(milliseconds: 50);
  Timer? _streamUiTimer;
  void Function()? _pendingStreamUiFlush;

  void _scheduleStreamUiFlush(void Function() flush) {
    _pendingStreamUiFlush = flush;
    if (_streamUiTimer != null) return;
    _streamUiTimer = Timer(_streamUiInterval, () {
      _streamUiTimer = null;
      final fn = _pendingStreamUiFlush;
      _pendingStreamUiFlush = null;
      if (!_disposed && fn != null) fn();
    });
  }

  void _cancelStreamUiFlush() {
    _streamUiTimer?.cancel();
    _streamUiTimer = null;
    _pendingStreamUiFlush = null;
  }

  void _notify() {
    if (!_disposed) notifyListeners();
  }

  @override
  void dispose() {
    _notifyRemoteDisconnectBestEffort();
    _disposed = true;
    ++_engineEpoch;
    _cancelStreamUiFlush();
    _pairingExpiryTimer?.cancel();
    _pairingExpiryTimer = null;
    _activeRequestClient?.close();
    _stopClientContinuityListener();
    _contextBenchClient?.close();
    _contextBenchClient = null;
    if (_nativeAvailable || NativeEngine.isAndroid) {
      NativeEngine.setConfirmStopServerListener(null);
      _native.onImportProgress(null);
      _native.onBundleDownloadProgress(null);
      _native.onUpdateDownloadProgress(null);
      _native.onAppResumed(null);
      _native.onContinuityEvents();
    }
    if (_nativeAvailable) {
      if (_oledServerLock) {
        _oledServerLock = false;
        unawaited(NativeEngine.setOledServerLock(false).catchError((Object _) {}));
      }
      unawaited(_native.keepAwake(false).catchError((Object _) {}));
      unawaited(_native.stop().catchError((Object _) {}));
    }
    super.dispose();
  }
}
