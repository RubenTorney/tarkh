import 'dart:async';
import 'dart:convert';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:http/http.dart' as http;

import '../../../data/services/bench_parser.dart';
import '../../../data/services/chat_archive.dart';
import '../../../data/services/context_benchmark.dart';
import '../../../data/services/llama_client.dart';
import '../../../data/services/native_engine.dart';
import '../../../data/services/prefs_store.dart';
import '../../../data/services/web_search.dart';
import '../../../domain/models/attachment.dart';
import '../../../domain/models/chat_message.dart';
import '../../../domain/models/chat_settings.dart';
import '../../../domain/models/exposure_policy.dart';
import '../../../domain/models/peer_pairing.dart';

enum EngineConnectionState { idle, checking, connected, offline, locked }

enum VisionAvailability { active, availableOff, unavailable }

enum TarkhDeviceRole { local, host, client }

class ChatViewModel extends ChangeNotifier {
  ChatViewModel({
    LlamaClient? client,
    PrefsStore? prefsStore,
    NativeEngine? nativeEngine,
    WebSearchService? webSearchService,
    ChatArchive? chatArchive,
    http.Client Function()? continuityClientFactory,
  }) : _client = client ?? LlamaClient(),
       _prefsStore = prefsStore ?? PrefsStore(),
       _native = nativeEngine ?? NativeEngine(),
       _webSearch = webSearchService ?? WebSearchService(),
       _archive = chatArchive,
       _continuityClientFactory =
           continuityClientFactory ??
           (client == null ? http.Client.new : null);

  final LlamaClient _client;
  final PrefsStore _prefsStore;
  final NativeEngine _native;
  final WebSearchService _webSearch;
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

  EngineMemory? _memory;
  EngineMemory? get memory => _memory;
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
    _engineError = null;
    _notify();
    try {
      _calibration = await _native.calibrate();
    } on Exception catch (error) {
      _engineError = _message(error);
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
    if (!_nativeAvailable || _readingMemory || _isImporting) return;
    _readingMemory = true;
    try {
      _memory = await _native.memory();
    } on PlatformException {
      _memory = null;
    } finally {
      _readingMemory = false;
      _notify();
    }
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
  EngineSession? _nativeSession;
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
  EngineSession? get usbSession =>
      _settings.useEmbedded &&
          _connectionState == EngineConnectionState.connected
      ? _nativeSession
      : null;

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
  String? _engineError;
  String? get engineError => _engineError;
  List<ServedModel> _remoteModels = const [];
  List<ServedModel> get remoteModels => _remoteModels;
  ServedModel? _servedModel;
  LlamaCapabilities? _caps;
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
    return _settings.copyWith(
      model: _settings.useEmbedded ? 'quanta-local' : _remoteModelId,
      apiKey: _settings.useEmbedded ? session?.key ?? '' : _settings.apiKey,
      reasoningProtocol: protocol,
      effort: effort,
      think: _settings.think && protocol != ReasoningProtocol.standard,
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

  bool get hasLocalProjector => _localFiles.any((file) => file.isProjector);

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
        _localModel!.supportsLocalVision &&
        hasLocalProjector) {
      return VisionAvailability.availableOff;
    }
    return VisionAvailability.unavailable;
  }

  bool get effectiveVisionActive => visionStatus == VisionAvailability.active;

  Future<void> toggleVision() async {
    final nextEnabled = !_settings.visionEnabled;
    updateSettings(_settings.copyWith(visionEnabled: nextEnabled));
    if (!nextEnabled) {
      _attachments.removeWhere((att) => att.isImage);
      _notify();
    }
    if (_settings.useEmbedded &&
        _localModel != null &&
        _localModel!.supportsLocalVision &&
        !_isLoading &&
        !_isGenerating &&
        !_isBenchmarking &&
        hasLocalProjector) {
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
      !_isBenchmarking &&
      !_purgingContext &&
      (!_settings.useEmbedded ||
          _connectionState == EngineConnectionState.connected);

  EngineConnectionState _connectionState = EngineConnectionState.checking;
  EngineConnectionState get connectionState => _connectionState;

  String get announcedModel {
    if (_isLoading) {
      final model = _localModel?.name;
      return _t(
        'Loading ${model ?? 'model'}…',
        'Chargement de ${model ?? 'modèle'}…',
      );
    }
    return switch (_connectionState) {
      EngineConnectionState.idle =>
        _settings.useEmbedded
            ? _t('Choose a GGUF model', 'Choisir un modèle GGUF')
            : _t('Connect to a server', 'Connexion au serveur'),
      EngineConnectionState.checking => _t(
        'Connecting…',
        'Connexion en cours…',
      ),
      EngineConnectionState.connected =>
        _settings.useEmbedded
            ? _localModel?.name ?? _t('Embedded engine', 'Moteur embarqué')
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
  int _idCounter = 0;

  Future<void> init() async {
    _settings = await _prefsStore.load();
    _savedPeers = List.unmodifiable(await _prefsStore.loadSavedPeers());
    _autoUnloadOnExit = await _prefsStore.loadAutoUnloadOnExit();
    _nativeAvailable = await _native.available();
    if (_disposed) return;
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
          _notify();
        },
        onDeepLink: (uri) {
          unawaited(handleDeepLink(uri));
        },
      );
    }
    if (_nativeAvailable) {
      _native.onImportProgress((progress) {
        _importProgress = progress;
        _notify();
      });
      if (!NativeEngine.isAndroid) {
        _native.onContinuityEvents(
          onRemoteShutdown: _handleRemoteShutdownEvent,
          onBridgeChanged: (status) {
            _remoteBridge = status;
            _notify();
          },
          onDeepLink: (uri) {
            unawaited(handleDeepLink(uri));
          },
        );
      }
      try {
        await _native.setLanguage(_settings.language);
        _localFiles = List.unmodifiable(await _native.list());
        _remoteBridge = await _native.bridgeStatus();
        await _native.setAutoUnloadOnExit(_autoUnloadOnExit);
      } on Exception catch (error) {
        _engineError = _message(error);
      }
    }
    _initialized = true;
    final initialLink = (NativeEngine.isAndroid || _nativeAvailable)
        ? await _native.getInitialDeepLink()
        : null;
    if (initialLink != null && initialLink.isNotEmpty) {
      await handleDeepLink(initialLink);
      return;
    }
    if (_settings.useEmbedded) {
      _connectionState = EngineConnectionState.idle;
      _notify();
    } else {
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
    _settings = next;
    if (_nativeAvailable && languageChanged) {
      unawaited(_native.setLanguage(next.language).catchError((Object _) {}));
    }
    if (changedEndpoint || changedRemoteModel) {
      _engineEpoch++;
      stopContextBenchmark();
      stopGeneration();
      _caps = null;
      _engineError = null;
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

  void applyPreset(String preset) {
    switch (preset) {
      case 'fast':
        updateSettings(
          _settings.copyWith(
            think: false,
            effort: 'none',
            temperature: 0.2,
            maxTokens: 256,
          ),
        );
      case 'balanced':
        updateSettings(
          _settings.copyWith(
            think: true,
            effort: 'medium',
            temperature: 0.6,
            maxTokens: 512,
          ),
        );
      case 'deep':
        updateSettings(
          _settings.copyWith(
            think: true,
            effort: 'max',
            temperature: 0.7,
            maxTokens: 2048,
          ),
        );
    }
  }

  Future<void> refreshModel() async {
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
        _engineError =
            status.error ??
            _t('Reload the local model.', 'Rechargez le modèle local.');
      } on Exception catch (error) {
        if (session != _nativeSession) return;
        _engineError = _message(error);
      }
      _notify();
      return;
    }
    final current = policy;
    final turn = ++_engineEpoch;
    final key = _settings.apiKey;
    _engineError = current.error;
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
    } on Exception catch (error) {
      if (turn != _engineEpoch || _disposed) return;
      _connectionState = EngineConnectionState.offline;
      _engineError = _message(error);
    }
    _notify();
  }

  Future<void> refreshLocalModels() async {
    if (!_nativeAvailable || _isImporting) return;
    try {
      _localFiles = List.unmodifiable(await _native.list());
      _modelDirectories ??= await _native.modelDirectories();
      _engineError = null;
    } on Exception catch (error) {
      _engineError = _message(error);
    }
    _notify();
  }

  Future<RamPurgeResult?> purgeRam() async {
    if (!_nativeAvailable || _purgingRam) return null;
    _purgingRam = true;
    _notify();
    try {
      final result = await _native.purgeRam();
      await refreshMemory();
      return result;
    } on Exception catch (error) {
      _engineError = _message(error);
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
        btSupported: cur.btSupported,
        btAdapterOn: cur.btAdapterOn,
        btPermissionGranted: cur.btPermissionGranted,
        btDeviceName: cur.btDeviceName,
        btUuid: cur.btUuid,
        btStandardSppUuid: cur.btStandardSppUuid,
        lastClientName: cur.lastClientName,
        autoUnloadOnExit: cur.autoUnloadOnExit,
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
    _notify();
    return _remoteBridge;
  }

  Future<RemoteBridgeStatus> setWifiBridge(bool enabled) async {
    _remoteBridge = await _native.setWifiBridge(enabled);
    _notify();
    return _remoteBridge;
  }

  Future<RemoteBridgeStatus> setBluetoothBridge(bool enabled) async {
    _remoteBridge = await _native.setBluetoothBridge(enabled);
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
    _localModel = null;
    _isLoading = false;
    _remoteBridge = _clearActiveBridgeFlags(_remoteBridge);
    _connectionState = EngineConnectionState.idle;
    _continuityNotice = reason == 'web_closed' || reason == 'client_disconnected'
        ? _t(
            'Web session closed — server unloaded & phone RAM freed.',
            'Fenêtre web fermée — serveur déchargé et RAM libérée.',
          )
        : _t(
            'Server unloaded remotely — phone RAM freed.',
            'Serveur éteint à distance — mémoire du téléphone libérée.',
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
    _engineError = null;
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
        _localModel ?? _localFiles.where((f) => !f.isProjector).firstOrNull;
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
            'Could not start Wi-Fi or Bluetooth bridge.',
            'Impossible de démarrer le pont Wi-Fi ou Bluetooth.',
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
        _engineError = _t(
          'Pair "${effectivePeer.btName ?? effectivePeer.name}" in Android Bluetooth settings first.',
          'Appairez d’abord « ${effectivePeer.btName ?? effectivePeer.name} » dans les réglages Bluetooth Android.',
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

  /// Handle incoming `tarkh://pair?...` or `tarkh://handoff?...` deep links.
  Future<bool> handleDeepLink(String rawUri) async {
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
    if (key.isNotEmpty) qp['key'] = key;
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
        // Silent — non-Tarkh OpenAI servers or sleeping hosts simply close/refuse /tarkh/events.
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
    _engineError = null;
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
      _engineError = st.error;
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
    _engineError = null;
    _notify();
    try {
      final imported = await _native.import();
      _localFiles = List.unmodifiable(await _native.list());
      return imported;
    } on Exception catch (error) {
      _engineError = _message(error);
      return const [];
    } finally {
      _isImporting = false;
      _importProgress = null;
      _notify();
    }
  }

  Future<void> cancelImport() => _native.cancelImport();

  Future<void> deleteModel(LocalModel file) async {
    if (_isImporting || _isLoading) return;
    try {
      await _native.delete(file.id);
      _localFiles = List.unmodifiable(await _native.list());
      _engineError = null;
    } on Exception catch (error) {
      _engineError = _message(error);
    }
    _notify();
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
    _localModel = model;
    _nativeSession = null;
    _residentChat = null;
    _servedModel = null;
    _caps = null;
    _engineError = null;
    _isLoading = true;
    _connectionState = EngineConnectionState.checking;
    _notify();
    if (_nativeAvailable) unawaited(_native.keepAwake(true).catchError((Object _) {}));

    try {
      final effectiveProjector =
          projectorId ?? (_settings.visionEnabled ? null : '');
      final session = await _native.start(
        id: model.id,
        projectorId: effectiveProjector,
        contextSize: _settings.contextSize,
        threads: _settings.threads,
        prefillThreads: _settings.prefillThreads,
        kvCacheFormat: _settings.kvCacheFormat,
        useGpuPrefill: _settings.useGpuPrefill,
        longContextTurbo: _settings.longContextTurbo,
        codecSpec: _settings.codecSpec,
        ramReserveGib: _settings.ramReserveGib,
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
          _servedModel = served;
          _caps = caps;
          _connectionState = EngineConnectionState.connected;
          unawaited(bridgeStatus().catchError((Object _) => _remoteBridge));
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
    } on Exception catch (error) {
      if (turn != _engineEpoch || _disposed) return;
      _connectionState = EngineConnectionState.offline;
      _engineError = _message(error);
      await _native.stop().catchError((Object _) {});
    } finally {
      if (turn == _engineEpoch) {
        _isLoading = false;
        if (_nativeAvailable && !_isGenerating && !_isBenchmarking) {
          unawaited(_native.keepAwake(false).catchError((Object _) {}));
        }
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
    _residentChat = null;
    _servedModel = null;
    _caps = null;
    _engineError = null;
    _remoteBridge = _clearActiveBridgeFlags(_remoteBridge);
    _connectionState = EngineConnectionState.idle;
    try {
      await _native.stop();
      if (_nativeAvailable) {
        _remoteBridge = await _native.bridgeStatus();
      }
    } on Exception catch (error) {
      _engineError = _message(error);
    }
    _notify();
    await refreshMemory();
  }

  String _message(Object error) => error is LlamaException
      ? error.localized(_settings.language)
      : error is PlatformException
      ? error.message ?? error.code
      : error is TimeoutException
      ? _t(
          'The engine took too long to respond.',
          'Le moteur a mis trop de temps à répondre.',
        )
      : error is FormatException
      ? error.message
      : error.toString();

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
    );
    return (
      attachment: attachment,
      originalBytes: res.originalBytes,
      width: res.width,
      height: res.height,
    );
  }

  void addAttachment(QuantaAttachment attachment) {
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
  }

  void removeAttachmentAt(int index) {
    if (index < 0 || index >= _attachments.length) return;
    _attachments.removeAt(index);
    _notify();
  }

  void clearChat() {
    stopGeneration();
    _messages.clear();
    _history.clear();
    _attachments.clear();
    _chatId = null;
    _notify();
  }

  Future<List<SavedChat>> listChats() async {
    await _pendingArchive;
    return await _archive?.list() ?? const [];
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
    ChatMessage? user;
    for (final message in saved) {
      if (message.role == ChatRole.user) {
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
                hasHistory: _history.isNotEmpty,
              )
            : user.text;
        final request = buildChatRequest(
          settings: ChatSettings(language: _settings.language),
          text: effectiveUserText,
          attachments: user.attachments,
        );
        _history.add(
          (request['messages'] as List).last as Map<String, dynamic>,
        );
        _history.add({'role': 'assistant', 'content': message.text});
        user = null;
      }
    }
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
    _engineError = null;
    _notify();
    try {
      await _native.purgeCache();
    } on Exception catch (error) {
      _engineError = _message(error);
    } finally {
      _purgingContext = false;
      await refreshMemory();
      _notify();
    }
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
    _activeRequestClient?.close();
    _activeRequestClient = null;
    final pendingUserPayload = _activeUserMessagePayload;
    _activeUserMessagePayload = null;
    _prefillProgress = null;
    _isSearchingWeb = false;
    if (_isGenerating) {
      _isGenerating = false;
      if (_nativeAvailable && !_isLoading && !_isBenchmarking) {
        unawaited(_native.keepAwake(false).catchError((Object _) {}));
      }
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
        }
      }
      _archiveConversation();
      _notify();
    }
  }

  Future<bool> sendMessage(String promptText) async {
    final current = policy;
    if (!canSend || _isGenerating) return false;
    final request = requestSettings;

    final sentAttachments = List<QuantaAttachment>.from(_attachments);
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
                  'The selected model does not support images.',
                  'Le modèle sélectionné ne prend pas en charge les images.',
                ),
        );
      }
      // Validate user message + attachments upfront before starting streaming.
      buildChatRequest(
        settings: request,
        text: promptText,
        attachments: sentAttachments,
        history: _history,
        stream: true,
        capabilities: _caps,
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
    _prefillProgress = null;
    _isGenerating = true;
    final hasPriorHistory = _history.isNotEmpty;
    final doWebSearch =
        _settings.webSearch &&
        promptText.trim().isNotEmpty &&
        !WebSearchService.shouldSkipSearchForFollowUp(
          promptText,
          hasHistory: hasPriorHistory,
        );
    _isSearchingWeb = doWebSearch;
    _notify();
    if (_nativeAvailable) unawaited(_native.keepAwake(true).catchError((Object _) {}));

    final reqClient = http.Client();
    _activeRequestClient = reqClient;

    var webSources = const <WebSearchResult>[];
    var effectivePrompt = promptText;
    if (doWebSearch) {
      final searchQuery = WebSearchService.buildContextualQuery(
        promptText,
        priorUserPrompts: priorUserPrompts,
      );
      webSources = await _webSearch.search(
        searchQuery,
        language: _settings.language,
      );
      _isSearchingWeb = false;
      if (_activeRequestClient != reqClient || _disposed) return true;
      if (webSources.isNotEmpty) {
        effectivePrompt = WebSearchService.formatSearchContext(
          userPrompt: promptText,
          results: webSources,
          language: _settings.language,
          hasHistory: hasPriorHistory,
        );
        final uIdx = _messages.indexWhere((m) => m.id == userMsgId);
        if (uIdx != -1) {
          _messages[uIdx] = _messages[uIdx].copyWith(
            contextText: effectivePrompt,
          );
        }
        final idx = _messages.length - 1;
        if (idx >= 0 && _messages[idx].id == assistantId) {
          _messages[idx] = _messages[idx].copyWith(webSources: webSources);
        }
      }
      _notify();
    }

    final body = buildChatRequest(
      settings: request,
      text: effectivePrompt,
      attachments: sentAttachments,
      history: _history,
      stream: true,
      capabilities: _caps,
    );
    if (_settings.useEmbedded) body['return_progress'] = true;

    // Preserve the exact user payload sent to the model (including web context
    // when active) so subsequent turns keep grounded facts AND hit the KV cache.
    final userMessagePayload = Map<String, dynamic>.from(
      (body['messages'] as List<dynamic>).last as Map<String, dynamic>,
    );
    _activeUserMessagePayload = userMessagePayload;
    final sw = Stopwatch()..start();
    final cacheChat = _settings.useEmbedded ? _chatId : null;
    final useDiskCache = _settings.persistContext && cacheChat != null;

    var rawContent = '';
    var rawReasoning = '';
    double? lastTps;
    int? lastTokens;
    double? firstTokenSeconds;
    double? firstTextSeconds;
    double? prefillMilliseconds;
    int? cachedPromptTokens;
    int? totalPromptTokens;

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
        rawContent += event.contentDelta;
        rawReasoning += event.reasoningDelta;
        if (event.tokensPerSecond != null) lastTps = event.tokensPerSecond;
        if (event.tokens != null) lastTokens = event.tokens;
        if (event.prefillMilliseconds != null) {
          prefillMilliseconds = event.prefillMilliseconds;
        }
        if (event.cachedPromptTokens != null) {
          cachedPromptTokens = event.cachedPromptTokens;
        }
        if (event.promptTokens != null) {
          totalPromptTokens = event.promptTokens;
        }
        if (event.prefillProgress case final progress?) {
          _prefillProgress = progress;
          _notify();
        }
        if (event.contentDelta.isEmpty && event.reasoningDelta.isEmpty) {
          continue;
        }

        final split = splitThinkTags(rawContent, rawReasoning);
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

      sw.stop();
      if (_activeRequestClient == reqClient) {
        final split = splitThinkTags(rawContent, rawReasoning);
        final finalText = split.content;
        final elapsed = sw.elapsedMilliseconds / 1000.0;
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
          );
        }
        if (finalText.isNotEmpty) {
          _history.add(userMessagePayload);
          _history.add({'role': 'assistant', 'content': finalText});
          if (useDiskCache && _settings.persistContext) {
            _pendingSlotSave = _native
                .saveCache(cacheChat)
                .catchError((Object _) {});
            unawaited(_pendingSlotSave.then((_) => refreshMemory()));
          }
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
        _isGenerating = false;
        if (_nativeAvailable && !_isLoading && !_isBenchmarking) {
          unawaited(_native.keepAwake(false).catchError((Object _) {}));
        }
        _archiveConversation();
        _notify();
        if (_settings.useEmbedded) unawaited(refreshModel());
      }
    }
    return true;
  }

  bool get canRegenerate =>
      canSend &&
      !_isGenerating &&
      _messages.length >= 2 &&
      _messages.last.role == ChatRole.assistant &&
      _messages[_messages.length - 2].role == ChatRole.user;

  bool get canEditLastUser => canRegenerate;

  /// Pops the last user + assistant exchange and returns the user text to edit in the composer.
  String? prepareEditLastUser() {
    if (!canEditLastUser) return null;
    final lastAssistant = _messages.removeLast();
    final lastUser = _messages.removeLast();
    if (lastAssistant.inContext && _history.length >= 2) {
      _history.removeRange(_history.length - 2, _history.length);
    }
    _attachments
      ..clear()
      ..addAll(lastUser.attachments);
    _archiveConversation();
    _notify();
    return lastUser.text;
  }

  Future<bool> regenerateLast() async {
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
    return sendMessage(lastUser.text);
  }

  Future<void> runContextBenchmark(List<int> spans, int decodeTokens) async {
    if (!canSend || _isGenerating || !canBenchmarkContext || spans.isEmpty) {
      return;
    }
    final points =
        spans
            .where((span) => span >= 1 && span <= maxBenchmarkPrompt)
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
      final tokens = await benchmark.tokens();
      if (_contextBenchClient != client) return;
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
          final result = await benchmark.measure(
            tokens,
            promptTokens: point,
            decodeTokens: target,
          );
          if (_contextBenchClient != client) return;
          _contextResults.add(result);
        } on Exception catch (error) {
          if (_contextBenchClient != client) return;
          _contextResults.add(
            ContextBenchResult(promptTokens: point, detail: _message(error)),
          );
        }
        _notify();
      }
      final count = _contextResults
          .where((result) => result.prefillRate != null)
          .length;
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
        if (_nativeAvailable && !_isLoading && !_isGenerating) {
          unawaited(_native.keepAwake(false).catchError((Object _) {}));
        }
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
      final res = await _client.measureThroughput(
        policy: current,
        settings: requestSettings,
        benchTokens: tokens.clamp(8, 256),
        capabilities: _caps,
      );
      _benchResultText = '${res.tokensPerSecond.toStringAsFixed(2)} tok/s';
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
      _benchResultText = '${value.toStringAsFixed(2)} tok/s (llama-bench)';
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

  void _notify() {
    if (!_disposed) notifyListeners();
  }

  @override
  void dispose() {
    _notifyRemoteDisconnectBestEffort();
    _disposed = true;
    ++_engineEpoch;
    _activeRequestClient?.close();
    _stopClientContinuityListener();
    _contextBenchClient?.close();
    _contextBenchClient = null;
    if (_nativeAvailable || NativeEngine.isAndroid) {
      _native.onImportProgress(null);
      _native.onContinuityEvents();
    }
    if (_nativeAvailable) {
      unawaited(_native.keepAwake(false).catchError((Object _) {}));
      unawaited(_native.stop().catchError((Object _) {}));
    }
    super.dispose();
  }
}
