import 'dart:async';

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

enum EngineConnectionState { idle, checking, connected, offline, locked }

enum VisionAvailability { active, availableOff, unavailable }

class ChatViewModel extends ChangeNotifier {
  ChatViewModel({
    LlamaClient? client,
    PrefsStore? prefsStore,
    NativeEngine? nativeEngine,
    WebSearchService? webSearchService,
  }) : _client = client ?? LlamaClient(),
       _prefsStore = prefsStore ?? PrefsStore(),
       _native = nativeEngine ?? NativeEngine(),
       _webSearch = webSearchService ?? WebSearchService();

  final LlamaClient _client;
  final PrefsStore _prefsStore;
  final NativeEngine _native;
  final WebSearchService _webSearch;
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

  VisionAvailability get visionStatus {
    final supported = supportsVision == true;
    if (supported) {
      return _settings.visionEnabled
          ? VisionAvailability.active
          : VisionAvailability.availableOff;
    }
    if (_settings.useEmbedded &&
        _localModel != null &&
        !_localModel!.requiresQuantaCore &&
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
        !_localModel!.requiresQuantaCore &&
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
  int _idCounter = 0;

  Future<void> init() async {
    _settings = await _prefsStore.load();
    _nativeAvailable = await _native.available();
    if (_disposed) return;
    if (NativeEngine.isAndroid) {
      try {
        final directory = await _native.chatDirectory();
        if (directory != null) _archive = ChatArchive(directory);
      } on MissingPluginException {
        // The desktop and web clients keep their conversation in memory.
      }
    }
    if (_nativeAvailable) {
      _native.onImportProgress((progress) {
        _importProgress = progress;
        _notify();
      });
      try {
        await _native.setLanguage(_settings.language);
        _localFiles = List.unmodifiable(await _native.list());
      } on Exception catch (error) {
        _engineError = _message(error);
      }
    }
    _initialized = true;
    if (_settings.useEmbedded) {
      _connectionState = EngineConnectionState.idle;
      _notify();
    } else {
      await refreshModel();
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
        _remoteModels = const [];
        _nativeSession = null;
        _residentChat = null;
        _localModel = null;
        if (_nativeAvailable) {
          unawaited(_native.stop().catchError((Object _) {}));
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

  Future<RemoteBridgeStatus> bridgeStatus() => _native.bridgeStatus();

  Future<RemoteBridgeStatus> setWifiBridge(bool enabled) =>
      _native.setWifiBridge(enabled);

  Future<RemoteBridgeStatus> setBluetoothBridge(bool enabled) =>
      _native.setBluetoothBridge(enabled);

  Future<bool> openBluetoothSettings() => _native.openBluetoothSettings();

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
    _connectionState = EngineConnectionState.idle;
    try {
      await _native.stop();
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
        final request = buildChatRequest(
          settings: ChatSettings(language: _settings.language),
          text: user.text,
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
    _prefillProgress = null;
    _isSearchingWeb = false;
    if (_isGenerating) {
      _isGenerating = false;
      if (_nativeAvailable && !_isLoading && !_isBenchmarking) {
        unawaited(_native.keepAwake(false).catchError((Object _) {}));
      }
      if (_messages.isNotEmpty && _messages.last.isStreaming) {
        _messages[_messages.length - 1] = _messages.last.copyWith(
          isStreaming: false,
          text: _messages.last.text.isEmpty
              ? _t('Generation stopped.', 'Génération interrompue.')
              : _messages.last.text,
        );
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

    _messages.add(
      ChatMessage(
        id: 'u-${++_idCounter}',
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
    final doWebSearch = _settings.webSearch && promptText.trim().isNotEmpty;
    _isSearchingWeb = doWebSearch;
    _notify();
    if (_nativeAvailable) unawaited(_native.keepAwake(true).catchError((Object _) {}));

    final reqClient = http.Client();
    _activeRequestClient = reqClient;

    var webSources = const <WebSearchResult>[];
    var effectivePrompt = promptText;
    if (doWebSearch) {
      webSources = await _webSearch.search(
        promptText,
        language: _settings.language,
      );
      _isSearchingWeb = false;
      if (_activeRequestClient != reqClient || _disposed) return true;
      if (webSources.isNotEmpty) {
        effectivePrompt = WebSearchService.formatSearchContext(
          userPrompt: promptText,
          results: webSources,
          language: _settings.language,
        );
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

    final userMessagePayload =
        (buildChatRequest(
                  settings: request,
                  text: promptText,
                  attachments: sentAttachments,
                  history: _history,
                  stream: true,
                  capabilities: _caps,
                )['messages']
                as List<dynamic>)
            .last as Map<String, dynamic>;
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
    if (firstTokenSeconds != null) {
      final time = '${firstTokenSeconds.toStringAsFixed(1)}s';
      parts.add(_t('First token $time', '1er jeton $time'));
    }
    if (firstTextSeconds != null &&
        firstTokenSeconds != null &&
        firstTextSeconds - firstTokenSeconds >= 0.2) {
      final time = '${firstTextSeconds.toStringAsFixed(1)}s';
      parts.add(_t('First text $time', '1er texte $time'));
    }
    if (prefillMilliseconds != null &&
        prefillMilliseconds.isFinite &&
        prefillMilliseconds >= 0) {
      final time = '${(prefillMilliseconds / 1000).toStringAsFixed(1)}s';
      parts.add(_t('Prefill $time', 'Prérempl. $time'));
    }
    if (cachedPromptTokens != null && cachedPromptTokens > 0) {
      parts.add(
        _t(
          '$cachedPromptTokens tokens reused',
          '$cachedPromptTokens tokens réutilisés',
        ),
      );
    }
    if (tps != null && tps.isFinite && tps > 0) {
      parts.add('${tps.toStringAsFixed(1)} tok/s');
    } else if (tokens != null && tokens > 0 && elapsedSec > 0) {
      parts.add('${(tokens / elapsedSec).toStringAsFixed(1)} tok/s');
    }
    if (tokens != null && tokens > 0) {
      parts.add('$tokens tok');
    }
    parts.add('${elapsedSec.toStringAsFixed(1)}s');
    return parts.join(' · ');
  }

  void _notify() {
    if (!_disposed) notifyListeners();
  }

  @override
  void dispose() {
    _disposed = true;
    ++_engineEpoch;
    _activeRequestClient?.close();
    _contextBenchClient?.close();
    _contextBenchClient = null;
    if (_nativeAvailable) {
      _native.onImportProgress(null);
      unawaited(_native.keepAwake(false).catchError((Object _) {}));
      unawaited(_native.stop().catchError((Object _) {}));
    }
    super.dispose();
  }
}
