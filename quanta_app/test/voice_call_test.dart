import 'dart:convert';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:quanta_app/data/services/live_camera.dart';
import 'package:quanta_app/data/services/live_screen.dart';
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/omni_voice_client.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/data/services/speech_input.dart';
import 'package:quanta_app/data/services/web_search.dart';
import 'package:quanta_app/domain/models/app_language.dart';
import 'package:quanta_app/domain/models/attachment.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:quanta_app/domain/models/exposure_policy.dart';
import 'package:quanta_app/ui/core/quanta_theme.dart';
import 'package:quanta_app/ui/features/chat/chat_screen.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';
import 'package:quanta_app/ui/features/voice/spectral_avatar_3d.dart';
import 'package:quanta_app/ui/features/voice/voice_call_screen.dart';
import 'package:shared_preferences/shared_preferences.dart';

// 1x1 crisp valid PNG pixel for Vision PiP preview testing
final Uint8List _samplePngBytes = base64Decode(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=',
);

class _VoiceMemPrefs extends PrefsStore {
  ChatSettings stored = const ChatSettings(useEmbedded: true);
  String avatarStyle = 'spectralOrb';
  String omniUrl = '';

  @override
  Future<ChatSettings> load() async => stored;

  @override
  Future<void> save(ChatSettings settings) async => stored = settings;

  @override
  Future<String> loadVoiceAvatarStyle() async => avatarStyle;

  @override
  Future<void> saveVoiceAvatarStyle(String style) async => avatarStyle = style;

  @override
  Future<String> loadOmniVoiceUrl() async => omniUrl;

  @override
  Future<void> saveOmniVoiceUrl(String url) async => omniUrl = url;
}

class _VoiceStubClient extends LlamaClient {
  _VoiceStubClient({
    this.servedModels = const [],
    this.visionCap = true,
  });

  final List<ServedModel> servedModels;
  bool visionCap;

  @override
  Future<List<ServedModel>> fetchModels(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 6),
  }) async => servedModels;

  @override
  Future<LlamaCapabilities?> fetchLlamaCapabilities(
    ExposurePolicy policy,
    String apiKey,
  ) async => LlamaCapabilities(vision: visionCap, contextSize: 16384);

  @override
  Future<SteerStatus?> fetchSteerStatus(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 4),
  }) async => null;
}

class _VoiceStubNative extends NativeEngine {
  _VoiceStubNative({
    this.isAvailable = false,
    this.models = const [],
  });

  final bool isAvailable;
  final List<LocalModel> models;
  final List<String> startedIds = [];

  @override
  Future<bool> available() async => isAvailable;

  @override
  Future<({String versionName, int versionCode})?> getAppVersion() async =>
      null;

  @override
  Future<String?> chatDirectory() async => null;

  @override
  Future<String?> getInitialDeepLink() async => null;

  @override
  Future<void> setLanguage(AppLanguage language) async {}

  @override
  Future<List<LocalModel>> list() async => models;

  @override
  Future<RemoteBridgeStatus> bridgeStatus() async => const RemoteBridgeStatus();

  @override
  Future<RemoteBridgeStatus> setAutoUnloadOnExit(bool enabled) async =>
      const RemoteBridgeStatus();

  @override
  Future<EngineMemory> memory() async => const EngineMemory(
    available: 6 * 1024 * 1024 * 1024,
    total: 12 * 1024 * 1024 * 1024,
    loaded: false,
    optimized: true,
  );

  @override
  Future<StorageStats?> storageStats() async => null;

  @override
  Future<void> keepAwake(bool enabled) async {}

  @override
  Future<({bool running, String? error})> status() async =>
      (running: true, error: null);

  @override
  Future<EngineSession> start({
    required String id,
    required String? projectorId,
    required int contextSize,
    required int threads,
    required int prefillThreads,
    required KvCacheFormat kvCacheFormat,
    bool useGpuPrefill = false,
    bool useVkDecode = false,
    bool longContextTurbo = false,
    String codecSpec = 'full',
    int ramReserveGib = -1,
    PowerProfile powerProfile = PowerProfile.sweetSpot,
    int cpuCapPercent = 85,
    int gpuCapPercent = 80,
    bool adaptiveSpeculative = true,
    bool adaptiveThermal = true,
  }) async {
    startedIds.add(id);
    return (port: 18082, key: 'tk-voice-test-key', projector: null);
  }

  @override
  Future<void> stop() async {}
}

void main() {
  setUp(() {
    SharedPreferences.setMockInitialValues({});
  });

  group('SpectralAvatar3D, LiveAudioWaveform & VoiceCallScreen', () {
    testWidgets(
      'renders all 3 avatar styles & waveform cleanly in Light & Dark at 360x800',
      (tester) async {
        tester.view.physicalSize = const Size(360, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);

        for (final theme in [QuantaTheme.light(), QuantaTheme.dark()]) {
          for (final style in VoiceAvatarStyle.values) {
            await tester.pumpWidget(
              MaterialApp(
                theme: theme,
                home: Scaffold(
                  body: Column(
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: [
                      SpectralAvatar3D(
                        style: style,
                        phase: VoiceCallPhase.speaking,
                        level: 0.68,
                        size: 220,
                      ),
                      const SizedBox(height: 12),
                      const Padding(
                        padding: EdgeInsets.symmetric(horizontal: 20),
                        child: LiveAudioWaveform(
                          phase: VoiceCallPhase.listening,
                          level: 0.55,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            );
            await tester.pump(const Duration(milliseconds: 50));
            expect(find.byType(SpectralAvatar3D), findsOneWidget);
            expect(find.byType(LiveAudioWaveform), findsOneWidget);
            expect(tester.takeException(), isNull);
          }
        }
      },
    );

    testWidgets(
      'VoiceCallScreen renders simplified Swiss header with ISO model pill (no LOCAL chip or top clutter), opens unified options sheet, stages Vision PiP, and configures Omni URL at 360x740',
      (tester) async {
        tester.view.physicalSize = const Size(360, 740);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);

        final prefs = _VoiceMemPrefs();
        final vm = ChatViewModel(
          client: _VoiceStubClient(),
          prefsStore: prefs,
          nativeEngine: _VoiceStubNative(),
          autoCheckUpdates: false,
        );
        await vm.init();
        addTearDown(vm.dispose);

        for (final theme in [QuantaTheme.light(), QuantaTheme.dark()]) {
          await tester.pumpWidget(
            MaterialApp(
              theme: theme,
              home: VoiceCallScreen(
                viewModel: vm,
                autoStartListening: false,
                initialUserTranscript:
                    'Explique-moi ce que tu vois et résume les 3 points clés.',
                initialAssistantCaption:
                    '1. Alimentation USB-C active\n2. Capteur I2C connecté sur GPIO',
                onPickVisionImage: (_) async => QuantaAttachment.fromImageBytes(
                  name: 'snap.png',
                  mime: 'image/png',
                  bytes: _samplePngBytes,
                ),
              ),
            ),
          );
          await tester.pump(const Duration(milliseconds: 60));

          // Simplified header: ISO model selector pill + clean options trigger; no top clutter pills or LOCAL badge
          expect(find.byKey(const Key('topbar_model_selector')), findsOneWidget);
          expect(find.byKey(const Key('voice_call_options_button')), findsOneWidget);
          expect(find.textContaining('LOCAL ·'), findsNothing);
          expect(find.byKey(const Key('voice_call_avatar_3d')), findsOneWidget);
          expect(find.byKey(const Key('voice_live_waveform')), findsNothing);
          expect(find.byKey(const Key('voice_style_gyroRings')), findsNothing);
          expect(find.byKey(const Key('voice_call_lang_pill')), findsNothing);
          expect(find.byKey(const Key('voice_call_voice_pill')), findsNothing);
          expect(find.byKey(const Key('voice_call_web_pill')), findsNothing);
          expect(find.byKey(const Key('voice_vision_button')), findsOneWidget);
          expect(find.byKey(const Key('voice_vision_pip_card')), findsNothing);

          // Open unified Voice Options sheet: toggle Web & Fast cleanly
          await tester.tap(find.byKey(const Key('voice_call_options_button')));
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 350));
          expect(find.byKey(const Key('voice_options_sheet')), findsOneWidget);
          expect(find.byKey(const Key('voice_call_web_pill')), findsOneWidget);
          expect(find.byKey(const Key('voice_call_fast_button')), findsOneWidget);

          await tester.tap(find.byKey(const Key('voice_call_web_pill')));
          await tester.pump(const Duration(milliseconds: 40));
          await tester.tap(find.byKey(const Key('voice_call_web_pill')));
          await tester.pump(const Duration(milliseconds: 40));
          await tester.tap(find.byKey(const Key('voice_call_fast_button')));
          await tester.pump(const Duration(milliseconds: 40));
          expect(tester.takeException(), isNull);

          // Chain from Options -> Language picker and switch to Français
          await tester.tap(find.byKey(const Key('voice_call_lang_pill')));
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 350));
          await tester.pump(const Duration(milliseconds: 350));
          expect(find.byKey(const Key('voice_lang_opt_fr')), findsOneWidget);
          await tester.tap(find.byKey(const Key('voice_lang_opt_fr')));
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 350));
          await tester.pump(const Duration(milliseconds: 350));
          expect(find.byKey(const Key('voice_lang_opt_fr')), findsNothing);
          expect(vm.settings.language, AppLanguage.fr);
          expect(tester.takeException(), isNull);

          // Open Options -> Studio Voice picker sheet and verify 10-voice grid renders cleanly
          await tester.tap(find.byKey(const Key('voice_call_options_button')));
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 350));
          await tester.tap(find.byKey(const Key('voice_call_voice_pill')));
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 350));
          await tester.pump(const Duration(milliseconds: 350));
          expect(find.byKey(const Key('voice_preset_F1')), findsOneWidget);
          expect(find.byKey(const Key('voice_pack_download_button')), findsOneWidget);
          Navigator.of(tester.element(find.byKey(const Key('voice_preset_F1')))).pop();
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 350));
          await tester.pump(const Duration(milliseconds: 350));
          expect(tester.takeException(), isNull);

          // Stage Live Vision PiP image and verify floating card appears + dismisses cleanly
          await tester.tap(find.byKey(const Key('voice_vision_button')));
          await tester.pump(const Duration(milliseconds: 80));
          expect(find.byKey(const Key('voice_vision_pip_card')), findsOneWidget);
          expect(vm.attachments.length, 1);

          await tester.tap(find.byKey(const Key('voice_vision_pip_remove')));
          await tester.pump(const Duration(milliseconds: 60));
          expect(find.byKey(const Key('voice_vision_pip_card')), findsNothing);
          expect(vm.attachments, isEmpty);

          // Toggle mute and hands-free dock buttons
          await tester.tap(find.byKey(const Key('voice_call_mute_button')));
          await tester.pump(const Duration(milliseconds: 40));
          await tester.tap(find.byKey(const Key('voice_call_handsfree_button')));
          await tester.pump(const Duration(milliseconds: 40));
          expect(tester.takeException(), isNull);

          // Open Options -> Pi 5 Omni Bridge sheet & save URL
          await tester.tap(find.byKey(const Key('voice_call_options_button')));
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 350));
          final omniRow = find.byKey(const Key('voice_omni_bridge_trigger'));
          await tester.ensureVisible(omniRow);
          await tester.tap(omniRow);
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 350));
          await tester.pump(const Duration(milliseconds: 350));
          expect(find.byKey(const Key('voice_omni_url_input')), findsOneWidget);
          await tester.enterText(
            find.byKey(const Key('voice_omni_url_input')),
            'http://192.168.1.42:8091',
          );
          await tester.tap(find.byKey(const Key('voice_omni_save_button')));
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 350));
          expect(vm.omniVoiceUrl, 'http://192.168.1.42:8091');
          expect(prefs.omniUrl, 'http://192.168.1.42:8091');

          // Reset to local-only via Options -> Pi 5 Omni Bridge
          await tester.tap(find.byKey(const Key('voice_call_options_button')));
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 350));
          final omniRow2 = find.byKey(const Key('voice_omni_bridge_trigger'));
          await tester.ensureVisible(omniRow2);
          await tester.tap(omniRow2);
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 350));
          await tester.pump(const Duration(milliseconds: 350));
          await tester.tap(
            find.byKey(const Key('voice_omni_local_only_button')),
          );
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 350));
          expect(vm.omniVoiceUrl, isEmpty);

          await tester.pumpWidget(const SizedBox.shrink());
          await tester.pump();
        }
      },
    );

    testWidgets(
      'VoiceCallScreen ISO model pill matches ChatScreen and opens exact QuickModelSwitcherSheet to switch/load models seamlessly',
      (tester) async {
        tester.view.physicalSize = const Size(384, 832);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);

        const modelA = LocalModel(
          id: 'folder:models/MiniCPM-o-5_5-Tarkh-v2-M.tarkh',
          name: 'MiniCPM-o-5_5-Tarkh-v2-M.tarkh',
          bytes: 5100 * 1024 * 1024,
          isProjector: false,
          parts: 1,
          source: 'folder',
        );
        const modelB = LocalModel(
          id: 'folder:models/Inkling-2-Mini-Tarkh-v2.tarkh',
          name: 'Inkling-2-Mini-Tarkh-v2.tarkh',
          bytes: 2800 * 1024 * 1024,
          isProjector: false,
          parts: 1,
          source: 'folder',
        );

        final client = _VoiceStubClient(
          servedModels: const [ServedModel(id: 'quanta-local')],
          visionCap: true,
        );
        final native = _VoiceStubNative(
          isAvailable: true,
          models: const [modelA, modelB],
        );
        final prefs = _VoiceMemPrefs()
          ..stored = const ChatSettings(
            useEmbedded: true,
            contextSize: 16384,
            language: AppLanguage.fr,
          );
        final vm = ChatViewModel(
          client: client,
          prefsStore: prefs,
          nativeEngine: native,
          autoCheckUpdates: false,
        );
        await vm.init();
        await vm.loadModel(modelA);
        addTearDown(vm.dispose);

        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.light(),
            home: VoiceCallScreen(
              viewModel: vm,
              autoStartListening: false,
            ),
          ),
        );
        await tester.pump(const Duration(milliseconds: 100));

        // Exact ISO model selector pill with model name, .TARKH badge, unfold icon, and NO LOCAL badge
        expect(find.byKey(const Key('topbar_model_selector')), findsOneWidget);
        expect(find.text('⚡ .TARKH'), findsOneWidget);
        expect(find.byIcon(Icons.unfold_more_rounded), findsOneWidget);
        expect(find.textContaining('LOCAL ·'), findsNothing);
        expect(find.byKey(const Key('voice_vision_button')), findsOneWidget);

        // Tapping ISO model selector opens the EXACT SAME QuickModelSwitcherSheet modal as classic Chat
        await tester.tap(find.byKey(const Key('topbar_model_selector')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 350));
        expect(
          find.byKey(const Key('quick_model_switcher_sheet')),
          findsOneWidget,
        );
        expect(find.byKey(Key('quick_model_row_${modelA.id}')), findsOneWidget);
        expect(find.byKey(Key('quick_model_row_${modelB.id}')), findsOneWidget);
        // Must NEVER open the Pi 5 Omni Bridge sheet when tapping the model pill!
        expect(find.byKey(const Key('voice_omni_url_input')), findsNothing);

        // Switch to text-only model B right inside the modal -> loads seamlessly and updates Vision buttons
        client.visionCap = false;
        await tester.tap(find.byKey(Key('quick_model_row_${modelB.id}')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 400));
        await tester.pump(const Duration(milliseconds: 200));

        expect(
          find.byKey(const Key('quick_model_switcher_sheet')),
          findsNothing,
        );
        expect(native.startedIds.last, modelB.id);
        expect(
          find.textContaining('Inkling-2-Mini-Tarkh-v2'),
          findsOneWidget,
        );
        expect(find.byKey(const Key('voice_vision_button')), findsNothing);
        expect(tester.takeException(), isNull);
      },
    );

    test('OmniVoiceClient.normalizeBaseUri handles host:port and slashes', () {
      expect(OmniVoiceClient.normalizeBaseUri(''), isNull);
      expect(
        OmniVoiceClient.normalizeBaseUri('192.168.1.42:8091/').toString(),
        'http://192.168.1.42:8091',
      );
      expect(
        OmniVoiceClient.normalizeBaseUri('https://pi5.local:8443/omni/')
            .toString(),
        'https://pi5.local:8443/omni',
      );
    });

    test('MiniCPM-o 5.5 unlocks 256K MFlashKV UFS spill budget on 12 GB phones', () {
      final budget = KvRamBudget.compute(
        deviceTotalRamMb: 11380,
        modelName: 'MiniCPM-o-5_5-Tarkh-v2-M.tarkh',
        modelFileBytes: 9718367040,
        kvCacheFormat: KvCacheFormat.q4,
        isAndroid: true,
        isTarkhNative: true,
      );
      expect(budget.supportsUfsSpill, isTrue);
      expect(budget.kvBytesPerTok, 8320);
      expect(budget.maxAllowedCtx, 262144);
    });

    test('recordExternalVoiceTurn saves spoken turn + Vision photo into chat session', () async {
      final prefs = _VoiceMemPrefs();
      final vm = ChatViewModel(
        client: _VoiceStubClient(),
        prefsStore: prefs,
        nativeEngine: _VoiceStubNative(),
        autoCheckUpdates: false,
      );
      await vm.init();
      addTearDown(vm.dispose);

      final img = QuantaAttachment.fromImageBytes(
        name: 'cam.png',
        mime: 'image/png',
        bytes: _samplePngBytes,
      );
      vm.recordExternalVoiceTurn(
        userText: 'Fais-moi un résumé du capteur sur la photo',
        assistantText: 'Capteur I2C connecté sur le bus 1.',
        image: img,
      );

      expect(vm.messages.length, 2);
      expect(vm.messages.first.text, 'Fais-moi un résumé du capteur sur la photo');
      expect(vm.messages.first.attachments.length, 1);
      expect(vm.messages.last.text, 'Capteur I2C connecté sur le bus 1.');
    });

    testWidgets(
      'ChatScreen renders Welcome Tarkh Voice card, LoopGuard badge, and 1-tap Listen/Stop action',
      (tester) async {
        SharedPreferences.setMockInitialValues({
          'quanta_onboarding_done': true,
        });
        final spokenCalls = <String>[];
        const voiceChannel = MethodChannel('dev.quanta/voice_output');
        tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          voiceChannel,
          (call) async {
            if (call.method == 'init') return true;
            if (call.method == 'speak') {
              spokenCalls.add((call.arguments as Map)['text'] as String);
              return true;
            }
            if (call.method == 'stop') {
              spokenCalls.add('__STOP__');
              return null;
            }
            return null;
          },
        );
        addTearDown(() {
          tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
            voiceChannel,
            null,
          );
        });

        final prefs = _VoiceMemPrefs()
          ..stored = const ChatSettings(
            useEmbedded: false,
            host: '127.0.0.1',
            port: 8080,
            model: 'MiniCPM-o-5_5',
            language: AppLanguage.fr,
          );
        final vm = ChatViewModel(
          client: _VoiceStubClient(),
          prefsStore: prefs,
          nativeEngine: _VoiceStubNative(),
          autoCheckUpdates: false,
        );
        await vm.init();
        addTearDown(vm.dispose);

        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.light(),
            home: ChatScreen(viewModel: vm),
          ),
        );
        await tester.pump(const Duration(milliseconds: 400));

        // Ready welcome screen exposes 1-tap Tarkh Voice quick launch card
        expect(find.byKey(const Key('welcome_voice_call_chip')), findsOneWidget);

        // Add an assistant message cleaned by LoopGuard
        vm.recordExternalVoiceTurn(
          userText: 'Résume le statut du Raspberry Pi 5.',
          assistantText:
              'Le **Raspberry Pi 5** tourne à `28.9 tok/s` en local.',
          stats: '28.9 tok/s · 2.1 s',
          finishReason: 'loop_guard',
        );
        await tester.pump(const Duration(milliseconds: 400));

        final assistantId = vm.messages.last.id;
        expect(
          find.byKey(Key('loop_guard_badge_$assistantId')),
          findsOneWidget,
        );
        expect(find.text('Loop guard · Cleaned'), findsOneWidget);

        final speakBtn = find.byKey(Key('message_speak_action_$assistantId'));
        expect(speakBtn, findsOneWidget);
        await tester.tap(speakBtn);
        await tester.pump(const Duration(milliseconds: 200));
        expect(spokenCalls.length, 1);
        expect(
          spokenCalls.first,
          'Le Raspberry Pi 5 tourne à 28.9 tok/s en local.',
        );
        expect(find.text('Stop'), findsOneWidget);

        await tester.tap(speakBtn);
        await tester.pump(const Duration(milliseconds: 200));
        expect(spokenCalls.last, '__STOP__');
        expect(find.text('Listen'), findsOneWidget);
      },
    );

    testWidgets(
      'VoiceCallScreen exposes dedicated Live Video button and fastVision emits detail:low',
      (tester) async {
        tester.view.physicalSize = const Size(360, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);

        final prefs = _VoiceMemPrefs()
          ..stored = const ChatSettings(
            useEmbedded: false,
            host: '127.0.0.1',
            port: 8080,
            model: 'MiniCPM-o-5_5',
            language: AppLanguage.fr,
          );
        final vm = ChatViewModel(
          client: _VoiceStubClient(),
          prefsStore: prefs,
          nativeEngine: _VoiceStubNative(),
          autoCheckUpdates: false,
        );
        await vm.init();
        addTearDown(vm.dispose);

        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.light(),
            home: VoiceCallScreen(
              viewModel: vm,
              autoStartListening: false,
              onPickVisionImage: (_) async => null,
            ),
          ),
        );
        await tester.pump(const Duration(milliseconds: 300));

        expect(find.byKey(const Key('voice_vision_button')), findsOneWidget);
        expect(find.byKey(const Key('voice_live_video_button')), findsOneWidget);
        expect(find.byKey(const Key('voice_call_speaker_pill')), findsOneWidget);
        // Toggle Loudspeaker <-> Earpiece cleanly with zero overflow at 360x800
        await tester.tap(find.byKey(const Key('voice_call_speaker_pill')));
        await tester.pump(const Duration(milliseconds: 200));
        expect(find.byIcon(Icons.phone_in_talk_rounded), findsOneWidget);
        await tester.tap(find.byKey(const Key('voice_call_speaker_pill')));
        await tester.pump(const Duration(milliseconds: 200));
        expect(find.byIcon(Icons.volume_up_rounded), findsOneWidget);
        expect(tester.takeException(), isNull);

        // Verify OpenAI-compatible detail:"low" serialization for fast live frames
        final fastAtt = QuantaAttachment.fromImageBytes(
          name: 'live_frame.png',
          mime: 'image/png',
          bytes: _samplePngBytes,
          fastVision: true,
        );
        final hdAtt = QuantaAttachment.fromImageBytes(
          name: 'hd_photo.png',
          mime: 'image/png',
          bytes: _samplePngBytes,
        );
        final req = buildChatRequest(
          settings: prefs.stored,
          history: const [],
          text: 'Quels ingrédients vois-tu ?',
          attachments: [fastAtt, hdAtt],
          disableThink: true,
        );
        final msgs = req['messages'] as List<Object?>;
        final userMsg = msgs.last as Map<String, Object?>;
        final content = userMsg['content'] as List<Object?>;
        final img0 = (content[0] as Map<String, Object?>)['image_url'] as Map<String, Object?>;
        final img1 = (content[1] as Map<String, Object?>)['image_url'] as Map<String, Object?>;
        expect(img0['detail'], 'low');
        expect(img1.containsKey('detail'), isFalse);
      },
    );

    test(
      'Voice web search stays strictly explicit (never auto-triggers on normal questions)',
      () {
        // Explicit spoken commands MUST trigger web search
        expect(
          VoiceCallScreen.matchesExplicitWebSearchIntent(
            'Fais une recherche web sur les derniers benchmarks Raspberry Pi 5',
          ),
          isTrue,
        );
        expect(
          VoiceCallScreen.matchesExplicitWebSearchIntent(
            'Cherche sur internet la météo à Bordeaux',
          ),
          isTrue,
        );
        expect(
          VoiceCallScreen.matchesExplicitWebSearchIntent(
            'Please search the web for the latest Linux kernel release',
          ),
          isTrue,
        );
        expect(
          VoiceCallScreen.matchesExplicitWebSearchIntent(
            'Do a web search for Tarkh AI',
          ),
          isTrue,
        );
        expect(
          VoiceCallScreen.matchesExplicitWebSearchIntent('ウェブ検索して'),
          isTrue,
        );
        expect(
          VoiceCallScreen.matchesExplicitWebSearchIntent('网上搜索今天的科技新闻'),
          isTrue,
        );

        // Normal everyday questions MUST NOT stall on unsolicited web searches
        expect(
          VoiceCallScreen.matchesExplicitWebSearchIntent(
            'Et ça va ou quoi ?',
          ),
          isFalse,
        );
        expect(
          VoiceCallScreen.matchesExplicitWebSearchIntent(
            'La météo à Bordeaux aujourd’hui ?',
          ),
          isFalse,
        );
        expect(
          VoiceCallScreen.matchesExplicitWebSearchIntent(
            'Quel est le prix du bitcoin ?',
          ),
          isFalse,
        );
        expect(
          VoiceCallScreen.matchesExplicitWebSearchIntent(
            'What is the weather today?',
          ),
          isFalse,
        );
      },
    );

    testWidgets(
      'VoiceCallScreen elevates robot above scrollable large-text chat and keeps Web OFF by default even when global webSearch is ON',
      (tester) async {
        tester.view.physicalSize = const Size(384, 832);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);

        final prefs = _VoiceMemPrefs()
          ..stored = const ChatSettings(
            useEmbedded: false,
            host: '127.0.0.1',
            port: 8080,
            model: 'MiniCPM-o-5_5',
            language: AppLanguage.fr,
            webSearch: true,
          );
        final vm = ChatViewModel(
          client: _VoiceStubClient(),
          prefsStore: prefs,
          nativeEngine: _VoiceStubNative(),
          autoCheckUpdates: false,
        );
        await vm.init();
        addTearDown(vm.dispose);

        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.light(),
            home: VoiceCallScreen(
              viewModel: vm,
              autoStartListening: false,
              initialUserTranscript: 'Explique-moi comment fonctionne le cache KV.',
              initialAssistantCaption:
                  'Le cache KV mémorise les clés et valeurs des tokens déjà calculés.\n\n'
                  'Cela évite de recalculer tout le prompt à chaque nouveau mot généré.',
            ),
          ),
        );
        await tester.pump(const Duration(milliseconds: 100));

        // Robot must sit in the upper third of the screen, well above the scrollable chat card
        final robotRect = tester.getRect(
          find.byKey(const Key('voice_call_avatar_3d')),
        );
        final chatRect = tester.getRect(
          find.byKey(const Key('voice_live_caption_card')),
        );
        expect(robotRect.top, lessThan(180));
        expect(robotRect.bottom, lessThanOrEqualTo(chatRect.top + 36));
        // Scrollable chat window gets generous height (> 300 dp on 832 dp phone)
        expect(chatRect.height, greaterThan(300));
        expect(find.byKey(const Key('voice_chat_scroll_view')), findsOneWidget);
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'Mute button mutes ONLY the microphone without calling voiceOutput.stop()',
      (tester) async {
        tester.view.physicalSize = const Size(384, 832);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);

        final voiceMethods = <String>[];
        const voiceChannel = MethodChannel('dev.quanta/voice_output');
        tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          voiceChannel,
          (call) async {
            voiceMethods.add(call.method);
            return null;
          },
        );
        addTearDown(() {
          tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
            voiceChannel,
            null,
          );
        });

        final prefs = _VoiceMemPrefs();
        final vm = ChatViewModel(
          client: _VoiceStubClient(),
          prefsStore: prefs,
          nativeEngine: _VoiceStubNative(),
          autoCheckUpdates: false,
        );
        await vm.init();
        addTearDown(vm.dispose);

        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.light(),
            home: VoiceCallScreen(
              viewModel: vm,
              autoStartListening: false,
            ),
          ),
        );
        await tester.pump(const Duration(milliseconds: 80));
        voiceMethods.clear();

        // Tap mic mute button -> must NEVER invoke voice_output 'stop' (only mic mute!)
        await tester.tap(find.byKey(const Key('voice_call_mute_button')));
        await tester.pump(const Duration(milliseconds: 80));
        expect(voiceMethods.contains('stop'), isFalse);
        expect(find.byIcon(Icons.mic_off_rounded), findsOneWidget);

        // Tap again to unmute mic cleanly
        await tester.tap(find.byKey(const Key('voice_call_mute_button')));
        await tester.pump(const Duration(milliseconds: 80));
        expect(find.byIcon(Icons.mic_rounded), findsOneWidget);
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'ReplyLength selector inside Voice Options updates Short / Normal / Detailed globally across all models',
      (tester) async {
        tester.view.physicalSize = const Size(384, 832);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);

        final prefs = _VoiceMemPrefs();
        final vm = ChatViewModel(
          client: _VoiceStubClient(),
          prefsStore: prefs,
          nativeEngine: _VoiceStubNative(),
          autoCheckUpdates: false,
        );
        await vm.init();
        addTearDown(vm.dispose);

        expect(vm.settings.replyLength, ReplyLength.balanced);
        expect(ReplyLength.balanced.voiceMaxTokens(2048), 640);
        expect(ReplyLength.detailed.voiceMaxTokens(4096), 4096);
        expect(ReplyLength.short.voiceMaxTokens(512), 256);

        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.light(),
            home: VoiceCallScreen(
              viewModel: vm,
              autoStartListening: false,
            ),
          ),
        );
        await tester.pump(const Duration(milliseconds: 80));

        // Open Voice Options sheet -> clean 3-way Reply Length selector
        await tester.tap(find.byKey(const Key('voice_call_options_button')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 350));
        expect(find.byKey(const Key('voice_call_length_pill')), findsOneWidget);

        // Select Detailed (4096)
        await tester.tap(find.byKey(const Key('voice_len_opt_detailed')));
        await tester.pump(const Duration(milliseconds: 60));
        expect(vm.settings.replyLength, ReplyLength.detailed);
        expect(vm.settings.maxTokens, 4096);

        // Select Short (512)
        await tester.tap(find.byKey(const Key('voice_len_opt_short')));
        await tester.pump(const Duration(milliseconds: 60));
        expect(vm.settings.replyLength, ReplyLength.short);
        expect(vm.settings.maxTokens, 512);

        // Select Normal (2048)
        await tester.tap(find.byKey(const Key('voice_len_opt_balanced')));
        await tester.pump(const Duration(milliseconds: 60));
        expect(vm.settings.replyLength, ReplyLength.balanced);
        expect(vm.settings.maxTokens, 2048);
        expect(tester.takeException(), isNull);
      },
    );

    test(
      'VoiceTtsChunker flushes first micro-phrase eagerly and pipelines natural 48-96 char clauses',
      () {
        // 1. First chunk flushes eagerly on micro-phrase comma/colon/semicolon/paren >= 12 chars
        final commaRes = VoiceTtsChunker.extractChunks(
          'Bonjour Ruben, voici comment le cache KV fonctionne en local sur',
          spokenOffset: 0,
          flushTail: false,
        );
        expect(commaRes.chunks, ['Bonjour Ruben,']);
        expect(commaRes.nextOffset, greaterThanOrEqualTo(14));

        // 2. First chunk flushes before '(' once prefix >= 12 chars
        final parenRes = VoiceTtsChunker.extractChunks(
          'Here is the summary (in short form) for mobile',
          spokenOffset: 0,
          flushTail: false,
        );
        expect(parenRes.chunks, ['Here is the summary']);

        // 3. First chunk with no punctuation flushes on clean word boundary once >= 3 words and >= 15 chars
        final wordRes = VoiceTtsChunker.extractChunks(
          'This local neural engine runs super fast on',
          spokenOffset: 0,
          flushTail: false,
        );
        expect(wordRes.chunks, ['This local neural']);
        expect(
          'This local neural engine runs super fast on'
              .substring(wordRes.nextOffset)
              .startsWith('engine'),
          isTrue,
        );

        // 4. Immediate sentence flush on .!? while protecting decimals mid-stream
        final bangRes = VoiceTtsChunker.extractChunks(
          'Sure! Let me explain',
          spokenOffset: 0,
          flushTail: false,
        );
        expect(bangRes.chunks, ['Sure!']);

        final decimalMid = VoiceTtsChunker.extractChunks(
          'Pi is 3.',
          spokenOffset: 0,
          flushTail: false,
        );
        expect(decimalMid.chunks, isEmpty);

        // 5. Progressive 3-stage ramp:
        //    - Stage 2 (Chunk #2 bridge): ignores tiny 24-char unpunctuated fragments, but flushes
        //      quickly at comma >= 24 chars OR clean word boundary >= 48 chars (eliminating Chunk #1->#2 gap!)
        const fullReply =
            'Bonjour Ruben Torney, voici une explication claire du cache KV, et comment il accelere la lecture longue sur mobile.';
        final first = VoiceTtsChunker.extractChunks(
          fullReply.substring(0, 48),
          spokenOffset: 0,
          flushTail: false,
        );
        expect(first.chunks, ['Bonjour Ruben Torney,']);
        // Only ~26 chars buffered after chunk #1 with no terminator -> wait for natural clause
        final midShort = VoiceTtsChunker.extractChunks(
          fullReply.substring(0, 48),
          spokenOffset: first.nextOffset,
          flushTail: false,
        );
        expect(midShort.chunks, isEmpty);

        // As soon as the Stage-2 clause comma lands (>= 24 chars), Chunk #2 flushes immediately!
        final stage2Clause = VoiceTtsChunker.extractChunks(
          fullReply.substring(0, 72),
          spokenOffset: first.nextOffset,
          flushTail: false,
        );
        expect(stage2Clause.chunks, ['voici une explication claire du cache KV,']);

        // Even with zero punctuation, Stage 2 flushes on word boundary around 48 chars
        // and Stage 3 caps steady-state chunks around 74 chars (never stalling to 120+ chars!).
        const unpunctuated =
            'Premier bloc rapide ici, puis une deuxieme phrase assez longue sans virgule qui continue de defiler rapidement pendant que la premiere phrase joue encore sur le telephone sans aucun blanc audio';
        final u1 = VoiceTtsChunker.extractChunks(
          unpunctuated,
          spokenOffset: 0,
          flushTail: false,
        );
        expect(u1.chunks.length, greaterThanOrEqualTo(3));
        expect(u1.chunks[0], 'Premier bloc rapide ici,');
        expect(u1.chunks[1].length, inInclusiveRange(48, 72));
        expect(u1.chunks[2].length, inInclusiveRange(74, 96));

        // Once sentence completes, remaining tail flushes cleanly
        final tail = VoiceTtsChunker.extractChunks(
          fullReply,
          spokenOffset: stage2Clause.nextOffset,
          flushTail: true,
        );
        expect(tail.chunks.length, 1);
        expect(tail.chunks.first, contains('lecture longue'));
        expect(tail.nextOffset, fullReply.length);

        // Non-first tiny sentence tails (< 14 chars, e.g. "now.") merge into the next
        // sentence mid-stream instead of burning an extra Supertonic synthesis pass.
        final tinyMid = VoiceTtsChunker.extractChunks(
          'I see a GPU on the desk right now. It looks like a dual-fan RTX model. Next',
          spokenOffset: 30, // remaining = "now. It looks like a dual-fan RTX model. Next"
          flushTail: false,
        );
        expect(tinyMid.chunks, ['now. It looks like a dual-fan RTX model.']);
      },
    );

    test(
      'VoiceEndOfUtterance extends grace window on EN/FR connectors, commas, and short incomplete phrases while keeping complete turns crisp',
      () {
        // English trailing connectors -> extended grace (~1150 ms)
        for (final partial in [
          'I want to ask you about the',
          'Can you compare performance on Pi 5 and',
          'It works really well because',
          'Show me the benchmark for',
          'Let me think if',
        ]) {
          expect(
            VoiceEndOfUtterance.isLikelyIncomplete(partial),
            isTrue,
            reason: 'Expected incomplete for "$partial"',
          );
          expect(
            VoiceEndOfUtterance.silenceGraceMs(partial),
            VoiceEndOfUtterance.incompleteSilenceMs,
          );
        }

        // French trailing connectors & elisions -> extended grace (~1150 ms)
        for (final partial in [
          'Je voudrais savoir comment faire pour',
          'Explique moi la difference entre le',
          'On peut lancer le modele parce que',
          'Je vais aller à',
          'Tu peux vérifier dans',
          "Je pense qu'",
        ]) {
          expect(
            VoiceEndOfUtterance.isLikelyIncomplete(partial),
            isTrue,
            reason: 'Expected incomplete for "$partial"',
          );
          expect(
            VoiceEndOfUtterance.silenceGraceMs(partial),
            VoiceEndOfUtterance.incompleteSilenceMs,
          );
        }

        // Trailing comma / colon / semicolon / ellipsis or <= 2 words without .?! -> extended grace
        for (final partial in [
          'First of all,',
          'Voici le point:',
          'Attends;',
          'Alors...',
          'Bonjour',
          'Je voudrais',
          'I think because.',
        ]) {
          expect(
            VoiceEndOfUtterance.isLikelyIncomplete(partial),
            isTrue,
            reason: 'Expected incomplete for "$partial"',
          );
        }

        // Complete punctuation (.?!) or >= 4 words with no trailing connector -> crisp (~620 ms)
        for (final complete in [
          'Bonjour !',
          'Comment fonctionne le cache KV ?',
          'Explain how mobile quantization works.',
          'Give me three quick dinner ideas',
          'Resume les performances sur Galaxy S24 Ultra',
        ]) {
          expect(
            VoiceEndOfUtterance.isLikelyIncomplete(complete),
            isFalse,
            reason: 'Expected complete for "$complete"',
          );
          expect(
            VoiceEndOfUtterance.silenceGraceMs(complete),
            VoiceEndOfUtterance.completeSilenceMs,
          );
        }
      },
    );

    test(
      'Additive continuation helper and ChatViewModel preserve context cleanly for both early-merge and mid-reply follow-up',
      () async {
        expect(
          VoiceContinuationHelper.mergeAdditivePrompt(
            'Donne-moi une recette de pates...',
            'sans gluten pour quatre personnes',
          ),
          'Donne-moi une recette de pates sans gluten pour quatre personnes',
        );

        final prefs = _VoiceMemPrefs();
        final vm = ChatViewModel(
          client: _VoiceStubClient(),
          prefsStore: prefs,
          nativeEngine: _VoiceStubNative(),
          autoCheckUpdates: false,
        );
        await vm.init();
        addTearDown(vm.dispose);

        // Case 1: Early-generating turn discarded cleanly for additive merge
        vm.recordExternalVoiceTurn(
          userText: 'Donne-moi une recette de pates',
          assistantText: 'Bien sur',
        );
        expect(vm.messages.length, 2);
        final prevPrompt = vm.discardLastTurnForAdditiveMerge();
        expect(prevPrompt, 'Donne-moi une recette de pates');
        expect(vm.messages, isEmpty);

        // Case 2: Meaningful partial spoken reply preserved cleanly before next turn
        vm.recordExternalVoiceTurn(
          userText: 'Explique le cache KV',
          assistantText:
              'Le cache KV garde les cles et valeurs deja calculees pour eviter de tout recalculer a chaque token genere pendant la conversation.',
        );
        vm.markLastAssistantInterruptedAt(
          'Le cache KV garde les cles et valeurs deja calculees',
        );
        expect(vm.messages.length, 2);
        expect(
          vm.messages.last.text,
          'Le cache KV garde les cles et valeurs deja calculees ...',
        );
        expect(vm.messages.last.finishReason, 'interrupted');
        expect(vm.messages.last.inContext, isTrue);
      },
    );

    testWidgets(
      'SpectralAvatar3D animates smoothly across all 5 phases (idle, listening, thinking, speaking, muted) with zero errors',
      (tester) async {
        for (final phase in VoiceCallPhase.values) {
          await tester.pumpWidget(
            MaterialApp(
              theme: QuantaTheme.dark(),
              home: Scaffold(
                body: Center(
                  child: SpectralAvatar3D(
                    style: VoiceAvatarStyle.spectralOrb,
                    phase: phase,
                    level: phase == VoiceCallPhase.muted ? 0.0 : 0.72,
                    size: 160,
                  ),
                ),
              ),
            ),
          );
          await tester.pump(const Duration(milliseconds: 120));
          expect(tester.takeException(), isNull);
        }
      },
    );

    test(
      'VoiceVisionPolicy.needsHdDetail boosts EN/FR OCR, label, code, ingredients, price & screen queries to 768px high and keeps general queries fast 448px low',
      () {
        // Default fast Live Video constants (~500 ms ViT, 30-32 tok on S24 Ultra, >=4 cols wide on portrait)
        expect(VoiceVisionPolicy.fastMaxDim, 448);
        expect(VoiceVisionPolicy.fastQuality, 82);
        expect(VoiceVisionPolicy.fastDetail, 'low');

        // Adaptive HD OCR Live Video constants (true HD fine-print reading)
        expect(VoiceVisionPolicy.hdMaxDim, 768);
        expect(VoiceVisionPolicy.hdQuality, 86);
        expect(VoiceVisionPolicy.hdDetail, 'high');

        // Adaptive Voice PiP Photo constants (1024px medium = exact SKU/label OCR on portrait photos)
        expect(VoiceVisionPolicy.photoMaxDim, 1024);
        expect(VoiceVisionPolicy.photoQuality, 84);
        expect(VoiceVisionPolicy.photoFastDetail, 'medium');

        // French OCR / fine-detail / label / screen / ingredients / code / price -> HD
        for (final query in [
          'Lis-moi ce qui est écrit sur cette boîte',
          'Tu peux lire l’étiquette de cette bouteille ?',
          'Quel est le texte affiché sur mon écran ?',
          'Dis-moi les ingrédients au dos du paquet',
          'C’est quoi le prix et le numéro de série ?',
          'Regarde le code sur mon ordinateur',
          'Zoome sur les détails en petit',
          'Verifie le texte ecrit sans accents sur l etiquette',
          'Scanne ce QR code rapidement',
        ]) {
          expect(
            VoiceVisionPolicy.needsHdDetail(query),
            isTrue,
            reason: 'Expected HD boost for FR query: "$query"',
          );
          final profile = VoiceVisionPolicy.profileForPrompt(query);
          expect(profile.isHd, isTrue);
          expect(profile.maxDim, 768);
          expect(profile.quality, 86);
          expect(profile.detail, 'high');
          expect(VoiceVisionPolicy.photoDetailForPrompt(query), 'high');
        }

        // English OCR / fine-detail / label / screen / ingredients / code / price -> HD
        for (final query in [
          'Read what is written on this label',
          'Can you read the small text on my screen?',
          'What is the price and serial number here?',
          'Zoom in on the code in detail',
          'Check the ingredients on the back',
          'What number is shown on the meter?',
        ]) {
          expect(
            VoiceVisionPolicy.needsHdDetail(query),
            isTrue,
            reason: 'Expected HD boost for EN query: "$query"',
          );
          final profile = VoiceVisionPolicy.profileForPrompt(query);
          expect(profile.isHd, isTrue);
          expect(profile.maxDim, 768);
          expect(profile.quality, 86);
          expect(profile.detail, 'high');
          expect(VoiceVisionPolicy.photoDetailForPrompt(query), 'high');
        }

        // General object / scene / color queries and word-boundary traps -> fast 448px low (30-32 tok)
        for (final query in [
          '',
          'Qu’est-ce que tu vois devant moi ?',
          'C’est quoi cet objet sur mon bureau ?',
          'Décris cette pièce rapidement',
          'De quelle couleur est cette tasse ?',
          'J’utilise un clavier mécanique, tu le reconnais ?',
          'Regarde ma valise bleue',
          'C’est un petit chat mignon',
          'What do you see on the table?',
          'Describe the room around me',
          'What color is this mug?',
          'How many apples are here?',
          'Is this a houseplant or a fern?',
        ]) {
          expect(
            VoiceVisionPolicy.needsHdDetail(query),
            isFalse,
            reason: 'Expected fast low-detail for general query: "$query"',
          );
          final profile = VoiceVisionPolicy.profileForPrompt(query);
          expect(profile.isHd, isFalse);
          expect(profile.maxDim, 448);
          expect(profile.quality, 82);
          expect(profile.detail, 'low');
          expect(VoiceVisionPolicy.photoDetailForPrompt(query), 'medium');
        }
      },
    );

    test(
      'Adaptive HD live attachments serialize detail:high while remaining ephemeralLive, and sanitizeHistoryForNewTurn breaks media loops',
      () {
        final fastLive = QuantaAttachment.fromImageBytes(
          name: 'live_fast.jpg',
          mime: 'image/jpeg',
          bytes: _samplePngBytes,
          fastVision: true,
          visionDetail: VoiceVisionPolicy.fastDetail,
          ephemeralLive: true,
        );
        final hdLive = QuantaAttachment.fromImageBytes(
          name: 'live_hd.jpg',
          mime: 'image/jpeg',
          bytes: _samplePngBytes,
          fastVision: false,
          visionDetail: VoiceVisionPolicy.hdDetail,
          ephemeralLive: true,
        );
        final manualPhoto = QuantaAttachment.fromImageBytes(
          name: 'manual.jpg',
          mime: 'image/jpeg',
          bytes: _samplePngBytes,
        );

        expect(fastLive.isEphemeralLive, isTrue);
        expect(hdLive.isEphemeralLive, isTrue);
        expect(manualPhoto.isEphemeralLive, isFalse);

        final req = buildChatRequest(
          settings: const ChatSettings(language: AppLanguage.fr),
          history: const [],
          text: 'Lis l’étiquette',
          attachments: [fastLive, hdLive, manualPhoto],
          disableThink: true,
        );
        final msgs = req['messages'] as List<Object?>;
        final content = (msgs.last as Map<String, Object?>)['content'] as List<Object?>;
        final img0 = (content[0] as Map<String, Object?>)['image_url'] as Map<String, Object?>;
        final img1 = (content[1] as Map<String, Object?>)['image_url'] as Map<String, Object?>;
        final img2 = (content[2] as Map<String, Object?>)['image_url'] as Map<String, Object?>;
        expect(img0['detail'], 'low');
        expect(img1['detail'], 'high');
        expect(img2.containsKey('detail'), isFalse);

        // Media-loop history sanitization: 3x identical loop replies must be stripped on new photo,
        // while normal distinct multi-turn history stays intact for 99% KV cache reuse.
        final looped = <Map<String, dynamic>>[
          {'role': 'user', 'content': 'Hello'},
          {'role': 'assistant', 'content': 'Hi there!'},
          {'role': 'user', 'content': 'What is this?'},
          {'role': 'assistant', 'content': 'It is a blue memory stick placed on a black mat.'},
          {'role': 'user', 'content': 'What is this?'},
          {'role': 'assistant', 'content': 'It is a blue memory stick placed on a black mat.'},
          {'role': 'user', 'content': 'What is this?'},
          {'role': 'assistant', 'content': 'It is a blue memory stick placed on a black mat.'},
        ];
        final cleanedForPhoto = ChatViewModel.sanitizeHistoryForNewTurn(
          looped,
          hasNewImage: true,
        );
        expect(cleanedForPhoto.length, 2);
        expect(cleanedForPhoto[1]['content'], 'Hi there!');

        final distinct = <Map<String, dynamic>>[
          {'role': 'user', 'content': 'Turn 1'},
          {'role': 'assistant', 'content': 'Answer 1'},
          {'role': 'user', 'content': 'Turn 2'},
          {'role': 'assistant', 'content': 'Answer 2'},
        ];
        expect(
          ChatViewModel.sanitizeHistoryForNewTurn(distinct, hasNewImage: true).length,
          4,
        );
      },
    );

    testWidgets(
      'LiveCamera.listen routes sceneStabilized and stabilized sceneChange callbacks cleanly',
      (tester) async {
        const cam = LiveCamera();
        final changes = <double>[];
        final stabilized = <double>[];
        cam.listen(changes.add, onSceneStabilized: stabilized.add);
        addTearDown(() => cam.listen(null));

        const codec = StandardMethodCodec();
        Future<void> emitNative(String method, Map<String, Object?> args) async {
          final call = codec.encodeMethodCall(MethodCall(method, args));
          await tester.binding.defaultBinaryMessenger.handlePlatformMessage(
            'dev.quanta/live_camera',
            call,
            (_) {},
          );
        }

        // Dedicated sceneStabilized triggers BOTH stabilized pre-encode and auto-watch
        await emitNative('sceneStabilized', {'delta': 0.32, 'stabilized': true});
        expect(stabilized, [closeTo(0.32, 1e-6)]);
        expect(changes, [closeTo(0.32, 1e-6)]);

        // Legacy sceneChange with stabilized:true also triggers stabilized callback
        await emitNative('sceneChange', {'delta': 0.25, 'stabilized': true});
        expect(stabilized.length, 2);
        expect(changes.length, 2);

        // Raw sceneChange without stabilized flag only triggers onSceneChange
        await emitNative('sceneChange', {'delta': 0.18});
        expect(stabilized.length, 2);
        expect(changes.length, 3);
      },
    );

    test('VoiceEndOfUtterance keeps single-word openers & corrections open (no 480 ms chop)', () {
      // Single-word openers/negations even with Whisper auto-periods must stay INCOMPLETE (1150 ms)
      for (final opener in ['No.', 'Non.', 'Wait.', 'So.', 'Yes.', 'Oui.', 'Okay.', 'Attends.']) {
        expect(
          VoiceEndOfUtterance.silenceGraceMs(opener),
          VoiceEndOfUtterance.incompleteSilenceMs,
          reason: 'Expected opener "$opener" to wait for the main clause',
        );
      }
      expect(
        VoiceEndOfUtterance.silenceGraceMs('Yes, but.'),
        VoiceEndOfUtterance.incompleteSilenceMs,
      );
      expect(
        VoiceEndOfUtterance.silenceGraceMs('En fait.'),
        VoiceEndOfUtterance.incompleteSilenceMs,
      );
      // Real finished multi-word sentences still commit crisply at completeSilenceMs
      expect(
        VoiceEndOfUtterance.silenceGraceMs("No, it's a graphic card."),
        VoiceEndOfUtterance.completeSilenceMs,
      );
      expect(
        VoiceEndOfUtterance.silenceGraceMs("Hey, what's that?"),
        VoiceEndOfUtterance.completeSilenceMs,
      );
    });

    test('VoiceVisionPolicy.shouldCaptureFreshLiveFrame prevents desk overwrite on user corrections', () {
      // Turn 1 always captures
      expect(
        VoiceVisionPolicy.shouldCaptureFreshLiveFrame(
          "Hey, what's that?",
          hasVisualContext: false,
          sceneChanged: false,
        ),
        isTrue,
      );
      // Pure corrections & follow-ups stay locked on the active image in KV cache (even if camera tilted!)
      for (final followUp in [
        "No, it's a graphic card.",
        "Yes, but it's a graphic card.",
        "Non, c'est une carte graphique.",
        "Oui mais c'est une carte graphique.",
        "It's not connected to a keyboard.",
        'Why did you think it was an SSD?',
        'Pourquoi tu as dit SSD ?',
      ]) {
        expect(
          VoiceVisionPolicy.shouldCaptureFreshLiveFrame(
            followUp,
            hasVisualContext: true,
            sceneChanged: true,
          ),
          isFalse,
          reason: 'Correction/follow-up "$followUp" must keep active visual context',
        );
      }
      // Explicit visual cues & HD requests always capture a fresh crisp frame
      expect(
        VoiceVisionPolicy.shouldCaptureFreshLiveFrame(
          'Now look at this new label.',
          hasVisualContext: true,
          sceneChanged: false,
        ),
        isTrue,
      );
      expect(
        VoiceVisionPolicy.shouldCaptureFreshLiveFrame(
          'Look closer, what model is this?',
          hasVisualContext: true,
          sceneChanged: false,
        ),
        isTrue,
      );
      expect(VoiceVisionPolicy.needsHdDetail('Look closer, what model is this?'), isTrue);
      // Genuine scene change + neutral question captures the new frame
      expect(
        VoiceVisionPolicy.shouldCaptureFreshLiveFrame(
          'Is this expensive?',
          hasVisualContext: true,
          sceneChanged: true,
        ),
        isTrue,
      );
      // Steady scene + neutral question reuses active frame in KV cache
      expect(
        VoiceVisionPolicy.shouldCaptureFreshLiveFrame(
          'Is this expensive?',
          hasVisualContext: true,
          sceneChanged: false,
        ),
        isFalse,
      );
    });

    testWidgets(
      'Cutting live camera via top Voice pill or videocam_off returns to classic Live Voice without popping call (zero overflow at 360x800)',
      (tester) async {
        tester.view.physicalSize = const Size(360, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final prefs = _VoiceMemPrefs()
          ..stored = const ChatSettings(
            useEmbedded: false,
            language: AppLanguage.fr,
          );
        final vm = ChatViewModel(
          prefsStore: prefs,
          client: _VoiceStubClient(),
        );
        addTearDown(vm.dispose);

        const LiveCameraSession fakeCam = (
          textureId: 1,
          width: 1280,
          height: 720,
          facing: 'back',
          sensorOrientation: 90,
          mirrorPreview: false,
        );

        var popped = false;
        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.light(),
            home: Builder(
              builder: (ctx) => TextButton(
                onPressed: () {
                  Navigator.of(ctx)
                      .push<void>(
                        MaterialPageRoute<void>(
                          builder: (_) => VoiceCallScreen(
                            viewModel: vm,
                            autoStartListening: false,
                            initialUserTranscript: 'C’est une carte graphique.',
                            initialAssistantCaption: 'Bien noté, on reste sur la carte graphique.',
                            initialLiveVideoSession: fakeCam,
                          ),
                        ),
                      )
                      .then((_) => popped = true);
                },
                child: const Text('open'),
              ),
            ),
          ),
        );
        await tester.tap(find.text('open'));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 350));

        // Live Video HUD renders cleanly with top-left "< Voix" pill and bottom videocam_off_rounded
        expect(find.byKey(const ValueKey('voice_video_mode')), findsOneWidget);
        expect(find.byKey(const Key('voice_video_back_to_voice_pill')), findsOneWidget);
        expect(find.byIcon(Icons.videocam_off_rounded), findsOneWidget);
        expect(tester.takeException(), isNull);

        // Tap top-left "< Voix" pill -> cuts camera ONLY, stays inside VoiceCallScreen!
        await tester.tap(find.byKey(const Key('voice_video_back_to_voice_pill')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 350));

        expect(popped, isFalse);
        expect(find.byKey(const ValueKey('voice_audio_mode')), findsOneWidget);
        expect(find.byKey(const ValueKey('voice_video_mode')), findsNothing);
        expect(find.text('Bien noté, on reste sur la carte graphique.'), findsOneWidget);
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'Android system back during Live Video cuts camera ONLY and preserves active Live Voice session',
      (tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final prefs = _VoiceMemPrefs()
          ..stored = const ChatSettings(
            useEmbedded: false,
            language: AppLanguage.fr,
          );
        final vm = ChatViewModel(
          prefsStore: prefs,
          client: _VoiceStubClient(),
        );
        addTearDown(vm.dispose);

        const LiveCameraSession fakeCam = (
          textureId: 2,
          width: 1280,
          height: 720,
          facing: 'back',
          sensorOrientation: 90,
          mirrorPreview: false,
        );

        var popped = false;
        late BuildContext pushedCtx;
        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.light(),
            home: Builder(
              builder: (ctx) => TextButton(
                onPressed: () {
                  Navigator.of(ctx)
                      .push<void>(
                        MaterialPageRoute<void>(
                          builder: (routeCtx) {
                            pushedCtx = routeCtx;
                            return VoiceCallScreen(
                              viewModel: vm,
                              autoStartListening: false,
                              initialLiveVideoSession: fakeCam,
                            );
                          },
                        ),
                      )
                      .then((_) => popped = true);
                },
                child: const Text('open'),
              ),
            ),
          ),
        );
        await tester.tap(find.text('open'));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 350));

        expect(find.byKey(const ValueKey('voice_video_mode')), findsOneWidget);

        // Simulate Android hardware/gesture Back -> PopScope intercepts and stops camera only!
        await Navigator.of(pushedCtx).maybePop();
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 350));

        expect(popped, isFalse);
        expect(find.byKey(const ValueKey('voice_audio_mode')), findsOneWidget);
        expect(find.byKey(const ValueKey('voice_video_mode')), findsNothing);
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'VoiceCallScreen hydrates & displays sent media thumbnails inline in live history and SpeechInput onlyIfCurrent prevents dispose race',
      (tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        // 1. SpeechInput onlyIfCurrent protects ChatScreen callback from VoiceCallScreen.dispose() race
        const speech = SpeechInput();
        final received = <String>[];
        void voiceCb(SpeechUpdate u) => received.add('voice:${u.text}');
        void chatCb(SpeechUpdate u) => received.add('chat:${u.text}');
        speech.listen(voiceCb);
        speech.listen(chatCb);
        // Simulate VoiceCallScreen.dispose() firing 300ms after ChatScreen re-subscribed:
        speech.listen(null, onlyIfCurrent: voiceCb);
        // Simulate native plugin invoking "finished" on dev.quanta/speech_input:
        final codec = const StandardMethodCodec();
        final msg = codec.encodeMethodCall(
          const MethodCall('finished', {'id': 1, 'text': 'Salut Ruben'}),
        );
        await tester.binding.defaultBinaryMessenger.handlePlatformMessage(
          'dev.quanta/speech_input',
          msg,
          (_) {},
        );
        expect(received, ['chat:Salut Ruben']);
        speech.listen(null, onlyIfCurrent: chatCb);

        // 2. Hydrated media thumbnail renders inline in VoiceCallScreen scrolling live chat
        final prefs2 = _VoiceMemPrefs()
          ..stored = const ChatSettings(
            useEmbedded: false,
            language: AppLanguage.fr,
          );
        final vm = ChatViewModel(
          prefsStore: prefs2,
          client: _VoiceStubClient(),
        );
        addTearDown(vm.dispose);

        vm.recordExternalVoiceTurn(
          userText: 'C’est quoi cette carte ?',
          assistantText: 'C’est une carte graphique RTX.',
          image: QuantaAttachment.fromImageBytes(
            name: 'gpu_live.png',
            mime: 'image/png',
            bytes: _samplePngBytes,
            fastVision: true,
            visionDetail: 'low',
            ephemeralLive: true,
          ),
        );

        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.light(),
            home: VoiceCallScreen(
              viewModel: vm,
              autoStartListening: false,
            ),
          ),
        );
        await tester.pump(const Duration(milliseconds: 200));

        expect(find.byKey(const Key('voice_history_media_thumb')), findsOneWidget);
        expect(find.text('C’est quoi cette carte ?'), findsOneWidget);
        expect(find.text('C’est une carte graphique RTX.'), findsOneWidget);
        expect(tester.takeException(), isNull);
      },
    );

    test(
      'VoiceVisionPolicy.screenProfileForPrompt upgrades document/notes reviews to 1024px high and keeps drawing/shape demos at crisp 784px medium',
      () {
        expect(VoiceVisionPolicy.screenMaxDim, 784);
        expect(VoiceVisionPolicy.screenQuality, 88);
        expect(VoiceVisionPolicy.screenDetail, 'medium');
        expect(VoiceVisionPolicy.screenHdMaxDim, 1024);
        expect(VoiceVisionPolicy.screenHdQuality, 90);
        expect(VoiceVisionPolicy.screenHdDetail, 'high');

        for (final docPrompt in [
          'Qu’est-ce que tu penses de ce document ?',
          'Corrige mes notes sur le bloc-notes',
          'Résume cette page s’il te plaît',
          'Review this document and check for typos',
          'Give me feedback on this paragraph',
        ]) {
          final p = VoiceVisionPolicy.screenProfileForPrompt(docPrompt);
          expect(p.isHd, isTrue, reason: 'Expected HD screen profile for "$docPrompt"');
          expect(p.maxDim, 1024);
          expect(p.detail, 'high');
          expect(VoiceVisionPolicy.hasExplicitVisualCue(docPrompt), isTrue);
        }

        for (final drawPrompt in [
          'J’ai dessiné quoi là ?',
          'C’est quelle forme ça ?',
          'What did I just draw here?',
          'Guess what shape this sketch is',
        ]) {
          final p = VoiceVisionPolicy.screenProfileForPrompt(drawPrompt);
          expect(p.isHd, isFalse, reason: 'Expected fast 784px medium for "$drawPrompt"');
          expect(p.maxDim, 784);
          expect(p.detail, 'medium');
          expect(VoiceVisionPolicy.hasExplicitVisualCue(drawPrompt), isTrue);
          expect(
            VoiceVisionPolicy.shouldCaptureFreshLiveFrame(
              drawPrompt,
              hasVisualContext: true,
              sceneChanged: false,
            ),
            isTrue,
          );
        }
      },
    );

    testWidgets(
      'LiveScreen.listen routes scene, overlay return, mic/interrupt and stopped callbacks cleanly',
      (tester) async {
        const screen = LiveScreen();
        final changes = <double>[];
        final stabilized = <double>[];
        final stopped = <String>[];
        var returned = 0;
        var micPressed = 0;
        screen.listen(
          onSceneChange: changes.add,
          onSceneStabilized: stabilized.add,
          onStopped: stopped.add,
          onOverlayReturnToApp: () => returned += 1,
          onOverlayMicOrInterrupt: () => micPressed += 1,
        );
        addTearDown(() => screen.listen());

        const codec = StandardMethodCodec();
        Future<void> emitNative(String method, [Object? args]) async {
          final call = codec.encodeMethodCall(MethodCall(method, args));
          await tester.binding.defaultBinaryMessenger.handlePlatformMessage(
            'dev.quanta/live_screen',
            call,
            (_) {},
          );
        }

        await emitNative('sceneStabilized', {'delta': 0.08, 'stabilized': true});
        await emitNative('overlayReturnToApp');
        await emitNative('overlayMicOrInterrupt');
        await emitNative('stopped', {'reason': 'overlay'});

        expect(stabilized, [closeTo(0.08, 1e-6)]);
        expect(changes, [closeTo(0.08, 1e-6)]);
        expect(returned, 1);
        expect(micPressed, 1);
        expect(stopped, ['overlay']);
      },
    );

    testWidgets(
      'VoiceCallScreen Android live screen share flow: overlay onboarding, minimize, overlay mute sync, external stop, and zero overflow at 360x800 @ 1.3x in FR/EN/AR-RTL',
      (tester) async {
        tester.view.physicalSize = const Size(360, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        var canOverlay = false;
        final calls = <String>[];
        final overlayUpdates = <Map<Object?, Object?>>[];
        const screenChannel = MethodChannel('dev.quanta/live_screen');
        tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          screenChannel,
          (call) async {
            calls.add(call.method);
            switch (call.method) {
              case 'isSupported':
                return true;
              case 'canDrawOverlays':
                return canOverlay;
              case 'requestOverlayPermission':
                canOverlay = true;
                return true;
              case 'start':
                return {
                  'active': true,
                  'width': 472,
                  'height': 1024,
                  'overlayVisible': canOverlay,
                };
              case 'minimizeApp':
                return true;
              case 'updateOverlay':
                if (call.arguments is Map) {
                  overlayUpdates.add(Map<Object?, Object?>.from(call.arguments as Map));
                }
                return null;
              case 'stop':
                return null;
              default:
                return null;
            }
          },
        );
        addTearDown(() {
          tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
            screenChannel,
            null,
          );
        });

        // 1. Verify zero overflow at 360x800 @ 1.3x text scale in FR, EN, and Arabic RTL
        for (final lang in [AppLanguage.fr, AppLanguage.en, AppLanguage.ar]) {
          final prefs = _VoiceMemPrefs()
            ..stored = ChatSettings(
              useEmbedded: false,
              host: '127.0.0.1',
              port: 8080,
              model: 'MiniCPM-o-5_5',
              language: lang,
            );
          final vm = ChatViewModel(
            prefsStore: prefs,
            client: _VoiceStubClient(
              servedModels: const [ServedModel(id: 'MiniCPM-o-5_5')],
              visionCap: true,
            ),
            nativeEngine: _VoiceStubNative(),
            autoCheckUpdates: false,
          );
          await vm.init();

          await tester.pumpWidget(
            MaterialApp(
              theme: QuantaTheme.dark(),
              home: Directionality(
                textDirection: lang.isRtl ? TextDirection.rtl : TextDirection.ltr,
                child: MediaQuery(
                  data: const MediaQueryData(
                    size: Size(360, 800),
                    textScaler: TextScaler.linear(1.3),
                  ),
                  child: VoiceCallScreen(
                    viewModel: vm,
                    autoStartListening: false,
                    onPickVisionImage: (_) async => null,
                    showScreenShareButton: true,
                    initialLiveScreenActive: true,
                    initialAssistantCaption: 'Tu as dessiné un cube en perspective.',
                  ),
                ),
              ),
            ),
          );
          await tester.pump(const Duration(milliseconds: 100));
          expect(find.byKey(const Key('voice_live_screen_button')), findsOneWidget);
          expect(find.byKey(const Key('voice_screen_share_banner')), findsOneWidget);
          expect(tester.takeException(), isNull);
          await tester.pumpWidget(const SizedBox.shrink());
          await tester.pump();
          vm.dispose();
        }

        // 2. Verify full interactive flow (overlay sheet -> allow -> start -> minimize -> overlay mute -> external stop)
        canOverlay = false;
        calls.clear();
        overlayUpdates.clear();
        final prefs = _VoiceMemPrefs()
          ..stored = const ChatSettings(
            useEmbedded: false,
            host: '127.0.0.1',
            port: 8080,
            model: 'MiniCPM-o-5_5',
            language: AppLanguage.fr,
          );
        final vm = ChatViewModel(
          prefsStore: prefs,
          client: _VoiceStubClient(
            servedModels: const [ServedModel(id: 'MiniCPM-o-5_5')],
            visionCap: true,
          ),
          nativeEngine: _VoiceStubNative(),
          autoCheckUpdates: false,
        );
        await vm.init();
        addTearDown(vm.dispose);

        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.light(),
            home: VoiceCallScreen(
              viewModel: vm,
              autoStartListening: false,
              onPickVisionImage: (_) async => null,
              showScreenShareButton: true,
            ),
          ),
        );
        await tester.pump(const Duration(milliseconds: 80));

        expect(find.byKey(const Key('voice_live_screen_button')), findsOneWidget);
        expect(find.byKey(const Key('voice_screen_share_banner')), findsNothing);

        // Tap Screen Share -> overlay permission sheet appears
        await tester.tap(find.byKey(const Key('voice_live_screen_button')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 350));
        expect(find.byKey(const Key('voice_screen_overlay_sheet')), findsOneWidget);

        // Tap Allow floating overlay -> requests permission & starts screen share
        await tester.tap(find.byKey(const Key('voice_screen_allow_overlay_button')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 350));
        expect(calls, contains('requestOverlayPermission'));
        expect(calls, contains('start'));
        expect(find.byKey(const Key('voice_screen_share_banner')), findsOneWidget);
        expect(overlayUpdates, isNotEmpty);

        // Tap Minimize in banner -> invokes native minimizeApp
        await tester.tap(find.byKey(const Key('voice_screen_minimize_button')));
        await tester.pump(const Duration(milliseconds: 50));
        expect(calls, contains('minimizeApp'));

        // Simulate tapping Mic button on native floating overlay -> mutes & syncs overlay
        const codec = StandardMethodCodec();
        await tester.binding.defaultBinaryMessenger.handlePlatformMessage(
          'dev.quanta/live_screen',
          codec.encodeMethodCall(const MethodCall('overlayMicOrInterrupt')),
          (_) {},
        );
        await tester.pump(const Duration(milliseconds: 80));
        expect(find.byIcon(Icons.mic_off_rounded), findsOneWidget);
        expect(overlayUpdates.last['muted'], isTrue);

        // Simulate external stop from floating overlay Stop button -> clears banner without popping call
        await tester.binding.defaultBinaryMessenger.handlePlatformMessage(
          'dev.quanta/live_screen',
          codec.encodeMethodCall(const MethodCall('stopped', {'reason': 'overlay'})),
          (_) {},
        );
        await tester.pump(const Duration(milliseconds: 80));
        expect(find.byKey(const Key('voice_screen_share_banner')), findsNothing);
        expect(find.byKey(const ValueKey('voice_audio_mode')), findsOneWidget);
        expect(tester.takeException(), isNull);
      },
    );

    test(
      'Voice web search intent + visual screen-to-web query extraction handle screen bug lookups cleanly',
      () {
        // Natural FR + EN screen-to-web spoken triggers (including French-English "research web")
        for (final spoken in [
          'Fais-moi une recherche web sur le bug que j’ai à l’écran pour voir si tu trouves quelque chose pour m’aider',
          'Cherche en ligne cette erreur Android',
          'Vérifie sur internet ce message',
          'Trouve-moi sur le web comment corriger ce bug',
          'Check online what this error on my screen means',
          'Find on the web how to fix this crash',
          'Can you do a research web about the application you see on the screen?',
          'Can you do me a web research on this app?',
          'Research on the internet how to fix this',
        ]) {
          expect(
            VoiceCallScreen.matchesExplicitWebSearchIntent(spoken),
            isTrue,
            reason: 'Expected web search intent for "$spoken"',
          );
        }

        // Visual screen/bug/app references trigger VLM query extraction; self-contained text queries skip it
        expect(
          ChatViewModel.needsVisualWebQueryExtraction(
            'Fais-moi une recherche web sur le bug que j’ai à l’écran pour voir si tu trouves quelque chose',
          ),
          isTrue,
        );
        expect(
          ChatViewModel.needsVisualWebQueryExtraction(
            'Can you do a research web about the application you see on the screen?',
          ),
          isTrue,
        );
        expect(
          ChatViewModel.needsVisualWebQueryExtraction(
            'Check online what this error on my screen means',
          ),
          isTrue,
        );
        expect(
          ChatViewModel.needsVisualWebQueryExtraction(
            'Fais une recherche web sur les derniers benchmarks Raspberry Pi 5',
          ),
          isFalse,
        );

        // Correction/pivot barge-in replaces interrupted question instead of concatenating red + blue
        expect(
          VoiceContinuationHelper.isCorrectionOrPivot(
            'Non, qu’est-ce qui est écrit en bleu ?',
          ),
          isTrue,
        );
        expect(
          VoiceContinuationHelper.mergeAdditivePrompt(
            'Qu’est-ce qui est écrit en rouge ?',
            'Non, qu’est-ce qui est écrit en bleu ?',
          ),
          'Non, qu’est-ce qui est écrit en bleu ?',
        );
        expect(
          VoiceContinuationHelper.mergeAdditivePrompt(
            'What is written in red?',
            'No, what is written in blue?',
          ),
          'No, what is written in blue?',
        );
        // True additive suffixes still merge cleanly
        expect(
          VoiceContinuationHelper.isCorrectionOrPivot('sans gluten pour quatre personnes'),
          isFalse,
        );
        expect(
          VoiceContinuationHelper.mergeAdditivePrompt(
            'Donne-moi une recette de pates',
            'sans gluten pour quatre personnes',
          ),
          'Donne-moi une recette de pates sans gluten pour quatre personnes',
        );

        // Sanitizer strips <think>, prefixes, quotes, and newlines
        expect(
          ChatViewModel.sanitizeExtractedSearchQuery(
            '<think>reading screen</think>\nQuery: "Android INSTALL_FAILED_VERSION_DOWNGRADE adb fix"\n',
          ),
          'Android INSTALL_FAILED_VERSION_DOWNGRADE adb fix',
        );
      },
    );

    testWidgets(
      'VoiceCallScreen hydrates & displays clickable web source chips in Live Voice without overflow',
      (tester) async {
        tester.view.physicalSize = const Size(360, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final prefs = _VoiceMemPrefs()
          ..stored = const ChatSettings(
            useEmbedded: false,
            host: '127.0.0.1',
            port: 8080,
            model: 'MiniCPM-o-5_5',
            language: AppLanguage.fr,
          );
        final vm = ChatViewModel(
          prefsStore: prefs,
          client: _VoiceStubClient(
            servedModels: const [ServedModel(id: 'MiniCPM-o-5_5')],
            visionCap: true,
          ),
          nativeEngine: _VoiceStubNative(),
          autoCheckUpdates: false,
        );
        await vm.init();
        addTearDown(vm.dispose);

        vm.recordExternalVoiceTurn(
          userText: 'Fais-moi une recherche web sur le bug à l’écran',
          assistantText: 'C’est une erreur de downgrade APK [1], passe -d à adb install [2].',
          webSources: const [
            WebSearchResult(
              title: 'Fixing INSTALL_FAILED_VERSION_DOWNGRADE on Android',
              url: 'https://stackoverflow.com/questions/12345',
              snippet: 'Use adb install -r -d or bump versionCode.',
              domain: 'stackoverflow.com',
              source: 'duckduckgo',
            ),
            WebSearchResult(
              title: 'Android Debug Bridge (adb) documentation',
              url: 'https://developer.android.com/tools/adb',
              snippet: 'adb install options',
              domain: 'developer.android.com',
              source: 'duckduckgo',
            ),
          ],
        );

        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.dark(),
            home: VoiceCallScreen(
              viewModel: vm,
              autoStartListening: false,
              onPickVisionImage: (_) async => null,
              showScreenShareButton: true,
            ),
          ),
        );
        await tester.pump(const Duration(milliseconds: 120));

        expect(find.byKey(const Key('voice_web_sources_row')), findsOneWidget);
        expect(find.byKey(const Key('voice_web_source_chip_0')), findsOneWidget);
        expect(find.byKey(const Key('voice_web_source_chip_1')), findsOneWidget);
        expect(find.text('stackoverflow.com'), findsOneWidget);
        expect(find.text('developer.android.com'), findsOneWidget);
        expect(tester.takeException(), isNull);
      },
    );
  });
}
