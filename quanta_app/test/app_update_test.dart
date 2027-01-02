import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:material_ui/material_ui.dart';
import 'package:quanta_app/data/services/app_update_service.dart';
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/data/services/native_engine.dart';
import 'package:quanta_app/data/services/prefs_store.dart';
import 'package:quanta_app/domain/models/app_changelog.dart';
import 'package:quanta_app/domain/models/app_language.dart';
import 'package:quanta_app/domain/models/app_update_info.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:quanta_app/domain/models/exposure_policy.dart';
import 'package:quanta_app/main.dart';
import 'package:quanta_app/ui/core/quanta_theme.dart';
import 'package:quanta_app/ui/features/chat/chat_view_model.dart';
import 'package:quanta_app/ui/features/models/engine_sheet.dart';
import 'package:shared_preferences/shared_preferences.dart';

const _kValidSha256 =
    '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef';

Map<String, dynamic> _sampleReleaseJson({
  String tagName = 'v2.3.0',
  String name = 'Tarkh v2.3.0',
  String body = '## Highlights\n- In-app GitHub release updates\n- Faster speculative decoding',
  String apkName = 'Tarkh-v2.3.0-arm64.apk',
  String? apkUrl,
  bool includeSha256Sums = true,
  bool draft = false,
}) {
  final effectiveApkUrl =
      apkUrl ??
      'https://github.com/RubenTorney/tarkh/releases/download/$tagName/$apkName';
  return {
    'tag_name': tagName,
    'name': name,
    'draft': draft,
    'body': body,
    'html_url': 'https://github.com/RubenTorney/tarkh/releases/tag/$tagName',
    'published_at': '2026-12-20T12:00:00Z',
    'assets': [
      {
        'name': 'Tarkh-$tagName-macos-arm64.dmg',
        'size': 42000000,
        'browser_download_url':
            'https://github.com/RubenTorney/tarkh/releases/download/$tagName/Tarkh-$tagName-macos-arm64.dmg',
      },
      {
        'name': 'Tarkh-$tagName-x86_64.apk',
        'size': 31000000,
        'browser_download_url':
            'https://github.com/RubenTorney/tarkh/releases/download/$tagName/Tarkh-$tagName-x86_64.apk',
      },
      {
        'name': apkName,
        'size': 38500000,
        'browser_download_url': effectiveApkUrl,
      },
      if (includeSha256Sums)
        {
          'name': 'SHA256SUMS.txt',
          'size': 256,
          'browser_download_url':
              'https://github.com/RubenTorney/tarkh/releases/download/$tagName/SHA256SUMS.txt',
        },
    ],
  };
}

class _FakePrefsStore extends PrefsStore {
  _FakePrefsStore([ChatSettings? initial])
    : _settings = initial ?? const ChatSettings();

  ChatSettings _settings;
  String? dismissedVersion;

  @override
  Future<ChatSettings> load() async => _settings;

  @override
  Future<void> save(ChatSettings settings) async {
    _settings = settings;
  }

  @override
  Future<String?> loadDismissedUpdateVersion() async => dismissedVersion;

  @override
  Future<void> saveDismissedUpdateVersion(String? version) async {
    dismissedVersion = version;
  }
}

class _StubLlamaClient extends LlamaClient {
  @override
  Future<List<ServedModel>> fetchModels(
    ExposurePolicy policy,
    String apiKey, {
    Duration timeout = const Duration(seconds: 6),
  }) async => const [];

  @override
  Future<LlamaCapabilities?> fetchLlamaCapabilities(
    ExposurePolicy policy,
    String apiKey,
  ) async => null;
}

class _StubUpdateNativeEngine extends NativeEngine {
  _StubUpdateNativeEngine({
    this.isAvailable = true,
    this.versionName = '2.2.2',
    this.versionCode = 20202,
    this.installOutcome,
  });

  final bool isAvailable;
  final String versionName;
  final int versionCode;
  AppUpdateDownloadState? installOutcome;

  ValueChanged<AppUpdateDownloadState>? progressListener;
  final List<String> openedUrls = [];
  final List<({String apkUrl, String fileName, String? expectedSha256})>
  installCalls = [];
  int cancelCalls = 0;

  @override
  Future<bool> available() async => isAvailable;

  @override
  Future<String?> chatDirectory() async => null;

  @override
  Future<void> setLanguage(AppLanguage language) async {}

  @override
  Future<List<LocalModel>> list() async => const [];

  @override
  Future<RemoteBridgeStatus> bridgeStatus() async => const RemoteBridgeStatus();

  @override
  Future<RemoteBridgeStatus> setAutoUnloadOnExit(bool enabled) async =>
      const RemoteBridgeStatus();

  @override
  Future<EngineMemory> memory() async => const MemorySnapshot(
    available: 6 * 1024 * 1024 * 1024,
    total: 12 * 1024 * 1024 * 1024,
    loaded: false,
    optimized: true,
  );

  @override
  Future<StorageStats?> storageStats() async => null;

  @override
  Future<({String versionName, int versionCode})?> getAppVersion() async => (
    versionName: versionName,
    versionCode: versionCode,
  );

  @override
  void onUpdateDownloadProgress(
    ValueChanged<AppUpdateDownloadState>? listener,
  ) {
    progressListener = listener;
  }

  @override
  Future<AppUpdateDownloadState?> downloadAndInstallUpdate({
    required String apkUrl,
    required String fileName,
    String? expectedSha256,
  }) async {
    installCalls.add((
      apkUrl: apkUrl,
      fileName: fileName,
      expectedSha256: expectedSha256,
    ));
    return installOutcome ??
        AppUpdateDownloadState(
          phase: AppUpdateDownloadPhase.installing,
          downloadedBytes: 38500000,
          totalBytes: 38500000,
          fraction: 1.0,
          fileName: fileName,
          sha256: expectedSha256,
          verified: expectedSha256 != null,
          message: 'Android installer opened.',
        );
  }

  @override
  Future<bool> cancelUpdateDownload() async {
    cancelCalls++;
    return true;
  }

  @override
  Future<bool> openUrl(String url) async {
    openedUrls.add(url);
    return true;
  }
}

void main() {
  setUp(() {
    SharedPreferences.setMockInitialValues({});
  });

  group('SemVer parser and comparator', () {
    test('parses v-prefixes, short versions, pre-releases, and build metadata', () {
      final v1 = parseVersion('v2.2.2');
      expect(v1, isNotNull);
      expect(v1!.major, 2);
      expect(v1.minor, 2);
      expect(v1.patch, 2);
      expect(v1.preRelease, isNull);
      expect(v1.displayTag, 'v2.2.2');

      final v2 = parseVersion('V2.3.0-rc.2+20300');
      expect(v2, isNotNull);
      expect(v2!.major, 2);
      expect(v2.minor, 3);
      expect(v2.patch, 0);
      expect(v2.preRelease, 'rc.2');
      expect(v2.buildMetadata, '20300');
      expect(v2.normalized, '2.3.0-rc.2');

      final vShort = parseVersion('2.4');
      expect(vShort, const SemanticVersion(major: 2, minor: 4, patch: 0));

      expect(parseVersion(''), isNull);
      expect(parseVersion('not-a-version'), isNull);
      expect(parseVersion('v2.3-'), isNull);
      expect(parseVersion('1.2.3.4'), isNull);
    });

    test('compares versions accurately including pre-releases and build metadata', () {
      expect(isNewerVersion('v2.3.0', '2.2.2'), isTrue);
      expect(isNewerVersion('v2.2.3', 'v2.2.2'), isTrue);
      expect(isNewerVersion('3.0.0', '2.9.9'), isTrue);
      expect(isNewerVersion('v2.2.2', '2.2.2'), isFalse);
      expect(isNewerVersion('2.2.1', '2.2.2'), isFalse);
      expect(isNewerVersion('2.2.2+99999', '2.2.2+20202'), isFalse);

      // Stable release outranks pre-release of the same core version.
      expect(isNewerVersion('v2.3.0', '2.3.0-rc.1'), isTrue);
      expect(isNewerVersion('v2.3.0-rc.1', '2.3.0'), isFalse);
      expect(isNewerVersion('v2.3.0-rc.2', '2.3.0-rc.1'), isTrue);
      expect(isNewerVersion('v2.3.0-rc.10', '2.3.0-rc.2'), isTrue);
      expect(isNewerVersion('v2.3.0-beta.1', '2.3.0-alpha.9'), isTrue);
      expect(isNewerVersion('v2.3.0-rc.1', '2.2.2'), isTrue);
    });
  });

  group('GitHub Release JSON & SHA256SUMS parsing', () {
    test('selects ARM64 Android APK and SHA256SUMS asset while rejecting untrusted URLs', () {
      final info = AppUpdateInfo.fromGitHubReleaseJson(
        _sampleReleaseJson(apkName: 'tarkh-v2.3.0-android-arm64.apk'),
        currentVersion: '2.2.2',
        checkedAt: DateTime(2026, 12, 21, 10, 0),
      );
      expect(info, isNotNull);
      expect(info!.hasUpdate, isTrue);
      expect(info.currentVersion, '2.2.2');
      expect(info.latestVersion, '2.3.0');
      expect(info.apkAssetName, 'tarkh-v2.3.0-android-arm64.apk');
      expect(
        info.apkDownloadUrl,
        'https://github.com/RubenTorney/tarkh/releases/download/v2.3.0/tarkh-v2.3.0-android-arm64.apk',
      );
      expect(info.apkSizeBytes, 38500000);
      expect(
        info.sha256SumsUrl,
        'https://github.com/RubenTorney/tarkh/releases/download/v2.3.0/SHA256SUMS.txt',
      );

      // Untrusted APK URL is ignored.
      final untrusted = AppUpdateInfo.fromGitHubReleaseJson(
        _sampleReleaseJson(
          apkUrl: 'https://evil.example.com/Tarkh-v2.3.0-arm64.apk',
        ),
        currentVersion: '2.2.2',
      );
      expect(untrusted, isNotNull);
      expect(untrusted!.apkDownloadUrl, isNull);

      // Draft release is rejected.
      final draft = AppUpdateInfo.fromGitHubReleaseJson(
        _sampleReleaseJson(draft: true),
        currentVersion: '2.2.2',
      );
      expect(draft, isNull);
    });

    test('parses SHA256SUMS.txt with spaces, binary markers, and paths', () {
      const sums = '''
# Tarkh release checksums
aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  Tarkh-v2.3.0-macos-arm64.dmg
$_kValidSha256  *dist/Tarkh-v2.3.0-arm64.apk
bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb  Tarkh-v2.3.0-x86_64.apk
''';
      expect(
        parseSha256SumsForAsset(sums, 'Tarkh-v2.3.0-arm64.apk'),
        _kValidSha256,
      );
      expect(
        parseSha256SumsForAsset(sums, 'tarkh-v2.3.0-arm64.apk'),
        _kValidSha256,
      );
      expect(parseSha256SumsForAsset(sums, 'missing.apk'), isNull);
    });
  });

  group('AppUpdateService', () {
    test('fetches latest release + SHA256SUMS.txt, caches for 6h, and honors forceRefresh', () async {
      var apiCalls = 0;
      var sumsCalls = 0;
      String? capturedUserAgent;
      var now = DateTime(2026, 12, 21, 10, 0);

      final mockClient = MockClient((req) async {
        capturedUserAgent = req.headers['User-Agent'];
        if (req.url.toString().contains('api.github.com')) {
          apiCalls++;
          return http.Response(jsonEncode(_sampleReleaseJson()), 200);
        }
        if (req.url.toString().endsWith('SHA256SUMS.txt')) {
          sumsCalls++;
          return http.Response('$_kValidSha256  Tarkh-v2.3.0-arm64.apk\n', 200);
        }
        return http.Response('Not found', 404);
      });

      final service = AppUpdateService(
        httpClient: mockClient,
        clock: () => now,
      );

      final first = await service.checkForUpdate(currentVersion: '2.2.2');
      expect(first.hasUpdate, isTrue);
      expect(first.latestVersion, '2.3.0');
      expect(first.expectedSha256, _kValidSha256);
      expect(first.error, isNull);
      expect(capturedUserAgent, 'Tarkh-Mobile/2.2.2');
      expect(apiCalls, 1);
      expect(sumsCalls, 1);

      // Within 6 hours: returns cached result with zero network calls.
      now = now.add(const Duration(hours: 2));
      final cached = await service.checkForUpdate(currentVersion: '2.2.2');
      expect(cached.hasUpdate, isTrue);
      expect(cached.expectedSha256, _kValidSha256);
      expect(apiCalls, 1);
      expect(sumsCalls, 1);

      // Force refresh bypasses cache.
      final forced = await service.checkForUpdate(
        currentVersion: '2.2.2',
        forceRefresh: true,
      );
      expect(forced.hasUpdate, isTrue);
      expect(apiCalls, 2);
      expect(sumsCalls, 2);

      // After 6 hours TTL expiry: fetches again automatically.
      now = now.add(const Duration(hours: 6, minutes: 1));
      await service.checkForUpdate(currentVersion: '2.2.2');
      expect(apiCalls, 3);
    });

    test('skips SHA256SUMS fetch when already up to date', () async {
      var sumsCalls = 0;
      final mockClient = MockClient((req) async {
        if (req.url.toString().endsWith('SHA256SUMS.txt')) {
          sumsCalls++;
        }
        return http.Response(
          jsonEncode(_sampleReleaseJson(tagName: 'v2.2.2')),
          200,
        );
      });

      final service = AppUpdateService(httpClient: mockClient);
      final res = await service.checkForUpdate(currentVersion: '2.2.2');
      expect(res.hasUpdate, isFalse);
      expect(res.error, isNull);
      expect(sumsCalls, 0);
    });

    test('handles offline exceptions and 403 rate limits safely without throwing', () async {
      final offlineService = AppUpdateService(
        httpClient: MockClient((_) async => throw Exception('No network')),
        usePrefsCache: false,
      );
      final offlineRes = await offlineService.checkForUpdate(
        currentVersion: '2.2.2',
      );
      expect(offlineRes.hasUpdate, isFalse);
      expect(offlineRes.error, 'offline');

      final rateLimitService = AppUpdateService(
        httpClient: MockClient((_) async => http.Response('rate limit', 403)),
        usePrefsCache: false,
      );
      final rateRes = await rateLimitService.checkForUpdate(
        currentVersion: '2.2.2',
      );
      expect(rateRes.hasUpdate, isFalse);
      expect(rateRes.error, 'rate_limited');
    });
  });

  group('UI widgets: update banner, modal sheet, and EngineSheet card', () {
    testWidgets('quiet offline startup check shows zero error popup or banner', (
      tester,
    ) async {
      final vm = ChatViewModel(
        client: _StubLlamaClient(),
        prefsStore: _FakePrefsStore(),
        nativeEngine: _StubUpdateNativeEngine(),
        appUpdateService: AppUpdateService(
          httpClient: MockClient((_) async => throw Exception('Offline')),
          usePrefsCache: false,
        ),
        autoCheckUpdates: true,
      );
      await vm.init();

      await tester.pumpWidget(QuantaApp(viewModel: vm));
      await tester.pumpAndSettle();

      expect(vm.appUpdateError, isNull);
      expect(vm.showAppUpdateBanner, isFalse);
      expect(find.byKey(const Key('chat_app_update_banner')), findsNothing);
      expect(find.byKey(const Key('chat_engine_error_banner')), findsNothing);
    });

    testWidgets(
      'shows dismissible banner on update, opens modal with SHA-256 + install CTA, and dismisses cleanly',
      (tester) async {
        debugDefaultTargetPlatformOverride = TargetPlatform.android;
        addTearDown(() => debugDefaultTargetPlatformOverride = null);

        final native = _StubUpdateNativeEngine(versionName: '2.2.2');
        final prefs = _FakePrefsStore();
        final service = AppUpdateService(
          httpClient: MockClient((req) async {
            if (req.url.toString().endsWith('SHA256SUMS.txt')) {
              return http.Response(
                '$_kValidSha256  Tarkh-v2.3.0-arm64.apk\n',
                200,
              );
            }
            return http.Response(jsonEncode(_sampleReleaseJson()), 200);
          }),
          usePrefsCache: false,
        );

        final vm = ChatViewModel(
          client: _StubLlamaClient(),
          prefsStore: prefs,
          nativeEngine: native,
          appUpdateService: service,
          autoCheckUpdates: true,
        );
        await vm.init();

        await tester.pumpWidget(QuantaApp(viewModel: vm));
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('chat_app_update_banner')), findsOneWidget);
        expect(find.text('Update v2.3.0 available'), findsOneWidget);

        // Tap banner to open Update bottom sheet.
        await tester.tap(find.byKey(const Key('chat_app_update_banner_tap')));
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('app_update_modal_sheet')), findsOneWidget);
        expect(find.text('SHA-256 verified'), findsOneWidget);
        expect(
          find.byKey(const Key('update_sheet_install_btn')),
          findsOneWidget,
        );

        // Trigger Android APK download & install.
        await tester.tap(find.byKey(const Key('update_sheet_install_btn')));
        await tester.pumpAndSettle();

        expect(native.installCalls.length, 1);
        expect(native.installCalls.single.expectedSha256, _kValidSha256);
        expect(
          native.installCalls.single.fileName,
          'Tarkh-v2.3.0-arm64.apk',
        );

        // Close modal and dismiss banner.
        Navigator.of(
          tester.element(find.byKey(const Key('app_update_modal_sheet'))),
        ).pop();
        await tester.pumpAndSettle();

        await tester.tap(
          find.byKey(const Key('chat_app_update_banner_dismiss')),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('chat_app_update_banner')), findsNothing);
        expect(prefs.dismissedVersion, '2.3.0');
      },
    );

    testWidgets(
      'EngineSheet App Updates card supports manual check, progress bar, and French labels',
      (tester) async {
        debugDefaultTargetPlatformOverride = TargetPlatform.android;
        addTearDown(() => debugDefaultTargetPlatformOverride = null);

        var releaseVersion = 'v2.2.2';
        final native = _StubUpdateNativeEngine(versionName: '2.2.2');
        final service = AppUpdateService(
          httpClient: MockClient((req) async {
            if (req.url.toString().endsWith('SHA256SUMS.txt')) {
              return http.Response(
                '$_kValidSha256  Tarkh-$releaseVersion-arm64.apk\n',
                200,
              );
            }
            return http.Response(
              jsonEncode(
                _sampleReleaseJson(
                  tagName: releaseVersion,
                  apkName: 'Tarkh-$releaseVersion-arm64.apk',
                ),
              ),
              200,
            );
          }),
          usePrefsCache: false,
        );

        final vm = ChatViewModel(
          client: _StubLlamaClient(),
          prefsStore: _FakePrefsStore(
            const ChatSettings(language: AppLanguage.fr),
          ),
          nativeEngine: native,
          appUpdateService: service,
          autoCheckUpdates: false,
        );
        await vm.init();

        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.light(),
            locale: AppLanguage.fr.locale,
            supportedLocales: AppLanguage.supportedLocales,
            localizationsDelegates: GlobalMaterialLocalizations.delegates,
            home: Scaffold(
              body: EngineSheet(
                viewModel: vm,
                initialTab: EngineHubTab.advanced,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('engine_app_updates_card')), findsOneWidget);
        expect(find.text('v2.2.2'), findsOneWidget);
        expect(find.text('Mises à jour de l’application'), findsOneWidget);

        // First manual check returns up to date.
        await tester.tap(find.byKey(const Key('engine_check_updates_btn')));
        await tester.pumpAndSettle();
        expect(find.text('À jour'), findsOneWidget);

        // Next release drops -> manual check detects v2.3.1.
        releaseVersion = 'v2.3.1';
        await tester.tap(find.byKey(const Key('engine_check_updates_btn')));
        await tester.pumpAndSettle();

        expect(find.text('Mise à jour v2.3.1 disponible'), findsOneWidget);
        expect(find.text('SHA-256 vérifié'), findsOneWidget);
        expect(
          find.byKey(const Key('engine_install_update_btn')),
          findsOneWidget,
        );

        // Simulate native download progress callback rendering live progress bar.
        native.progressListener?.call(
          const AppUpdateDownloadState(
            phase: AppUpdateDownloadPhase.downloading,
            downloadedBytes: 19250000,
            totalBytes: 38500000,
            fraction: 0.5,
            fileName: 'Tarkh-v2.3.1-arm64.apk',
          ),
        );
        await tester.pump();
        expect(find.textContaining('50%'), findsOneWidget);

        // Tap View Release opens GitHub release URL.
        await tester.tap(find.byKey(const Key('engine_view_release_btn')));
        await tester.pumpAndSettle();
        expect(
          native.openedUrls,
          contains(
            'https://github.com/RubenTorney/tarkh/releases/tag/v2.3.1',
          ),
        );
      },
    );

    testWidgets(
      'handles permissionRequired state on Android and Open GitHub Release fallback on iOS',
      (tester) async {
        // 1) Android permissionRequired keeps cached APK and updates button copy.
        debugDefaultTargetPlatformOverride = TargetPlatform.android;
        addTearDown(() => debugDefaultTargetPlatformOverride = null);

        final androidNative = _StubUpdateNativeEngine(
          isAvailable: true,
          versionName: '2.2.2',
          versionCode: 20202,
          installOutcome: const AppUpdateDownloadState(
            phase: AppUpdateDownloadPhase.permissionRequired,
            downloadedBytes: 38500000,
            totalBytes: 38500000,
            fraction: 1.0,
            fileName: 'Tarkh-v2.3.0-arm64.apk',
            sha256: _kValidSha256,
            verified: true,
            message: 'Allow app installs from Tarkh in Android settings, then tap Install again.',
          ),
        );
        final service = AppUpdateService(
          httpClient: MockClient((_) async => http.Response(jsonEncode(_sampleReleaseJson()), 200)),
          usePrefsCache: false,
        );
        final vmAndroid = ChatViewModel(
          client: _StubLlamaClient(),
          prefsStore: _FakePrefsStore(),
          nativeEngine: androidNative,
          appUpdateService: service,
          autoCheckUpdates: true,
        );
        await vmAndroid.init();

        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.dark(),
            home: Scaffold(
              body: EngineSheet(
                viewModel: vmAndroid,
                initialTab: EngineHubTab.advanced,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('engine_install_update_btn')));
        await tester.pumpAndSettle();
        expect(find.text('Install verified APK'), findsOneWidget);

        // 2) iOS fallback shows Open GitHub Release button and opens release URL.
        tester.view.physicalSize = const Size(1080, 2400);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);
        debugDefaultTargetPlatformOverride = TargetPlatform.iOS;
        final iosNative = _StubUpdateNativeEngine(isAvailable: false);
        final vmIos = ChatViewModel(
          client: _StubLlamaClient(),
          prefsStore: _FakePrefsStore(),
          nativeEngine: iosNative,
          appUpdateService: AppUpdateService(
            httpClient: MockClient(
              (_) async => http.Response(
                jsonEncode(_sampleReleaseJson(tagName: 'v9.9.0')),
                200,
              ),
            ),
            usePrefsCache: false,
          ),
          autoCheckUpdates: true,
        );
        await vmIos.init();

        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.light(),
            home: Scaffold(
              body: EngineSheet(viewModel: vmIos),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.ensureVisible(
          find.byKey(const Key('engine_open_release_btn')),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('engine_open_release_btn')), findsOneWidget);
        await tester.tap(find.byKey(const Key('engine_open_release_btn')));
        await tester.pumpAndSettle();
        expect(
          iosNative.openedUrls,
          contains('https://github.com/RubenTorney/tarkh/releases/tag/v9.9.0'),
        );
      },
    );
  });

  group('In-App Patch Log & Release History', () {
    test('kBundledTarkhChangelog covers v2.5.5 down to v1.0.0 (26 releases, zero em-dashes)', () {
      expect(kBundledTarkhChangelog.length, 26);
      expect(kBundledTarkhChangelog.first.version, 'v2.5.5');
      expect(kBundledTarkhChangelog.first.date, '2027-01-02');
      expect(kBundledTarkhChangelog.first.titleFr, isNotNull);
      expect(kBundledTarkhChangelog.first.highlightsFr, isNotEmpty);
      expect(kBundledTarkhChangelog.last.version, 'v1.0.0');

      const expectedVersions = <String>[
        'v2.5.5',
        'v2.5.4',
        'v2.5.3',
        'v2.5.2',
        'v2.5.1',
        'v2.5.0',
        'v2.4.3',
        'v2.4.2',
        'v2.4.1',
        'v2.4.0',
        'v2.3.0',
        'v2.2.2',
        'v2.2.1',
        'v2.2.0',
        'v2.1.4',
        'v2.1.3',
        'v2.1.2',
        'v2.1.1',
        'v2.1.0',
        'v2.0.1',
        'v2.0.0',
        'v1.3.1',
        'v1.3.0',
        'v1.2.0',
        'v1.1.0',
        'v1.0.0',
      ];
      expect(
        kBundledTarkhChangelog.map((e) => e.version).toList(),
        expectedVersions,
      );

      for (var i = 0; i < kBundledTarkhChangelog.length; i++) {
        final entry = kBundledTarkhChangelog[i];
        expect(entry.date, matches(RegExp(r'^\d{4}-\d{2}-\d{2}$')));
        expect(entry.title.trim(), isNotEmpty);
        expect(entry.highlights, isNotEmpty);
        expect(entry.isFromNetwork, isFalse);
        expect(isTrustedTarkhReleaseUrl(entry.releaseUrl), isTrue);
        expect(entry.title.contains('\u2014'), isFalse);
        expect(entry.titleFr?.contains('\u2014') ?? false, isFalse);
        for (final h in entry.highlights) {
          expect(h.trim(), isNotEmpty);
          expect(h.contains('\u2014'), isFalse);
        }
        for (final h in entry.highlightsFr ?? const <String>[]) {
          expect(h.trim(), isNotEmpty);
          expect(h.contains('\u2014'), isFalse);
        }
        if (i > 0) {
          final prev = parseVersion(kBundledTarkhChangelog[i - 1].version)!;
          final cur = parseVersion(entry.version)!;
          expect(prev.compareTo(cur), greaterThan(0));
        }
      }
    });

    test('parseGitHubReleasesListJson strips markdown noise/em-dashes and merges newer remote v2.6.0 cleanly', () async {
      final releasesPayload = jsonEncode([
        {
          'tag_name': 'v2.6.0',
          'name': 'Tarkh v2.6.0 \u2014 Next-Gen Mobile Engine',
          'draft': false,
          'prerelease': false,
          'published_at': '2027-01-15T09:30:00Z',
          'html_url': 'https://github.com/RubenTorney/tarkh/releases/tag/v2.6.0',
          'body': '''
<!-- hidden comment -->
![Hero Banner](https://example.com/hero.png)
<img src="https://example.com/chart.png" width="600" />
## Highlights
| Device | Speed |
| --- | --- |
| S24 Ultra | 24 tok/s |

- **New Flash Kernel** \u2014 25% faster mobile prefill via [PR #42](https://github.com/RubenTorney/tarkh/pull/42).
- `MFlashKV-Edge v4` lowers peak RAM usage by 400 MB.
```bash
tarkh --doctor
```
''',
        },
        {
          'tag_name': 'v2.4.0',
          'name': 'Tarkh v2.4.0 Raw GitHub Body',
          'draft': false,
          'prerelease': false,
          'published_at': '2026-12-23T12:00:00Z',
          'html_url': 'https://github.com/RubenTorney/tarkh/releases/tag/v2.4.0',
          'body': '- Raw uncurated bullet that should not overwrite bundled v2.4.0',
        },
        {
          'tag_name': 'v2.7.0-rc.1',
          'name': 'Pre-release',
          'draft': false,
          'prerelease': true,
          'published_at': '2027-02-01T00:00:00Z',
          'body': '- Should be ignored',
        },
        {
          'tag_name': 'v2.8.0',
          'name': 'Draft release',
          'draft': true,
          'prerelease': false,
          'published_at': '2027-02-02T00:00:00Z',
          'body': '- Should be ignored',
        },
      ]);

      final parsed = parseGitHubReleasesListJson(releasesPayload);
      expect(parsed.length, 2);
      expect(parsed.first.version, 'v2.6.0');
      expect(parsed.first.date, '2027-01-15');
      expect(parsed.first.title, 'Next-Gen Mobile Engine');
      expect(parsed.first.isFromNetwork, isTrue);
      expect(parsed.first.highlights.length, 2);
      expect(
        parsed.first.highlights[0],
        'New Flash Kernel - 25% faster mobile prefill via PR #42.',
      );
      expect(
        parsed.first.highlights[1],
        'MFlashKV-Edge v4 lowers peak RAM usage by 400 MB.',
      );
      for (final h in parsed.first.highlights) {
        expect(h.contains('\u2014'), isFalse);
        expect(h.contains('<img'), isFalse);
        expect(h.contains('!['), isFalse);
        expect(h.contains('|'), isFalse);
      }

      // Live merge adds v2.6.0 at the top while preserving curated v2.5.5..v1.0.0.
      final merged = mergeReleaseHistory(parsed);
      expect(merged.length, 27);
      expect(merged.first.version, 'v2.6.0');
      expect(merged.first.isFromNetwork, isTrue);
      expect(merged[1].version, 'v2.5.5');
      expect(merged[1].isFromNetwork, isFalse);
      expect(merged[1].title, kBundledTarkhChangelog.first.title);
      expect(merged.last.version, 'v1.0.0');

      // Service fetch + 6h cache + offline fallback.
      var listCalls = 0;
      var now = DateTime(2026, 12, 23, 14, 0);
      final service = AppUpdateService(
        httpClient: MockClient((req) async {
          if (req.url.toString().contains('/releases?per_page=')) {
            listCalls++;
            return http.Response.bytes(
              utf8.encode(releasesPayload),
              200,
              headers: const {'content-type': 'application/json; charset=utf-8'},
            );
          }
          return http.Response('Not found', 404);
        }),
        clock: () => now,
      );

      final fetched = await service.fetchReleaseHistory();
      expect(fetched.length, 27);
      expect(fetched.first.version, 'v2.6.0');
      expect(listCalls, 1);

      // Cached within 6 hours -> zero extra requests.
      now = now.add(const Duration(hours: 3));
      final cached = await service.fetchReleaseHistory();
      expect(cached.first.version, 'v2.6.0');
      expect(listCalls, 1);

      // forceRefresh bypasses cache.
      await service.fetchReleaseHistory(forceRefresh: true);
      expect(listCalls, 2);

      // Offline cold service falls back cleanly to kBundledTarkhChangelog without throwing.
      final offlineService = AppUpdateService(
        httpClient: MockClient((_) async => throw Exception('No network')),
        usePrefsCache: false,
      );
      final offlineHistory = await offlineService.fetchReleaseHistory();
      expect(offlineHistory.length, 26);
      expect(offlineHistory.first.version, 'v2.5.5');
      expect(offlineHistory.last.version, 'v1.0.0');
    });

    testWidgets(
      'AppUpdatesCard opens Patch Log sheet, shows Current on v2.5.5, refreshes live v2.6.0, and opens GitHub link',
      (tester) async {
        var serveLiveV260 = false;
        final native = _StubUpdateNativeEngine(
          versionName: '2.5.5',
          versionCode: 25050,
        );
        final service = AppUpdateService(
          httpClient: MockClient((req) async {
            if (req.url.toString().contains('/releases?per_page=')) {
              if (!serveLiveV260) {
                return http.Response('[]', 200);
              }
              return http.Response(
                jsonEncode([
                  {
                    'tag_name': 'v2.6.0',
                    'name': 'Tarkh v2.6.0: Ultra Low Latency',
                    'draft': false,
                    'prerelease': false,
                    'published_at': '2027-01-20T10:00:00Z',
                    'html_url':
                        'https://github.com/RubenTorney/tarkh/releases/tag/v2.6.0',
                    'body': '- 2x faster mobile startup.\n- Improved Vulkan prefill.',
                  },
                ]),
                200,
              );
            }
            return http.Response(
              jsonEncode(_sampleReleaseJson(tagName: 'v2.5.5')),
              200,
            );
          }),
          usePrefsCache: false,
        );

        final vm = ChatViewModel(
          client: _StubLlamaClient(),
          prefsStore: _FakePrefsStore(),
          nativeEngine: native,
          appUpdateService: service,
          autoCheckUpdates: false,
        );
        await vm.init();

        await tester.pumpWidget(
          MaterialApp(
            theme: QuantaTheme.light(),
            home: Scaffold(
              body: EngineSheet(
                viewModel: vm,
                initialTab: EngineHubTab.advanced,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('engine_patch_log_btn')), findsOneWidget);
        await tester.tap(find.byKey(const Key('engine_patch_log_btn')));
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('patch_log_modal_sheet')), findsOneWidget);
        expect(find.text('Patch notes'), findsAtLeastNWidgets(1));
        expect(find.byKey(const Key('patch_log_current_pill')), findsOneWidget);
        expect(find.text('Current'), findsOneWidget);
        expect(find.byKey(const Key('patch_log_card_2.5.5')), findsOneWidget);

        // Tap GitHub link on v2.5.5.
        await tester.tap(find.byKey(const Key('patch_log_github_2.5.5')));
        await tester.pumpAndSettle();
        expect(
          native.openedUrls,
          contains('https://github.com/RubenTorney/tarkh/releases/tag/v2.5.5'),
        );

        // Refresh pulls live v2.6.0 and marks it with New pill.
        serveLiveV260 = true;
        await tester.tap(find.byKey(const Key('patch_log_refresh_btn')));
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('patch_log_card_2.6.0')), findsOneWidget);
        expect(find.byKey(const Key('patch_log_new_pill_2.6.0')), findsOneWidget);
        expect(find.text('New'), findsOneWidget);
        expect(find.text('Ultra Low Latency'), findsOneWidget);
        expect(find.text('Current'), findsOneWidget);

        // Scroll down to verify v2.3.0 and historical v1.0.0 entries are present offline.
        await tester.scrollUntilVisible(
          find.byKey(const Key('patch_log_card_2.3.0')),
          260,
          scrollable: find.descendant(
            of: find.byKey(const Key('patch_log_list')),
            matching: find.byType(Scrollable),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('patch_log_card_2.3.0')), findsOneWidget);

        await tester.scrollUntilVisible(
          find.byKey(const Key('patch_log_card_1.0.0')),
          320,
          scrollable: find.descendant(
            of: find.byKey(const Key('patch_log_list')),
            matching: find.byType(Scrollable),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('patch_log_card_1.0.0')), findsOneWidget);
        expect(
          find.text('On-Device Mobile AI & USB-C Compute Engine'),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'Patch Log opens from Chat overflow menu and Update modal, and renders cleanly in French, Dark, RTL & 360x800 @ 1.3x scale',
      (tester) async {
        // 1) Compact phone 360x800 with 1.3x text scaling in French + Dark theme.
        tester.view.physicalSize = const Size(360, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final native = _StubUpdateNativeEngine(
          versionName: '2.5.5',
          versionCode: 25050,
        );
        final service = AppUpdateService(
          httpClient: MockClient((req) async {
            if (req.url.toString().contains('/releases?per_page=')) {
              return http.Response(
                jsonEncode([
                  {
                    'tag_name': 'v2.6.0',
                    'name': 'Tarkh v2.6.0: Fast Mobile Runtime',
                    'draft': false,
                    'prerelease': false,
                    'published_at': '2027-01-20T10:00:00Z',
                    'html_url':
                        'https://github.com/RubenTorney/tarkh/releases/tag/v2.6.0',
                    'body': '- Faster boot and lower memory footprint.',
                  },
                ]),
                200,
              );
            }
            return http.Response(
              jsonEncode(_sampleReleaseJson(tagName: 'v2.6.0')),
              200,
            );
          }),
          usePrefsCache: false,
        );

        final vm = ChatViewModel(
          client: _StubLlamaClient(),
          prefsStore: _FakePrefsStore(
            const ChatSettings(
              language: AppLanguage.fr,
              themeMode: ThemeMode.dark,
            ),
          ),
          nativeEngine: native,
          appUpdateService: service,
          autoCheckUpdates: true,
        );
        await vm.init();

        await tester.pumpWidget(
          MediaQuery(
            data: const MediaQueryData(
              size: Size(360, 800),
              textScaler: TextScaler.linear(1.3),
            ),
            child: QuantaApp(viewModel: vm),
          ),
        );
        await tester.pumpAndSettle();

        // Entry point 1: Chat screen overflow menu -> Notes de version.
        await tester.tap(find.byIcon(Icons.more_horiz_rounded));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('chat_menu_patch_log_item')), findsOneWidget);
        expect(find.text('Notes de version'), findsOneWidget);

        await tester.tap(find.byKey(const Key('chat_menu_patch_log_item')));
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('patch_log_modal_sheet')), findsOneWidget);
        expect(find.text('Notes de version'), findsOneWidget);
        expect(find.text('Nouveau'), findsOneWidget);
        expect(find.text('Installée'), findsOneWidget);
        expect(
          find.textContaining('Sélecteur manuel de source de téléchargement'),
          findsWidgets,
        );
        expect(tester.takeException(), isNull);

        // Close Patch Log sheet.
        Navigator.of(
          tester.element(find.byKey(const Key('patch_log_modal_sheet'))),
        ).pop();
        await tester.pumpAndSettle();

        // Entry point 2: Update modal sheet -> Patch notes button.
        await tester.tap(find.byKey(const Key('chat_app_update_banner_tap')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('app_update_modal_sheet')), findsOneWidget);
        await tester.ensureVisible(
          find.byKey(const Key('update_sheet_patch_log_btn')),
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('update_sheet_patch_log_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('patch_log_modal_sheet')), findsOneWidget);
        expect(tester.takeException(), isNull);

        // Switch to Arabic (RTL) and verify zero overflow in RTL at 360x800 + 1.3x textScale.
        vm.updateSettings(vm.settings.copyWith(language: AppLanguage.ar));
        await tester.pumpAndSettle();
        expect(
          Directionality.of(
            tester.element(find.byKey(const Key('patch_log_modal_sheet'))),
          ),
          TextDirection.rtl,
        );
        expect(tester.takeException(), isNull);
      },
    );
  });
}
