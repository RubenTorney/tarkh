import 'dart:async';
import 'dart:convert';

import 'package:http/http.dart' as http;
import 'package:shared_preferences/shared_preferences.dart';

import '../../domain/models/app_changelog.dart';
import '../../domain/models/app_update_info.dart';

/// Privacy-safe GitHub Releases update checker & release history service for Tarkh Mobile.
///
/// Queries only `https://api.github.com/repos/RubenTorney/tarkh/releases/latest`
/// and `https://api.github.com/repos/RubenTorney/tarkh/releases?per_page=15`
/// with zero user telemetry, respects a 6-hour cache TTL on automatic checks,
/// and optionally fetches `SHA256SUMS.txt` when an update with an ARM64 APK is
/// available.
class AppUpdateService {
  AppUpdateService({
    this.httpClient,
    this.latestReleaseApiUrl = defaultLatestReleaseApiUrl,
    this.releasesListApiUrl = defaultReleasesListApiUrl,
    this.cacheTtl = defaultCacheTtl,
    DateTime Function()? clock,
    this.usePrefsCache = true,
  }) : _clock = clock ?? DateTime.now;

  static const String defaultAppVersion = '2.4.1';
  static const String defaultLatestReleaseApiUrl =
      'https://api.github.com/repos/RubenTorney/tarkh/releases/latest';
  static const String defaultReleasesListApiUrl =
      'https://api.github.com/repos/RubenTorney/tarkh/releases?per_page=15';
  static const String releasesPageUrl =
      'https://github.com/RubenTorney/tarkh/releases/latest';
  static const Duration defaultCacheTtl = Duration(hours: 6);
  static const Duration releaseTimeout = Duration(seconds: 10);
  static const Duration checksumTimeout = Duration(seconds: 8);

  static const String _prefCacheJsonKey = 'quanta.appUpdateCacheJson';
  static const String _prefCheckedAtMsKey = 'quanta.appUpdateCheckedAtMs';
  static const String _prefHistoryCacheJsonKey =
      'quanta.releaseHistoryCacheJson';
  static const String _prefHistoryCheckedAtMsKey =
      'quanta.releaseHistoryCheckedAtMs';

  final http.Client? httpClient;
  final String latestReleaseApiUrl;
  final String releasesListApiUrl;
  final Duration cacheTtl;
  final DateTime Function() _clock;
  final bool usePrefsCache;

  AppUpdateInfo? _memoryCache;
  DateTime? _memoryCheckedAt;
  List<ReleasePatchEntry>? _historyMemoryCache;
  DateTime? _historyMemoryCheckedAt;

  /// Clears the in-memory cache (primarily for deterministic testing).
  void clearMemoryCache() {
    _memoryCache = null;
    _memoryCheckedAt = null;
    _historyMemoryCache = null;
    _historyMemoryCheckedAt = null;
  }

  /// Checks GitHub Releases for a newer version than [currentVersion].
  ///
  /// When [forceRefresh] is `false`, returns a fresh cached result within
  /// [cacheTtl] without issuing network requests. Never throws on network,
  /// timeout, rate-limit (403/429), or JSON parse failures; instead returns an
  /// [AppUpdateInfo] with [AppUpdateInfo.error] populated.
  Future<AppUpdateInfo> checkForUpdate({
    required String currentVersion,
    bool forceRefresh = false,
  }) async {
    final cleanVersion =
        parseVersion(currentVersion)?.normalized ??
        (currentVersion.trim().isNotEmpty
            ? currentVersion.trim()
            : defaultAppVersion);
    final now = _clock();

    SharedPreferences? prefs;
    if (usePrefsCache) {
      try {
        prefs = await SharedPreferences.getInstance();
      } catch (_) {
        prefs = null;
      }
    }

    if (!forceRefresh) {
      final cached = _readFreshCache(
        currentVersion: cleanVersion,
        now: now,
        prefs: prefs,
      );
      if (cached != null) return cached;
    }

    final ownClient = httpClient == null;
    final client = httpClient ?? http.Client();
    final headers = <String, String>{
      'Accept': 'application/vnd.github+json',
      'X-GitHub-Api-Version': '2022-11-28',
      'User-Agent': 'Tarkh-Mobile/$cleanVersion',
    };

    try {
      final resp = await client
          .get(Uri.parse(latestReleaseApiUrl), headers: headers)
          .timeout(releaseTimeout);

      if (resp.statusCode == 403 || resp.statusCode == 429) {
        return AppUpdateInfo.withError(
          currentVersion: cleanVersion,
          checkedAt: now,
          error: 'rate_limited',
        );
      }

      if (resp.statusCode == 404) {
        final upToDate = AppUpdateInfo.upToDate(
          currentVersion: cleanVersion,
          checkedAt: now,
        );
        await _writeCache(upToDate, now, prefs);
        return upToDate;
      }

      if (resp.statusCode != 200) {
        return AppUpdateInfo.withError(
          currentVersion: cleanVersion,
          checkedAt: now,
          error: 'http_${resp.statusCode}',
        );
      }

      final Object? decoded;
      try {
        decoded = jsonDecode(resp.body);
      } catch (_) {
        return AppUpdateInfo.withError(
          currentVersion: cleanVersion,
          checkedAt: now,
          error: 'parse_error',
        );
      }

      if (decoded is! Map<String, dynamic>) {
        return AppUpdateInfo.withError(
          currentVersion: cleanVersion,
          checkedAt: now,
          error: 'parse_error',
        );
      }

      var info = AppUpdateInfo.fromGitHubReleaseJson(
        decoded,
        currentVersion: cleanVersion,
        checkedAt: now,
      );
      if (info == null) {
        return AppUpdateInfo.withError(
          currentVersion: cleanVersion,
          checkedAt: now,
          error: 'parse_error',
        );
      }

      if (info.hasUpdate &&
          info.apkAssetName != null &&
          info.sha256SumsUrl != null) {
        final sha = await _fetchSha256ForAsset(
          client: client,
          sumsUrl: info.sha256SumsUrl!,
          assetName: info.apkAssetName!,
          userAgent: headers['User-Agent']!,
        );
        if (sha != null) {
          info = info.copyWith(expectedSha256: sha);
        }
      }

      await _writeCache(info, now, prefs);
      return info;
    } on TimeoutException {
      return AppUpdateInfo.withError(
        currentVersion: cleanVersion,
        checkedAt: now,
        error: 'timeout',
      );
    } catch (_) {
      return AppUpdateInfo.withError(
        currentVersion: cleanVersion,
        checkedAt: now,
        error: 'offline',
      );
    } finally {
      if (ownClient) client.close();
    }
  }

  Future<String?> _fetchSha256ForAsset({
    required http.Client client,
    required String sumsUrl,
    required String assetName,
    required String userAgent,
  }) async {
    if (!isTrustedTarkhReleaseUrl(sumsUrl)) return null;
    try {
      final resp = await client
          .get(
            Uri.parse(sumsUrl),
            headers: <String, String>{
              'Accept': 'text/plain',
              'User-Agent': userAgent,
            },
          )
          .timeout(checksumTimeout);
      if (resp.statusCode != 200 || resp.body.trim().isEmpty) return null;
      return parseSha256SumsForAsset(resp.body, assetName);
    } catch (_) {
      return null;
    }
  }

  AppUpdateInfo? _readFreshCache({
    required String currentVersion,
    required DateTime now,
    required SharedPreferences? prefs,
  }) {
    final mem = _memoryCache;
    final memAt = _memoryCheckedAt;
    if (mem != null &&
        memAt != null &&
        now.difference(memAt) < cacheTtl &&
        !now.isBefore(memAt)) {
      if (mem.currentVersion == currentVersion) {
        return mem;
      }
      return mem.copyWith(
        currentVersion: currentVersion,
        hasUpdate: isNewerVersion(mem.latestVersion, currentVersion),
      );
    }

    if (prefs == null) return null;
    final cachedMs = prefs.getInt(_prefCheckedAtMsKey) ?? 0;
    final cachedJson = prefs.getString(_prefCacheJsonKey);
    if (cachedMs <= 0 || cachedJson == null || cachedJson.isEmpty) return null;
    final checkedAt = DateTime.fromMillisecondsSinceEpoch(cachedMs);
    if (now.isBefore(checkedAt) || now.difference(checkedAt) >= cacheTtl) {
      return null;
    }

    try {
      final decoded = jsonDecode(cachedJson);
      if (decoded is! Map<String, dynamic>) return null;
      final restored = AppUpdateInfo.fromCacheJson(
        decoded,
        currentVersion: currentVersion,
      );
      if (restored == null) return null;
      _memoryCache = restored;
      _memoryCheckedAt = checkedAt;
      return restored;
    } catch (_) {
      return null;
    }
  }

  Future<void> _writeCache(
    AppUpdateInfo info,
    DateTime now,
    SharedPreferences? prefs,
  ) async {
    _memoryCache = info;
    _memoryCheckedAt = now;
    if (prefs == null) return;
    try {
      await prefs.setString(_prefCacheJsonKey, jsonEncode(info.toJson()));
      await prefs.setInt(_prefCheckedAtMsKey, now.millisecondsSinceEpoch);
    } catch (_) {}
  }

  /// Fetches recent GitHub Releases and merges them with [kBundledTarkhChangelog].
  ///
  /// Uses a 6-hour cache TTL unless [forceRefresh] is `true`. Never throws on
  /// offline, timeout, rate-limit, or parse failures; instead silently falls
  /// back to cached entries or [kBundledTarkhChangelog].
  Future<List<ReleasePatchEntry>> fetchReleaseHistory({
    String? currentVersion,
    bool forceRefresh = false,
  }) async {
    final cleanVersion =
        parseVersion(currentVersion ?? '')?.normalized ?? defaultAppVersion;
    final now = _clock();

    SharedPreferences? prefs;
    if (usePrefsCache) {
      try {
        prefs = await SharedPreferences.getInstance();
      } catch (_) {
        prefs = null;
      }
    }

    if (!forceRefresh) {
      final cached = _readFreshHistoryCache(now: now, prefs: prefs);
      if (cached != null) return cached;
    }

    final ownClient = httpClient == null;
    final client = httpClient ?? http.Client();
    final headers = <String, String>{
      'Accept': 'application/vnd.github+json',
      'X-GitHub-Api-Version': '2022-11-28',
      'User-Agent': 'Tarkh-Mobile/$cleanVersion',
    };

    try {
      final resp = await client
          .get(Uri.parse(releasesListApiUrl), headers: headers)
          .timeout(releaseTimeout);
      if (resp.statusCode != 200) {
        return _fallbackHistory(prefs);
      }

      final bodyText = utf8.decode(resp.bodyBytes, allowMalformed: true);
      final Object? decoded;
      try {
        decoded = jsonDecode(bodyText);
      } catch (_) {
        return _fallbackHistory(prefs);
      }
      if (decoded is! List) {
        return _fallbackHistory(prefs);
      }

      final remote = parseGitHubReleasesListJson(bodyText);
      final merged = mergeReleaseHistory(remote);
      await _writeHistoryCache(remote, merged, now, prefs);
      return merged;
    } catch (_) {
      return _fallbackHistory(prefs);
    } finally {
      if (ownClient) client.close();
    }
  }

  List<ReleasePatchEntry> _fallbackHistory(SharedPreferences? prefs) {
    final mem = _historyMemoryCache;
    if (mem != null && mem.isNotEmpty) return mem;
    final stale = _readCachedHistoryIgnoringTtl(prefs);
    if (stale != null && stale.isNotEmpty) return stale;
    return kBundledTarkhChangelog;
  }

  List<ReleasePatchEntry>? _readFreshHistoryCache({
    required DateTime now,
    required SharedPreferences? prefs,
  }) {
    final mem = _historyMemoryCache;
    final memAt = _historyMemoryCheckedAt;
    if (mem != null &&
        memAt != null &&
        now.difference(memAt) < cacheTtl &&
        !now.isBefore(memAt)) {
      return mem;
    }

    if (prefs == null) return null;
    final cachedMs = prefs.getInt(_prefHistoryCheckedAtMsKey) ?? 0;
    if (cachedMs <= 0) return null;
    final checkedAt = DateTime.fromMillisecondsSinceEpoch(cachedMs);
    if (now.isBefore(checkedAt) || now.difference(checkedAt) >= cacheTtl) {
      return null;
    }

    final restored = _readCachedHistoryIgnoringTtl(prefs);
    if (restored == null) return null;
    _historyMemoryCache = restored;
    _historyMemoryCheckedAt = checkedAt;
    return restored;
  }

  List<ReleasePatchEntry>? _readCachedHistoryIgnoringTtl(
    SharedPreferences? prefs,
  ) {
    if (prefs == null) return null;
    final cachedJson = prefs.getString(_prefHistoryCacheJsonKey);
    if (cachedJson == null || cachedJson.isEmpty) return null;
    try {
      final decoded = jsonDecode(cachedJson);
      if (decoded is! List) return null;
      final restoredRemote = <ReleasePatchEntry>[];
      for (final item in decoded) {
        if (item is! Map<String, dynamic>) continue;
        final entry = ReleasePatchEntry.fromCacheJson(item);
        if (entry != null) restoredRemote.add(entry);
      }
      return mergeReleaseHistory(restoredRemote);
    } catch (_) {
      return null;
    }
  }

  Future<void> _writeHistoryCache(
    List<ReleasePatchEntry> remoteEntries,
    List<ReleasePatchEntry> merged,
    DateTime now,
    SharedPreferences? prefs,
  ) async {
    _historyMemoryCache = merged;
    _historyMemoryCheckedAt = now;
    if (prefs == null) return;
    try {
      final serialized = jsonEncode(
        remoteEntries.map((e) => e.toJson()).toList(),
      );
      await prefs.setString(_prefHistoryCacheJsonKey, serialized);
      await prefs.setInt(
        _prefHistoryCheckedAtMsKey,
        now.millisecondsSinceEpoch,
      );
    } catch (_) {}
  }
}
