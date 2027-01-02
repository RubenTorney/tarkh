import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http;
import 'package:shared_preferences/shared_preferences.dart';

import '../../domain/models/download_source.dart';
import '../../domain/models/model_catalog.dart';
import 'ed25519_verify.dart';

/// Hardcoded Ed25519 public key (32 bytes raw, hex) for Tarkh signed catalogs.
const String kTarkhCatalogPublicKeyHex =
    'd2bade84fb18c074fbd0e3b629b4b57e88f45512c1cf87e79f1d09341bde8aa5';

const String kTarkhCatalogEngineVersion = '2.5.5';

/// ISO-8601 UTC timestamp of the baked-in [ModelCatalog.bakedIn] catalog.
/// Any verified remote/cached catalog strictly older than this timestamp will
/// not downgrade newer built-in v2.5 models (e.g. Abliterated & `.steer` entries).
const String kTarkhCatalogBakedUpdatedAt = '2026-12-29T21:35:00Z';

enum DynamicCatalogSource {
  bakedIn,
  cache,
  networkPrimary,
  networkMirror,
}

class DynamicCatalogResult {
  const DynamicCatalogResult({
    required this.models,
    required this.source,
    this.updatedAt,
    this.skippedIncompatibleCount = 0,
    this.skippedDeprecatedCount = 0,
    this.errorReason,
    this.activeDownloadSource,
  });

  final List<CatalogModel> models;
  final DynamicCatalogSource source;
  final String? updatedAt;
  final int skippedIncompatibleCount;
  final int skippedDeprecatedCount;
  final String? errorReason;
  final String? activeDownloadSource;
}

/// Zero-backend Ed25519-signed dynamic model catalog client.
///
/// Enforces 5-layer defense-in-depth:
/// 1. Ed25519 verification over exact raw UTF-8 response bytes BEFORE JSON parsing or caching.
/// 2. Strict HTTPS URL allowlist (trusted HF org prefixes only; rejects http:// and `..`).
/// 3. `minEngineVersion` semver gating against the running engine version.
/// 4. `ETag` conditional GET + `SharedPreferences` 6h TTL cache (re-verified on read) + offline fallback.
/// 5. Filters out `deprecated: true` entries and merges cleanly with RAM-aware ranking.
class DynamicCatalogService {
  DynamicCatalogService({
    this.httpClient,
    this.publicKeyHex = kTarkhCatalogPublicKeyHex,
    this.currentEngineVersion = kTarkhCatalogEngineVersion,
    this.primaryJsonUrl =
        'https://raw.githubusercontent.com/RubenTorney/tarkh/main/catalog/tarkh-catalog-v2.json',
    this.primarySigUrl =
        'https://raw.githubusercontent.com/RubenTorney/tarkh/main/catalog/tarkh-catalog-v2.sig',
    this.mirrorJsonUrl =
        'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/tarkh-catalog-v2.json',
    this.mirrorSigUrl =
        'https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2/resolve/main/tarkh-catalog-v2.sig',
    this.cacheTtl = const Duration(hours: 6),
    DateTime Function()? clock,
  }) : _clock = clock ?? DateTime.now;

  static final DynamicCatalogService instance = DynamicCatalogService();

  static const List<String> allowedUrlPrefixes = [
    'https://huggingface.co/RTorney/',
    'https://huggingface.co/Qwen/',
    'https://huggingface.co/unsloth/',
    'https://huggingface.co/bartowski/',
    'https://huggingface.co/OpenBMB/',
  ];

  static const String _prefJsonKey = 'tarkh_dynamic_catalog_json_v2';
  static const String _prefSigKey = 'tarkh_dynamic_catalog_sig_v2';
  static const String _prefEtagKey = 'tarkh_dynamic_catalog_etag_v2';
  static const String _prefTsKey = 'tarkh_dynamic_catalog_ts_v2';

  final http.Client? httpClient;
  final String publicKeyHex;
  final String currentEngineVersion;
  final String primaryJsonUrl;
  final String primarySigUrl;
  final String mirrorJsonUrl;
  final String mirrorSigUrl;
  final Duration cacheTtl;
  final DateTime Function() _clock;

  /// Strict HTTPS URL allowlist check (Layer 2).
  static bool isAllowedUrl(String url) {
    final trimmed = url.trim();
    if (trimmed.isEmpty) return false;
    if (trimmed.contains('..') || trimmed.contains('\\')) return false;
    for (var i = 0; i < trimmed.length; i++) {
      final cu = trimmed.codeUnitAt(i);
      if (cu <= 0x20 || cu == 0x7F) return false;
    }
    if (!allowedUrlPrefixes.any(trimmed.startsWith)) return false;
    final uri = Uri.tryParse(trimmed);
    if (uri == null || uri.scheme != 'https' || uri.host != 'huggingface.co') {
      return false;
    }
    return true;
  }

  /// Compares dotted numeric semver strings (`major.minor.patch`).
  /// Returns `< 0` if `a < b`, `0` if equal, `> 0` if `a > b`.
  static int compareSemver(String a, String b) {
    List<int> parse(String v) {
      final core = v.trim().replaceFirst(RegExp(r'^v'), '').split(RegExp(r'[-+]')).first;
      final parts = core.split('.');
      return [
        for (var i = 0; i < 3; i++)
          i < parts.length ? (int.tryParse(parts[i]) ?? 0) : 0,
      ];
    }

    final pa = parse(a);
    final pb = parse(b);
    for (var i = 0; i < 3; i++) {
      if (pa[i] != pb[i]) return pa[i].compareTo(pb[i]);
    }
    return 0;
  }

  /// Verifies Ed25519 signature over raw UTF-8 bytes, enforces URL allowlist,
  /// filters deprecated and incompatible `minEngineVersion` entries, and parses
  /// schema v2 into [CatalogModel] entries.
  DynamicCatalogResult? verifyAndParse({
    required Uint8List rawJsonBytes,
    required String signatureHex,
    required DynamicCatalogSource source,
    String? activeDownloadSource,
  }) {
    // Layer 1: Ed25519 signature over exact raw UTF-8 bytes BEFORE JSON decode!
    final sigOk = Ed25519Verifier.verifyHex(
      message: rawJsonBytes,
      signatureHex: signatureHex,
      publicKeyHex: publicKeyHex,
    );
    if (!sigOk) return null;

    Object? decoded;
    try {
      decoded = jsonDecode(utf8.decode(rawJsonBytes));
    } catch (_) {
      return null;
    }
    if (decoded is! Map<String, dynamic>) return null;
    if (decoded['schemaVersion'] != 2) return null;
    final rawModels = decoded['models'];
    if (rawModels is! List || rawModels.isEmpty) return null;

    final parsed = <CatalogModel>[];
    var skippedIncompatible = 0;
    var skippedDeprecated = 0;

    for (final item in rawModels) {
      if (item is! Map<String, dynamic>) return null;

      // Layer 2: Fail closed if ANY URL in the signed manifest violates allowlist.
      final dlUrl = (item['downloadUrl'] as String?) ?? '';
      if (!isAllowedUrl(dlUrl)) return null;

      final rawCompanions = item['companions'];
      if (rawCompanions is List) {
        for (final c in rawCompanions) {
          if (c is! Map<String, dynamic>) return null;
          final cUrl = (c['downloadUrl'] as String?) ?? '';
          if (!isAllowedUrl(cUrl)) return null;
        }
      }
      final optVis = item['optionalVisionCompanion'];
      if (optVis is Map<String, dynamic>) {
        final vUrl = (optVis['downloadUrl'] as String?) ?? '';
        if (!isAllowedUrl(vUrl)) return null;
      }

      // Layer 5: Skip deprecated entries.
      if (item['deprecated'] == true) {
        skippedDeprecated++;
        continue;
      }

      // Layer 3: Semver `minEngineVersion` gating.
      final minEngine = item['minEngineVersion'] as String?;
      if (minEngine != null &&
          minEngine.trim().isNotEmpty &&
          compareSemver(minEngine, currentEngineVersion) > 0) {
        skippedIncompatible++;
        continue;
      }

      final model = CatalogModel.fromJson(item);
      if (model == null) return null;
      parsed.add(model);
    }

    return DynamicCatalogResult(
      models: List.unmodifiable(parsed),
      source: source,
      updatedAt: decoded['updatedAt'] as String?,
      skippedIncompatibleCount: skippedIncompatible,
      skippedDeprecatedCount: skippedDeprecated,
      activeDownloadSource: activeDownloadSource,
    );
  }

  static bool _isRemoteNewerOrEqualThanBaked(String? updatedAt) {
    final bakedDt = DateTime.tryParse(kTarkhCatalogBakedUpdatedAt);
    if (bakedDt == null) return true;
    final remoteDt = updatedAt == null ? null : DateTime.tryParse(updatedAt.trim());
    if (remoteDt == null) return false;
    return !remoteDt.isBefore(bakedDt);
  }

  /// Loads cached verified catalog if fresh, otherwise fetches across ordered
  /// endpoints (GitHub raw + resolved HF / hf-mirror / ModelScope mirrors)
  /// respecting [downloadSource] with automatic failover, updating
  /// [ModelCatalog] once Ed25519 verification passes.
  Future<DynamicCatalogResult> fetchCatalog({
    bool forceRefresh = false,
    bool applyToGlobalCatalog = true,
    DownloadSource downloadSource = DownloadSource.auto,
    bool preferChinaMirrors = false,
  }) async {
    SharedPreferences? prefs;
    try {
      prefs = await SharedPreferences.getInstance();
    } catch (_) {
      prefs = null;
    }

    final cachedJsonStr = prefs?.getString(_prefJsonKey);
    final cachedSigStr = prefs?.getString(_prefSigKey);
    final cachedEtag = prefs?.getString(_prefEtagKey);
    final cachedTsMs = prefs?.getInt(_prefTsKey) ?? 0;

    DynamicCatalogResult? cachedResult;
    if (cachedJsonStr != null && cachedSigStr != null) {
      final parsedCache = verifyAndParse(
        rawJsonBytes: Uint8List.fromList(utf8.encode(cachedJsonStr)),
        signatureHex: cachedSigStr,
        source: DynamicCatalogSource.cache,
      );
      if (parsedCache != null && _isRemoteNewerOrEqualThanBaked(parsedCache.updatedAt)) {
        cachedResult = parsedCache;
      }
    }

    final nowMs = _clock().millisecondsSinceEpoch;
    final cacheFresh =
        cachedResult != null &&
        cachedTsMs > 0 &&
        (nowMs - cachedTsMs) < cacheTtl.inMilliseconds;

    if (!forceRefresh && cacheFresh) {
      if (applyToGlobalCatalog) {
        ModelCatalog.setDynamicModels(cachedResult.models);
      }
      return cachedResult;
    }

    final mirrorJsonCandidates = DownloadSourceResolver.resolveCandidates(
      mirrorJsonUrl,
      preference: downloadSource,
      preferChinaMirrors: preferChinaMirrors,
    );
    final mirrorSigCandidates = DownloadSourceResolver.resolveCandidates(
      mirrorSigUrl,
      preference: downloadSource,
      preferChinaMirrors: preferChinaMirrors,
    );
    final mirrorEndpoints = <({
      String jsonUrl,
      String sigUrl,
      DynamicCatalogSource source,
      String activeSource,
      bool useEtag,
    })>[
      for (var i = 0;
          i < mirrorJsonCandidates.length && i < mirrorSigCandidates.length;
          i++)
        (
          jsonUrl: mirrorJsonCandidates[i].url,
          sigUrl: mirrorSigCandidates[i].url,
          source: DynamicCatalogSource.networkMirror,
          activeSource: mirrorJsonCandidates[i].sourceCode,
          useEtag: false,
        ),
    ];
    final githubPrimary = (
      jsonUrl: primaryJsonUrl,
      sigUrl: primarySigUrl,
      source: DynamicCatalogSource.networkPrimary,
      activeSource: 'github',
      useEtag: true,
    );

    final preferMirrorFirst =
        downloadSource == DownloadSource.hfMirror ||
        downloadSource == DownloadSource.modelscope ||
        (downloadSource == DownloadSource.auto && preferChinaMirrors);

    final endpoints = preferMirrorFirst
        ? [...mirrorEndpoints, githubPrimary]
        : [githubPrimary, ...mirrorEndpoints];

    final ownClient = httpClient == null;
    final client = httpClient ?? http.Client();
    try {
      for (var i = 0; i < endpoints.length; i++) {
        final ep = endpoints[i];
        final hasMore = i < endpoints.length - 1;
        final fetched = await _tryFetchEndpoint(
          client: client,
          jsonUrl: ep.jsonUrl,
          sigUrl: ep.sigUrl,
          source: ep.source,
          activeDownloadSource: ep.activeSource,
          etag: (ep.useEtag && !forceRefresh && cachedResult != null)
              ? cachedEtag
              : null,
          cachedResult: cachedResult,
          prefs: prefs,
          nowMs: nowMs,
          timeout: hasMore
              ? const Duration(seconds: 6)
              : const Duration(seconds: 10),
        );
        if (fetched != null && _isRemoteNewerOrEqualThanBaked(fetched.updatedAt)) {
          if (applyToGlobalCatalog) {
            ModelCatalog.setDynamicModels(fetched.models);
          }
          return fetched;
        }
      }
    } finally {
      if (ownClient) client.close();
    }

    if (cachedResult != null) {
      if (applyToGlobalCatalog) {
        ModelCatalog.setDynamicModels(cachedResult.models);
      }
      return cachedResult;
    }

    if (applyToGlobalCatalog) {
      ModelCatalog.resetDynamicModels();
    }
    return DynamicCatalogResult(
      models: ModelCatalog.bakedIn,
      source: DynamicCatalogSource.bakedIn,
      updatedAt: kTarkhCatalogBakedUpdatedAt,
      errorReason: 'offline_or_unverified',
    );
  }

  Future<DynamicCatalogResult?> _tryFetchEndpoint({
    required http.Client client,
    required String jsonUrl,
    required String sigUrl,
    required DynamicCatalogSource source,
    required String activeDownloadSource,
    required String? etag,
    required DynamicCatalogResult? cachedResult,
    required SharedPreferences? prefs,
    required int nowMs,
    Duration timeout = const Duration(seconds: 10),
  }) async {
    try {
      final headers = <String, String>{
        'Accept': 'application/json',
        if (etag != null && etag.isNotEmpty) 'If-None-Match': etag,
      };
      final jsonResp = await client
          .get(Uri.parse(jsonUrl), headers: headers)
          .timeout(timeout);

      if (jsonResp.statusCode == 304 && cachedResult != null) {
        await prefs?.setInt(_prefTsKey, nowMs);
        return cachedResult;
      }
      if (jsonResp.statusCode != 200 || jsonResp.bodyBytes.isEmpty) {
        return null;
      }

      final sigResp = await client.get(Uri.parse(sigUrl)).timeout(timeout);
      if (sigResp.statusCode != 200 || sigResp.body.trim().isEmpty) {
        return null;
      }

      final sigHex = sigResp.body.trim();
      final verified = verifyAndParse(
        rawJsonBytes: jsonResp.bodyBytes,
        signatureHex: sigHex,
        source: source,
        activeDownloadSource: activeDownloadSource,
      );
      if (verified == null) return null;

      // Never poison local cache with an older remote catalog that will be
      // rejected in favor of a newer baked-in catalog.
      if (prefs != null && _isRemoteNewerOrEqualThanBaked(verified.updatedAt)) {
        await prefs.setString(_prefJsonKey, utf8.decode(jsonResp.bodyBytes));
        await prefs.setString(_prefSigKey, sigHex);
        await prefs.setInt(_prefTsKey, nowMs);
        final newEtag = jsonResp.headers['etag'];
        if (newEtag != null && newEtag.isNotEmpty) {
          await prefs.setString(_prefEtagKey, newEtag);
        }
      }
      return verified;
    } catch (_) {
      return null;
    }
  }
}
