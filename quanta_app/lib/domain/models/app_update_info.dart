import 'dart:convert';

/// Parsed semantic version supporting optional `v` prefix, pre-release labels,
/// and build metadata (per SemVer 2.0.0 precedence rules).
class SemanticVersion implements Comparable<SemanticVersion> {
  const SemanticVersion({
    required this.major,
    required this.minor,
    required this.patch,
    this.preRelease,
    this.buildMetadata,
  });

  final int major;
  final int minor;
  final int patch;
  final String? preRelease;
  final String? buildMetadata;

  /// Parses version strings such as `v2.2.2`, `2.3.0-rc.1`, `2.2.2+20202`, or `2.3`.
  static SemanticVersion? parse(String raw) {
    var trimmed = raw.trim();
    if (trimmed.isEmpty) return null;
    if (trimmed.startsWith('v') || trimmed.startsWith('V')) {
      trimmed = trimmed.substring(1).trim();
    }
    if (trimmed.isEmpty) return null;

    String? build;
    final plusIdx = trimmed.indexOf('+');
    if (plusIdx >= 0) {
      build = trimmed.substring(plusIdx + 1).trim();
      if (build.isEmpty) build = null;
      trimmed = trimmed.substring(0, plusIdx);
    }

    String? pre;
    final dashIdx = trimmed.indexOf('-');
    if (dashIdx >= 0) {
      pre = trimmed.substring(dashIdx + 1).trim();
      if (pre.isEmpty) return null;
      trimmed = trimmed.substring(0, dashIdx);
    }

    final parts = trimmed.split('.');
    if (parts.isEmpty || parts.length > 3) return null;
    final nums = <int>[];
    for (final part in parts) {
      if (part.isEmpty || !RegExp(r'^[0-9]+$').hasMatch(part)) return null;
      final parsed = int.tryParse(part);
      if (parsed == null || parsed < 0) return null;
      nums.add(parsed);
    }

    return SemanticVersion(
      major: nums[0],
      minor: nums.length > 1 ? nums[1] : 0,
      patch: nums.length > 2 ? nums[2] : 0,
      preRelease: pre,
      buildMetadata: build,
    );
  }

  /// Normalized version without leading `v` or build metadata (e.g. `2.3.0` or `2.3.0-rc.1`).
  String get normalized =>
      preRelease == null ? '$major.$minor.$patch' : '$major.$minor.$patch-$preRelease';

  /// Canonical display tag prefixed with `v` (e.g. `v2.3.0`).
  String get displayTag => 'v$normalized';

  @override
  int compareTo(SemanticVersion other) {
    if (major != other.major) return major.compareTo(other.major);
    if (minor != other.minor) return minor.compareTo(other.minor);
    if (patch != other.patch) return patch.compareTo(other.patch);

    final aPre = preRelease;
    final bPre = other.preRelease;
    if (aPre == null && bPre == null) return 0;
    // Stable release has higher precedence than a pre-release of the same core version.
    if (aPre == null) return 1;
    if (bPre == null) return -1;

    final aIds = aPre.split('.');
    final bIds = bPre.split('.');
    final minLen = aIds.length < bIds.length ? aIds.length : bIds.length;
    final numRe = RegExp(r'^[0-9]+$');
    for (var i = 0; i < minLen; i++) {
      final aId = aIds[i];
      final bId = bIds[i];
      if (aId == bId) continue;
      final aIsNum = numRe.hasMatch(aId);
      final bIsNum = numRe.hasMatch(bId);
      if (aIsNum && bIsNum) {
        return int.parse(aId).compareTo(int.parse(bId));
      }
      // Numeric identifiers always have lower precedence than non-numeric identifiers.
      if (aIsNum != bIsNum) return aIsNum ? -1 : 1;
      return aId.compareTo(bId);
    }
    return aIds.length.compareTo(bIds.length);
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is SemanticVersion &&
          major == other.major &&
          minor == other.minor &&
          patch == other.patch &&
          preRelease == other.preRelease);

  @override
  int get hashCode => Object.hash(major, minor, patch, preRelease);

  @override
  String toString() => normalized;
}

/// Parses a semantic version string (e.g. `v2.2.2`, `2.3.0-beta.1`, `2.2.2+20202`).
SemanticVersion? parseVersion(String raw) => SemanticVersion.parse(raw);

/// Returns `true` when [latest] is strictly newer than [current] using SemVer precedence.
bool isNewerVersion(String latest, String current) {
  final latestParsed = parseVersion(latest);
  final currentParsed = parseVersion(current);
  if (latestParsed == null || currentParsed == null) return false;
  return latestParsed.compareTo(currentParsed) > 0;
}

/// Normalizes a SHA-256 hex digest (stripping optional `sha256:` prefix) and validates 64 hex chars.
String? normalizeSha256Hex(String? raw) {
  if (raw == null) return null;
  var cleaned = raw.trim().toLowerCase();
  if (cleaned.startsWith('sha256:')) {
    cleaned = cleaned.substring(7).trim();
  }
  if (!RegExp(r'^[0-9a-f]{64}$').hasMatch(cleaned)) return null;
  return cleaned;
}

/// Extracts the expected SHA-256 hex digest for [assetName] from a `SHA256SUMS.txt` file.
/// Supports both `<hash>  <file>` and `<hash> *<file>` formats and path-prefixed entries.
String? parseSha256SumsForAsset(String content, String assetName) {
  final targetBase = _baseFileName(assetName).toLowerCase();
  if (targetBase.isEmpty) return null;

  final lineRe = RegExp(r'^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$');
  for (final rawLine in const LineSplitter().convert(content)) {
    final line = rawLine.trim();
    if (line.isEmpty || line.startsWith('#')) continue;
    final match = lineRe.firstMatch(line);
    if (match == null) continue;
    final hash = match.group(1)!.toLowerCase();
    final entryName = _baseFileName(match.group(2)!.trim()).toLowerCase();
    if (entryName == targetBase) {
      return hash;
    }
  }
  return null;
}

String _baseFileName(String raw) {
  final cleaned = raw.trim().replaceAll('\\', '/');
  final slash = cleaned.lastIndexOf('/');
  return slash >= 0 ? cleaned.substring(slash + 1) : cleaned;
}

/// Validates that a GitHub release asset URL belongs strictly to `https://github.com/RubenTorney/tarkh/`.
bool isTrustedTarkhReleaseUrl(String? rawUrl) {
  final trimmed = (rawUrl ?? '').trim();
  if (trimmed.isEmpty || trimmed.contains('..') || trimmed.contains('\\')) {
    return false;
  }
  final uri = Uri.tryParse(trimmed);
  if (uri == null || uri.scheme != 'https') return false;
  if (uri.userInfo.isNotEmpty) return false;
  if (uri.host.toLowerCase() != 'github.com') return false;
  return uri.path.toLowerCase().startsWith('/rubentorney/tarkh/');
}

/// Lifecycle phase for an Android APK download and verification flow.
enum AppUpdateDownloadPhase {
  idle,
  downloading,
  verifying,
  permissionRequired,
  readyToInstall,
  installing,
  error;

  static AppUpdateDownloadPhase fromWire(String? raw) => switch (raw?.trim()) {
    'downloading' => AppUpdateDownloadPhase.downloading,
    'verifying' => AppUpdateDownloadPhase.verifying,
    'permissionRequired' => AppUpdateDownloadPhase.permissionRequired,
    'readyToInstall' => AppUpdateDownloadPhase.readyToInstall,
    'installing' => AppUpdateDownloadPhase.installing,
    'error' => AppUpdateDownloadPhase.error,
    _ => AppUpdateDownloadPhase.idle,
  };
}

/// Snapshot of native Android APK update download, verification, and installer launch state.
class AppUpdateDownloadState {
  const AppUpdateDownloadState({
    this.phase = AppUpdateDownloadPhase.idle,
    this.downloadedBytes = 0,
    this.totalBytes = 0,
    this.fraction = 0.0,
    this.fileName = '',
    this.sha256,
    this.verified = false,
    this.message,
  });

  factory AppUpdateDownloadState.fromMap(Map<Object?, Object?> map) {
    final downloaded = (map['downloadedBytes'] as num?)?.toInt() ?? 0;
    final total = (map['totalBytes'] as num?)?.toInt() ?? 0;
    final rawFraction = (map['fraction'] as num?)?.toDouble();
    final derivedFraction = rawFraction != null && rawFraction.isFinite
        ? rawFraction.clamp(0.0, 1.0)
        : (total > 0 ? (downloaded / total).clamp(0.0, 1.0) : 0.0);
    return AppUpdateDownloadState(
      phase: AppUpdateDownloadPhase.fromWire(
        (map['phase'] as String?) ?? (map['status'] as String?),
      ),
      downloadedBytes: downloaded,
      totalBytes: total,
      fraction: derivedFraction,
      fileName: (map['fileName'] as String?) ?? '',
      sha256: normalizeSha256Hex(map['sha256'] as String?),
      verified: map['verified'] == true,
      message: (map['message'] as String?) ?? (map['error'] as String?),
    );
  }

  final AppUpdateDownloadPhase phase;
  final int downloadedBytes;
  final int totalBytes;
  final double fraction;
  final String fileName;
  final String? sha256;
  final bool verified;
  final String? message;

  bool get isActive =>
      phase == AppUpdateDownloadPhase.downloading ||
      phase == AppUpdateDownloadPhase.verifying;

  bool get hasCachedApkReady =>
      phase == AppUpdateDownloadPhase.permissionRequired ||
      phase == AppUpdateDownloadPhase.readyToInstall ||
      phase == AppUpdateDownloadPhase.installing;
}

/// Immutable GitHub Release update status model for Tarkh Mobile.
class AppUpdateInfo {
  const AppUpdateInfo({
    required this.currentVersion,
    required this.latestVersion,
    required this.hasUpdate,
    required this.releaseTitle,
    required this.releaseNotes,
    required this.releaseUrl,
    this.apkDownloadUrl,
    this.apkAssetName,
    this.apkSizeBytes,
    this.expectedSha256,
    this.sha256SumsUrl,
    this.publishedAt,
    required this.checkedAt,
    this.error,
  });

  factory AppUpdateInfo.upToDate({
    required String currentVersion,
    required DateTime checkedAt,
    String releaseUrl = 'https://github.com/RubenTorney/tarkh/releases/latest',
  }) {
    final norm = parseVersion(currentVersion)?.normalized ?? currentVersion.trim();
    return AppUpdateInfo(
      currentVersion: norm,
      latestVersion: norm,
      hasUpdate: false,
      releaseTitle: 'Tarkh v$norm',
      releaseNotes: '',
      releaseUrl: releaseUrl,
      checkedAt: checkedAt,
    );
  }

  factory AppUpdateInfo.withError({
    required String currentVersion,
    required DateTime checkedAt,
    required String error,
    String releaseUrl = 'https://github.com/RubenTorney/tarkh/releases/latest',
  }) {
    final norm = parseVersion(currentVersion)?.normalized ?? currentVersion.trim();
    return AppUpdateInfo(
      currentVersion: norm,
      latestVersion: norm,
      hasUpdate: false,
      releaseTitle: '',
      releaseNotes: '',
      releaseUrl: releaseUrl,
      checkedAt: checkedAt,
      error: error,
    );
  }

  /// Parses the response body of `GET /repos/RubenTorney/tarkh/releases/latest`.
  static AppUpdateInfo? fromGitHubReleaseJson(
    Map<String, dynamic> json, {
    required String currentVersion,
    DateTime? checkedAt,
  }) {
    if (json['draft'] == true) return null;
    final rawTag = (json['tag_name'] as String?)?.trim() ?? '';
    final rawName = (json['name'] as String?)?.trim() ?? '';
    final latestParsed = parseVersion(rawTag) ?? parseVersion(rawName);
    if (latestParsed == null) return null;

    final currentNorm =
        parseVersion(currentVersion)?.normalized ?? currentVersion.trim();
    final latestNorm = latestParsed.normalized;
    final hasUpdate = isNewerVersion(latestNorm, currentNorm);

    final rawReleaseUrl = (json['html_url'] as String?)?.trim() ?? '';
    final releaseUrl = isTrustedTarkhReleaseUrl(rawReleaseUrl)
        ? rawReleaseUrl
        : 'https://github.com/RubenTorney/tarkh/releases/latest';

    String? apkUrl;
    String? apkName;
    int? apkSize;
    String? assetDigestSha256;
    int bestApkScore = -1;
    String? sumsUrl;

    final rawAssets = json['assets'];
    if (rawAssets is List) {
      for (final item in rawAssets) {
        if (item is! Map) continue;
        final name = (item['name'] as String?)?.trim() ?? '';
        final dlUrl = (item['browser_download_url'] as String?)?.trim() ?? '';
        if (name.isEmpty || !isTrustedTarkhReleaseUrl(dlUrl)) continue;
        final lower = name.toLowerCase();

        if (lower == 'sha256sums.txt' ||
            lower == 'sha256sums' ||
            lower.endsWith('.sha256sums.txt')) {
          sumsUrl ??= dlUrl;
          continue;
        }

        if (!lower.endsWith('.apk')) continue;
        final score = _scoreAndroidArm64Apk(lower);
        if (score > bestApkScore) {
          bestApkScore = score;
          apkUrl = dlUrl;
          apkName = name;
          apkSize = (item['size'] as num?)?.toInt();
          assetDigestSha256 = normalizeSha256Hex(item['digest'] as String?);
        }
      }
    }

    return AppUpdateInfo(
      currentVersion: currentNorm,
      latestVersion: latestNorm,
      hasUpdate: hasUpdate,
      releaseTitle: rawName.isNotEmpty ? rawName : 'Tarkh v$latestNorm',
      releaseNotes: (json['body'] as String?)?.trim() ?? '',
      releaseUrl: releaseUrl,
      apkDownloadUrl: apkUrl,
      apkAssetName: apkName,
      apkSizeBytes: apkSize,
      expectedSha256: assetDigestSha256,
      sha256SumsUrl: sumsUrl,
      publishedAt: DateTime.tryParse((json['published_at'] as String?) ?? ''),
      checkedAt: checkedAt ?? DateTime.now(),
    );
  }

  static int _scoreAndroidArm64Apk(String lowerName) {
    final hasArm64 = lowerName.contains('arm64') || lowerName.contains('aarch64');
    if (!hasArm64) return -1;
    if (lowerName.contains('tarkh') && lowerName.contains('android-arm64')) {
      return 3;
    }
    if (lowerName.contains('tarkh') && lowerName.contains('arm64')) {
      return 2;
    }
    return 1;
  }

  final String currentVersion;
  final String latestVersion;
  final bool hasUpdate;
  final String releaseTitle;
  final String releaseNotes;
  final String releaseUrl;
  final String? apkDownloadUrl;
  final String? apkAssetName;
  final int? apkSizeBytes;
  final String? expectedSha256;
  final String? sha256SumsUrl;
  final DateTime? publishedAt;
  final DateTime checkedAt;
  final String? error;

  String get currentVersionTag =>
      currentVersion.startsWith('v') ? currentVersion : 'v$currentVersion';

  String get latestVersionTag =>
      latestVersion.startsWith('v') ? latestVersion : 'v$latestVersion';

  bool get hasVerifiedChecksum => normalizeSha256Hex(expectedSha256) != null;

  String? get shortSha256 {
    final norm = normalizeSha256Hex(expectedSha256);
    if (norm == null) return null;
    return '${norm.substring(0, 12)}...${norm.substring(norm.length - 6)}';
  }

  /// Concise plain-text summary of GitHub release notes for compact cards.
  String conciseReleaseNotes({int maxLines = 5, int maxChars = 360}) {
    if (releaseNotes.trim().isEmpty) return '';
    final lines = <String>[];
    for (final raw in const LineSplitter().convert(releaseNotes)) {
      final cleaned = raw
          .replaceFirst(RegExp(r'^#{1,6}\s+'), '')
          .replaceAll('**', '')
          .replaceAll('`', '')
          .replaceAll('\u2014', ' - ')
          .trim();
      if (cleaned.isEmpty) continue;
      if (cleaned.startsWith('![') || cleaned.startsWith('<img')) continue;
      lines.add(cleaned);
      if (lines.length >= maxLines) break;
    }
    final joined = lines.join('\n');
    if (joined.length <= maxChars) return joined;
    return '${joined.substring(0, maxChars - 3).trimRight()}...';
  }

  AppUpdateInfo copyWith({
    String? currentVersion,
    String? latestVersion,
    bool? hasUpdate,
    String? releaseTitle,
    String? releaseNotes,
    String? releaseUrl,
    String? apkDownloadUrl,
    String? apkAssetName,
    int? apkSizeBytes,
    String? expectedSha256,
    String? sha256SumsUrl,
    DateTime? publishedAt,
    DateTime? checkedAt,
    String? error,
    bool clearError = false,
  }) {
    return AppUpdateInfo(
      currentVersion: currentVersion ?? this.currentVersion,
      latestVersion: latestVersion ?? this.latestVersion,
      hasUpdate: hasUpdate ?? this.hasUpdate,
      releaseTitle: releaseTitle ?? this.releaseTitle,
      releaseNotes: releaseNotes ?? this.releaseNotes,
      releaseUrl: releaseUrl ?? this.releaseUrl,
      apkDownloadUrl: apkDownloadUrl ?? this.apkDownloadUrl,
      apkAssetName: apkAssetName ?? this.apkAssetName,
      apkSizeBytes: apkSizeBytes ?? this.apkSizeBytes,
      expectedSha256: expectedSha256 ?? this.expectedSha256,
      sha256SumsUrl: sha256SumsUrl ?? this.sha256SumsUrl,
      publishedAt: publishedAt ?? this.publishedAt,
      checkedAt: checkedAt ?? this.checkedAt,
      error: clearError ? null : (error ?? this.error),
    );
  }

  Map<String, Object?> toJson() => {
    'currentVersion': currentVersion,
    'latestVersion': latestVersion,
    'hasUpdate': hasUpdate,
    'releaseTitle': releaseTitle,
    'releaseNotes': releaseNotes,
    'releaseUrl': releaseUrl,
    'apkDownloadUrl': apkDownloadUrl,
    'apkAssetName': apkAssetName,
    'apkSizeBytes': apkSizeBytes,
    'expectedSha256': expectedSha256,
    'sha256SumsUrl': sha256SumsUrl,
    'publishedAt': publishedAt?.toUtc().toIso8601String(),
    'checkedAt': checkedAt.toUtc().toIso8601String(),
  };

  static AppUpdateInfo? fromCacheJson(
    Map<String, dynamic> json, {
    required String currentVersion,
  }) {
    final latest = (json['latestVersion'] as String?)?.trim() ?? '';
    final checkedRaw = (json['checkedAt'] as String?)?.trim() ?? '';
    final checkedAt = DateTime.tryParse(checkedRaw);
    if (latest.isEmpty || checkedAt == null) return null;

    final currentNorm =
        parseVersion(currentVersion)?.normalized ?? currentVersion.trim();
    final latestNorm = parseVersion(latest)?.normalized ?? latest;
    final apkUrl = json['apkDownloadUrl'] as String?;
    final releaseUrl = json['releaseUrl'] as String?;
    final sumsUrl = json['sha256SumsUrl'] as String?;

    return AppUpdateInfo(
      currentVersion: currentNorm,
      latestVersion: latestNorm,
      hasUpdate: isNewerVersion(latestNorm, currentNorm),
      releaseTitle: (json['releaseTitle'] as String?) ?? 'Tarkh v$latestNorm',
      releaseNotes: (json['releaseNotes'] as String?) ?? '',
      releaseUrl: isTrustedTarkhReleaseUrl(releaseUrl)
          ? releaseUrl!
          : 'https://github.com/RubenTorney/tarkh/releases/latest',
      apkDownloadUrl: isTrustedTarkhReleaseUrl(apkUrl) ? apkUrl : null,
      apkAssetName: json['apkAssetName'] as String?,
      apkSizeBytes: (json['apkSizeBytes'] as num?)?.toInt(),
      expectedSha256: normalizeSha256Hex(json['expectedSha256'] as String?),
      sha256SumsUrl: isTrustedTarkhReleaseUrl(sumsUrl) ? sumsUrl : null,
      publishedAt: DateTime.tryParse((json['publishedAt'] as String?) ?? ''),
      checkedAt: checkedAt.toLocal(),
    );
  }
}
