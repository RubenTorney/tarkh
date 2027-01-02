import 'app_language.dart';

/// User-selectable download source preference for models, vision modules,
/// voice packs (TTS / Neural STT), and signed catalog refreshes.
enum DownloadSource {
  /// Automatically selects the best source for the user's region and falls
  /// back across mirrors if the primary fails or times out.
  auto,

  /// Prefer ModelScope (`www.modelscope.cn`) first, with automatic fallback to
  /// `hf-mirror.com` and official HuggingFace if a repo is unmirrored (404) or
  /// unreachable.
  modelscope,

  /// Prefer `hf-mirror.com` first, with automatic fallback to ModelScope and
  /// official HuggingFace.
  hfMirror,

  /// Prefer official `huggingface.co` first, with automatic fallback to
  /// `hf-mirror.com` and ModelScope on failure or timeout.
  huggingface;

  /// Canonical storage/IPC key.
  String get code => name;

  static DownloadSource fromCode(String? raw) {
    final norm = raw?.trim().toLowerCase() ?? '';
    return switch (norm) {
      'modelscope' || 'modelscope.cn' || 'ms' => DownloadSource.modelscope,
      'hfmirror' || 'hf-mirror' || 'hf_mirror' || 'hf-mirror.com' =>
        DownloadSource.hfMirror,
      'huggingface' || 'huggingface.co' || 'hf' => DownloadSource.huggingface,
      _ => DownloadSource.auto,
    };
  }

  /// Display title shown in Settings and the source picker.
  String label(AppLanguage lang) => switch (this) {
    DownloadSource.auto => lang.text(
      'Auto (recommended)',
      'Auto (recommandé)',
    ),
    DownloadSource.modelscope => 'ModelScope',
    DownloadSource.hfMirror => 'hf-mirror.com',
    DownloadSource.huggingface => lang.text(
      'HuggingFace official',
      'HuggingFace officiel',
    ),
  };

  /// Compact badge label suitable for progress banners and filter chips.
  String shortLabel(AppLanguage lang) => switch (this) {
    DownloadSource.auto => lang.text('Auto', 'Auto'),
    DownloadSource.modelscope => 'ModelScope',
    DownloadSource.hfMirror => 'hf-mirror.com',
    DownloadSource.huggingface => 'HuggingFace',
  };

  /// Short helper description explaining priority and automatic failover.
  String description(AppLanguage lang) => switch (this) {
    DownloadSource.auto => lang.text(
      'Automatically chooses the best source and falls back on timeout or error.',
      'Choisit automatiquement la meilleure source et bascule en cas d’échec ou de délai dépassé.',
    ),
    DownloadSource.modelscope => lang.text(
      'Tries modelscope.cn first; automatically falls back to hf-mirror.com if a file is not mirrored.',
      'Essaie modelscope.cn en premier ; bascule automatiquement sur hf-mirror.com si un fichier n’y est pas.',
    ),
    DownloadSource.hfMirror => lang.text(
      'Uses hf-mirror.com first (fast in mainland China) with automatic fallback.',
      'Utilise hf-mirror.com en premier (rapide en Chine continentale) avec bascule automatique.',
    ),
    DownloadSource.huggingface => lang.text(
      'Uses official huggingface.co first, falling back to mirrors on error or timeout.',
      'Utilise huggingface.co officiel en premier, avec bascule vers les miroirs en cas d’erreur.',
    ),
  };

  /// Formats a runtime `activeSource` code reported by native or Dart downloaders.
  static String formatActiveSource(String? rawCode, AppLanguage lang) {
    final norm = rawCode?.trim().toLowerCase() ?? '';
    if (norm.isEmpty) return '';
    return switch (norm) {
      'modelscope' || 'modelscope.cn' => 'ModelScope',
      'hfmirror' || 'hf-mirror' || 'hf_mirror' || 'hf-mirror.com' =>
        'hf-mirror.com',
      'huggingface' || 'huggingface.co' => 'HuggingFace',
      'github' => 'GitHub',
      'direct' => lang.text('Direct', 'Direct'),
      _ => rawCode!.trim(),
    };
  }
}

/// A concrete resolved URL candidate paired with its download source.
class DownloadSourceCandidate {
  const DownloadSourceCandidate({
    required this.source,
    required this.url,
    this.repoKey,
    this.isDirect = false,
  });

  final DownloadSource source;
  final String url;

  /// Canonical `owner/repo` identifier when parsed from a HF/mirror URL.
  final String? repoKey;

  /// True when [url] is a non-hub custom/local URL passed through unchanged.
  final bool isDirect;

  String get sourceCode => isDirect ? 'direct' : source.code;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is DownloadSourceCandidate &&
          other.source == source &&
          other.url == url &&
          other.repoKey == repoKey &&
          other.isDirect == isDirect;

  @override
  int get hashCode => Object.hash(source, url, repoKey, isDirect);

  @override
  String toString() => 'DownloadSourceCandidate($sourceCode, $url)';
}

/// Parsed representation of a HuggingFace / hf-mirror / ModelScope direct file URL.
class ParsedHubFileUrl {
  const ParsedHubFileUrl({
    required this.owner,
    required this.repo,
    required this.revision,
    required this.filePath,
    this.query,
    this.fromModelScope = false,
  });

  final String owner;
  final String repo;
  final String revision;
  final String filePath;
  final String? query;
  final bool fromModelScope;

  String get repoKey => '$owner/$repo';
}

/// Shared URL resolver and failover priority planner for all Tarkh downloads
/// (LLM `.tarkh`/`.gguf` bundles, Vision `mmproj`, `.steer`, Voice TTS/STT,
/// and Ed25519-signed catalog refreshes).
class DownloadSourceResolver {
  const DownloadSourceResolver._();

  static const String huggingFaceHost = 'huggingface.co';
  static const String hfMirrorHost = 'hf-mirror.com';
  static const String modelScopeHost = 'www.modelscope.cn';

  static const Set<String> _chinaTimeZones = {
    'asia/shanghai',
    'asia/chongqing',
    'asia/harbin',
    'asia/urumqi',
    'asia/kashgar',
    'prc',
  };

  /// Heuristic region hint used ONLY in [DownloadSource.auto] mode so users in
  /// mainland China try `hf-mirror.com` first instead of hanging on a blocked
  /// `huggingface.co` TCP handshake.
  static bool prefersChinaMirrors({
    AppLanguage? language,
    String? countryCode,
    String? timeZoneName,
  }) {
    if (language == AppLanguage.zh) return true;
    final country = countryCode?.trim().toUpperCase() ?? '';
    if (country == 'CN') return true;
    final tz = timeZoneName?.trim().toLowerCase() ?? '';
    if (tz.isNotEmpty && _chinaTimeZones.contains(tz)) return true;
    return false;
  }

  /// Returns the deterministic failover order of concrete sources for [preference].
  static List<DownloadSource> priorityOrder(
    DownloadSource preference, {
    bool preferChinaMirrors = false,
  }) {
    return switch (preference) {
      DownloadSource.auto =>
        preferChinaMirrors
            ? const [
                DownloadSource.hfMirror,
                DownloadSource.modelscope,
                DownloadSource.huggingface,
              ]
            : const [
                DownloadSource.huggingface,
                DownloadSource.hfMirror,
                DownloadSource.modelscope,
              ],
      DownloadSource.modelscope => const [
        DownloadSource.modelscope,
        DownloadSource.hfMirror,
        DownloadSource.huggingface,
      ],
      DownloadSource.hfMirror => const [
        DownloadSource.hfMirror,
        DownloadSource.modelscope,
        DownloadSource.huggingface,
      ],
      DownloadSource.huggingface => const [
        DownloadSource.huggingface,
        DownloadSource.hfMirror,
        DownloadSource.modelscope,
      ],
    };
  }

  /// Returns the primary concrete source that will be attempted first.
  static DownloadSource primarySourceFor(
    DownloadSource preference, {
    bool preferChinaMirrors = false,
  }) => priorityOrder(
    preference,
    preferChinaMirrors: preferChinaMirrors,
  ).first;

  static bool _isHuggingFaceHost(String host) {
    final h = host.toLowerCase();
    return h == 'huggingface.co' || h == 'www.huggingface.co';
  }

  static bool _isHfMirrorHost(String host) {
    final h = host.toLowerCase();
    return h == 'hf-mirror.com' || h == 'www.hf-mirror.com';
  }

  static bool _isModelScopeHost(String host) {
    final h = host.toLowerCase();
    return h == 'modelscope.cn' || h == 'www.modelscope.cn';
  }

  /// Parses direct `/resolve/{revision}/{path}` URLs from HuggingFace,
  /// `hf-mirror.com`, or ModelScope (`/models/{owner}/{repo}/resolve/...`).
  static ParsedHubFileUrl? parseHubFileUrl(String rawUrl) {
    final trimmed = rawUrl.trim();
    if (trimmed.isEmpty) return null;
    final uri = Uri.tryParse(trimmed);
    if (uri == null || !uri.hasScheme) return null;
    final scheme = uri.scheme.toLowerCase();
    if (scheme != 'https' && scheme != 'http') return null;

    final host = uri.host.toLowerCase();
    final segs = uri.pathSegments.where((s) => s.isNotEmpty).toList();
    final query = uri.hasQuery && uri.query.isNotEmpty ? uri.query : null;

    if (_isHuggingFaceHost(host) || _isHfMirrorHost(host)) {
      // /{owner}/{repo}/resolve/{revision}/{filePath...}
      if (segs.length >= 5 && segs[2] == 'resolve') {
        return ParsedHubFileUrl(
          owner: segs[0],
          repo: segs[1],
          revision: segs[3],
          filePath: segs.sublist(4).join('/'),
          query: query,
          fromModelScope: false,
        );
      }
      return null;
    }

    if (_isModelScopeHost(host)) {
      // /models/{owner}/{repo}/resolve/{revision}/{filePath...}
      if (segs.length >= 6 && segs[0] == 'models' && segs[3] == 'resolve') {
        return ParsedHubFileUrl(
          owner: segs[1],
          repo: segs[2],
          revision: segs[4],
          filePath: segs.sublist(5).join('/'),
          query: query,
          fromModelScope: true,
        );
      }
      return null;
    }

    return null;
  }

  /// Builds a direct download URL for a parsed hub file on [concreteSource].
  static String buildHubFileUrl(
    ParsedHubFileUrl parsed,
    DownloadSource concreteSource,
  ) {
    final suffix = (parsed.query != null && parsed.query!.isNotEmpty)
        ? '?${parsed.query}'
        : '';
    switch (concreteSource) {
      case DownloadSource.modelscope:
        final msRev = parsed.revision == 'main' ? 'master' : parsed.revision;
        return 'https://$modelScopeHost/models/${parsed.owner}/${parsed.repo}/resolve/$msRev/${parsed.filePath}$suffix';
      case DownloadSource.hfMirror:
        final hfRev = (parsed.fromModelScope && parsed.revision == 'master')
            ? 'main'
            : parsed.revision;
        return 'https://$hfMirrorHost/${parsed.owner}/${parsed.repo}/resolve/$hfRev/${parsed.filePath}$suffix';
      case DownloadSource.huggingface:
      case DownloadSource.auto:
        final hfRev = (parsed.fromModelScope && parsed.revision == 'master')
            ? 'main'
            : parsed.revision;
        return 'https://$huggingFaceHost/${parsed.owner}/${parsed.repo}/resolve/$hfRev/${parsed.filePath}$suffix';
    }
  }

  /// Resolves an ordered, deduplicated list of download candidates for [rawUrl].
  ///
  /// - Hub file URLs (`huggingface.co`, `hf-mirror.com`, `modelscope.cn`) expand
  ///   into all 3 mirrors ordered by [priorityOrder].
  /// - Non-hub URLs (e.g. `http://127.0.0.1:...` or GitHub raw) pass through
  ///   untouched as a single candidate so custom/local endpoints never break.
  static List<DownloadSourceCandidate> resolveCandidates(
    String rawUrl, {
    DownloadSource preference = DownloadSource.auto,
    bool preferChinaMirrors = false,
  }) {
    final trimmed = rawUrl.trim();
    if (trimmed.isEmpty) return const [];
    final parsed = parseHubFileUrl(trimmed);
    if (parsed == null) {
      return [
        DownloadSourceCandidate(
          source: DownloadSource.huggingface,
          url: trimmed,
          isDirect: true,
        ),
      ];
    }

    final order = priorityOrder(
      preference,
      preferChinaMirrors: preferChinaMirrors,
    );
    final seenUrls = <String>{};
    final out = <DownloadSourceCandidate>[];
    for (final src in order) {
      final url = buildHubFileUrl(parsed, src);
      if (seenUrls.add(url)) {
        out.add(
          DownloadSourceCandidate(
            source: src,
            url: url,
            repoKey: parsed.repoKey,
          ),
        );
      }
    }
    return List.unmodifiable(out);
  }

  /// Rewrites a browser/copy URL (direct file, repo page, or `/models?search=`)
  /// for the user's selected [preference].
  static String resolveBrowserUrl(
    String rawUrl, {
    DownloadSource preference = DownloadSource.auto,
    bool preferChinaMirrors = false,
  }) {
    final trimmed = rawUrl.trim();
    if (trimmed.isEmpty) return trimmed;
    final target = primarySourceFor(
      preference,
      preferChinaMirrors: preferChinaMirrors,
    );

    final parsedFile = parseHubFileUrl(trimmed);
    if (parsedFile != null) {
      return buildHubFileUrl(parsedFile, target);
    }

    final uri = Uri.tryParse(trimmed);
    if (uri == null || !uri.hasScheme) return trimmed;
    final host = uri.host.toLowerCase();
    if (!_isHuggingFaceHost(host) &&
        !_isHfMirrorHost(host) &&
        !_isModelScopeHost(host)) {
      return trimmed;
    }

    if (target == DownloadSource.hfMirror) {
      if (_isModelScopeHost(host)) {
        final segs = uri.pathSegments.where((s) => s.isNotEmpty).toList();
        if (segs.length >= 3 && segs[0] == 'models') {
          return 'https://$hfMirrorHost/${segs[1]}/${segs[2]}';
        }
        final name = uri.queryParameters['name'];
        if (name != null && name.isNotEmpty) {
          return Uri.https(hfMirrorHost, '/models', {
            'search': name,
            'sort': 'downloads',
          }).toString();
        }
      }
      return uri.replace(scheme: 'https', host: hfMirrorHost).toString();
    }

    if (target == DownloadSource.huggingface) {
      if (_isModelScopeHost(host)) {
        final segs = uri.pathSegments.where((s) => s.isNotEmpty).toList();
        if (segs.length >= 3 && segs[0] == 'models') {
          return 'https://$huggingFaceHost/${segs[1]}/${segs[2]}';
        }
        final name = uri.queryParameters['name'];
        if (name != null && name.isNotEmpty) {
          return Uri.https(huggingFaceHost, '/models', {
            'search': name,
            'sort': 'downloads',
          }).toString();
        }
      }
      return uri.replace(scheme: 'https', host: huggingFaceHost).toString();
    }

    if (target == DownloadSource.modelscope) {
      if (_isModelScopeHost(host)) return trimmed;
      final segs = uri.pathSegments.where((s) => s.isNotEmpty).toList();
      if (segs.length == 1 && segs[0] == 'models') {
        final search = uri.queryParameters['search']?.trim() ?? '';
        if (search.isNotEmpty) {
          return Uri.https(modelScopeHost, '/models', {
            'name': search,
          }).toString();
        }
        return 'https://$modelScopeHost/models';
      }
      if (segs.length >= 2 && segs[0] != 'models' && segs[0] != 'datasets') {
        return 'https://$modelScopeHost/models/${segs[0]}/${segs[1]}';
      }
      return 'https://$modelScopeHost/models';
    }

    return trimmed;
  }
}
