import 'dart:convert';

import 'context_benchmark.dart';

/// Privacy-safe 1-click GitHub Issue generators for Tarkh community benchmarks
/// (`hardware-bench.yml`, schema `tarkh-bench-report-v2`) and diagnostic bug
/// reports (`bug_report.yml`).
///
/// Strict privacy invariant: NEVER includes user prompts, chat messages,
/// API keys, IP addresses, MAC addresses, device serials, IMEI, Android ID,
/// UDID, hostnames, user-assigned device names, or full local filesystem paths.
class GitHubReportService {
  GitHubReportService._();

  static const String repoOwner = 'RubenTorney';
  static const String repoName = 'tarkh';
  static const String schemaVersion = 'tarkh-bench-report-v2';
  static const String engineVersion = '2.4.0';
  static const String appVersion = '2.4.0+24000';
  static const int maxUrlLength = 7000;
  static const int maxDiagnosticLogLines = 30;

  /// Formats a short display version for issue titles (e.g. `2.4.0+24000` -> `v2.4.0`).
  /// Falls back to `v2` when [rawVersion] is empty or does not match a semantic version.
  static String formatShortVersion(String? rawVersion) {
    final trimmed = (rawVersion ?? '').trim();
    if (trimmed.isEmpty) return 'v2';
    final withoutBuild = trimmed.split('+').first.trim();
    final normalized = withoutBuild.replaceFirst(RegExp(r'^[vV]+'), '');
    if (!RegExp(r'^\d+\.\d+(?:\.\d+)?(?:-[0-9A-Za-z.\-]+)?$').hasMatch(normalized)) {
      return 'v2';
    }
    return 'v$normalized';
  }

  static double? _roundOrNull(double? value, int decimals) {
    if (value == null || !value.isFinite) return null;
    final factor = switch (decimals) {
      1 => 10.0,
      2 => 100.0,
      _ => 1.0,
    };
    return (value * factor).round() / factor;
  }

  static String? thermalStatusLabel(int? status) => switch (status) {
    null => null,
    <= 0 => 'none',
    1 => 'light',
    2 => 'moderate',
    3 => 'severe',
    4 => 'critical',
    5 => 'emergency',
    _ => 'shutdown',
  };

  /// Sanitizes an optional anonymous hardware token (manufacturer, model code,
  /// SoC, GPU, OS version), stripping control chars and any sensitive patterns.
  static String? sanitizeHardwareField(String? raw) {
    final trimmed = (raw ?? '').replaceAll(RegExp(r'[\r\n\t]+'), ' ').trim();
    if (trimmed.isEmpty) return null;
    final cleaned = _redactSensitiveTokens(trimmed).trim();
    if (cleaned.isEmpty ||
        cleaned.toLowerCase() == 'unknown' ||
        cleaned.toLowerCase() == 'none') {
      return null;
    }
    return cleaned;
  }

  /// Extracts only the final filename segment and redacts any path prefix.
  static String sanitizeBasename(String? raw, {String fallback = 'none'}) {
    final trimmed = (raw ?? '').trim();
    if (trimmed.isEmpty) return fallback;
    final clean = trimmed.replaceFirst(RegExp(r'^folder:', caseSensitive: false), '');
    final segments = clean
        .split(RegExp(r'[\\/]+'))
        .where((s) => s.trim().isNotEmpty)
        .toList();
    if (segments.isEmpty) return fallback;
    var base = segments.last.trim();
    if (base.toLowerCase() == 'model.tarkh' && segments.length >= 2) {
      base = '${segments[segments.length - 2]}/model.tarkh';
    }
    return _redactSensitiveTokens(base);
  }

  /// Redacts tokens, API keys, IP addresses, MACs, emails, serials, hostnames,
  /// possessive user device names, and user home/data paths.
  static String _redactSensitiveTokens(String input) {
    var out = input;
    // Bearer / Tarkh / OpenAI / Hugging Face API keys
    out = out.replaceAll(
      RegExp(r'Bearer\s+[A-Za-z0-9._\-]+', caseSensitive: false),
      'Bearer [redacted]',
    );
    out = out.replaceAll(
      RegExp(r'\b(?:tkp?|sk)-[A-Za-z0-9_\-]{8,}\b'),
      'tk-[redacted]',
    );
    out = out.replaceAll(
      RegExp(r'\bhf_[A-Za-z0-9]{10,}\b'),
      'hf_[redacted]',
    );
    // IPv4 addresses
    out = out.replaceAll(
      RegExp(r'\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b'),
      '[ip-redacted]',
    );
    // IPv6 literals
    out = out.replaceAll(
      RegExp(r'\[[0-9a-fA-F:]{3,}\](?::\d+)?'),
      '[ip-redacted]',
    );
    // Email addresses
    out = out.replaceAll(
      RegExp(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'),
      '[email-redacted]',
    );
    // Serial / IMEI / UDID / Android ID / hostname / user device_name tokens
    out = out.replaceAll(
      RegExp(
        r'\b(?:serial|imei|udid|android_id|hostname|device_name)\s*[:=]\s*\S+',
        caseSensitive: false,
      ),
      '[id-redacted]',
    );
    // MAC addresses (colon or hyphen separated)
    out = out.replaceAll(
      RegExp(r'\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b'),
      '[mac-redacted]',
    );
    // Possessive personal device names (e.g. "Alice's iPhone", "Bob's MacBook")
    out = out.replaceAll(
      RegExp(
        r"\b[A-Za-zÀ-ÖØ-öø-ÿ0-9._-]{1,32}['’]s\s+(?:iPhone|iPad|MacBook|Mac|Phone|Galaxy|Pixel|Tablet|Device|Laptop|Desktop)\b",
        caseSensitive: false,
      ),
      '[device-redacted]',
    );
    // Unix filesystem user/app paths -> keep only basename
    out = out.replaceAllMapped(
      RegExp(r'(?:/(?:storage|data|Users|home|var|mnt|private)/[^\s,"' '\x27]+)'),
      (m) {
        final full = m.group(0) ?? '';
        final base = full.split('/').where((s) => s.isNotEmpty).lastOrNull ?? '';
        return base.isEmpty ? '[path]' : '<path>/$base';
      },
    );
    // Windows user paths -> keep only basename
    out = out.replaceAllMapped(
      RegExp(r'\b[A-Za-z]:\\(?:Users|ProgramData|Temp)\\[^\s,"' '\x27]+', caseSensitive: false),
      (m) {
        final full = m.group(0) ?? '';
        final base = full.split('\\').where((s) => s.isNotEmpty).lastOrNull ?? '';
        return base.isEmpty ? '[path]' : '<path>/$base';
      },
    );
    return out;
  }

  /// Filters and sanitizes engine diagnostic logs: strips any chat/prompt
  /// payload lines, redacts secrets/IPs/paths, and retains the last [maxLines].
  static List<String> sanitizeLogLines(
    Iterable<String> rawLines, {
    int maxLines = maxDiagnosticLogLines,
  }) {
    final chatLeakPattern = RegExp(
      r'("messages"\s*:|"content"\s*:|"prompt"\s*:|^\s*(?:user|assistant|system)\s*:|'
      r'\[Résultats de recherche|\[Live Web Search|\[Deep Research|\[Compacted Context|\[Mémoire compactée)',
      caseSensitive: false,
    );
    final sanitized = <String>[];
    for (final raw in rawLines) {
      final line = raw.replaceAll(RegExp(r'[\r\n]+'), ' ').trim();
      if (line.isEmpty) continue;
      if (chatLeakPattern.hasMatch(line)) continue;
      var clean = _redactSensitiveTokens(line);
      if (clean.length > 220) {
        clean = '${clean.substring(0, 220)}…';
      }
      sanitized.add(clean);
    }
    if (sanitized.length <= maxLines) return sanitized;
    return sanitized.sublist(sanitized.length - maxLines);
  }

  /// Builds a strictly anonymous `tarkh-bench-report-v2` JSON string with
  /// structured `device_profile`, `runtime_config`, `performance`, `timings`,
  /// `thermal_profile`, `cpu_freqs`, `cache_profile`, enriched `context_spans`,
  /// and backward-compatible top-level summary fields.
  static String buildBenchmarkReportJson({
    required String device,
    required String os,
    required int ramTotalMib,
    int? ramAvailMib,
    String isa = 'arm64',
    required String modelBasename,
    String? drafterBasename,
    bool useGpuPrefill = false,
    int threads = 4,
    required int contextSize,
    String kvFormat = 'q8',
    String powerProfile = 'sweetSpot',
    double? prefillTps,
    double? decodeTps,
    double? ttftMs,
    double? prefillMs,
    double? decodeMs,
    double? specAccPct,
    double? specMeanLen,
    double? tempC,
    double? tempStartC,
    double? tempPeakC,
    double? tempEndC,
    double? cpuDieTempC,
    int? thermalStatusPeak,
    int? batteryPctStart,
    int? batteryPctEnd,
    int? batteryPct,
    bool? isCharging,
    double? batteryWatts,
    int? cpuMaxCapStartMhz,
    int? cpuMaxCapEndMhz,
    int? cpuCurMhz,
    String? deviceManufacturer,
    String? deviceModel,
    String? socModel,
    String? gpuName,
    String? osVersion,
    int? cpuCores,
    int? kvUsedTokens,
    int? kvMaxTokens,
    double? kvRamMib,
    double? kvSpillMib,
    double? kvPrefixCacheHitPct,
    bool? mflashEnabled,
    double? mflashHitPct,
    double? expertPoolMib,
    double? expertPoolHitPct,
    int? swapUsedMib,
    List<ContextBenchResult> contextSpans = const [],
  }) {
    final safeDevice = _redactSensitiveTokens(device.trim()).isEmpty
        ? 'Mobile Device'
        : _redactSensitiveTokens(device.trim());
    final safeOs = os.trim().toLowerCase();
    final safeIsa = isa.trim().isEmpty ? 'portable' : isa.trim();
    final safeModel = sanitizeBasename(modelBasename, fallback: 'unknown');
    final safeDrafter = sanitizeBasename(drafterBasename, fallback: 'none');
    final computeMode = useGpuPrefill ? 'hybrid' : 'cpu';
    final clampedTotalMib = ramTotalMib.clamp(0, 1024 * 1024);
    final clampedAvailMib = ramAvailMib?.clamp(0, 1024 * 1024);
    final clampedSwapMib = swapUsedMib?.clamp(0, 1024 * 1024);

    final safeManufacturer = sanitizeHardwareField(deviceManufacturer);
    final safeModelCode = sanitizeHardwareField(deviceModel);
    final safeSoc = sanitizeHardwareField(socModel);
    final safeGpu = sanitizeHardwareField(gpuName);
    final safeOsVersion = sanitizeHardwareField(osVersion);
    final safeCpuCores = (cpuCores != null && cpuCores > 0) ? cpuCores : null;

    final msPerTok = (decodeTps != null && decodeTps.isFinite && decodeTps > 0)
        ? (1000.0 / decodeTps)
        : null;
    final effectivePrefillMs = prefillMs ?? ttftMs;
    final effectiveTtftMs = ttftMs ?? prefillMs;

    final effTempStart = tempStartC ?? tempC;
    final effTempEnd = tempEndC ?? tempC;
    double? effTempPeak = tempPeakC;
    for (final candidate in [tempC, effTempStart, effTempEnd]) {
      if (candidate != null && candidate.isFinite) {
        if (effTempPeak == null || candidate > effTempPeak) {
          effTempPeak = candidate;
        }
      }
    }
    final summaryTempC = tempC ?? effTempEnd ?? effTempPeak ?? effTempStart;

    final clampedBatStart = batteryPctStart?.clamp(0, 100);
    final clampedBatEnd = batteryPctEnd?.clamp(0, 100);
    final clampedBatCurrent = (batteryPct ?? clampedBatEnd ?? clampedBatStart)
        ?.clamp(0, 100);

    final freqThrottled =
        (cpuMaxCapStartMhz != null &&
            cpuMaxCapEndMhz != null &&
            cpuMaxCapStartMhz > 0)
        ? cpuMaxCapEndMhz < (cpuMaxCapStartMhz * 0.92).round()
        : null;
    final thermalThrottled =
        ((thermalStatusPeak != null && thermalStatusPeak >= 2) ||
            freqThrottled == true)
        ? true
        : (thermalStatusPeak != null || freqThrottled != null ? false : null);

    final measuredSpans = contextSpans
        .where((r) => r.prefillRate != null || r.decodeRate != null)
        .map((r) {
          final spanMsPerTok =
              (r.decodeRate != null && r.decodeRate!.isFinite && r.decodeRate! > 0)
              ? (1000.0 / r.decodeRate!)
              : null;
          return <String, Object?>{
            'prompt_tokens': r.promptTokens,
            'decode_tokens': r.decodeTokens,
            if (r.cacheHitTokens > 0) 'cache_hit_tokens': r.cacheHitTokens,
            if (r.cacheHitTokens > 0)
              'kv_prefix_cache_hit_pct': _roundOrNull(r.cacheHitPercent, 1),
            if (r.prefillRate != null)
              'prefill_tps': _roundOrNull(r.prefillRate, 2),
            if (r.decodeRate != null)
              'decode_tps': _roundOrNull(r.decodeRate, 2),
            if (spanMsPerTok != null)
              'ms_per_tok': _roundOrNull(spanMsPerTok, 2),
            if (r.ttftMs != null) 'ttft_ms': _roundOrNull(r.ttftMs, 1),
            if (r.prefillMs != null) 'prefill_ms': _roundOrNull(r.prefillMs, 1),
            if (r.decodeMs != null) 'decode_ms': _roundOrNull(r.decodeMs, 1),
            if (r.kvRamMib != null) 'kv_ram_mib': _roundOrNull(r.kvRamMib, 1),
            if (r.kvSpillMib != null)
              'kv_spill_mib': _roundOrNull(r.kvSpillMib, 1),
            if (r.tempC != null) 'temp_c': _roundOrNull(r.tempC, 1),
            if (r.cpuDieTempC != null)
              'cpu_die_temp_c': _roundOrNull(r.cpuDieTempC, 1),
            if (r.thermalStatus != null) 'thermal_status': r.thermalStatus,
            if (r.cpuMaxFreqMhz != null) 'cpu_max_cap_mhz': r.cpuMaxFreqMhz,
            if (r.batteryPct != null)
              'battery_pct': r.batteryPct!.clamp(0, 100),
            if (r.specAccPct != null)
              'spec_acc_pct': _roundOrNull(r.specAccPct, 1),
            if (r.specMeanLen != null)
              'spec_mean_len': _roundOrNull(r.specMeanLen, 2),
            if (r.mflashHitPct != null)
              'mflash_hit_pct': _roundOrNull(r.mflashHitPct, 1),
          };
        })
        .toList(growable: false);

    final deviceProfile = <String, Object?>{
      'manufacturer': safeManufacturer,
      'model': safeModelCode,
      'soc': safeSoc,
      'gpu': safeGpu,
      'os': safeOs,
      'os_version': safeOsVersion,
      'isa': safeIsa,
      'cpu_cores': safeCpuCores,
      'ram_total_mib': clampedTotalMib,
      'ram_avail_mib': clampedAvailMib,
    };

    final runtimeConfig = <String, Object?>{
      'model_basename': safeModel,
      'drafter': safeDrafter,
      'compute_mode': computeMode,
      'threads': threads,
      'ctx': contextSize,
      'kv_format': kvFormat,
      'power_profile': powerProfile,
    };

    final performance = <String, Object?>{
      'prefill_tps': _roundOrNull(prefillTps, 2),
      'decode_tps': _roundOrNull(decodeTps, 2),
      'ttft_ms': _roundOrNull(effectiveTtftMs, 1),
      'ms_per_tok': _roundOrNull(msPerTok, 2),
      'spec_acc_pct': _roundOrNull(specAccPct, 1),
      'spec_mean_len': _roundOrNull(specMeanLen, 2),
    };

    final timings = <String, Object?>{
      'ttft_ms': _roundOrNull(effectiveTtftMs, 1),
      'prefill_ms': _roundOrNull(effectivePrefillMs, 1),
      'decode_ms': _roundOrNull(decodeMs, 1),
      'ms_per_tok': _roundOrNull(msPerTok, 2),
      'prefill_tps': _roundOrNull(prefillTps, 2),
      'decode_tps': _roundOrNull(decodeTps, 2),
      'spec_acc_pct': _roundOrNull(specAccPct, 1),
      'spec_mean_len': _roundOrNull(specMeanLen, 2),
    };

    final thermalProfile = <String, Object?>{
      'temp_start_c': _roundOrNull(effTempStart, 1),
      'temp_peak_c': _roundOrNull(effTempPeak, 1),
      'temp_end_c': _roundOrNull(effTempEnd, 1),
      'battery_temp_c': <String, Object?>{
        'start': _roundOrNull(effTempStart, 1),
        'peak': _roundOrNull(effTempPeak, 1),
        'end': _roundOrNull(effTempEnd, 1),
      },
      'cpu_die_temp_c': _roundOrNull(cpuDieTempC, 1),
      'thermal_status_peak': thermalStatusPeak,
      'thermal_status_label': thermalStatusLabel(thermalStatusPeak),
      'thermal_throttled': thermalThrottled,
      'battery_pct_start': clampedBatStart,
      'battery_pct_end': clampedBatEnd,
      'battery_pct': clampedBatCurrent,
      'is_charging': isCharging,
      'battery_watts': _roundOrNull(batteryWatts, 2),
    };

    final cpuFreqs = <String, Object?>{
      'cpu_max_cap_start_mhz': cpuMaxCapStartMhz,
      'cpu_max_cap_end_mhz': cpuMaxCapEndMhz,
      'cpu_cur_mhz': cpuCurMhz,
      'freq_throttled': freqThrottled,
    };

    final cacheProfile = <String, Object?>{
      'kv_used_tokens': kvUsedTokens,
      'kv_max_tokens': kvMaxTokens ?? contextSize,
      'kv_ram_mib': _roundOrNull(kvRamMib, 1),
      'kv_spill_mib': _roundOrNull(kvSpillMib, 1),
      'kv_prefix_cache_hit_pct': _roundOrNull(kvPrefixCacheHitPct, 1),
      'mflash_enabled': mflashEnabled,
      'mflash_hit_pct': _roundOrNull(mflashHitPct, 1),
      'expert_pool_mib': _roundOrNull(expertPoolMib, 1),
      'expert_pool_hit_pct': _roundOrNull(expertPoolHitPct, 1),
      'swap_used_mib': clampedSwapMib,
    };

    final payload = <String, Object?>{
      // Top-level backward-compatible summary fields
      'schema_version': schemaVersion,
      'engine_version': engineVersion,
      'app_version': appVersion,
      'os': safeOs,
      'device': safeDevice,
      'isa': safeIsa,
      'ram_total_mib': clampedTotalMib,
      'ram_avail_mib': ?clampedAvailMib,
      'model_basename': safeModel,
      'drafter': safeDrafter,
      'compute_mode': computeMode,
      'threads': threads,
      'ctx': contextSize,
      'kv_format': kvFormat,
      'power_profile': powerProfile,
      'prefill_tps': _roundOrNull(prefillTps, 2),
      'decode_tps': _roundOrNull(decodeTps, 2),
      'ttft_ms': _roundOrNull(effectiveTtftMs, 1),
      'temp_c': _roundOrNull(summaryTempC, 1),
      if (batteryWatts != null) 'battery_watts': _roundOrNull(batteryWatts, 2),
      // Structured v2 telemetry sections
      'device_profile': deviceProfile,
      'runtime_config': runtimeConfig,
      'performance': performance,
      'timings': timings,
      'thermal_profile': thermalProfile,
      'cpu_freqs': cpuFreqs,
      'cache_profile': cacheProfile,
      if (measuredSpans.isNotEmpty) 'context_spans': measuredSpans,
    };
    return const JsonEncoder.withIndent('  ').convert(payload);
  }

  /// Builds a pre-filled GitHub Issue URI targeting `hardware-bench.yml`,
  /// ensuring the encoded URL stays safely below browser/GitHub URL ceilings.
  static ({Uri uri, String fullJson, bool truncatedInUrl}) buildBenchmarkIssueUri({
    required String device,
    required String modelBasename,
    required String jsonReport,
    bool useGpuPrefill = false,
  }) {
    final safeDevice = _redactSensitiveTokens(device.trim()).isEmpty
        ? 'Mobile Device'
        : _redactSensitiveTokens(device.trim());
    final safeModel = sanitizeBasename(modelBasename, fallback: 'Tarkh Model');
    final title = '[Bench] $safeDevice — $safeModel';
    final computeModeOption = useGpuPrefill
        ? 'hybrid (GPU Prefill + CPU Decode)'
        : 'cpu (Pure CPU — NEON TBL / AVX2)';

    Uri makeUri(String reportParam) => Uri.https(
      'github.com',
      '/$repoOwner/$repoName/issues/new',
      {
        'template': 'hardware-bench.yml',
        'title': title,
        'device': safeDevice,
        'compute_mode': computeModeOption,
        'json_report': reportParam,
      },
    );

    final fullUri = makeUri(jsonReport);
    if (fullUri.toString().length <= maxUrlLength) {
      return (uri: fullUri, fullJson: jsonReport, truncatedInUrl: false);
    }

    // Truncate JSON safely for the URL while keeping the full JSON for clipboard.
    const notice =
        '\n// [Truncated to fit URL — full tarkh-bench-report-v2 JSON copied to clipboard]';
    var budget = 2400;
    Uri candidate = makeUri(
      '${jsonReport.substring(0, budget.clamp(0, jsonReport.length))}$notice',
    );
    while (candidate.toString().length > maxUrlLength && budget > 400) {
      budget -= 400;
      candidate = makeUri(
        '${jsonReport.substring(0, budget.clamp(0, jsonReport.length))}$notice',
      );
    }
    return (uri: candidate, fullJson: jsonReport, truncatedInUrl: true);
  }

  /// Builds a privacy-safe diagnostic summary and pre-filled GitHub Issue URI
  /// targeting `bug_report.yml`.
  static ({Uri uri, String diagnosticText}) buildBugReportIssueUri({
    required String platform,
    String? appVersion,
    String? loadedModel,
    required int contextSize,
    String kvFormat = 'q8',
    String powerProfile = 'sweetSpot',
    String isa = 'portable',
    int? ramAvailBytes,
    int? ramTotalBytes,
    int? swapUsedBytes,
    int? thermalStatus,
    double? batteryTempC,
    Iterable<String> engineLogs = const [],
  }) {
    final safeModel = sanitizeBasename(loadedModel, fallback: 'none');
    final safeLogs = sanitizeLogLines(engineLogs, maxLines: maxDiagnosticLogLines);
    final resolvedAppVersion = appVersion == null
        ? GitHubReportService.appVersion
        : (appVersion.trim().isEmpty
            ? 'unknown'
            : _redactSensitiveTokens(appVersion.trim()));
    final shortVersion = formatShortVersion(resolvedAppVersion);

    String fmtGib(int? bytes) {
      if (bytes == null || bytes <= 0) return 'unknown';
      return '${(bytes / (1024 * 1024 * 1024)).toStringAsFixed(2)} GiB';
    }

    final swapMib = (swapUsedBytes != null && swapUsedBytes > 0)
        ? '${(swapUsedBytes / (1024 * 1024)).round()} MiB'
        : '0 MiB';
    final thermalLine = [
      if (thermalStatus != null) 'status=$thermalStatus',
      if (batteryTempC != null && batteryTempC.isFinite)
        'battery=${batteryTempC.toStringAsFixed(1)}°C',
    ].join(', ');

    final buf = StringBuffer()
      ..writeln('### Environment & Diagnostics (Privacy-Safe)')
      ..writeln('- **App version:** `$resolvedAppVersion`')
      ..writeln('- **Platform:** `${_redactSensitiveTokens(platform)}`')
      ..writeln('- **Engine ISA:** `$isa`')
      ..writeln('- **Loaded model:** `$safeModel`')
      ..writeln('- **Context / KV / Power:** `$contextSize tok` / `$kvFormat` / `$powerProfile`')
      ..writeln(
        '- **RAM:** `${fmtGib(ramAvailBytes)}` avail / `${fmtGib(ramTotalBytes)}` total (ZRAM swap: `$swapMib`)',
      )
      ..writeln(
        '- **Thermal:** `${thermalLine.isEmpty ? 'unknown' : thermalLine}`',
      )
      ..writeln()
      ..writeln('### Steps to Reproduce')
      ..writeln('1. ')
      ..writeln('2. ')
      ..writeln()
      ..writeln('### Expected vs Actual Behavior')
      ..writeln('- Expected: ')
      ..writeln('- Actual: ')
      ..writeln();

    if (safeLogs.isNotEmpty) {
      buf
        ..writeln('### Sanitized Engine Logs (last ${safeLogs.length} lines)')
        ..writeln('```text');
      for (final line in safeLogs) {
        buf.writeln(line);
      }
      buf
        ..writeln('```')
        ..writeln();
    }

    buf.writeln(
      '_Privacy check: zero chat messages, prompts, API keys, IPs, or device serials were included._',
    );

    final fullDiagnostic = buf.toString();
    final title = safeModel == 'none'
        ? '[Bug] Tarkh $shortVersion ($platform)'
        : '[Bug] Tarkh $shortVersion - $safeModel';

    Uri makeUri(String bodyParam) => Uri.https(
      'github.com',
      '/$repoOwner/$repoName/issues/new',
      {
        'template': 'bug_report.yml',
        'title': title,
        'body': bodyParam,
      },
    );

    var uri = makeUri(fullDiagnostic);
    if (uri.toString().length > maxUrlLength) {
      const suffix =
          '\n\n_(Truncated to fit URL — full diagnostic report copied to clipboard)_';
      var limit = 2600;
      uri = makeUri(
        '${fullDiagnostic.substring(0, limit.clamp(0, fullDiagnostic.length))}$suffix',
      );
      while (uri.toString().length > maxUrlLength && limit > 400) {
        limit -= 400;
        uri = makeUri(
          '${fullDiagnostic.substring(0, limit.clamp(0, fullDiagnostic.length))}$suffix',
        );
      }
    }

    return (uri: uri, diagnosticText: fullDiagnostic);
  }
}
