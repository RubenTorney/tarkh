import 'dart:async';
import 'dart:convert';

import 'package:http/http.dart' as http;

import 'llama_client.dart';

const int maxBenchmarkPrompt = 32768;
const int maxExtendedBenchmarkPrompt = 262144;
const List<int> benchmarkSpans = [128, 512, 2048, 8192, 16384, 32768];
const List<int> extendedBenchmarkSpans = [
  2048,
  8192,
  16384,
  32768,
  65536,
  131072,
  262144,
];

class ContextBenchResult {
  const ContextBenchResult({
    required this.promptTokens,
    this.decodeTokens,
    this.prefillRate,
    this.decodeRate,
    this.cacheHitTokens = 0,
    this.detail,
    this.ttftMs,
    this.prefillMs,
    this.decodeMs,
    this.kvRamMib,
    this.kvSpillMib,
    this.tempC,
    this.cpuDieTempC,
    this.thermalStatus,
    this.cpuMaxFreqMhz,
    this.batteryPct,
    this.specAccPct,
    this.specMeanLen,
    this.mflashHitPct,
  });

  final int promptTokens;
  final int? decodeTokens;
  final double? prefillRate;
  final double? decodeRate;
  final int cacheHitTokens;
  final String? detail;
  final double? ttftMs;
  final double? prefillMs;
  final double? decodeMs;
  final double? kvRamMib;
  final double? kvSpillMib;
  final double? tempC;
  final double? cpuDieTempC;
  final int? thermalStatus;
  final int? cpuMaxFreqMhz;
  final int? batteryPct;
  final double? specAccPct;
  final double? specMeanLen;
  final double? mflashHitPct;

  double get cacheHitPercent =>
      promptTokens > 0 ? (100.0 * cacheHitTokens / promptTokens) : 0.0;

  ContextBenchResult copyWith({
    int? promptTokens,
    int? decodeTokens,
    double? prefillRate,
    double? decodeRate,
    int? cacheHitTokens,
    String? detail,
    double? ttftMs,
    double? prefillMs,
    double? decodeMs,
    double? kvRamMib,
    double? kvSpillMib,
    double? tempC,
    double? cpuDieTempC,
    int? thermalStatus,
    int? cpuMaxFreqMhz,
    int? batteryPct,
    double? specAccPct,
    double? specMeanLen,
    double? mflashHitPct,
  }) => ContextBenchResult(
    promptTokens: promptTokens ?? this.promptTokens,
    decodeTokens: decodeTokens ?? this.decodeTokens,
    prefillRate: prefillRate ?? this.prefillRate,
    decodeRate: decodeRate ?? this.decodeRate,
    cacheHitTokens: cacheHitTokens ?? this.cacheHitTokens,
    detail: detail ?? this.detail,
    ttftMs: ttftMs ?? this.ttftMs,
    prefillMs: prefillMs ?? this.prefillMs,
    decodeMs: decodeMs ?? this.decodeMs,
    kvRamMib: kvRamMib ?? this.kvRamMib,
    kvSpillMib: kvSpillMib ?? this.kvSpillMib,
    tempC: tempC ?? this.tempC,
    cpuDieTempC: cpuDieTempC ?? this.cpuDieTempC,
    thermalStatus: thermalStatus ?? this.thermalStatus,
    cpuMaxFreqMhz: cpuMaxFreqMhz ?? this.cpuMaxFreqMhz,
    batteryPct: batteryPct ?? this.batteryPct,
    specAccPct: specAccPct ?? this.specAccPct,
    specMeanLen: specMeanLen ?? this.specMeanLen,
    mflashHitPct: mflashHitPct ?? this.mflashHitPct,
  );
}

class ContextBenchmark {
  const ContextBenchmark(this.client, this.base, this.key, this.model);

  final http.Client client;
  final String base;
  final String key;
  final String model;

  static const _domains = [
    ('auth', 'TokenVerifier', 'session_ttl', 'revoke_jti'),
    ('router', 'EdgeRouter', 'route_table', 'dispatch_req'),
    ('storage', 'WalJournal', 'page_crc32', 'flush_batch'),
    ('metrics', 'TelemetrySink', 'hist_buckets', 'emit_gauge'),
    ('queue', 'PriorityBroker', 'dead_letter', 'enqueue_job'),
    ('cache', 'LruSlabCache', 'slab_bytes', 'pin_hot_key'),
    ('crypto', 'EnvelopeCipher', 'key_epoch', 'seal_payload'),
    ('circuit', 'CircuitGuard', 'cooldown_ms', 'probe_half'),
  ];

  /// Builds a non-repetitive realistic multi-module code corpus (~targetTokens)
  /// so speculative acceptance reflects real developer workloads instead of
  /// repeating the same sentence hundreds of times.
  static String buildRealisticCodeCorpus(int targetTokens) {
    final targetChars = (targetTokens * 4.2).round().clamp(600, 1400000);
    final buf = StringBuffer(
      'Review the following multi-file Python service codebase and answer '
      'concisely with a concrete code improvement.\n\n',
    );
    var idx = 1;
    while (buf.length < targetChars) {
      final (dom, cls, fld, fn) = _domains[(idx - 1) % _domains.length];
      final port = 8100 + (idx * 7) % 1800;
      final limit = 128 + (idx * 31) % 4096;
      buf.writeln('# File: src/$dom/${dom}_svc_$idx.py (port=$port limit=$limit)');
      buf.writeln('class ${cls}V$idx:');
      buf.writeln('    def __init__(self, node_id: str, cap: int = $limit):');
      buf.writeln('        self.node_id = node_id');
      buf.writeln('        self.$fld = {}');
      buf.writeln('        self.cap = cap');
      buf.writeln('    def $fn(self, key: str, weight: int) -> int:');
      buf.writeln('        prev = self.$fld.get(key, 0)');
      buf.writeln('        self.$fld[key] = min(self.cap, prev + weight)');
      buf.writeln('        return self.$fld[key]');
      buf.writeln();
      idx++;
    }
    return buf.toString();
  }

  static const _sample =
      'The station opens early each morning. Local trains connect the small '
      'villages with the market. A map lists departures for the whole week. '
      'Passengers read the signs and carry their bags to the platform. ';

  Future<int> contextSize() async {
    final props = await _request('props');
    final settings = props['default_generation_settings'];
    final context = settings is Map ? settings['n_ctx'] : null;
    if (context is! int || context <= 0) {
      throw const LlamaException(
        'Context size is unavailable from /props.',
        'Fenêtre de contexte indisponible sur /props.',
      );
    }
    return context;
  }

  Future<List<int>> tokens({int? targetTokens}) async {
    final content = targetTokens == null
        ? _sample
        : buildRealisticCodeCorpus(targetTokens);
    final data = await _request(
      'tokenize',
      body: {'content': content, 'add_special': true},
    );
    final tokens = data['tokens'];
    if (tokens is! List ||
        tokens.length < 3 ||
        tokens.any((token) => token is! int)) {
      throw const LlamaException(
        'The engine did not return benchmark tokens.',
        'Le moteur ne renvoie pas les tokens de test.',
      );
    }
    return tokens.cast<int>();
  }

  Future<ContextBenchResult> measure(
    List<int> source, {
    required int promptTokens,
    required int decodeTokens,
    bool reuseCache = false,
  }) async {
    final prompt = List.generate(
      promptTokens,
      (index) => index < source.length
          ? source[index]
          : source[1 + (index - 1) % (source.length - 1)],
    );
    final payload = await _request(
      'completion',
      body: {
        'prompt': prompt,
        'n_predict': decodeTokens,
        'cache_prompt': reuseCache,
        'ignore_eos': true,
        'temperature': 0,
        'stream': false,
      },
    );
    final timings = payload['timings'];
    final promptN = timings is Map ? (timings['prompt_n'] as num?)?.toInt() : null;
    final cacheN = timings is Map ? ((timings['cache_n'] as num?)?.toInt() ?? 0) : 0;
    if (timings is! Map || promptN == null) {
      throw const LlamaException(
        'The engine did not prefill all requested tokens.',
        'Le moteur n’a pas prérempli tous les tokens demandés.',
      );
    }
    if (reuseCache) {
      if (promptN + cacheN < promptTokens - 2) {
        throw const LlamaException(
          'The engine did not process the full incremental context.',
          'Le moteur n’a pas traité tout le contexte incrémental.',
        );
      }
    } else if (promptN != promptTokens || cacheN != 0) {
      throw const LlamaException(
        'The engine did not prefill all requested tokens.',
        'Le moteur n’a pas prérempli tous les tokens demandés.',
      );
    }
    final generated = timings['predicted_n'];
    if (generated is int && generated != decodeTokens) {
      throw LlamaException(
        'The engine decoded $generated of $decodeTokens requested tokens.',
        'Le moteur a décodé $generated tokens sur les $decodeTokens demandés.',
      );
    }
    final prefill = timings['prompt_per_second'];
    final decode = timings['predicted_per_second'];
    if (generated is! int ||
        generated <= 0 ||
        prefill is! num ||
        decode is! num ||
        !prefill.isFinite ||
        prefill <= 0 ||
        !decode.isFinite ||
        decode <= 0) {
      throw const LlamaException(
        'Prefill and decode timings are unavailable.',
        'Les mesures de préremplissage et de décodage sont indisponibles.',
      );
    }
    final prefillD = prefill.toDouble();
    final decodeD = decode.toDouble();
    final rawPromptMs = (timings['prompt_ms'] as num?)?.toDouble();
    final prefillMs = (rawPromptMs != null && rawPromptMs.isFinite && rawPromptMs > 0)
        ? rawPromptMs
        : (promptN > 0 ? (promptN * 1000.0 / prefillD) : null);
    final rawPredictedMs = (timings['predicted_ms'] as num?)?.toDouble();
    final decodeMs =
        (rawPredictedMs != null && rawPredictedMs.isFinite && rawPredictedMs > 0)
        ? rawPredictedMs
        : (generated * 1000.0 / decodeD);
    final rawSpecAcc = (timings['spec_acc_pct'] as num?)?.toDouble();
    final specDrafted = (timings['spec_drafted'] as num?)?.toInt();
    final specAccepted = (timings['spec_accepted'] as num?)?.toInt();
    final specAccPct =
        (specDrafted != null && specDrafted > 0 && specAccepted != null)
        ? (100.0 * specAccepted / specDrafted)
        : (rawSpecAcc != null && rawSpecAcc.isFinite && rawSpecAcc >= 0
              ? rawSpecAcc
              : null);
    final rawSpecMean = (timings['spec_mean_len'] as num?)?.toDouble();
    final specMeanLen =
        (rawSpecMean != null && rawSpecMean.isFinite && rawSpecMean > 0)
        ? rawSpecMean
        : null;
    final rawKvRam = (timings['kv_ram_mib'] ?? timings['kv_ram_mb']) as num?;
    final kvRamMib = (rawKvRam != null && rawKvRam.toDouble().isFinite && rawKvRam >= 0)
        ? rawKvRam.toDouble()
        : null;
    final rawKvSpill = (timings['kv_spill_mib'] ?? timings['kv_spill_mb']) as num?;
    final kvSpillMib =
        (rawKvSpill != null && rawKvSpill.toDouble().isFinite && rawKvSpill >= 0)
        ? rawKvSpill.toDouble()
        : null;
    final rawMflashHit = (timings['mflash_hit_pct'] as num?)?.toDouble();
    final mflashHitPct =
        (rawMflashHit != null && rawMflashHit.isFinite && rawMflashHit >= 0)
        ? rawMflashHit
        : null;
    return ContextBenchResult(
      promptTokens: promptTokens,
      decodeTokens: generated,
      prefillRate: prefillD,
      decodeRate: decodeD,
      cacheHitTokens: cacheN,
      ttftMs: prefillMs,
      prefillMs: prefillMs,
      decodeMs: decodeMs,
      kvRamMib: kvRamMib,
      kvSpillMib: kvSpillMib,
      specAccPct: specAccPct,
      specMeanLen: specMeanLen,
      mflashHitPct: mflashHitPct,
    );
  }

  /// Best-effort fetch of live runtime telemetry (`GET /tarkh/telemetry`).
  /// Returns `null` cleanly if the server does not expose Tarkh telemetry.
  Future<EngineTelemetry?> fetchTelemetry() async {
    try {
      final data = await _request('tarkh/telemetry');
      return EngineTelemetry.fromJson(data);
    } catch (_) {
      return null;
    }
  }

  Future<Map<String, dynamic>> _request(
    String path, {
    Map<String, Object?>? body,
  }) async {
    final endpoint = base.endsWith('/v1')
        ? base.substring(0, base.length - 3)
        : base;
    final url = Uri.parse('$endpoint/$path');
    final request = http.Request(
      body == null ? 'GET' : 'POST',
      path == 'props' ? url.replace(queryParameters: {'model': model}) : url,
    )..followRedirects = false;
    if (key.isNotEmpty) request.headers['authorization'] = 'Bearer $key';
    if (body != null) {
      request.headers['content-type'] = 'application/json';
      request.body = jsonEncode({...body, 'model': model});
    }
    final timeout = path == 'completion'
        ? const Duration(minutes: 30)
        : const Duration(seconds: 8);
    final streamed = await client.send(request).timeout(timeout);
    final response = await http.Response.fromStream(streamed).timeout(timeout);
    if (response.statusCode != 200) {
      try {
        final data = jsonDecode(utf8.decode(response.bodyBytes));
        final error = data is Map ? data['error'] : null;
        final message = error is Map ? error['message'] : error;
        if (message is String && message.isNotEmpty) {
          throw LlamaException(message);
        }
      } on FormatException {
        // Compatible servers can return an HTML or plain-text error.
      }
      throw LlamaException(
        'The engine returned HTTP ${response.statusCode} on /$path.',
        'Le moteur a répondu HTTP ${response.statusCode} sur /$path.',
      );
    }
    final decoded = jsonDecode(utf8.decode(response.bodyBytes));
    if (decoded is! Map<String, dynamic>) {
      throw LlamaException(
        'Invalid engine response on /$path.',
        'Réponse invalide du moteur sur /$path.',
      );
    }
    return decoded;
  }
}
