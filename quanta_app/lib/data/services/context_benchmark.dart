import 'dart:async';
import 'dart:convert';

import 'package:http/http.dart' as http;

import 'llama_client.dart';

const int maxBenchmarkPrompt = 32768;
const List<int> benchmarkSpans = [128, 512, 2048, 8192, 16384, 32768];

class ContextBenchResult {
  const ContextBenchResult({
    required this.promptTokens,
    this.decodeTokens,
    this.prefillRate,
    this.decodeRate,
    this.detail,
  });

  final int promptTokens;
  final int? decodeTokens;
  final double? prefillRate;
  final double? decodeRate;
  final String? detail;
}

class ContextBenchmark {
  const ContextBenchmark(this.client, this.base, this.key, this.model);

  final http.Client client;
  final String base;
  final String key;
  final String model;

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

  Future<List<int>> tokens() async {
    final data = await _request(
      'tokenize',
      body: {'content': _sample, 'add_special': true},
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
        'cache_prompt': false,
        'ignore_eos': true,
        'temperature': 0,
        'stream': false,
      },
    );
    final timings = payload['timings'];
    if (timings is! Map ||
        timings['prompt_n'] != promptTokens ||
        (timings['cache_n'] is num && timings['cache_n'] != 0)) {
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
    return ContextBenchResult(
      promptTokens: promptTokens,
      decodeTokens: generated,
      prefillRate: prefill.toDouble(),
      decodeRate: decode.toDouble(),
    );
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
