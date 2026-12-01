import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:quanta_app/data/services/context_benchmark.dart';
import 'package:quanta_app/data/services/llama_client.dart';

void main() {
  test(
    'measures 32,768 exact prefill tokens and decode in the same request',
    () async {
      final client = MockClient((request) async {
        expect(request.headers['authorization'], 'Bearer session-key');
        expect(request.followRedirects, isFalse);
        if (request.url.path == '/llm/props') {
          expect(request.url.queryParameters['model'], 'quanta-local');
          return http.Response(
            '{"default_generation_settings":{"n_ctx":33792}}',
            200,
          );
        }
        final body = jsonDecode(request.body) as Map;
        expect(body['model'], 'quanta-local');
        if (request.url.path == '/llm/tokenize') {
          expect(body['add_special'], isTrue);
          return http.Response('{"tokens":[0,3,4,5]}', 200);
        }
        expect(request.url.path, '/llm/completion');
        final prompt = body['prompt'] as List;
        expect(prompt.length, maxBenchmarkPrompt);
        expect(prompt.where((token) => token == 0), hasLength(1));
        expect(body['cache_prompt'], isFalse);
        expect(body['n_predict'], 64);
        expect(body['ignore_eos'], isTrue);
        return http.Response('''
        {"timings":{"prompt_n":32768,"cache_n":0,
        "predicted_n":64,"prompt_per_second":50,"predicted_per_second":15}}
      ''', 200);
      });
      addTearDown(client.close);
      final benchmark = ContextBenchmark(
        client,
        'https://localhost/llm/v1',
        'session-key',
        'quanta-local',
      );
      expect(await benchmark.contextSize(), 33792);
      final result = await benchmark.measure(
        await benchmark.tokens(),
        promptTokens: maxBenchmarkPrompt,
        decodeTokens: 64,
      );
      expect(result.promptTokens, 32768);
      expect(result.prefillRate, 50);
      expect(result.decodeRate, 15);
      expect(result.decodeTokens, 64);
    },
  );

  test(
    'rejects timings when the engine skips or caches part of the prompt',
    () async {
      final client = MockClient(
        (_) async => http.Response('''
      {"timings":{"prompt_n":122,"cache_n":6,"predicted_n":64,
      "prompt_per_second":50,"predicted_per_second":15}}
    ''', 200),
      );
      addTearDown(client.close);
      final benchmark = ContextBenchmark(
        client,
        'http://localhost:8080/v1',
        '',
        'quanta-local',
      );
      await expectLater(
        benchmark.measure([0, 3, 4], promptTokens: 128, decodeTokens: 64),
        throwsA(isA<LlamaException>()),
      );
    },
  );

  test('rejects a decode that ends before the requested token count', () async {
    final client = MockClient(
      (_) async => http.Response('''
        {"timings":{"prompt_n":128,"cache_n":0,"predicted_n":32,
        "prompt_per_second":50,"predicted_per_second":15}}
      ''', 200),
    );
    addTearDown(client.close);
    final benchmark = ContextBenchmark(
      client,
      'http://localhost:8080/v1',
      '',
      'quanta-local',
    );
    await expectLater(
      benchmark.measure([0, 3, 4], promptTokens: 128, decodeTokens: 64),
      throwsA(
        isA<LlamaException>().having(
          (error) => error.message,
          'message',
          contains('32 of 64'),
        ),
      ),
    );
  });
}
