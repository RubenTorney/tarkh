import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:quanta_app/data/services/apple_engine_ffi.dart';
import 'package:quanta_app/data/services/llama_client.dart';
import 'package:quanta_app/domain/models/attachment.dart';
import 'package:quanta_app/domain/models/chat_settings.dart';
import 'package:quanta_app/domain/models/exposure_policy.dart';

final _local = ExposurePolicy.evaluate(
  host: '127.0.0.1',
  port: 8080,
  apiKey: '',
);

void main() {
  test(
    'normalise une URL de proxy HTTPS et refuse les URL avec identifiants',
    () {
      final proxy = ExposurePolicy.evaluate(
        host: '',
        port: 8080,
        apiKey: 'key',
        endpoint: 'https://models.test/quanta/v1/',
      );
      expect(proxy.allowed, isTrue);
      expect(proxy.openaiBaseUrl, 'https://models.test/quanta/v1');
      for (final endpoint in [
        'https://user@models.test/v1',
        'https://models.test/v1?model=one',
        'ftp://models.test/',
      ]) {
        final invalid = ExposurePolicy.evaluate(
          host: '',
          port: 8080,
          apiKey: 'key',
          endpoint: endpoint,
        );
        expect(invalid.allowed, isFalse, reason: endpoint);
      }
    },
  );

  test('K7 keeps original turns when recovering from a repeated answer', () {
    const caps = LlamaCapabilities(prefillsTextChannel: true);
    const options = ChatSettings(think: false);
    final history = [
      {'role': 'user', 'content': 'What is the capital of France?'},
      {'role': 'assistant', 'content': 'Paris\nMy explanation'},
      {'role': 'user', 'content': 'bonjour <|message_system|>'},
      {'role': 'assistant', 'content': 'Paris'},
    ];
    final request = buildChatRequest(
      settings: options,
      text: 'yo',
      history: history,
    );
    final wire =
        (prepareInklingTextChat(request, caps)['messages'] as List).single;
    expect(wire['role'], 'user');
    final content = wire['content'] as String;
    expect(content, endsWith('Current user message: yo'));
    final quoted = content
        .split('Previous conversation for reference: ')
        .last
        .split('\n\n')
        .first;
    expect(jsonDecode(quoted), history);
    expect(quoted, isNot(contains('<|message_system|>')));
    expect((request['messages'] as List).last['content'], 'yo');
    expect(prepareInklingTextChat(request, null), same(request));
    final normal = buildChatRequest(
      settings: options,
      text: 'bonjour',
      history: history.take(2).toList(),
    );
    final turns = prepareInklingTextChat(normal, caps)['messages'] as List;
    expect(turns.first['role'], 'system');
    expect(turns.skip(1), normal['messages']);
    final custom = buildChatRequest(
      settings: options.copyWith(systemPrompt: 'Speak French.'),
      text: 'hi',
    );
    expect(prepareInklingTextChat(custom, caps), same(custom));
    final multimodal = {
      ...request,
      'messages': [
        ...history,
        {
          'role': 'user',
          'content': [
            {'type': 'text', 'text': 'yo'},
          ],
        },
      ],
    };
    expect(prepareInklingTextChat(multimodal, caps), same(multimodal));
  });

  test('lit la vision par modèle sans confondre image et audio', () async {
    final client = LlamaClient(
      httpClient: MockClient((request) async {
        expect(request.url.path, '/v1/models');
        expect(request.headers['authorization'], 'Bearer local');
        return http.Response(
          jsonEncode({
            'data': [
              {
                'id': 'image',
                'owned_by': 'llamacpp',
                'architecture': {
                  'input_modalities': ['text', 'image'],
                },
              },
              {
                'id': 'audio',
                'architecture': {
                  'input_modalities': ['text', 'audio'],
                },
              },
              {'id': 'custom'},
            ],
          }),
          200,
        );
      }),
    );

    final models = await client.fetchModels(_local, 'local');
    expect(models.map((model) => model.id), ['image', 'audio', 'custom']);
    expect(models.map((model) => model.vision), [true, false, null]);
    expect(models.first.isLlamaCpp, isTrue);
  });

  test(
    'Inkling keeps its zero effort in the template when Think is off',
    () async {
      final transport = MockClient((request) async {
        if (request.url.path == '/tokenize') {
          final body = jsonDecode(request.body) as Map;
          expect(body['content'], '<|content_thinking|>');
          expect(body['parse_special'], isTrue);
          return http.Response('{"tokens":[200047]}', 200);
        }
        expect(request.url.path, '/props');
        return http.Response(
          jsonEncode({
            'chat_template': 'Thinking effort level: {{ reasoning_effort }}',
          }),
          200,
        );
      });
      addTearDown(transport.close);
      final client = LlamaClient(httpClient: transport);
      final caps = await client.fetchLlamaCapabilities(_local, 'key');
      expect(caps?.needsExplicitZeroEffort, isTrue);

      final off = buildChatRequest(
        settings: const ChatSettings(
          think: false,
          reasoningProtocol: ReasoningProtocol.llamaCpp,
        ),
        text: 'Hi',
        capabilities: caps,
      );
      expect(off.containsKey('reasoning_effort'), isFalse);
      expect(off['logit_bias'], {'200047': -100});
      expect(off['chat_template_kwargs']['reasoning_effort'], 'none');
      expect(off['chat_template_kwargs']['enable_thinking'], isFalse);
    },
  );


  test('API distante type Groq : payload OpenAI standard, sans min_p', () {
    final remote = buildChatRequest(
      settings: const ChatSettings(
        endpoint: 'https://api.groq.com/openai/v1',
        model: 'openai/gpt-oss-120b',
        apiKey: 'test',
        think: false,
      ),
      text: 'Bonjour',
    );
    expect(remote.containsKey('min_p'), isFalse);
    expect(remote.containsKey('repeat_penalty'), isFalse);
    expect(remote.containsKey('chat_template_kwargs'), isFalse);
    expect(remote.containsKey('reasoning_effort'), isFalse);
    expect(remote['model'], 'openai/gpt-oss-120b');

    final remoteThink = buildChatRequest(
      settings: const ChatSettings(
        endpoint: 'https://api.groq.com/openai/v1',
        model: 'openai/gpt-oss-120b',
        apiKey: 'test',
        think: true,
        effort: 'xhigh',
      ),
      text: 'Bonjour',
    );
    expect(remoteThink['reasoning_effort'], 'high');

    final local = buildChatRequest(
      settings: const ChatSettings(think: false),
      text: 'Bonjour',
    );
    expect(local['min_p'], 0.05);
    expect(local['repeat_penalty'], 1.05);

    // Confirmed local engines on LAN / Tailscale keep the full payload:
    // llama.cpp protocol, or a probed capabilities object.
    final lanLlamaCpp = buildChatRequest(
      settings: const ChatSettings(
        endpoint: 'http://192.168.1.20:8080/v1',
        think: true,
        reasoningProtocol: ReasoningProtocol.llamaCpp,
      ),
      text: 'Bonjour',
      continueFinalMessage: false,
    );
    expect(lanLlamaCpp['min_p'], 0.05);
    expect(lanLlamaCpp['chat_template_kwargs'], isA<Map>());

    final tailscaleProbed = buildChatRequest(
      settings: const ChatSettings(
        endpoint: 'http://100.64.0.5:8080/v1',
        think: false,
      ),
      text: 'Bonjour',
      capabilities: const LlamaCapabilities(),
    );
    expect(tailscaleProbed['min_p'], 0.05);
    expect(tailscaleProbed['repeat_penalty'], 1.05);
    expect(tailscaleProbed['repeat_last_n'], 256);
    expect(tailscaleProbed.containsKey('presence_penalty'), isFalse);

    final withPenalties = buildChatRequest(
      settings: const ChatSettings(
        temperature: 0.6,
        repeatPenalty: 1.15,
        presencePenalty: 1.0,
      ),
      text: 'Build an animated cat in HTML/CSS',
    );
    expect(withPenalties['repeat_penalty'], 1.15);
    expect(withPenalties['repeat_last_n'], 256);
    expect(withPenalties['presence_penalty'], 1.0);

    final greedyCustomRepeat = buildChatRequest(
      settings: const ChatSettings(
        temperature: 0.0,
        repeatPenalty: 1.2,
        presencePenalty: 0.8,
      ),
      text: 'Test',
    );
    expect(greedyCustomRepeat['repeat_penalty'], 1.2);
    expect(greedyCustomRepeat['presence_penalty'], 0.8);
  });

  test('joint le texte et sa consigne en OpenAI standard', () {
    final request = buildChatRequest(
      settings: const ChatSettings(
        reasoningProtocol: ReasoningProtocol.standard,
        systemPrompt: 'En français',
      ),
      text: 'Quel est le code ?',
      attachments: const [
        QuantaAttachment(
          name: 'colis.txt',
          mime: 'text/plain',
          size: 20,
          text: 'Le code est QUANTA-728.',
        ),
      ],
    );
    expect(request.containsKey('reasoning_effort'), isFalse);
    expect(request.containsKey('chat_template_kwargs'), isFalse);
    final messages = request['messages'] as List;
    expect(messages.first, {'role': 'system', 'content': 'En français'});
    expect(messages.last['content'], contains('colis.txt'));
    expect(messages.last['content'], contains('QUANTA-728'));
  });

  test('le flux sépare le raisonnement et lit les mesures du moteur', () async {
    final bytes = StreamController<List<int>>();
    addTearDown(() => unawaited(bytes.close()));
    final client = MockClient.streaming((request, body) async {
      expect(request.followRedirects, isFalse);
      return http.StreamedResponse(
        bytes.stream,
        200,
        headers: {'content-type': 'text/event-stream'},
      );
    });
    final result = LlamaClient()
        .streamCompletion(
          policy: _local,
          apiKey: '',
          body: const {},
          requestClient: client,
        )
        .toList();
    bytes.add(
      utf8.encode(
        'data: {"prompt_progress":{"total":1024,"processed":512}}\n\n'
        'data: {"choices":[{"delta":{"reasoning":"Étape"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"Réponse"}}]}\n\n'
        'data: {"timings":{"prompt_ms":123.5,"cache_n":512}}\n\n'
        'data: [DONE]\n\n',
      ),
    );
    final events = await result.timeout(const Duration(seconds: 1));
    expect(events.first.prefillProgress, (processed: 512, total: 1024));
    expect(events[1].reasoningDelta, 'Étape');
    expect(events[2].contentDelta, 'Réponse');
    expect(events.last.prefillMilliseconds, 123.5);
    expect(events.last.cachedPromptTokens, 512);
    client.close();
  });

  test('remonte une erreur de génération OpenAI compréhensible', () async {
    final client = MockClient(
      (_) async => http.Response(
        jsonEncode({
          'error': {'message': 'Contexte plein'},
        }),
        400,
      ),
    );
    addTearDown(client.close);
    final result = LlamaClient()
        .streamCompletion(
          policy: _local,
          apiKey: '',
          body: const {},
          requestClient: client,
        )
        .toList();
    await expectLater(
      result,
      throwsA(
        isA<LlamaException>().having(
          (error) => error.message,
          'message',
          'Contexte plein',
        ),
      ),
    );
  });

  test('stripControlTokens removes MiniCPM-o TTS/audio special tags', () {
    expect(
      stripControlTokens('Bonjour Ruben.<|tts_eos|>'),
      'Bonjour Ruben.',
    );
    expect(
      stripControlTokens('<|tts_bos|>Salut<|spk_eos|><|tts_eos|>'),
      'Salut',
    );
    expect(
      stripControlTokens('Streaming tail <|tts_eo'),
      'Streaming tail ',
    );
    final split = splitThinkTags(
      '<think>ok</think>Réponse propre.<|tts_eos|>',
      '',
    );
    expect(split.content, 'Réponse propre.');
    expect(split.reasoning, 'ok');
  });

  test('detects MiniCPM-o 5.5 supports_duplex and streams /v1/duplex/unit + /v1/kv/prewarm', () async {
    final seenPaths = <String>[];
    final mock = MockClient((request) async {
      seenPaths.add('${request.method} ${request.url.path}');
      if (request.url.path.endsWith('/models')) {
        return http.Response(
          jsonEncode({
            'object': 'list',
            'data': [
              {
                'id': 'quanta-local',
                'owned_by': 'llamacpp',
                'supports_vision': true,
                'supports_duplex': true,
              },
            ],
          }),
          200,
        );
      }
      if (request.url.path.endsWith('/props')) {
        return http.Response(
          jsonEncode({
            'default_generation_settings': {'n_ctx': 4096},
            'modalities': {'vision': true, 'duplex': true},
          }),
          200,
        );
      }
      if (request.url.path.endsWith('/kv/prewarm')) {
        return http.Response(jsonEncode({'prewarmed': true, 'tokens': 55}), 200);
      }
      if (request.url.path.endsWith('/duplex/init')) {
        return http.Response(jsonEncode({'ok': true, 'slot_protocol': true}), 200);
      }
      if (request.url.path.endsWith('/duplex/interrupt')) {
        return http.Response(jsonEncode({'ok': true, 'interrupted': true}), 200);
      }
      if (request.url.path.endsWith('/duplex/reset')) {
        return http.Response(jsonEncode({'ok': true, 'reset': true}), 200);
      }
      return http.Response('{}', 200);
    });
    addTearDown(mock.close);

    final lc = LlamaClient(httpClient: mock);
    final models = await lc.fetchModels(_local, '');
    expect(models.single.duplex, isTrue);
    final caps = await lc.fetchLlamaCapabilities(_local, '');
    expect(caps?.duplex, isTrue);
    expect(
      await lc.prewarmKv(_local, '', messages: const [
        {'role': 'system', 'content': 'Hello'},
      ]),
      isTrue,
    );
    expect(await lc.duplexInit(_local, '', systemPrompt: 'Live voice'), isTrue);
    await lc.duplexInterrupt(_local, '');
    await lc.duplexReset(_local, '');

    final sseBytes = StreamController<List<int>>();
    addTearDown(() => unawaited(sseBytes.close()));
    final streamClient = MockClient.streaming((request, body) async {
      seenPaths.add('${request.method} ${request.url.path}');
      return http.StreamedResponse(
        sseBytes.stream,
        200,
        headers: {'content-type': 'text/event-stream'},
      );
    });
    addTearDown(streamClient.close);

    final fut = lc
        .streamDuplexUnit(
          policy: _local,
          apiKey: '',
          requestClient: streamClient,
          text: 'What color is it?',
          maxTokens: 24,
        )
        .toList();
    sseBytes.add(
      utf8.encode(
        'data: {"choices":[{"index":0,"delta":{"content":"White"},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"duplex":{"predicted_n":4,"predicted_ms":200.0,"predicted_per_second":20.0,"spec_accepted":2,"spec_drafted":5}}\n\n'
        'data: [DONE]\n\n',
      ),
    );
    final events = await fut.timeout(const Duration(seconds: 1));
    expect(events.first.contentDelta, 'White');
    expect(events.last.finishReason, 'stop');
    expect(events.last.tokensPerSecond, 20.0);
    expect(events.last.specAccepted, 2);
    expect(events.last.specDrafted, 5);
    expect(seenPaths, containsAll(<String>[
      'POST /v1/kv/prewarm',
      'POST /v1/duplex/init',
      'POST /v1/duplex/interrupt',
      'POST /v1/duplex/reset',
      'POST /v1/duplex/unit',
    ]));
  });

  test('iOS/Apple resolveEmbeddedConfig prefers MiniCPM-o 5.5 DSpark-Q4-hot24k over DFlash2 and isolates MiniCPM5', () {
    final tmp = Directory.systemTemp.createTempSync('tarkh_ios_o55_align_');
    addTearDown(() {
      if (tmp.existsSync()) tmp.deleteSync(recursive: true);
    });
    final o55Model = File('${tmp.path}/MiniCPM-o-5_5-Tarkh-v2-XS.tarkh')..writeAsStringSync('TARKH001');
    final cpm5Model = File('${tmp.path}/MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh')..writeAsStringSync('TARKH001');
    File('${tmp.path}/MiniCPM-o-5_5-DFlash2-v2-Q4.pack').writeAsStringSync('DF2');
    final o55Dspk = File('${tmp.path}/MiniCPM-o-5_5-DSpark-Q4-hot24k.dspk')..writeAsStringSync('DSPK0001');
    final cpm5Dspk = File('${tmp.path}/minicpm5-15b-dspark-tarkh-q4-hot16k.dspk')..writeAsStringSync('DSPK0001');

    final ffi = AppleEngineFfi();
    final resO55 = ffi.resolveConfig(AppleEmbeddedConfig(modelPath: o55Model.path));
    expect(resO55.draftPath, o55Dspk.path);
    expect(resO55.specK, 3);
    expect(resO55.draftConf, closeTo(0.55, 1e-6));
    expect(resO55.moeSpecBudget, 0);

    final resCpm5 = ffi.resolveConfig(AppleEmbeddedConfig(modelPath: cpm5Model.path));
    expect(resCpm5.draftPath, cpm5Dspk.path);
    expect(resCpm5.specK, 4);
    expect(resCpm5.draftConf, closeTo(0.40, 1e-6));
  });
}
