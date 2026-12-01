import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../data/services/context_benchmark.dart';
import '../../../domain/models/app_language.dart';
import '../chat/chat_view_model.dart';

class ContextBenchSheet extends StatefulWidget {
  const ContextBenchSheet({super.key, required this.viewModel});

  final ChatViewModel viewModel;

  @override
  State<ContextBenchSheet> createState() => _ContextBenchSheetState();
}

class _ContextBenchSheetState extends State<ContextBenchSheet> {
  final _selected = benchmarkSpans.toSet();
  final _decode = TextEditingController(text: '64');

  @override
  void dispose() {
    _decode.dispose();
    super.dispose();
  }

  void _start() {
    final decode = int.tryParse(_decode.text);
    if (decode == null || decode < 1 || decode > 2048) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            context.tr(
              'Enter 1 to 2,048 output tokens.',
              'Saisissez entre 1 et 2 048 tokens de sortie.',
            ),
          ),
        ),
      );
      return;
    }
    FocusScope.of(context).unfocus();
    widget.viewModel.runContextBenchmark(_selected.toList(), decode);
  }

  void _copy(List<ContextBenchResult> results) {
    final rows = [
      'prompt_tokens,decode_tokens,prefill_tokens_per_second,decode_tokens_per_second',
    ];
    for (final row in results.where((row) => row.prefillRate != null)) {
      rows.add(
        '${row.promptTokens},${row.decodeTokens},${row.prefillRate},${row.decodeRate}',
      );
    }
    Clipboard.setData(ClipboardData(text: rows.join('\n')));
  }

  @override
  Widget build(BuildContext context) {
    final vm = widget.viewModel;
    return DraggableScrollableSheet(
      expand: false,
      initialChildSize: 0.88,
      minChildSize: 0.45,
      maxChildSize: 0.96,
      builder: (context, controller) => SafeArea(
        top: false,
        child: ListenableBuilder(
          listenable: vm,
          builder: (context, _) {
            final results = vm.contextResults;
            final running = vm.isBenchmarking;
            final span = vm.benchmarkingSpan;
            return ListView(
              controller: controller,
              padding: EdgeInsets.fromLTRB(
                16,
                0,
                16,
                18 + MediaQuery.viewInsetsOf(context).bottom,
              ),
              children: [
                Row(
                  children: [
                    Expanded(
                      child: Text(
                        context.tr(
                          'Prefill and decode benchmark',
                          'Benchmark préremplissage et décodage',
                        ),
                        style: Theme.of(context).textTheme.titleLarge,
                      ),
                    ),
                    IconButton(
                      tooltip: context.tr(
                        'Close benchmark',
                        'Fermer le benchmark',
                      ),
                      icon: const Icon(Icons.close_rounded),
                      onPressed: () => Navigator.pop(context),
                    ),
                  ],
                ),
                Text(
                  context.tr(
                    'Select input lengths. Each run starts with an empty prompt cache and reports both rates in tokens/s.',
                    'Choisissez les longueurs d’entrée. Chaque essai repart avec un cache de prompt vide et affiche les deux débits en tokens/s.',
                  ),
                ),
                const SizedBox(height: 10),
                Wrap(
                  spacing: 7,
                  runSpacing: 4,
                  children: [
                    for (final point in benchmarkSpans)
                      FilterChip(
                        label: Text(
                          point >= 1024 ? '${point ~/ 1024}k' : '$point',
                        ),
                        selected: _selected.contains(point),
                        onSelected: running
                            ? null
                            : (checked) => setState(() {
                                if (checked) {
                                  _selected.add(point);
                                } else {
                                  _selected.remove(point);
                                }
                              }),
                      ),
                  ],
                ),
                const SizedBox(height: 12),
                TextField(
                  controller: _decode,
                  enabled: !running,
                  inputFormatters: [FilteringTextInputFormatter.digitsOnly],
                  keyboardType: TextInputType.number,
                  decoration: InputDecoration(
                    labelText: context.tr(
                      'Tokens to decode per run',
                      'Tokens à décoder par essai',
                    ),
                  ),
                ),
                const SizedBox(height: 12),
                FilledButton.icon(
                  onPressed: running
                      ? vm.stopContextBenchmark
                      : vm.canSend && !vm.isGenerating && _selected.isNotEmpty
                      ? _start
                      : null,
                  icon: Icon(
                    running ? Icons.stop_rounded : Icons.speed_rounded,
                  ),
                  label: Text(
                    running
                        ? context.tr('Stop benchmark', 'Arrêter le benchmark')
                        : context.tr('Run benchmark', 'Lancer le benchmark'),
                  ),
                ),
                if (running) ...[
                  const SizedBox(height: 12),
                  const LinearProgressIndicator(),
                  const SizedBox(height: 8),
                ],
                if (span != null)
                  Text(
                    context.tr(
                      'Measuring $span input tokens…',
                      'Mesure sur $span tokens d’entrée…',
                    ),
                  )
                else if (results.isNotEmpty ||
                    running ||
                    vm.hasContextBenchmarkStatus)
                  Text(vm.benchResultText),
                if (vm.benchmarkModelLabel case final model?)
                  Text(
                    context.tr(
                      'Measured model: $model',
                      'Modèle mesuré : $model',
                    ),
                  ),
                if (vm.benchmarkContextSize case final size?)
                  Text(
                    context.tr(
                      'Loaded context: $size tokens',
                      'Contexte chargé : $size tokens',
                    ),
                  ),
                if (results.isNotEmpty) ...[
                  const SizedBox(height: 8),
                  Row(
                    children: [
                      _Cell(context.tr('Input', 'Entrée')),
                      _Cell(context.tr('Prefill', 'Prérempl.')),
                      _Cell(context.tr('Decode', 'Décodage')),
                    ],
                  ),
                  for (final result in results) ...[
                    const Divider(height: 10),
                    Row(
                      children: [
                        _Cell('${result.promptTokens}'),
                        _Cell(result.prefillRate?.toStringAsFixed(1) ?? '—'),
                        _Cell(result.decodeRate?.toStringAsFixed(1) ?? '—'),
                      ],
                    ),
                    if (result.detail case final detail?)
                      Text(
                        detail,
                        style: Theme.of(context).textTheme.bodySmall,
                      ),
                  ],
                  if (results.any((result) => result.prefillRate != null))
                    TextButton.icon(
                      onPressed: () => _copy(results),
                      icon: const Icon(Icons.content_copy_outlined),
                      label: Text(
                        context.tr(
                          'Copy results as CSV',
                          'Copier les résultats en CSV',
                        ),
                      ),
                    ),
                ],
                const SizedBox(height: 8),
                Text(
                  context.tr(
                    '32k is 32,768 input tokens. The loaded context must also fit the output tokens.',
                    '32k correspond à 32 768 tokens d’entrée. Le contexte chargé doit aussi accueillir les tokens de sortie.',
                  ),
                ),
              ],
            );
          },
        ),
      ),
    );
  }
}

class _Cell extends StatelessWidget {
  const _Cell(this.text);

  final String text;

  @override
  Widget build(BuildContext context) => Expanded(
    child: Text(
      text,
      textAlign: TextAlign.center,
      style: Theme.of(context).textTheme.labelLarge,
    ),
  );
}
