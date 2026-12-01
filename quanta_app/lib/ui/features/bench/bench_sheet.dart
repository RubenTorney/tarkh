import 'package:material_ui/material_ui.dart';

import '../../../domain/models/app_language.dart';
import '../../core/quanta_theme.dart';
import '../chat/chat_view_model.dart';

class BenchSheet extends StatefulWidget {
  const BenchSheet({super.key, required this.viewModel});

  final ChatViewModel viewModel;

  @override
  State<BenchSheet> createState() => _BenchSheetState();
}

class _BenchSheetState extends State<BenchSheet> {
  final _tokensCtrl = TextEditingController(text: '32');
  final _pasteCtrl = TextEditingController();

  @override
  void dispose() {
    _tokensCtrl.dispose();
    _pasteCtrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final scheme = Theme.of(context).colorScheme;

    return Padding(
      padding: EdgeInsets.only(bottom: MediaQuery.viewInsetsOf(context).bottom),
      child: ListenableBuilder(
        listenable: widget.viewModel,
        builder: (context, _) {
          final allowed =
              widget.viewModel.canSend && !widget.viewModel.isGenerating;
          final busy = widget.viewModel.isBenchmarking;

          return Container(
            padding: const EdgeInsets.fromLTRB(16, 10, 16, 22),
            decoration: BoxDecoration(
              color: Theme.of(context).scaffoldBackgroundColor,
              borderRadius: const BorderRadius.vertical(
                top: Radius.circular(24),
              ),
            ),
            child: SingleChildScrollView(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Center(
                    child: Container(
                      width: 40,
                      height: 4,
                      decoration: BoxDecoration(
                        color: qc.border,
                        borderRadius: BorderRadius.circular(99),
                      ),
                    ),
                  ),
                  const SizedBox(height: 10),
                  Row(
                    children: [
                      Expanded(
                        child: Text(
                          context.tr(
                            'Throughput benchmark (tokens/s)',
                            'Benchmark débit (tok/s)',
                          ),
                          style: TextStyle(
                            fontSize: 18,
                            fontWeight: FontWeight.w700,
                          ),
                        ),
                      ),
                      IconButton(
                        onPressed: () => Navigator.of(context).pop(),
                        icon: const Icon(Icons.close_rounded),
                      ),
                    ],
                  ),
                  const SizedBox(height: 10),
                  Container(
                    padding: const EdgeInsets.all(14),
                    decoration: BoxDecoration(
                      color: qc.surfaceElevated,
                      borderRadius: BorderRadius.circular(14),
                      border: Border.all(color: qc.border),
                    ),
                    child: Row(
                      children: [
                        Icon(Icons.speed_rounded, color: scheme.primary),
                        const SizedBox(width: 10),
                        Expanded(
                          child: Text(
                            widget.viewModel.benchResultText,
                            style: const TextStyle(
                              fontFamily: 'monospace',
                              fontSize: 15,
                              fontWeight: FontWeight.w700,
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 14),
                  Row(
                    children: [
                      SizedBox(
                        width: 100,
                        child: TextField(
                          controller: _tokensCtrl,
                          keyboardType: TextInputType.number,
                          decoration: InputDecoration(
                            labelText: context.tr('Tokens', 'Jetons'),
                          ),
                        ),
                      ),
                      const SizedBox(width: 10),
                      Expanded(
                        child: FilledButton.icon(
                          style: FilledButton.styleFrom(
                            minimumSize: const Size.fromHeight(48),
                          ),
                          onPressed: (!allowed || busy)
                              ? null
                              : () {
                                  final n =
                                      int.tryParse(_tokensCtrl.text.trim()) ??
                                      32;
                                  widget.viewModel.runBenchmark(n);
                                },
                          icon: busy
                              ? const SizedBox(
                                  width: 16,
                                  height: 16,
                                  child: CircularProgressIndicator(
                                    strokeWidth: 2,
                                  ),
                                )
                              : const Icon(Icons.play_arrow_rounded),
                          label: Text(
                            context.tr(
                              'Measure throughput',
                              'Mesurer le débit',
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 16),
                  TextField(
                    controller: _pasteCtrl,
                    maxLines: 3,
                    decoration: InputDecoration(
                      labelText: context.tr(
                        'llama-bench output',
                        'Sortie llama-bench',
                      ),
                      hintText: 'Colle une ligne tg128 (ex: | tg128 | 8.40 |)',
                    ),
                  ),
                  const SizedBox(height: 10),
                  OutlinedButton(
                    onPressed: () =>
                        widget.viewModel.parseBenchOutput(_pasteCtrl.text),
                    child: Text(
                      context.tr('Read llama-bench output', 'Lire llama-bench'),
                    ),
                  ),
                ],
              ),
            ),
          );
        },
      ),
    );
  }
}
