import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../data/services/browser_use_agent.dart';
import '../../../data/services/native_engine.dart';
import '../../../domain/models/app_language.dart';
import '../../../domain/models/exposure_policy.dart';
import '../../core/quanta_motion.dart';
import '../../core/quanta_theme.dart';
import '../chat/chat_view_model.dart';

enum _BrowserPaneTab { agent, live, dom }

/// Swiss-Monochrome Tarkh Browser-Use Prototype (Phone & Tablet).
///
/// - Tablet (>= 760 px): Side-by-side Live Android WebView + Agent Step Timeline.
/// - Phone (< 760 px): Clean 3-tab view (Agent | Live Page | Compact DOM [id]).
/// - Drives any Tarkh LLM backend (Local Phone, Continuity Host, or Peer Server)
///   with Tarkh's strict 6-tool schema, safeagents guardrails, and RL JSONL export.
class BrowserUseSheet extends StatefulWidget {
  const BrowserUseSheet({
    super.key,
    required this.viewModel,
    this.driver,
    this.agent,
    this.initialGoal,
    this.initialUrl,
    this.allowLoopback = false,
    this.onInsertResult,
  });

  final ChatViewModel viewModel;
  final BrowserDriver? driver;
  final BrowserUseAgent? agent;
  final String? initialGoal;
  final String? initialUrl;
  final bool allowLoopback;
  final void Function(String summary)? onInsertResult;

  @override
  State<BrowserUseSheet> createState() => _BrowserUseSheetState();
}

class _BrowserUseSheetState extends State<BrowserUseSheet> {
  late final BrowserDriver _driver =
      widget.driver ??
      (NativeEngine.isAndroid
          ? AndroidBrowserDriver()
          : SimulatedBrowserDriver());
  late final BrowserUseAgent _agent =
      widget.agent ?? BrowserUseAgent(driver: _driver);

  late final TextEditingController _urlCtrl = TextEditingController(
    text: (widget.initialUrl != null && widget.initialUrl!.trim().isNotEmpty)
        ? widget.initialUrl!.trim()
        : 'https://en.wikipedia.org',
  );
  late final TextEditingController _goalCtrl = TextEditingController(
    text: widget.initialGoal?.trim() ?? '',
  );

  _BrowserPaneTab _mobileTab = _BrowserPaneTab.agent;
  bool _running = false;
  bool _confirmActions = false;
  int _maxSteps = 8;
  BrowserSnapshot _snapshot = const BrowserSnapshot();
  final List<BrowserStepLog> _steps = [];
  BrowserRunResult? _result;
  String? _bannerNotice;

  @override
  void dispose() {
    if (_running) _agent.cancel();
    _urlCtrl.dispose();
    _goalCtrl.dispose();
    super.dispose();
  }

  ExposurePolicy get _activePolicy => widget.viewModel.policy;

  String get _activeApiKey {
    final vm = widget.viewModel;
    if (vm.settings.useEmbedded) {
      return vm.usbSession?.key ?? '';
    }
    return vm.settings.apiKey.trim();
  }

  String get _activeModel {
    final vm = widget.viewModel;
    if (vm.settings.useEmbedded) return 'quanta-local';
    final m = vm.settings.model.trim();
    return m.isEmpty ? 'quanta-local' : m;
  }

  bool get _canRunLlm {
    final vm = widget.viewModel;
    if (!vm.policy.allowed) return false;
    if (vm.settings.useEmbedded) {
      return vm.connectionState == EngineConnectionState.connected;
    }
    return vm.connectionState == EngineConnectionState.connected ||
        vm.policy.openaiBaseUrl.isNotEmpty;
  }

  Future<void> _openManualUrl() async {
    final raw = _urlCtrl.text.trim();
    if (raw.isEmpty) return;
    final err = BrowserUseGuardrails.validateUrl(
      raw,
      allowLoopback: widget.allowLoopback,
    );
    if (err != null) {
      setState(() => _bannerNotice = err);
      return;
    }
    setState(() => _bannerNotice = null);
    final normalized = BrowserUseGuardrails.normalizeUrl(raw);
    final snap = await _driver.open(normalized);
    if (!mounted) return;
    setState(() {
      _snapshot = snap;
      if (snap.url.isNotEmpty) _urlCtrl.text = snap.url;
      if (!snap.ok && snap.error != null) _bannerNotice = snap.error;
    });
  }

  Future<void> _refreshSnapshot() async {
    final snap = await _driver.snapshot();
    if (!mounted) return;
    setState(() {
      _snapshot = snap;
      if (snap.url.isNotEmpty) _urlCtrl.text = snap.url;
    });
  }

  Future<bool> _confirmDialog(BrowserToolCall call) async {
    if (!mounted) return false;
    final targetId = call.arguments['id'];
    final typed = call.arguments['text'];
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text(context.tr('Approve browser action?', 'Confirmer l’action ?')),
        content: Text(
          call.name == 'browser_click'
              ? context.tr(
                  'Allow the agent to click element [$targetId]?',
                  'Autoriser l’agent à cliquer sur l’élément [$targetId] ?',
                )
              : context.tr(
                  'Allow the agent to type "$typed" into [$targetId]?',
                  'Autoriser l’agent à saisir « $typed » dans [$targetId] ?',
                ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(ctx).pop(false),
            child: Text(context.tr('Deny', 'Refuser')),
          ),
          FilledButton(
            onPressed: () => Navigator.of(ctx).pop(true),
            child: Text(context.tr('Allow', 'Autoriser')),
          ),
        ],
      ),
    );
    return ok == true;
  }

  Future<void> _runAgent() async {
    if (_running) return;
    final goal = _goalCtrl.text.trim();
    if (goal.isEmpty) {
      setState(() {
        _bannerNotice = context.tr(
          'Enter a browsing task for the agent first.',
          'Décrivez d’abord la tâche à accomplir dans le navigateur.',
        );
      });
      return;
    }
    if (!_canRunLlm) {
      setState(() {
        _bannerNotice = context.tr(
          'Load a local model or connect a Continuity host first.',
          'Chargez un modèle local ou connectez un hôte Continuity d’abord.',
        );
      });
      return;
    }

    HapticFeedback.mediumImpact();
    setState(() {
      _running = true;
      _steps.clear();
      _result = null;
      _bannerNotice = null;
    });

    final startUrl = _urlCtrl.text.trim();
    final res = await _agent.run(
      goal: goal,
      policy: _activePolicy,
      apiKey: _activeApiKey,
      model: _activeModel,
      startUrl: startUrl.isNotEmpty ? startUrl : null,
      maxSteps: _maxSteps,
      allowLoopback: widget.allowLoopback,
      confirmMutatingActions: _confirmActions,
      onConfirmAction: _confirmDialog,
      onSnapshot: (snap) {
        if (!mounted) return;
        setState(() {
          _snapshot = snap;
          if (snap.url.isNotEmpty) _urlCtrl.text = snap.url;
        });
      },
      onStep: (step) {
        if (!mounted) return;
        setState(() {
          _steps.add(step);
        });
      },
    );

    if (!mounted) return;
    HapticFeedback.lightImpact();
    setState(() {
      _running = false;
      _result = res;
    });
  }

  void _stopAgent() {
    if (!_running) return;
    HapticFeedback.selectionClick();
    _agent.cancel();
  }

  void _copyTrajectoryJsonl() {
    final res = _result;
    if (res == null) return;
    Clipboard.setData(ClipboardData(text: res.toGrpoTrajectoryJsonl()));
    setState(() {
      _bannerNotice = context.tr(
        'RL trajectory JSONL copied (AsyncGRPO / Harbor format).',
        'Trajectoire JSONL copiée (format AsyncGRPO / Harbor).',
      );
    });
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>()!;
    final isDark = theme.brightness == Brightness.dark;
    final emerald = isDark ? const Color(0xFF74C69D) : const Color(0xFF2D6A4F);
    final screenH = MediaQuery.sizeOf(context).height;

    return SafeArea(
      top: false,
      child: SizedBox(
        height: math.min(screenH * 0.88, 860.0),
        child: Padding(
          padding: EdgeInsets.fromLTRB(
            16,
            4,
            16,
            12 + MediaQuery.viewInsetsOf(context).bottom,
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              QuantaSheetHeader(
                title: context.tr('Tarkh Browser-Use', 'Tarkh Browser-Use'),
                closeTooltip: context.tr('Close', 'Fermer'),
              ),
              Row(
                children: [
                  Container(
                    width: 7,
                    height: 7,
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      color: _running
                          ? emerald
                          : (_canRunLlm ? emerald.withValues(alpha: 0.7) : qc.mutedText),
                    ),
                  ),
                  const SizedBox(width: 7),
                  Expanded(
                    child: Text(
                      _canRunLlm
                          ? context.tr(
                              'Compact DOM [id] · 6 strict tools · safeagents ON',
                              'DOM compact [id] · 6 outils stricts · safeagents actif',
                            )
                          : context.tr(
                              'No active LLM — manual WebView & DOM preview only',
                              'Aucun modèle actif — aperçu WebView et DOM seul',
                            ),
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        fontFamily: 'monospace',
                        fontSize: 11,
                        color: qc.mutedText,
                      ),
                    ),
                  ),
                ],
              ),
              if (_bannerNotice != null) ...[
                const SizedBox(height: 8),
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 7),
                  decoration: BoxDecoration(
                    color: qc.surfaceMuted,
                    borderRadius: BorderRadius.circular(10),
                    border: Border.all(color: qc.border),
                  ),
                  child: Text(
                    _bannerNotice!,
                    style: const TextStyle(fontSize: 12),
                  ),
                ),
              ],
              const SizedBox(height: 10),
              Expanded(
                child: LayoutBuilder(
                  builder: (context, constraints) {
                    final split = constraints.maxWidth >= 720;
                    if (split) {
                      return Row(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          Expanded(
                            flex: 11,
                            child: _buildLiveWebPane(context, qc, isDark, emerald),
                          ),
                          const SizedBox(width: 14),
                          Expanded(
                            flex: 10,
                            child: _buildAgentPane(context, qc, isDark, emerald),
                          ),
                        ],
                      );
                    }
                    return Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        SegmentedButton<_BrowserPaneTab>(
                          key: const Key('browser_use_mobile_tabs'),
                          showSelectedIcon: false,
                          segments: [
                            ButtonSegment(
                              value: _BrowserPaneTab.agent,
                              label: Text(context.tr('Agent', 'Agent')),
                            ),
                            ButtonSegment(
                              value: _BrowserPaneTab.live,
                              label: Text(context.tr('Live', 'Page')),
                            ),
                            ButtonSegment(
                              value: _BrowserPaneTab.dom,
                              label: Text('DOM (${_snapshot.elements.length})'),
                            ),
                          ],
                          selected: {_mobileTab},
                          onSelectionChanged: (s) => setState(() => _mobileTab = s.single),
                        ),
                        const SizedBox(height: 10),
                        Expanded(
                          child: switch (_mobileTab) {
                            _BrowserPaneTab.agent => _buildAgentPane(context, qc, isDark, emerald),
                            _BrowserPaneTab.live => _buildLiveWebPane(context, qc, isDark, emerald),
                            _BrowserPaneTab.dom => _buildDomInspectorPane(context, qc, emerald),
                          },
                        ),
                      ],
                    );
                  },
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildLiveWebPane(
    BuildContext context,
    QuantaColors qc,
    bool isDark,
    Color emerald,
  ) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Row(
          children: [
            IconButton(
              visualDensity: VisualDensity.compact,
              tooltip: context.tr('Back', 'Précédent'),
              icon: const Icon(Icons.arrow_back_rounded, size: 18),
              onPressed: () async {
                final snap = await _driver.goBack();
                if (mounted) setState(() => _snapshot = snap);
              },
            ),
            IconButton(
              visualDensity: VisualDensity.compact,
              tooltip: context.tr('Reload', 'Actualiser'),
              icon: const Icon(Icons.refresh_rounded, size: 18),
              onPressed: () async {
                final snap = await _driver.reload();
                if (mounted) setState(() => _snapshot = snap);
              },
            ),
            Expanded(
              child: TextField(
                key: const Key('browser_use_url_field'),
                controller: _urlCtrl,
                textInputAction: TextInputAction.go,
                onSubmitted: (_) => _openManualUrl(),
                style: const TextStyle(fontFamily: 'monospace', fontSize: 12),
                decoration: InputDecoration(
                  isDense: true,
                  contentPadding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
                  hintText: 'https://…',
                  border: OutlineInputBorder(
                    borderRadius: BorderRadius.circular(10),
                  ),
                ),
              ),
            ),
            const SizedBox(width: 6),
            FilledButton.tonal(
              key: const Key('browser_use_go_btn'),
              style: FilledButton.styleFrom(
                visualDensity: VisualDensity.compact,
                padding: const EdgeInsets.symmetric(horizontal: 10),
              ),
              onPressed: _openManualUrl,
              child: Text(context.tr('Go', 'Ouvrir')),
            ),
          ],
        ),
        const SizedBox(height: 8),
        Expanded(
          child: ClipRRect(
            borderRadius: BorderRadius.circular(12),
            child: DecoratedBox(
              decoration: BoxDecoration(
                color: isDark ? const Color(0xFF141417) : const Color(0xFFF7F7F9),
                border: Border.all(color: qc.border),
                borderRadius: BorderRadius.circular(12),
              ),
              child: _driver.hasLiveView
                  ? const AndroidView(
                      viewType: 'dev.quanta/browser_use_view',
                      creationParamsCodec: StandardMessageCodec(),
                    )
                  : _buildDomInspectorPane(context, qc, emerald),
            ),
          ),
        ),
        const SizedBox(height: 6),
        Row(
          children: [
            Expanded(
              child: Text(
                _snapshot.title.isNotEmpty
                    ? '${_snapshot.title} · ${_snapshot.elements.length} [id]'
                    : context.tr('Ready · tap Go or start Agent', 'Prêt · Ouvrez une URL ou lancez l’agent'),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(fontFamily: 'monospace', fontSize: 11, color: qc.mutedText),
              ),
            ),
            TextButton.icon(
              style: TextButton.styleFrom(visualDensity: VisualDensity.compact),
              onPressed: _refreshSnapshot,
              icon: const Icon(Icons.account_tree_outlined, size: 15),
              label: Text(context.tr('Scan DOM', 'Scanner DOM')),
            ),
          ],
        ),
      ],
    );
  }

  Widget _buildDomInspectorPane(
    BuildContext context,
    QuantaColors qc,
    Color emerald,
  ) {
    if (_snapshot.elements.isEmpty && _snapshot.textSummary.isEmpty) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(20),
          child: Text(
            context.tr(
              'No DOM snapshot captured yet.\nOpen a URL or run an agent task to see numbered [id] nodes (~300 tok).',
              'Aucun snapshot DOM capturé.\nOuvrez une URL ou lancez une tâche pour inspecter les nœuds [id] (~300 tok).',
            ),
            textAlign: TextAlign.center,
            style: TextStyle(fontSize: 12.5, color: qc.mutedText),
          ),
        ),
      );
    }
    return ListView(
      padding: const EdgeInsets.all(10),
      children: [
        if (_snapshot.url.isNotEmpty)
          Text(
            _snapshot.url,
            style: TextStyle(fontFamily: 'monospace', fontSize: 11, color: emerald),
          ),
        const SizedBox(height: 6),
        for (final el in _snapshot.elements)
          Padding(
            padding: const EdgeInsets.only(bottom: 4),
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 5),
              decoration: BoxDecoration(
                color: qc.surfaceMuted,
                borderRadius: BorderRadius.circular(8),
                border: Border.all(color: qc.border),
              ),
              child: Text(
                el.toCompactLine(),
                style: const TextStyle(fontFamily: 'monospace', fontSize: 11.5),
              ),
            ),
          ),
        if (_snapshot.textSummary.isNotEmpty) ...[
          const SizedBox(height: 8),
          Text(
            _snapshot.textSummary,
            style: TextStyle(fontSize: 11.5, color: qc.mutedText),
          ),
        ],
      ],
    );
  }

  Widget _buildAgentPane(
    BuildContext context,
    QuantaColors qc,
    bool isDark,
    Color emerald,
  ) {
    final presets = <(String label, String url, String goal)>[
      (
        context.tr('Wikipedia summary', 'Résumé Wikipédia'),
        'https://fr.wikipedia.org/wiki/Intelligence_artificielle',
        context.tr(
          'Extract the core definition and 3 key milestones from this page.',
          'Extrais la définition principale et 3 dates clés de cette page.',
        ),
      ),
      (
        context.tr('Hacker News top 3', 'Top 3 Hacker News'),
        'https://news.ycombinator.com',
        context.tr(
          'Extract the top 3 story titles on the front page.',
          'Extrais les 3 premiers titres en une de la page.',
        ),
      ),
    ];

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        TextField(
          key: const Key('browser_use_goal_field'),
          controller: _goalCtrl,
          minLines: 1,
          maxLines: 3,
          textInputAction: TextInputAction.send,
          onSubmitted: (_) => _runAgent(),
          decoration: InputDecoration(
            isDense: true,
            labelText: context.tr('Agent task', 'Tâche de l’agent'),
            hintText: context.tr(
              'e.g. Find the cheapest direct flight or extract pricing…',
              'ex. Trouve les 3 infos principales ou remplis la recherche…',
            ),
            border: OutlineInputBorder(borderRadius: BorderRadius.circular(12)),
          ),
        ),
        const SizedBox(height: 8),
        Wrap(
          spacing: 6,
          runSpacing: 6,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: [
            for (final preset in presets)
              ActionChip(
                visualDensity: VisualDensity.compact,
                label: Text(preset.$1, style: const TextStyle(fontSize: 11.5)),
                onPressed: _running
                    ? null
                    : () {
                        setState(() {
                          _urlCtrl.text = preset.$2;
                          _goalCtrl.text = preset.$3;
                        });
                      },
              ),
          ],
        ),
        const SizedBox(height: 6),
        Row(
          children: [
            Expanded(
              child: InkWell(
                borderRadius: BorderRadius.circular(8),
                onTap: _running
                    ? null
                    : () => setState(() => _confirmActions = !_confirmActions),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    SizedBox(
                      height: 26,
                      width: 38,
                      child: FittedBox(
                        fit: BoxFit.contain,
                        child: Switch.adaptive(
                          value: _confirmActions,
                          onChanged: _running
                              ? null
                              : (v) => setState(() => _confirmActions = v),
                        ),
                      ),
                    ),
                    const SizedBox(width: 4),
                    Flexible(
                      child: Text(
                        context.tr('Approve', 'Confirmer'),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: const TextStyle(fontSize: 12),
                      ),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(width: 4),
            DropdownButton<int>(
              value: _maxSteps,
              isDense: true,
              underline: const SizedBox.shrink(),
              items: const [4, 8, 12, 16]
                  .map(
                    (n) => DropdownMenuItem(
                      value: n,
                      child: Text(
                        '$n×',
                        style: const TextStyle(fontFamily: 'monospace', fontSize: 11.5),
                      ),
                    ),
                  )
                  .toList(),
              onChanged: _running ? null : (v) => setState(() => _maxSteps = v ?? 8),
            ),
            const SizedBox(width: 6),
            FilledButton.icon(
              key: const Key('browser_use_run_btn'),
              style: FilledButton.styleFrom(
                visualDensity: VisualDensity.compact,
                padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
              ),
              onPressed: _running ? _stopAgent : _runAgent,
              icon: Icon(
                _running ? Icons.stop_rounded : Icons.play_arrow_rounded,
                size: 17,
              ),
              label: Text(
                _running
                    ? context.tr('Stop', 'Stop')
                    : context.tr('Run', 'Lancer'),
              ),
            ),
          ],
        ),
        const SizedBox(height: 10),
        Expanded(
          child: AnimatedSwitcher(
            duration: QuantaMotion.fast,
            child: _steps.isEmpty && _result == null
                ? Center(
                    child: Text(
                      context.tr(
                        'Every action is logged as a compact [id] step\nand exportable in AsyncGRPO JSONL format.',
                        'Chaque action est tracée étape par étape\net exportable en JSONL pour le RL AsyncGRPO.',
                      ),
                      textAlign: TextAlign.center,
                      style: TextStyle(fontSize: 12.5, color: qc.mutedText),
                    ),
                  )
                : ListView.separated(
                    itemCount: _steps.length + (_result != null ? 1 : 0),
                    separatorBuilder: (_, _) => const SizedBox(height: 6),
                    itemBuilder: (context, idx) {
                      if (idx < _steps.length) {
                        return _StepCard(
                          step: _steps[idx],
                          qc: qc,
                          emerald: emerald,
                        );
                      }
                      final res = _result!;
                      return _ResultCard(
                        result: res,
                        qc: qc,
                        emerald: emerald,
                        onCopyJsonl: _copyTrajectoryJsonl,
                        onInsert: widget.onInsertResult == null
                            ? null
                            : () {
                                widget.onInsertResult!(res.finalAnswer);
                                Navigator.of(context).pop();
                              },
                      );
                    },
                  ),
          ),
        ),
      ],
    );
  }
}

class _StepCard extends StatelessWidget {
  const _StepCard({
    required this.step,
    required this.qc,
    required this.emerald,
  });

  final BrowserStepLog step;
  final QuantaColors qc;
  final Color emerald;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final argsPreview = step.arguments.entries
        .map((e) => '${e.key}=${e.value}')
        .join(', ');
    final tokTotal = step.promptTokens + step.completionTokens;
    return Container(
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        color: qc.surfaceMuted,
        borderRadius: BorderRadius.circular(11),
        border: Border.all(
          color: step.blocked ? scheme.error.withValues(alpha: 0.45) : qc.border,
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Container(
                width: 7,
                height: 7,
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  color: step.blocked ? scheme.error : emerald,
                ),
              ),
              const SizedBox(width: 6),
              Expanded(
                child: Text(
                  '#${step.step} · ${step.toolName}($argsPreview)',
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(
                    fontFamily: 'monospace',
                    fontSize: 11.5,
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ),
              Text(
                '${(step.elapsedMs / 1000).toStringAsFixed(1)}s${tokTotal > 0 ? " · ${tokTotal}t" : ""}',
                style: TextStyle(
                  fontFamily: 'monospace',
                  fontSize: 10.5,
                  color: qc.mutedText,
                ),
              ),
            ],
          ),
          if (step.observation.isNotEmpty) ...[
            const SizedBox(height: 4),
            Text(
              step.observation,
              maxLines: 3,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(fontSize: 11.5, color: qc.mutedText),
            ),
          ],
        ],
      ),
    );
  }
}

class _ResultCard extends StatelessWidget {
  const _ResultCard({
    required this.result,
    required this.qc,
    required this.emerald,
    required this.onCopyJsonl,
    this.onInsert,
  });

  final BrowserRunResult result;
  final QuantaColors qc;
  final Color emerald;
  final VoidCallback onCopyJsonl;
  final VoidCallback? onInsert;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: emerald.withValues(alpha: 0.10),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: emerald.withValues(alpha: 0.45)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Icon(
                result.success ? Icons.check_circle_outline_rounded : Icons.info_outline_rounded,
                size: 16,
                color: emerald,
              ),
              const SizedBox(width: 6),
              Expanded(
                child: Text(
                  result.success
                      ? context.tr('Verified result', 'Résultat vérifié')
                      : '${context.tr('Stopped', 'Arrêté')} (${result.stopReason})',
                  style: TextStyle(
                    fontWeight: FontWeight.w700,
                    fontSize: 13,
                    color: emerald,
                  ),
                ),
              ),
              Text(
                '${result.steps.length} steps · ${(result.totalElapsedMs / 1000).toStringAsFixed(1)}s',
                style: TextStyle(
                  fontFamily: 'monospace',
                  fontSize: 10.5,
                  color: qc.mutedText,
                ),
              ),
            ],
          ),
          const SizedBox(height: 6),
          Text(result.finalAnswer, style: const TextStyle(fontSize: 13)),
          const SizedBox(height: 10),
          Wrap(
            spacing: 8,
            runSpacing: 6,
            children: [
              if (onInsert != null)
                FilledButton.icon(
                  onPressed: onInsert,
                  icon: const Icon(Icons.send_rounded, size: 15),
                  label: Text(context.tr('Insert into chat', 'Insérer dans le chat')),
                ),
              OutlinedButton.icon(
                onPressed: onCopyJsonl,
                icon: const Icon(Icons.data_object_rounded, size: 15),
                label: Text(context.tr('Copy RL JSONL', 'Copier JSONL RL')),
              ),
            ],
          ),
        ],
      ),
    );
  }
}
