import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../domain/models/app_language.dart';
import '../../../domain/models/chat_settings.dart';
import '../../core/quanta_motion.dart';
import '../../widgets/tarkh_toast.dart';
import '../chat/chat_view_model.dart';
import '../help/help_faq_sheet.dart';
import '../help/onboarding_sheet.dart';
import 'download_source_picker_sheet.dart';
import 'language_picker_sheet.dart';

class SettingsSheet extends StatelessWidget {
  const SettingsSheet({
    super.key,
    required this.viewModel,
    this.onOpenApiTab,
  });

  final ChatViewModel viewModel;
  final VoidCallback? onOpenApiTab;

  @override
  Widget build(BuildContext context) {
    return DraggableScrollableSheet(
      expand: false,
      initialChildSize: 0.80,
      minChildSize: 0.45,
      maxChildSize: 0.95,
      builder: (context, controller) => SafeArea(
        top: false,
        child: ListenableBuilder(
          listenable: viewModel,
          builder: (context, _) {
            final settings = viewModel.settings;
            final request = viewModel.requestSettings;
            final efforts = viewModel.availableEfforts;
            final thinkAvailable =
                settings.reasoningProtocol != ReasoningProtocol.standard;
            return ListView(
              controller: controller,
              physics: const BouncingScrollPhysics(
                parent: AlwaysScrollableScrollPhysics(),
              ),
              padding: EdgeInsets.fromLTRB(
                20,
                4,
                20,
                24 + MediaQuery.viewInsetsOf(context).bottom,
              ),
              children: [
                QuantaSheetHeader(
                  title: context.tr(
                    'Generation settings',
                    'Réglages de génération',
                  ),
                  closeTooltip: context.tr(
                    'Close settings',
                    'Fermer les réglages',
                  ),
                ),
                const SizedBox(height: 12),
                QuantaEntrance(
                  delay: const Duration(milliseconds: 25),
                  duration: QuantaMotion.fast,
                  offsetY: 8,
                  child: Wrap(
                    spacing: 8,
                    runSpacing: 4,
                    children: [
                      ActionChip(
                        label: Text(context.tr('Fast', 'Rapide')),
                        onPressed: () {
                          HapticFeedback.selectionClick();
                          viewModel.applyPreset('fast');
                        },
                      ),
                      ActionChip(
                        label: Text(context.tr('Balanced', 'Équilibré')),
                        onPressed: () {
                          HapticFeedback.selectionClick();
                          viewModel.applyPreset('balanced');
                        },
                      ),
                      ActionChip(
                        label: Text(context.tr('Deep', 'Approfondi')),
                        onPressed: () {
                          HapticFeedback.selectionClick();
                          viewModel.applyPreset('deep');
                        },
                      ),
                      ActionChip(
                        key: const Key('settings_help_faq_chip'),
                        avatar: const Icon(Icons.help_outline_rounded, size: 16),
                        label: Text(context.tr('Help & FAQ', 'Aide & FAQ')),
                        onPressed: () {
                          HapticFeedback.selectionClick();
                          Navigator.of(context).maybePop();
                          showHelpFaqSheet(context, viewModel);
                        },
                      ),
                      ActionChip(
                        key: const Key('settings_starter_guide_chip'),
                        avatar: const Icon(Icons.school_outlined, size: 16),
                        label: Text(
                          context.tr('Starter guide', 'Tutoriel'),
                        ),
                        onPressed: () {
                          HapticFeedback.selectionClick();
                          Navigator.of(context).maybePop();
                          showOnboardingSheet(context, viewModel);
                        },
                      ),
                    ],
                  ),
                ),
                const SizedBox(height: 16),
                Text(
                  context.tr(
                    'Reply length (all models)',
                    'Longueur des réponses (tous les modèles)',
                  ),
                  style: Theme.of(context).textTheme.titleSmall?.copyWith(
                    fontWeight: FontWeight.w700,
                  ),
                ),
                const SizedBox(height: 2),
                Text(
                  context.tr(
                    'Applies to both Chat and Tarkh Voice.',
                    'S’applique au chat et à Tarkh Voice.',
                  ),
                  style: Theme.of(context).textTheme.bodySmall?.copyWith(
                    color: Theme.of(context).colorScheme.onSurfaceVariant,
                  ),
                ),
                const SizedBox(height: 8),
                SegmentedButton<ReplyLength>(
                  key: const Key('settings_reply_length_selector'),
                  showSelectedIcon: false,
                  style: SegmentedButton.styleFrom(
                    visualDensity: VisualDensity.compact,
                    padding: const EdgeInsets.symmetric(horizontal: 6),
                  ),
                  segments: [
                    ButtonSegment(
                      value: ReplyLength.short,
                      label: Text(
                        context.tr('Short', 'Court'),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                    ButtonSegment(
                      value: ReplyLength.balanced,
                      label: Text(
                        context.tr('Normal', 'Normal'),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                    ButtonSegment(
                      value: ReplyLength.detailed,
                      label: Text(
                        context.tr('Detailed', 'Détaillé'),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                  ],
                  selected: {settings.replyLength},
                  onSelectionChanged: (value) {
                    HapticFeedback.selectionClick();
                    final nextLen = value.single;
                    viewModel.updateSettings(
                      viewModel.settings.copyWith(
                        replyLength: nextLen,
                        maxTokens: nextLen.defaultChatMaxTokens,
                      ),
                    );
                  },
                ),
                const SizedBox(height: 10),
                _TokenLimitField(
                  value: settings.maxTokens,
                  onChanged: (value) => viewModel.updateSettings(
                    viewModel.settings.copyWith(maxTokens: value),
                  ),
                ),
                const SizedBox(height: 6),
                Wrap(
                  spacing: 6,
                  runSpacing: 4,
                  children: [
                    for (final presetTok in const [512, 2048, 4096, 8192])
                      ChoiceChip(
                        key: Key('settings_max_tokens_$presetTok'),
                        label: Text('$presetTok'),
                        visualDensity: VisualDensity.compact,
                        selected: settings.maxTokens == presetTok,
                        onSelected: (_) {
                          HapticFeedback.selectionClick();
                          final mapped = presetTok <= 512
                              ? ReplyLength.short
                              : presetTok >= 4096
                                  ? ReplyLength.detailed
                                  : ReplyLength.balanced;
                          viewModel.updateSettings(
                            viewModel.settings.copyWith(
                              maxTokens: presetTok,
                              replyLength: mapped,
                            ),
                          );
                        },
                      ),
                  ],
                ),
                if (thinkAvailable && settings.think && settings.maxTokens < 4096) ...[
                  const SizedBox(height: 4),
                  Text(
                    context.tr(
                      'Auto-boosted to 4096 while Thinking is on',
                      'Relevé automatiquement à 4096 avec la réflexion active',
                    ),
                    style: Theme.of(context).textTheme.bodySmall?.copyWith(
                      color: Theme.of(context).colorScheme.onSurfaceVariant,
                    ),
                  ),
                ],
                const SizedBox(height: 16),
                Text(context.tr('Appearance', 'Apparence')),
                const SizedBox(height: 8),
                SegmentedButton<ThemeMode>(
                  showSelectedIcon: false,
                  style: SegmentedButton.styleFrom(
                    visualDensity: VisualDensity.compact,
                    padding: const EdgeInsets.symmetric(horizontal: 6),
                  ),
                  segments: [
                    ButtonSegment(
                      value: ThemeMode.system,
                      label: Text(
                        context.tr('System', 'Système'),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                    ButtonSegment(
                      value: ThemeMode.light,
                      label: Text(
                        context.tr('Light', 'Clair'),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                    ButtonSegment(
                      value: ThemeMode.dark,
                      label: Text(
                        context.tr('Dark', 'Sombre'),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                  ],
                  selected: {settings.themeMode},
                  onSelectionChanged: (value) => viewModel.updateSettings(
                    viewModel.settings.copyWith(themeMode: value.single),
                  ),
                ),
                const SizedBox(height: 12),
                Material(
                  color: Theme.of(context).colorScheme.surfaceContainer,
                  borderRadius: BorderRadius.circular(12),
                  child: InkWell(
                    borderRadius: BorderRadius.circular(12),
                    onTap: () {
                      HapticFeedback.selectionClick();
                      showLanguagePickerSheet(context, viewModel);
                    },
                    child: Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 14,
                        vertical: 12,
                      ),
                      decoration: BoxDecoration(
                        borderRadius: BorderRadius.circular(12),
                        border: Border.all(
                          color: Theme.of(context).colorScheme.outlineVariant,
                        ),
                      ),
                      child: Row(
                        children: [
                          const Icon(Icons.translate_rounded, size: 20),
                          const SizedBox(width: 12),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Text(
                                  context.tr('Language', 'Langue'),
                                  style: Theme.of(context)
                                      .textTheme
                                      .labelMedium
                                      ?.copyWith(
                                        color: Theme.of(
                                          context,
                                        ).colorScheme.onSurfaceVariant,
                                      ),
                                ),
                                const SizedBox(height: 2),
                                Text(
                                  settings.language.nativeName ==
                                          settings.language.englishName
                                      ? settings.language.nativeName
                                      : '${settings.language.nativeName} · ${settings.language.englishName}',
                                  maxLines: 1,
                                  overflow: TextOverflow.ellipsis,
                                  style: Theme.of(context)
                                      .textTheme
                                      .bodyMedium
                                      ?.copyWith(fontWeight: FontWeight.w600),
                                ),
                              ],
                            ),
                          ),
                          Icon(
                            Directionality.of(context) == TextDirection.rtl
                                ? Icons.chevron_left_rounded
                                : Icons.chevron_right_rounded,
                            size: 20,
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
                const SizedBox(height: 10),
                Material(
                  color: Theme.of(context).colorScheme.surfaceContainer,
                  borderRadius: BorderRadius.circular(12),
                  child: InkWell(
                    key: const Key('settings_download_source_tile'),
                    borderRadius: BorderRadius.circular(12),
                    onTap: () {
                      HapticFeedback.selectionClick();
                      showDownloadSourcePickerSheet(
                        context,
                        current: settings.downloadSource,
                        onSelected: (next) => viewModel.updateSettings(
                          viewModel.settings.copyWith(downloadSource: next),
                        ),
                      );
                    },
                    child: Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 14,
                        vertical: 12,
                      ),
                      decoration: BoxDecoration(
                        borderRadius: BorderRadius.circular(12),
                        border: Border.all(
                          color: Theme.of(context).colorScheme.outlineVariant,
                        ),
                      ),
                      child: Row(
                        children: [
                          const Icon(Icons.cloud_download_outlined, size: 20),
                          const SizedBox(width: 12),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Text(
                                  context.tr(
                                    'Download source',
                                    'Source de téléchargement',
                                  ),
                                  style: Theme.of(context)
                                      .textTheme
                                      .labelMedium
                                      ?.copyWith(
                                        color: Theme.of(
                                          context,
                                        ).colorScheme.onSurfaceVariant,
                                      ),
                                ),
                                const SizedBox(height: 2),
                                Text(
                                  settings.downloadSource.label(
                                    context.appLanguage,
                                  ),
                                  maxLines: 1,
                                  overflow: TextOverflow.ellipsis,
                                  style: Theme.of(context)
                                      .textTheme
                                      .bodyMedium
                                      ?.copyWith(fontWeight: FontWeight.w600),
                                ),
                              ],
                            ),
                          ),
                          Icon(
                            Directionality.of(context) == TextDirection.rtl
                                ? Icons.chevron_left_rounded
                                : Icons.chevron_right_rounded,
                            size: 20,
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
                const SizedBox(height: 16),
                Text(
                  context.tr(
                    'Temperature · ${settings.temperature.toStringAsFixed(2)}',
                    'Température · ${settings.temperature.toStringAsFixed(2)}',
                  ),
                ),
                Slider(
                  value: settings.temperature.clamp(0.0, 2.0),
                  min: 0,
                  max: 2,
                  divisions: 40,
                  label: settings.temperature.toStringAsFixed(2),
                  onChanged: (value) => viewModel.updateSettings(
                    settings.copyWith(temperature: value),
                  ),
                ),
                Text('Top-p · ${settings.topP.toStringAsFixed(2)}'),
                Slider(
                  value: settings.topP,
                  min: 0.05,
                  max: 1,
                  divisions: 19,
                  label: settings.topP.toStringAsFixed(2),
                  onChanged: (value) =>
                      viewModel.updateSettings(settings.copyWith(topP: value)),
                ),
                Text(
                  context.tr(
                    'Repeat penalty · ${settings.repeatPenalty.toStringAsFixed(2)}',
                    'Pénalité de répétition · ${settings.repeatPenalty.toStringAsFixed(2)}',
                  ),
                ),
                Slider(
                  value: settings.repeatPenalty.clamp(1.0, 1.5),
                  min: 1.0,
                  max: 1.5,
                  divisions: 50,
                  label: settings.repeatPenalty.toStringAsFixed(2),
                  onChanged: (value) => viewModel.updateSettings(
                    settings.copyWith(
                      repeatPenalty: double.parse(value.toStringAsFixed(2)),
                    ),
                  ),
                ),
                Row(
                  children: [
                    Expanded(
                      child: Text(
                        settings.isPresencePenaltyAuto
                            ? context.tr(
                                'Presence penalty · Auto (${request.presencePenalty.toStringAsFixed(2)})',
                                'Pénalité de présence · Auto (${request.presencePenalty.toStringAsFixed(2)})',
                              )
                            : context.tr(
                                'Presence penalty · ${settings.presencePenalty.toStringAsFixed(2)}',
                                'Pénalité de présence · ${settings.presencePenalty.toStringAsFixed(2)}',
                              ),
                      ),
                    ),
                    if (!settings.isPresencePenaltyAuto)
                      TextButton(
                        style: TextButton.styleFrom(
                          visualDensity: VisualDensity.compact,
                          padding: const EdgeInsets.symmetric(horizontal: 8),
                        ),
                        onPressed: () => viewModel.updateSettings(
                          settings.copyWith(presencePenalty: -1.0),
                        ),
                        child: const Text('Auto'),
                      ),
                  ],
                ),
                Slider(
                  value: (settings.isPresencePenaltyAuto
                          ? request.presencePenalty
                          : settings.presencePenalty)
                      .clamp(0.0, 2.0),
                  min: 0.0,
                  max: 2.0,
                  divisions: 20,
                  label: (settings.isPresencePenaltyAuto
                          ? request.presencePenalty
                          : settings.presencePenalty)
                      .toStringAsFixed(2),
                  onChanged: (value) => viewModel.updateSettings(
                    settings.copyWith(
                      presencePenalty: double.parse(value.toStringAsFixed(2)),
                    ),
                  ),
                ),
                Padding(
                  padding: const EdgeInsets.only(bottom: 8),
                  child: Text(
                    context.tr(
                      'Auto applies anti-loop penalty on Qwen4 (0.6-1.0). Drag to override.',
                      'Auto applique un anti-boucle sur Qwen4 (0,6-1,0). Glisser pour ajuster.',
                    ),
                    style: Theme.of(context).textTheme.bodySmall?.copyWith(
                      color: Theme.of(context).colorScheme.onSurfaceVariant,
                    ),
                  ),
                ),
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  title: Text(context.tr('Thinking', 'Raisonnement (Think)')),
                  subtitle: Text(
                    context.tr(
                      'Availability depends on the model and server.',
                      'Selon les capacités du modèle et du serveur.',
                    ),
                  ),
                  value: thinkAvailable && settings.think,
                  onChanged: thinkAvailable
                      ? (value) => viewModel.updateSettings(
                          settings.copyWith(think: value),
                        )
                      : null,
                ),
                DropdownButtonFormField<String>(
                  key: ValueKey((request.effort, efforts.join(','))),
                  initialValue: request.effort,
                  isExpanded: true,
                  decoration: InputDecoration(
                    labelText: context.tr(
                      'Reasoning effort',
                      'Effort de raisonnement',
                    ),
                  ),
                  items: [
                    for (final effort in efforts)
                      DropdownMenuItem(
                        value: effort,
                        child: Text(effort, overflow: TextOverflow.ellipsis),
                      ),
                  ],
                  onChanged: !settings.think || !thinkAvailable
                      ? null
                      : (value) {
                          if (value != null) {
                            viewModel.updateSettings(
                              settings.copyWith(effort: value),
                            );
                          }
                        },
                ),
                const SizedBox(height: 10),
                DropdownButtonFormField<int>(
                  key: ValueKey((settings.thinkingBudget, request.maxTokens)),
                  initialValue: const [-1, 512, 1024, 2048, 4096, 8192, 0]
                          .contains(settings.thinkingBudget)
                      ? settings.thinkingBudget
                      : -1,
                  isExpanded: true,
                  decoration: InputDecoration(
                    labelText: context.tr(
                      'Thinking budget (hard cap)',
                      'Budget de réflexion (plafond dur)',
                    ),
                    helperText: context.tr(
                      'Forces a clean </think> transition so models never burn all tokens thinking.',
                      'Force un </think> propre pour que le modèle garde toujours des tokens pour la réponse.',
                    ),
                    helperMaxLines: 2,
                  ),
                  items: [
                    DropdownMenuItem(
                      value: -1,
                      child: Text(
                        context.tr(
                          'Auto (max ${ChatSettings.resolveAutoThinkingBudget(request.maxTokens)} tok)',
                          'Auto (max ${ChatSettings.resolveAutoThinkingBudget(request.maxTokens)} tok)',
                        ),
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                    DropdownMenuItem(
                      value: 512,
                      child: Text(
                        context.tr('512 tokens (Fast)', '512 tokens (Rapide)'),
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                    const DropdownMenuItem(
                      value: 1024,
                      child: Text('1K tokens', overflow: TextOverflow.ellipsis),
                    ),
                    const DropdownMenuItem(
                      value: 2048,
                      child: Text('2K tokens', overflow: TextOverflow.ellipsis),
                    ),
                    const DropdownMenuItem(
                      value: 4096,
                      child: Text('4K tokens', overflow: TextOverflow.ellipsis),
                    ),
                    const DropdownMenuItem(
                      value: 8192,
                      child: Text('8K tokens', overflow: TextOverflow.ellipsis),
                    ),
                    DropdownMenuItem(
                      value: 0,
                      child: Text(
                        context.tr('Unlimited', 'Illimité'),
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                  ],
                  onChanged: !settings.think || !thinkAvailable
                      ? null
                      : (value) {
                          if (value != null) {
                            viewModel.updateSettings(
                              settings.copyWith(thinkingBudget: value),
                            );
                          }
                        },
                ),
                const SizedBox(height: 12),
                Text(
                  context.tr('Assistant role presets', 'Rôles rapides'),
                  style: Theme.of(context).textTheme.labelLarge,
                ),
                const SizedBox(height: 6),
                Wrap(
                  spacing: 6,
                  runSpacing: 4,
                  children: [
                    for (final preset in _systemPresets(context))
                      ChoiceChip(
                        label: Text(preset.label),
                        selected: settings.systemPrompt.trim() ==
                            preset.prompt.trim(),
                        onSelected: (_) => viewModel.updateSettings(
                          viewModel.settings.copyWith(
                            systemPrompt: preset.prompt,
                          ),
                        ),
                      ),
                  ],
                ),
                const SizedBox(height: 8),
                _SystemPromptField(
                  value: settings.systemPrompt,
                  onChanged: (value) => viewModel.updateSettings(
                    viewModel.settings.copyWith(systemPrompt: value),
                  ),
                ),
                const Divider(height: 24),
                Text(
                  context.tr(
                    'Web Search & Memory',
                    'Recherche Web & Mémoire',
                  ),
                  style: Theme.of(context).textTheme.labelLarge,
                ),
                const SizedBox(height: 4),
                SwitchListTile(
                  key: const Key('settings_deep_research_switch'),
                  contentPadding: EdgeInsets.zero,
                  title: Text(context.tr('Deep Research', 'Deep Research')),
                  subtitle: Text(
                    context.tr(
                      'Gather 12–16 federated sources with full-page reading.',
                      'Rassemble 12 à 16 sources fédérées avec lecture complète des pages.',
                    ),
                  ),
                  value: settings.deepResearch,
                  onChanged: (value) => viewModel.updateSettings(
                    settings.copyWith(
                      deepResearch: value,
                      webSearch: value ? true : settings.webSearch,
                    ),
                  ),
                ),
                const SizedBox(height: 4),
                _SearxngUrlField(
                  value: settings.searxngUrl,
                  onChanged: (value) => viewModel.updateSettings(
                    viewModel.settings.copyWith(searxngUrl: value.trim()),
                  ),
                ),
                const SizedBox(height: 6),
                SwitchListTile(
                  key: const Key('settings_auto_compact_switch'),
                  contentPadding: EdgeInsets.zero,
                  title: Text(
                    context.tr(
                      'Auto-compact context',
                      'Auto-compaction du contexte',
                    ),
                  ),
                  subtitle: Text(
                    context.tr(
                      'Summarize older turns automatically above 80% context.',
                      'Résume automatiquement les anciens tours au-delà de 80 % du contexte.',
                    ),
                  ),
                  value: settings.autoCompact,
                  onChanged: (value) => viewModel.updateSettings(
                    settings.copyWith(autoCompact: value),
                  ),
                ),
                if (!settings.useEmbedded) ...[
                  const SizedBox(height: 8),
                  DropdownButtonFormField<ReasoningProtocol>(
                    initialValue: settings.reasoningProtocol,
                    isExpanded: true,
                    decoration: InputDecoration(
                      labelText: context.tr(
                        'Server request format',
                        'Format de requête du serveur',
                      ),
                    ),
                    items: [
                      DropdownMenuItem(
                        value: ReasoningProtocol.automatic,
                        child: Text(
                          context.tr('Auto detect', 'Détection automatique'),
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                      DropdownMenuItem(
                        value: ReasoningProtocol.standard,
                        child: Text(
                          context.tr('OpenAI-compatible', 'OpenAI compatible'),
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                      DropdownMenuItem(
                        value: ReasoningProtocol.openAi,
                        child: Text(
                          context.tr(
                            'OpenAI with reasoning_effort',
                            'OpenAI avec reasoning_effort',
                          ),
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                      DropdownMenuItem(
                        value: ReasoningProtocol.llamaCpp,
                        child: Text(
                          context.tr(
                            'Tarkh Native / Inkling',
                            'Tarkh Natif / Inkling',
                          ),
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                    ],
                    onChanged: (protocol) {
                      if (protocol != null) {
                        viewModel.updateSettings(
                          settings.copyWith(reasoningProtocol: protocol),
                        );
                      }
                    },
                  ),
                ],
                if (settings.useEmbedded) ...[
                  const Divider(height: 24),
                  Text(
                    context.tr(
                      'Engine Performance & Thermal Guard',
                      'Performance & Régulation thermique',
                    ),
                    style: Theme.of(context).textTheme.labelLarge,
                  ),
                  const SizedBox(height: 4),
                  SwitchListTile(
                    key: const Key('settings_adaptive_spec_switch'),
                    contentPadding: EdgeInsets.zero,
                    title: Text(
                      context.tr(
                        'Adaptive speculative guard',
                        'Régulateur spéculatif adaptatif',
                      ),
                    ),
                    subtitle: Text(
                      context.tr(
                        'Dynamically adapts draft length & skips MoE verify below break-even (100% lossless).',
                        'Adapte la longueur de brouillon et évite les vérifs MoE non rentables (100 % sans perte).',
                      ),
                    ),
                    value: settings.adaptiveSpeculative,
                    onChanged: (value) => viewModel.updateSettings(
                      settings.copyWith(adaptiveSpeculative: value),
                    ),
                  ),
                  SwitchListTile(
                    key: const Key('settings_adaptive_thermal_switch'),
                    contentPadding: EdgeInsets.zero,
                    title: Text(
                      context.tr(
                        'Adaptive thermal pacing',
                        'Régulation thermique adaptative',
                      ),
                    ),
                    subtitle: Text(
                      context.tr(
                        '100% peak speed when cool; micro C-state rests activate only during SoC throttling or heat.',
                        '100 % vitesse max à froid ; micro-pauses C-state uniquement en cas de surchauffe.',
                      ),
                    ),
                    value: settings.adaptiveThermal,
                    onChanged: (value) => viewModel.updateSettings(
                      settings.copyWith(adaptiveThermal: value),
                    ),
                  ),
                  if (onOpenApiTab != null) ...[
                    const SizedBox(height: 6),
                    OutlinedButton.icon(
                      key: const Key('settings_open_api_tab_btn'),
                      onPressed: () {
                        HapticFeedback.selectionClick();
                        Navigator.of(context).pop();
                        onOpenApiTab!();
                      },
                      icon: const Icon(Icons.api_rounded, size: 18),
                      label: Text(
                        context.tr(
                          'Open API Tab (USB-C / Bluetooth · Hermes, Pi, OpenCode)',
                          'Ouvrir onglet API (USB-C / Bluetooth · Hermes, Pi, OpenCode)',
                        ),
                      ),
                    ),
                  ],
                ],
                const Divider(height: 28),
                Text(
                  context.tr(
                    'Community & Feedback',
                    'Communauté & Retours',
                  ),
                  style: Theme.of(context).textTheme.labelLarge,
                ),
                const SizedBox(height: 4),
                Text(
                  context.tr(
                    '100% opt-in · Zero chats, prompts, API keys, or IPs shared.',
                    '100 % volontaire · Zéro chat, prompt, clé API ou IP partagé.',
                  ),
                  style: Theme.of(context).textTheme.bodySmall?.copyWith(
                    color: Theme.of(context).colorScheme.onSurfaceVariant,
                  ),
                ),
                const SizedBox(height: 10),
                Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  children: [
                    OutlinedButton.icon(
                      key: const Key('settings_engine_logs_btn'),
                      onPressed: () async {
                        HapticFeedback.selectionClick();
                        final lines = await viewModel.fetchEngineLogs();
                        if (!context.mounted) return;
                        final text = lines.isEmpty
                            ? context.tr(
                                'No engine logs yet. Load a model to see live prefill, decode, KV cache, and request diagnostics.',
                                'Aucun log moteur pour le moment. Chargez un modèle pour voir le prefill, le decode, le KV cache et les requêtes.',
                              )
                            : lines.join('\n');
                        await showDialog<void>(
                          context: context,
                          builder: (ctx) => AlertDialog(
                            title: Text(context.tr('Engine Logs', 'Logs moteur')),
                            content: SizedBox(
                              width: double.maxFinite,
                              height: 360,
                              child: SingleChildScrollView(
                                reverse: true,
                                child: SelectableText(
                                  text,
                                  style: const TextStyle(
                                    fontFamily: 'monospace',
                                    fontSize: 11,
                                    height: 1.35,
                                  ),
                                ),
                              ),
                            ),
                            actions: [
                              TextButton.icon(
                                onPressed: () {
                                  Clipboard.setData(ClipboardData(text: text));
                                  Navigator.of(ctx).pop();
                                  showTarkhToast(
                                    context,
                                    context.tr(
                                      'Engine logs copied to clipboard.',
                                      'Logs moteur copiés dans le presse-papiers.',
                                    ),
                                  );
                                },
                                icon: const Icon(Icons.copy_rounded, size: 16),
                                label: Text(context.tr('Copy Logs', 'Copier les logs')),
                              ),
                              TextButton(
                                onPressed: () => Navigator.of(ctx).pop(),
                                child: Text(context.tr('Close', 'Fermer')),
                              ),
                            ],
                          ),
                        );
                      },
                      icon: const Icon(Icons.terminal_rounded, size: 18),
                      label: Text(context.tr('Engine Logs', 'Logs moteur')),
                    ),
                    OutlinedButton.icon(
                      key: const Key('settings_report_bug_btn'),
                      onPressed: () async {
                        HapticFeedback.selectionClick();
                        final opened = await viewModel.reportBugToGitHub();
                        if (!context.mounted) return;
                        showTarkhToast(
                          context,
                          opened
                              ? context.tr(
                                  'Diagnostics copied · opening GitHub bug report…',
                                  'Diagnostic copié · ouverture du signalement GitHub…',
                                )
                              : context.tr(
                                  'Diagnostics copied to clipboard (open github.com/RubenTorney/tarkh/issues).',
                                  'Diagnostic copié dans le presse-papiers (github.com/RubenTorney/tarkh/issues).',
                                ),
                        );
                      },
                      icon: const Icon(Icons.bug_report_outlined, size: 18),
                      label: Text(
                        context.tr(
                          'Report a Bug (GitHub)',
                          'Signaler un bug (GitHub)',
                        ),
                      ),
                    ),
                    OutlinedButton.icon(
                      key: const Key('settings_share_bench_btn'),
                      onPressed: () async {
                        HapticFeedback.selectionClick();
                        final res = await viewModel.shareBenchmarkToGitHub();
                        if (!context.mounted) return;
                        showTarkhToast(
                          context,
                          res.opened
                              ? context.tr(
                                  'Benchmark JSON copied · opening GitHub…',
                                  'JSON benchmark copié · ouverture de GitHub…',
                                )
                              : context.tr(
                                  'Benchmark JSON copied to clipboard.',
                                  'JSON benchmark copié dans le presse-papiers.',
                                ),
                        );
                      },
                      icon: const Icon(Icons.ios_share_rounded, size: 18),
                      label: Text(
                        context.tr(
                          'Share Benchmark',
                          'Partager un benchmark',
                        ),
                      ),
                    ),
                  ],
                ),
              ],
            );
          },
        ),
      ),
    );
  }

  List<({String label, String prompt})> _systemPresets(BuildContext context) => [
    (label: context.tr('Default', 'Défaut'), prompt: ''),
    (
      label: context.tr('Coder', 'Codeur'),
      prompt: context.tr(
        'You are a senior software engineer. Give clean, accurate, production-ready code with concise explanations.',
        'Tu es un ingénieur logiciel senior. Donne du code propre, exact et prêt pour la production, avec des explications concises.',
      ),
    ),
    (
      label: context.tr('Writer', 'Rédacteur'),
      prompt: context.tr(
        'You are an expert editor and writer. Write clearly, naturally, and concisely with crisp structure.',
        'Tu es un rédacteur expert. Écris de façon claire, naturelle et structurée, sans remplissage.',
      ),
    ),
    (
      label: context.tr('Summary', 'Synthèse'),
      prompt: context.tr(
        'Always summarize key points in short, structured bullet points and highlight concrete actions.',
        'Résume toujours les points essentiels en puces courtes et structurées en mettant en avant les actions concrètes.',
      ),
    ),
    (
      label: context.tr('Tutor', 'Professeur'),
      prompt: context.tr(
        'Explain concepts step by step with concrete examples and check understanding clearly.',
        'Explique les notions étape par étape avec des exemples concrets et pédagogiques.',
      ),
    ),
  ];
}

class _SystemPromptField extends StatefulWidget {
  const _SystemPromptField({required this.value, required this.onChanged});

  final String value;
  final ValueChanged<String> onChanged;

  @override
  State<_SystemPromptField> createState() => _SystemPromptFieldState();
}

class _SystemPromptFieldState extends State<_SystemPromptField> {
  final _focus = FocusNode();
  late final _controller = TextEditingController(text: widget.value);

  @override
  void didUpdateWidget(covariant _SystemPromptField oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.value != _controller.text &&
        (!_focus.hasFocus || oldWidget.value != widget.value)) {
      _controller.value = TextEditingValue(
        text: widget.value,
        selection: TextSelection.collapsed(offset: widget.value.length),
      );
    }
  }

  @override
  void dispose() {
    _controller.dispose();
    _focus.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => TextFormField(
    controller: _controller,
    focusNode: _focus,
    minLines: 2,
    maxLines: 4,
    maxLength: 4000,
    decoration: InputDecoration(
      labelText: context.tr('System prompt', 'Consigne système'),
      hintText: context.tr('Optional', 'Facultative'),
      alignLabelWithHint: true,
    ),
    onChanged: widget.onChanged,
  );
}

class _TokenLimitField extends StatefulWidget {
  const _TokenLimitField({required this.value, required this.onChanged});

  final int value;
  final ValueChanged<int> onChanged;

  @override
  State<_TokenLimitField> createState() => _TokenLimitFieldState();
}

class _TokenLimitFieldState extends State<_TokenLimitField> {
  final _focus = FocusNode();
  late final _controller = TextEditingController(text: '${widget.value}');

  @override
  void didUpdateWidget(covariant _TokenLimitField oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!_focus.hasFocus && oldWidget.value != widget.value) {
      _controller.text = '${widget.value}';
    }
  }

  @override
  void dispose() {
    _controller.dispose();
    _focus.dispose();
    super.dispose();
  }

  int? _parse(String? raw) {
    final value = int.tryParse(raw ?? '');
    return value != null && value >= 1 && value <= 131072 ? value : null;
  }

  @override
  Widget build(BuildContext context) => TextFormField(
    controller: _controller,
    focusNode: _focus,
    keyboardType: TextInputType.number,
    decoration: InputDecoration(
      labelText: context.tr(
        'Maximum response length',
        'Longueur maximale de réponse',
      ),
      suffixText: 'tokens',
    ),
    autovalidateMode: AutovalidateMode.onUserInteraction,
    validator: (raw) => _parse(raw) == null
        ? context.tr(
            'Enter a value between 1 and 131,072.',
            'Saisissez une valeur entre 1 et 131 072.',
          )
        : null,
    onChanged: (raw) {
      final value = _parse(raw);
      if (value != null) widget.onChanged(value);
    },
    onTapOutside: (_) => _focus.unfocus(),
    textInputAction: TextInputAction.done,
  );
}

class _SearxngUrlField extends StatefulWidget {
  const _SearxngUrlField({required this.value, required this.onChanged});

  final String value;
  final ValueChanged<String> onChanged;

  @override
  State<_SearxngUrlField> createState() => _SearxngUrlFieldState();
}

class _SearxngUrlFieldState extends State<_SearxngUrlField> {
  final _focus = FocusNode();
  late final _controller = TextEditingController(text: widget.value);

  @override
  void didUpdateWidget(covariant _SearxngUrlField oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!_focus.hasFocus && oldWidget.value != widget.value) {
      _controller.text = widget.value;
    }
  }

  @override
  void dispose() {
    _controller.dispose();
    _focus.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => TextFormField(
    key: const Key('settings_searxng_url_field'),
    controller: _controller,
    focusNode: _focus,
    keyboardType: TextInputType.url,
    decoration: InputDecoration(
      labelText: context.tr(
        'SearXNG instance URL (optional)',
        'URL SearXNG (facultative)',
      ),
      hintText: 'https://searx.example.org',
      helperText: context.tr(
        'Zero API key · federated with DuckDuckGo & open APIs',
        'Sans clé API · fédéré avec DuckDuckGo et API ouvertes',
      ),
      helperMaxLines: 2,
    ),
    onChanged: widget.onChanged,
    onTapOutside: (_) => _focus.unfocus(),
    textInputAction: TextInputAction.done,
  );
}
