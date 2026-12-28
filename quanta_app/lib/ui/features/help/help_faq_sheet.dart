import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../domain/models/app_language.dart';
import '../../../domain/models/chat_settings.dart';
import '../../../domain/models/tarkh_guide_content.dart';
import '../../core/quanta_motion.dart';
import '../../core/quanta_theme.dart';
import '../chat/chat_view_model.dart';
import 'onboarding_sheet.dart';

/// Opens the offline-first, searchable Swiss-Monochrome Help & FAQ Center.
Future<void> showHelpFaqSheet(
  BuildContext context,
  ChatViewModel viewModel, {
  VoidCallback? onOpenModels,
}) {
  return showModalBottomSheet<void>(
    context: context,
    isScrollControlled: true,
    useSafeArea: true,
    showDragHandle: true,
    builder: (ctx) => HelpFaqSheet(
      viewModel: viewModel,
      onOpenModels: onOpenModels,
    ),
  );
}

class HelpFaqSheet extends StatefulWidget {
  const HelpFaqSheet({
    super.key,
    required this.viewModel,
    this.onOpenModels,
  });

  final ChatViewModel viewModel;
  final VoidCallback? onOpenModels;

  @override
  State<HelpFaqSheet> createState() => _HelpFaqSheetState();
}

class _HelpFaqSheetState extends State<HelpFaqSheet> {
  final TextEditingController _searchCtrl = TextEditingController();
  String _query = '';
  bool _purging = false;

  @override
  void dispose() {
    _searchCtrl.dispose();
    super.dispose();
  }

  Future<void> _runPurgeRam() async {
    if (_purging) return;
    setState(() => _purging = true);
    try {
      await widget.viewModel.purgeRam();
    } finally {
      if (mounted) setState(() => _purging = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final qc = Theme.of(context).extension<QuantaColors>();
    final border = qc?.border ?? scheme.outlineVariant;
    final mutedText = qc?.mutedText ?? scheme.onSurfaceVariant;
    final cardSurface = qc?.cardSurface ?? scheme.surfaceContainerLowest;
    final okColor = qc?.ok ?? const Color(0xFF2D6A4F);

    return ListenableBuilder(
      listenable: widget.viewModel,
      builder: (context, _) {
        final vm = widget.viewModel;
        final lang = vm.settings.language;
        final mem = vm.memory;
        final storage = vm.storageStats;
        final report = evaluatePhoneReadiness(
          lang: lang,
          totalRamBytes: mem?.total,
          freeStorageBytes: storage?.availableBytes,
          batteryTempC: mem?.batteryTempC,
          hasInstalledModel: vm.localFiles.isNotEmpty,
        );
        final allItems = TarkhGuideStrings.faqItems(lang);
        final filtered = allItems
            .where((item) => item.matchesQuery(_query))
            .toList(growable: false);

        return DraggableScrollableSheet(
          expand: false,
          initialChildSize: 0.88,
          minChildSize: 0.55,
          maxChildSize: 0.96,
          builder: (context, scrollCtrl) {
            return SafeArea(
              top: false,
              child: ListView(
                controller: scrollCtrl,
                padding: EdgeInsets.fromLTRB(
                  20,
                  4,
                  20,
                  24 + MediaQuery.viewInsetsOf(context).bottom,
                ),
                children: [
                  QuantaSheetHeader(
                    title: TarkhGuideStrings.helpTitle(lang),
                    closeTooltip: lang.text('Close help', 'Fermer l’aide'),
                  ),
                  const SizedBox(height: 12),
                  // 1-Click Phone Readiness & Quick Fix Card
                  _DiagnosticCard(
                    report: report,
                    lang: lang,
                    isEco: vm.settings.powerProfile == PowerProfile.eco,
                    purging: _purging,
                    nativeAvailable: vm.nativeAvailable,
                    border: border,
                    cardSurface: cardSurface,
                    mutedText: mutedText,
                    okColor: okColor,
                    onPurgeRam: _runPurgeRam,
                    onSwitchEco: () {
                      HapticFeedback.selectionClick();
                      vm.applyPowerProfile(PowerProfile.eco);
                    },
                    onOpenModels: widget.onOpenModels == null
                        ? null
                        : () {
                            Navigator.of(context).maybePop();
                            widget.onOpenModels!();
                          },
                  ),
                  const SizedBox(height: 14),
                  // Search Field
                  TextField(
                    key: const Key('help_faq_search_field'),
                    controller: _searchCtrl,
                    onChanged: (v) => setState(() => _query = v),
                    decoration: InputDecoration(
                      prefixIcon: const Icon(Icons.search_rounded, size: 20),
                      suffixIcon: _query.isNotEmpty
                          ? IconButton(
                              onPressed: () {
                                _searchCtrl.clear();
                                setState(() => _query = '');
                              },
                              icon: const Icon(Icons.close_rounded, size: 18),
                            )
                          : null,
                      hintText: TarkhGuideStrings.searchFaqHint(lang),
                      isDense: true,
                      border: OutlineInputBorder(
                        borderRadius: BorderRadius.circular(12),
                      ),
                    ),
                  ),
                  const SizedBox(height: 14),
                  if (filtered.isEmpty)
                    Padding(
                      padding: const EdgeInsets.symmetric(vertical: 28),
                      child: Center(
                        child: Text(
                          lang.text(
                            'No matching help topics found.',
                            'Aucun sujet correspondant trouvé.',
                          ),
                          style: Theme.of(context).textTheme.bodyMedium
                              ?.copyWith(color: mutedText),
                        ),
                      ),
                    )
                  else
                    for (final item in filtered)
                      Container(
                        margin: const EdgeInsets.only(bottom: 8),
                        decoration: BoxDecoration(
                          color: cardSurface,
                          borderRadius: BorderRadius.circular(12),
                          border: Border.all(
                            color: border.withValues(alpha: 0.7),
                          ),
                        ),
                        child: Theme(
                          data: Theme.of(context).copyWith(
                            dividerColor: Colors.transparent,
                          ),
                          child: ExpansionTile(
                            key: Key('faq_item_${item.id}'),
                            tilePadding: const EdgeInsets.symmetric(
                              horizontal: 14,
                              vertical: 2,
                            ),
                            childrenPadding: const EdgeInsets.fromLTRB(
                              14,
                              0,
                              14,
                              14,
                            ),
                            title: Text(
                              item.question,
                              style: Theme.of(context).textTheme.titleSmall
                                  ?.copyWith(fontWeight: FontWeight.w600),
                            ),
                            subtitle: Text(
                              item.category,
                              style: Theme.of(context).textTheme.labelSmall
                                  ?.copyWith(color: mutedText),
                            ),
                            children: [
                              Align(
                                alignment: AlignmentDirectional.centerStart,
                                child: Text(
                                  item.answer,
                                  style: Theme.of(context).textTheme.bodySmall
                                      ?.copyWith(
                                        color: mutedText,
                                        height: 1.45,
                                      ),
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                  const SizedBox(height: 12),
                  // Footer Actions: Replay Starter Tour + Privacy + Report
                  Wrap(
                    spacing: 8,
                    runSpacing: 8,
                    children: [
                      OutlinedButton.icon(
                        key: const Key('help_replay_onboarding_btn'),
                        onPressed: () {
                          HapticFeedback.selectionClick();
                          Navigator.of(context).maybePop();
                          unawaited(
                            showOnboardingSheet(
                              context,
                              vm,
                              onOpenFullCatalog: widget.onOpenModels,
                            ),
                          );
                        },
                        icon: const Icon(Icons.replay_rounded, size: 17),
                        label: Text(TarkhGuideStrings.replayTourLabel(lang)),
                      ),
                      OutlinedButton.icon(
                        key: const Key('help_privacy_policy_btn'),
                        onPressed: () {
                          unawaited(vm.openUrl('https://rubentorney.com'));
                        },
                        icon: const Icon(Icons.shield_outlined, size: 17),
                        label: Text(
                          lang.text(
                            'Privacy Policy',
                            'Confidentialité',
                          ),
                        ),
                      ),
                      OutlinedButton.icon(
                        key: const Key('help_report_issue_btn'),
                        onPressed: () {
                          unawaited(
                            vm.openUrl(
                              'https://github.com/RubenTorney/tarkh/issues/new/choose',
                            ),
                          );
                        },
                        icon: const Icon(Icons.flag_outlined, size: 17),
                        label: Text(
                          lang.text(
                            'Report issue / AI output',
                            'Signaler un problème',
                          ),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            );
          },
        );
      },
    );
  }
}

class _DiagnosticCard extends StatelessWidget {
  const _DiagnosticCard({
    required this.report,
    required this.lang,
    required this.isEco,
    required this.purging,
    required this.nativeAvailable,
    required this.border,
    required this.cardSurface,
    required this.mutedText,
    required this.okColor,
    required this.onPurgeRam,
    required this.onSwitchEco,
    required this.onOpenModels,
  });

  final DeviceReadinessReport report;
  final AppLanguage lang;
  final bool isEco;
  final bool purging;
  final bool nativeAvailable;
  final Color border;
  final Color cardSurface;
  final Color mutedText;
  final Color okColor;
  final VoidCallback onPurgeRam;
  final VoidCallback onSwitchEco;
  final VoidCallback? onOpenModels;

  @override
  Widget build(BuildContext context) {
    final badgeColor = switch (report.level) {
      DeviceReadinessLevel.ready => okColor,
      DeviceReadinessLevel.caution => const Color(0xFFD97706),
      DeviceReadinessLevel.actionNeeded => const Color(0xFFDC2626),
    };
    return Container(
      key: const Key('help_diagnostic_card'),
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: cardSurface,
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: badgeColor.withValues(alpha: 0.55)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Icon(Icons.health_and_safety_outlined, color: badgeColor, size: 20),
              const SizedBox(width: 8),
              Expanded(
                child: Text(
                  report.headline,
                  style: Theme.of(context).textTheme.titleSmall?.copyWith(
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 6),
          Text(
            report.detail,
            style: Theme.of(context).textTheme.bodySmall?.copyWith(
              color: mutedText,
              height: 1.4,
            ),
          ),
          const SizedBox(height: 10),
          Wrap(
            spacing: 8,
            runSpacing: 6,
            children: [
              if (nativeAvailable)
                ActionChip(
                  key: const Key('help_diag_purge_ram_chip'),
                  avatar: Icon(
                    purging
                        ? Icons.hourglass_top_rounded
                        : Icons.cleaning_services_outlined,
                    size: 15,
                  ),
                  label: Text(
                    purging
                        ? lang.text('Cleaning...', 'Nettoyage...')
                        : lang.text('Purge RAM', 'Purger la RAM'),
                  ),
                  onPressed: purging ? null : onPurgeRam,
                ),
              if (!isEco)
                ActionChip(
                  key: const Key('help_diag_eco_chip'),
                  avatar: const Icon(Icons.eco_outlined, size: 15),
                  label: Text(lang.text('Switch to Eco', 'Passer en Éco')),
                  onPressed: onSwitchEco,
                ),
              if (onOpenModels != null)
                ActionChip(
                  key: const Key('help_diag_models_chip'),
                  avatar: const Icon(Icons.download_outlined, size: 15),
                  label: Text(lang.text('Models', 'Modèles')),
                  onPressed: onOpenModels,
                ),
            ],
          ),
        ],
      ),
    );
  }
}
