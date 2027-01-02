import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../domain/models/app_language.dart';
import '../../../domain/models/download_source.dart';
import '../../../domain/models/model_catalog.dart';
import '../../../domain/models/tarkh_guide_content.dart';
import '../../core/quanta_theme.dart';
import '../chat/chat_view_model.dart';
import '../settings/language_picker_sheet.dart';

/// Opens the 3-step Swiss-Monochrome Beginner Onboarding Wizard.
Future<void> showOnboardingSheet(
  BuildContext context,
  ChatViewModel viewModel, {
  VoidCallback? onOpenFullCatalog,
}) {
  return showModalBottomSheet<void>(
    context: context,
    isScrollControlled: true,
    useSafeArea: true,
    showDragHandle: true,
    builder: (ctx) => OnboardingSheet(
      viewModel: viewModel,
      onOpenFullCatalog: onOpenFullCatalog,
    ),
  );
}

class OnboardingSheet extends StatefulWidget {
  const OnboardingSheet({
    super.key,
    required this.viewModel,
    this.onOpenFullCatalog,
  });

  final ChatViewModel viewModel;
  final VoidCallback? onOpenFullCatalog;

  @override
  State<OnboardingSheet> createState() => _OnboardingSheetState();
}

class _OnboardingSheetState extends State<OnboardingSheet> {
  int _step = 0;
  TarkhStarterTier? _selectedTier;

  CatalogModel? _resolveCatalogModel(TarkhStarterTier tier) {
    final catalog = ModelCatalog.all;
    for (final m in catalog) {
      if (m.id == tier.catalogId) return m;
    }
    for (final m in catalog) {
      if (m.id == tier.fallbackCatalogId) return m;
    }
    return null;
  }

  bool _isTierInstalled(TarkhStarterTier tier) {
    final m = _resolveCatalogModel(tier);
    if (m == null) return false;
    return m
        .missingBundleFiles(
          widget.viewModel.localFiles,
          lang: widget.viewModel.settings.language,
        )
        .isEmpty;
  }

  void _finish({bool openCatalog = false}) {
    unawaited(widget.viewModel.completeOnboarding());
    Navigator.of(context).maybePop();
    if (openCatalog) {
      widget.onOpenFullCatalog?.call();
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
        final activeTier = _selectedTier ?? report.recommendedTier;

        return DraggableScrollableSheet(
          expand: false,
          initialChildSize: 0.86,
          minChildSize: 0.60,
          maxChildSize: 0.95,
          builder: (context, scrollCtrl) {
            return SafeArea(
              top: false,
              child: Column(
                children: [
                  Padding(
                    padding: const EdgeInsets.fromLTRB(20, 4, 16, 8),
                    child: Row(
                      children: [
                        Row(
                          mainAxisSize: MainAxisSize.min,
                          children: List.generate(3, (idx) {
                            final selected = idx == _step;
                            return AnimatedContainer(
                              duration: const Duration(milliseconds: 200),
                              margin: const EdgeInsetsDirectional.only(end: 6),
                              height: 6,
                              width: selected ? 22 : 6,
                              decoration: BoxDecoration(
                                color: selected
                                    ? scheme.onSurface
                                    : border.withValues(alpha: 0.8),
                                borderRadius: BorderRadius.circular(999),
                              ),
                            );
                          }),
                        ),
                        const SizedBox(width: 8),
                        Text(
                          '${_step + 1} / 3',
                          style: Theme.of(context).textTheme.labelMedium
                              ?.copyWith(color: mutedText),
                        ),
                        const Spacer(),
                        InkWell(
                          key: const Key('onboarding_lang_pill'),
                          borderRadius: BorderRadius.circular(8),
                          onTap: () {
                            HapticFeedback.selectionClick();
                            showLanguagePickerSheet(context, vm);
                          },
                          child: Container(
                            padding: const EdgeInsets.symmetric(
                              horizontal: 9,
                              vertical: 5,
                            ),
                            decoration: BoxDecoration(
                              borderRadius: BorderRadius.circular(8),
                              border: Border.all(color: border),
                            ),
                            child: Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                const Icon(Icons.translate_rounded, size: 14),
                                const SizedBox(width: 5),
                                Text(
                                  lang.shortBadge,
                                  style: Theme.of(context).textTheme.labelSmall
                                      ?.copyWith(fontWeight: FontWeight.w700),
                                ),
                              ],
                            ),
                          ),
                        ),
                        const SizedBox(width: 6),
                        TextButton(
                          key: const Key('onboarding_skip_btn'),
                          onPressed: _finish,
                          child: Text(TarkhGuideStrings.skipLabel(lang)),
                        ),
                      ],
                    ),
                  ),
                  Divider(height: 1, color: border.withValues(alpha: 0.5)),
                  Expanded(
                    child: ListView(
                      controller: scrollCtrl,
                      padding: const EdgeInsets.fromLTRB(20, 18, 20, 20),
                      children: [
                        if (_step == 0)
                          _buildStep1Welcome(
                            context,
                            lang: lang,
                            report: report,
                            border: border,
                            mutedText: mutedText,
                            cardSurface: cardSurface,
                            okColor: okColor,
                          )
                        else if (_step == 1)
                          _buildStep2ModelPicker(
                            context,
                            vm: vm,
                            lang: lang,
                            report: report,
                            selectedTier: activeTier,
                            border: border,
                            mutedText: mutedText,
                            cardSurface: cardSurface,
                            okColor: okColor,
                          )
                        else
                          _buildStep3QuickTips(
                            context,
                            lang: lang,
                            border: border,
                            mutedText: mutedText,
                            cardSurface: cardSurface,
                          ),
                      ],
                    ),
                  ),
                  Divider(height: 1, color: border.withValues(alpha: 0.5)),
                  Padding(
                    padding: const EdgeInsets.fromLTRB(20, 12, 20, 16),
                    child: Row(
                      children: [
                        if (_step > 0)
                          OutlinedButton(
                            key: const Key('onboarding_back_btn'),
                            onPressed: () => setState(() => _step -= 1),
                            child: Text(TarkhGuideStrings.backLabel(lang)),
                          )
                        else
                          const SizedBox.shrink(),
                        const Spacer(),
                        if (_step < 2)
                          FilledButton(
                            key: const Key('onboarding_next_btn'),
                            onPressed: () {
                              HapticFeedback.selectionClick();
                              setState(() => _step += 1);
                            },
                            child: Text(TarkhGuideStrings.nextLabel(lang)),
                          )
                        else
                          FilledButton(
                            key: const Key('onboarding_done_btn'),
                            onPressed: _finish,
                            child: Text(TarkhGuideStrings.startChatLabel(lang)),
                          ),
                      ],
                    ),
                  ),
                ],
              ),
            );
          },
        );
      },
    );
  }

  Widget _buildStep1Welcome(
    BuildContext context, {
    required AppLanguage lang,
    required DeviceReadinessReport report,
    required Color border,
    required Color mutedText,
    required Color cardSurface,
    required Color okColor,
  }) {
    final textTheme = Theme.of(context).textTheme;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Container(
          width: 48,
          height: 48,
          alignment: Alignment.center,
          decoration: BoxDecoration(
            color: Theme.of(context).colorScheme.onSurface,
            borderRadius: BorderRadius.circular(14),
          ),
          child: Text(
            'T',
            style: textTheme.headlineSmall?.copyWith(
              color: Theme.of(context).colorScheme.surface,
              fontWeight: FontWeight.w800,
            ),
          ),
        ),
        const SizedBox(height: 16),
        Text(
          TarkhGuideStrings.welcomeTitle(lang),
          key: const Key('onboarding_step1_title'),
          style: textTheme.headlineSmall?.copyWith(
            fontWeight: FontWeight.w700,
            height: 1.2,
          ),
        ),
        const SizedBox(height: 10),
        Text(
          TarkhGuideStrings.welcomeSubtitle(lang),
          style: textTheme.bodyMedium?.copyWith(color: mutedText, height: 1.45),
        ),
        const SizedBox(height: 18),
        _ReadinessPillCard(
          report: report,
          border: border,
          cardSurface: cardSurface,
          mutedText: mutedText,
          okColor: okColor,
        ),
        const SizedBox(height: 16),
        _PromiseRow(
          icon: Icons.airplanemode_active_rounded,
          title: lang.text('Works in Airplane Mode', 'Fonctionne en mode avion'),
          subtitle: lang.text(
            'Your messages and files never leave your device.',
            'Vos messages et fichiers ne quittent jamais votre appareil.',
          ),
          border: border,
          cardSurface: cardSurface,
          mutedText: mutedText,
        ),
        const SizedBox(height: 10),
        _PromiseRow(
          icon: Icons.description_outlined,
          title: lang.text(
            'Photos, PDF & Document Studio',
            'Photos, PDF & Studio Documents',
          ),
          subtitle: lang.text(
            'Attach files and export Word, Excel, PowerPoint, or PDF offline.',
            'Joignez vos fichiers et exportez en Word, Excel, PowerPoint ou PDF hors-ligne.',
          ),
          border: border,
          cardSurface: cardSurface,
          mutedText: mutedText,
        ),
        const SizedBox(height: 10),
        _PromiseRow(
          icon: Icons.devices_rounded,
          title: lang.text(
            'Phone, PC & Raspberry Pi 5',
            'Téléphone, PC & Raspberry Pi 5',
          ),
          subtitle: lang.text(
            'Pair with Tarkh Desktop over USB-C or connect to TarkhOS.',
            'Connectez Tarkh Desktop en USB-C ou votre Raspberry Pi 5 TarkhOS.',
          ),
          border: border,
          cardSurface: cardSurface,
          mutedText: mutedText,
        ),
      ],
    );
  }

  Widget _buildStep2ModelPicker(
    BuildContext context, {
    required ChatViewModel vm,
    required AppLanguage lang,
    required DeviceReadinessReport report,
    required TarkhStarterTier selectedTier,
    required Color border,
    required Color mutedText,
    required Color cardSurface,
    required Color okColor,
  }) {
    final textTheme = Theme.of(context).textTheme;
    final scheme = Theme.of(context).colorScheme;
    final progress = vm.bundleDownloadProgress;
    final isDownloading = progress != null && progress.active;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          TarkhGuideStrings.step2Title(lang),
          key: const Key('onboarding_step2_title'),
          style: textTheme.headlineSmall?.copyWith(fontWeight: FontWeight.w700),
        ),
        const SizedBox(height: 8),
        Text(
          TarkhGuideStrings.step2Subtitle(lang),
          style: textTheme.bodyMedium?.copyWith(color: mutedText, height: 1.45),
        ),
        const SizedBox(height: 16),
        if (isDownloading) ...[
          Container(
            padding: const EdgeInsets.all(14),
            margin: const EdgeInsets.only(bottom: 14),
            decoration: BoxDecoration(
              color: cardSurface,
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: okColor.withValues(alpha: 0.65)),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  '${lang.text('Downloading', 'Téléchargement')} · ${(progress.overallFraction * 100).round()}%',
                  style: textTheme.titleSmall?.copyWith(
                    fontWeight: FontWeight.w700,
                  ),
                ),
                const SizedBox(height: 8),
                LinearProgressIndicator(
                  value: progress.overallFraction.clamp(0.0, 1.0),
                  borderRadius: BorderRadius.circular(999),
                ),
                const SizedBox(height: 6),
                Text(
                  () {
                    final src = DownloadSource.formatActiveSource(
                      progress.activeSource,
                      lang,
                    );
                    if (src.isEmpty) return progress.fileName;
                    return '${progress.fileName} · ${lang.text('Source: $src', 'Source : $src')}';
                  }(),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: textTheme.bodySmall?.copyWith(color: mutedText),
                ),
              ],
            ),
          ),
        ],
        for (final tier in TarkhStarterTier.values) ...[
          Builder(
            builder: (context) {
              final isRec = tier == report.recommendedTier;
              final isSel = tier == selectedTier;
              final installed = _isTierInstalled(tier);
              final catalogModel = _resolveCatalogModel(tier);

              return GestureDetector(
                key: Key('onboarding_tier_${tier.name}'),
                onTap: () {
                  HapticFeedback.selectionClick();
                  setState(() => _selectedTier = tier);
                },
                child: AnimatedContainer(
                  duration: const Duration(milliseconds: 160),
                  margin: const EdgeInsets.only(bottom: 12),
                  padding: const EdgeInsets.all(14),
                  decoration: BoxDecoration(
                    color: cardSurface,
                    borderRadius: BorderRadius.circular(14),
                    border: Border.all(
                      color: isSel ? scheme.onSurface : border,
                      width: isSel ? 1.6 : 1.0,
                    ),
                  ),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        children: [
                          Expanded(
                            child: Text(
                              TarkhGuideStrings.tierTitle(lang, tier),
                              style: textTheme.titleSmall?.copyWith(
                                fontWeight: FontWeight.w700,
                              ),
                            ),
                          ),
                          if (installed)
                            _TagChip(
                              label: lang.text('Installed', 'Installé'),
                              color: okColor,
                            )
                          else if (isRec)
                            _TagChip(
                              label: TarkhGuideStrings.recommendedBadge(lang),
                              color: okColor,
                            ),
                        ],
                      ),
                      const SizedBox(height: 6),
                      Text(
                        TarkhGuideStrings.tierSubtitle(lang, tier),
                        style: textTheme.bodySmall?.copyWith(
                          color: mutedText,
                          height: 1.4,
                        ),
                      ),
                      if (isSel && !installed && catalogModel != null) ...[
                        const SizedBox(height: 12),
                        SizedBox(
                          width: double.infinity,
                          child: FilledButton.icon(
                            key: Key('onboarding_install_${tier.name}'),
                            onPressed: isDownloading
                                ? null
                                : () {
                                    HapticFeedback.mediumImpact();
                                    unawaited(
                                      vm.downloadCatalogBundle(catalogModel),
                                    );
                                  },
                            icon: const Icon(Icons.download_rounded, size: 18),
                            label: Text(
                              lang.text(
                                'Install now (${tier.approxSizeGb.toStringAsFixed(1)} GB)',
                                'Installer maintenant (${tier.approxSizeGb.toStringAsFixed(1)} Go)',
                              ),
                            ),
                          ),
                        ),
                      ],
                    ],
                  ),
                ),
              );
            },
          ),
        ],
        if (widget.onOpenFullCatalog != null)
          Align(
            alignment: AlignmentDirectional.centerStart,
            child: TextButton.icon(
              key: const Key('onboarding_open_catalog_btn'),
              onPressed: () => _finish(openCatalog: true),
              icon: const Icon(Icons.apps_rounded, size: 17),
              label: Text(
                lang.text(
                  'See all models in Library',
                  'Voir tous les modèles dans la Bibliothèque',
                ),
              ),
            ),
          ),
      ],
    );
  }

  Widget _buildStep3QuickTips(
    BuildContext context, {
    required AppLanguage lang,
    required Color border,
    required Color mutedText,
    required Color cardSurface,
  }) {
    final textTheme = Theme.of(context).textTheme;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          TarkhGuideStrings.step3Title(lang),
          key: const Key('onboarding_step3_title'),
          style: textTheme.headlineSmall?.copyWith(fontWeight: FontWeight.w700),
        ),
        const SizedBox(height: 14),
        _PromiseRow(
          icon: Icons.wifi_off_rounded,
          title: lang.text(
            '1. Test Airplane Mode anytime',
            '1. Testez en Mode Avion quand vous voulez',
          ),
          subtitle: lang.text(
            'Keep Web OFF for 100% offline chat, or toggle Web when you want fresh sources with citations.',
            'Gardez Web désactivé pour un chat 100% hors-ligne, ou activez Web pour des sources récentes.',
          ),
          border: border,
          cardSurface: cardSurface,
          mutedText: mutedText,
        ),
        const SizedBox(height: 10),
        _PromiseRow(
          icon: Icons.eco_outlined,
          title: lang.text(
            '2. Cool & quiet with Eco mode',
            '2. Frais et silencieux avec le mode Éco',
          ),
          subtitle: lang.text(
            'If your phone warms up during a long session, tap Switch to Eco in Settings or the top banner.',
            'Si le téléphone chauffe sur une longue session, passez en mode Éco dans les Réglages.',
          ),
          border: border,
          cardSurface: cardSurface,
          mutedText: mutedText,
        ),
        const SizedBox(height: 10),
        _PromiseRow(
          icon: Icons.help_outline_rounded,
          title: lang.text(
            '3. Built-in Help & 1-tap Diagnostics',
            '3. Aide intégrée & Diagnostic en 1 clic',
          ),
          subtitle: lang.text(
            'Tap the ? icon at the top of the screen anytime to search the offline FAQ or check phone readiness.',
            'Touchez l’icône ? en haut de l’écran pour consulter la FAQ hors-ligne ou diagnostiquer le téléphone.',
          ),
          border: border,
          cardSurface: cardSurface,
          mutedText: mutedText,
        ),
        const SizedBox(height: 16),
        Container(
          padding: const EdgeInsets.all(12),
          decoration: BoxDecoration(
            color: cardSurface,
            borderRadius: BorderRadius.circular(12),
            border: Border.all(color: border.withValues(alpha: 0.7)),
          ),
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Icon(Icons.info_outline_rounded, size: 18, color: mutedText),
              const SizedBox(width: 10),
              Expanded(
                child: Text(
                  TarkhGuideStrings.aiTransparencyNote(lang),
                  style: textTheme.bodySmall?.copyWith(
                    color: mutedText,
                    height: 1.4,
                  ),
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }
}

class _ReadinessPillCard extends StatelessWidget {
  const _ReadinessPillCard({
    required this.report,
    required this.border,
    required this.cardSurface,
    required this.mutedText,
    required this.okColor,
  });

  final DeviceReadinessReport report;
  final Color border;
  final Color cardSurface;
  final Color mutedText;
  final Color okColor;

  @override
  Widget build(BuildContext context) {
    final badgeColor = switch (report.level) {
      DeviceReadinessLevel.ready => okColor,
      DeviceReadinessLevel.caution => const Color(0xFFD97706),
      DeviceReadinessLevel.actionNeeded => const Color(0xFFDC2626),
    };
    final icon = switch (report.level) {
      DeviceReadinessLevel.ready => Icons.check_circle_outline_rounded,
      DeviceReadinessLevel.caution => Icons.thermostat_rounded,
      DeviceReadinessLevel.actionNeeded => Icons.storage_rounded,
    };
    return Container(
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: cardSurface,
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: badgeColor.withValues(alpha: 0.55)),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Icon(icon, color: badgeColor, size: 22),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  report.headline,
                  style: Theme.of(context).textTheme.titleSmall?.copyWith(
                    fontWeight: FontWeight.w700,
                  ),
                ),
                const SizedBox(height: 4),
                Text(
                  report.detail,
                  style: Theme.of(context).textTheme.bodySmall?.copyWith(
                    color: mutedText,
                    height: 1.4,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class _PromiseRow extends StatelessWidget {
  const _PromiseRow({
    required this.icon,
    required this.title,
    required this.subtitle,
    required this.border,
    required this.cardSurface,
    required this.mutedText,
  });

  final IconData icon;
  final String title;
  final String subtitle;
  final Color border;
  final Color cardSurface;
  final Color mutedText;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: cardSurface,
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: border.withValues(alpha: 0.7)),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Icon(icon, size: 20),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  title,
                  style: Theme.of(context).textTheme.titleSmall?.copyWith(
                    fontWeight: FontWeight.w600,
                  ),
                ),
                const SizedBox(height: 3),
                Text(
                  subtitle,
                  style: Theme.of(context).textTheme.bodySmall?.copyWith(
                    color: mutedText,
                    height: 1.35,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class _TagChip extends StatelessWidget {
  const _TagChip({required this.label, required this.color});

  final String label;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.14),
        borderRadius: BorderRadius.circular(999),
        border: Border.all(color: color.withValues(alpha: 0.45)),
      ),
      child: Text(
        label,
        style: Theme.of(context).textTheme.labelSmall?.copyWith(
          color: color,
          fontWeight: FontWeight.w700,
          fontSize: 10.5,
        ),
      ),
    );
  }
}
