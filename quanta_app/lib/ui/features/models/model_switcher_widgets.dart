import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../data/services/native_engine.dart';
import '../../../domain/models/app_language.dart';
import '../../../domain/models/model_catalog.dart';
import '../../core/quanta_motion.dart';
import '../../core/quanta_theme.dart';
import '../chat/chat_view_model.dart';
import 'engine_sheet.dart';
import 'model_library_sheet.dart';
import 'server_guard.dart';

enum _QuickSwitcherFollowup { openHub, openAbliterated }

/// Compact eye icon indicating current Vision availability inside the model selector pill.
class VisionStatusBadge extends StatelessWidget {
  const VisionStatusBadge({super.key, required this.status});

  final VisionAvailability status;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final (icon, color, tip) = switch (status) {
      VisionAvailability.active => (
        Icons.visibility_rounded,
        qc.ok,
        context.tr('Vision active', 'Vision active'),
      ),
      VisionAvailability.availableOff => (
        Icons.visibility_off_rounded,
        qc.mutedText,
        context.tr('Vision available (off)', 'Vision disponible (désactivée)'),
      ),
      VisionAvailability.unavailable => (
        Icons.hide_image_outlined,
        qc.mutedText.withValues(alpha: 0.45),
        context.tr('Vision unavailable', 'Vision indisponible'),
      ),
    };
    return Tooltip(
      message: tip,
      child: Icon(icon, size: 13.5, color: color),
    );
  }
}

/// Shared Swiss-monochrome Model Selector Pill used identically across
/// classic Chat and Live Voice headers.
class TarkhModelSelectorPill extends StatelessWidget {
  const TarkhModelSelectorPill({
    super.key,
    required this.viewModel,
    required this.onTap,
    this.fullWidth = true,
    this.pillKey = const Key('topbar_model_selector'),
  });

  final ChatViewModel viewModel;
  final VoidCallback? onTap;
  final bool fullWidth;
  final Key? pillKey;

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: viewModel,
      builder: (context, _) {
        final qc = Theme.of(context).extension<QuantaColors>()!;
        final scheme = Theme.of(context).colorScheme;
        final isDark = Theme.of(context).brightness == Brightness.dark;
        final isConnected =
            viewModel.connectionState == EngineConnectionState.connected;
        final statusColor = viewModel.isLoading
            ? scheme.primary
            : isConnected
            ? qc.ok
            : viewModel.engineError != null
            ? qc.err
            : qc.mutedText.withValues(alpha: 0.45);
        final localModel = viewModel.settings.useEmbedded
            ? viewModel.localModel
            : null;
        final fmtExt = (localModel?.formatExtension ?? '').toUpperCase();
        final isNativeFmt = fmtExt == '.TARKH';
        final showVisionInBar =
            isConnected &&
            viewModel.visionStatus == VisionAvailability.active;
        final cleanPillName = viewModel.settings.useEmbedded
            ? stripModelFileExtension(
                viewModel.isLoading
                    ? (viewModel.localModel?.displayName ??
                          viewModel.announcedModel)
                    : viewModel.announcedModel,
              )
            : viewModel.announcedModel;
        final modelPillLabel = isConnected
            ? '$cleanPillName · ${viewModel.activeContextLabel}'
            : viewModel.isLoading
            ? cleanPillName
            : viewModel.announcedModel;

        final inkStrong = scheme.primary;
        final inkOnStrong = scheme.onPrimary;
        final nameWidget = Text(
          modelPillLabel,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: TextStyle(
            fontSize: 13,
            fontWeight: FontWeight.w600,
            letterSpacing: -0.15,
            color: isConnected || viewModel.isLoading
                ? scheme.onSurface
                : qc.mutedText,
          ),
        );

        return Semantics(
          button: true,
          label: context.tr(
            'Active model: $modelPillLabel. Tap to switch.',
            'Modèle actif : $modelPillLabel. Appuyer pour changer.',
          ),
          child: Material(
            color: Colors.transparent,
            child: InkWell(
              key: pillKey,
              onTap: viewModel.initialized ? onTap : null,
              borderRadius: BorderRadius.circular(12),
              child: Container(
                constraints: const BoxConstraints(minHeight: 44),
                width: fullWidth ? double.infinity : null,
                padding: const EdgeInsets.symmetric(
                  horizontal: 11,
                  vertical: 8,
                ),
                decoration: BoxDecoration(
                  color: qc.surfaceElevated,
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(
                    color: isConnected
                        ? scheme.outlineVariant.withValues(
                            alpha: isDark ? 0.65 : 0.9,
                          )
                        : qc.border,
                    width: 1.0,
                  ),
                ),
                child: Row(
                  mainAxisSize: fullWidth ? MainAxisSize.max : MainAxisSize.min,
                  children: [
                    if (viewModel.isLoading)
                      SizedBox(
                        width: 12,
                        height: 12,
                        child: CircularProgressIndicator(
                          strokeWidth: 1.8,
                          color: scheme.primary,
                        ),
                      )
                    else
                      Container(
                        width: 8,
                        height: 8,
                        decoration: BoxDecoration(
                          shape: BoxShape.circle,
                          color: statusColor,
                        ),
                      ),
                    const SizedBox(width: 8),
                    if (fullWidth)
                      Expanded(child: nameWidget)
                    else
                      Flexible(child: nameWidget),
                    if (isConnected && fmtExt.isNotEmpty) ...[
                      const SizedBox(width: 7),
                      Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 6,
                          vertical: 2,
                        ),
                        decoration: BoxDecoration(
                          color: isNativeFmt
                              ? inkStrong
                              : scheme.surfaceContainerHighest.withValues(
                                  alpha: 0.7,
                                ),
                          borderRadius: BorderRadius.circular(5),
                          border: Border.all(
                            color: isNativeFmt ? inkStrong : qc.border,
                          ),
                        ),
                        child: Text(
                          isNativeFmt ? '⚡ $fmtExt' : 'GGUF',
                          style: TextStyle(
                            fontFamily: 'monospace',
                            fontSize: 12,
                            fontWeight: FontWeight.w800,
                            letterSpacing: 0.2,
                            color: isNativeFmt ? inkOnStrong : qc.mutedText,
                          ),
                        ),
                      ),
                    ],
                    if (showVisionInBar) ...[
                      const SizedBox(width: 5),
                      VisionStatusBadge(status: viewModel.visionStatus),
                    ],
                    const SizedBox(width: 4),
                    Icon(
                      Icons.unfold_more_rounded,
                      size: 16,
                      color: qc.mutedText,
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
      },
    );
  }
}

/// Opens the full Engine & Model Hub modal sheet (`EngineSheet`).
Future<void> showTarkhEngineHubModal(
  BuildContext context, {
  required ChatViewModel viewModel,
  EngineHubTab? initialTab,
  CatalogSpotlightFilter? openCatalogSpotlight,
}) {
  HapticFeedback.selectionClick();
  return showQuantaModalSheet<void>(
    context: context,
    builder: (_) => EngineSheet(
      viewModel: viewModel,
      initialTab: initialTab,
      openCatalogSpotlight: openCatalogSpotlight,
    ),
  );
}

/// Opens the exact same Model Switcher modal bottom sheet across classic Chat
/// and Live Voice:
/// - Shows [QuickModelSwitcherSheet] when installed local models or multiple
///   remote models are available.
/// - Falls back directly to [EngineSheet] (Models & Library) when no local
///   models are installed yet so the user can download and load one in-place.
/// - Chains cleanly into [EngineSheet] inside the same Future if the user taps
///   "Models" or "Abliterated".
Future<void> showTarkhModelSwitcherModal(
  BuildContext context, {
  required ChatViewModel viewModel,
}) async {
  final hasQuickLocal =
      viewModel.settings.useEmbedded &&
      viewModel.installedBaseModels.isNotEmpty;
  final hasQuickRemote =
      !viewModel.settings.useEmbedded && viewModel.remoteModels.length > 1;
  if (!hasQuickLocal && !hasQuickRemote) {
    await showTarkhEngineHubModal(context, viewModel: viewModel);
    return;
  }
  HapticFeedback.selectionClick();
  final followup = await showQuantaModalSheet<_QuickSwitcherFollowup>(
    context: context,
    builder: (sheetCtx) => QuickModelSwitcherSheet(
      viewModel: viewModel,
      onOpenFullHub: () =>
          Navigator.of(sheetCtx).pop(_QuickSwitcherFollowup.openHub),
      onOpenAbliteratedLibrary: () =>
          Navigator.of(sheetCtx).pop(_QuickSwitcherFollowup.openAbliterated),
    ),
  );
  if (!context.mounted) return;
  if (followup == _QuickSwitcherFollowup.openHub) {
    await showTarkhEngineHubModal(context, viewModel: viewModel);
  } else if (followup == _QuickSwitcherFollowup.openAbliterated) {
    await showTarkhEngineHubModal(
      context,
      viewModel: viewModel,
      openCatalogSpotlight: CatalogSpotlightFilter.abliterated,
    );
  }
}

/// Shared Quick Model Switcher bottom sheet modal ("Switch model" / "Changer de modèle").
class QuickModelSwitcherSheet extends StatelessWidget {
  const QuickModelSwitcherSheet({
    super.key,
    required this.viewModel,
    required this.onOpenFullHub,
    required this.onOpenAbliteratedLibrary,
  });

  final ChatViewModel viewModel;
  final VoidCallback onOpenFullHub;
  final VoidCallback onOpenAbliteratedLibrary;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final scheme = Theme.of(context).colorScheme;
    final lang = context.appLanguage;

    return SafeArea(
      top: false,
      child: ListenableBuilder(
        listenable: viewModel,
        builder: (context, _) {
          final isEmbedded = viewModel.settings.useEmbedded;
          final localModels = viewModel.modelsSortedByLastUsed;
          final remoteModels = viewModel.remoteModels;
          final activeLocalId = viewModel.localModel?.id;
          final isConnected =
              viewModel.connectionState == EngineConnectionState.connected;

          return Padding(
            key: const Key('quick_model_switcher_sheet'),
            padding: const EdgeInsets.fromLTRB(16, 4, 16, 16),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                QuantaSheetHeader(
                  title: context.tr('Switch model', 'Changer de modèle'),
                  subtitle: isEmbedded
                      ? context.tr(
                          'Sorted by recently used · Context ${viewModel.activeContextLabel}',
                          'Triés par usage récent · Contexte ${viewModel.activeContextLabel}',
                        )
                      : context.tr(
                          'Remote server models · Context ${viewModel.activeContextLabel}',
                          'Modèles du serveur distant · Contexte ${viewModel.activeContextLabel}',
                        ),
                  closeTooltip: context.tr('Close', 'Fermer'),
                ),
                const SizedBox(height: 10),
                Flexible(
                  child: SingleChildScrollView(
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        if (isEmbedded)
                          for (final model in localModels) ...[
                            _QuickModelRow(
                              key: Key('quick_model_row_${model.id}'),
                              model: model,
                              active:
                                  activeLocalId == model.id &&
                                  (isConnected || viewModel.isLoading),
                              recentlyUsed:
                                  (viewModel.modelLastUsedMs[model.id] ?? 0) >
                                  0,
                              lang: lang,
                              onTap: () {
                                Navigator.pop(context);
                                if (activeLocalId != model.id || !isConnected) {
                                  unawaited(viewModel.loadModel(model));
                                }
                              },
                            ),
                            const SizedBox(height: 8),
                          ]
                        else
                          for (final remote in remoteModels) ...[
                            Material(
                              color: qc.surfaceElevated,
                              shape: RoundedRectangleBorder(
                                borderRadius: BorderRadius.circular(14),
                                side: BorderSide(
                                  color: viewModel.settings.model == remote.id
                                      ? qc.ok
                                      : qc.border,
                                ),
                              ),
                              child: InkWell(
                                borderRadius: BorderRadius.circular(14),
                                onTap: () {
                                  Navigator.pop(context);
                                  viewModel.updateSettings(
                                    viewModel.settings.copyWith(
                                      model: remote.id,
                                    ),
                                  );
                                },
                                child: Padding(
                                  padding: const EdgeInsets.symmetric(
                                    horizontal: 14,
                                    vertical: 12,
                                  ),
                                  child: Row(
                                    children: [
                                      Icon(
                                        Icons.dns_outlined,
                                        size: 18,
                                        color:
                                            viewModel.settings.model ==
                                                remote.id
                                            ? qc.ok
                                            : qc.mutedText,
                                      ),
                                      const SizedBox(width: 10),
                                      Expanded(
                                        child: Text(
                                          remote.id,
                                          maxLines: 1,
                                          overflow: TextOverflow.ellipsis,
                                          style: const TextStyle(
                                            fontWeight: FontWeight.w600,
                                            fontSize: 13.5,
                                          ),
                                        ),
                                      ),
                                      if (viewModel.settings.model == remote.id)
                                        Icon(
                                          Icons.check_rounded,
                                          size: 18,
                                          color: qc.ok,
                                        ),
                                    ],
                                  ),
                                ),
                              ),
                            ),
                            const SizedBox(height: 8),
                          ],
                      ],
                    ),
                  ),
                ),
                const SizedBox(height: 4),
                Row(
                  children: [
                    Expanded(
                      child: FilledButton.tonalIcon(
                        key: const Key('quick_switcher_open_hub_btn'),
                        style: FilledButton.styleFrom(
                          minimumSize: const Size.fromHeight(44),
                          padding: const EdgeInsets.symmetric(horizontal: 12),
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(12),
                          ),
                        ),
                        onPressed: onOpenFullHub,
                        icon: const Icon(Icons.tune_rounded, size: 17),
                        label: Text(
                          context.tr('Models', 'Modèles'),
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: OutlinedButton.icon(
                        key: const Key('quick_switcher_abliterated_btn'),
                        style: OutlinedButton.styleFrom(
                          minimumSize: const Size.fromHeight(44),
                          padding: const EdgeInsets.symmetric(horizontal: 12),
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(12),
                          ),
                        ),
                        onPressed: onOpenAbliteratedLibrary,
                        icon: const Icon(Icons.lock_open_rounded, size: 16),
                        label: const Text(
                          'Abliterated',
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                    ),
                  ],
                ),
                if (isEmbedded && (isConnected || viewModel.isLoading)) ...[
                  const SizedBox(height: 8),
                  OutlinedButton.icon(
                    key: const Key('quick_switcher_unload_btn'),
                    style: OutlinedButton.styleFrom(
                      minimumSize: const Size.fromHeight(42),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(12),
                      ),
                      side: BorderSide(
                        color: scheme.error.withValues(alpha: 0.45),
                      ),
                    ),
                    onPressed: () async {
                      final confirmed = await confirmStopServerDialog(
                        context,
                        viewModel,
                      );
                      if (!confirmed) return;
                      if (context.mounted) Navigator.pop(context);
                      unawaited(viewModel.unloadModel());
                    },
                    icon: Icon(
                      Icons.power_settings_new_rounded,
                      size: 16,
                      color: scheme.error,
                    ),
                    label: Text(
                      context.tr('Unload model', 'Décharger le modèle'),
                      style: TextStyle(color: scheme.error),
                    ),
                  ),
                ],
              ],
            ),
          );
        },
      ),
    );
  }
}

class _QuickModelRow extends StatelessWidget {
  const _QuickModelRow({
    super.key,
    required this.model,
    required this.active,
    required this.recentlyUsed,
    required this.lang,
    required this.onTap,
  });

  final LocalModel model;
  final bool active;
  final bool recentlyUsed;
  final AppLanguage lang;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>()!;
    final scheme = Theme.of(context).colorScheme;
    final tier = model.tier();

    return ModelTierCardShell(
      tier: tier,
      isHighlighted: active,
      highlightColor: qc.ok.withValues(alpha: 0.65),
      borderRadius: 14,
      child: InkWell(
        onTap: onTap,
        child: Container(
          constraints: const BoxConstraints(minHeight: 56),
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
          child: Row(
            children: [
              Container(
                width: 8,
                height: 8,
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  color: active ? qc.ok : qc.border,
                ),
              ),
              const SizedBox(width: 10),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Text(
                      model.displayName,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        fontSize: 13.5,
                        fontWeight: FontWeight.w700,
                        color: scheme.onSurface,
                      ),
                    ),
                    const SizedBox(height: 4),
                    Wrap(
                      spacing: 5,
                      runSpacing: 3,
                      crossAxisAlignment: WrapCrossAlignment.center,
                      children: [
                        ...buildModelTierBadgePills(
                          context,
                          tier: tier,
                          formatExtension: model.formatExtension,
                        ),
                        Text(
                          model.sizeLabel(lang),
                          style: TextStyle(
                            fontFamily: 'monospace',
                            fontSize: 12,
                            color: qc.mutedText,
                          ),
                        ),
                        if (recentlyUsed && !active)
                          Text(
                            context.tr('· Recent', '· Récent'),
                            style: TextStyle(
                              fontSize: 12,
                              fontWeight: FontWeight.w600,
                              color: qc.mutedText,
                            ),
                          ),
                      ],
                    ),
                  ],
                ),
              ),
              const SizedBox(width: 8),
              if (active)
                Icon(Icons.check_circle_rounded, size: 20, color: qc.ok)
              else
                Icon(
                  Icons.play_arrow_rounded,
                  size: 20,
                  color: qc.mutedText,
                ),
            ],
          ),
        ),
      ),
    );
  }
}
