import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../domain/models/app_language.dart';
import '../../../domain/models/download_source.dart';
import '../../core/quanta_motion.dart';

/// Opens a Swiss-monochrome picker sheet for Tarkh's download source preference
/// (`Auto`, `ModelScope`, `hf-mirror.com`, `HuggingFace official`).
Future<void> showDownloadSourcePickerSheet(
  BuildContext context, {
  required DownloadSource current,
  required ValueChanged<DownloadSource> onSelected,
}) {
  return showQuantaModalSheet<void>(
    context: context,
    builder: (_) => _DownloadSourcePickerSheet(
      current: current,
      onSelected: onSelected,
    ),
  );
}

class _DownloadSourcePickerSheet extends StatelessWidget {
  const _DownloadSourcePickerSheet({
    required this.current,
    required this.onSelected,
  });

  final DownloadSource current;
  final ValueChanged<DownloadSource> onSelected;

  IconData _iconFor(DownloadSource source) => switch (source) {
    DownloadSource.auto => Icons.auto_awesome_rounded,
    DownloadSource.modelscope => Icons.hub_outlined,
    DownloadSource.hfMirror => Icons.speed_rounded,
    DownloadSource.huggingface => Icons.public_rounded,
  };

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final lang = context.appLanguage;

    return SafeArea(
      top: false,
      child: SingleChildScrollView(
        padding: const EdgeInsets.fromLTRB(18, 2, 18, 20),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              children: [
                const Icon(Icons.cloud_download_outlined, size: 20),
                const SizedBox(width: 10),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        context.tr(
                          'Download source',
                          'Source de téléchargement',
                        ),
                        style: theme.textTheme.titleMedium?.copyWith(
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                      Text(
                        current.label(lang),
                        style: theme.textTheme.bodySmall?.copyWith(
                          color: scheme.onSurfaceVariant,
                        ),
                      ),
                    ],
                  ),
                ),
                IconButton(
                  icon: const Icon(Icons.close_rounded, size: 20),
                  tooltip: context.tr('Close', 'Fermer'),
                  onPressed: () => Navigator.of(context).pop(),
                ),
              ],
            ),
            const SizedBox(height: 8),
            Text(
              context.tr(
                'Applies to models, vision, voice packs, and catalog updates with automatic failover.',
                'S’applique aux modèles, à la vision, aux packs vocaux et au catalogue avec bascule automatique.',
              ),
              style: theme.textTheme.bodySmall?.copyWith(
                color: scheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: 12),
            for (final source in DownloadSource.values) ...[
              Padding(
                padding: const EdgeInsets.only(bottom: 8),
                child: Material(
                  color: source == current
                      ? scheme.primary.withValues(alpha: 0.09)
                      : Colors.transparent,
                  borderRadius: BorderRadius.circular(12),
                  child: InkWell(
                    key: Key('download_source_option_${source.code}'),
                    borderRadius: BorderRadius.circular(12),
                    onTap: () {
                      HapticFeedback.selectionClick();
                      onSelected(source);
                      Navigator.of(context).pop();
                    },
                    child: Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 14,
                        vertical: 12,
                      ),
                      decoration: BoxDecoration(
                        borderRadius: BorderRadius.circular(12),
                        border: Border.all(
                          color: source == current
                              ? scheme.primary.withValues(alpha: 0.45)
                              : scheme.outlineVariant.withValues(alpha: 0.45),
                        ),
                      ),
                      child: Row(
                        children: [
                          Container(
                            width: 34,
                            height: 34,
                            alignment: Alignment.center,
                            decoration: BoxDecoration(
                              color: source == current
                                  ? scheme.primary
                                  : scheme.surfaceContainerHighest,
                              borderRadius: BorderRadius.circular(9),
                            ),
                            child: Icon(
                              _iconFor(source),
                              size: 18,
                              color: source == current
                                  ? scheme.onPrimary
                                  : scheme.onSurface,
                            ),
                          ),
                          const SizedBox(width: 12),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Text(
                                  source.label(lang),
                                  style: theme.textTheme.bodyMedium?.copyWith(
                                    fontWeight: source == current
                                        ? FontWeight.w700
                                        : FontWeight.w600,
                                  ),
                                ),
                                const SizedBox(height: 2),
                                Text(
                                  source.description(lang),
                                  style: theme.textTheme.bodySmall?.copyWith(
                                    color: scheme.onSurfaceVariant,
                                    height: 1.3,
                                  ),
                                ),
                              ],
                            ),
                          ),
                          if (source == current) ...[
                            const SizedBox(width: 8),
                            Icon(
                              Icons.check_circle_rounded,
                              size: 20,
                              color: scheme.primary,
                            ),
                          ],
                        ],
                      ),
                    ),
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
