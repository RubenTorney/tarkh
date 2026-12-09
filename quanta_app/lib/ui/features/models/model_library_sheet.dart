import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../data/services/native_engine.dart';
import '../../../domain/models/app_language.dart';
import '../../../domain/models/model_catalog.dart';

/// Swiss-Monochrome RAM-aware library of fast on-device LLM & MoE models.
///
/// Automatically detects the device's physical RAM tier via [memory], filters
/// compatible GGUF models by default ("My RAM"), highlights already-installed
/// models with one-tap load, and links straight to verified GGUF downloads.
class ModelLibrarySheet extends StatefulWidget {
  const ModelLibrarySheet({
    super.key,
    required this.memory,
    required this.installedModels,
    required this.onOpenUrl,
    this.onLoadInstalled,
    this.dropFolder,
    this.busy = false,
    this.embedded = false,
  });

  final EngineMemory? memory;
  final List<LocalModel> installedModels;
  final Future<void> Function(String url) onOpenUrl;
  final Future<void> Function(LocalModel model)? onLoadInstalled;
  final String? dropFolder;
  final bool busy;

  /// When true, renders inline inside a parent scroll view (e.g. EngineSheet's
  /// unified Models -> RAM Library sub-tab) without a nested sheet wrapper.
  final bool embedded;

  @override
  State<ModelLibrarySheet> createState() => _ModelLibrarySheetState();
}

enum _TierFilter { myRam, ram6, ram8, ram12, ram24, all }

class _ModelLibrarySheetState extends State<ModelLibrarySheet> {
  final _searchCtrl = TextEditingController();
  String _query = '';
  _TierFilter _tierFilter = _TierFilter.myRam;
  ModelCapability? _capability;

  @override
  void dispose() {
    _searchCtrl.dispose();
    super.dispose();
  }

  double? get _deviceNominalRamGb {
    final total = widget.memory?.total;
    if (total == null || total <= 0) return null;
    return RamTier.nominalDeviceRamGb(total);
  }

  RamTier? get _deviceTier {
    final total = widget.memory?.total;
    if (total == null || total <= 0) return null;
    return RamTier.fromTotalBytes(total);
  }

  RamTier? get _selectedTier => switch (_tierFilter) {
    _TierFilter.ram6 => RamTier.ram6,
    _TierFilter.ram8 => RamTier.ram8,
    _TierFilter.ram12 => RamTier.ram12,
    _TierFilter.ram24 => RamTier.ram24,
    _ => null,
  };

  double get _effectiveEvalRamGb {
    final t = _selectedTier;
    if (t != null) return t.nominalGb.toDouble();
    return _deviceNominalRamGb ?? 12.0;
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final isDark = theme.brightness == Brightness.dark;
    final accent = isDark ? const Color(0xFF74C69D) : const Color(0xFF2D6A4F);
    final isFr = Localizations.maybeLocaleOf(context)?.languageCode == 'fr' ||
        context.tr('en', 'fr') == 'fr';

    final filtered = ModelCatalog.filter(
      deviceNominalRamGb: _deviceNominalRamGb,
      selectedTier: _selectedTier,
      fitOnlyMyRam: _tierFilter == _TierFilter.myRam,
      capability: _capability,
      query: _query,
      installed: widget.installedModels,
    );

    final deviceTier = _deviceTier;
    final mem = widget.memory;
    final hasMem = mem != null && mem.total > 0;
    final freeGib = hasMem ? (mem.available / 1073741824.0) : null;
    final totalGib = hasMem ? (mem.total / 1073741824.0) : null;

    final hPad = widget.embedded ? 0.0 : 16.0;

    List<Widget> controlsHeader() => [
      if (!widget.embedded)
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 12, 8, 6),
          child: Row(
            children: [
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      context.tr(
                        'On-Device LLM & MoE Library',
                        'Bibliothèque LLM & MoE par RAM',
                      ),
                      style: theme.textTheme.titleMedium?.copyWith(
                        fontWeight: FontWeight.w700,
                        letterSpacing: -0.2,
                      ),
                    ),
                    Text(
                      context.tr(
                        'Fast quantized GGUF models matched to available RAM',
                        'Petits modèles GGUF rapides adaptés à la mémoire libre',
                      ),
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: scheme.onSurfaceVariant,
                      ),
                    ),
                  ],
                ),
              ),
              IconButton(
                tooltip: context.tr('Close', 'Fermer'),
                onPressed: () => Navigator.of(context).pop(),
                icon: const Icon(Icons.close_rounded),
              ),
            ],
          ),
        ),

      // Live device RAM card
      Padding(
        padding: EdgeInsets.fromLTRB(hPad, 2, hPad, 8),
        child: Container(
          padding: const EdgeInsets.all(12),
          decoration: BoxDecoration(
            color: scheme.surfaceContainerHighest.withValues(alpha: 0.35),
            borderRadius: BorderRadius.circular(14),
            border: Border.all(
              color: theme.dividerColor.withValues(alpha: 0.65),
            ),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Row(
                children: [
                  Icon(Icons.memory_rounded, size: 17, color: accent),
                  const SizedBox(width: 7),
                  Expanded(
                    child: Text(
                      hasMem && deviceTier != null
                          ? context.tr(
                              'Detected: ${deviceTier.labelEn} (${freeGib!.toStringAsFixed(1)} / ${totalGib!.toStringAsFixed(1)} GiB free)',
                              'Détecté : ${deviceTier.labelFr} (${freeGib.toStringAsFixed(1)} / ${totalGib.toStringAsFixed(1)} Gio libres)',
                            )
                          : context.tr(
                              'Select your phone RAM tier to preview compatible models',
                              'Choisissez un palier RAM pour voir les modèles compatibles',
                            ),
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.bodySmall?.copyWith(
                        fontWeight: FontWeight.w600,
                        fontFeatures: const [FontFeature.tabularFigures()],
                      ),
                    ),
                  ),
                  if (deviceTier != null) ...[
                    const SizedBox(width: 8),
                    Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 8,
                        vertical: 3,
                      ),
                      decoration: BoxDecoration(
                        color: accent.withValues(alpha: 0.14),
                        borderRadius: BorderRadius.circular(999),
                      ),
                      child: Text(
                        isFr
                            ? '≤ ${deviceTier.safeModelBudgetGb.toStringAsFixed(1)} Go'
                            : '≤ ${deviceTier.safeModelBudgetGb.toStringAsFixed(1)} GB',
                        style: TextStyle(
                          fontFamily: 'monospace',
                          fontSize: 10.5,
                          fontWeight: FontWeight.w700,
                          color: accent,
                        ),
                      ),
                    ),
                  ],
                ],
              ),
              if (hasMem) ...[
                const SizedBox(height: 7),
                ClipRRect(
                  borderRadius: BorderRadius.circular(4),
                  child: LinearProgressIndicator(
                    minHeight: 5,
                    value: ((mem.total - mem.available) / mem.total)
                        .clamp(0.0, 1.0),
                    color: accent,
                    backgroundColor: scheme.outlineVariant.withValues(
                      alpha: 0.35,
                    ),
                  ),
                ),
              ],
            ],
          ),
        ),
      ),

      // RAM Tier chips
      SizedBox(
        height: 36,
        child: ListView(
          scrollDirection: Axis.horizontal,
          padding: EdgeInsets.symmetric(horizontal: hPad),
          children: [
            _tierChip(
              context,
              _TierFilter.myRam,
              deviceTier != null
                  ? context.tr(
                      'My RAM (${deviceTier.shortLabelEn})',
                      'Ma RAM (${deviceTier.shortLabelFr})',
                    )
                  : context.tr('Fits my RAM', 'Pour ma RAM'),
              accent,
            ),
            _tierChip(
              context,
              _TierFilter.ram6,
              context.tr('6 GB', '6 Go'),
              accent,
            ),
            _tierChip(
              context,
              _TierFilter.ram8,
              context.tr('8 GB', '8 Go'),
              accent,
            ),
            _tierChip(
              context,
              _TierFilter.ram12,
              context.tr('12 GB', '12 Go'),
              accent,
            ),
            _tierChip(
              context,
              _TierFilter.ram24,
              context.tr('16–24 GB', '16–24 Go'),
              accent,
            ),
            _tierChip(
              context,
              _TierFilter.all,
              context.tr(
                'All (${ModelCatalog.all.length})',
                'Tous (${ModelCatalog.all.length})',
              ),
              accent,
            ),
          ],
        ),
      ),
      const SizedBox(height: 6),

      // Capability filter chips
      SizedBox(
        height: 34,
        child: ListView(
          scrollDirection: Axis.horizontal,
          padding: EdgeInsets.symmetric(horizontal: hPad),
          children: [
            _capChip(context, null, context.tr('All uses', 'Tous usages')),
            for (final cap in const [
              ModelCapability.moe,
              if (bool.fromEnvironment('TARKH_BROWSER_USE', defaultValue: false))
                ModelCapability.browserUse,
              ModelCapability.multimodal,
              ModelCapability.french,
              ModelCapability.fast,
              ModelCapability.coding,
            ])
              _capChip(context, cap, isFr ? cap.labelFr : cap.labelEn),
          ],
        ),
      ),

      // Search bar
      Padding(
        padding: EdgeInsets.fromLTRB(hPad, 8, hPad, 6),
        child: TextField(
          key: const Key('model_library_search'),
          controller: _searchCtrl,
          decoration: InputDecoration(
            isDense: true,
            prefixIcon: const Icon(Icons.search_rounded, size: 18),
            suffixIcon: _query.isNotEmpty
                ? IconButton(
                    icon: const Icon(Icons.clear_rounded, size: 17),
                    onPressed: () {
                      _searchCtrl.clear();
                      setState(() => _query = '');
                    },
                  )
                : null,
            hintText: context.tr(
              'Search Qwen4, Nanbeige4.3, MiniCPM5, Gemma 4, Granite…',
              'Chercher Qwen4, Nanbeige4.3, MiniCPM5, Gemma 4, Granite…',
            ),
            border: OutlineInputBorder(
              borderRadius: BorderRadius.circular(12),
            ),
          ),
          onChanged: (v) => setState(() => _query = v),
        ),
      ),

      // Count bar
      Padding(
        padding: EdgeInsets.fromLTRB(hPad + 2, 0, hPad + 2, 4),
        child: Row(
          children: [
            Text(
              context.tr(
                '${filtered.length} model${filtered.length == 1 ? '' : 's'}',
                '${filtered.length} modèle${filtered.length > 1 ? 's' : ''}',
              ),
              style: theme.textTheme.labelSmall?.copyWith(
                color: scheme.onSurfaceVariant,
                fontFeatures: const [FontFeature.tabularFigures()],
              ),
            ),
            if (_tierFilter != _TierFilter.all) ...[
              const SizedBox(width: 8),
              Expanded(
                child: Text(
                  context.tr(
                    'Keep ~2.5–3 GB free for OS',
                    'Garder ~2,5–3 Go libres pour l’OS',
                  ),
                  textAlign: TextAlign.end,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: scheme.onSurfaceVariant,
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    ];

    Widget emptyView() => Center(
      child: Padding(
        padding: const EdgeInsets.all(24),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(
              Icons.filter_list_off_rounded,
              size: 32,
              color: scheme.onSurfaceVariant,
            ),
            const SizedBox(height: 8),
            Text(
              context.tr(
                'No models match these filters.',
                'Aucun modèle ne correspond à ces filtres.',
              ),
              textAlign: TextAlign.center,
            ),
            const SizedBox(height: 8),
            TextButton(
              onPressed: () => setState(() {
                _capability = null;
                _query = '';
                _searchCtrl.clear();
                _tierFilter = _TierFilter.all;
              }),
              child: Text(context.tr('Reset filters', 'Réinitialiser')),
            ),
          ],
        ),
      ),
    );

    if (widget.embedded) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          ...controlsHeader(),
          const SizedBox(height: 4),
          if (filtered.isEmpty)
            emptyView()
          else ...[
            for (final item in filtered) ...[
              _modelCard(context, item, isFr, accent),
              const SizedBox(height: 8),
            ],
            if (widget.dropFolder != null && widget.dropFolder!.isNotEmpty)
              _dropHintCard(context),
          ],
        ],
      );
    }

    return SafeArea(
      child: DraggableScrollableSheet(
        expand: false,
        initialChildSize: 0.9,
        minChildSize: 0.55,
        maxChildSize: 0.96,
        builder: (context, scrollController) => Column(
          children: [
            ...controlsHeader(),
            Expanded(
              child: filtered.isEmpty
                  ? emptyView()
                  : ListView.separated(
                      controller: scrollController,
                      padding: const EdgeInsets.fromLTRB(16, 4, 16, 20),
                      itemCount: filtered.length +
                          (widget.dropFolder != null &&
                                  widget.dropFolder!.isNotEmpty
                              ? 1
                              : 0),
                      separatorBuilder: (_, _) => const SizedBox(height: 8),
                      itemBuilder: (context, index) {
                        if (index == filtered.length) {
                          return _dropHintCard(context);
                        }
                        final item = filtered[index];
                        return _modelCard(context, item, isFr, accent);
                      },
                    ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _tierChip(
    BuildContext context,
    _TierFilter filter,
    String label,
    Color accent,
  ) {
    final selected = _tierFilter == filter;
    final cs = Theme.of(context).colorScheme;
    return Padding(
      padding: const EdgeInsets.only(right: 6),
      child: ChoiceChip(
        key: Key('tier_chip_${filter.name}'),
        label: Text(
          label,
          style: TextStyle(
            fontSize: 12,
            fontWeight: selected ? FontWeight.w600 : FontWeight.w500,
            color: selected ? accent : cs.onSurface,
          ),
        ),
        selected: selected,
        checkmarkColor: accent,
        visualDensity: VisualDensity.compact,
        selectedColor: accent.withValues(alpha: 0.14),
        side: BorderSide(
          color: selected
              ? accent
              : Theme.of(context).dividerColor.withValues(alpha: 0.7),
        ),
        onSelected: (_) => setState(() => _tierFilter = filter),
      ),
    );
  }

  Widget _capChip(
    BuildContext context,
    ModelCapability? cap,
    String label,
  ) {
    final selected = _capability == cap;
    return Padding(
      padding: const EdgeInsets.only(right: 6),
      child: FilterChip(
        key: Key('cap_chip_${cap?.name ?? 'all'}'),
        label: Text(label, style: const TextStyle(fontSize: 11.5)),
        selected: selected,
        showCheckmark: false,
        visualDensity: VisualDensity.compact,
        onSelected: (_) => setState(() {
          _capability = selected && cap != null ? null : cap;
        }),
      ),
    );
  }

  Widget _modelCard(
    BuildContext context,
    CatalogModel item,
    bool isFr,
    Color accent,
  ) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final fit = item.fitForNominalRam(_effectiveEvalRamGb);
    final installed = item.matchInstalled(widget.installedModels);
    final archLabel = isFr
        ? item.architecture.labelFr
        : item.architecture.labelEn;

    final (fitLabel, fitBg, fitFg) = switch (fit) {
      ModelFit.recommended => (
        context.tr('Best match', 'Idéal'),
        accent.withValues(alpha: 0.15),
        accent,
      ),
      ModelFit.comfortable => (
        context.tr('Fast · Light', 'Fluide'),
        scheme.secondaryContainer.withValues(alpha: 0.7),
        scheme.onSecondaryContainer,
      ),
      ModelFit.tight => (
        context.tr('Tight RAM', 'Limite'),
        const Color(0xFFB45309).withValues(alpha: 0.14),
        theme.brightness == Brightness.dark
            ? const Color(0xFFFBBF24)
            : const Color(0xFF92400E),
      ),
      ModelFit.tooLarge => (
        context.tr('Needs ${item.minRamGb} GB+', 'Min. ${item.minRamGb} Go'),
        scheme.errorContainer.withValues(alpha: 0.65),
        scheme.onErrorContainer,
      ),
    };

    return Container(
      key: Key('catalog_card_${item.id}'),
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: scheme.surface,
        borderRadius: BorderRadius.circular(14),
        border: Border.all(
          color: installed != null || fit == ModelFit.recommended
              ? accent.withValues(alpha: 0.45)
              : theme.dividerColor.withValues(alpha: 0.65),
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          // Title + Fit pill
          Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      item.name,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.titleSmall?.copyWith(
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                    const SizedBox(height: 2),
                    Text(
                      '${item.provider} · $archLabel · ${item.paramsLabel}',
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.labelSmall?.copyWith(
                        color: scheme.onSurfaceVariant,
                        fontFamily: 'monospace',
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(width: 8),
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                decoration: BoxDecoration(
                  color: fitBg,
                  borderRadius: BorderRadius.circular(999),
                ),
                child: Text(
                  fitLabel,
                  style: TextStyle(
                    fontSize: 10.5,
                    fontWeight: FontWeight.w700,
                    color: fitFg,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 6),

          // Monospace size/RAM + optional benchmark badge
          Wrap(
            spacing: 6,
            runSpacing: 4,
            children: [
              _specPill(
                context,
                '${item.quantLabel} · ${item.sizeLabel(isFr)}',
              ),
              _specPill(
                context,
                isFr ? 'RAM min. ${item.minRamGb} Go' : 'Min ${item.minRamGb} GB RAM',
              ),
              if (item.architecture == ModelArchitecture.moe)
                _specPill(context, 'MoE'),
              if (item.benchmarkBadgeEn != null)
                Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 7,
                    vertical: 2,
                  ),
                  decoration: BoxDecoration(
                    color: accent.withValues(alpha: 0.12),
                    borderRadius: BorderRadius.circular(6),
                  ),
                  child: Text(
                    isFr
                        ? (item.benchmarkBadgeFr ?? item.benchmarkBadgeEn!)
                        : item.benchmarkBadgeEn!,
                    style: TextStyle(
                      fontSize: 10.5,
                      fontWeight: FontWeight.w700,
                      color: accent,
                    ),
                  ),
                ),
            ],
          ),
          const SizedBox(height: 7),

          // Summary
          Text(
            isFr ? item.summaryFr : item.summaryEn,
            style: theme.textTheme.bodySmall?.copyWith(
              color: scheme.onSurface.withValues(alpha: 0.88),
              height: 1.32,
            ),
          ),
          const SizedBox(height: 9),

          // Actions row (Wrap guarantees zero horizontal overflow at 360px)
          Wrap(
            spacing: 8,
            runSpacing: 6,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              if (installed != null) ...[
                FilledButton.icon(
                  key: Key('catalog_load_${item.id}'),
                  style: FilledButton.styleFrom(
                    visualDensity: VisualDensity.compact,
                  ),
                  onPressed: widget.busy || widget.onLoadInstalled == null
                      ? null
                      : () async {
                          Navigator.of(context).pop();
                          await widget.onLoadInstalled!(installed);
                        },
                  icon: const Icon(Icons.play_arrow_rounded, size: 17),
                  label: Text(context.tr('Load installed', 'Charger')),
                ),
                Text(
                  installed.name,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontFamily: 'monospace',
                    fontSize: 10.5,
                    color: accent,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ] else ...[
                FilledButton.tonalIcon(
                  key: Key('catalog_download_${item.id}'),
                  style: FilledButton.styleFrom(
                    visualDensity: VisualDensity.compact,
                  ),
                  onPressed: () => widget.onOpenUrl(item.downloadUrl),
                  icon: const Icon(Icons.download_rounded, size: 17),
                  label: Text(
                    context.tr('Get GGUF (HF)', 'Télécharger GGUF'),
                  ),
                ),
                IconButton(
                  tooltip: context.tr('Copy link', 'Copier le lien'),
                  visualDensity: VisualDensity.compact,
                  icon: const Icon(Icons.link_rounded, size: 18),
                  onPressed: () {
                    Clipboard.setData(ClipboardData(text: item.downloadUrl));
                    ScaffoldMessenger.of(context).showSnackBar(
                      SnackBar(
                        content: Text(
                          context.tr(
                            'Hugging Face link copied',
                            'Lien Hugging Face copié',
                          ),
                        ),
                        duration: const Duration(seconds: 2),
                      ),
                    );
                  },
                ),
              ],
            ],
          ),
        ],
      ),
    );
  }

  Widget _specPill(BuildContext context, String text) {
    final scheme = Theme.of(context).colorScheme;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
      decoration: BoxDecoration(
        color: scheme.surfaceContainerHighest.withValues(alpha: 0.6),
        borderRadius: BorderRadius.circular(6),
      ),
      child: Text(
        text,
        style: TextStyle(
          fontFamily: 'monospace',
          fontSize: 10.5,
          fontWeight: FontWeight.w600,
          color: scheme.onSurfaceVariant,
        ),
      ),
    );
  }

  Widget _dropHintCard(BuildContext context) {
    final folder = widget.dropFolder!;
    final theme = Theme.of(context);
    return Container(
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.35),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: theme.dividerColor.withValues(alpha: 0.5)),
      ),
      child: Row(
        children: [
          const Icon(Icons.info_outline_rounded, size: 17),
          const SizedBox(width: 8),
          Expanded(
            child: Text(
              context.tr(
                'Save downloaded .gguf files into ${folder.replaceFirst('/storage/emulated/0', '')} then tap Rescan.',
                'Placez les .gguf téléchargés dans ${folder.replaceFirst('/storage/emulated/0', '')} puis touchez Rescanner.',
              ),
              style: theme.textTheme.bodySmall,
            ),
          ),
        ],
      ),
    );
  }
}
