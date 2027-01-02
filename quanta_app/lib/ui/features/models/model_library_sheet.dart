import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../data/services/dynamic_catalog_service.dart';
import '../../../data/services/native_engine.dart';
import '../../../data/services/prefs_store.dart';
import '../../../domain/models/app_language.dart';
import '../../../domain/models/download_source.dart';
import '../../../domain/models/model_catalog.dart';
import '../../core/quanta_motion.dart';
import '../../core/quanta_theme.dart';
import '../../widgets/tarkh_toast.dart';
import '../settings/download_source_picker_sheet.dart';

/// Crisp Swiss-monochrome card container with clean 1px hairline border
/// and subtle elevation (no heavy vertical accent stripe).
class ModelTierCardShell extends StatelessWidget {
  const ModelTierCardShell({
    super.key,
    required this.tier,
    required this.child,
    this.isHighlighted = false,
    this.highlightColor,
    this.borderRadius = 16,
  });

  final ModelTier tier;
  final Widget child;
  final bool isHighlighted;
  final Color? highlightColor;
  final double borderRadius;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final qc = theme.extension<QuantaColors>();
    final isDark = theme.brightness == Brightness.dark;
    final borderColor = isHighlighted && highlightColor != null
        ? highlightColor!
        : (isDark
              ? const Color(0xFF252A34)
              : const Color(0xFFE5E8EE));
    final cardBg = tier == ModelTier.tarkhNative
        ? (qc?.cardSurface ?? scheme.surface)
        : scheme.surface;

    return Container(
      decoration: BoxDecoration(
        color: cardBg,
        borderRadius: BorderRadius.circular(borderRadius),
        border: Border.all(
          color: borderColor,
          width: isHighlighted && highlightColor != null ? 1.25 : 1.0,
        ),
        boxShadow: isDark
            ? null
            : [
                BoxShadow(
                  color: Colors.black.withValues(alpha: 0.03),
                  blurRadius: 10,
                  offset: const Offset(0, 2),
                ),
              ],
      ),
      child: ClipRRect(
        borderRadius: BorderRadius.circular(borderRadius),
        child: child,
      ),
    );
  }
}

/// Crisp Swiss-monochrome section header for ★ Favorites & the 3 model tiers.
class ModelTierSectionHeader extends StatelessWidget {
  const ModelTierSectionHeader({
    super.key,
    required this.title,
    required this.count,
    this.tier,
    this.isFavorites = false,
  });

  final String title;
  final int count;
  final ModelTier? tier;
  final bool isFavorites;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final inkStrong = scheme.primary;
    final isStrong = isFavorites || tier == ModelTier.tarkhNative;
    final isMedium = tier == ModelTier.tarkhSauce;
    final textColor = isStrong || isMedium
        ? scheme.onSurface
        : scheme.onSurfaceVariant;
    final lineColor = isFavorites
        ? inkStrong.withValues(alpha: 0.55)
        : (tier == ModelTier.tarkhNative
              ? inkStrong.withValues(alpha: 0.36)
              : (isMedium
                    ? inkStrong.withValues(alpha: 0.18)
                    : theme.dividerColor.withValues(alpha: 0.65)));

    return Container(
      padding: const EdgeInsets.only(top: 2, bottom: 3),
      decoration: BoxDecoration(
        border: Border(bottom: BorderSide(color: lineColor, width: 1)),
      ),
      child: Row(
        children: [
          Expanded(
            child: Text(
              title,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                fontFamily: 'monospace',
                fontSize: 12,
                fontWeight: isStrong ? FontWeight.w800 : FontWeight.w700,
                letterSpacing: 0.5,
                color: textColor,
              ),
            ),
          ),
          const SizedBox(width: 6),
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 1),
            decoration: BoxDecoration(
              color: scheme.surfaceContainerHighest.withValues(alpha: 0.55),
              borderRadius: BorderRadius.circular(999),
              border: Border.all(
                color: isStrong
                    ? inkStrong.withValues(alpha: 0.35)
                    : theme.dividerColor.withValues(alpha: 0.7),
              ),
            ),
            child: Text(
              '$count',
              style: TextStyle(
                fontFamily: 'monospace',
                fontSize: 12,
                fontWeight: FontWeight.w700,
                color: isStrong ? scheme.onSurface : scheme.onSurfaceVariant,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

/// Swiss-monochrome tier + format + drafter pills for inline use inside Wrap strips.
List<Widget> buildModelTierBadgePills(
  BuildContext context, {
  required ModelTier tier,
  required String formatExtension,
  String? drafterLabel,
}) {
  final theme = Theme.of(context);
  final scheme = theme.colorScheme;
  final lang = context.appLanguage;
  final inkStrong = scheme.primary;
  final inkOnStrong = scheme.onPrimary;

  Widget pill(
    String label, {
    required Color bg,
    required Color fg,
    required Color border,
    FontWeight weight = FontWeight.w600,
  }) => Container(
    padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
    decoration: BoxDecoration(
      color: bg,
      borderRadius: BorderRadius.circular(999),
      border: Border.all(color: border),
    ),
    child: Text(
      label,
      style: TextStyle(
        fontSize: 11,
        fontWeight: weight,
        letterSpacing: 0.1,
        color: fg,
      ),
    ),
  );

  return [
    switch (tier) {
      ModelTier.tarkhNative => Container(
        padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
        decoration: BoxDecoration(
          color: inkStrong,
          borderRadius: BorderRadius.circular(999),
          border: Border.all(color: inkStrong),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(
              '⚡ ',
              style: TextStyle(
                fontSize: 10.5,
                fontWeight: FontWeight.w700,
                color: inkOnStrong,
              ),
            ),
            Text(
              '.TARKH',
              style: TextStyle(
                fontSize: 10.5,
                fontWeight: FontWeight.w700,
                letterSpacing: 0.2,
                color: inkOnStrong,
              ),
            ),
          ],
        ),
      ),
      ModelTier.tarkhSauce => pill(
        tier.pillLabel(lang),
        bg: scheme.surfaceContainerHighest,
        fg: scheme.onSurface,
        border: inkStrong.withValues(alpha: 0.18),
      ),
      ModelTier.ggufStandard => pill(
        'GGUF',
        bg: Colors.transparent,
        fg: scheme.onSurfaceVariant,
        border: theme.dividerColor.withValues(alpha: 0.8),
      ),
    },
    if (drafterLabel != null && drafterLabel.isNotEmpty)
      pill(
        drafterLabel,
        bg: scheme.surfaceContainerHighest.withValues(alpha: 0.45),
        fg: scheme.onSurfaceVariant,
        border: theme.dividerColor.withValues(alpha: 0.6),
      ),
  ];
}

/// Swiss-monochrome tier + format + drafter badge strip for model cards.
class ModelTierBadgesWrap extends StatelessWidget {
  const ModelTierBadgesWrap({
    super.key,
    required this.tier,
    required this.formatExtension,
    this.drafterLabel,
  });

  final ModelTier tier;
  final String formatExtension;
  final String? drafterLabel;

  @override
  Widget build(BuildContext context) {
    return Wrap(
      spacing: 4,
      runSpacing: 3,
      children: buildModelTierBadgePills(
        context,
        tier: tier,
        formatExtension: formatExtension,
        drafterLabel: drafterLabel,
      ),
    );
  }
}

/// Crisp monochrome ☆ / ★ favorite toggle button that never propagates taps.
class ModelStarButton extends StatelessWidget {
  const ModelStarButton({
    super.key,
    required this.starred,
    required this.onToggle,
  });

  final bool starred;
  final VoidCallback onToggle;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final inkStrong = scheme.primary;
    final inkOnStrong = scheme.onPrimary;
    final label = starred
        ? context.tr('Remove from favorites', 'Retirer des favoris')
        : context.tr('Add to favorites', 'Ajouter aux favoris');

    return Semantics(
      button: true,
      toggled: starred,
      label: label,
      excludeSemantics: true,
      child: Tooltip(
        message: label,
        child: Material(
          color: starred ? inkStrong : Colors.transparent,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(7),
            side: BorderSide(
              color: starred
                  ? inkStrong
                  : theme.dividerColor.withValues(alpha: 0.85),
            ),
          ),
          child: InkWell(
            borderRadius: BorderRadius.circular(7),
            onTap: () {
              HapticFeedback.selectionClick();
              onToggle();
            },
            child: SizedBox(
              width: 28,
              height: 28,
              child: Icon(
                starred ? Icons.star_rounded : Icons.star_border_rounded,
                size: 16,
                color: starred ? inkOnStrong : scheme.onSurfaceVariant,
              ),
            ),
          ),
        ),
      ),
    );
  }
}

/// Quick Swiss-monochrome filter pill bar: All | ★ | ⚡ Tarkh | GGUF.
class ModelTierFilterStrip extends StatelessWidget {
  const ModelTierFilterStrip({
    super.key,
    required this.selected,
    required this.onChanged,
    required this.keyPrefix,
    this.favoriteCount = 0,
    this.horizontalPadding = 0,
  });

  final ModelTierFilter selected;
  final ValueChanged<ModelTierFilter> onChanged;
  final String keyPrefix;
  final int favoriteCount;
  final double horizontalPadding;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final inkStrong = scheme.primary;
    final inkOnStrong = scheme.onPrimary;

    Widget chip(ModelTierFilter filter, String label) {
      final isSelected = selected == filter;
      return Padding(
        padding: const EdgeInsetsDirectional.only(end: 5),
        child: Semantics(
          button: true,
          selected: isSelected,
          toggled: isSelected,
          label: label,
          child: Material(
            key: Key('${keyPrefix}_${filter.name}'),
            color: isSelected ? inkStrong : Colors.transparent,
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(999),
              side: BorderSide(
                color: isSelected
                    ? inkStrong
                    : theme.dividerColor.withValues(alpha: 0.78),
              ),
            ),
            child: InkWell(
              borderRadius: BorderRadius.circular(999),
              onTap: () => onChanged(
                isSelected && filter != ModelTierFilter.all
                    ? ModelTierFilter.all
                    : filter,
              ),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                child: Center(
                  child: Text(
                    label,
                    style: TextStyle(
                      fontSize: 12,
                      height: 1.1,
                      fontWeight: isSelected ? FontWeight.w700 : FontWeight.w600,
                      color: isSelected ? inkOnStrong : scheme.onSurface,
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
      );
    }

    final favLabel = favoriteCount > 0 ? '★ $favoriteCount' : '★';
    return SizedBox(
      height: 32,
      child: ListView(
        scrollDirection: Axis.horizontal,
        padding: EdgeInsets.symmetric(horizontal: horizontalPadding),
        children: [
          chip(ModelTierFilter.all, context.tr('All', 'Tous')),
          chip(ModelTierFilter.favorites, favLabel),
          chip(ModelTierFilter.tarkh, '⚡ Tarkh'),
          chip(ModelTierFilter.gguf, 'GGUF'),
        ],
      ),
    );
  }
}

/// Swiss-Monochrome RAM-aware library of fast on-device LLM & MoE bundles.
///
/// Automatically detects the device's physical RAM tier via [memory], highlights
/// the best model for this phone, surfaces bundled drafter/vision/prefetch
/// companions explicitly, and supports 1-tap sequential bundle downloads.
class ModelLibrarySheet extends StatefulWidget {
  const ModelLibrarySheet({
    super.key,
    required this.memory,
    required this.installedModels,
    required this.onOpenUrl,
    this.storageStats,
    this.onLoadInstalled,
    this.onDownloadBundle,
    this.bundleDownloadProgress,
    this.onCancelBundleDownload,
    this.downloadSource = DownloadSource.auto,
    this.onDownloadSourceChanged,
    this.favoriteModelIds,
    this.onToggleFavorite,
    this.dropFolder,
    this.busy = false,
    this.embedded = false,
    this.initialSpotlight,
  });

  final EngineMemory? memory;
  final StorageStats? storageStats;
  final List<LocalModel> installedModels;
  final Future<void> Function(String url) onOpenUrl;
  final Future<void> Function(LocalModel model)? onLoadInstalled;
  final Future<void> Function(CatalogModel model)? onDownloadBundle;
  final BundleDownloadProgress? bundleDownloadProgress;
  final VoidCallback? onCancelBundleDownload;
  final DownloadSource downloadSource;
  final ValueChanged<DownloadSource>? onDownloadSourceChanged;
  final Set<String>? favoriteModelIds;
  final Future<void> Function(String key, {String? linkedKey})?
  onToggleFavorite;
  final String? dropFolder;
  final bool busy;

  /// When true, renders inline inside a parent scroll view (e.g. EngineSheet's
  /// unified Models -> RAM Library sub-tab) without a nested sheet wrapper.
  final bool embedded;
  final CatalogSpotlightFilter? initialSpotlight;

  @override
  State<ModelLibrarySheet> createState() => _ModelLibrarySheetState();
}

enum _TierFilter { myRam, ram6, ram8, ram12, ram24, all }

class _ModelLibrarySheetState extends State<ModelLibrarySheet> {
  final _searchCtrl = TextEditingController();
  final _prefsStore = PrefsStore();
  String _query = '';
  _TierFilter _tierFilter = _TierFilter.myRam;
  ModelTierFilter _engineTierFilter = ModelTierFilter.all;
  late CatalogSpotlightFilter _spotlight =
      widget.initialSpotlight ?? CatalogSpotlightFilter.all;
  ModelCapability? _capability;
  Set<String> _localFavorites = const {};
  final Set<String> _expandedBundleIds = <String>{};
  bool _refreshingCatalog = false;

  @override
  void initState() {
    super.initState();
    if (widget.favoriteModelIds == null) {
      _prefsStore.loadFavoriteModels().then((loaded) {
        if (!mounted || loaded.isEmpty) return;
        setState(() => _localFavorites = loaded);
      });
    }
    _refreshCatalogSilently();
  }

  Future<void> _refreshCatalogSilently({bool force = false}) async {
    if (_refreshingCatalog) return;
    if (force && mounted) {
      setState(() => _refreshingCatalog = true);
    }
    try {
      final lang = mounted ? context.appLanguage : AppLanguage.en;
      final res = await DynamicCatalogService.instance.fetchCatalog(
        forceRefresh: force,
        downloadSource: widget.downloadSource,
        preferChinaMirrors: DownloadSourceResolver.prefersChinaMirrors(
          language: lang,
        ),
      );
      if (!mounted) return;
      if (force) {
        final msg = res.source == DynamicCatalogSource.networkPrimary ||
                res.source == DynamicCatalogSource.networkMirror
            ? context.tr(
                'Catalog updated (${res.models.length} verified models)',
                'Catalogue mis à jour (${res.models.length} modèles vérifiés)',
              )
            : res.source == DynamicCatalogSource.cache
            ? context.tr(
                'Catalog up to date (verified cache)',
                'Catalogue à jour (cache vérifié)',
              )
            : context.tr(
                'Offline mode · using built-in catalog',
                'Hors-ligne · catalogue intégré utilisé',
              );
        showTarkhToast(context, msg);
      }
      setState(() {});
    } catch (_) {
      // Offline / unreachable: built-in catalog remains active without blocking UI.
    } finally {
      if (force && mounted) {
        setState(() => _refreshingCatalog = false);
      }
    }
  }

  @override
  void dispose() {
    _searchCtrl.dispose();
    super.dispose();
  }

  Set<String> get _favorites => widget.favoriteModelIds ?? _localFavorites;

  bool _isFavoriteCatalog(CatalogModel item, LocalModel? installed) =>
      _favorites.contains(item.id) ||
      (installed != null && _favorites.contains(installed.id));

  void _toggleFavoriteCatalog(CatalogModel item, LocalModel? installed) {
    final cb = widget.onToggleFavorite;
    if (cb != null) {
      cb(item.id, linkedKey: installed?.id);
      return;
    }
    final next = Set<String>.from(_localFavorites);
    final currently = _isFavoriteCatalog(item, installed);
    if (currently) {
      next.remove(item.id);
      if (installed != null) next.remove(installed.id);
    } else {
      next.add(item.id);
    }
    setState(() => _localFavorites = Set.unmodifiable(next));
    _prefsStore.saveFavoriteModels(_localFavorites);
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
    final qc = theme.extension<QuantaColors>();
    final accent = qc?.okBright ?? scheme.primary;
    final lang = context.appLanguage;

    final favorites = _favorites;
    final filtered = ModelCatalog.filter(
      deviceNominalRamGb: _deviceNominalRamGb,
      selectedTier: _selectedTier,
      fitOnlyMyRam: _tierFilter == _TierFilter.myRam,
      capability: _capability,
      spotlight: _spotlight,
      tierFilter: _engineTierFilter,
      favoriteIds: favorites,
      query: _query,
      installed: widget.installedModels,
    );

    final favCatalogCount = ModelCatalog.all
        .where((m) => _isFavoriteCatalog(m, m.matchInstalled(widget.installedModels)))
        .length;

    final bestModel = ModelCatalog.bestForRam(_effectiveEvalRamGb);
    final deviceTier = _deviceTier;
    final mem = widget.memory;
    final hasMem = mem != null && mem.total > 0;
    final freeGib = hasMem ? (mem.available / 1073741824.0) : null;
    final dlProgress = widget.bundleDownloadProgress;

    final hPad = widget.embedded ? 0.0 : 16.0;

    List<Widget> controlsHeader() => [
      if (!widget.embedded)
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 8, 8, 4),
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
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.titleMedium?.copyWith(
                        fontWeight: FontWeight.w700,
                        letterSpacing: -0.2,
                      ),
                    ),
                    Text(
                      context.tr(
                        'Fast quantized GGUF bundles matched to available RAM',
                        'Packs GGUF rapides adaptés à la mémoire libre',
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

      // Slim 1-line device RAM + storage telemetry strip (replaces tall dual-bar box)
      Padding(
        padding: EdgeInsets.fromLTRB(hPad, 0, hPad, 6),
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 6),
          decoration: BoxDecoration(
            color: scheme.surfaceContainerHighest.withValues(alpha: 0.35),
            borderRadius: BorderRadius.circular(12),
            border: Border.all(
              color: theme.dividerColor.withValues(alpha: 0.55),
            ),
          ),
          child: Row(
            key: const Key('library_storage_gauge'),
            children: [
              Container(
                width: 7,
                height: 7,
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  color: accent,
                ),
              ),
              const SizedBox(width: 7),
              Expanded(
                child: Text(
                  [
                    if (hasMem && deviceTier != null)
                      context.tr(
                        '${deviceTier.shortLabelEn} RAM · ${freeGib!.toStringAsFixed(1)} GiB free',
                        '${deviceTier.shortLabelFr} RAM · ${freeGib.toStringAsFixed(1)} Gio libres',
                      )
                    else
                      context.tr('Select RAM tier', 'Choisir palier RAM'),
                    if (widget.storageStats case final st?
                        when st.availableBytes > 0)
                      formatStorageFreeGb(st.availableBytes, lang),
                  ].join(' · '),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.labelMedium?.copyWith(
                    fontWeight: FontWeight.w600,
                    color: scheme.onSurface,
                    fontFeatures: const [FontFeature.tabularFigures()],
                  ),
                ),
              ),
              if (deviceTier != null) ...[
                const SizedBox(width: 6),
                Text(
                  lang.text(
                    '≤${deviceTier.safeModelBudgetGb.toStringAsFixed(1)}G',
                    '≤${deviceTier.safeModelBudgetGb.toStringAsFixed(1)}Go',
                  ),
                  style: TextStyle(
                    fontFamily: 'monospace',
                    fontSize: 11.5,
                    fontWeight: FontWeight.w700,
                    color: accent,
                  ),
                ),
              ],
              const SizedBox(width: 4),
              if (widget.onDownloadSourceChanged != null) ...[
                Material(
                  color: scheme.surface.withValues(alpha: 0.72),
                  borderRadius: BorderRadius.circular(8),
                  child: InkWell(
                    key: const Key('library_download_source_chip'),
                    borderRadius: BorderRadius.circular(8),
                    onTap: () {
                      HapticFeedback.selectionClick();
                      showDownloadSourcePickerSheet(
                        context,
                        current: widget.downloadSource,
                        onSelected: (next) {
                          widget.onDownloadSourceChanged?.call(next);
                        },
                      );
                    },
                    child: Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 7,
                        vertical: 3,
                      ),
                      decoration: BoxDecoration(
                        borderRadius: BorderRadius.circular(8),
                        border: Border.all(
                          color: theme.dividerColor.withValues(alpha: 0.65),
                        ),
                      ),
                      child: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Icon(
                            Icons.cloud_download_outlined,
                            size: 13,
                            color: accent,
                          ),
                          const SizedBox(width: 4),
                          Text(
                            widget.downloadSource.shortLabel(lang),
                            style: TextStyle(
                              fontFamily: 'monospace',
                              fontSize: 11,
                              fontWeight: FontWeight.w700,
                              color: scheme.onSurface,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
                const SizedBox(width: 4),
              ],
              SizedBox(
                width: 26,
                height: 26,
                child: IconButton(
                  key: const Key('catalog_refresh_button'),
                  padding: EdgeInsets.zero,
                  visualDensity: VisualDensity.compact,
                  tooltip: context.tr(
                    'Refresh signed model catalog',
                    'Actualiser le catalogue signé',
                  ),
                  onPressed: _refreshingCatalog
                      ? null
                      : () => _refreshCatalogSilently(force: true),
                  icon: _refreshingCatalog
                      ? SizedBox(
                          width: 13,
                          height: 13,
                          child: CircularProgressIndicator(
                            strokeWidth: 1.8,
                            color: accent,
                          ),
                        )
                      : Icon(
                          Icons.refresh_rounded,
                          size: 15,
                          color: scheme.onSurfaceVariant,
                        ),
                ),
              ),
            ],
          ),
        ),
      ),

      // Active 1-tap bundle download banner
      if (dlProgress != null && dlProgress.active)
        Padding(
          padding: EdgeInsets.fromLTRB(hPad, 0, hPad, 6),
          child: _downloadBanner(context, dlProgress, accent),
        ),

      // Compact Search bar
      Padding(
        padding: EdgeInsets.fromLTRB(hPad, 0, hPad, 5),
        child: TextField(
          key: const Key('model_library_search'),
          controller: _searchCtrl,
          decoration: InputDecoration(
            isDense: true,
            contentPadding: const EdgeInsets.symmetric(
              horizontal: 10,
              vertical: 8,
            ),
            prefixIcon: const Icon(Icons.search_rounded, size: 17),
            prefixIconConstraints: const BoxConstraints(
              minWidth: 34,
              minHeight: 34,
            ),
            suffixIcon: _query.isNotEmpty
                ? IconButton(
                    icon: const Icon(Icons.clear_rounded, size: 16),
                    onPressed: () {
                      _searchCtrl.clear();
                      setState(() => _query = '');
                    },
                  )
                : null,
            hintText: context.tr(
              'Search MiniCPM, Qwen4, Uncensored, Inkling…',
              'Chercher MiniCPM, Qwen4, Non censuré, Inkling…',
            ),
            border: OutlineInputBorder(
              borderRadius: BorderRadius.circular(12),
            ),
          ),
          onChanged: (v) => setState(() => _query = v),
        ),
      ),

      // Row 1: Unified discovery pills (Uncensored + MoE + Vision right up front!)
      SizedBox(
        height: 32,
        child: SingleChildScrollView(
          scrollDirection: Axis.horizontal,
          padding: EdgeInsets.symmetric(horizontal: hPad),
          child: Row(
            children: [
              _spotlightChip(
                context,
                CatalogSpotlightFilter.all,
                context.tr('All (${filtered.length})', 'Tous (${filtered.length})'),
                accent,
              ),
              _spotlightChip(
                context,
                CatalogSpotlightFilter.abliterated,
                context.tr('Uncensored', 'Non censuré'),
                accent,
                icon: Icons.lock_open_rounded,
              ),
              _capChip(context, ModelCapability.moe, ModelCapability.moe.label(lang)),
              _spotlightChip(
                context,
                CatalogSpotlightFilter.vision,
                context.tr('Vision', 'Vision'),
                accent,
              ),
              _spotlightChip(
                context,
                CatalogSpotlightFilter.recommended,
                context.tr('Recommended', 'Recommandés'),
                accent,
              ),
              _spotlightChip(
                context,
                CatalogSpotlightFilter.withDrafter,
                context.tr('Turbo', 'Turbo'),
                accent,
              ),
              _spotlightChip(
                context,
                CatalogSpotlightFilter.unpruned,
                context.tr('0% Pruned', '0% Pruné'),
                accent,
              ),
              _capChip(context, ModelCapability.french, ModelCapability.french.label(lang)),
              _capChip(context, ModelCapability.coding, ModelCapability.coding.label(lang)),
            ],
          ),
        ),
      ),
      const SizedBox(height: 4),

      // Row 2: Compact RAM Tier pills
      SizedBox(
        height: 30,
        child: SingleChildScrollView(
          scrollDirection: Axis.horizontal,
          padding: EdgeInsets.symmetric(horizontal: hPad),
          child: Row(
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
                context.tr('All RAM', 'Toute RAM'),
                accent,
              ),
            ],
          ),
        ),
      ),
      const SizedBox(height: 4),

      // Row 3: Engine Tier / Favorites filter strip
      Padding(
        padding: EdgeInsets.fromLTRB(hPad, 0, hPad, 6),
        child: ModelTierFilterStrip(
          selected: _engineTierFilter,
          favoriteCount: favCatalogCount,
          keyPrefix: 'engine_tier_chip',
          onChanged: (next) => setState(() => _engineTierFilter = next),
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
              _engineTierFilter == ModelTierFilter.favorites
                  ? context.tr(
                      'No favorite models yet. Tap ☆ on any model to pin it here.',
                      'Aucun modèle favori. Touchez ☆ sur un modèle pour l’épingler ici.',
                    )
                  : context.tr(
                      'No models match these filters.',
                      'Aucun modèle ne correspond à ces filtres.',
                    ),
              textAlign: TextAlign.center,
            ),
            const SizedBox(height: 8),
            TextButton(
              onPressed: () => setState(() {
                _capability = null;
                _spotlight = CatalogSpotlightFilter.all;
                _engineTierFilter = ModelTierFilter.all;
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

    List<Widget> buildTieredItems() {
      final items = <Widget>[];
      final pinnedFavorites = <CatalogModel>[];
      final remaining = <CatalogModel>[];

      // Prominent 1-tap device-RAM recommendation spotlight card when browsing unfiltered
      if (bestModel != null &&
          _query.isEmpty &&
          _engineTierFilter == ModelTierFilter.all &&
          _spotlight == CatalogSpotlightFilter.all &&
          _capability == null) {
        final bmInstalled = bestModel.matchInstalled(widget.installedModels);
        final canAct = !widget.busy &&
            (bmInstalled != null
                ? widget.onLoadInstalled != null
                : widget.onDownloadBundle != null);
        final ramLabel = deviceTier != null
            ? lang.text(deviceTier.shortLabelEn, deviceTier.shortLabelFr)
            : '${_effectiveEvalRamGb.round()} GB';
        items.add(
          Container(
            key: const Key('catalog_ram_recommended_banner'),
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
            decoration: BoxDecoration(
              color: accent.withValues(alpha: 0.08),
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: accent.withValues(alpha: 0.35)),
            ),
            child: Row(
              children: [
                Icon(Icons.auto_awesome_rounded, size: 18, color: accent),
                const SizedBox(width: 9),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        context.tr(
                          'Recommended for $ramLabel RAM · ${bestModel.sizeLabelFor(lang)}',
                          'Recommandé pour $ramLabel RAM · ${bestModel.sizeLabelFor(lang)}',
                        ),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.labelSmall?.copyWith(
                          color: accent,
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                      const SizedBox(height: 1),
                      Text(
                        bestModel.name,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.bodySmall?.copyWith(
                          fontWeight: FontWeight.w700,
                          color: scheme.onSurface,
                        ),
                      ),
                    ],
                  ),
                ),
                const SizedBox(width: 8),
                if (canAct)
                  FilledButton.tonal(
                    key: const Key('catalog_ram_recommended_cta'),
                    onPressed: () {
                      if (bmInstalled != null) {
                        widget.onLoadInstalled!(bmInstalled);
                      } else {
                        widget.onDownloadBundle!(bestModel);
                      }
                    },
                    style: FilledButton.styleFrom(
                      visualDensity: VisualDensity.compact,
                      padding: const EdgeInsets.symmetric(
                        horizontal: 12,
                        vertical: 6,
                      ),
                    ),
                    child: Text(
                      bmInstalled != null
                          ? context.tr('Load', 'Charger')
                          : context.tr('Get', 'Télécharger'),
                      style: const TextStyle(
                        fontSize: 12,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),
              ],
            ),
          ),
        );
      }

      for (final m in filtered) {
        final matched = m.matchInstalled(widget.installedModels);
        if (_isFavoriteCatalog(m, matched)) {
          pinnedFavorites.add(m);
        } else {
          remaining.add(m);
        }
      }

      if (pinnedFavorites.isNotEmpty) {
        items.add(
          ModelTierSectionHeader(
            key: const Key('tier_header_favorites'),
            title: context.tr('★ FAVORITES', '★ FAVORIS'),
            count: pinnedFavorites.length,
            isFavorites: true,
          ),
        );
        for (final m in pinnedFavorites) {
          items.add(
            _modelCard(
              context,
              m,
              lang,
              accent,
              isBestForPhone: bestModel?.id == m.id,
            ),
          );
        }
      }

      if (_engineTierFilter != ModelTierFilter.favorites) {
        for (final tier in ModelTier.values) {
          final bucket = remaining.where((m) => m.tier == tier).toList();
          if (bucket.isEmpty) continue;
          items.add(
            ModelTierSectionHeader(
              key: Key('tier_header_${tier.name}'),
              title: tier.sectionHeader(lang),
              count: bucket.length,
              tier: tier,
            ),
          );
          for (final m in bucket) {
            items.add(
              _modelCard(
                context,
                m,
                lang,
                accent,
                isBestForPhone: bestModel?.id == m.id,
              ),
            );
          }
        }
      }

      if (widget.dropFolder != null && widget.dropFolder!.isNotEmpty) {
        items.add(_dropHintCard(context));
      }
      return items;
    }

    if (widget.embedded) {
      final rows = filtered.isEmpty ? const <Widget>[] : buildTieredItems();
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          ...controlsHeader(),
          const SizedBox(height: 4),
          if (filtered.isEmpty)
            emptyView()
          else ...[
            for (final row in rows) ...[
              row,
              const SizedBox(height: 8),
            ],
          ],
        ],
      );
    }

    final rows = filtered.isEmpty ? const <Widget>[] : buildTieredItems();
    return SafeArea(
      child: DraggableScrollableSheet(
        expand: false,
        initialChildSize: 0.92,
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
                      padding: const EdgeInsets.fromLTRB(16, 2, 16, 20),
                      itemCount: rows.length,
                      separatorBuilder: (_, _) => const SizedBox(height: 6),
                      itemBuilder: (context, index) => rows[index],
                    ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _downloadBanner(
    BuildContext context,
    BundleDownloadProgress progress,
    Color accent,
  ) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final lang = context.appLanguage;
    final pct = (progress.overallFraction * 100).round().clamp(0, 100);
    final activeSourceLabel = DownloadSource.formatActiveSource(
      progress.activeSource,
      lang,
    );
    final metaParts = <String>[
      if (progress.fileTotal > 0)
        '${formatCompactBytes(progress.fileBytes)} / ${formatCompactBytes(progress.fileTotal)}',
      if (progress.bytesPerSecond != null && progress.bytesPerSecond! > 0)
        formatTransferSpeed(progress.bytesPerSecond!, lang),
      if (progress.etaSeconds != null && progress.etaSeconds! >= 0)
        formatEtaDuration(progress.etaSeconds!, lang),
      if (progress.resumedBytes > 0) context.tr('Resumed', 'Reprise'),
    ];
    return Semantics(
      liveRegion: true,
      child: Container(
        key: const Key('bundle_download_banner'),
        padding: const EdgeInsets.fromLTRB(12, 10, 8, 10),
        decoration: BoxDecoration(
          color: accent.withValues(alpha: 0.10),
          borderRadius: BorderRadius.circular(12),
          border: Border.all(color: accent.withValues(alpha: 0.45)),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              children: [
                SizedBox.square(
                  dimension: 14,
                  child: CircularProgressIndicator(
                    strokeWidth: 2,
                    color: accent,
                  ),
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    context.tr(
                      'File ${progress.fileIndex}/${progress.fileCount} · ${progress.fileName}',
                      'Fichier ${progress.fileIndex}/${progress.fileCount} · ${progress.fileName}',
                    ),
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodySmall?.copyWith(
                      fontWeight: FontWeight.w700,
                      fontFamily: 'monospace',
                      fontSize: 12,
                    ),
                  ),
                ),
                const SizedBox(width: 6),
                Text(
                  '$pct%',
                  style: TextStyle(
                    fontFamily: 'monospace',
                    fontSize: 12,
                    fontWeight: FontWeight.w700,
                    color: accent,
                  ),
                ),
                if (widget.onCancelBundleDownload != null)
                  TextButton(
                    style: TextButton.styleFrom(
                      visualDensity: VisualDensity.compact,
                      padding: const EdgeInsets.symmetric(horizontal: 6),
                    ),
                    onPressed: widget.onCancelBundleDownload,
                    child: Text(context.tr('Cancel', 'Annuler')),
                  ),
              ],
            ),
            const SizedBox(height: 6),
            ClipRRect(
              borderRadius: BorderRadius.circular(4),
              child: LinearProgressIndicator(
                minHeight: 5,
                value: progress.overallFraction > 0
                    ? progress.overallFraction.clamp(0.0, 1.0)
                    : null,
                color: accent,
              ),
            ),
            if (metaParts.isNotEmpty || activeSourceLabel.isNotEmpty) ...[
              const SizedBox(height: 5),
              Wrap(
                spacing: 6,
                runSpacing: 4,
                crossAxisAlignment: WrapCrossAlignment.center,
                children: [
                  if (activeSourceLabel.isNotEmpty)
                    Container(
                      key: const Key('bundle_download_source_badge'),
                      padding: const EdgeInsets.symmetric(
                        horizontal: 6,
                        vertical: 1.5,
                      ),
                      decoration: BoxDecoration(
                        color: accent.withValues(alpha: 0.14),
                        borderRadius: BorderRadius.circular(5),
                        border: Border.all(
                          color: accent.withValues(alpha: 0.4),
                        ),
                      ),
                      child: Text(
                        context.tr(
                          'Source: $activeSourceLabel',
                          'Source : $activeSourceLabel',
                        ),
                        style: TextStyle(
                          fontFamily: 'monospace',
                          fontSize: 11,
                          fontWeight: FontWeight.w700,
                          color: accent,
                        ),
                      ),
                    ),
                  if (metaParts.isNotEmpty)
                    Text(
                      metaParts.join(' · '),
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        fontFamily: 'monospace',
                        fontSize: 12,
                        color: scheme.onSurfaceVariant,
                        fontFeatures: const [FontFeature.tabularFigures()],
                      ),
                    ),
                ],
              ),
            ],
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
      padding: const EdgeInsets.only(right: 5),
      child: ChoiceChip(
        key: Key('tier_chip_${filter.name}'),
        materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 0),
        labelPadding: const EdgeInsets.symmetric(horizontal: 2),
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

  Widget _spotlightChip(
    BuildContext context,
    CatalogSpotlightFilter filter,
    String label,
    Color accent, {
    IconData? icon,
  }) {
    final selected = _spotlight == filter;
    final cs = Theme.of(context).colorScheme;
    return Padding(
      padding: const EdgeInsets.only(right: 5),
      child: FilterChip(
        key: Key('spotlight_chip_${filter.name}'),
        materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
        padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 0),
        labelPadding: const EdgeInsets.symmetric(horizontal: 2),
        label: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            if (icon != null) ...[
              Icon(
                icon,
                size: 13,
                color: selected ? accent : cs.onSurfaceVariant,
              ),
              const SizedBox(width: 4),
            ],
            Text(
              label,
              style: TextStyle(
                fontSize: 12,
                fontWeight: selected ? FontWeight.w700 : FontWeight.w500,
                color: selected ? accent : cs.onSurface,
              ),
            ),
          ],
        ),
        selected: selected,
        showCheckmark: false,
        visualDensity: VisualDensity.compact,
        selectedColor: accent.withValues(alpha: 0.14),
        side: BorderSide(
          color: selected
              ? accent
              : Theme.of(context).dividerColor.withValues(alpha: 0.65),
        ),
        onSelected: (_) => setState(() {
          _spotlight =
              selected && filter != CatalogSpotlightFilter.all
                  ? CatalogSpotlightFilter.all
                  : filter;
        }),
      ),
    );
  }

  Widget _capChip(
    BuildContext context,
    ModelCapability cap,
    String label,
  ) {
    final selected = _capability == cap;
    return Padding(
      padding: const EdgeInsets.only(right: 5),
      child: FilterChip(
        key: Key('cap_chip_${cap.name}'),
        materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 0),
        labelPadding: const EdgeInsets.symmetric(horizontal: 2),
        label: Text(label, style: const TextStyle(fontSize: 12)),
        selected: selected,
        showCheckmark: false,
        visualDensity: VisualDensity.compact,
        onSelected: (_) => setState(() {
          _capability = selected ? null : cap;
        }),
      ),
    );
  }

  Widget _modelCard(
    BuildContext context,
    CatalogModel item,
    AppLanguage lang,
    Color accent, {
    required bool isBestForPhone,
  }) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final qc = theme.extension<QuantaColors>();
    final fit = item.fitForNominalRam(_effectiveEvalRamGb);
    final installed = item.matchInstalled(widget.installedModels);
    final missingComps = item.missingCompanions(
      widget.installedModels,
      lang: lang,
    );
    final missingFiles = item.missingBundleFiles(
      widget.installedModels,
      lang: lang,
    );
    final missingFilesTotalBytes = missingFiles.fold<int>(
      0,
      (sum, f) => sum + f.expectedBytes,
    );
    final dl = widget.bundleDownloadProgress;
    final isDownloadingThis =
        dl != null && dl.active && dl.modelId == item.id;
    final isAnyDownloading = dl != null && dl.active;
    final rankLabel = item.rankBadge(lang);
    final st = widget.storageStats;
    const headroomBytes = 512 * 1024 * 1024;
    final remainingPartFileNames = [for (final f in missingFiles) f.fileName];
    final existingPartBytes =
        st?.existingPartBytesForFiles(remainingPartFileNames) ?? 0;
    final remainingBytes = (missingFilesTotalBytes - existingPartBytes).clamp(
      0,
      missingFilesTotalBytes,
    );
    final hasEnoughStorage =
        st == null ||
        st.availableBytes <= 0 ||
        st.availableBytes >= remainingBytes + headroomBytes;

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
        (qc?.warn ?? scheme.error).withValues(alpha: 0.14),
        qc?.warnBright ?? scheme.error,
      ),
      ModelFit.tooLarge => (
        context.tr('Needs ${item.minRamGb} GB+', 'Min. ${item.minRamGb} Go'),
        scheme.errorContainer.withValues(alpha: 0.65),
        scheme.onErrorContainer,
      ),
    };

    final itemTier = item.tier;
    final starred = _isFavoriteCatalog(item, installed);
    final isCardHighlighted = installed != null || isBestForPhone;
    final bundleExpanded = _expandedBundleIds.contains(item.id);
    final totalFileCount = 1 + item.companions.length;

    return ModelTierCardShell(
      key: Key('catalog_card_${item.id}'),
      tier: itemTier,
      isHighlighted: isCardHighlighted,
      highlightColor: accent.withValues(alpha: isBestForPhone ? 0.55 : 0.35),
      child: Padding(
        padding: const EdgeInsets.fromLTRB(13, 11, 12, 11),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            // Row 1: Clean Title + Fit pill + Star button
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
                          letterSpacing: -0.2,
                        ),
                      ),
                      const SizedBox(height: 2),
                      Text(
                        [
                          item.provider,
                          item.sizeLabelFor(lang),
                          lang.text(
                            'Min ${item.minRamGb} GB',
                            'Min ${item.minRamGb} Go',
                          ),
                          if (item.benchmarkBadgeEn != null)
                            item.benchmarkBadge(lang)!,
                        ].join(' · '),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.labelSmall?.copyWith(
                          color: scheme.onSurfaceVariant,
                          fontWeight: FontWeight.w500,
                        ),
                      ),
                    ],
                  ),
                ),
                const SizedBox(width: 6),
                Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 8,
                    vertical: 3,
                  ),
                  decoration: BoxDecoration(
                    color: fitBg,
                    borderRadius: BorderRadius.circular(999),
                  ),
                  child: Text(
                    fitLabel,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(
                      fontSize: 11,
                      fontWeight: FontWeight.w700,
                      color: fitFg,
                    ),
                  ),
                ),
                const SizedBox(width: 4),
                ModelStarButton(
                  key: Key('catalog_star_${item.id}'),
                  starred: starred,
                  onToggle: () => _toggleFavoriteCatalog(item, installed),
                ),
              ],
            ),
            const SizedBox(height: 7),

            // Row 2: Slim single-line badge strip (max 3-4 clean pills, zero clutter)
            Wrap(
              spacing: 5,
              runSpacing: 4,
              children: [
                ...buildModelTierBadgePills(
                  context,
                  tier: itemTier,
                  formatExtension: item.formatExtension,
                  drafterLabel: item.drafterBadgeLabel,
                ),
                if (item.isAbliterated)
                  Container(
                    key: Key('abliterated_badge_${item.id}'),
                    padding: const EdgeInsets.symmetric(
                      horizontal: 7,
                      vertical: 2,
                    ),
                    decoration: BoxDecoration(
                      color: accent.withValues(alpha: 0.14),
                      borderRadius: BorderRadius.circular(999),
                      border: Border.all(
                        color: accent.withValues(alpha: 0.45),
                      ),
                    ),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Icon(Icons.lock_open_rounded, size: 11, color: accent),
                        const SizedBox(width: 3),
                        Text(
                          context.tr('Uncensored', 'Non censuré'),
                          style: TextStyle(
                            fontSize: 11,
                            fontWeight: FontWeight.w700,
                            color: accent,
                          ),
                        ),
                      ],
                    ),
                  )
                else if (item.hasSteerCompanion)
                  Container(
                    key: Key('steer_ready_badge_${item.id}'),
                    padding: const EdgeInsets.symmetric(
                      horizontal: 7,
                      vertical: 2,
                    ),
                    decoration: BoxDecoration(
                      color: scheme.surfaceContainerHighest.withValues(alpha: 0.5),
                      borderRadius: BorderRadius.circular(999),
                      border: Border.all(
                        color: theme.dividerColor.withValues(alpha: 0.65),
                      ),
                    ),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Icon(
                          Icons.lock_open_outlined,
                          size: 11,
                          color: scheme.onSurfaceVariant,
                        ),
                        const SizedBox(width: 3),
                        Text(
                          context.tr('Unlockable', 'Déverrouillable'),
                          style: TextStyle(
                            fontSize: 11,
                            fontWeight: FontWeight.w600,
                            color: scheme.onSurfaceVariant,
                          ),
                        ),
                      ],
                    ),
                  ),
                if (isBestForPhone)
                  Container(
                    key: Key('best_for_phone_badge_${item.id}'),
                    padding: const EdgeInsets.symmetric(
                      horizontal: 7,
                      vertical: 2,
                    ),
                    decoration: BoxDecoration(
                      color: accent.withValues(alpha: 0.14),
                      borderRadius: BorderRadius.circular(999),
                    ),
                    child: Text(
                      context.tr('★ Best for phone', '★ Idéal'),
                      style: TextStyle(
                        fontSize: 11,
                        fontWeight: FontWeight.w700,
                        color: accent,
                      ),
                    ),
                  ),
              ],
            ),
            const SizedBox(height: 8),

            // Row 3: Sleek collapsible Bundle & Specs details row (keeps card half-height!)
            InkWell(
              key: Key('bundle_contents_${item.id}'),
              borderRadius: BorderRadius.circular(10),
              onTap: () {
                HapticFeedback.selectionClick();
                setState(() {
                  if (bundleExpanded) {
                    _expandedBundleIds.remove(item.id);
                  } else {
                    _expandedBundleIds.add(item.id);
                  }
                });
              },
              child: Container(
                width: double.infinity,
                padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 7),
                decoration: BoxDecoration(
                  color: scheme.surfaceContainerHighest.withValues(alpha: 0.28),
                  borderRadius: BorderRadius.circular(10),
                  border: Border.all(
                    color: theme.dividerColor.withValues(alpha: 0.45),
                  ),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      children: [
                        Expanded(
                          child: Text(
                            item.companions.isEmpty
                                ? context.tr(
                                    'Details · ${item.quantLabel} · ${item.sizeLabelFor(lang)}',
                                    'Détails · ${item.quantLabel} · ${item.sizeLabelFor(lang)}',
                                  )
                                : context.tr(
                                    'Bundle ($totalFileCount files · ${item.totalBundleSizeLabelFor(lang)}) · + ${item.companions.first.label(lang)}',
                                    'Pack ($totalFileCount fichiers · ${item.totalBundleSizeLabelFor(lang)}) · + ${item.companions.first.label(lang)}',
                                  ),
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: theme.textTheme.labelSmall?.copyWith(
                              fontWeight: FontWeight.w600,
                              color: scheme.onSurfaceVariant,
                            ),
                          ),
                        ),
                        Icon(
                          bundleExpanded
                              ? Icons.keyboard_arrow_up_rounded
                              : Icons.keyboard_arrow_down_rounded,
                          size: 17,
                          color: scheme.onSurfaceVariant,
                        ),
                      ],
                    ),
                    if (bundleExpanded) ...[
                      const SizedBox(height: 6),
                      Text(
                        item.summary(lang),
                        style: theme.textTheme.bodySmall?.copyWith(
                          color: scheme.onSurface.withValues(alpha: 0.85),
                          height: 1.32,
                        ),
                      ),
                      const SizedBox(height: 6),
                      Wrap(
                        spacing: 5,
                        runSpacing: 4,
                        children: [
                          _bundleChip(
                            context,
                            '${item.quantLabel} · ${item.sizeLabelFor(lang)}',
                            highlighted: false,
                            accent: accent,
                          ),
                          if (rankLabel != null)
                            _specPill(context, rankLabel),
                          for (final comp in item.companions)
                            _bundleChip(
                              context,
                              '+ ${comp.label(lang)} · ${comp.sizeLabelFor(lang)}',
                              highlighted: true,
                              accent: accent,
                            ),
                        ],
                      ),
                    ],
                  ],
                ),
              ),
            ),
            const SizedBox(height: 8),

            // In-card unified bundle download progress
            if (isDownloadingThis) ...[
              _downloadBanner(context, dl, accent),
              const SizedBox(height: 8),
            ],

          // Actions row (Wrap guarantees zero horizontal overflow at 360px)
          Wrap(
            spacing: 8,
            runSpacing: 6,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              if (installed != null) ...[
                if (!missingComps.any((c) => c.isRequired))
                  FilledButton.icon(
                    key: Key('catalog_load_${item.id}'),
                    style: FilledButton.styleFrom(
                      visualDensity: VisualDensity.compact,
                    ),
                    onPressed: widget.busy || widget.onLoadInstalled == null
                        ? null
                        : () async {
                            if (!widget.embedded) {
                              Navigator.of(context).pop();
                            }
                            await widget.onLoadInstalled!(installed);
                          },
                    icon: const Icon(Icons.play_arrow_rounded, size: 17),
                    label: Text(context.tr('Load installed', 'Charger')),
                  ),
                if (missingComps.isNotEmpty &&
                    widget.onDownloadBundle != null &&
                    item.supportsDirectDownload)
                  (missingComps.any((c) => c.isRequired)
                      ? FilledButton.icon(
                          key: Key('catalog_complete_bundle_${item.id}'),
                          style: FilledButton.styleFrom(
                            visualDensity: VisualDensity.compact,
                          ),
                          onPressed:
                              (widget.busy || isAnyDownloading || !hasEnoughStorage)
                              ? null
                              : () => widget.onDownloadBundle!(item),
                          icon: const Icon(
                            Icons.download_for_offline_rounded,
                            size: 17,
                          ),
                          label: Text(
                            context.tr(
                              'Download missing files (${(missingComps.fold<double>(0.0, (s, c) => s + c.sizeGb)).toStringAsFixed(2)} GB)',
                              'Télécharger les fichiers manquants (${(missingComps.fold<double>(0.0, (s, c) => s + c.sizeGb)).toStringAsFixed(2)} Go)',
                            ),
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                          ),
                        )
                      : FilledButton.tonalIcon(
                          key: Key('catalog_complete_bundle_${item.id}'),
                          style: FilledButton.styleFrom(
                            visualDensity: VisualDensity.compact,
                          ),
                          onPressed:
                              (widget.busy || isAnyDownloading || !hasEnoughStorage)
                              ? null
                              : () => widget.onDownloadBundle!(item),
                          icon: const Icon(Icons.upgrade_rounded, size: 17),
                          label: Text(
                            missingComps.length == 1
                                ? context.tr(
                                    'Install ${missingComps.first.label(lang)} (${missingComps.first.sizeLabelFor(lang)})',
                                    'Installer ${missingComps.first.label(lang)} (${missingComps.first.sizeLabelFor(lang)})',
                                  )
                                : context.tr(
                                    'Complete bundle (${(missingComps.fold<double>(0.0, (s, c) => s + c.sizeGb)).toStringAsFixed(2)} GB)',
                                    'Compléter le pack (${(missingComps.fold<double>(0.0, (s, c) => s + c.sizeGb)).toStringAsFixed(2)} Go)',
                                  ),
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                          ),
                        )),
                ConstrainedBox(
                  constraints: const BoxConstraints(maxWidth: 200),
                  child: Text(
                    installed.displayName,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(
                      fontFamily: 'monospace',
                      fontSize: 12,
                      color: accent,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),
              ] else ...[
                FilledButton.tonalIcon(
                  key: Key('catalog_download_${item.id}'),
                  style: FilledButton.styleFrom(
                    visualDensity: VisualDensity.compact,
                  ),
                  onPressed:
                      (widget.busy ||
                          isAnyDownloading ||
                          (widget.onDownloadBundle != null &&
                              item.supportsDirectDownload &&
                              !hasEnoughStorage))
                      ? null
                      : () {
                          if (widget.onDownloadBundle != null &&
                              item.supportsDirectDownload) {
                            widget.onDownloadBundle!(item);
                          } else {
                            widget.onOpenUrl(
                              DownloadSourceResolver.resolveBrowserUrl(
                                item.downloadUrl,
                                preference: widget.downloadSource,
                                preferChinaMirrors:
                                    DownloadSourceResolver.prefersChinaMirrors(
                                      language: lang,
                                    ),
                              ),
                            );
                          }
                        },
                  icon: Icon(
                    !hasEnoughStorage &&
                            widget.onDownloadBundle != null &&
                            item.supportsDirectDownload
                        ? Icons.sd_storage_outlined
                        : item.companions.isNotEmpty &&
                              widget.onDownloadBundle != null &&
                              item.supportsDirectDownload
                        ? Icons.archive_outlined
                        : Icons.download_rounded,
                    size: 17,
                  ),
                  label: Text(
                    widget.onDownloadBundle != null &&
                            item.supportsDirectDownload
                        ? (!hasEnoughStorage
                              ? context.tr(
                                  'Not enough storage',
                                  'Espace insuffisant',
                                )
                              : existingPartBytes > 0
                              ? context.tr(
                                  'Resume (${(remainingBytes / 1073741824.0).toStringAsFixed(2)} GB left)',
                                  'Reprendre (${(remainingBytes / 1073741824.0).toStringAsFixed(2)} Go restants)',
                                )
                              : item.companions.isNotEmpty
                              ? context.tr(
                                  '1-Tap Bundle (${item.totalBundleSizeLabelFor(lang)})',
                                  'Pack 1-clic (${item.totalBundleSizeLabelFor(lang)})',
                                )
                              : context.tr(
                                  'Download (${item.sizeLabelFor(lang)})',
                                  'Télécharger (${item.sizeLabelFor(lang)})',
                                ))
                        : context.tr('Get GGUF (HF)', 'Télécharger GGUF'),
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
                IconButton(
                  tooltip: context.tr('Copy link', 'Copier le lien'),
                  visualDensity: VisualDensity.compact,
                  icon: const Icon(Icons.link_rounded, size: 18),
                  onPressed: () {
                    final resolved = DownloadSourceResolver.resolveBrowserUrl(
                      item.downloadUrl,
                      preference: widget.downloadSource,
                      preferChinaMirrors:
                          DownloadSourceResolver.prefersChinaMirrors(
                            language: lang,
                          ),
                    );
                    Clipboard.setData(ClipboardData(text: resolved));
                    showTarkhToast(
                      context,
                      context.tr('Link copied', 'Lien copié'),
                    );
                  },
                ),
              ],
            ],
          ),
        ],
      ),
      ),
    );
  }

  Widget _bundleChip(
    BuildContext context,
    String text, {
    required bool highlighted,
    required Color accent,
  }) {
    final scheme = Theme.of(context).colorScheme;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
      decoration: BoxDecoration(
        color: highlighted
            ? accent.withValues(alpha: 0.14)
            : scheme.surface.withValues(alpha: 0.85),
        borderRadius: BorderRadius.circular(5),
        border: Border.all(
          color: highlighted
              ? accent.withValues(alpha: 0.4)
              : Theme.of(context).dividerColor.withValues(alpha: 0.55),
        ),
      ),
      child: Text(
        text,
        style: TextStyle(
          fontFamily: 'monospace',
          fontSize: 12,
          fontWeight: FontWeight.w600,
          color: highlighted ? accent : scheme.onSurfaceVariant,
        ),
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
          fontSize: 12,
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
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: 0.35,
        ),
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
