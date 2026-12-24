import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../data/services/native_engine.dart';
import '../../../domain/models/app_changelog.dart';
import '../../../domain/models/app_language.dart';
import '../../../domain/models/app_update_info.dart';
import '../../core/quanta_motion.dart';
import '../../core/quanta_theme.dart';
import '../../widgets/tarkh_toast.dart';
import '../chat/chat_view_model.dart';

const Color _kForestGreenLight = Color(0xFF2D6A4F);
const Color _kForestGreenDark = Color(0xFF40916C);

String _formatApkSize(int? bytes, AppLanguage lang) {
  if (bytes == null || bytes <= 0) return '';
  if (bytes >= 1024 * 1024) {
    return '${(bytes / (1024 * 1024)).toStringAsFixed(1)} ${lang.text('MiB', 'Mio')}';
  }
  return '${(bytes / 1024).round()} ${lang.text('KiB', 'Kio')}';
}

String _formatCheckedAt(BuildContext context, DateTime checkedAt) {
  final now = DateTime.now();
  final diff = now.difference(checkedAt);
  if (diff.inSeconds.abs() < 60) {
    return context.tr('Just now', 'À l’instant');
  }
  if (diff.inMinutes >= 1 && diff.inMinutes < 60) {
    final m = diff.inMinutes;
    return context.tr('${m}m ago', 'Il y a $m min');
  }
  final hh = checkedAt.hour.toString().padLeft(2, '0');
  final mm = checkedAt.minute.toString().padLeft(2, '0');
  if (checkedAt.year == now.year &&
      checkedAt.month == now.month &&
      checkedAt.day == now.day) {
    return '$hh:$mm';
  }
  final dd = checkedAt.day.toString().padLeft(2, '0');
  final mo = checkedAt.month.toString().padLeft(2, '0');
  return '$dd/$mo $hh:$mm';
}

String _formatPublishedDate(DateTime? dt) {
  if (dt == null) return '';
  final local = dt.toLocal();
  final y = local.year.toString();
  final m = local.month.toString().padLeft(2, '0');
  final d = local.day.toString().padLeft(2, '0');
  return '$y-$m-$d';
}

String _localizedUpdateError(BuildContext context, String code) => switch (code) {
  'rate_limited' => context.tr(
    'GitHub rate limit reached. Try again later or open Releases.',
    'Limite GitHub atteinte. Réessayez plus tard ou ouvrez les releases.',
  ),
  'timeout' => context.tr(
    'Update check timed out. Check your connection.',
    'Délai de vérification dépassé. Vérifiez votre connexion.',
  ),
  'parse_error' => context.tr(
    'Could not read release details from GitHub.',
    'Impossible de lire les détails de la release GitHub.',
  ),
  _ when code.startsWith('http_') => context.tr(
    'GitHub returned an error (${code.substring(5)}).',
    'GitHub a renvoyé une erreur (${code.substring(5)}).',
  ),
  _ => context.tr(
    'Offline or unable to reach GitHub.',
    'Hors ligne ou impossible de joindre GitHub.',
  ),
};

/// Subtle, dismissible Swiss-Monochrome update banner displayed at the top of
/// the chat screen when a newer Tarkh release is detected.
class AppUpdateBanner extends StatelessWidget {
  const AppUpdateBanner({
    super.key,
    required this.updateInfo,
    required this.onReview,
    required this.onDismiss,
  });

  final AppUpdateInfo updateInfo;
  final VoidCallback onReview;
  final VoidCallback onDismiss;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>();
    final isDark = theme.brightness == Brightness.dark;
    final accent = isDark ? _kForestGreenDark : _kForestGreenLight;
    final accentText = qc?.okBright ?? accent;

    return Semantics(
      liveRegion: true,
      child: Container(
        margin: const EdgeInsets.fromLTRB(12, 8, 12, 2),
        decoration: BoxDecoration(
          color: qc?.surfaceElevated ?? theme.colorScheme.surfaceContainerLow,
          borderRadius: BorderRadius.circular(14),
          border: Border.all(
            color: accent.withValues(alpha: isDark ? 0.55 : 0.42),
          ),
        ),
        child: Material(
          color: Colors.transparent,
          child: InkWell(
            key: const Key('chat_app_update_banner_tap'),
            borderRadius: BorderRadius.circular(14),
            onTap: () {
              HapticFeedback.selectionClick();
              onReview();
            },
            child: Padding(
              padding: const EdgeInsets.fromLTRB(12, 8, 6, 8),
              child: Row(
                children: [
                  Container(
                    width: 28,
                    height: 28,
                    decoration: BoxDecoration(
                      color: accent.withValues(alpha: isDark ? 0.22 : 0.12),
                      borderRadius: BorderRadius.circular(8),
                    ),
                    child: Icon(
                      Icons.system_update_rounded,
                      size: 16,
                      color: accentText,
                    ),
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Text(
                          context.tr(
                            'Update ${updateInfo.latestVersionTag} available',
                            'Mise à jour ${updateInfo.latestVersionTag} disponible',
                          ),
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(
                            fontSize: 12.5,
                            fontWeight: FontWeight.w700,
                            color: theme.colorScheme.onSurface,
                          ),
                        ),
                        Text(
                          context.tr(
                            'Tap to review notes & install',
                            'Touchez pour voir les notes et installer',
                          ),
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: TextStyle(
                            fontSize: 11.5,
                            color: qc?.mutedText ??
                                theme.colorScheme.onSurfaceVariant,
                          ),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(width: 6),
                  Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 9,
                      vertical: 5,
                    ),
                    decoration: BoxDecoration(
                      color: _kForestGreenLight,
                      borderRadius: BorderRadius.circular(9),
                    ),
                    child: Text(
                      context.tr('Update', 'Mettre à jour'),
                      style: const TextStyle(
                        fontSize: 11.5,
                        fontWeight: FontWeight.w700,
                        color: Colors.white,
                      ),
                    ),
                  ),
                  IconButton(
                    key: const Key('chat_app_update_banner_dismiss'),
                    padding: EdgeInsets.zero,
                    constraints: const BoxConstraints(
                      minWidth: 36,
                      minHeight: 36,
                    ),
                    tooltip: context.tr('Dismiss', 'Fermer'),
                    onPressed: onDismiss,
                    icon: Icon(
                      Icons.close_rounded,
                      size: 17,
                      color: qc?.mutedText ?? theme.colorScheme.onSurfaceVariant,
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

/// Opens the Swiss-Monochrome App Update detail & verified APK install modal sheet.
Future<void> showAppUpdateSheet(
  BuildContext context,
  ChatViewModel viewModel,
) {
  return showQuantaModalSheet<void>(
    context: context,
    builder: (ctx) => _AppUpdateModalSheet(viewModel: viewModel),
  );
}

class _AppUpdateModalSheet extends StatelessWidget {
  const _AppUpdateModalSheet({required this.viewModel});

  final ChatViewModel viewModel;

  @override
  Widget build(BuildContext context) {
    return SafeArea(
      top: false,
      child: ListenableBuilder(
        listenable: viewModel,
        builder: (context, _) {
          final theme = Theme.of(context);
          final qc = theme.extension<QuantaColors>();
          final isDark = theme.brightness == Brightness.dark;
          final accent = isDark ? _kForestGreenDark : _kForestGreenLight;
          final accentText = qc?.okBright ?? accent;
          final info = viewModel.appUpdateInfo;
          final dl = viewModel.appUpdateDownloadState;
          final lang = viewModel.settings.language;

          final canDirectInstall =
              NativeEngine.isAndroid &&
              info != null &&
              info.apkDownloadUrl != null &&
              info.apkDownloadUrl!.isNotEmpty;
          final notesPreview = info?.conciseReleaseNotes(
            maxLines: 8,
            maxChars: 640,
          ) ?? '';
          final sizeLabel = _formatApkSize(info?.apkSizeBytes, lang);
          final pubDate = _formatPublishedDate(info?.publishedAt);

          return SingleChildScrollView(
            padding: const EdgeInsets.fromLTRB(18, 4, 18, 20),
            child: Column(
              key: const Key('app_update_modal_sheet'),
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                QuantaSheetHeader(
                  title: info != null && info.hasUpdate
                      ? context.tr(
                          'Tarkh ${info.latestVersionTag}',
                          'Tarkh ${info.latestVersionTag}',
                        )
                      : context.tr('App Updates', 'Mises à jour'),
                  subtitle: info != null && info.hasUpdate
                      ? '${info.currentVersionTag} -> ${info.latestVersionTag}'
                          '${pubDate.isNotEmpty ? ' · $pubDate' : ''}'
                          '${sizeLabel.isNotEmpty ? ' · $sizeLabel' : ''}'
                      : context.tr(
                          'Installed: v${viewModel.appVersion}',
                          'Installée : v${viewModel.appVersion}',
                        ),
                  closeTooltip: context.tr('Close', 'Fermer'),
                ),
                const SizedBox(height: 12),
                if (info != null && info.hasUpdate) ...[
                  Wrap(
                    spacing: 8,
                    runSpacing: 6,
                    children: [
                      _MonoPill(
                        icon: info.hasVerifiedChecksum
                            ? Icons.verified_user_outlined
                            : Icons.info_outline_rounded,
                        label: info.hasVerifiedChecksum
                            ? context.tr(
                                'SHA-256 verified',
                                'SHA-256 vérifié',
                              )
                            : context.tr(
                                'Official GitHub Release',
                                'Release GitHub officielle',
                              ),
                        tint: info.hasVerifiedChecksum
                            ? accentText
                            : (qc?.mutedText ??
                                theme.colorScheme.onSurfaceVariant),
                        borderColor: info.hasVerifiedChecksum
                            ? accent.withValues(alpha: 0.45)
                            : (qc?.border ?? theme.dividerColor),
                      ),
                      if (info.apkAssetName != null &&
                          info.apkAssetName!.isNotEmpty)
                        _MonoPill(
                          icon: Icons.android_rounded,
                          label: info.apkAssetName!,
                          tint: theme.colorScheme.onSurface,
                          borderColor: qc?.border ?? theme.dividerColor,
                        ),
                    ],
                  ),
                  if (info.shortSha256 case final sha?) ...[
                    const SizedBox(height: 6),
                    Text(
                      'SHA-256: $sha',
                      style: TextStyle(
                        fontFamily: 'monospace',
                        fontSize: 11.5,
                        color: qc?.mutedText ??
                            theme.colorScheme.onSurfaceVariant,
                      ),
                    ),
                  ],
                  if (notesPreview.isNotEmpty) ...[
                    const SizedBox(height: 12),
                    Container(
                      padding: const EdgeInsets.all(12),
                      decoration: BoxDecoration(
                        color: qc?.surfaceMuted ??
                            theme.colorScheme.surfaceContainer,
                        borderRadius: BorderRadius.circular(12),
                        border: Border.all(
                          color: qc?.border ?? theme.dividerColor,
                        ),
                      ),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            context.tr('Release notes', 'Notes de version'),
                            style: TextStyle(
                              fontSize: 11.5,
                              fontWeight: FontWeight.w700,
                              letterSpacing: 0.3,
                              color: qc?.mutedText ??
                                  theme.colorScheme.onSurfaceVariant,
                            ),
                          ),
                          const SizedBox(height: 6),
                          Text(
                            notesPreview,
                            style: theme.textTheme.bodySmall?.copyWith(
                              height: 1.45,
                              color: theme.colorScheme.onSurface,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ],
                  const SizedBox(height: 14),
                  _UpdateDownloadProgressBlock(
                    state: dl,
                    lang: lang,
                    accent: accent,
                    accentText: accentText,
                    onCancel: () => unawaited(viewModel.cancelAppUpdateDownload()),
                  ),
                  if (dl.phase != AppUpdateDownloadPhase.idle)
                    const SizedBox(height: 12),
                  if (canDirectInstall)
                    FilledButton.icon(
                      key: const Key('update_sheet_install_btn'),
                      style: FilledButton.styleFrom(
                        backgroundColor: _kForestGreenLight,
                        foregroundColor: Colors.white,
                        padding: const EdgeInsets.symmetric(vertical: 13),
                      ),
                      onPressed: dl.isActive
                          ? null
                          : () => unawaited(
                              viewModel.downloadAndInstallAppUpdate(),
                            ),
                      icon: Icon(
                        dl.phase == AppUpdateDownloadPhase.permissionRequired
                            ? Icons.install_mobile_rounded
                            : Icons.download_rounded,
                        size: 18,
                      ),
                      label: Text(
                        dl.phase == AppUpdateDownloadPhase.permissionRequired
                            ? context.tr(
                                'Install verified APK',
                                'Installer l’APK vérifié',
                              )
                            : context.tr(
                                'Download & Install APK',
                                'Télécharger et installer l’APK',
                              ),
                      ),
                    )
                  else
                    FilledButton.icon(
                      key: const Key('update_sheet_open_release_btn'),
                      style: FilledButton.styleFrom(
                        backgroundColor: _kForestGreenLight,
                        foregroundColor: Colors.white,
                        padding: const EdgeInsets.symmetric(vertical: 13),
                      ),
                      onPressed: () => unawaited(
                        viewModel.openAppUpdateReleasePage(),
                      ),
                      icon: const Icon(Icons.open_in_new_rounded, size: 18),
                      label: Text(
                        context.tr(
                          'Open GitHub Release',
                          'Ouvrir la release GitHub',
                        ),
                      ),
                    ),
                  const SizedBox(height: 8),
                  OutlinedButton.icon(
                    key: const Key('update_sheet_view_release_btn'),
                    onPressed: () =>
                        unawaited(viewModel.openAppUpdateReleasePage()),
                    icon: const Icon(Icons.open_in_new_rounded, size: 16),
                    label: Text(
                      context.tr('View Release', 'Voir la release'),
                    ),
                  ),
                ] else ...[
                  Text(
                    context.tr(
                      'You are running the latest available version of Tarkh.',
                      'Vous utilisez la dernière version disponible de Tarkh.',
                    ),
                    style: theme.textTheme.bodyMedium,
                  ),
                ],
                const SizedBox(height: 8),
                OutlinedButton.icon(
                  key: const Key('update_sheet_patch_log_btn'),
                  onPressed: () {
                    HapticFeedback.selectionClick();
                    unawaited(showPatchLogSheet(context, viewModel));
                  },
                  icon: const Icon(Icons.history_rounded, size: 16),
                  label: Text(
                    context.tr('Patch notes', 'Notes de version'),
                  ),
                ),
              ],
            ),
          );
        },
      ),
    );
  }
}

/// Dedicated Swiss-Monochrome App Updates card shown inside AI Engine.
class AppUpdatesCard extends StatelessWidget {
  const AppUpdatesCard({super.key, required this.viewModel});

  final ChatViewModel viewModel;

  Future<void> _handleManualCheck(BuildContext context) async {
    HapticFeedback.selectionClick();
    final info = await viewModel.checkForAppUpdate(
      forceRefresh: true,
      silent: false,
    );
    if (!context.mounted) return;
    final err = viewModel.appUpdateError;
    if (err != null) {
      showTarkhToast(
        context,
        _localizedUpdateError(context, err),
        isError: true,
      );
      return;
    }
    if (info != null && !info.hasUpdate) {
      showTarkhToast(
        context,
        context.tr(
          'Tarkh v${viewModel.appVersion} is up to date.',
          'Tarkh v${viewModel.appVersion} est à jour.',
        ),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>();
    final isDark = theme.brightness == Brightness.dark;
    final accent = isDark ? _kForestGreenDark : _kForestGreenLight;
    final accentText = qc?.okBright ?? accent;
    final info = viewModel.appUpdateInfo;
    final err = viewModel.appUpdateError;
    final checkedAt = viewModel.appUpdateCheckedAt;
    final checking = viewModel.isCheckingAppUpdate;
    final hasUpdate = info?.hasUpdate == true;
    final dl = viewModel.appUpdateDownloadState;
    final lang = viewModel.settings.language;

    final canDirectInstall =
        NativeEngine.isAndroid &&
        hasUpdate &&
        info?.apkDownloadUrl != null &&
        info!.apkDownloadUrl!.isNotEmpty;
    final notesPreview = hasUpdate
        ? info!.conciseReleaseNotes(maxLines: 4, maxChars: 280)
        : '';
    final sizeLabel = hasUpdate ? _formatApkSize(info?.apkSizeBytes, lang) : '';

    return Card(
      key: const Key('engine_app_updates_card'),
      child: Padding(
        padding: const EdgeInsets.fromLTRB(12, 11, 12, 12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              children: [
                Icon(
                  hasUpdate
                      ? Icons.system_update_rounded
                      : Icons.verified_outlined,
                  size: 19,
                  color: hasUpdate
                      ? accentText
                      : theme.colorScheme.onSurfaceVariant,
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    context.tr('App Updates', 'Mises à jour de l’application'),
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: const TextStyle(
                      fontWeight: FontWeight.w700,
                      fontSize: 13.5,
                    ),
                  ),
                ),
                const SizedBox(width: 6),
                Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 8,
                    vertical: 3,
                  ),
                  decoration: BoxDecoration(
                    color: qc?.surfaceMuted ??
                        theme.colorScheme.surfaceContainer,
                    borderRadius: BorderRadius.circular(99),
                    border: Border.all(
                      color: qc?.border ?? theme.dividerColor,
                    ),
                  ),
                  child: Text(
                    'v${viewModel.appVersion}',
                    style: TextStyle(
                      fontFamily: 'monospace',
                      fontSize: 11.5,
                      fontWeight: FontWeight.w700,
                      color: theme.colorScheme.onSurface,
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 6),
            Text(
              checking
                  ? context.tr(
                      'Checking GitHub Releases...',
                      'Vérification sur GitHub Releases...',
                    )
                  : hasUpdate
                  ? context.tr(
                      'Update ${info!.latestVersionTag} available',
                      'Mise à jour ${info.latestVersionTag} disponible',
                    )
                  : err != null
                  ? _localizedUpdateError(context, err)
                  : info != null
                  ? context.tr('Up to date', 'À jour')
                  : context.tr(
                      'Check GitHub Releases for updates',
                      'Vérifier les mises à jour sur GitHub Releases',
                    ),
              style: TextStyle(
                fontSize: 12.5,
                fontWeight: hasUpdate ? FontWeight.w700 : FontWeight.w500,
                color: hasUpdate
                    ? accentText
                    : err != null
                    ? theme.colorScheme.error
                    : (qc?.mutedText ?? theme.colorScheme.onSurfaceVariant),
              ),
            ),
            if (checkedAt != null)
              Padding(
                padding: const EdgeInsets.only(top: 2),
                child: Text(
                  context.tr(
                    'Last checked: ${_formatCheckedAt(context, checkedAt)}',
                    'Dernière vérification : ${_formatCheckedAt(context, checkedAt)}',
                  ),
                  style: TextStyle(
                    fontSize: 11.5,
                    color: qc?.mutedText ?? theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ),
            const SizedBox(height: 8),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: [
                OutlinedButton(
                  key: const Key('engine_check_updates_btn'),
                  style: OutlinedButton.styleFrom(
                    visualDensity: VisualDensity.compact,
                    padding: const EdgeInsets.symmetric(
                      horizontal: 12,
                      vertical: 8,
                    ),
                  ),
                  onPressed: checking || dl.isActive
                      ? null
                      : () => unawaited(_handleManualCheck(context)),
                  child: checking
                      ? const SizedBox.square(
                          dimension: 14,
                          child: CircularProgressIndicator(strokeWidth: 2),
                        )
                      : Text(
                          context.tr(
                            'Check for updates',
                            'Vérifier les mises à jour',
                          ),
                          style: const TextStyle(fontSize: 12),
                        ),
                ),
                OutlinedButton.icon(
                  key: const Key('engine_patch_log_btn'),
                  style: OutlinedButton.styleFrom(
                    visualDensity: VisualDensity.compact,
                    padding: const EdgeInsets.symmetric(
                      horizontal: 12,
                      vertical: 8,
                    ),
                  ),
                  onPressed: () {
                    HapticFeedback.selectionClick();
                    unawaited(showPatchLogSheet(context, viewModel));
                  },
                  icon: const Icon(Icons.history_rounded, size: 15),
                  label: Text(
                    context.tr('Patch notes', 'Notes de version'),
                    style: const TextStyle(fontSize: 12),
                  ),
                ),
              ],
            ),
            if (hasUpdate) ...[
              const SizedBox(height: 10),
              Container(
                padding: const EdgeInsets.all(10),
                decoration: BoxDecoration(
                  color: qc?.surfaceMuted ?? theme.colorScheme.surfaceContainer,
                  borderRadius: BorderRadius.circular(11),
                  border: Border.all(
                    color: accent.withValues(alpha: isDark ? 0.45 : 0.35),
                  ),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    Wrap(
                      spacing: 6,
                      runSpacing: 6,
                      crossAxisAlignment: WrapCrossAlignment.center,
                      children: [
                        _MonoPill(
                          icon: Icons.new_releases_outlined,
                          label: info!.latestVersionTag,
                          tint: accentText,
                          borderColor: accent.withValues(alpha: 0.45),
                        ),
                        if (sizeLabel.isNotEmpty)
                          _MonoPill(
                            icon: Icons.inventory_2_outlined,
                            label: sizeLabel,
                            tint: theme.colorScheme.onSurface,
                            borderColor: qc?.border ?? theme.dividerColor,
                          ),
                        if (info.hasVerifiedChecksum)
                          _MonoPill(
                            icon: Icons.verified_user_outlined,
                            label: context.tr(
                              'SHA-256 verified',
                              'SHA-256 vérifié',
                            ),
                            tint: accentText,
                            borderColor: accent.withValues(alpha: 0.45),
                          ),
                      ],
                    ),
                    if (notesPreview.isNotEmpty) ...[
                      const SizedBox(height: 8),
                      Text(
                        notesPreview,
                        maxLines: 4,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.bodySmall?.copyWith(
                          height: 1.4,
                          color: theme.colorScheme.onSurface,
                        ),
                      ),
                    ],
                    if (dl.phase != AppUpdateDownloadPhase.idle) ...[
                      const SizedBox(height: 10),
                      _UpdateDownloadProgressBlock(
                        state: dl,
                        lang: lang,
                        accent: accent,
                        accentText: accentText,
                        onCancel: () =>
                            unawaited(viewModel.cancelAppUpdateDownload()),
                      ),
                    ],
                    const SizedBox(height: 10),
                    Wrap(
                      spacing: 8,
                      runSpacing: 8,
                      children: [
                        if (canDirectInstall)
                          FilledButton.icon(
                            key: const Key('engine_install_update_btn'),
                            style: FilledButton.styleFrom(
                              backgroundColor: _kForestGreenLight,
                              foregroundColor: Colors.white,
                              visualDensity: VisualDensity.compact,
                            ),
                            onPressed: dl.isActive
                                ? null
                                : () => unawaited(
                                    viewModel.downloadAndInstallAppUpdate(),
                                  ),
                            icon: Icon(
                              dl.phase ==
                                      AppUpdateDownloadPhase.permissionRequired
                                  ? Icons.install_mobile_rounded
                                  : Icons.download_rounded,
                              size: 16,
                            ),
                            label: Text(
                              dl.phase ==
                                      AppUpdateDownloadPhase.permissionRequired
                                  ? context.tr(
                                      'Install verified APK',
                                      'Installer l’APK vérifié',
                                    )
                                  : context.tr(
                                      'Download & Install APK',
                                      'Télécharger et installer l’APK',
                                    ),
                              style: const TextStyle(fontSize: 12),
                            ),
                          )
                        else
                          FilledButton.icon(
                            key: const Key('engine_open_release_btn'),
                            style: FilledButton.styleFrom(
                              backgroundColor: _kForestGreenLight,
                              foregroundColor: Colors.white,
                              visualDensity: VisualDensity.compact,
                            ),
                            onPressed: () => unawaited(
                              viewModel.openAppUpdateReleasePage(),
                            ),
                            icon: const Icon(
                              Icons.open_in_new_rounded,
                              size: 16,
                            ),
                            label: Text(
                              context.tr(
                                'Open GitHub Release',
                                'Ouvrir la release GitHub',
                              ),
                              style: const TextStyle(fontSize: 12),
                            ),
                          ),
                        OutlinedButton.icon(
                          key: const Key('engine_view_release_btn'),
                          style: OutlinedButton.styleFrom(
                            visualDensity: VisualDensity.compact,
                          ),
                          onPressed: () =>
                              unawaited(viewModel.openAppUpdateReleasePage()),
                          icon: const Icon(Icons.open_in_new_rounded, size: 15),
                          label: Text(
                            context.tr('View Release', 'Voir la release'),
                            style: const TextStyle(fontSize: 12),
                          ),
                        ),
                      ],
                    ),
                  ],
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

class _UpdateDownloadProgressBlock extends StatelessWidget {
  const _UpdateDownloadProgressBlock({
    required this.state,
    required this.lang,
    required this.accent,
    required this.accentText,
    required this.onCancel,
  });

  final AppUpdateDownloadState state;
  final AppLanguage lang;
  final Color accent;
  final Color accentText;
  final VoidCallback onCancel;

  @override
  Widget build(BuildContext context) {
    if (state.phase == AppUpdateDownloadPhase.idle) {
      return const SizedBox.shrink();
    }
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>();

    if (state.isActive) {
      final pct = (state.fraction * 100).round();
      final dlSize = _formatApkSize(state.downloadedBytes, lang);
      final totSize = _formatApkSize(state.totalBytes, lang);
      final statusLine = state.phase == AppUpdateDownloadPhase.verifying
          ? context.tr(
              'Verifying SHA-256 signature...',
              'Vérification de la somme SHA-256...',
            )
          : (totSize.isNotEmpty
                ? '${context.tr('Downloading APK', 'Téléchargement APK')} · $pct% ($dlSize / $totSize)'
                : context.tr(
                    'Downloading APK ($dlSize)...',
                    'Téléchargement APK ($dlSize)...',
                  ));

      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          ClipRRect(
            borderRadius: BorderRadius.circular(99),
            child: LinearProgressIndicator(
              value: state.phase == AppUpdateDownloadPhase.verifying
                  ? null
                  : (state.totalBytes > 0 ? state.fraction : null),
              minHeight: 5,
              color: accent,
              backgroundColor: qc?.border ?? theme.dividerColor,
            ),
          ),
          const SizedBox(height: 6),
          Row(
            children: [
              Expanded(
                child: Text(
                  statusLine,
                  style: TextStyle(
                    fontFamily: 'monospace',
                    fontSize: 11.5,
                    color: qc?.mutedText ?? theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ),
              if (state.phase == AppUpdateDownloadPhase.downloading)
                TextButton(
                  style: TextButton.styleFrom(
                    visualDensity: VisualDensity.compact,
                    padding: const EdgeInsets.symmetric(horizontal: 8),
                  ),
                  onPressed: onCancel,
                  child: Text(context.tr('Cancel', 'Annuler')),
                ),
            ],
          ),
        ],
      );
    }

    final isErr = state.phase == AppUpdateDownloadPhase.error;
    final isPerm = state.phase == AppUpdateDownloadPhase.permissionRequired;
    final tint = isErr
        ? theme.colorScheme.error
        : isPerm
        ? (qc?.warn ?? theme.colorScheme.secondary)
        : accentText;
    final text = state.message?.trim().isNotEmpty == true
        ? state.message!
        : isPerm
        ? context.tr(
            'Allow installs from Tarkh in Android settings, then tap Install again.',
            'Autorisez les installations depuis Tarkh dans Android, puis touchez Installer.',
          )
        : context.tr('Android installer opened.', 'Installateur Android ouvert.');

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
      decoration: BoxDecoration(
        color: tint.withValues(alpha: 0.10),
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: tint.withValues(alpha: 0.40)),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Icon(
            isErr
                ? Icons.error_outline_rounded
                : isPerm
                ? Icons.admin_panel_settings_outlined
                : Icons.check_circle_outline_rounded,
            size: 16,
            color: tint,
          ),
          const SizedBox(width: 8),
          Expanded(
            child: Text(
              text,
              style: TextStyle(
                fontSize: 12,
                fontWeight: FontWeight.w500,
                color: theme.colorScheme.onSurface,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _MonoPill extends StatelessWidget {
  const _MonoPill({
    required this.icon,
    required this.label,
    required this.tint,
    required this.borderColor,
  });

  final IconData icon;
  final String label;
  final Color tint;
  final Color borderColor;

  @override
  Widget build(BuildContext context) {
    final qc = Theme.of(context).extension<QuantaColors>();
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
      decoration: BoxDecoration(
        color: qc?.surfaceElevated ?? Theme.of(context).colorScheme.surface,
        borderRadius: BorderRadius.circular(99),
        border: Border.all(color: borderColor),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(icon, size: 13, color: tint),
          const SizedBox(width: 4),
          Flexible(
            child: Text(
              label,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                fontFamily: 'monospace',
                fontSize: 11.5,
                fontWeight: FontWeight.w600,
                color: tint,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

/// Opens the Swiss-Monochrome offline-first + live-refreshing In-App Patch Log
/// / Release History bottom sheet (`v2.4.1` down to `v1.0.0`, plus newer live
/// releases from GitHub Releases).
Future<void> showPatchLogSheet(
  BuildContext context,
  ChatViewModel viewModel,
) {
  return showQuantaModalSheet<void>(
    context: context,
    builder: (ctx) => _PatchLogModalSheet(viewModel: viewModel),
  );
}

class _PatchLogModalSheet extends StatefulWidget {
  const _PatchLogModalSheet({required this.viewModel});

  final ChatViewModel viewModel;

  @override
  State<_PatchLogModalSheet> createState() => _PatchLogModalSheetState();
}

class _PatchLogModalSheetState extends State<_PatchLogModalSheet> {
  @override
  void initState() {
    super.initState();
    Future<void>.microtask(() {
      if (mounted) {
        unawaited(widget.viewModel.loadReleaseHistory());
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    final screenHeight = MediaQuery.sizeOf(context).height;
    return SafeArea(
      top: false,
      child: ConstrainedBox(
        constraints: BoxConstraints(maxHeight: screenHeight * 0.86),
        child: ListenableBuilder(
          listenable: widget.viewModel,
          builder: (context, _) {
            final theme = Theme.of(context);
            final qc = theme.extension<QuantaColors>();
            final isDark = theme.brightness == Brightness.dark;
            final accent = isDark ? _kForestGreenDark : _kForestGreenLight;
            final entries = widget.viewModel.releaseHistory;
            final isLoading = widget.viewModel.isLoadingReleaseHistory;
            final installed = widget.viewModel.appVersion;

            return Column(
              key: const Key('patch_log_modal_sheet'),
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Padding(
                  padding: const EdgeInsets.fromLTRB(18, 4, 18, 10),
                  child: QuantaSheetHeader(
                    title: context.tr('Patch notes', 'Notes de version'),
                    subtitle: context.tr(
                      'Installed: v$installed · ${entries.length} releases',
                      'Installée : v$installed · ${entries.length} versions',
                    ),
                    closeTooltip: context.tr('Close', 'Fermer'),
                    trailing: Tooltip(
                      message: context.tr(
                        'Refresh from GitHub',
                        'Actualiser depuis GitHub',
                      ),
                      child: SizedBox(
                        width: 44,
                        height: 44,
                        child: IconButton(
                          key: const Key('patch_log_refresh_btn'),
                          padding: EdgeInsets.zero,
                          onPressed: isLoading
                              ? null
                              : () {
                                  HapticFeedback.selectionClick();
                                  unawaited(
                                    widget.viewModel.loadReleaseHistory(
                                      forceRefresh: true,
                                    ),
                                  );
                                },
                          icon: isLoading
                              ? SizedBox.square(
                                  dimension: 16,
                                  child: CircularProgressIndicator(
                                    strokeWidth: 2,
                                    color: accent,
                                  ),
                                )
                              : Container(
                                  width: 32,
                                  height: 32,
                                  decoration: BoxDecoration(
                                    color: qc?.surfaceMuted ??
                                        theme.colorScheme.surfaceContainer,
                                    shape: BoxShape.circle,
                                    border: Border.all(
                                      color: (qc?.border ?? theme.dividerColor)
                                          .withValues(alpha: 0.7),
                                    ),
                                  ),
                                  child: Icon(
                                    Icons.refresh_rounded,
                                    size: 17,
                                    color: qc?.mutedText ??
                                        theme.colorScheme.onSurfaceVariant,
                                  ),
                                ),
                        ),
                      ),
                    ),
                  ),
                ),
                if (isLoading)
                  LinearProgressIndicator(
                    minHeight: 2,
                    color: accent,
                    backgroundColor: qc?.border ?? theme.dividerColor,
                  )
                else
                  Divider(
                    height: 1,
                    color: qc?.border ?? theme.dividerColor,
                  ),
                Flexible(
                  child: ListView.separated(
                    key: const Key('patch_log_list'),
                    padding: const EdgeInsets.fromLTRB(16, 12, 16, 20),
                    itemCount: entries.length,
                    separatorBuilder: (_, _) => const SizedBox(height: 10),
                    itemBuilder: (context, index) {
                      final entry = entries[index];
                      return _ReleasePatchCard(
                        entry: entry,
                        installedVersion: installed,
                        onOpenRelease: () => unawaited(
                          widget.viewModel.openReleaseNotesUrl(
                            entry.releaseUrl,
                          ),
                        ),
                      );
                    },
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

class _ReleasePatchCard extends StatelessWidget {
  const _ReleasePatchCard({
    required this.entry,
    required this.installedVersion,
    required this.onOpenRelease,
  });

  final ReleasePatchEntry entry;
  final String installedVersion;
  final VoidCallback onOpenRelease;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>();
    final isDark = theme.brightness == Brightness.dark;
    final accent = isDark ? _kForestGreenDark : _kForestGreenLight;
    final accentText = qc?.okBright ?? accent;

    final isFrench = context.appLanguage == AppLanguage.fr;
    final displayTitle = entry.localizedTitle(isFrench: isFrench);
    final displayHighlights = entry.localizedHighlights(isFrench: isFrench);

    final isCurrent = entry.isSameVersionAs(installedVersion);
    final isNew = !isCurrent && entry.isNewerThan(installedVersion);
    final isHighlighted = isCurrent || isNew;

    final cardBg = isDark
        ? const Color(0xFF18181B)
        : (qc?.surfaceElevated ?? const Color(0xFFFFFFFF));
    final borderColor = isHighlighted
        ? accent.withValues(alpha: isDark ? 0.55 : 0.42)
        : (qc?.border ?? theme.dividerColor);
    final mutedText = qc?.mutedText ?? theme.colorScheme.onSurfaceVariant;

    return Container(
      key: Key('patch_log_card_${entry.normalizedVersion}'),
      padding: const EdgeInsets.fromLTRB(13, 11, 13, 12),
      decoration: BoxDecoration(
        color: cardBg,
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: borderColor),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            crossAxisAlignment: CrossAxisAlignment.center,
            children: [
              Expanded(
                child: Wrap(
                  spacing: 6,
                  runSpacing: 6,
                  crossAxisAlignment: WrapCrossAlignment.center,
                  children: [
                    Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 8,
                        vertical: 3,
                      ),
                      decoration: BoxDecoration(
                        color: isHighlighted
                            ? accent.withValues(alpha: isDark ? 0.22 : 0.12)
                            : (qc?.surfaceMuted ??
                                theme.colorScheme.surfaceContainer),
                        borderRadius: BorderRadius.circular(99),
                        border: Border.all(
                          color: isHighlighted
                              ? accent.withValues(alpha: 0.45)
                              : (qc?.border ?? theme.dividerColor),
                        ),
                      ),
                      child: Text(
                        entry.versionTag,
                        style: TextStyle(
                          fontFamily: 'monospace',
                          fontSize: 11.5,
                          fontWeight: FontWeight.w700,
                          color: isHighlighted
                              ? accentText
                              : theme.colorScheme.onSurface,
                        ),
                      ),
                    ),
                    if (isCurrent)
                      Container(
                        key: const Key('patch_log_current_pill'),
                        padding: const EdgeInsets.symmetric(
                          horizontal: 8,
                          vertical: 3,
                        ),
                        decoration: BoxDecoration(
                          color: _kForestGreenLight,
                          borderRadius: BorderRadius.circular(99),
                        ),
                        child: Text(
                          context.tr('Current', 'Installée'),
                          style: const TextStyle(
                            fontSize: 11,
                            fontWeight: FontWeight.w700,
                            color: Colors.white,
                          ),
                        ),
                      )
                    else if (isNew)
                      Container(
                        key: Key('patch_log_new_pill_${entry.normalizedVersion}'),
                        padding: const EdgeInsets.symmetric(
                          horizontal: 8,
                          vertical: 3,
                        ),
                        decoration: BoxDecoration(
                          color: _kForestGreenLight,
                          borderRadius: BorderRadius.circular(99),
                        ),
                        child: Text(
                          context.tr('New', 'Nouveau'),
                          style: const TextStyle(
                            fontSize: 11,
                            fontWeight: FontWeight.w700,
                            color: Colors.white,
                          ),
                        ),
                      ),
                    if (entry.date.isNotEmpty)
                      Text(
                        entry.date,
                        style: TextStyle(
                          fontFamily: 'monospace',
                          fontSize: 11.5,
                          color: mutedText,
                        ),
                      ),
                  ],
                ),
              ),
              if (entry.releaseUrl.isNotEmpty) ...[
                const SizedBox(width: 6),
                Material(
                  color: Colors.transparent,
                  child: InkWell(
                    key: Key('patch_log_github_${entry.normalizedVersion}'),
                    borderRadius: BorderRadius.circular(8),
                    onTap: () {
                      HapticFeedback.selectionClick();
                      onOpenRelease();
                    },
                    child: Padding(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 6,
                        vertical: 4,
                      ),
                      child: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Text(
                            'GitHub',
                            style: TextStyle(
                              fontSize: 11.5,
                              fontWeight: FontWeight.w600,
                              color: mutedText,
                            ),
                          ),
                          const SizedBox(width: 3),
                          Icon(
                            Icons.open_in_new_rounded,
                            size: 13,
                            color: mutedText,
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ],
            ],
          ),
          const SizedBox(height: 8),
          Text(
            displayTitle,
            style: TextStyle(
              fontSize: 13.5,
              fontWeight: FontWeight.w700,
              height: 1.32,
              color: theme.colorScheme.onSurface,
            ),
          ),
          if (displayHighlights.isNotEmpty) ...[
            const SizedBox(height: 6),
            for (final bullet in displayHighlights)
              Padding(
                padding: const EdgeInsets.only(top: 4),
                child: Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Padding(
                      padding: const EdgeInsets.only(top: 6),
                      child: Container(
                        width: 4.5,
                        height: 4.5,
                        decoration: BoxDecoration(
                          color: isHighlighted ? accentText : mutedText,
                          shape: BoxShape.circle,
                        ),
                      ),
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        bullet,
                        style: theme.textTheme.bodySmall?.copyWith(
                          fontSize: 12.5,
                          height: 1.42,
                          color: theme.colorScheme.onSurface.withValues(
                            alpha: 0.9,
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
          ],
        ],
      ),
    );
  }
}
