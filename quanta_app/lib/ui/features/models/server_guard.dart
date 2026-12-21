import 'dart:async';

import 'package:material_ui/material_ui.dart';

import '../../../data/services/native_engine.dart';
import '../../../domain/models/app_language.dart';
import '../../core/quanta_theme.dart';
import '../chat/chat_view_model.dart';

/// Asks explicit user confirmation before exposing Tarkh's OpenAI-compatible
/// API on the local Wi-Fi / LAN network (`0.0.0.0:<port>`).
Future<bool> confirmEnableWifiLanDialog(
  BuildContext context, {
  required int port,
  String? lanIp,
}) async {
  final targetEndpoint = (lanIp != null && lanIp.trim().isNotEmpty)
      ? 'http://${lanIp.trim()}:$port/v1'
      : 'http://<phone-lan-ip>:$port/v1';

  final confirmed = await showDialog<bool>(
    context: context,
    barrierDismissible: true,
    builder: (ctx) {
      final theme = Theme.of(ctx);
      final qc = theme.extension<QuantaColors>();
      final warnColor = qc?.warn ?? theme.colorScheme.error;
      return AlertDialog(
        key: const Key('wifi_lan_security_dialog'),
        icon: Icon(Icons.shield_outlined, color: warnColor, size: 28),
        title: Text(
          ctx.tr(
            'Enable Wi-Fi / LAN API access?',
            'Activer l’accès API Wi-Fi / LAN ?',
          ),
        ),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              ctx.tr(
                'Tarkh will bind its local API gateway to 0.0.0.0:$port so devices on the same Wi-Fi or LAN network can reach $targetEndpoint.',
                'Tarkh écoutera sur 0.0.0.0:$port afin que les appareils du même réseau Wi-Fi ou LAN puissent joindre $targetEndpoint.',
              ),
              style: theme.textTheme.bodyMedium?.copyWith(height: 1.4),
            ),
            const SizedBox(height: 10),
            Text(
              ctx.tr(
                '• Every non-loopback LAN request requires a valid Authorization: Bearer token.',
                '• Chaque requête LAN hors boucle locale exige un jeton Authorization: Bearer valide.',
              ),
              style: theme.textTheme.bodySmall?.copyWith(height: 1.4),
            ),
            const SizedBox(height: 4),
            Text(
              ctx.tr(
                '• Other devices on this Wi-Fi network can reach the port unless you also configure an IP allowlist.',
                '• Les autres appareils de ce réseau Wi-Fi peuvent joindre le port, sauf si vous ajoutez une liste blanche IP.',
              ),
              style: theme.textTheme.bodySmall?.copyWith(height: 1.4),
            ),
            const SizedBox(height: 4),
            Text(
              ctx.tr(
                '• LAN traffic uses plain HTTP. Do not expose this port directly to the public internet without HTTPS or a reverse proxy.',
                '• Le trafic LAN utilise HTTP en clair. N’exposez jamais ce port sur Internet sans HTTPS ni proxy inverse.',
              ),
              style: theme.textTheme.bodySmall?.copyWith(
                height: 1.4,
                fontWeight: FontWeight.w600,
              ),
            ),
          ],
        ),
        actions: [
          TextButton(
            key: const Key('wifi_lan_security_cancel_btn'),
            onPressed: () => Navigator.of(ctx).pop(false),
            child: Text(ctx.tr('Cancel', 'Annuler')),
          ),
          FilledButton(
            key: const Key('wifi_lan_security_confirm_btn'),
            onPressed: () => Navigator.of(ctx).pop(true),
            child: Text(
              ctx.tr('Enable LAN access', 'Activer l’accès LAN'),
            ),
          ),
        ],
      );
    },
  );
  return confirmed == true;
}

/// Asks explicit user confirmation before stopping the active local Tarkh server
/// (and disconnecting paired USB-C / Bluetooth clients).
///
/// When [allowKeepInBackground] is true (e.g. Android Back button), offers a
/// primary action to keep the server running in the background via
/// `moveTaskToBack(true)` so locking or leaving the app never kills inference.
Future<bool> confirmStopServerDialog(
  BuildContext context,
  ChatViewModel vm, {
  bool allowKeepInBackground = false,
}) async {
  if (!vm.hasActiveServerToProtect) return true;
  final modelName = vm.announcedModel.trim().isNotEmpty
      ? vm.announcedModel.trim()
      : 'Tarkh';
  final pairedCount = vm.remoteBridge.pairedClientsCount;
  final port = vm.remoteBridge.usbPort > 0 ? vm.remoteBridge.usbPort : 8080;
  final lanOn = vm.remoteBridge.wifiEnabled;
  final lanPort = vm.remoteBridge.effectiveLanPort;
  final lanLabel = vm.remoteBridge.wifiHost ?? vm.remoteBridge.lanIp ?? '0.0.0.0';

  final bodyText = lanOn
      ? context.tr(
          '$modelName is serving on Wi-Fi / LAN ($lanLabel:$lanPort) and local :$port. '
          'Stopping the server will disconnect active LAN / USB-C clients and free model RAM.',
          '$modelName est actif en Wi-Fi / LAN ($lanLabel:$lanPort) et local :$port. '
          'Couper le serveur déconnectera les clients LAN / USB-C actifs et libérera la RAM du modèle.',
        )
      : pairedCount > 0
      ? context.tr(
          '$modelName is running on :$port with $pairedCount paired PC(s). '
          'Stopping the server will disconnect active coding tools (Pi, OpenCode, Tarkh Desktop) and free model RAM.',
          '$modelName tourne sur :$port avec $pairedCount PC appairé(s). '
          'Couper le serveur déconnectera vos outils actifs (Pi, OpenCode, Tarkh Desktop) et libérera la RAM du modèle.',
        )
      : context.tr(
          '$modelName is running as a local server on :$port. '
          'Stopping it will unload the model and close local USB-C / Bluetooth connections.',
          '$modelName tourne en serveur local sur :$port. '
          'Le couper déchargera le modèle et fermera les connexions USB-C / Bluetooth.',
        );

  final decision = await showDialog<_StopServerChoice>(
    context: context,
    barrierDismissible: true,
    builder: (ctx) {
      final theme = Theme.of(ctx);
      final scheme = theme.colorScheme;
      return AlertDialog(
        key: const Key('confirm_stop_server_dialog'),
        icon: Icon(
          Icons.power_settings_new_rounded,
          color: scheme.error,
          size: 28,
        ),
        title: Text(
          allowKeepInBackground
              ? ctx.tr('Tarkh server is active', 'Serveur Tarkh actif')
              : ctx.tr('Stop the server?', 'Couper le serveur ?'),
        ),
        content: Text(
          bodyText,
          style: theme.textTheme.bodyMedium?.copyWith(height: 1.45),
        ),
        actions: [
          if (allowKeepInBackground)
            TextButton(
              key: const Key('confirm_stop_server_cancel_btn'),
              onPressed: () => Navigator.of(ctx).pop(_StopServerChoice.cancel),
              child: Text(ctx.tr('Cancel', 'Annuler')),
            ),
          if (!allowKeepInBackground)
            TextButton(
              key: const Key('confirm_stop_server_keep_btn'),
              onPressed: () => Navigator.of(ctx).pop(_StopServerChoice.keep),
              child: Text(ctx.tr('Keep running', 'Garder actif')),
            ),
          TextButton(
            key: const Key('confirm_stop_server_confirm_btn'),
            style: TextButton.styleFrom(foregroundColor: scheme.error),
            onPressed: () => Navigator.of(ctx).pop(_StopServerChoice.stop),
            child: Text(ctx.tr('Stop server', 'Couper le serveur')),
          ),
          if (allowKeepInBackground)
            FilledButton(
              key: const Key('confirm_stop_server_keep_btn'),
              onPressed: () =>
                  Navigator.of(ctx).pop(_StopServerChoice.keepInBackground),
              child: Text(
                ctx.tr('Keep active (background)', 'Garder actif (arrière-plan)'),
              ),
            ),
        ],
      );
    },
  );

  if (decision == _StopServerChoice.keepInBackground) {
    unawaited(NativeEngine.moveToBackground().catchError((Object _) => false));
    return false;
  }
  return decision == _StopServerChoice.stop;
}

enum _StopServerChoice { cancel, keep, keepInBackground, stop }

/// Fullscreen pure-#000000 OLED server lock shield.
///
/// Turns OLED pixels completely off (~0.1 W) with minimum backlight while
/// keeping Android's window active in `cpuset:/top-app` (all 8 cores incl.
/// Cortex-X4 + full UFS I/O), preventing accidental touches and requiring
/// explicit confirmation before stopping the server.
class OledServerLockOverlay extends StatefulWidget {
  const OledServerLockOverlay({
    super.key,
    required this.viewModel,
    required this.onRequestStopServer,
  });

  final ChatViewModel viewModel;
  final VoidCallback onRequestStopServer;

  @override
  State<OledServerLockOverlay> createState() => _OledServerLockOverlayState();
}

class _OledServerLockOverlayState extends State<OledServerLockOverlay> {
  Timer? _shiftTimer;
  int _shiftStep = 0;

  // Subtle vertical drift every 60s to avoid OLED burn-in during multi-hour coding.
  static const _alignments = <Alignment>[
    Alignment(0, -0.06),
    Alignment(0, 0.0),
    Alignment(0, 0.06),
    Alignment(0, 0.0),
  ];

  @override
  void initState() {
    super.initState();
    _shiftTimer = Timer.periodic(const Duration(seconds: 60), (_) {
      if (!mounted) return;
      setState(() => _shiftStep = (_shiftStep + 1) % _alignments.length);
    });
  }

  @override
  void dispose() {
    _shiftTimer?.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final vm = widget.viewModel;
    final modelName = vm.announcedModel.trim().isNotEmpty
        ? vm.announcedModel.trim()
        : 'Tarkh';
    final port = vm.remoteBridge.usbPort > 0 ? vm.remoteBridge.usbPort : 8080;
    final paired = vm.remoteBridge.pairedClientsCount;
    final lanOn = vm.remoteBridge.wifiEnabled;
    final lanHost = vm.remoteBridge.wifiHost ?? vm.remoteBridge.lanIp ?? '0.0.0.0';
    final lanPort = vm.remoteBridge.effectiveLanPort;
    const dimText = Color(0xFF71717A);
    const subtleText = Color(0xFF52525B);
    const emeraldDim = Color(0xFF10B981);

    return Positioned.fill(
      child: Material(
        key: const Key('oled_server_lock_overlay'),
        color: Colors.black,
        child: SafeArea(
          child: AnimatedAlign(
            duration: const Duration(milliseconds: 900),
            curve: Curves.easeInOut,
            alignment: _alignments[_shiftStep],
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 28, vertical: 24),
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 360),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Row(
                      mainAxisAlignment: MainAxisAlignment.center,
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Container(
                          width: 8,
                          height: 8,
                          decoration: const BoxDecoration(
                            color: emeraldDim,
                            shape: BoxShape.circle,
                          ),
                        ),
                        const SizedBox(width: 8),
                        Flexible(
                          child: Text(
                            context.tr(
                              'Server locked · full speed',
                              'Serveur verrouillé · pleine vitesse',
                            ),
                            textAlign: TextAlign.center,
                            overflow: TextOverflow.ellipsis,
                            style: const TextStyle(
                              color: Color(0xFFA1A1AA),
                              fontSize: 14,
                              fontWeight: FontWeight.w600,
                              letterSpacing: 0.2,
                            ),
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 10),
                    Text(
                      modelName,
                      textAlign: TextAlign.center,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                        color: dimText,
                        fontSize: 13,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                    const SizedBox(height: 6),
                    Text(
                      lanOn
                          ? context.tr(
                              'LAN $lanHost:$lanPort · OLED black · CPU unlocked',
                              'LAN $lanHost:$lanPort · OLED noir · CPU pleine vitesse',
                            )
                          : paired > 0
                          ? context.tr(
                              'USB-C :$port · $paired paired PC(s) · OLED black',
                              'USB-C :$port · $paired PC appairé(s) · OLED noir',
                            )
                          : context.tr(
                              'USB-C :$port · OLED black · CPU unlocked',
                              'USB-C :$port · OLED noir · CPU pleine vitesse',
                            ),
                      textAlign: TextAlign.center,
                      style: const TextStyle(
                        color: subtleText,
                        fontSize: 12,
                      ),
                    ),
                    const SizedBox(height: 28),
                    SizedBox(
                      width: double.infinity,
                      child: OutlinedButton.icon(
                        key: const Key('oled_lock_unlock_btn'),
                        style: OutlinedButton.styleFrom(
                          foregroundColor: const Color(0xFFD4D4D8),
                          side: const BorderSide(color: Color(0xFF27272A)),
                          padding: const EdgeInsets.symmetric(vertical: 14),
                        ),
                        onPressed: () => vm.setOledServerLock(false),
                        icon: const Icon(Icons.lock_open_rounded, size: 18),
                        label: Text(
                          context.tr('Unlock screen', 'Déverrouiller l’écran'),
                        ),
                      ),
                    ),
                    const SizedBox(height: 12),
                    TextButton.icon(
                      key: const Key('oled_lock_stop_btn'),
                      style: TextButton.styleFrom(
                        foregroundColor: const Color(0xFFEF4444),
                      ),
                      onPressed: widget.onRequestStopServer,
                      icon: const Icon(
                        Icons.power_settings_new_rounded,
                        size: 16,
                      ),
                      label: Text(
                        context.tr('Stop server', 'Couper le serveur'),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}
