import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../data/services/native_engine.dart';
import '../../../domain/models/app_language.dart';
import '../../../domain/models/lan_access_config.dart';
import '../../../domain/models/peer_pairing.dart';
import '../../core/qr_code_view.dart';
import '../../core/quanta_motion.dart';
import '../../core/quanta_theme.dart';
import '../chat/chat_view_model.dart';
import 'qr_scan_page.dart';
import 'server_guard.dart';

/// Tactile Swiss-Monochrome swipe-left track (Phone on right -> Tablet/Web on left).
/// Supports BOTH fluid drag-left gesture (with spring bounce-back) AND 1-tap fallback.
class TarkhSwipeHandoffTrack extends StatefulWidget {
  const TarkhSwipeHandoffTrack({
    super.key,
    required this.label,
    required this.onTrigger,
    this.compact = false,
    this.busy = false,
  });

  final String label;
  final VoidCallback onTrigger;
  final bool compact;
  final bool busy;

  @override
  State<TarkhSwipeHandoffTrack> createState() => _TarkhSwipeHandoffTrackState();
}

class _TarkhSwipeHandoffTrackState extends State<TarkhSwipeHandoffTrack> {
  double _progress = 0.0; // 0 = resting on right, 1 = swiped all the way left
  bool _dragging = false;
  bool _fired = false;

  void _onDragStart(DragStartDetails details) {
    if (widget.busy) return;
    setState(() {
      _dragging = true;
      _fired = false;
    });
  }

  void _onDragUpdate(DragUpdateDetails details, double maxDrag) {
    if (widget.busy || maxDrag <= 1) return;
    final delta = -details.delta.dx / maxDrag; // dragging LEFT increases progress
    setState(() {
      _dragging = true;
      _progress = (_progress + delta).clamp(0.0, 1.0);
    });
    if (!_fired && _progress >= 0.58) {
      _fired = true;
      HapticFeedback.mediumImpact();
      widget.onTrigger();
    }
  }

  void _onDragEnd(DragEndDetails details) {
    final shouldFlick =
        !widget.busy && !_fired && (details.primaryVelocity ?? 0) < -420;
    if (shouldFlick) {
      _fired = true;
      HapticFeedback.mediumImpact();
      widget.onTrigger();
    }
    setState(() {
      _dragging = false;
      _progress = 0.0;
      _fired = false;
    });
  }

  void _onDragCancel() {
    setState(() {
      _dragging = false;
      _progress = 0.0;
      _fired = false;
    });
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>();
    final isDark = theme.brightness == Brightness.dark;
    final emerald = qc?.okBright ?? theme.colorScheme.primary;
    final reduceMotion = MediaQuery.maybeDisableAnimationsOf(context) ?? false;
    final h = widget.compact ? 38.0 : 48.0;
    final knobSize = widget.compact ? 30.0 : 38.0;

    return LayoutBuilder(
      builder: (context, constraints) {
        final width = constraints.maxWidth.isFinite ? constraints.maxWidth : 280.0;
        final maxDrag = (width - knobSize - 8).clamp(24.0, 600.0);
        final rightInset = 4.0 + (_progress * maxDrag);

        return Semantics(
          button: true,
          label: widget.label,
          child: GestureDetector(
            onTap: widget.busy
                ? null
                : () {
                    HapticFeedback.mediumImpact();
                    widget.onTrigger();
                  },
            onHorizontalDragStart: _onDragStart,
            onHorizontalDragUpdate: (d) => _onDragUpdate(d, maxDrag),
            onHorizontalDragEnd: _onDragEnd,
            onHorizontalDragCancel: _onDragCancel,
            child: AnimatedContainer(
              duration: (_dragging || reduceMotion)
                  ? Duration.zero
                  : const Duration(milliseconds: 180),
              curve: Curves.easeOutCubic,
              height: h,
              decoration: BoxDecoration(
                color: Color.lerp(
                  qc?.surfaceMuted ?? theme.colorScheme.surfaceContainer,
                  emerald.withValues(alpha: isDark ? 0.24 : 0.16),
                  _progress,
                ),
                borderRadius: BorderRadius.circular(999),
                border: Border.all(
                  color: Color.lerp(
                    theme.dividerColor.withValues(alpha: 0.75),
                    emerald,
                    _progress,
                  )!,
                ),
              ),
              child: Stack(
                alignment: Alignment.center,
                children: [
                  Padding(
                    padding: EdgeInsets.only(left: 16, right: knobSize + 14),
                    child: Row(
                      mainAxisAlignment: MainAxisAlignment.center,
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Icon(
                          Icons.west_rounded,
                          size: widget.compact ? 14 : 16,
                          color: _progress > 0.35
                              ? emerald
                              : theme.colorScheme.onSurface.withValues(
                                  alpha: 0.72,
                                ),
                        ),
                        const SizedBox(width: 6),
                        Flexible(
                          child: Text(
                            widget.label,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                              fontSize: widget.compact ? 12 : 13,
                              fontWeight: FontWeight.w600,
                              letterSpacing: -0.1,
                              color: theme.colorScheme.onSurface.withValues(
                                alpha: (1.0 - _progress * 0.45).clamp(0.4, 1.0),
                              ),
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                  AnimatedPositioned(
                    duration: (_dragging || reduceMotion)
                        ? Duration.zero
                        : const Duration(milliseconds: 240),
                    curve: QuantaMotion.spring,
                    right: rightInset,
                    child: Container(
                      width: knobSize,
                      height: knobSize,
                      decoration: BoxDecoration(
                        color: _progress > 0.45
                            ? emerald
                            : theme.colorScheme.onSurface,
                        shape: BoxShape.circle,
                      ),
                      alignment: Alignment.center,
                      child: widget.busy
                          ? SizedBox.square(
                              dimension: 14,
                              child: CircularProgressIndicator(
                                strokeWidth: 2,
                                color: theme.colorScheme.surface,
                              ),
                            )
                          : Icon(
                              Icons.send_to_mobile_rounded,
                              size: widget.compact ? 15 : 18,
                              color: theme.colorScheme.surface,
                            ),
                    ),
                  ),
                ],
              ),
            ),
          ),
        );
      },
    );
  }
}

/// Unified 1-tap Continuity Hub: cleanly switch this device between
/// Host (Phone Server + QR/Web/BT pairing) and Client (connect to another Tarkh device).
class HandoffSheet extends StatefulWidget {
  const HandoffSheet({
    super.key,
    required this.viewModel,
    this.onTriggerSendMotion,
    this.onOpenModels,
  });

  final ChatViewModel viewModel;
  final Future<void> Function(SavedPeer? target)? onTriggerSendMotion;
  final VoidCallback? onOpenModels;

  @override
  State<HandoffSheet> createState() => _HandoffSheetState();
}

class _HandoffSheetState extends State<HandoffSheet> {
  ChatViewModel get _vm => widget.viewModel;
  late TarkhDeviceRole _tab = _vm.deviceRole == TarkhDeviceRole.client
      ? TarkhDeviceRole.client
      : TarkhDeviceRole.host;
  bool _busy = false;
  bool _togglingWifi = false;
  bool _scanningBt = false;
  bool _showApiKey = false;
  BluetoothPeersListing _btPeers = const BluetoothPeersListing();
  String? _statusMsg;

  void _copyValue(String label, String value) {
    HapticFeedback.selectionClick();
    Clipboard.setData(ClipboardData(text: value));
    if (!mounted) return;
    setState(() {
      _statusMsg = context.tr('$label copied.', '$label copié.');
    });
  }

  @override
  void initState() {
    super.initState();
    if (_vm.nativeAvailable) {
      unawaited(_vm.bridgeStatus());
    }
  }

  Future<void> _scanPcApprovalQr() async {
    final approval = await Navigator.of(context).push<TarkhPairingApproval>(
      MaterialPageRoute(
        fullscreenDialog: true,
        builder: (_) => const QrScanPage(approvalMode: true),
      ),
    );
    if (approval == null || !mounted) return;
    setState(() => _busy = true);
    try {
      final ok = await _vm.approvePairingQr(approval);
      if (!mounted) return;
      setState(() {
        _statusMsg = ok
            ? context.tr(
                'PC paired via QR code! Ready on http://127.0.0.1:${_vm.remoteBridge.usbPort}.',
                'PC appairé par QR code ! Prêt sur http://127.0.0.1:${_vm.remoteBridge.usbPort}.',
              )
            : context.tr(
                'QR code expired or invalid. Refresh the QR on your PC and try again.',
                'QR code expiré ou invalide. Rafraîchissez le QR sur votre PC et réessayez.',
              );
      });
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _scanQr() async {
    final parsed = await Navigator.of(context).push<TarkhPeerPairing>(
      MaterialPageRoute(
        fullscreenDialog: true,
        builder: (_) => const QrScanPage(),
      ),
    );
    if (parsed == null || !mounted) return;
    setState(() => _busy = true);
    try {
      final ok = await _vm.handleDeepLink(parsed.encode());
      if (!mounted) return;
      if (ok) {
        final from = parsed.deviceName.isNotEmpty ? parsed.deviceName : 'Tarkh';
        Navigator.of(context).pop();
        WidgetsBinding.instance.addPostFrameCallback((_) {
          _vm.triggerArrivalAnimation(from);
        });
      } else {
        setState(() {
          _statusMsg = _vm.engineError ??
              context.tr(
                'Could not reach peer. Check USB-C or Bluetooth.',
                'Appareil injoignable. Vérifiez le câble USB-C ou le Bluetooth.',
              );
        });
      }
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _pasteLink() async {
    final data = await Clipboard.getData(Clipboard.kTextPlain);
    final raw = data?.text?.trim() ?? '';
    if (raw.isEmpty) {
      setState(() {
        _statusMsg = context.tr(
          'Copy a Tarkh pairing link or URL first.',
          'Copiez d’abord un lien d’appairage Tarkh ou une URL.',
        );
      });
      return;
    }
    setState(() => _busy = true);
    try {
      final ok = await _vm.handleDeepLink(raw);
      if (!mounted) return;
      if (ok) {
        final from = _vm.activePeerName ?? 'Tarkh';
        Navigator.of(context).pop();
        WidgetsBinding.instance.addPostFrameCallback((_) {
          _vm.triggerArrivalAnimation(from);
        });
      } else {
        setState(() {
          _statusMsg = _vm.engineError ??
              context.tr(
                'Invalid or unreachable Tarkh link.',
                'Lien Tarkh invalide ou injoignable.',
              );
        });
      }
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<String?> _promptApiKey(String peerName) async {
    final ctrl = TextEditingController();
    final key = await showDialog<String>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text(peerName),
        content: TextField(
          controller: ctrl,
          obscureText: true,
          autofocus: true,
          decoration: InputDecoration(
            labelText: context.tr('Host API key (or scan QR)', 'Clé API de l’hôte (ou scannez QR)'),
            hintText: 'tk-…',
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(ctx).pop(),
            child: Text(context.tr('Cancel', 'Annuler')),
          ),
          FilledButton(
            onPressed: () => Navigator.of(ctx).pop(ctrl.text.trim()),
            child: Text(context.tr('Connect', 'Connecter')),
          ),
        ],
      ),
    );
    ctrl.dispose();
    return key;
  }

  Future<void> _connectDiscoveredPeer(SavedPeer rawPeer) async {
    final cached = _vm.savedPeers
        .where((s) => s.id == rawPeer.id && s.apiKey.isNotEmpty)
        .firstOrNull;
    var key = cached?.apiKey ?? rawPeer.apiKey;
    if (key.isEmpty) {
      final entered = await _promptApiKey(rawPeer.name);
      if (entered == null || entered.isEmpty || !mounted) return;
      key = entered;
    }
    setState(() {
      _busy = true;
      _statusMsg = null;
    });
    try {
      final ok = await _vm.connectToSavedPeer(rawPeer.copyWith(apiKey: key));
      if (!mounted) return;
      if (ok) {
        final from = rawPeer.name;
        Navigator.of(context).pop();
        WidgetsBinding.instance.addPostFrameCallback((_) {
          _vm.triggerArrivalAnimation(from);
        });
      } else {
        setState(() {
          _statusMsg = _vm.engineError ??
              context.tr(
                'Authentication or connection failed.',
                'Échec de connexion ou clé API invalide.',
              );
        });
      }
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _scanBt() async {
    setState(() {
      _scanningBt = true;
      _statusMsg = null;
    });
    try {
      final listing = await _vm.listBluetoothPeers();
      if (!mounted) return;
      setState(() {
        _btPeers = listing;
        if (listing.error != null) _statusMsg = listing.error;
      });
    } finally {
      if (mounted) setState(() => _scanningBt = false);
    }
  }

  Future<void> _toggleWifiLan(bool enabled) async {
    if (_togglingWifi) return;
    if (enabled) {
      final confirmed = await confirmEnableWifiLanDialog(
        context,
        port: _vm.remoteBridge.effectiveLanPort,
        lanIp: _vm.remoteBridge.lanIp,
      );
      if (!confirmed || !mounted) return;
    }
    setState(() {
      _togglingWifi = true;
      _statusMsg = null;
    });
    try {
      final st = await _vm.setWifiBridge(enabled);
      if (!mounted) return;
      setState(() {
        _statusMsg = st.wifiError ??
            (st.wifiEnabled
                ? context.tr(
                    'Wi-Fi / LAN active on ${st.wifiEndpoint ?? '0.0.0.0:${st.effectiveLanPort}'}',
                    'Wi-Fi / LAN actif sur ${st.wifiEndpoint ?? '0.0.0.0:${st.effectiveLanPort}'}',
                  )
                : context.tr(
                    'Wi-Fi / LAN disabled (127.0.0.1 loopback only).',
                    'Wi-Fi / LAN désactivé (127.0.0.1 uniquement).',
                  ));
      });
    } finally {
      if (mounted) setState(() => _togglingWifi = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>();
    final emerald = qc?.okBright ?? theme.colorScheme.primary;

    return AnimatedBuilder(
      animation: _vm,
      builder: (context, _) {
        final bridge = _vm.remoteBridge;
        final session = _vm.usbSession;
        final apiKey = session?.key ?? '';
        final appPairingUrl = bridge.btEnabled && apiKey.isNotEmpty
            ? TarkhPeerPairing(
                deviceName: bridge.btDeviceName ?? 'Tarkh',
                model: _vm.localModel?.name ?? 'quanta-local',
                btName: bridge.btDeviceName,
                btBlePsm: bridge.btBlePsm,
                apiKey: apiKey,
                isHandoff: true,
              ).encode().replaceFirst('tarkh://pair', 'tarkh://handoff')
            : null;

        return SafeArea(
          top: false,
          child: SingleChildScrollView(
            padding: EdgeInsets.fromLTRB(
              18,
              4,
              18,
              22 + MediaQuery.viewInsetsOf(context).bottom,
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                QuantaSheetHeader(
                  title: context.tr(
                    'Connect PC (USB-C)',
                    'Connecter un PC (USB-C)',
                  ),
                  closeTooltip: context.tr('Close', 'Fermer'),
                ),
                const SizedBox(height: 10),
                SegmentedButton<TarkhDeviceRole>(
                  key: const Key('handoff_role_switcher'),
                  segments: [
                    ButtonSegment(
                      value: TarkhDeviceRole.host,
                      label: Text(
                        context.tr('Host', 'Hôte'),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                      ),
                      icon: const Icon(Icons.usb_rounded, size: 17),
                    ),
                    ButtonSegment(
                      value: TarkhDeviceRole.client,
                      label: Text(
                        context.tr('Client', 'Client'),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                      ),
                      icon: const Icon(Icons.tablet_mac_rounded, size: 17),
                    ),
                  ],
                  selected: {_tab},
                  showSelectedIcon: false,
                  onSelectionChanged: (sel) {
                    HapticFeedback.selectionClick();
                    setState(() {
                      _tab = sel.single;
                      _statusMsg = null;
                    });
                  },
                ),
                const SizedBox(height: 14),
                AnimatedSwitcher(
                  duration: QuantaMotion.medium,
                  switchInCurve: QuantaMotion.spring,
                  child: KeyedSubtree(
                    key: ValueKey(_tab),
                    child: _tab == TarkhDeviceRole.client
                        ? _buildClientPane(context, emerald)
                        : _buildHostPane(
                            context,
                            emerald,
                            bridge,
                            appPairingUrl,
                          ),
                  ),
                ),
                if (_statusMsg != null) ...[
                  const SizedBox(height: 10),
                  Semantics(
                    liveRegion: true,
                    child: Text(
                      _statusMsg!,
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: theme.colorScheme.onSurfaceVariant,
                      ),
                    ),
                  ),
                ],
              ],
            ),
          ),
        );
      },
    );
  }

  Widget _buildHostPane(
    BuildContext context,
    Color emerald,
    RemoteBridgeStatus bridge,
    String? appPairingUrl,
  ) {
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>();
    final pendingPair = _vm.pendingPairingRequest;
    final session = _vm.usbSession;
    final usbPort = bridge.usbPort > 0
        ? bridge.usbPort
        : (session?.port ?? 8080);
    final apiKey = session?.key ?? '';
    final pairPiCmd = usbPort == 8080
        ? 'python3 tarkh-bridge.py --usb --pair-pi'
        : 'python3 tarkh-bridge.py --usb --phone-port $usbPort --pair-pi';
    final pairOpenCodeCmd = usbPort == 8080
        ? 'python3 tarkh-bridge.py --usb --pair-opencode'
        : 'python3 tarkh-bridge.py --usb --phone-port $usbPort --pair-opencode';
    final adbCmd = 'adb -d forward tcp:8080 tcp:$usbPort';
    const localEndpoint = 'http://127.0.0.1:8080/v1';
    const localWebUi = 'http://127.0.0.1:8080/';

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        // Live server readiness banner
        _SurfaceCard(
          borderColor: session != null
              ? emerald.withValues(alpha: 0.55)
              : null,
          padding: const EdgeInsets.symmetric(horizontal: 13, vertical: 10),
          child: Row(
            children: [
              Container(
                width: 9,
                height: 9,
                decoration: BoxDecoration(
                  color: session != null
                      ? emerald
                      : (qc?.warn ?? theme.colorScheme.outline),
                  shape: BoxShape.circle,
                ),
              ),
              const SizedBox(width: 10),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      session != null
                          ? context.tr(
                              'Server ready · ${_vm.announcedModel}',
                              'Serveur prêt · ${_vm.announcedModel}',
                            )
                          : context.tr(
                              'Load a model to share over USB-C',
                              'Chargez un modèle pour partager en USB-C',
                            ),
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                        fontWeight: FontWeight.w700,
                        fontSize: 13.5,
                      ),
                    ),
                    Text(
                      session != null
                          ? context.tr(
                              'USB-C :$usbPort · 1-Tap Pairing & OpenAI API',
                              'USB-C :$usbPort · Appairage 1-tap & API OpenAI',
                            )
                          : context.tr(
                              'Engine is currently stopped.',
                              'Le moteur local est actuellement arrêté.',
                            ),
                      style: theme.textTheme.bodySmall?.copyWith(
                        fontFamily: session != null ? 'monospace' : null,
                        fontSize: 12,
                      ),
                    ),
                  ],
                ),
              ),
              if (session == null && widget.onOpenModels != null) ...[
                const SizedBox(width: 8),
                FilledButton.tonal(
                  style: FilledButton.styleFrom(
                    visualDensity: VisualDensity.compact,
                    padding: const EdgeInsets.symmetric(horizontal: 10),
                  ),
                  onPressed: widget.onOpenModels,
                  child: Text(context.tr('Models', 'Modèles')),
                ),
              ],
            ],
          ),
        ),
        const SizedBox(height: 12),
        if (pendingPair != null) ...[
          Semantics(
            liveRegion: true,
            child: _SurfaceCard(
              borderColor: emerald,
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      Icon(Icons.verified_user_outlined, size: 18, color: emerald),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          context.tr(
                            'Allow ${pendingPair.clientName} to connect?',
                            'Autoriser ${pendingPair.clientName} à se connecter ?',
                          ),
                          style: const TextStyle(
                            fontWeight: FontWeight.w700,
                            fontSize: 14,
                          ),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 6),
                  Text(
                    context.tr(
                      'Code: ${pendingPair.displayCode}',
                      'Code : ${pendingPair.displayCode}',
                    ),
                    style: TextStyle(
                      fontFamily: 'monospace',
                      fontSize: 18,
                      fontWeight: FontWeight.w800,
                      letterSpacing: 1.5,
                      color: emerald,
                    ),
                  ),
                  const SizedBox(height: 10),
                  Wrap(
                    spacing: 8,
                    runSpacing: 8,
                    children: [
                      FilledButton.icon(
                        key: const Key('handoff_pair_allow_btn'),
                        onPressed: () => _vm.respondToPairingRequest(
                          true,
                          requestId: pendingPair.requestId,
                          code: pendingPair.code.isNotEmpty
                              ? pendingPair.code
                              : pendingPair.displayCode,
                        ),
                        icon: const Icon(Icons.check_rounded, size: 17),
                        label: Text(context.tr('Allow', 'Autoriser')),
                      ),
                      OutlinedButton.icon(
                        key: const Key('handoff_pair_deny_btn'),
                        onPressed: () => _vm.respondToPairingRequest(
                          false,
                          requestId: pendingPair.requestId,
                        ),
                        icon: const Icon(Icons.close_rounded, size: 17),
                        label: Text(context.tr('Deny', 'Refuser')),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 12),
        ],

        // Primary USB-C 1-Tap Pairing card
        _SurfaceCard(
          borderColor: bridge.pairedClientsCount > 0
              ? emerald.withValues(alpha: 0.55)
              : null,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Icon(
                    Icons.usb_rounded,
                    size: 18,
                    color: bridge.pairedClientsCount > 0 ? emerald : null,
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      context.tr(
                        'USB-C Desktop (1-Tap Pairing)',
                        'PC via USB-C (Appairage 1-tap)',
                      ),
                      style: const TextStyle(
                        fontWeight: FontWeight.w700,
                        fontSize: 14,
                      ),
                    ),
                  ),
                  Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 8,
                      vertical: 3,
                    ),
                    decoration: BoxDecoration(
                      color: (bridge.pairedClientsCount > 0
                              ? emerald
                              : theme.colorScheme.onSurfaceVariant)
                          .withValues(alpha: 0.14),
                      borderRadius: BorderRadius.circular(999),
                    ),
                    child: Text(
                      context.tr(
                        '${bridge.pairedClientsCount} paired',
                        '${bridge.pairedClientsCount} appairé(s)',
                      ),
                      style: TextStyle(
                        fontFamily: 'monospace',
                        fontSize: 12,
                        fontWeight: FontWeight.w700,
                        color: bridge.pairedClientsCount > 0
                            ? emerald
                            : theme.colorScheme.onSurfaceVariant,
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 6),
              Text(
                context.tr(
                  'Plug USB-C and launch Tarkh Desktop or run the 1-line OpenCode command below. Approve the 6-digit code here to issue a dedicated per-PC token.',
                  'Branchez le câble USB-C et ouvrez Tarkh Desktop ou lancez la commande OpenCode ci-dessous. Validez le code à 6 chiffres ici pour délivrer un jeton dédié par PC.',
                ),
                style: theme.textTheme.bodySmall,
              ),
              if (session != null) ...[
                const SizedBox(height: 10),
                Container(
                  width: double.infinity,
                  padding: const EdgeInsets.symmetric(
                    horizontal: 10,
                    vertical: 8,
                  ),
                  decoration: BoxDecoration(
                    color: qc?.surfaceMuted ??
                        theme.colorScheme.surfaceContainer,
                    borderRadius: BorderRadius.circular(10),
                    border: Border.all(
                      color: theme.dividerColor.withValues(alpha: 0.6),
                    ),
                  ),
                  child: SelectableText(
                    pairOpenCodeCmd,
                    style: const TextStyle(
                      fontFamily: 'monospace',
                      fontSize: 12,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),
                const SizedBox(height: 8),
                Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  children: [
                    FilledButton.icon(
                      key: const Key('handoff_scan_pc_qr_btn'),
                      onPressed: _busy ? null : _scanPcApprovalQr,
                      icon: const Icon(Icons.qr_code_scanner_rounded, size: 16),
                      label: Text(
                        context.tr('Scan PC QR', 'Scanner un QR PC'),
                      ),
                    ),
                    FilledButton.tonalIcon(
                      key: const Key('handoff_copy_pi_pair_cmd'),
                      onPressed: () => _copyValue(
                        context.tr('Pi command', 'Commande Pi'),
                        pairPiCmd,
                      ),
                      icon: const Icon(Icons.bolt_rounded, size: 16),
                      label: Text(
                        context.tr('Copy Pi cmd (fastest)', 'Copier cmd Pi (rapide)'),
                      ),
                    ),
                    FilledButton.tonalIcon(
                      key: const Key('handoff_copy_opencode_pair_cmd'),
                      onPressed: () => _copyValue(
                        context.tr('OpenCode command', 'Commande OpenCode'),
                        pairOpenCodeCmd,
                      ),
                      icon: const Icon(Icons.terminal_rounded, size: 16),
                      label: Text(
                        context.tr(
                          'Copy OpenCode cmd',
                          'Copier cmd OpenCode',
                        ),
                      ),
                    ),
                    if (apiKey.isNotEmpty)
                      OutlinedButton.icon(
                        key: const Key('handoff_copy_opencode_json'),
                        onPressed: () => _copyValue(
                          'OpenCode JSON',
                          ChatViewModel.buildOpenCodeConfigJson(
                            baseUrl: localEndpoint,
                            apiKey: apiKey,
                            modelDisplayName: _vm.announcedModel,
                            contextLimit: _vm.loadedContextSize ?? 131072,
                          ),
                        ),
                        icon: const Icon(Icons.data_object_rounded, size: 16),
                        label: const Text('OpenCode JSON'),
                      ),
                  ],
                ),
              ],
              const SizedBox(height: 8),
              SwitchListTile.adaptive(
                key: const Key('handoff_keep_awake_switch'),
                dense: true,
                contentPadding: EdgeInsets.zero,
                value: _vm.keepScreenAwakeForServer,
                onChanged: (v) => _vm.setKeepScreenAwakeForServer(v),
                title: Text(
                  context.tr(
                    'Keep screen awake (full speed)',
                    'Garder l’écran actif (pleine vitesse)',
                  ),
                  style: const TextStyle(
                    fontSize: 13,
                    fontWeight: FontWeight.w600,
                  ),
                ),
                subtitle: Text(
                  context.tr(
                    'Prevents Android from throttling big CPU cores when the screen sleeps.',
                    'Empêche Android de brider les gros cœurs CPU quand l’écran s’éteint.',
                  ),
                  style: theme.textTheme.bodySmall,
                ),
              ),
              if (session != null) ...[
                const SizedBox(height: 6),
                SizedBox(
                  width: double.infinity,
                  child: OutlinedButton.icon(
                    key: const Key('handoff_oled_lock_btn'),
                    onPressed: () {
                      Navigator.of(context).pop();
                      _vm.setOledServerLock(true);
                    },
                    icon: const Icon(Icons.lock_outline_rounded, size: 16),
                    label: Text(
                      context.tr(
                        'OLED screen lock (full speed)',
                        'Verrouiller l’écran (OLED · pleine vitesse)',
                      ),
                    ),
                  ),
                ),
              ],
              if (bridge.pairedClients.isNotEmpty) ...[
                const SizedBox(height: 8),
                for (final pc in bridge.pairedClients)
                  Padding(
                    padding: const EdgeInsets.only(bottom: 6),
                    child: Row(
                      children: [
                        Icon(Icons.laptop_mac_rounded, size: 16, color: emerald),
                        const SizedBox(width: 8),
                        Expanded(
                          child: Text(
                            pc.clientName,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: const TextStyle(
                              fontSize: 13,
                              fontWeight: FontWeight.w600,
                            ),
                          ),
                        ),
                        const SizedBox(width: 6),
                        TextButton(
                          key: Key('handoff_revoke_pc_${pc.id}'),
                          style: TextButton.styleFrom(
                            foregroundColor: theme.colorScheme.error,
                            visualDensity: VisualDensity.compact,
                          ),
                          onPressed: () async {
                            await _vm.revokePairedClient(
                              pc.id,
                              clientName: pc.clientName,
                            );
                            if (mounted) {
                              setState(() {
                                _statusMsg = context.tr(
                                  'Revoked ${pc.clientName}.',
                                  '${pc.clientName} révoqué.',
                                );
                              });
                            }
                          },
                          child: Text(context.tr('Revoke', 'Révoquer')),
                        ),
                      ],
                    ),
                  ),
              ],
              const SizedBox(height: 10),
              Wrap(
                spacing: 8,
                runSpacing: 8,
                children: [
                  OutlinedButton.icon(
                    key: const Key('revoke_paired_pcs_button'),
                    style: OutlinedButton.styleFrom(
                      foregroundColor: theme.colorScheme.error,
                    ),
                    onPressed: bridge.pairedClientsCount == 0
                        ? null
                        : () async {
                            await _vm.revokePairedClients();
                            if (mounted) {
                              setState(() {
                                _statusMsg = context.tr(
                                  'All paired PCs revoked.',
                                  'Tous les PC appairés ont été révoqués.',
                                );
                              });
                            }
                          },
                    icon: const Icon(Icons.link_off_rounded, size: 16),
                    label: Text(
                      context.tr('Revoke all', 'Tout révoquer'),
                    ),
                  ),
                  if (_vm.usbSession != null)
                    OutlinedButton.icon(
                      key: const Key('handoff_stop_server_btn'),
                      onPressed: () async {
                        final confirmed = await confirmStopServerDialog(
                          context,
                          _vm,
                        );
                        if (!confirmed) return;
                        await _vm.unloadModel();
                        if (context.mounted) Navigator.of(context).pop();
                      },
                      icon: const Icon(Icons.power_settings_new_rounded, size: 16),
                      label: Text(
                        context.tr('Stop & free RAM', 'Éteindre & libérer RAM'),
                      ),
                    ),
                ],
              ),
              if (session != null) ...[
                const SizedBox(height: 4),
                ExpansionTile(
                  key: const Key('handoff_dev_details_tile'),
                  tilePadding: EdgeInsets.zero,
                  childrenPadding: const EdgeInsets.only(bottom: 4),
                  title: Text(
                    context.tr(
                      'Bearer key, ADB & Web UI',
                      'Clé Bearer, ADB & Web UI',
                    ),
                    style: const TextStyle(
                      fontSize: 12.5,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  children: [
                    if (apiKey.isNotEmpty)
                      ListTile(
                        dense: true,
                        contentPadding: EdgeInsets.zero,
                        title: Text(
                          context.tr('Bearer API key', 'Clé API Bearer'),
                          style: const TextStyle(fontSize: 12.5),
                        ),
                        subtitle: SelectableText(
                          _showApiKey
                              ? apiKey
                              : '••••••••${apiKey.length > 6 ? apiKey.substring(apiKey.length - 6) : ''}',
                          style: const TextStyle(
                            fontFamily: 'monospace',
                            fontSize: 12,
                          ),
                        ),
                        trailing: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            IconButton(
                              visualDensity: VisualDensity.compact,
                              tooltip: context.tr(
                                'Show or hide API key',
                                'Afficher ou masquer la clé',
                              ),
                              icon: Icon(
                                _showApiKey
                                    ? Icons.visibility_off_outlined
                                    : Icons.visibility_outlined,
                                size: 18,
                              ),
                              onPressed: () =>
                                  setState(() => _showApiKey = !_showApiKey),
                            ),
                            IconButton(
                              visualDensity: VisualDensity.compact,
                              tooltip: context.tr('Copy API key', 'Copier la clé'),
                              icon: const Icon(Icons.copy_outlined, size: 18),
                              onPressed: () => _copyValue('Bearer key', apiKey),
                            ),
                          ],
                        ),
                      ),
                    ListTile(
                      dense: true,
                      contentPadding: EdgeInsets.zero,
                      title: const Text(
                        'ADB forward',
                        style: TextStyle(fontSize: 12.5),
                      ),
                      subtitle: SelectableText(
                        adbCmd,
                        style: const TextStyle(
                          fontFamily: 'monospace',
                          fontSize: 12,
                        ),
                      ),
                      trailing: IconButton(
                        visualDensity: VisualDensity.compact,
                        icon: const Icon(Icons.copy_outlined, size: 18),
                        onPressed: () => _copyValue('ADB forward', adbCmd),
                      ),
                    ),
                    ListTile(
                      dense: true,
                      contentPadding: EdgeInsets.zero,
                      title: Text(
                        context.tr('PC Web UI', 'Web UI PC'),
                        style: const TextStyle(fontSize: 12.5),
                      ),
                      subtitle: const SelectableText(
                        localWebUi,
                        style: TextStyle(fontFamily: 'monospace', fontSize: 12),
                      ),
                      trailing: IconButton(
                        visualDensity: VisualDensity.compact,
                        icon: const Icon(Icons.copy_outlined, size: 18),
                        onPressed: () => _copyValue('Web UI URL', localWebUi),
                      ),
                    ),
                  ],
                ),
              ],
            ],
          ),
        ),
        const SizedBox(height: 12),

        // Opt-in Wi-Fi / LAN API card (default OFF for safety)
        _SurfaceCard(
          borderColor: bridge.wifiEnabled ? emerald.withValues(alpha: 0.55) : null,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              SwitchListTile.adaptive(
                key: const Key('handoff_wifi_switch'),
                dense: true,
                contentPadding: EdgeInsets.zero,
                value: bridge.wifiEnabled,
                onChanged: !_vm.nativeAvailable || session == null || _togglingWifi
                    ? null
                    : _toggleWifiLan,
                title: Row(
                  children: [
                    Icon(
                      Icons.wifi_rounded,
                      size: 18,
                      color: bridge.wifiEnabled ? emerald : null,
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        context.tr(
                          'Wi-Fi / LAN API (Opt-In)',
                          'API Wi-Fi / LAN (Optionnel)',
                        ),
                        style: const TextStyle(
                          fontWeight: FontWeight.w700,
                          fontSize: 14,
                        ),
                      ),
                    ),
                  ],
                ),
                subtitle: Text(
                  bridge.wifiEnabled
                      ? context.tr(
                          'Listening on ${bridge.wifiBindHost}:${bridge.effectiveLanPort} · Bearer token required',
                          'Écoute sur ${bridge.wifiBindHost}:${bridge.effectiveLanPort} · Jeton Bearer requis',
                        )
                      : context.tr(
                          'Off by default (127.0.0.1 loopback only). Configure port, token & IP allowlist in AI Engine → API.',
                          'Désactivé par défaut (127.0.0.1). Réglez port, jeton et liste blanche IP dans Moteur IA → API.',
                        ),
                  style: theme.textTheme.bodySmall,
                ),
              ),
              if (bridge.wifiError != null) ...[
                const SizedBox(height: 4),
                Text(
                  bridge.wifiError!,
                  style: TextStyle(
                    fontSize: 12,
                    color: theme.colorScheme.error,
                    fontWeight: FontWeight.w500,
                  ),
                ),
              ],
              if (bridge.wifiEnabled) ...[
                const SizedBox(height: 6),
                SelectableText(
                  bridge.wifiEndpoint ??
                      'http://<phone-lan-ip>:${bridge.effectiveLanPort}/v1',
                  style: const TextStyle(
                    fontFamily: 'monospace',
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                  ),
                ),
                const SizedBox(height: 8),
                Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  children: [
                    if (bridge.wifiEndpoint != null)
                      FilledButton.tonalIcon(
                        key: const Key('handoff_wifi_copy_url_btn'),
                        onPressed: () =>
                            _copyValue('LAN Base URL', bridge.wifiEndpoint!),
                        icon: const Icon(Icons.copy_rounded, size: 15),
                        label: Text(
                          context.tr('Copy Base URL', 'Copier Base URL'),
                        ),
                      ),
                    OutlinedButton.icon(
                      key: const Key('handoff_wifi_copy_curl_btn'),
                      onPressed: () => _copyValue(
                        'LAN curl',
                        LanAccessPolicy.buildCurlExample(
                          baseUrl: bridge.wifiEndpoint ??
                              'http://<phone-lan-ip>:${bridge.effectiveLanPort}/v1',
                          bearerToken: _vm.activeLanToken ?? '<YOUR_LAN_TOKEN>',
                        ),
                      ),
                      icon: const Icon(Icons.terminal_rounded, size: 15),
                      label: Text(context.tr('Copy curl', 'Copier curl')),
                    ),
                  ],
                ),
              ],
            ],
          ),
        ),
        const SizedBox(height: 12),

        // Secondary Bluetooth Continuity card
        _SurfaceCard(
          borderColor: bridge.btEnabled ? emerald.withValues(alpha: 0.55) : null,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Icon(
                    Icons.bluetooth_rounded,
                    size: 18,
                    color: bridge.btEnabled ? emerald : null,
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      context.tr(
                        'Bluetooth Continuity (Tablet / Phone)',
                        'Continuité Bluetooth (Tablette / Tél.)',
                      ),
                      style: const TextStyle(
                        fontWeight: FontWeight.w700,
                        fontSize: 14,
                      ),
                    ),
                  ),
                  if (bridge.continuityClients > 0)
                    Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 8,
                        vertical: 3,
                      ),
                      decoration: BoxDecoration(
                        color: emerald.withValues(alpha: 0.14),
                        borderRadius: BorderRadius.circular(999),
                      ),
                      child: Text(
                        '● ${bridge.continuityClients}',
                        style: TextStyle(
                          fontFamily: 'monospace',
                          fontSize: 12,
                          fontWeight: FontWeight.w700,
                          color: emerald,
                        ),
                      ),
                    ),
                ],
              ),
              const SizedBox(height: 8),
              Wrap(
                spacing: 8,
                runSpacing: 8,
                children: [
                  FilterChip(
                    key: const Key('handoff_bt_filter_chip'),
                    selected: bridge.btEnabled,
                    checkmarkColor: theme.colorScheme.onPrimary,
                    avatar: Icon(
                      Icons.bluetooth_rounded,
                      size: 16,
                      color: bridge.btEnabled
                          ? theme.colorScheme.onPrimary
                          : theme.colorScheme.onSurface,
                    ),
                    label: Text(context.tr('Bluetooth / BLE', 'Bluetooth / BLE')),
                    onSelected: !_vm.nativeAvailable
                        ? null
                        : (v) async {
                            await _vm.setBluetoothBridge(v);
                          },
                  ),
                ],
              ),
              const SizedBox(height: 8),
              SwitchListTile.adaptive(
                dense: true,
                contentPadding: EdgeInsets.zero,
                value: _vm.autoUnloadOnExit,
                onChanged: (v) => _vm.setAutoUnloadOnExit(v),
                title: Text(
                  context.tr(
                    'Auto-unload RAM when client disconnects',
                    'Libérer la RAM quand le client se déconnecte',
                  ),
                  style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w600),
                ),
                subtitle: Text(
                  context.tr(
                    'Stops model after 12s grace so Android apps get full RAM back.',
                    'Décharge le modèle après 12 s pour rendre la RAM aux autres applis.',
                  ),
                  style: theme.textTheme.bodySmall,
                ),
              ),
              if (bridge.btError != null) ...[
                const SizedBox(height: 6),
                Text(
                  bridge.btError!,
                  style: TextStyle(
                    fontSize: 12,
                    color: theme.colorScheme.error,
                    fontWeight: FontWeight.w500,
                  ),
                ),
              ],
              if (bridge.btEnabled) ...[
                const SizedBox(height: 8),
                OutlinedButton.icon(
                  onPressed: _busy
                      ? null
                      : () async {
                          await _vm.switchToLocalMode();
                          if (context.mounted) Navigator.of(context).pop();
                        },
                  icon: const Icon(Icons.stop_circle_outlined, size: 16),
                  label: Text(
                    context.tr('Stop sharing', 'Arrêter le partage'),
                  ),
                ),
              ],
            ],
          ),
        ),
        if (appPairingUrl != null) ...[
          const SizedBox(height: 12),
          _SurfaceCard(
            child: Column(
              children: [
                QrCodeView(data: appPairingUrl, size: 168),
                const SizedBox(height: 8),
                Text(
                  context.tr(
                    'Scan from Tarkh App — sessions save directly on the client device.',
                    'Scannez depuis l’app Tarkh — conversations sauvegardées sur le client.',
                  ),
                  textAlign: TextAlign.center,
                  style: theme.textTheme.bodySmall,
                ),
                const SizedBox(height: 8),
                OutlinedButton.icon(
                  onPressed: () {
                    Clipboard.setData(ClipboardData(text: appPairingUrl));
                    setState(() {
                      _statusMsg = context.tr('Link copied.', 'Lien copié.');
                    });
                  },
                  icon: const Icon(Icons.copy_rounded, size: 15),
                  label: Text(context.tr('Copy link', 'Copier lien')),
                ),
              ],
            ),
          ),
        ],
      ],
    );
  }

  Widget _buildClientPane(
    BuildContext context,
    Color emerald,
  ) {
    final theme = Theme.of(context);
    final isClientConnected =
        _vm.deviceRole == TarkhDeviceRole.client &&
        _vm.connectionState == EngineConnectionState.connected;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        _SurfaceCard(
          borderColor: isClientConnected ? emerald.withValues(alpha: 0.55) : null,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Icon(
                    Icons.tablet_mac_rounded,
                    size: 18,
                    color: isClientConnected ? emerald : null,
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      isClientConnected
                          ? context.tr(
                              'Connected to ${_vm.activePeerName ?? 'Tarkh Host'}',
                              'Connecté à ${_vm.activePeerName ?? 'Hôte Tarkh'}',
                            )
                          : context.tr(
                              'Use another Tarkh device',
                              'Utiliser un autre appareil Tarkh',
                            ),
                      style: const TextStyle(
                        fontWeight: FontWeight.w700,
                        fontSize: 14,
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 6),
              Text(
                context.tr(
                  'As native Tarkh Client, conversations are stored locally on this device while compute runs on your phone or GPU PC.',
                  'En client lourd Tarkh, vos conversations sont enregistrées sur cet appareil tandis que le calcul tourne sur votre téléphone ou PC GPU.',
                ),
                style: theme.textTheme.bodySmall,
              ),
              const SizedBox(height: 10),
              Wrap(
                spacing: 8,
                runSpacing: 8,
                children: [
                  FilledButton.icon(
                    onPressed: _busy ? null : _scanQr,
                    icon: const Icon(Icons.qr_code_scanner_rounded, size: 17),
                    label: Text(context.tr('Scan QR', 'Scanner QR')),
                  ),
                  FilledButton.tonalIcon(
                    onPressed: _busy ? null : _pasteLink,
                    icon: const Icon(Icons.content_paste_go_rounded, size: 16),
                    label: Text(context.tr('Paste link', 'Coller lien')),
                  ),
                  if (NativeEngine.supportsNativePeerDiscovery) ...[
                    OutlinedButton.icon(
                      onPressed: _scanningBt ? null : _scanBt,
                      icon: const Icon(Icons.bluetooth_searching_rounded, size: 16),
                      label: Text(context.tr('Bluetooth', 'Bluetooth')),
                    ),
                  ],
                ],
              ),
              if (isClientConnected) ...[
                const SizedBox(height: 10),
                Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  children: [
                    OutlinedButton.icon(
                      style: OutlinedButton.styleFrom(
                        foregroundColor: theme.colorScheme.error,
                      ),
                      onPressed: () async {
                        await _vm.shutdownRemoteHost();
                        if (context.mounted) Navigator.of(context).pop();
                      },
                      icon: const Icon(Icons.power_settings_new_rounded, size: 16),
                      label: Text(
                        context.tr(
                          'Unload phone server RAM',
                          'Éteindre le serveur distant',
                        ),
                      ),
                    ),
                    OutlinedButton.icon(
                      onPressed: () async {
                        await _vm.switchToLocalMode();
                        if (context.mounted) Navigator.of(context).pop();
                      },
                      icon: const Icon(Icons.smartphone_rounded, size: 16),
                      label: Text(context.tr('Use local', 'Passer en local')),
                    ),
                  ],
                ),
              ],
            ],
          ),
        ),
        if (_vm.savedPeers.isNotEmpty) ...[
          const SizedBox(height: 12),
          Text(
            context.tr('Recent paired devices', 'Appareils récents'),
            style: theme.textTheme.labelMedium,
          ),
          const SizedBox(height: 6),
          ..._vm.savedPeers.map(
            (peer) => Padding(
              padding: const EdgeInsets.only(bottom: 6),
              child: _SurfaceCard(
                padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
                child: Row(
                  children: [
                    Icon(
                      peer.transport == 'usb'
                          ? Icons.usb_rounded
                          : Icons.bluetooth_rounded,
                      size: 18,
                    ),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            peer.name,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: const TextStyle(
                              fontWeight: FontWeight.w600,
                              fontSize: 13.5,
                            ),
                          ),
                          Text(
                            peer.btAddress ?? peer.wifiEndpoint ?? peer.transport,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: theme.textTheme.bodySmall?.copyWith(
                              fontFamily: 'monospace',
                              fontSize: 12,
                            ),
                          ),
                        ],
                      ),
                    ),
                    const SizedBox(width: 6),
                    FilledButton.tonal(
                      style: FilledButton.styleFrom(
                        visualDensity: VisualDensity.compact,
                        padding: const EdgeInsets.symmetric(horizontal: 10),
                      ),
                      onPressed: _busy
                          ? null
                          : () async {
                              setState(() => _busy = true);
                              final ok = await _vm.connectToSavedPeer(peer);
                              if (!context.mounted) return;
                              setState(() => _busy = false);
                              if (ok) Navigator.of(context).pop();
                            },
                      child: Text(context.tr('Connect', 'Connecter')),
                    ),
                    IconButton(
                      visualDensity: VisualDensity.compact,
                      tooltip: context.tr('Forget', 'Oublier'),
                      icon: const Icon(Icons.close_rounded, size: 16),
                      onPressed: () => _vm.removeSavedPeer(peer.id),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ],
        if (_btPeers.peers.isNotEmpty) ...[
          const SizedBox(height: 10),
          Text(
            context.tr('Bluetooth devices', 'Appareils Bluetooth'),
            style: theme.textTheme.labelMedium,
          ),
          const SizedBox(height: 6),
          ..._btPeers.peers.take(6).map(
            (p) => Padding(
              padding: const EdgeInsets.only(bottom: 6),
              child: _SurfaceCard(
                padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
                child: Row(
                  children: [
                    const Icon(Icons.bluetooth_rounded, size: 18),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Text(
                        p.name.isNotEmpty ? p.name : p.address,
                        overflow: TextOverflow.ellipsis,
                        style: const TextStyle(fontSize: 13),
                      ),
                    ),
                    FilledButton.tonal(
                      onPressed: _busy
                          ? null
                          : () => _connectDiscoveredPeer(
                                SavedPeer(
                                  id: p.address,
                                  name: p.name.isNotEmpty ? p.name : p.address,
                                  transport: p.transport,
                                  btName: p.name,
                                  btAddress: p.address,
                                ),
                              ),
                      child: Text(context.tr('Connect', 'Connecter')),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ],
      ],
    );
  }
}

class _SurfaceCard extends StatelessWidget {
  const _SurfaceCard({
    required this.child,
    this.borderColor,
    this.padding = const EdgeInsets.all(13),
  });

  final Widget child;
  final Color? borderColor;
  final EdgeInsetsGeometry padding;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final qc = theme.extension<QuantaColors>();
    return Material(
      color: qc?.cardSurface ?? theme.colorScheme.surfaceContainerLow,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(14),
        side: BorderSide(
          color: borderColor ?? theme.dividerColor.withValues(alpha: 0.65),
        ),
      ),
      child: Padding(padding: padding, child: child),
    );
  }
}
