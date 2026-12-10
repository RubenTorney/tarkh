import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../data/services/apple_engine_ffi.dart';
import '../../../data/services/native_engine.dart';
import '../../../domain/models/app_language.dart';
import '../../../domain/models/chat_settings.dart';
import '../../../domain/models/model_catalog.dart';
import '../../../domain/models/peer_pairing.dart';
import '../../core/qr_code_view.dart';
import '../../core/quanta_motion.dart';
import '../chat/chat_view_model.dart';
import 'model_library_sheet.dart';
import 'qr_scan_page.dart';

/// Top-level tabs of Tarkh's unified Swiss-Monochrome AI Engine Hub.
enum EngineHubTab { models, share, advanced }

enum _ModelsSubTab { installed, library }

enum _ShareRole { host, client }

enum _HostTransport { bluetooth, usb, wifi }

class EngineSheet extends StatefulWidget {
  const EngineSheet({
    super.key,
    required this.viewModel,
    this.initialTab,
  });

  final ChatViewModel viewModel;
  final EngineHubTab? initialTab;

  @override
  State<EngineSheet> createState() => _EngineSheetState();
}

class _EngineSheetState extends State<EngineSheet> {
  ChatViewModel get _vm => widget.viewModel;
  late EngineHubTab _hubTab = widget.initialTab ??
      (_vm.showLocalLibrary && _vm.settings.useEmbedded
          ? EngineHubTab.models
          : EngineHubTab.share);
  _ModelsSubTab _modelsSubTab = _ModelsSubTab.installed;
  late _ShareRole _shareRole =
      _vm.settings.useEmbedded ? _ShareRole.host : _ShareRole.client;
  _HostTransport _hostTransport = _HostTransport.bluetooth;
  bool _togglingBt = false;
  bool _togglingWifi = false;
  bool _requestingDiscoverable = false;
  bool _showApiKey = false;
  bool _rotatingKey = false;
  String? _pendingRotatedKey;

  late final _endpoint = TextEditingController(
    text: _vm.settings.endpoint.isNotEmpty
        ? _vm.settings.endpoint
        : 'http://${_vm.settings.host == '::1' ? '[::1]' : _vm.settings.host}:${_vm.settings.port}/v1',
  );
  late final _key = TextEditingController(text: _vm.settings.apiKey);
  late final _model = TextEditingController(
    text: _vm.settings.model == 'local' ? '' : _vm.settings.model,
  );
  final _modelSearch = TextEditingController();
  String _modelQuery = '';

  // Tarkh-to-Tarkh Peer Client discovery state (Bluetooth + opt-in Wi-Fi LAN)
  bool _scanningBt = false;
  bool _connectingBt = false;
  bool _btScannedOnce = false;
  BluetoothPeersListing _btPeers = const BluetoothPeersListing();
  bool _scanningWifi = false;
  bool _wifiScannedOnce = false;
  List<DiscoveredWifiPeer> _wifiPeers = const [];
  String? _peerNotice;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) {
        _vm.refreshMemory();
        _vm.refreshLocalModels();
        _vm.refreshPeerTunnel();
        if (_vm.nativeAvailable) _vm.bridgeStatus();
      }
    });
  }

  @override
  void dispose() {
    _endpoint.dispose();
    _key.dispose();
    _model.dispose();
    _modelSearch.dispose();
    super.dispose();
  }

  String? _pairedCompanionLabel(LocalModel model, List<LocalModel> companions) {
    final lower = model.name.toLowerCase();
    if (lower.contains('qwen4') ||
        lower.contains('qwen-4') ||
        lower.contains('qwen_4')) {
      final mtp = companions
          .where((c) => c.name.toLowerCase().contains('mtp') &&
              c.name.toLowerCase().contains('qwen4'))
          .firstOrNull;
      if (mtp != null) {
        return 'MTP · ${mtp.sizeLabel(_vm.settings.language)}';
      }
      final e3 = companions
          .where((c) => c.name.toLowerCase().contains('eagle3') &&
              c.name.toLowerCase().contains('qwen4'))
          .firstOrNull;
      if (e3 != null) {
        return 'EAGLE-3 · ${e3.sizeLabel(_vm.settings.language)}';
      }
    } else if (lower.contains('minicpm5') ||
        lower.contains('minicpm-5') ||
        lower.contains('minicpm_5')) {
      final pred = companions
          .where((c) => c.name.toLowerCase().contains('prefetch'))
          .firstOrNull;
      if (pred != null) {
        return 'Prefetch 2L · ${pred.sizeLabel(_vm.settings.language)}';
      }
    }
    return null;
  }

  Future<void> _purgeRam() async {
    final res = await _vm.purgeRam();
    if (!mounted) return;
    if (res == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            context.tr(
              'RAM purge unavailable on this device.',
              'Purge RAM indisponible sur cet appareil.',
            ),
          ),
        ),
      );
      return;
    }
    final freedMib = (res.freedBytes / (1024 * 1024)).round();
    final availGib = (res.afterBytes / 1073741824).toStringAsFixed(2);
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          freedMib > 0
              ? context.tr(
                  'Freed +$freedMib MiB · $availGib GiB RAM available (${res.killedCount} bg apps trimmed)',
                  '+$freedMib Mio libérés · $availGib Gio RAM dispo (${res.killedCount} apps arrière-plan)',
                )
              : context.tr(
                  'Background apps trimmed · $availGib GiB RAM available',
                  'Arrière-plan purgé · $availGib Gio RAM disponible',
                ),
        ),
      ),
    );
  }

  Future<void> _import() async {
    final files = await _vm.importModels();
    final models = files
        .where((file) => !file.isProjector && !file.isCompanion)
        .toList();
    final companions = files.where((file) => file.isCompanion).toList();
    if (companions.isNotEmpty && mounted) {
      final names = companions.map((f) => f.name).join(', ');
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            context.tr(
              'Imported drafter: $names (auto-paired on next load)',
              'Drafter importé : $names (associé au prochain chargement)',
            ),
          ),
        ),
      );
    }
    if (models.length == 1 && mounted && _vm.settings.useEmbedded) {
      await _vm.loadModel(models.single);
    }
  }

  Future<void> _chooseProjector(LocalModel model) async {
    final selected = await showDialog<String>(
      context: context,
      builder: (context) => SimpleDialog(
        title: Text(context.tr('Vision projector', 'Projecteur de vision')),
        children: [
          SimpleDialogOption(
            onPressed: () => Navigator.pop(context, 'auto'),
            child: Text(
              context.tr('Choose automatically', 'Choisir automatiquement'),
            ),
          ),
          SimpleDialogOption(
            onPressed: () => Navigator.pop(context, ''),
            child: Text(
              context.tr('Load as text only', 'Charger en texte seul'),
            ),
          ),
          for (final file in _vm.localFiles.where((file) => file.isProjector))
            SimpleDialogOption(
              onPressed: () => Navigator.pop(context, file.id),
              child: Text(file.name),
            ),
        ],
      ),
    );
    if (selected != null && mounted) {
      await _vm.loadModel(
        model,
        projectorId: selected == 'auto' ? null : selected,
      );
    }
  }

  Future<void> _delete(LocalModel file) async {
    final accepted = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: Text(
          context.tr(
            'Remove from the library?',
            'Retirer de la bibliothèque ?',
          ),
        ),
        content: Text(file.name),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: Text(context.tr('Cancel', 'Annuler')),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context, true),
            child: Text(context.tr('Remove the copy', 'Retirer la copie')),
          ),
        ],
      ),
    );
    if (accepted == true && mounted) await _vm.deleteModel(file);
  }

  void _connect({String? model}) {
    FocusScope.of(context).unfocus();
    _vm.updateSettings(
      _vm.settings.copyWith(
        useEmbedded: false,
        endpoint: _endpoint.text.trim(),
        apiKey: _key.text.trim(),
        model: model ?? _model.text.trim(),
      ),
    );
    _vm.refreshModel();
  }

  Future<void> _scanWifiPeers() async {
    if (_scanningWifi) return;
    setState(() {
      _scanningWifi = true;
      _peerNotice = null;
    });
    try {
      final res = await _vm.discoverWifiPeers();
      if (!mounted) return;
      setState(() {
        _wifiPeers = res;
        _wifiScannedOnce = true;
      });
    } finally {
      if (mounted) setState(() => _scanningWifi = false);
    }
  }

  Future<void> _scanBtPeers() async {
    if (_scanningBt) return;
    setState(() {
      _scanningBt = true;
      _peerNotice = null;
    });
    try {
      final res = await _vm.listBluetoothPeers();
      if (!mounted) return;
      setState(() {
        _btPeers = res;
        _btScannedOnce = true;
      });
    } finally {
      if (mounted) setState(() => _scanningBt = false);
    }
  }

  Future<void> _connectBtPeer(PairedBluetoothPeer peer, {int psm = 0}) async {
    if (_connectingBt) return;
    FocusScope.of(context).unfocus();
    setState(() {
      _connectingBt = true;
      _peerNotice = null;
    });
    try {
      final st = await _vm.connectBluetoothPeer(
        address: peer.address,
        transport: peer.transport == 'ble_l2cap' ? 'ble_l2cap' : 'auto',
        psm: psm,
        apiKey: _key.text.trim(),
        model: _model.text.trim(),
      );
      if (!mounted) return;
      if (st.connected && st.endpoint != null) {
        _endpoint.text = st.endpoint!;
        setState(() {
          _peerNotice = _key.text.trim().isEmpty
              ? context.tr(
                  'Bluetooth tunnel open (${st.peerName ?? peer.name})! Paste the server API key below and tap Connect.',
                  'Tunnel Bluetooth ouvert (${st.peerName ?? peer.name}) ! Collez la clé API du serveur ci-dessous puis touchez Connecter.',
                )
              : context.tr(
                  'Connected via Bluetooth (${st.transport == "ble_l2cap" ? "BLE L2CAP" : "RFCOMM"}) to ${st.peerName ?? peer.name}',
                  'Connecté en Bluetooth (${st.transport == "ble_l2cap" ? "BLE L2CAP" : "RFCOMM"}) à ${st.peerName ?? peer.name}',
                );
        });
      }
    } finally {
      if (mounted) setState(() => _connectingBt = false);
    }
  }

  Future<void> _scanQrCode() async {
    final parsed = await Navigator.of(context).push<TarkhPeerPairing>(
      MaterialPageRoute(
        fullscreenDialog: true,
        builder: (_) => const QrScanPage(),
      ),
    );
    if (parsed == null || !mounted) return;
    await _applyPairing(parsed);
  }

  Future<void> _pastePairingLink() async {
    final clip = await Clipboard.getData(Clipboard.kTextPlain);
    final raw = clip?.text?.trim() ?? '';
    final parsed = TarkhPeerPairing.tryParse(raw);
    if (!mounted) return;
    if (parsed == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            context.tr(
              'Copy a tarkh://pair link (or http:// IP) from the server device first.',
              'Copiez d’abord un lien tarkh://pair (ou une adresse http://) depuis l’appareil serveur.',
            ),
          ),
        ),
      );
      return;
    }
    await _applyPairing(parsed);
  }

  Future<void> _applyPairing(TarkhPeerPairing parsed) async {
    if (parsed.apiKey.isNotEmpty) _key.text = parsed.apiKey;
    if (parsed.model.isNotEmpty) _model.text = parsed.model;

    if (parsed.hasWifi) {
      _endpoint.text = parsed.wifiEndpoint!;
      setState(() {
        _peerNotice = context.tr(
          'Synced Wi-Fi peer ${parsed.deviceName.isNotEmpty ? parsed.deviceName : parsed.wifiEndpoint!}',
          'Pair Wi-Fi synchronisé : ${parsed.deviceName.isNotEmpty ? parsed.deviceName : parsed.wifiEndpoint!}',
        );
      });
      _connect(model: parsed.model);
      return;
    }

    if (parsed.hasBluetooth) {
      setState(() {
        _peerNotice = context.tr(
          'Key synced for ${parsed.btName ?? "Tarkh phone"}. Connecting over Bluetooth…',
          'Clé synchronisée pour ${parsed.btName ?? "le téléphone Tarkh"}. Connexion Bluetooth…',
        );
      });
      await _scanBtPeers();
      if (!mounted) return;
      final match = _btPeers.peers.where((p) {
        if (parsed.btAddress != null &&
            p.address.toUpperCase() == parsed.btAddress!.toUpperCase()) {
          return true;
        }
        if (parsed.btName != null &&
            p.name.toLowerCase() == parsed.btName!.toLowerCase()) {
          return true;
        }
        return false;
      }).firstOrNull;
      if (match != null) {
        await _connectBtPeer(match, psm: parsed.btBlePsm);
      } else if (mounted) {
        setState(() {
          _peerNotice = context.tr(
            'API key loaded for ${parsed.btName ?? "Tarkh phone"}. Tap it below once paired in Bluetooth.',
            'Clé API chargée pour ${parsed.btName ?? "le téléphone Tarkh"}. Touchez-le ci-dessous une fois jumelé en Bluetooth.',
          );
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return DraggableScrollableSheet(
      expand: false,
      initialChildSize: 0.84,
      minChildSize: 0.48,
      maxChildSize: 0.96,
      builder: (context, scrollController) => SafeArea(
        top: false,
        child: ListenableBuilder(
          listenable: _vm,
          builder: (context, _) {
            return ListView(
              controller: scrollController,
              physics: const BouncingScrollPhysics(
                parent: AlwaysScrollableScrollPhysics(),
              ),
              padding: EdgeInsets.fromLTRB(
                16,
                4,
                16,
                24 + MediaQuery.viewInsetsOf(context).bottom,
              ),
              children: [
                QuantaSheetHeader(
                  title: context.tr('AI Engine', 'Moteur IA'),
                  closeTooltip: context.tr(
                    'Close models',
                    'Fermer les modèles',
                  ),
                ),
                const SizedBox(height: 10),
                if (_vm.showLocalLibrary) ...[
                  _hubSegmentedBar(context),
                  const SizedBox(height: 14),
                ],
                AnimatedSwitcher(
                  duration: QuantaMotion.medium,
                  switchInCurve: QuantaMotion.spring,
                  switchOutCurve: Curves.easeInCubic,
                  transitionBuilder: (child, anim) => FadeTransition(
                    opacity: anim,
                    child: SlideTransition(
                      position: Tween<Offset>(
                        begin: const Offset(0, 0.015),
                        end: Offset.zero,
                      ).animate(anim),
                      child: child,
                    ),
                  ),
                  child: Column(
                    key: ValueKey(
                      _vm.showLocalLibrary ? _hubTab : EngineHubTab.share,
                    ),
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: !_vm.showLocalLibrary
                        ? _shareClientPane(context)
                        : switch (_hubTab) {
                            EngineHubTab.models => _modelsTab(context),
                            EngineHubTab.share => _shareTab(context),
                            EngineHubTab.advanced => _advancedTab(context),
                          },
                  ),
                ),
                if (_vm.engineError case final error?)
                  Padding(
                    padding: const EdgeInsets.symmetric(vertical: 12),
                    child: SelectableText(
                      error,
                      style: TextStyle(
                        color: Theme.of(context).colorScheme.error,
                      ),
                    ),
                  ),
              ],
            );
          },
        ),
      ),
    );
  }

  Widget _hubSegmentedBar(BuildContext context) {
    final theme = Theme.of(context);
    final isDark = theme.brightness == Brightness.dark;
    final accent = isDark ? const Color(0xFF74C69D) : const Color(0xFF2D6A4F);
    final isSharing =
        _vm.remoteBridge.btEnabled ||
        _vm.remoteBridge.wifiEnabled ||
        _vm.peerTunnel.connected;
    return Container(
      padding: const EdgeInsets.all(3),
      decoration: BoxDecoration(
        color: isDark ? const Color(0xFF141416) : const Color(0xFFF4F4F5),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(
          color: isDark ? const Color(0xFF27272A) : const Color(0xFFE4E4E7),
        ),
      ),
      child: Row(
        children: [
          _pillTab(
            key: const Key('hub_tab_models'),
            label: context.tr('Models', 'Modèles'),
            selected: _hubTab == EngineHubTab.models,
            isDark: isDark,
            onTap: () {
              HapticFeedback.selectionClick();
              setState(() => _hubTab = EngineHubTab.models);
            },
          ),
          _pillTab(
            key: const Key('hub_tab_share'),
            label: context.tr('Share', 'Partager'),
            selected: _hubTab == EngineHubTab.share,
            isDark: isDark,
            dotColor: isSharing ? accent : null,
            onTap: () {
              HapticFeedback.selectionClick();
              setState(() => _hubTab = EngineHubTab.share);
              if (_vm.nativeAvailable) _vm.bridgeStatus();
            },
          ),
          _pillTab(
            key: const Key('hub_tab_advanced'),
            label: context.tr('Advanced', 'Avancé'),
            selected: _hubTab == EngineHubTab.advanced,
            isDark: isDark,
            onTap: () {
              HapticFeedback.selectionClick();
              setState(() => _hubTab = EngineHubTab.advanced);
              _vm.refreshMemory();
            },
          ),
        ],
      ),
    );
  }

  Widget _pillTab({
    required Key key,
    required String label,
    required bool selected,
    required bool isDark,
    Color? dotColor,
    required VoidCallback onTap,
  }) => Expanded(
    child: InkWell(
      key: key,
      borderRadius: BorderRadius.circular(9),
      onTap: onTap,
      child: AnimatedContainer(
        duration: QuantaMotion.fast,
        padding: const EdgeInsets.symmetric(vertical: 8, horizontal: 6),
        decoration: BoxDecoration(
          color: selected
              ? (isDark ? const Color(0xFF27272A) : Colors.white)
              : Colors.transparent,
          borderRadius: BorderRadius.circular(9),
          boxShadow: selected && !isDark
              ? [
                  BoxShadow(
                    color: Colors.black.withValues(alpha: 0.06),
                    blurRadius: 4,
                    offset: const Offset(0, 1),
                  ),
                ]
              : null,
        ),
        child: Row(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            if (dotColor != null) ...[
              Container(
                width: 6,
                height: 6,
                decoration: BoxDecoration(
                  color: dotColor,
                  shape: BoxShape.circle,
                ),
              ),
              const SizedBox(width: 5),
            ],
            Flexible(
              child: Text(
                label,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  fontSize: 13,
                  fontWeight: selected ? FontWeight.w700 : FontWeight.w500,
                ),
              ),
            ),
          ],
        ),
      ),
    ),
  );

  List<Widget> _modelsTab(BuildContext context) {
    if (!_vm.nativeAvailable) {
      return [
        Text(
          context.tr(
            'The embedded engine is available in the Android ARM64 APK.',
            'Le moteur embarqué est disponible dans l’APK Android ARM64.',
          ),
        ),
      ];
    }
    final theme = Theme.of(context);
    final isDark = theme.brightness == Brightness.dark;
    final accent = isDark ? const Color(0xFF74C69D) : const Color(0xFF2D6A4F);
    final busy = _vm.isLoading || _vm.isImporting || _vm.isBenchmarking;
    final active = _vm.localModel;
    final allModels = _vm.localFiles
        .where((file) => !file.isProjector && !file.isCompanion)
        .toList();
    final mq = _modelQuery.trim().toLowerCase();
    final models = mq.isEmpty
        ? allModels
        : allModels.where((f) => f.name.toLowerCase().contains(mq)).toList();
    final companions = _vm.localFiles
        .where((file) => file.isCompanion)
        .toList();
    final progress = _vm.importProgress;
    final dirs = _vm.modelDirectories;

    return [
      // Sub-toggle: Installed | RAM Library (Mockup 1)
      Container(
        padding: const EdgeInsets.all(3),
        decoration: BoxDecoration(
          color: isDark ? const Color(0xFF141416) : const Color(0xFFF4F4F5),
          borderRadius: BorderRadius.circular(10),
        ),
        child: Row(
          children: [
            _pillTab(
              key: const Key('models_subtab_installed'),
              label: context.tr(
                'Installed (${allModels.length})',
                'Installés (${allModels.length})',
              ),
              selected: _modelsSubTab == _ModelsSubTab.installed,
              isDark: isDark,
              onTap: () =>
                  setState(() => _modelsSubTab = _ModelsSubTab.installed),
            ),
            _pillTab(
              key: const Key('models_subtab_library'),
              label: context.tr('RAM Library', 'Bibliothèque RAM'),
              selected: _modelsSubTab == _ModelsSubTab.library,
              isDark: isDark,
              onTap: () =>
                  setState(() => _modelsSubTab = _ModelsSubTab.library),
            ),
          ],
        ),
      ),
      const SizedBox(height: 12),
      if (_modelsSubTab == _ModelsSubTab.library)
        ModelLibrarySheet(
          embedded: true,
          memory: _vm.memory,
          installedModels: _vm.localFiles,
          onOpenUrl: _vm.openUrl,
          onLoadInstalled: (m) async {
            if (!_vm.settings.useEmbedded) {
              _vm.updateSettings(_vm.settings.copyWith(useEmbedded: true));
            }
            await _vm.loadModel(m);
          },
          dropFolder: dirs?.dropFolder,
          busy: busy,
        )
      else ...[
        if (_vm.isLoading ||
            (_vm.settings.useEmbedded &&
                _vm.connectionState == EngineConnectionState.connected))
          Container(
            margin: const EdgeInsets.only(bottom: 10),
            padding: const EdgeInsets.all(12),
            decoration: BoxDecoration(
              color: isDark ? const Color(0xFF141416) : Colors.white,
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: accent.withValues(alpha: 0.45)),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Row(
                  children: [
                    if (_vm.isLoading)
                      const SizedBox.square(
                        dimension: 18,
                        child: CircularProgressIndicator(strokeWidth: 2),
                      )
                    else
                      Container(
                        width: 8,
                        height: 8,
                        decoration: BoxDecoration(
                          color: accent,
                          shape: BoxShape.circle,
                        ),
                      ),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            _vm.announcedModel,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: const TextStyle(fontWeight: FontWeight.w700),
                          ),
                          if (!_vm.isLoading)
                            Text(
                              _vm.supportsVision == true
                                  ? context.tr(
                                      'Active · Vision (${_vm.projector ?? 'built in'})',
                                      'Actif · Vision (${_vm.projector ?? 'intégrée'})',
                                    )
                                  : context.tr(
                                      'Active · Ready on device',
                                      'Actif · Prêt en local',
                                    ),
                              style: theme.textTheme.bodySmall?.copyWith(
                                color: theme.colorScheme.onSurfaceVariant,
                              ),
                            ),
                        ],
                      ),
                    ),
                    IconButton(
                      tooltip: _vm.isLoading
                          ? context.tr('Cancel loading', 'Annuler le chargement')
                          : context.tr('Unload model', 'Décharger le modèle'),
                      onPressed: _vm.unloadModel,
                      icon: const Icon(Icons.stop_circle_outlined),
                    ),
                  ],
                ),
                if (!_vm.isLoading) ...[
                  const SizedBox(height: 8),
                  Row(
                    children: [
                      Expanded(
                        child: FilledButton(
                          onPressed: () => Navigator.pop(context),
                          child: Text(
                            context.tr('Open chat', 'Ouvrir le chat'),
                          ),
                        ),
                      ),
                      const SizedBox(width: 8),
                      OutlinedButton.icon(
                        onPressed: () => setState(() {
                          _hubTab = EngineHubTab.share;
                          _shareRole = _ShareRole.host;
                        }),
                        icon: const Icon(Icons.share_outlined, size: 17),
                        label: Text(context.tr('Share', 'Partager')),
                      ),
                    ],
                  ),
                ],
              ],
            ),
          ),

        // Slim live RAM gauge card (Mockup 1)
        _compactRamCard(context, accent),
        const SizedBox(height: 10),

        if (allModels.length >= 3) ...[
          TextField(
            controller: _modelSearch,
            decoration: InputDecoration(
              prefixIcon: const Icon(Icons.search_rounded, size: 19),
              suffixIcon: _modelQuery.isNotEmpty
                  ? IconButton(
                      icon: const Icon(Icons.clear_rounded, size: 17),
                      onPressed: () {
                        _modelSearch.clear();
                        setState(() => _modelQuery = '');
                      },
                    )
                  : null,
              hintText: context.tr(
                'Filter ${allModels.length} models…',
                'Filtrer ${allModels.length} modèles…',
              ),
              isDense: true,
              border: OutlineInputBorder(
                borderRadius: BorderRadius.circular(12),
              ),
            ),
            onChanged: (v) => setState(() => _modelQuery = v),
          ),
          const SizedBox(height: 8),
        ],

        if (_vm.isImporting) ...[
          LinearProgressIndicator(
            value: progress?.total == null
                ? null
                : (progress!.bytes / progress.total!).clamp(0.0, 1.0),
          ),
          Row(
            children: [
              Expanded(
                child: Text(
                  progress?.name ??
                      context.tr('Selecting files…', 'Sélection des fichiers…'),
                  maxLines: 2,
                ),
              ),
              if (progress != null)
                TextButton(
                  onPressed: _vm.cancelImport,
                  child: Text(context.tr('Cancel', 'Annuler')),
                ),
            ],
          ),
          const SizedBox(height: 8),
        ] else if (allModels.isEmpty) ...[
          Container(
            padding: const EdgeInsets.all(14),
            decoration: BoxDecoration(
              color: theme.colorScheme.surfaceContainerHighest.withValues(
                alpha: 0.3,
              ),
              borderRadius: BorderRadius.circular(12),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  context.tr(
                    'No local GGUF model yet.',
                    'Aucun modèle GGUF installé.',
                  ),
                  style: const TextStyle(fontWeight: FontWeight.w600),
                ),
                const SizedBox(height: 4),
                Text(
                  context.tr(
                    'Import a .gguf file or browse our RAM Library to pick a fast model matched to your phone.',
                    'Importez un fichier .gguf ou ouvrez la Bibliothèque RAM pour choisir un modèle rapide adapté à votre appareil.',
                  ),
                  style: theme.textTheme.bodySmall,
                ),
                const SizedBox(height: 8),
                FilledButton.tonalIcon(
                  onPressed: () =>
                      setState(() => _modelsSubTab = _ModelsSubTab.library),
                  icon: const Icon(
                    Icons.auto_awesome_mosaic_outlined,
                    size: 17,
                  ),
                  label: Text(
                    context.tr(
                      'Browse RAM Library',
                      'Ouvrir la Bibliothèque RAM',
                    ),
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 10),
        ] else ...[
          Padding(
            padding: const EdgeInsets.only(bottom: 4),
            child: Text(
              context.tr('AVAILABLE ON DEVICE', 'MODÈLES DISPONIBLES (LOCAL)'),
              style: theme.textTheme.labelSmall?.copyWith(
                letterSpacing: 0.6,
                color: theme.colorScheme.onSurfaceVariant,
                fontWeight: FontWeight.w700,
              ),
            ),
          ),
          for (final file in models)
            _modelTile(
              file,
              busy,
              active?.id == file.id &&
                  (_vm.isLoading ||
                      _vm.connectionState == EngineConnectionState.connected),
              _pairedCompanionLabel(file, companions),
            ),
          const SizedBox(height: 8),
        ],

        // Clean bottom Import CTA (Mockup 1)
        Row(
          children: [
            Expanded(
              child: FilledButton.icon(
                onPressed: busy ? null : _import,
                icon: const Icon(Icons.file_open_outlined, size: 18),
                label: Text(
                  context.tr('Import GGUF / .pack', 'Importer GGUF / .pack'),
                ),
              ),
            ),
            const SizedBox(width: 8),
            IconButton.filledTonal(
              tooltip: context.tr(
                'Rescan model folders',
                'Rescanner les dossiers',
              ),
              onPressed: busy ? null : _vm.refreshLocalModels,
              icon: const Icon(Icons.refresh_rounded),
            ),
          ],
        ),
      ],
    ];
  }

  Widget _compactRamCard(BuildContext context, Color accent) {
    final theme = Theme.of(context);
    final mem = _vm.memory;
    final hasMem = mem != null && mem.total > 0;
    final tier = hasMem ? RamTier.fromTotalBytes(mem.total) : null;
    final freeGib = hasMem ? (mem.available / 1073741824.0) : null;
    final lang = context.appLanguage;
    return Container(
      padding: const EdgeInsets.all(11),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: 0.32,
        ),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: theme.dividerColor.withValues(alpha: 0.6)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              Expanded(
                child: Text(
                  hasMem && tier != null
                      ? context.tr(
                          '${tier.labelEn} · ${freeGib!.toStringAsFixed(1)} GiB free',
                          '${tier.labelFr} · ${freeGib.toStringAsFixed(1)} Gio libres',
                        )
                      : context.tr('Device RAM', 'Mémoire appareil'),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.bodySmall?.copyWith(
                    fontWeight: FontWeight.w600,
                    fontFeatures: const [FontFeature.tabularFigures()],
                  ),
                ),
              ),
              if (tier != null)
                Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 8,
                    vertical: 2,
                  ),
                  decoration: BoxDecoration(
                    color: accent.withValues(alpha: 0.14),
                    borderRadius: BorderRadius.circular(999),
                  ),
                  child: Text(
                    lang.text(
                      'Budget ≤ ${tier.safeModelBudgetGb.toStringAsFixed(1)} GB',
                      'Budget ≤ ${tier.safeModelBudgetGb.toStringAsFixed(1)} Go',
                    ),
                    style: TextStyle(
                      fontFamily: 'monospace',
                      fontSize: 10.5,
                      fontWeight: FontWeight.w700,
                      color: accent,
                    ),
                  ),
                ),
            ],
          ),
          if (hasMem) ...[
            const SizedBox(height: 6),
            ClipRRect(
              borderRadius: BorderRadius.circular(4),
              child: LinearProgressIndicator(
                minHeight: 5,
                value: ((mem.total - mem.available) / mem.total).clamp(0.0, 1.0),
                color: accent,
                backgroundColor: theme.colorScheme.outlineVariant.withValues(
                  alpha: 0.35,
                ),
              ),
            ),
          ],
        ],
      ),
    );
  }

  List<Widget> _shareTab(BuildContext context) {
    final isDark = Theme.of(context).brightness == Brightness.dark;
    return [
      // 2-role switcher: Share this phone | Connect (Mockup 2)
      Container(
        padding: const EdgeInsets.all(3),
        decoration: BoxDecoration(
          color: isDark ? const Color(0xFF141416) : const Color(0xFFF4F4F5),
          borderRadius: BorderRadius.circular(10),
        ),
        child: Row(
          children: [
            _pillTab(
              key: const Key('share_role_host'),
              label: context.tr('Share this phone', 'Partager ce tél.'),
              selected: _shareRole == _ShareRole.host,
              isDark: isDark,
              onTap: () => setState(() => _shareRole = _ShareRole.host),
            ),
            _pillTab(
              key: const Key('share_role_client'),
              label: context.tr('Connect', 'Se connecter'),
              selected: _shareRole == _ShareRole.client,
              isDark: isDark,
              onTap: () => setState(() => _shareRole = _ShareRole.client),
            ),
          ],
        ),
      ),
      const SizedBox(height: 12),
      if (_shareRole == _ShareRole.host)
        ..._shareHostPane(context)
      else
        ..._shareClientPane(context),
    ];
  }

  Future<void> _toggleHostBluetooth(bool enabled) async {
    if (_togglingBt) return;
    setState(() => _togglingBt = true);
    try {
      await _vm.setBluetoothBridge(enabled);
    } finally {
      if (mounted) setState(() => _togglingBt = false);
    }
  }

  Future<void> _toggleHostWifi(bool enabled) async {
    if (_togglingWifi) return;
    setState(() => _togglingWifi = true);
    try {
      await _vm.setWifiBridge(enabled);
    } finally {
      if (mounted) setState(() => _togglingWifi = false);
    }
  }

  Future<void> _requestBtDiscoverable() async {
    if (_requestingDiscoverable) return;
    setState(() => _requestingDiscoverable = true);
    try {
      final ok = await _vm.requestBluetoothDiscoverable(durationSeconds: 120);
      if (!mounted) return;
      if (ok) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text(
              context.tr(
                'Phone visible to PCs via Bluetooth for 120s — pair it in PC Bluetooth settings now.',
                'Téléphone visible par votre PC en Bluetooth pendant 120 s — appairez-le depuis le PC.',
              ),
            ),
          ),
        );
      }
    } finally {
      if (mounted) setState(() => _requestingDiscoverable = false);
    }
  }

  Future<void> _rotateHostKey() async {
    if (_rotatingKey) return;
    setState(() => _rotatingKey = true);
    try {
      final fresh = await _vm.rotateUsbApiKey();
      if (fresh != null && mounted) {
        setState(() => _pendingRotatedKey = fresh);
        final activeModel = _vm.localModel;
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text(
              context.tr(
                'New API key saved. Current key stays active until model reload.',
                'Nouvelle clé enregistrée. La clé actuelle reste active jusqu’au rechargement.',
              ),
            ),
            action: activeModel == null
                ? null
                : SnackBarAction(
                    label: context.tr('Reload now', 'Recharger'),
                    onPressed: () {
                      _vm.loadModel(activeModel);
                    },
                  ),
          ),
        );
      }
    } finally {
      if (mounted) setState(() => _rotatingKey = false);
    }
  }

  void _copySnack(String label, String value) {
    Clipboard.setData(ClipboardData(text: value));
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(context.tr('$label copied', '$label copié')),
        duration: const Duration(seconds: 2),
      ),
    );
  }

  List<Widget> _shareHostPane(BuildContext context) {
    final theme = Theme.of(context);
    final isDark = theme.brightness == Brightness.dark;
    final accent = isDark ? const Color(0xFF74C69D) : const Color(0xFF2D6A4F);
    final session = _vm.usbSession;
    final bridge = _vm.remoteBridge;

    if (session == null) {
      return [
        Container(
          padding: const EdgeInsets.all(14),
          decoration: BoxDecoration(
            color: theme.colorScheme.surfaceContainerHighest.withValues(
              alpha: 0.35,
            ),
            borderRadius: BorderRadius.circular(14),
            border: Border.all(
              color: theme.dividerColor.withValues(alpha: 0.6),
            ),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                context.tr(
                  'Load a local model first to share this phone',
                  'Chargez un modèle local pour partager ce téléphone',
                ),
                style: const TextStyle(fontWeight: FontWeight.w700),
              ),
              const SizedBox(height: 4),
              Text(
                context.tr(
                  'Once a model is running, share it over Bluetooth (Classic SPP), USB-C, or opt-in home Wi-Fi LAN.',
                  'Une fois un modèle actif, partagez-le en Bluetooth (SPP), USB-C ou Wi-Fi LAN (box) à la demande.',
                ),
                style: theme.textTheme.bodySmall,
              ),
              const SizedBox(height: 10),
              FilledButton.icon(
                onPressed: () => setState(() => _hubTab = EngineHubTab.models),
                icon: const Icon(Icons.memory_rounded, size: 17),
                label: Text(context.tr('Choose a model', 'Choisir un modèle')),
              ),
            ],
          ),
        ),
      ];
    }

    final usbPort = bridge.usbPort > 0 ? bridge.usbPort : session.port;
    // Always keep the displayed/copied key strictly synchronized with the running engine's LLAMA_API_KEY.
    final key = session.key;
    final hasPendingKey =
        _pendingRotatedKey != null && _pendingRotatedKey != session.key;
    final adbCmd = 'adb -d forward tcp:8080 tcp:$usbPort';
    final usbWatchCmd =
        'python3 bin/tarkh-bridge.py --usb --phone-port $usbPort --port 8080';
    const localWebUiUrl = 'http://127.0.0.1:8080/';
    const localEndpoint = 'http://127.0.0.1:8080/v1';
    const btCmd = 'python3 bin/tarkh-bridge.py --bt auto --port 8080';
    const serialCmd = 'python3 bin/tarkh-bridge.py --serial auto --port 8080';
    final wifiWebUrl = bridge.wifiWebUrl;
    final wifiApiUrl = bridge.wifiEndpoint;
    final wifiQrUrl = bridge.webHandoffUrl(key);
    final activeEndpoint =
        (_hostTransport == _HostTransport.wifi &&
                bridge.wifiEnabled &&
                wifiApiUrl != null)
            ? wifiApiUrl
            : localEndpoint;
    final btPairingQr = TarkhPeerPairing(
      deviceName: bridge.btDeviceName ?? 'Tarkh',
      model: 'quanta-local',
      btName: bridge.btDeviceName,
      btBlePsm: bridge.btBlePsm,
      apiKey: key,
    ).encode();

    return [
      // Hero status card
      Container(
        padding: const EdgeInsets.all(12),
        decoration: BoxDecoration(
          color: isDark ? const Color(0xFF141416) : const Color(0xFFF8F8FA),
          borderRadius: BorderRadius.circular(14),
          border: Border.all(color: accent.withValues(alpha: 0.45)),
        ),
        child: Row(
          children: [
            Container(
              width: 9,
              height: 9,
              decoration: BoxDecoration(color: accent, shape: BoxShape.circle),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    context.tr(
                      'Server ready · ${_vm.announcedModel}',
                      'Serveur prêt · ${_vm.announcedModel}',
                    ),
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: const TextStyle(fontWeight: FontWeight.w700),
                  ),
                  Text(
                    context.tr(
                      'USB :$usbPort · Secured Bearer key',
                      'USB :$usbPort · Clé Bearer sécurisée',
                    ),
                    style: theme.textTheme.bodySmall?.copyWith(
                      fontFamily: 'monospace',
                      fontSize: 11.5,
                    ),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
      const SizedBox(height: 10),

      // 3-transport pill: Bluetooth | USB-C | Wi-Fi LAN (Wi-Fi strictly opt-in, OFF by default)
      Container(
        padding: const EdgeInsets.all(3),
        decoration: BoxDecoration(
          color: isDark ? const Color(0xFF141416) : const Color(0xFFF4F4F5),
          borderRadius: BorderRadius.circular(10),
        ),
        child: Row(
          children: [
            _pillTab(
              key: const Key('host_transport_bt'),
              label: 'Bluetooth',
              selected: _hostTransport == _HostTransport.bluetooth,
              isDark: isDark,
              dotColor: bridge.btEnabled ? accent : null,
              onTap: () =>
                  setState(() => _hostTransport = _HostTransport.bluetooth),
            ),
            _pillTab(
              key: const Key('host_transport_usb'),
              label: 'USB-C',
              selected: _hostTransport == _HostTransport.usb,
              isDark: isDark,
              dotColor: accent,
              onTap: () => setState(() => _hostTransport = _HostTransport.usb),
            ),
            _pillTab(
              key: const Key('host_transport_wifi'),
              label: 'Wi-Fi LAN',
              selected: _hostTransport == _HostTransport.wifi,
              isDark: isDark,
              dotColor: bridge.wifiEnabled ? accent : null,
              onTap: () => setState(() => _hostTransport = _HostTransport.wifi),
            ),
          ],
        ),
      ),
      const SizedBox(height: 10),

      if (_hostTransport == _HostTransport.bluetooth) ...[
        Material(
          color: isDark ? const Color(0xFF141416) : Colors.white,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(14),
            side: BorderSide(
              color: bridge.btEnabled
                  ? accent.withValues(alpha: 0.45)
                  : theme.dividerColor.withValues(alpha: 0.65),
            ),
          ),
          clipBehavior: Clip.antiAlias,
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
            child: SwitchListTile.adaptive(
              key: const Key('host_bt_switch'),
              dense: true,
              contentPadding: EdgeInsets.zero,
              title: Text(
                context.tr('Bluetooth Bridge', 'Pont Bluetooth'),
                style: const TextStyle(fontWeight: FontWeight.w700),
              ),
              subtitle: Text(
                bridge.btEnabled
                    ? (bridge.btPeerName != null
                        ? context.tr(
                            'Connected: ${bridge.btPeerName}',
                            'Connecté : ${bridge.btPeerName}',
                          )
                        : context.tr(
                            'Classic SPP + BLE ready · Visible to PC & Tablet',
                            'SPP Classique + BLE prêt · PC & Tablette',
                          ))
                    : context.tr(
                        'Low-battery Classic SPP + BLE · Zero Wi-Fi needed',
                        'SPP Classique + BLE basse conso · Sans Wi-Fi',
                      ),
                style: theme.textTheme.bodySmall,
              ),
              value: bridge.btEnabled,
              onChanged: _togglingBt ? null : _toggleHostBluetooth,
            ),
          ),
        ),
        const SizedBox(height: 8),
        Wrap(
          spacing: 8,
          runSpacing: 8,
          children: [
            FilledButton.tonalIcon(
              key: const Key('host_bt_discoverable_btn'),
              onPressed: _requestingDiscoverable ? null : _requestBtDiscoverable,
              icon: const Icon(Icons.bluetooth_searching_rounded, size: 17),
              label: Text(
                context.tr(
                  'Make visible (Pair PC)',
                  'Rendre visible (Appairer PC)',
                ),
              ),
            ),
            if (bridge.btSupported && !bridge.btAdapterOn)
              OutlinedButton.icon(
                key: const Key('host_bt_enable_btn'),
                onPressed: _vm.requestEnableBluetooth,
                icon: const Icon(Icons.bluetooth_rounded, size: 16),
                label: Text(
                  context.tr('Turn on Bluetooth', 'Activer Bluetooth'),
                ),
              ),
          ],
        ),
        if (bridge.btError != null) ...[
          const SizedBox(height: 6),
          Row(
            children: [
              Expanded(
                child: Text(
                  bridge.btError!,
                  style: TextStyle(
                    color: theme.colorScheme.error,
                    fontSize: 12,
                  ),
                ),
              ),
              TextButton(
                onPressed: _vm.openBluetoothSettings,
                child: Text(context.tr('Settings', 'Réglages')),
              ),
            ],
          ),
        ],
        const SizedBox(height: 8),
        Container(
          padding: const EdgeInsets.all(12),
          decoration: BoxDecoration(
            color: isDark ? const Color(0xFF141416) : Colors.white,
            borderRadius: BorderRadius.circular(14),
            border: Border.all(
              color: theme.dividerColor.withValues(alpha: 0.65),
            ),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Text(
                context.tr(
                  '1. Tap "Make visible (Pair PC)" & pair in PC Bluetooth settings.\n'
                  '2. Turn ON Bluetooth Bridge above.\n'
                  '3. Run the PC bridge, then open http://127.0.0.1:8080/ (Web UI) or /v1 (API):',
                  '1. Touchez « Rendre visible (Appairer PC) » et appairez sur le PC.\n'
                  '2. Activez le Pont Bluetooth ci-dessus.\n'
                  '3. Lancez le pont PC, puis ouvrez http://127.0.0.1:8080/ (Web UI) ou /v1 (API) :',
                ),
                style: theme.textTheme.bodySmall,
              ),
              const SizedBox(height: 8),
              const SelectableText(
                '$btCmd\n# Windows / macOS:\n$serialCmd',
                style: TextStyle(fontFamily: 'monospace', fontSize: 11),
              ),
              const SizedBox(height: 10),
              Wrap(
                spacing: 8,
                runSpacing: 8,
                children: [
                  FilledButton.icon(
                    key: const Key('host_copy_pc_cmd'),
                    onPressed: () => _copySnack(
                      context.tr('Linux BT command', 'Commande BT Linux'),
                      btCmd,
                    ),
                    icon: const Icon(Icons.copy_rounded, size: 17),
                    label: Text(
                      context.tr('Copy Linux cmd', 'Copier cmd Linux'),
                    ),
                  ),
                  FilledButton.tonalIcon(
                    key: const Key('host_copy_serial_cmd'),
                    onPressed: () => _copySnack(
                      context.tr('Win/Mac serial command', 'Commande Win/Mac'),
                      serialCmd,
                    ),
                    icon: const Icon(Icons.usb_rounded, size: 16),
                    label: Text(
                      context.tr('Win / macOS', 'Win / macOS'),
                    ),
                  ),
                ],
              ),
            ],
          ),
        ),
        if (bridge.btEnabled) ...[
          const SizedBox(height: 10),
          Container(
            padding: const EdgeInsets.all(14),
            decoration: BoxDecoration(
              color: isDark ? const Color(0xFF141416) : Colors.white,
              borderRadius: BorderRadius.circular(14),
              border: Border.all(
                color: theme.dividerColor.withValues(alpha: 0.7),
              ),
            ),
            child: Column(
              children: [
                QrCodeView(data: btPairingQr, size: 156),
                const SizedBox(height: 8),
                Text(
                  context.tr(
                    'Scan from a Tarkh tablet or second phone',
                    'Scanner depuis une tablette Tarkh',
                  ),
                  textAlign: TextAlign.center,
                  style: theme.textTheme.bodySmall?.copyWith(
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ],
            ),
          ),
        ],
      ] else if (_hostTransport == _HostTransport.usb) ...[
        Material(
          color: isDark ? const Color(0xFF141416) : Colors.white,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(14),
            side: BorderSide(
              color: theme.dividerColor.withValues(alpha: 0.65),
            ),
          ),
          clipBehavior: Clip.antiAlias,
          child: Padding(
            padding: const EdgeInsets.all(12),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Text(
                  context.tr(
                    '1-command USB-C tunnel (Web UI + OpenAI API + non-blocking /health):',
                    'Tunnel USB-C en 1 commande (Web UI + API OpenAI + /health instantané) :',
                  ),
                  style: theme.textTheme.bodySmall,
                ),
                const SizedBox(height: 8),
                SelectableText(
                  adbCmd,
                  style: const TextStyle(
                    fontFamily: 'monospace',
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                  ),
                ),
                const SizedBox(height: 8),
                Row(
                  children: [
                    Expanded(
                      child: FilledButton.icon(
                        key: const Key('host_copy_adb_cmd'),
                        onPressed: () => _copySnack('ADB forward', adbCmd),
                        icon: const Icon(Icons.copy_rounded, size: 17),
                        label: Text(
                          context.tr('Copy ADB command', 'Copier commande ADB'),
                        ),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 10),
                ListTile(
                  dense: true,
                  contentPadding: EdgeInsets.zero,
                  leading: Icon(Icons.language_rounded, size: 19, color: accent),
                  title: Text(
                    context.tr('Zero-install PC Web UI', 'Web UI PC (0-install)'),
                    style: const TextStyle(
                      fontSize: 13,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  subtitle: const SelectableText(
                    localWebUiUrl,
                    style: TextStyle(fontFamily: 'monospace', fontSize: 12),
                  ),
                  trailing: IconButton(
                    key: const Key('host_copy_usb_webui'),
                    tooltip: context.tr('Copy Web UI URL', 'Copier URL Web UI'),
                    icon: const Icon(Icons.copy_outlined, size: 18),
                    onPressed: () => _copySnack('Web UI URL', localWebUiUrl),
                  ),
                ),
                const Divider(height: 14),
                Text(
                  context.tr(
                    'Auto-reconnect watchdog (optional):',
                    'Pont auto-reconnecté (optionnel) :',
                  ),
                  style: theme.textTheme.bodySmall,
                ),
                const SizedBox(height: 4),
                SelectableText(
                  usbWatchCmd,
                  style: const TextStyle(fontFamily: 'monospace', fontSize: 11),
                ),
                const SizedBox(height: 8),
                OutlinedButton.icon(
                  key: const Key('host_copy_usb_cmd'),
                  onPressed: () => _copySnack(
                    context.tr('USB bridge command', 'Commande pont USB'),
                    usbWatchCmd,
                  ),
                  icon: const Icon(Icons.copy_rounded, size: 16),
                  label: Text(
                    context.tr('Copy watchdog command', 'Copier commande watchdog'),
                  ),
                ),
              ],
            ),
          ),
        ),
      ] else ...[
        Material(
          color: isDark ? const Color(0xFF141416) : Colors.white,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(14),
            side: BorderSide(
              color: bridge.wifiEnabled
                  ? accent.withValues(alpha: 0.45)
                  : theme.dividerColor.withValues(alpha: 0.65),
            ),
          ),
          clipBehavior: Clip.antiAlias,
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
            child: SwitchListTile.adaptive(
              key: const Key('host_wifi_switch'),
              dense: true,
              contentPadding: EdgeInsets.zero,
              title: Text(
                context.tr('Wi-Fi LAN (Home Box / Router)', 'Wi-Fi LAN (Box / Routeur)'),
                style: const TextStyle(fontWeight: FontWeight.w700),
              ),
              subtitle: Text(
                bridge.wifiEnabled
                    ? context.tr(
                        'Active on ${bridge.wifiHost ?? bridge.lanIp}:${bridge.wifiPort} · Local router only',
                        'Actif sur ${bridge.wifiHost ?? bridge.lanIp}:${bridge.wifiPort} · Réseau local box',
                      )
                    : context.tr(
                        'Opt-in OFF by default (0 mW battery drain when OFF). Same home box LAN only.',
                        'Optionnel (désactivé par défaut, 0 impact batterie). Même box Wi-Fi uniquement.',
                      ),
                style: theme.textTheme.bodySmall,
              ),
              value: bridge.wifiEnabled,
              onChanged: _togglingWifi ? null : _toggleHostWifi,
            ),
          ),
        ),
        if (bridge.wifiError != null) ...[
          const SizedBox(height: 6),
          Text(
            bridge.wifiError!,
            style: TextStyle(color: theme.colorScheme.error, fontSize: 12),
          ),
        ],
        if (bridge.wifiEnabled && wifiWebUrl != null) ...[
          const SizedBox(height: 10),
          Material(
            color: isDark ? const Color(0xFF141416) : Colors.white,
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(14),
              side: BorderSide(color: accent.withValues(alpha: 0.45)),
            ),
            clipBehavior: Clip.antiAlias,
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  ListTile(
                    dense: true,
                    contentPadding: EdgeInsets.zero,
                    leading: Icon(Icons.language_rounded, size: 19, color: accent),
                    title: Text(
                      context.tr('Direct Web UI (Same Box)', 'Web UI directe (Même box)'),
                      style: const TextStyle(
                        fontSize: 13,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                    subtitle: SelectableText(
                      wifiWebUrl,
                      style: const TextStyle(fontFamily: 'monospace', fontSize: 12),
                    ),
                    trailing: IconButton(
                      icon: const Icon(Icons.copy_outlined, size: 18),
                      onPressed: () => _copySnack('Wi-Fi Web URL', wifiWebUrl),
                    ),
                  ),
                  if (wifiApiUrl != null)
                    ListTile(
                      dense: true,
                      contentPadding: EdgeInsets.zero,
                      leading: const Icon(Icons.api_rounded, size: 18),
                      title: Text(
                        context.tr('OpenAI LAN API', 'API OpenAI LAN'),
                        style: const TextStyle(
                          fontSize: 13,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                      subtitle: SelectableText(
                        wifiApiUrl,
                        style: const TextStyle(fontFamily: 'monospace', fontSize: 12),
                      ),
                      trailing: IconButton(
                        icon: const Icon(Icons.copy_outlined, size: 18),
                        onPressed: () => _copySnack('Wi-Fi API URL', wifiApiUrl),
                      ),
                    ),
                  ListTile(
                    dense: true,
                    contentPadding: EdgeInsets.zero,
                    leading: const Icon(Icons.key_rounded, size: 18),
                    title: Text(context.tr('Bearer API key', 'Clé API Bearer')),
                    subtitle: SelectableText(
                      _showApiKey
                          ? key
                          : '••••••••${key.length > 6 ? key.substring(key.length - 6) : ''}',
                      style: const TextStyle(fontFamily: 'monospace', fontSize: 12),
                    ),
                    trailing: IconButton(
                      tooltip: context.tr('Copy API key', 'Copier la clé'),
                      icon: const Icon(Icons.copy_outlined, size: 18),
                      onPressed: () => _copySnack('API key', key),
                    ),
                  ),
                  if (wifiQrUrl != null) ...[
                    const SizedBox(height: 8),
                    Center(child: QrCodeView(data: wifiQrUrl, size: 156)),
                    const SizedBox(height: 8),
                    Text(
                      context.tr(
                        'Scan from any laptop, tablet, or iPad on the same Wi-Fi box (0-install Web UI)',
                        'Scannez depuis un PC, tablette ou iPad sur la même box Wi-Fi (Web UI sans install)',
                      ),
                      textAlign: TextAlign.center,
                      style: theme.textTheme.bodySmall?.copyWith(
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ],
                ],
              ),
            ),
          ),
        ],
      ],

      const SizedBox(height: 10),
      // Collapsed Developer Options accordion (zero CLI clutter upfront!)
      ExpansionTile(
        key: const Key('host_dev_options_tile'),
        tilePadding: const EdgeInsets.symmetric(horizontal: 4),
        title: Text(
          context.tr(
            'Developer options (API key, OpenCode, curl)',
            'Options développeur (Clé API, OpenCode, curl)',
          ),
          style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w600),
        ),
        children: [
          if (hasPendingKey)
            Container(
              margin: const EdgeInsets.only(bottom: 8),
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
              decoration: BoxDecoration(
                color: theme.colorScheme.surfaceContainerHighest.withValues(
                  alpha: 0.45,
                ),
                borderRadius: BorderRadius.circular(10),
                border: Border.all(
                  color: theme.colorScheme.outline.withValues(alpha: 0.45),
                ),
              ),
              child: Row(
                children: [
                  Expanded(
                    child: Text(
                      context.tr(
                        'New API key queued — reload model to switch active auth.',
                        'Nouvelle clé prête — rechargez le modèle pour l’activer.',
                      ),
                      style: theme.textTheme.bodySmall,
                    ),
                  ),
                  if (_vm.localModel != null)
                    TextButton(
                      onPressed: _vm.isLoading
                          ? null
                          : () => _vm.loadModel(_vm.localModel!),
                      child: Text(context.tr('Reload', 'Recharger')),
                    ),
                ],
              ),
            ),
          ListTile(
            dense: true,
            contentPadding: EdgeInsets.zero,
            title: Text(context.tr('Bearer API key', 'Clé API Bearer')),
            subtitle: SelectableText(
              _showApiKey
                  ? key
                  : '••••••••${key.length > 6 ? key.substring(key.length - 6) : ''}',
              style: const TextStyle(fontFamily: 'monospace', fontSize: 12),
            ),
            trailing: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                IconButton(
                  tooltip: context.tr('Rotate API key', 'Renouveler la clé'),
                  icon: const Icon(Icons.refresh_rounded, size: 18),
                  onPressed: _rotatingKey ? null : _rotateHostKey,
                ),
                IconButton(
                  tooltip: context.tr('Show or hide API key', 'Afficher ou masquer la clé'),
                  icon: Icon(
                    _showApiKey
                        ? Icons.visibility_off_outlined
                        : Icons.visibility_outlined,
                    size: 18,
                  ),
                  onPressed: () => setState(() => _showApiKey = !_showApiKey),
                ),
                IconButton(
                  tooltip: context.tr('Copy API key', 'Copier la clé'),
                  icon: const Icon(Icons.copy_outlined, size: 18),
                  onPressed: () => _copySnack('API key', key),
                ),
              ],
            ),
          ),
          ListTile(
            dense: true,
            contentPadding: EdgeInsets.zero,
            title: Text(context.tr('OpenAI Base URL', 'Adresse API OpenAI')),
            subtitle: SelectableText(
              activeEndpoint,
              style: const TextStyle(fontFamily: 'monospace', fontSize: 12),
            ),
            trailing: IconButton(
              icon: const Icon(Icons.copy_outlined, size: 18),
              onPressed: () => _copySnack('Base URL', activeEndpoint),
            ),
          ),
          ListTile(
            dense: true,
            contentPadding: EdgeInsets.zero,
            title: const Text('ADB forward'),
            subtitle: SelectableText(
              adbCmd,
              style: const TextStyle(fontFamily: 'monospace', fontSize: 11.5),
            ),
            trailing: IconButton(
              icon: const Icon(Icons.copy_outlined, size: 18),
              onPressed: () => _copySnack('ADB', adbCmd),
            ),
          ),
          Padding(
            padding: const EdgeInsets.only(top: 4, bottom: 8),
            child: Wrap(
              spacing: 8,
              runSpacing: 6,
              children: [
                ActionChip(
                  label: const Text('OpenCode JSON'),
                  onPressed: () => _copySnack(
                    'OpenCode JSON',
                    '{\n  "provider": {\n    "tarkh-phone": {\n      "npm": "@ai-sdk/openai-compatible",\n      "options": { "baseURL": "$activeEndpoint", "apiKey": "$key" },\n      "models": { "quanta-local": { "name": "Tarkh Phone Compute", "tool_call": true } }\n    }\n  }\n}',
                  ),
                ),
                ActionChip(
                  label: const Text('Claude / Env'),
                  onPressed: () => _copySnack(
                    'Env',
                    'export OPENAI_BASE_URL="$activeEndpoint"\nexport OPENAI_API_KEY="$key"\nexport OPENAI_MODEL="quanta-local"',
                  ),
                ),
                ActionChip(
                  label: const Text('curl'),
                  onPressed: () => _copySnack(
                    'curl',
                    'curl -s $activeEndpoint/chat/completions -H "Authorization: Bearer $key" -H "Content-Type: application/json" -d \'{"model":"quanta-local","messages":[{"role":"user","content":"Hello"}]}\'',
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    ];
  }

  List<Widget> _advancedTab(BuildContext context) {
    final busy = _vm.isLoading || _vm.isImporting || _vm.isBenchmarking;
    final companions = _vm.localFiles
        .where((file) => file.isCompanion)
        .toList();
    final projectors = _vm.localFiles
        .where((file) => file.isProjector)
        .toList();
    final dirs = _vm.modelDirectories;

    return [
      _memoryPanel(context),
      const SizedBox(height: 8),
      _calibrationPanel(context, busy),
      const SizedBox(height: 8),
      if (dirs != null && dirs.dropFolder.isNotEmpty) ...[
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
          decoration: BoxDecoration(
            color: Theme.of(context).colorScheme.surfaceContainerHighest
                .withValues(alpha: 0.45),
            borderRadius: BorderRadius.circular(12),
            border: Border.all(
              color: Theme.of(context).dividerColor.withValues(alpha: 0.5),
            ),
          ),
          child: Row(
            children: [
              const Icon(Icons.drive_file_move_outline, size: 18),
              const SizedBox(width: 8),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      context.tr(
                        'Zero-copy USB / Files drop folder',
                        'Dossier direct USB / Fichiers (0 copie)',
                      ),
                      style: const TextStyle(
                        fontSize: 11.5,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                    Text(
                      dirs.dropFolder.replaceFirst('/storage/emulated/0', ''),
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                        fontFamily: 'monospace',
                        fontSize: 11,
                      ),
                    ),
                  ],
                ),
              ),
              IconButton(
                visualDensity: VisualDensity.compact,
                tooltip: context.tr('Copy folder path', 'Copier le chemin'),
                icon: const Icon(Icons.copy_outlined, size: 17),
                onPressed: () => _copySnack(
                  context.tr('Model folder path', 'Chemin du dossier modèles'),
                  dirs.dropFolder,
                ),
              ),
            ],
          ),
        ),
        const SizedBox(height: 8),
      ],
      if (companions.isNotEmpty)
        ExpansionTile(
          title: Text(
            context.tr(
              'Drafters & companions (${companions.length})',
              'Drafters & compagnons (${companions.length})',
            ),
          ),
          subtitle: Text(
            context.tr(
              'Auto-paired with matching models on load',
              'Associés automatiquement au chargement',
            ),
          ),
          children: [
            for (final file in companions)
              ListTile(
                leading: const Icon(Icons.bolt_outlined),
                title: Text(file.name),
                subtitle: Text(file.sizeLabel(_vm.settings.language)),
                trailing: IconButton(
                  tooltip: context.tr(
                    'Remove this companion',
                    'Retirer ce fichier compagnon',
                  ),
                  onPressed: busy ? null : () => _delete(file),
                  icon: const Icon(Icons.delete_outline),
                ),
              ),
          ],
        ),
      if (projectors.isNotEmpty)
        ExpansionTile(
          title: Text(
            context.tr(
              'Vision projectors (${projectors.length})',
              'Projecteurs de vision (${projectors.length})',
            ),
          ),
          children: [
            for (final file in projectors)
              ListTile(
                leading: const Icon(Icons.visibility_outlined),
                title: Text(file.name),
                subtitle: Text(file.sizeLabel(_vm.settings.language)),
                trailing: IconButton(
                  tooltip: context.tr(
                    'Remove this projector',
                    'Retirer ce projecteur',
                  ),
                  onPressed: busy ? null : () => _delete(file),
                  icon: const Icon(Icons.delete_outline),
                ),
              ),
          ],
        ),
      ExpansionTile(
        title: Text(context.tr('Load settings', 'Paramètres de chargement')),
        subtitle: Text(
          context.tr(
            'Apply on the next load',
            'Appliqués au prochain chargement',
          ),
        ),
        children: [
          SwitchListTile(
            title: Text(
              context.tr(
                'Simultaneous Hybrid CPU + Vulkan GPU',
                'Mode hybride simultané CPU + GPU Vulkan',
              ),
            ),
            subtitle: Text(
              context.tr(
                'Zero-penalty HOST_CACHED UMA: keeps ~20 tok/s CPU decode while running CPU + Adreno/Vulkan GPU in parallel during prefill (+37%).',
                'HOST_CACHED sans perte : garde le décodage CPU (~20 tok/s) et exécute CPU + GPU Vulkan en simultané pendant le prefill (+37 %).',
              ),
            ),
            value: _vm.settings.useGpuPrefill,
            onChanged: busy
                ? null
                : (value) => _vm.updateSettings(
                    _vm.settings.copyWith(useGpuPrefill: value),
                  ),
          ),
          SwitchListTile(
            title: Text(
              context.tr(
                'Long-Context Turbo (128k ~10 tok/s · Approximate)',
                'Turbo Long-Contexte (128k ~10 tok/s · Approximatif)',
              ),
            ),
            subtitle: Text(
              context.tr(
                'Opt-in sparse mode for 32k–128k: Quest 4k exact bounding-box retrieval + Cold Q4_0 KV (-47% spill) + Dynamic MoE skip (K≥4). Leave OFF for 100% exact dense attention.',
                'Mode sparse optionnel pour 32k–128k : Quest 4k (bounding-box exact) + KV Q4_0 froid (-47 % spill) + MoE skip dynamique (K≥4). Laisser désactivé pour une attention dense 100 % exacte.',
              ),
            ),
            value: _vm.settings.longContextTurbo,
            onChanged: busy
                ? null
                : (value) => _vm.updateSettings(
                    _vm.settings.copyWith(longContextTurbo: value),
                  ),
          ),
          ListTile(
            title: Text(context.tr('Context window', 'Fenêtre de contexte')),
            subtitle: Text(
              context.tr(
                'Up to 128k via paged UFS NAND spill beyond hot RAM.',
                'Jusqu’à 128k grâce au débordement paginé sur stockage UFS.',
              ),
            ),
            trailing: DropdownButton<int>(
              value: const [
                512,
                1024,
                2048,
                4096,
                8192,
                12288,
                16384,
                32768,
                33792,
                65536,
                131072,
              ].contains(_vm.settings.contextSize)
                  ? _vm.settings.contextSize
                  : 4096,
              items:
                  const [
                        512,
                        1024,
                        2048,
                        4096,
                        8192,
                        12288,
                        16384,
                        32768,
                        33792,
                        65536,
                        131072,
                      ]
                      .map(
                        (size) => DropdownMenuItem(
                          value: size,
                          child: Text(size == 131072 ? '128k (131072)' : '$size'),
                        ),
                      )
                      .toList(),
              onChanged: busy
                  ? null
                  : (value) {
                      if (value != null) {
                        _vm.updateSettings(
                          _vm.settings.copyWith(contextSize: value),
                        );
                      }
                    },
            ),
          ),
          _threadSetting(
            context,
            title: context.tr('Decode threads', 'Threads de décodage'),
            current: _vm.settings.threads,
            busy: busy,
            update: (value) => _vm.settings.copyWith(threads: value),
          ),
          _threadSetting(
            context,
            title: context.tr('Prefill threads', 'Threads de préremplissage'),
            current: _vm.settings.prefillThreads,
            busy: busy,
            automatic: true,
            update: (value) => _vm.settings.copyWith(prefillThreads: value),
          ),
          ListTile(
            title: Text(context.tr('KV cache format', 'Format du cache KV')),
            subtitle: Text(
              context.tr(
                'Q8 saves memory. Q4 uses a smaller cache.',
                'Q8 économise la mémoire. Q4 réduit encore le cache.',
              ),
            ),
            trailing: DropdownButton<KvCacheFormat>(
              value: _vm.settings.kvCacheFormat,
              items: const [
                DropdownMenuItem(value: KvCacheFormat.f16, child: Text('FP16')),
                DropdownMenuItem(value: KvCacheFormat.q8, child: Text('Q8')),
                DropdownMenuItem(value: KvCacheFormat.q4, child: Text('Q4')),
              ],
              onChanged: busy
                  ? null
                  : (value) {
                      if (value != null) {
                        _vm.updateSettings(
                          _vm.settings.copyWith(kvCacheFormat: value),
                        );
                      }
                    },
            ),
          ),
          ListTile(
            title: Text(
              context.tr('Alphabet / language codec', 'Alphabet / langue du modèle'),
            ),
            subtitle: Text(
              context.tr(
                'Evicts unused script weights from RAM on the same GGUF (reload to apply).',
                'Évince les alphabets inutilisés de la RAM sur le même GGUF (rechargez pour appliquer).',
              ),
            ),
            trailing: DropdownButton<String>(
              value: CodecProfile.presets.any((p) => p.spec == _vm.settings.codecSpec)
                  ? _vm.settings.codecSpec
                  : 'full',
              items: CodecProfile.presets
                  .map(
                    (preset) => DropdownMenuItem<String>(
                      value: preset.spec,
                      child: Text(
                        context.tr(preset.labelEn, preset.labelFr),
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                  )
                  .toList(),
              onChanged: busy
                  ? null
                  : (value) {
                      if (value != null) {
                        _vm.updateSettings(
                          _vm.settings.copyWith(codecSpec: value),
                        );
                      }
                    },
            ),
          ),
          ListTile(
            title: Text(
              context.tr('RAM reservation (Priority mode)', 'Réservation RAM (Mode prioritaire)'),
            ),
            subtitle: Text(
              context.tr(
                'Pins hot model weights in protected anonymous RAM so Android/OneUI stops evicting them to flash (reload to apply).',
                'Épingle les poids chauds en RAM anonyme protégée pour empêcher Android/OneUI de les évincer vers le flash (rechargez pour appliquer).',
              ),
            ),
            trailing: DropdownButton<int>(
              value: const [-1, 0, 2, 3, 4, 5, 6, 8].contains(_vm.settings.ramReserveGib)
                  ? _vm.settings.ramReserveGib
                  : -1,
              items: [
                DropdownMenuItem<int>(
                  value: -1,
                  child: Text(context.tr('Auto (zero-swap)', 'Auto (zéro swap)')),
                ),
                DropdownMenuItem<int>(
                  value: 0,
                  child: Text(context.tr('Off (OS mmap)', 'Désactivé (mmap)')),
                ),
                for (final gib in const [2, 3, 4, 5, 6, 8])
                  DropdownMenuItem<int>(
                    value: gib,
                    child: Text('$gib ${context.tr('GiB', 'Gio')}'),
                  ),
              ],
              onChanged: busy
                  ? null
                  : (value) {
                      if (value != null) {
                        _vm.updateSettings(
                          _vm.settings.copyWith(ramReserveGib: value),
                        );
                      }
                    },
            ),
          ),
        ],
      ),
    ];
  }

  Widget _threadSetting(
    BuildContext context, {
    required String title,
    required int current,
    required bool busy,
    required ChatSettings Function(int) update,
    bool automatic = false,
  }) => ListTile(
    title: Text(title),
    trailing: DropdownButton<int>(
      value: current,
      items: [
        if (automatic)
          DropdownMenuItem(value: 0, child: Text(context.tr('Auto', 'Auto'))),
        for (var threads = 1; threads <= 16; threads++)
          DropdownMenuItem(value: threads, child: Text('$threads')),
      ],
      onChanged: busy
          ? null
          : (value) {
              if (value != null) _vm.updateSettings(update(value));
            },
    ),
  );

  Widget _calibrationPanel(BuildContext context, bool busy) {
    final cal = _vm.calibration;
    return Card(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(12, 8, 12, 10),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              children: [
                const Icon(Icons.tune_rounded, size: 20),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    context.tr(
                      'Device auto-calibration',
                      'Calibrage automatique de l’appareil',
                    ),
                    style: const TextStyle(fontWeight: FontWeight.w600),
                  ),
                ),
                if (_vm.isCalibrating)
                  const SizedBox.square(
                    dimension: 18,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  )
                else
                  FilledButton.tonal(
                    onPressed: busy ? null : _vm.runCalibration,
                    child: Text(context.tr('Calibrate', 'Calibrer')),
                  ),
              ],
            ),
            const SizedBox(height: 4),
            if (cal == null)
              Text(
                context.tr(
                  'Benchmarks this phone’s DRAM bandwidth, fast CPU cluster, and Vulkan GPU (Samsung, Huawei, Pixel, Xiaomi, Nokia…).',
                  'Mesure la bande passante DRAM, les cœurs rapides et le GPU Vulkan de ce téléphone (Samsung, Huawei, Pixel, Xiaomi, Nokia…).',
                ),
                style: Theme.of(context).textTheme.bodySmall,
              )
            else ...[
              Text(
                context.tr(
                  'CPU: ${cal.bestThreads}/${cal.totalCpus} optimal threads (${cal.peakCpuGbs.toStringAsFixed(1)} GB/s DRAM)\n'
                  'GPU: ${cal.gpuName} (${cal.gpuUma ? "Vulkan UMA ${cal.gpuB32Speedup.toStringAsFixed(2)}× B=32" : "CPU-only"})\n'
                  'RAM: ${(cal.memAvailMib / 1024).toStringAsFixed(1)} / ${(cal.memTotalMib / 1024).toStringAsFixed(1)} GiB · Recommended ctx: ${cal.recommendCtx}',
                  'CPU : ${cal.bestThreads}/${cal.totalCpus} threads optimaux (${cal.peakCpuGbs.toStringAsFixed(1)} Go/s DRAM)\n'
                  'GPU : ${cal.gpuName} (${cal.gpuUma ? "Vulkan UMA ${cal.gpuB32Speedup.toStringAsFixed(2)}× B=32" : "CPU seul"})\n'
                  'RAM : ${(cal.memAvailMib / 1024).toStringAsFixed(1)} / ${(cal.memTotalMib / 1024).toStringAsFixed(1)} Gio · Contexte conseillé : ${cal.recommendCtx}',
                ),
                style: const TextStyle(fontFamily: 'monospace', fontSize: 12),
              ),
              const SizedBox(height: 8),
              Wrap(
                spacing: 8,
                runSpacing: 6,
                children: [
                  FilledButton.icon(
                    onPressed: busy
                        ? null
                        : () {
                            _vm.applyCalibration(cal);
                            ScaffoldMessenger.of(context).showSnackBar(
                              SnackBar(
                                content: Text(
                                  context.tr(
                                    'Optimal settings applied (reload model to activate)',
                                    'Réglages optimaux appliqués (rechargez le modèle)',
                                  ),
                                ),
                              ),
                            );
                          },
                    icon: const Icon(Icons.check_rounded, size: 18),
                    label: Text(
                      context.tr('Apply optimal profile', 'Appliquer le profil optimal'),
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

  Widget _memoryPanel(BuildContext context) {
    final memory = _vm.memory;
    String size(int bytes) => context.tr(
      '${(bytes / 1073741824).toStringAsFixed(2)} GiB',
      '${(bytes / 1073741824).toStringAsFixed(2)} Gio',
    );
    final available = memory != null ? size(memory.available) : '—';
    final total = memory != null ? size(memory.total) : '—';
    final model = memory?.model;
    final usage = model == null ? '—' : size(model);
    final kind = memory?.kind?.toUpperCase();
    return Card(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(12, 4, 4, 4),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            ListTile(
              contentPadding: EdgeInsets.zero,
              title: Row(
                children: [
                  Expanded(
                    child: Text(
                      context.tr('Phone memory', 'Mémoire du téléphone'),
                    ),
                  ),
                  if ((memory?.vkLockedMib ?? 0) > 0)
                    Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 7,
                        vertical: 2,
                      ),
                      decoration: BoxDecoration(
                        color: const Color(0xFF2D6A4F).withValues(alpha: 0.14),
                        borderRadius: BorderRadius.circular(999),
                      ),
                      child: Text(
                        'Vulkan ${(memory!.vkLockedMib / 1024).toStringAsFixed(1)}G',
                        style: const TextStyle(
                          fontFamily: 'monospace',
                          fontSize: 10.5,
                          fontWeight: FontWeight.w700,
                          color: Color(0xFF2D6A4F),
                        ),
                      ),
                    ),
                ],
              ),
              subtitle: Text(
                memory != null && memory.swapUsed > 64 * 1024 * 1024
                    ? context.tr(
                        '$available free of $total · ZRAM ${size(memory.swapUsed)}',
                        '$available dispo sur $total · ZRAM ${size(memory.swapUsed)}',
                      )
                    : context.tr(
                        '$available available of $total',
                        '$available disponibles sur $total',
                      ),
              ),
              trailing: IconButton(
                tooltip: context.tr('Refresh memory', 'Actualiser la mémoire'),
                onPressed: _vm.refreshMemory,
                icon: const Icon(Icons.refresh_rounded),
              ),
            ),
            if (memory != null && memory.total > 0) ...[
              Padding(
                padding: const EdgeInsets.only(right: 8, bottom: 8),
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(4),
                  child: LinearProgressIndicator(
                    minHeight: 6,
                    value: ((memory.total - memory.available) / memory.total)
                        .clamp(0.0, 1.0),
                  ),
                ),
              ),
            ],
            Padding(
              padding: const EdgeInsets.only(right: 8, bottom: 6),
              child: Wrap(
                spacing: 8,
                runSpacing: 6,
                children: [
                  FilledButton.tonalIcon(
                    onPressed: _vm.purgingRam ? null : _purgeRam,
                    icon: _vm.purgingRam
                        ? const SizedBox.square(
                            dimension: 15,
                            child: CircularProgressIndicator(strokeWidth: 2),
                          )
                        : const Icon(Icons.cleaning_services_outlined, size: 17),
                    label: Text(
                      context.tr('Purge background RAM', 'Purger la RAM'),
                    ),
                  ),
                  OutlinedButton.icon(
                    onPressed: _vm.openAirplaneSettings,
                    icon: const Icon(Icons.airplanemode_active_rounded, size: 17),
                    label: Text(
                      context.tr('Airplane mode', 'Mode avion'),
                    ),
                  ),
                ],
              ),
            ),
            if (_vm.localModel != null)
              Padding(
                padding: const EdgeInsets.only(right: 8),
                child: Text(
                  context.tr(
                    'Model process: $usage${kind != null ? ' ($kind)' : ''}',
                    'Processus du modèle : $usage${kind != null ? ' ($kind)' : ''}',
                  ),
                ),
              ),
            if (memory?.optimized == true)
              Row(
                children: [
                  Text(
                    context.tr('Optimized ARM engine', 'Moteur ARM optimisé'),
                  ),
                  if (memory!.quantaCoreIsa != 'portable') ...[
                    const SizedBox(width: 6),
                    Text(
                      '(${memory.quantaCoreIsa})',
                      style: Theme.of(context).textTheme.bodySmall,
                    ),
                  ],
                ],
              ),
            if (memory?.thermalHeadroom case final hr?)
              Padding(
                padding: const EdgeInsets.only(top: 2),
                child: Text(
                  context.tr(
                    'Thermal headroom: ${(hr * 100).clamp(0, 150).toStringAsFixed(0)}%',
                    'Marge thermique : ${(hr * 100).clamp(0, 150).toStringAsFixed(0)} %',
                  ),
                  style: Theme.of(context).textTheme.bodySmall,
                ),
              ),
            if (memory != null)
              ListTile(
                contentPadding: EdgeInsets.zero,
                dense: true,
                leading: Icon(
                  memory.ignoringBatteryOptimizations
                      ? Icons.bolt_rounded
                      : Icons.battery_alert_outlined,
                  size: 20,
                  color: memory.ignoringBatteryOptimizations
                      ? Theme.of(context).colorScheme.primary
                      : null,
                ),
                title: Text(
                  context.tr(
                    'Battery priority (unrestricted)',
                    'Priorité batterie (sans restriction)',
                  ),
                ),
                subtitle: Text(
                  memory.ignoringBatteryOptimizations
                      ? context.tr(
                          'Active — protected from OS throttling & sleep',
                          'Active — protégée contre le bridage et la mise en veille',
                        )
                      : context.tr(
                          'Exempt Tarkh from battery throttling for max tok/s',
                          'Exclure Tarkh des restrictions batterie pour un débit maximal',
                        ),
                ),
                trailing: memory.ignoringBatteryOptimizations
                    ? Icon(
                        Icons.check_circle_rounded,
                        size: 20,
                        color: Theme.of(context).colorScheme.primary,
                      )
                    : FilledButton.tonal(
                        onPressed: _vm.requestBatteryPriority,
                        child: Text(context.tr('Enable', 'Activer')),
                      ),
              ),
            if ((memory?.thermalStatus ?? 0) >= 2)
              Padding(
                padding: const EdgeInsets.only(top: 4),
                child: Text(
                  memory!.thermalStatus >= 3
                      ? context.tr(
                          'Thermal throttling: severe heat detected',
                          'Bridé thermiquement : forte chauffe détectée',
                        )
                      : context.tr(
                          'Phone is warm: speed may decrease',
                          'Téléphone chaud : le débit peut baisser',
                        ),
                  style: TextStyle(
                    color: Theme.of(context).colorScheme.error,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
            if (memory != null && memory.cacheLimit > 0) ...[
              SwitchListTile(
                contentPadding: EdgeInsets.zero,
                title: Text(
                  context.tr('Keep chat cache', 'Conserver le cache du chat'),
                ),
                subtitle: Text(
                  context.tr(
                    '${memory.cacheBytes ~/ 1048576} of ${memory.cacheLimit ~/ 1048576} MiB on this device',
                    '${memory.cacheBytes ~/ 1048576} sur ${memory.cacheLimit ~/ 1048576} Mio sur cet appareil',
                  ),
                ),
                value: _vm.settings.persistContext,
                onChanged: _vm.purgingContext
                    ? null
                    : (value) => _vm.updateSettings(
                        _vm.settings.copyWith(persistContext: value),
                      ),
              ),
              Align(
                alignment: AlignmentDirectional.centerStart,
                child: TextButton.icon(
                  onPressed: _vm.canPurgeContext ? _vm.purgeContextCache : null,
                  icon: const Icon(Icons.delete_sweep_outlined),
                  label: Text(
                    context.tr('Clear chat cache', 'Purger le cache du chat'),
                  ),
                ),
              ),
            ],
            if (_vm.isLoading || _vm.usbSession != null)
              Align(
                alignment: AlignmentDirectional.centerStart,
                child: TextButton.icon(
                  onPressed: _vm.unloadModel,
                  icon: const Icon(Icons.memory_outlined),
                  label: Text(
                    context.tr('Free model memory', 'Libérer la RAM du modèle'),
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }

  Widget _modelTile(
    LocalModel file,
    bool busy,
    bool active,
    String? pairedDrafter,
  ) {
    final sizeText = file.parts > 1
        ? context.tr(
            '${file.sizeLabel(_vm.settings.language)} · ${file.parts} shards',
            '${file.sizeLabel(_vm.settings.language)} · ${file.parts} parties',
          )
        : file.sizeLabel(_vm.settings.language);
    final srcBadge = file.isFromFolder
        ? context.tr('USB Folder', 'Dossier USB')
        : context.tr('Imported', 'Importé');
    return ListTile(
      selected: active,
      leading: Icon(active ? Icons.memory_rounded : Icons.memory_outlined),
      title: Text(file.name),
      subtitle: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: [
          Text('$sizeText · $srcBadge'),
          if (pairedDrafter != null)
            Text(
              '⚡ $pairedDrafter',
              style: const TextStyle(
                fontFamily: 'monospace',
                fontSize: 11,
                fontWeight: FontWeight.w600,
                color: Color(0xFF2D6A4F),
              ),
            ),
        ],
      ),
      onTap: busy || active ? null : () => _vm.loadModel(file),
      trailing: PopupMenuButton<String>(
        tooltip: context.tr('Model options', 'Options du modèle'),
        enabled: !busy,
        onSelected: (action) {
          if (action == 'vision') {
            _chooseProjector(file);
          } else {
            _delete(file);
          }
        },
        itemBuilder: (_) => [
          if (file.supportsLocalVision)
            PopupMenuItem(
              value: 'vision',
              child: Text(
                context.tr(
                  'Load with a projector…',
                  'Charger avec un projecteur…',
                ),
              ),
            ),
          PopupMenuItem(
            value: 'delete',
            enabled: !active,
            child: Text(
              file.isFromFolder
                  ? context.tr('Delete file', 'Supprimer le fichier')
                  : context.tr('Remove the copy', 'Retirer la copie'),
            ),
          ),
        ],
      ),
    );
  }

  List<Widget> _shareClientPane(BuildContext context) {
    final modelIds = _vm.remoteModels.map((model) => model.id).toList();
    final selected = _model.text.trim();
    final tunnel = _vm.peerTunnel;
    final theme = Theme.of(context);
    final isDark = theme.brightness == Brightness.dark;
    const forestGreen = Color(0xFF2D6A4F);

    return [
      // Tarkh-to-Tarkh Peer Compute Client Card (Mockup 2: QR + Bluetooth first!)
      Container(
        padding: const EdgeInsets.all(12),
        decoration: BoxDecoration(
          color: isDark ? const Color(0xFF141416) : const Color(0xFFF8F8FA),
          borderRadius: BorderRadius.circular(14),
          border: Border.all(
            color: tunnel.connected
                ? forestGreen.withValues(alpha: 0.55)
                : theme.dividerColor.withValues(alpha: 0.65),
          ),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                const Icon(Icons.devices_rounded, size: 18),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    context.tr(
                      'Connect to another Tarkh device',
                      'Connecter à un autre appareil Tarkh',
                    ),
                    style: const TextStyle(
                      fontWeight: FontWeight.w700,
                      fontSize: 13.5,
                    ),
                  ),
                ),
                if (tunnel.connected)
                  Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 8,
                      vertical: 3,
                    ),
                    decoration: BoxDecoration(
                      color: forestGreen.withValues(alpha: 0.14),
                      borderRadius: BorderRadius.circular(999),
                    ),
                    child: Text(
                      tunnel.transport == 'ble_l2cap' ? '● BLE' : '● BT',
                      style: const TextStyle(
                        fontFamily: 'monospace',
                        fontSize: 11,
                        fontWeight: FontWeight.w700,
                        color: forestGreen,
                      ),
                    ),
                  ),
              ],
            ),
            const SizedBox(height: 4),
            Text(
              context.tr(
                'Scan a QR or pick a paired Bluetooth device to use its local AI engine.',
                'Scannez un QR ou choisissez un appareil Bluetooth jumelé pour utiliser son moteur IA.',
              ),
              style: theme.textTheme.bodySmall,
            ),
            const SizedBox(height: 10),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: [
                FilledButton.icon(
                  onPressed: _connectingBt ? null : _scanQrCode,
                  icon: const Icon(Icons.qr_code_scanner_rounded, size: 17),
                  label: Text(
                    context.tr('Scan QR', 'Scanner QR'),
                  ),
                ),
                FilledButton.tonalIcon(
                  onPressed: _pastePairingLink,
                  icon: const Icon(Icons.content_paste_go_rounded, size: 16),
                  label: Text(
                    context.tr('Paste link', 'Coller lien'),
                  ),
                ),
                if (NativeEngine.supportsNativePeerDiscovery) ...[
                  OutlinedButton.icon(
                    onPressed: _scanningBt || _connectingBt
                        ? null
                        : _scanBtPeers,
                    icon: _scanningBt
                        ? const SizedBox.square(
                            dimension: 14,
                            child: CircularProgressIndicator(strokeWidth: 2),
                          )
                        : const Icon(Icons.bluetooth_searching_rounded, size: 16),
                    label: Text(context.tr('Bluetooth', 'Bluetooth')),
                  ),
                  OutlinedButton.icon(
                    onPressed: _scanningWifi ? null : _scanWifiPeers,
                    icon: _scanningWifi
                        ? const SizedBox.square(
                            dimension: 14,
                            child: CircularProgressIndicator(strokeWidth: 2),
                          )
                        : const Icon(Icons.wifi_find_rounded, size: 16),
                    label: const Text('Wi-Fi LAN'),
                  ),
                ],
              ],
            ),
            if (_wifiScannedOnce) ...[
              const SizedBox(height: 8),
              if (_wifiPeers.isEmpty)
                Text(
                  context.tr(
                    'No Wi-Fi LAN Tarkh server found on this box. Enable Wi-Fi LAN on the host phone first.',
                    'Aucun serveur Tarkh détecté sur cette box Wi-Fi. Activez le Wi-Fi LAN sur le téléphone hôte.',
                  ),
                  style: theme.textTheme.bodySmall,
                )
              else
                Column(
                  children: [
                    for (final peer in _wifiPeers.take(6))
                      ListTile(
                        dense: true,
                        contentPadding: EdgeInsets.zero,
                        leading: const Icon(Icons.wifi_rounded, size: 18),
                        title: Text(peer.name),
                        subtitle: Text(
                          '${peer.endpoint}${peer.model.isNotEmpty ? " · ${peer.model}" : ""}',
                          style: const TextStyle(
                            fontFamily: 'monospace',
                            fontSize: 11,
                          ),
                        ),
                        trailing: FilledButton.tonal(
                          onPressed: () {
                            _endpoint.text = peer.endpoint;
                            _connect();
                          },
                          child: Text(context.tr('Connect', 'Connecter')),
                        ),
                      ),
                  ],
                ),
            ],
            if (tunnel.connected) ...[
              const SizedBox(height: 8),
              ListTile(
                dense: true,
                contentPadding: EdgeInsets.zero,
                leading: const Icon(
                  Icons.bluetooth_connected_rounded,
                  color: forestGreen,
                  size: 20,
                ),
                title: Text(
                  tunnel.peerName ?? tunnel.peerAddress ?? 'Tarkh Peer',
                  style: const TextStyle(fontWeight: FontWeight.w600),
                ),
                subtitle: Text(
                  '${tunnel.transport == "ble_l2cap" ? "BLE L2CAP" : "RFCOMM"} · ${tunnel.endpoint ?? ""}',
                  style: const TextStyle(fontFamily: 'monospace', fontSize: 11),
                ),
                trailing: TextButton(
                  onPressed: () => _vm.disconnectPeerTunnel(),
                  child: Text(context.tr('Disconnect', 'Déconnecter')),
                ),
              ),
            ],
            if (_peerNotice != null) ...[
              const SizedBox(height: 6),
              Text(
                _peerNotice!,
                style: TextStyle(
                  fontSize: 12,
                  fontWeight: FontWeight.w500,
                  color: isDark ? const Color(0xFF74C69D) : forestGreen,
                ),
              ),
            ],
            if (_btScannedOnce) ...[
              const SizedBox(height: 8),
              if (_btPeers.error != null)
                Row(
                  children: [
                    Expanded(
                      child: Text(
                        _btPeers.error!,
                        style: TextStyle(
                          color: theme.colorScheme.error,
                          fontSize: 12,
                        ),
                      ),
                    ),
                    TextButton(
                      onPressed: _vm.openBluetoothSettings,
                      child: Text(context.tr('Settings', 'Réglages')),
                    ),
                  ],
                )
              else if (_btPeers.peers.isEmpty)
                Row(
                  children: [
                    Expanded(
                      child: Text(
                        context.tr(
                          'No paired Bluetooth phone found. Pair both devices once in Bluetooth settings.',
                          'Aucun téléphone Bluetooth jumelé. Jumelez les deux appareils une fois dans les réglages Bluetooth.',
                        ),
                        style: theme.textTheme.bodySmall,
                      ),
                    ),
                    TextButton(
                      onPressed: _vm.openBluetoothSettings,
                      child: Text(context.tr('Pair', 'Jumeler')),
                    ),
                  ],
                )
              else
                Column(
                  children: [
                    for (final peer in _btPeers.peers.take(8))
                      ListTile(
                        dense: true,
                        contentPadding: EdgeInsets.zero,
                        leading: Icon(
                          peer.tarkhDetected
                              ? Icons.bolt_rounded
                              : Icons.bluetooth_rounded,
                          size: 18,
                          color: peer.tarkhDetected ? forestGreen : null,
                        ),
                        title: Text(peer.name),
                        subtitle: Text(
                          peer.tarkhDetected
                              ? context.tr(
                                  'Tarkh server detected (${peer.transport == "ble_l2cap" ? "BLE L2CAP" : "RFCOMM"})',
                                  'Serveur Tarkh détecté (${peer.transport == "ble_l2cap" ? "BLE L2CAP" : "RFCOMM"})',
                                )
                              : '${peer.address} · ${peer.transport == "ble_l2cap" ? "BLE" : "RFCOMM"}',
                          style: const TextStyle(
                            fontFamily: 'monospace',
                            fontSize: 11,
                          ),
                        ),
                        trailing: FilledButton.tonal(
                          onPressed: _connectingBt
                              ? null
                              : () => _connectBtPeer(peer),
                          child: _connectingBt
                              ? const SizedBox.square(
                                  dimension: 14,
                                  child: CircularProgressIndicator(
                                    strokeWidth: 2,
                                  ),
                                )
                              : Text(context.tr('Connect', 'Connecter')),
                        ),
                      ),
                  ],
                ),
            ],
          ],
        ),
      ),
      const SizedBox(height: 10),
      if (!_vm.settings.useEmbedded &&
          _vm.connectionState == EngineConnectionState.connected)
        Container(
          margin: const EdgeInsets.only(bottom: 10),
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
          decoration: BoxDecoration(
            color: forestGreen.withValues(alpha: 0.10),
            borderRadius: BorderRadius.circular(12),
            border: Border.all(color: forestGreen.withValues(alpha: 0.4)),
          ),
          child: ListTile(
            dense: true,
            contentPadding: EdgeInsets.zero,
            leading: const Icon(
              Icons.check_circle_outline,
              color: forestGreen,
            ),
            title: Text(
              _vm.announcedModel,
              style: const TextStyle(fontWeight: FontWeight.w700),
            ),
            subtitle: Text(
              _vm.supportsVision == true
                  ? context.tr('Connected · Vision enabled', 'Connecté · Vision active')
                  : context.tr('Remote server connected', 'Serveur distant connecté'),
            ),
            trailing: IconButton(
              tooltip: context.tr('Copy address', 'Copier l’adresse'),
              icon: const Icon(Icons.copy_outlined, size: 18),
              onPressed: () =>
                  _copySnack('Endpoint', _vm.policy.openaiBaseUrl),
            ),
          ),
        ),
      // Collapsed Manual API URL accordion (Mockup 2: clean by default!)
      ExpansionTile(
        key: const Key('client_manual_url_tile'),
        initiallyExpanded: !_vm.showLocalLibrary,
        tilePadding: const EdgeInsets.symmetric(horizontal: 4),
        title: Text(
          context.tr(
            'Manual API URL (PC / Ollama / LM Studio)',
            'Saisie manuelle d’une URL API',
          ),
          style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w600),
        ),
        children: [
          Align(
            alignment: Alignment.centerLeft,
            child: Wrap(
              spacing: 8,
              runSpacing: 6,
              children: [
                for (final preset in const [
                  ('Tarkh :8080', 'http://127.0.0.1:8080/v1'),
                  ('Ollama :11434', 'http://127.0.0.1:11434/v1'),
                  ('LM Studio :1234', 'http://127.0.0.1:1234/v1'),
                ])
                  ActionChip(
                    label: Text(preset.$1, style: const TextStyle(fontSize: 12)),
                    onPressed: () {
                      _endpoint.text = preset.$2;
                      if (_vm.settings.useEmbedded) {
                        _vm.updateSettings(
                          _vm.settings.copyWith(useEmbedded: false),
                        );
                      }
                      _connect();
                    },
                  ),
              ],
            ),
          ),
          const SizedBox(height: 10),
          TextField(
            controller: _endpoint,
            keyboardType: TextInputType.url,
            autocorrect: false,
            decoration: InputDecoration(
              labelText: context.tr(
                'OpenAI API address',
                'Adresse de l’API OpenAI',
              ),
            ),
            onSubmitted: (_) => _connect(),
          ),
          const SizedBox(height: 10),
          TextField(
            controller: _key,
            obscureText: true,
            autocorrect: false,
            decoration: InputDecoration(
              labelText: context.tr('API key', 'Clé API'),
              helperText: context.tr(
                'Required for addresses outside loopback',
                'Obligatoire hors de la boucle locale',
              ),
            ),
            onSubmitted: (_) => _connect(),
          ),
          const SizedBox(height: 10),
          TextField(
            controller: _model,
            decoration: InputDecoration(
              labelText: context.tr('Model ID', 'Identifiant du modèle'),
              hintText: context.tr('Automatic when empty', 'Automatique si vide'),
            ),
            onSubmitted: (_) => _connect(),
          ),
          if (modelIds.isNotEmpty)
            Padding(
              padding: const EdgeInsets.only(top: 10),
              child: DropdownButtonFormField<String>(
                key: ValueKey(selected),
                initialValue: modelIds.contains(selected) ? selected : '',
                isExpanded: true,
                decoration: InputDecoration(
                  labelText: context.tr(
                    'Models available on the server',
                    'Modèles proposés par le serveur',
                  ),
                ),
                items: [
                  DropdownMenuItem(
                    value: '',
                    child: Text(
                      context.tr('Select automatically', 'Sélection automatique'),
                    ),
                  ),
                  for (final id in modelIds)
                    DropdownMenuItem(
                      value: id,
                      child: Text(id, overflow: TextOverflow.ellipsis),
                    ),
                ],
                onChanged: (id) {
                  if (id == null) return;
                  _model.text = id;
                  _connect(model: id);
                },
              ),
            ),
          const SizedBox(height: 12),
          SizedBox(
            width: double.infinity,
            child: FilledButton.icon(
              onPressed:
                  _vm.connectionState == EngineConnectionState.checking ||
                      _vm.isBenchmarking
                  ? null
                  : () {
                      if (_vm.settings.useEmbedded) {
                        _vm.updateSettings(
                          _vm.settings.copyWith(useEmbedded: false),
                        );
                      }
                      _connect();
                    },
              icon: const Icon(Icons.link_rounded),
              label: Text(context.tr('Connect to server', 'Connecter le serveur')),
            ),
          ),
          const SizedBox(height: 8),
        ],
      ),
    ];
  }
}
