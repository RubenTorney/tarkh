import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../data/services/native_engine.dart';
import '../../../domain/models/app_language.dart';

enum _BridgeTab { usb, wifi, bluetooth }

class UsbDialog extends StatefulWidget {
  const UsbDialog({
    super.key,
    required this.session,
    this.onRotateKey,
    this.onLoadBridgeStatus,
    this.onSetWifiBridge,
    this.onSetBluetoothBridge,
    this.onOpenBluetoothSettings,
  });

  final EngineSession session;
  final Future<String?> Function()? onRotateKey;
  final Future<RemoteBridgeStatus> Function()? onLoadBridgeStatus;
  final Future<RemoteBridgeStatus> Function(bool enabled)? onSetWifiBridge;
  final Future<RemoteBridgeStatus> Function(bool enabled)? onSetBluetoothBridge;
  final Future<bool> Function()? onOpenBluetoothSettings;

  @override
  State<UsbDialog> createState() => _UsbDialogState();
}

class _UsbDialogState extends State<UsbDialog> {
  static const _forestGreen = Color(0xFF2D6A4F);

  _BridgeTab _tab = _BridgeTab.usb;
  bool _showKey = false;
  bool _rotating = false;
  bool _togglingWifi = false;
  bool _togglingBt = false;
  late String _activeKey = widget.session.key;
  RemoteBridgeStatus _bridge = const RemoteBridgeStatus();

  @override
  void initState() {
    super.initState();
    _refreshBridge();
  }

  Future<void> _refreshBridge() async {
    final fn = widget.onLoadBridgeStatus;
    if (fn == null) return;
    final st = await fn();
    if (!mounted) return;
    setState(() => _bridge = st);
  }

  void _copy(String label, String text) {
    Clipboard.setData(ClipboardData(text: text));
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(context.tr('$label copied', '$label copié')),
        duration: const Duration(seconds: 2),
      ),
    );
  }

  Future<void> _rotate() async {
    final cb = widget.onRotateKey;
    if (cb == null || _rotating) return;
    setState(() => _rotating = true);
    try {
      final fresh = await cb();
      if (fresh != null && mounted) {
        setState(() => _activeKey = fresh);
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text(
              context.tr(
                'New API key saved (reload model to activate)',
                'Nouvelle clé enregistrée (rechargez le modèle)',
              ),
            ),
          ),
        );
      }
    } finally {
      if (mounted) setState(() => _rotating = false);
    }
  }

  Future<void> _toggleWifi(bool enabled) async {
    final fn = widget.onSetWifiBridge;
    if (fn == null || _togglingWifi) return;
    setState(() => _togglingWifi = true);
    try {
      final st = await fn(enabled);
      if (mounted) setState(() => _bridge = st);
    } finally {
      if (mounted) setState(() => _togglingWifi = false);
    }
  }

  Future<void> _toggleBluetooth(bool enabled) async {
    final fn = widget.onSetBluetoothBridge;
    if (fn == null || _togglingBt) return;
    setState(() => _togglingBt = true);
    try {
      final st = await fn(enabled);
      if (mounted) setState(() => _bridge = st);
    } finally {
      if (mounted) setState(() => _togglingBt = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final isDark = theme.brightness == Brightness.dark;
    final port = widget.session.port;
    final adbCmd = 'adb -d forward tcp:8080 tcp:$port';
    const localEndpoint = 'http://127.0.0.1:8080/v1';
    final wifiEndpoint = _bridge.wifiEndpoint ?? 'http://<phone-ip>:$port/v1';
    const btCmd = 'python3 bin/tarkh-bridge.py --bt auto --port 8080';
    const wifiDiscoverCmd = 'python3 bin/tarkh-bridge.py --wifi-discover';

    final activeEndpoint = _tab == _BridgeTab.wifi
        ? wifiEndpoint
        : localEndpoint;
    final key = _activeKey;

    final openCodeConfig =
        '{\n'
        '  "provider": {\n'
        '    "tarkh-phone": {\n'
        '      "npm": "@ai-sdk/openai-compatible",\n'
        '      "options": {\n'
        '        "baseURL": "$activeEndpoint",\n'
        '        "apiKey": "$key"\n'
        '      },\n'
        '      "models": {\n'
        '        "quanta-local": {\n'
        '          "name": "Tarkh Phone Compute",\n'
        '          "tool_call": true,\n'
        '          "limit": { "context": 16384, "output": 4096 }\n'
        '        }\n'
        '      }\n'
        '    }\n'
        '  }\n'
        '}';

    final setupPrefix = switch (_tab) {
      _BridgeTab.usb => '$adbCmd\n',
      _BridgeTab.wifi => '# Same Wi-Fi / Hotspot (USB-C free for 45W PD charging)\n',
      _BridgeTab.bluetooth => '$btCmd &\n',
    };

    final claudeEnv =
        '$setupPrefix'
        'export OPENAI_BASE_URL="$activeEndpoint"\n'
        'export OPENAI_API_KEY="$key"\n'
        'export OPENAI_MODEL="quanta-local"';

    final clineConfig =
        'Provider: OpenAI Compatible\n'
        'Base URL: $activeEndpoint\n'
        'API Key:  $key\n'
        'Model ID: quanta-local';

    final curlCmd =
        'curl -s $activeEndpoint/chat/completions \\\n'
        '  -H "Authorization: Bearer $key" \\\n'
        '  -H "Content-Type: application/json" \\\n'
        '  -d \'{"model":"quanta-local","messages":[{"role":"user","content":"Hello from Tarkh!"}]}\'';

    const boostCmd = './bin/tarkh-usb-boost.sh --aggressive';

    final activeCount =
        1 + (_bridge.wifiEnabled ? 1 : 0) + (_bridge.btEnabled ? 1 : 0);

    return AlertDialog(
      title: Row(
        children: [
          Expanded(
            child: Text(
              context.tr(
                'Compute Server',
                'Serveur API Local',
              ),
            ),
          ),
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
            decoration: BoxDecoration(
              color: _forestGreen.withValues(alpha: 0.14),
              borderRadius: BorderRadius.circular(999),
            ),
            child: Text(
              activeCount > 1
                  ? '● :$port · ${activeCount}x'
                  : (port == 8080 ? '● :8080' : '● :$port'),
              style: const TextStyle(
                fontFamily: 'monospace',
                fontSize: 11.5,
                fontWeight: FontWeight.w700,
                color: _forestGreen,
              ),
            ),
          ),
        ],
      ),
      content: SingleChildScrollView(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            // Swiss-Monochrome 3-Mode Transport Switcher
            Container(
              padding: const EdgeInsets.all(3),
              decoration: BoxDecoration(
                color: isDark
                    ? const Color(0xFF18181B)
                    : const Color(0xFFF4F4F5),
                borderRadius: BorderRadius.circular(12),
                border: Border.all(
                  color: isDark
                      ? const Color(0xFF27272A)
                      : const Color(0xFFE4E4E7),
                ),
              ),
              child: Row(
                children: [
                  _modeTab(
                    tab: _BridgeTab.usb,
                    icon: Icons.usb_rounded,
                    label: 'USB-C',
                    live: true,
                    isDark: isDark,
                  ),
                  _modeTab(
                    tab: _BridgeTab.wifi,
                    icon: Icons.wifi_rounded,
                    label: 'Wi-Fi',
                    live: _bridge.wifiEnabled,
                    isDark: isDark,
                  ),
                  _modeTab(
                    tab: _BridgeTab.bluetooth,
                    icon: Icons.bluetooth_rounded,
                    label: 'Bluetooth',
                    live: _bridge.btEnabled,
                    isDark: isDark,
                  ),
                ],
              ),
            ),
            const SizedBox(height: 12),

            // Mode-specific transport controls
            AnimatedSwitcher(
              duration: const Duration(milliseconds: 200),
              child: switch (_tab) {
                _BridgeTab.usb => _buildUsbPane(context, adbCmd, localEndpoint),
                _BridgeTab.wifi => _buildWifiPane(
                  context,
                  wifiEndpoint,
                  wifiDiscoverCmd,
                  isDark,
                ),
                _BridgeTab.bluetooth => _buildBluetoothPane(
                  context,
                  btCmd,
                  localEndpoint,
                  isDark,
                ),
              },
            ),

            const Divider(height: 20),

            // Persistent API key (shared across USB-C, Wi-Fi LAN, and Bluetooth!)
            Row(
              children: [
                Expanded(
                  child: Text(
                    context.tr(
                      'Bearer API key (all modes)',
                      'Clé API Bearer (tous modes)',
                    ),
                    style: const TextStyle(fontWeight: FontWeight.w500),
                  ),
                ),
                if (widget.onRotateKey != null)
                  IconButton(
                    tooltip: context.tr('Rotate API key', 'Renouveler la clé'),
                    icon: const Icon(Icons.refresh_rounded, size: 19),
                    onPressed: _rotating ? null : _rotate,
                  ),
                IconButton(
                  tooltip: context.tr(
                    'Show or hide API key',
                    'Afficher ou masquer la clé',
                  ),
                  icon: Icon(
                    _showKey
                        ? Icons.visibility_off_outlined
                        : Icons.visibility_outlined,
                  ),
                  onPressed: () => setState(() => _showKey = !_showKey),
                ),
                IconButton(
                  tooltip: context.tr('Copy API key', 'Copier la clé API'),
                  icon: const Icon(Icons.copy_outlined),
                  onPressed: () => _copy(
                    context.tr('API key', 'Clé API'),
                    key,
                  ),
                ),
              ],
            ),
            if (_showKey)
              SelectableText(
                key,
                style: const TextStyle(fontFamily: 'monospace', fontSize: 11.5),
              ),
            const Divider(height: 20),
            Text(
              context.tr(
                '1-tap presets (${_tab.name.toUpperCase()})',
                'Configurations 1-clic (${_tab.name.toUpperCase()})',
              ),
              style: const TextStyle(fontWeight: FontWeight.w700),
            ),
            const SizedBox(height: 8),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: [
                OutlinedButton.icon(
                  onPressed: () => _copy('OpenCode JSON', openCodeConfig),
                  icon: const Icon(Icons.code_rounded, size: 16),
                  label: const Text('OpenCode'),
                ),
                OutlinedButton.icon(
                  onPressed: () => _copy('Claude / Shell env', claudeEnv),
                  icon: const Icon(Icons.terminal_rounded, size: 16),
                  label: const Text('Claude / Shell'),
                ),
                OutlinedButton.icon(
                  onPressed: () => _copy('Cline / Roo settings', clineConfig),
                  icon: const Icon(Icons.extension_outlined, size: 16),
                  label: const Text('Cline / Roo'),
                ),
                OutlinedButton.icon(
                  onPressed: () => _copy('curl test', curlCmd),
                  icon: const Icon(Icons.bolt_rounded, size: 16),
                  label: const Text('curl'),
                ),
                if (_tab == _BridgeTab.usb)
                  OutlinedButton.icon(
                    onPressed: () => _copy('RAM Boost command', boostCmd),
                    icon: const Icon(Icons.flight_takeoff_rounded, size: 16),
                    label: Text(context.tr('RAM Boost', 'Boost RAM')),
                  ),
              ],
            ),
          ],
        ),
      ),
      actions: [
        FilledButton(
          onPressed: () => Navigator.pop(context),
          child: Text(context.tr('Done', 'Terminer')),
        ),
      ],
    );
  }

  Widget _modeTab({
    required _BridgeTab tab,
    required IconData icon,
    required String label,
    required bool live,
    required bool isDark,
  }) {
    final selected = _tab == tab;
    return Expanded(
      child: InkWell(
        borderRadius: BorderRadius.circular(9),
        onTap: () => setState(() => _tab = tab),
        child: AnimatedContainer(
          duration: const Duration(milliseconds: 160),
          padding: const EdgeInsets.symmetric(vertical: 8, horizontal: 6),
          decoration: BoxDecoration(
            color: selected
                ? (isDark ? const Color(0xFFFAFAFA) : const Color(0xFF111111))
                : Colors.transparent,
            borderRadius: BorderRadius.circular(9),
          ),
          child: Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              Icon(
                icon,
                size: 14,
                color: selected
                    ? (isDark ? const Color(0xFF09090B) : Colors.white)
                    : (isDark ? const Color(0xFFA1A1AA) : const Color(0xFF52525B)),
              ),
              const SizedBox(width: 4),
              Flexible(
                child: Text(
                  label,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontSize: 12,
                    fontWeight: FontWeight.w600,
                    color: selected
                        ? (isDark ? const Color(0xFF09090B) : Colors.white)
                        : (isDark
                            ? const Color(0xFFD4D4D8)
                            : const Color(0xFF27272A)),
                  ),
                ),
              ),
              if (live) ...[
                const SizedBox(width: 4),
                Container(
                  width: 6,
                  height: 6,
                  decoration: const BoxDecoration(
                    color: _forestGreen,
                    shape: BoxShape.circle,
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildUsbPane(
    BuildContext context,
    String adbCmd,
    String endpoint,
  ) => Column(
    key: const ValueKey('pane-usb'),
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      Text(
        context.tr(
          'Fixed port & persistent API key over USB-C ADB loopback. Zero network exposure.',
          'Port fixe & clé API persistante via USB-C (ADB loopback). Zéro exposition réseau.',
        ),
        style: Theme.of(context).textTheme.bodySmall,
      ),
      const SizedBox(height: 8),
      _copyable(
        context.tr('1. One-time USB tunnel (ADB)', '1. Tunnel USB unique (ADB)'),
        adbCmd,
      ),
      _copyable(
        context.tr('2. OpenAI Base URL', '2. Adresse API OpenAI'),
        endpoint,
      ),
      _copyable(
        context.tr('3. Model ID', '3. Identifiant du modèle'),
        'quanta-local',
      ),
    ],
  );

  Widget _buildWifiPane(
    BuildContext context,
    String wifiEndpoint,
    String discoverCmd,
    bool isDark,
  ) => Column(
    key: const ValueKey('pane-wifi'),
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      _chargingBadge(
        context.tr(
          'Free USB-C for 45W fast charging · Local Wi-Fi / Hotspot only',
          'Libère l’USB-C pour la charge rapide 45 W · Wi-Fi / Hotspot local',
        ),
        isDark,
      ),
      const SizedBox(height: 8),
      SwitchListTile.adaptive(
        dense: true,
        contentPadding: EdgeInsets.zero,
        title: Text(
          context.tr('Expose on local Wi-Fi', 'Exposer sur le Wi-Fi local'),
          style: const TextStyle(fontWeight: FontWeight.w600),
        ),
        subtitle: Text(
          _bridge.wifiEnabled
              ? context.tr(
                  'Live on LAN · mDNS _tarkh._tcp · zero model reload',
                  'Actif sur le LAN · mDNS _tarkh._tcp · sans recharger le modèle',
                )
              : context.tr(
                  'Binds strictly to private Wi-Fi IP + enforces Bearer key',
                  'Écoute uniquement sur l’IP Wi-Fi privée + clé Bearer exigée',
                ),
          style: Theme.of(context).textTheme.bodySmall,
        ),
        value: _bridge.wifiEnabled,
        onChanged: _togglingWifi ? null : _toggleWifi,
      ),
      if (_bridge.wifiError != null) ...[
        const SizedBox(height: 4),
        Text(
          _bridge.wifiError!,
          style: TextStyle(
            color: Theme.of(context).colorScheme.error,
            fontSize: 12,
          ),
        ),
      ],
      const SizedBox(height: 4),
      _copyable(
        context.tr('1. Wi-Fi OpenAI Base URL', '1. Adresse API Wi-Fi'),
        wifiEndpoint,
      ),
      _copyable(
        context.tr('2. Optional PC auto-discovery', '2. Découverte auto sur PC'),
        discoverCmd,
      ),
      _copyable(
        context.tr('3. Model ID', '3. Identifiant du modèle'),
        'quanta-local',
      ),
    ],
  );

  Widget _buildBluetoothPane(
    BuildContext context,
    String btCmd,
    String endpoint,
    bool isDark,
  ) => Column(
    key: const ValueKey('pane-bt'),
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      _chargingBadge(
        context.tr(
          'Zero Wi-Fi & zero USB-C · Encrypted paired RFCOMM (~50K tok/s)',
          'Sans Wi-Fi ni USB-C · RFCOMM chiffré jumelé (~50k tok/s)',
        ),
        isDark,
      ),
      const SizedBox(height: 8),
      SwitchListTile.adaptive(
        dense: true,
        contentPadding: EdgeInsets.zero,
        title: Text(
          context.tr('Bluetooth RFCOMM Bridge', 'Pont Bluetooth RFCOMM'),
          style: const TextStyle(fontWeight: FontWeight.w600),
        ),
        subtitle: Text(
          _bridge.btEnabled
              ? (_bridge.btPeerName != null
                  ? context.tr(
                      '● Connected: ${_bridge.btPeerName}',
                      '● Connecté : ${_bridge.btPeerName}',
                    )
                  : context.tr(
                      'Listening as ${_bridge.btDeviceName ?? "Phone"} · waiting for paired PC…',
                      'En écoute (${_bridge.btDeviceName ?? "Téléphone"}) · en attente du PC jumelé…',
                    ))
              : context.tr(
                  'Pair phone & PC once, then run tarkh-bridge.py on your computer',
                  'Jumelez téléphone & PC une fois, puis lancez tarkh-bridge.py sur le PC',
                ),
          style: Theme.of(context).textTheme.bodySmall,
        ),
        value: _bridge.btEnabled,
        onChanged: _togglingBt ? null : _toggleBluetooth,
      ),
      if (_bridge.btError != null) ...[
        const SizedBox(height: 4),
        Row(
          children: [
            Expanded(
              child: Text(
                _bridge.btError!,
                style: TextStyle(
                  color: Theme.of(context).colorScheme.error,
                  fontSize: 12,
                ),
              ),
            ),
            if (widget.onOpenBluetoothSettings != null)
              TextButton(
                onPressed: () => widget.onOpenBluetoothSettings!(),
                child: Text(context.tr('Settings', 'Réglages')),
              ),
          ],
        ),
      ],
      const SizedBox(height: 4),
      _copyable(
        context.tr('1. Start PC Bluetooth bridge', '1. Lancer le pont Bluetooth sur PC'),
        btCmd,
      ),
      _copyable(
        context.tr('2. Local OpenAI Base URL (unchanged)', '2. Adresse API locale (identique)'),
        endpoint,
      ),
      _copyable(
        context.tr('3. Model ID', '3. Identifiant du modèle'),
        'quanta-local',
      ),
    ],
  );

  Widget _chargingBadge(String text, bool isDark) => Container(
    width: double.infinity,
    padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 7),
    decoration: BoxDecoration(
      color: _forestGreen.withValues(alpha: isDark ? 0.16 : 0.09),
      borderRadius: BorderRadius.circular(10),
      border: Border.all(
        color: _forestGreen.withValues(alpha: 0.30),
      ),
    ),
    child: Row(
      children: [
        const Icon(Icons.bolt_rounded, size: 15, color: _forestGreen),
        const SizedBox(width: 6),
        Expanded(
          child: Text(
            text,
            style: TextStyle(
              fontSize: 11.5,
              fontWeight: FontWeight.w600,
              color: isDark ? const Color(0xFF74C69D) : _forestGreen,
            ),
          ),
        ),
      ],
    ),
  );

  Widget _copyable(String title, String value) => ListTile(
    dense: true,
    contentPadding: EdgeInsets.zero,
    title: Text(title),
    subtitle: SelectableText(
      value,
      style: const TextStyle(fontFamily: 'monospace', fontSize: 12),
    ),
    trailing: IconButton(
      tooltip: context.tr('Copy $title', 'Copier $title'),
      onPressed: () => _copy(title, value),
      icon: const Icon(Icons.copy_outlined),
    ),
  );
}
