import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../data/services/native_engine.dart';
import '../../../domain/models/app_language.dart';

class UsbDialog extends StatefulWidget {
  const UsbDialog({
    super.key,
    required this.session,
    this.onRotateKey,
  });

  final EngineSession session;
  final Future<String?> Function()? onRotateKey;

  @override
  State<UsbDialog> createState() => _UsbDialogState();
}

class _UsbDialogState extends State<UsbDialog> {
  bool _showKey = false;
  bool _rotating = false;
  late String _activeKey = widget.session.key;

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

  @override
  Widget build(BuildContext context) {
    final port = widget.session.port;
    final command = 'adb -d forward tcp:8080 tcp:$port';
    const endpoint = 'http://127.0.0.1:8080/v1';
    final key = _activeKey;

    final openCodeConfig =
        '{\n'
        '  "provider": {\n'
        '    "tarkh-phone": {\n'
        '      "npm": "@ai-sdk/openai-compatible",\n'
        '      "options": {\n'
        '        "baseURL": "$endpoint",\n'
        '        "apiKey": "$key"\n'
        '      },\n'
        '      "models": {\n'
        '        "quanta-local": {\n'
        '          "name": "Tarkh Phone GPU",\n'
        '          "tool_call": true,\n'
        '          "limit": { "context": 16384, "output": 4096 }\n'
        '        }\n'
        '      }\n'
        '    }\n'
        '  }\n'
        '}';

    final claudeEnv =
        '$command\n'
        'export OPENAI_BASE_URL="$endpoint"\n'
        'export OPENAI_API_KEY="$key"\n'
        'export OPENAI_MODEL="quanta-local"';

    final clineConfig =
        'Provider: OpenAI Compatible\n'
        'Base URL: $endpoint\n'
        'API Key:  $key\n'
        'Model ID: quanta-local';

    final curlCmd =
        'curl -s $endpoint/chat/completions \\\n'
        '  -H "Authorization: Bearer $key" \\\n'
        '  -H "Content-Type: application/json" \\\n'
        '  -d \'{"model":"quanta-local","messages":[{"role":"user","content":"Hello from USB GPU!"}]}\'';

    const boostCmd = './bin/tarkh-usb-boost.sh --aggressive';

    return AlertDialog(
      title: Row(
        children: [
          Expanded(
            child: Text(
              context.tr(
                'USB Compute Server',
                'Serveur USB-C (GPU Externe)',
              ),
            ),
          ),
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
            decoration: BoxDecoration(
              color: const Color(0xFF2D6A4F).withValues(alpha: 0.14),
              borderRadius: BorderRadius.circular(999),
            ),
            child: Text(
              port == 8080 ? '● :8080' : '● :$port',
              style: const TextStyle(
                fontFamily: 'monospace',
                fontSize: 11.5,
                fontWeight: FontWeight.w700,
                color: Color(0xFF2D6A4F),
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
            Text(
              context.tr(
                'Fixed port & persistent API key: configure OpenCode, Claude Code, or Cline once — switching models keeps the exact same endpoint.',
                'Port fixe & clé API persistante : configurez OpenCode, Claude Code ou Cline une seule fois — changer de modèle garde la même adresse.',
              ),
              style: Theme.of(context).textTheme.bodySmall,
            ),
            const SizedBox(height: 10),
            _copyable(
              context.tr('1. One-time USB tunnel (ADB)', '1. Tunnel USB unique (ADB)'),
              command,
            ),
            _copyable(
              context.tr('2. OpenAI Base URL', '2. Adresse API OpenAI'),
              endpoint,
            ),
            _copyable(
              context.tr('3. Model ID', '3. Identifiant du modèle'),
              'quanta-local',
            ),
            Row(
              children: [
                Expanded(
                  child: Text(
                    context.tr(
                      'Persistent API key',
                      'Clé API persistante',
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
                '1-tap presets for dev tools',
                'Configurations 1-clic',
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
                OutlinedButton.icon(
                  onPressed: () => _copy('RAM Boost command', boostCmd),
                  icon: const Icon(Icons.flight_takeoff_rounded, size: 16),
                  label: Text(context.tr('RAM Boost', 'Boost RAM')),
                ),
              ],
            ),
            const SizedBox(height: 12),
            Text(
              context.tr(
                'Tip: Keep the model loaded. Remove the USB tunnel with: adb -d forward --remove tcp:8080',
                'Astuce : gardez le modèle chargé. Fermez le tunnel avec : adb -d forward --remove tcp:8080',
              ),
              style: Theme.of(context).textTheme.bodySmall,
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
