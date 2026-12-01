import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../../../data/services/native_engine.dart';
import '../../../domain/models/app_language.dart';

class UsbDialog extends StatefulWidget {
  const UsbDialog({super.key, required this.session});

  final EngineSession session;

  @override
  State<UsbDialog> createState() => _UsbDialogState();
}

class _UsbDialogState extends State<UsbDialog> {
  bool _showKey = false;

  void _copy(String label, String text) {
    Clipboard.setData(ClipboardData(text: text));
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(context.tr('$label copied', '$label copié')),
        duration: const Duration(seconds: 2),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final command = 'adb -d forward tcp:8080 tcp:${widget.session.port}';
    const endpoint = 'http://127.0.0.1:8080/v1';
    final key = widget.session.key;

    final openCodeConfig =
        '{\n'
        '  "provider": {\n'
        '    "quanta-phone": {\n'
        '      "npm": "@ai-sdk/openai-compatible",\n'
        '      "options": {\n'
        '        "baseURL": "$endpoint",\n'
        '        "apiKey": "$key"\n'
        '      },\n'
        '      "models": { "quanta-local": { "name": "Tarkh Phone GPU" } }\n'
        '    }\n'
        '  }\n'
        '}';

    final claudeEnv =
        '$command\n'
        'export OPENAI_BASE_URL="$endpoint"\n'
        'export OPENAI_API_KEY="$key"\n'
        'export OPENAI_MODEL="quanta-local"';

    final curlCmd =
        'curl -s $endpoint/chat/completions \\\n'
        '  -H "Authorization: Bearer $key" \\\n'
        '  -H "Content-Type: application/json" \\\n'
        '  -d \'{"model":"quanta-local","messages":[{"role":"user","content":"Hello from USB GPU!"}]}\'';

    return AlertDialog(
      title: Text(
        context.tr(
          'USB Compute Server (External Phone GPU)',
          'Serveur de calcul USB (GPU externe)',
        ),
      ),
      content: SingleChildScrollView(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              context.tr(
                'Use this phone as a private external inference server over USB3 for Claude Code, OpenCode, Continue, or any OpenAI-compatible tool.',
                'Utilisez ce téléphone comme serveur d’inférence externe privé en USB3 pour Claude Code, OpenCode, Continue ou tout outil compatible OpenAI.',
              ),
            ),
            const SizedBox(height: 10),
            _copyable(
              context.tr('1. USB tunnel (ADB)', '1. Tunnel USB (ADB)'),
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
                      'Session API key',
                      'Clé API de cette session',
                    ),
                    style: const TextStyle(fontWeight: FontWeight.w500),
                  ),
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
                'Configurations prêtes à coller',
              ),
              style: const TextStyle(fontWeight: FontWeight.w700),
            ),
            const SizedBox(height: 8),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: [
                OutlinedButton.icon(
                  onPressed: () => _copy('OpenCode config', openCodeConfig),
                  icon: const Icon(Icons.code_rounded, size: 16),
                  label: const Text('OpenCode JSON'),
                ),
                OutlinedButton.icon(
                  onPressed: () => _copy('Shell / Claude env', claudeEnv),
                  icon: const Icon(Icons.terminal_rounded, size: 16),
                  label: const Text('Shell / CLI'),
                ),
                OutlinedButton.icon(
                  onPressed: () => _copy('curl test', curlCmd),
                  icon: const Icon(Icons.bolt_rounded, size: 16),
                  label: const Text('curl test'),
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
