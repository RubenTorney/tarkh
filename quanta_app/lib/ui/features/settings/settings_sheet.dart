import 'package:material_ui/material_ui.dart';

import '../../../domain/models/app_language.dart';
import '../../../domain/models/chat_settings.dart';
import '../chat/chat_view_model.dart';

class SettingsSheet extends StatelessWidget {
  const SettingsSheet({super.key, required this.viewModel});

  final ChatViewModel viewModel;

  @override
  Widget build(BuildContext context) {
    return DraggableScrollableSheet(
      expand: false,
      initialChildSize: 0.80,
      minChildSize: 0.45,
      maxChildSize: 0.95,
      builder: (context, controller) => SafeArea(
        top: false,
        child: ListenableBuilder(
          listenable: viewModel,
          builder: (context, _) {
            final settings = viewModel.settings;
            final request = viewModel.requestSettings;
            final efforts = viewModel.availableEfforts;
            final thinkAvailable =
                settings.reasoningProtocol != ReasoningProtocol.standard;
            return ListView(
              controller: controller,
              padding: EdgeInsets.fromLTRB(
                20,
                4,
                20,
                24 + MediaQuery.viewInsetsOf(context).bottom,
              ),
              children: [
                Row(
                  children: [
                    Expanded(
                      child: Text(
                        context.tr(
                          'Generation settings',
                          'Réglages de génération',
                        ),
                        style: Theme.of(context).textTheme.titleLarge,
                      ),
                    ),
                    IconButton(
                      tooltip: context.tr(
                        'Close settings',
                        'Fermer les réglages',
                      ),
                      onPressed: () => Navigator.pop(context),
                      icon: const Icon(Icons.close_rounded),
                    ),
                  ],
                ),
                Wrap(
                  spacing: 8,
                  runSpacing: 4,
                  children: [
                    ActionChip(
                      label: Text(context.tr('Fast', 'Rapide')),
                      onPressed: () => viewModel.applyPreset('fast'),
                    ),
                    ActionChip(
                      label: Text(context.tr('Balanced', 'Équilibré')),
                      onPressed: () => viewModel.applyPreset('balanced'),
                    ),
                    ActionChip(
                      label: Text(context.tr('Deep', 'Approfondi')),
                      onPressed: () => viewModel.applyPreset('deep'),
                    ),
                  ],
                ),
                const SizedBox(height: 16),
                Text(context.tr('Appearance', 'Apparence')),
                const SizedBox(height: 8),
                SegmentedButton<ThemeMode>(
                  segments: [
                    ButtonSegment(
                      value: ThemeMode.system,
                      label: Text(context.tr('System', 'Système')),
                    ),
                    ButtonSegment(
                      value: ThemeMode.light,
                      label: Text(context.tr('Light', 'Clair')),
                    ),
                    ButtonSegment(
                      value: ThemeMode.dark,
                      label: Text(context.tr('Dark', 'Sombre')),
                    ),
                  ],
                  selected: {settings.themeMode},
                  onSelectionChanged: (value) => viewModel.updateSettings(
                    viewModel.settings.copyWith(themeMode: value.single),
                  ),
                ),
                const SizedBox(height: 12),
                DropdownButtonFormField<AppLanguage>(
                  initialValue: settings.language,
                  decoration: InputDecoration(
                    labelText: context.tr('Language', 'Langue'),
                  ),
                  items: const [
                    DropdownMenuItem(
                      value: AppLanguage.en,
                      child: Text('English'),
                    ),
                    DropdownMenuItem(
                      value: AppLanguage.fr,
                      child: Text('Français'),
                    ),
                  ],
                  onChanged: (language) {
                    if (language != null) {
                      viewModel.updateSettings(
                        viewModel.settings.copyWith(language: language),
                      );
                    }
                  },
                ),
                const SizedBox(height: 18),
                _TokenLimitField(
                  value: settings.maxTokens,
                  onChanged: (value) => viewModel.updateSettings(
                    viewModel.settings.copyWith(maxTokens: value),
                  ),
                ),
                const SizedBox(height: 12),
                Text(
                  context.tr(
                    'Temperature · ${settings.temperature.toStringAsFixed(2)}',
                    'Température · ${settings.temperature.toStringAsFixed(2)}',
                  ),
                ),
                Slider(
                  value: settings.temperature.clamp(0.0, 2.0),
                  min: 0,
                  max: 2,
                  divisions: 40,
                  label: settings.temperature.toStringAsFixed(2),
                  onChanged: (value) => viewModel.updateSettings(
                    settings.copyWith(temperature: value),
                  ),
                ),
                Text('Top-p · ${settings.topP.toStringAsFixed(2)}'),
                Slider(
                  value: settings.topP,
                  min: 0.05,
                  max: 1,
                  divisions: 19,
                  label: settings.topP.toStringAsFixed(2),
                  onChanged: (value) =>
                      viewModel.updateSettings(settings.copyWith(topP: value)),
                ),
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  title: Text(context.tr('Thinking', 'Raisonnement (Think)')),
                  subtitle: Text(
                    context.tr(
                      'Availability depends on the model and server.',
                      'Selon les capacités du modèle et du serveur.',
                    ),
                  ),
                  value: thinkAvailable && settings.think,
                  onChanged: thinkAvailable
                      ? (value) => viewModel.updateSettings(
                          settings.copyWith(think: value),
                        )
                      : null,
                ),
                DropdownButtonFormField<String>(
                  key: ValueKey((request.effort, efforts.join(','))),
                  initialValue: request.effort,
                  decoration: InputDecoration(
                    labelText: context.tr(
                      'Reasoning effort',
                      'Effort de raisonnement',
                    ),
                  ),
                  items: [
                    for (final effort in efforts)
                      DropdownMenuItem(value: effort, child: Text(effort)),
                  ],
                  onChanged: !settings.think || !thinkAvailable
                      ? null
                      : (value) {
                          if (value != null) {
                            viewModel.updateSettings(
                              settings.copyWith(effort: value),
                            );
                          }
                        },
                ),
                const SizedBox(height: 12),
                TextFormField(
                  initialValue: settings.systemPrompt,
                  minLines: 2,
                  maxLines: 4,
                  maxLength: 4000,
                  decoration: InputDecoration(
                    labelText: context.tr('System prompt', 'Consigne système'),
                    hintText: context.tr('Optional', 'Facultative'),
                    alignLabelWithHint: true,
                  ),
                  onChanged: (value) => viewModel.updateSettings(
                    viewModel.settings.copyWith(systemPrompt: value),
                  ),
                ),
                if (!settings.useEmbedded) ...[
                  const SizedBox(height: 8),
                  DropdownButtonFormField<ReasoningProtocol>(
                    initialValue: settings.reasoningProtocol,
                    decoration: InputDecoration(
                      labelText: context.tr(
                        'Server request format',
                        'Format de requête du serveur',
                      ),
                    ),
                    items: [
                      DropdownMenuItem(
                        value: ReasoningProtocol.automatic,
                        child: Text(
                          context.tr('Auto detect', 'Détection automatique'),
                        ),
                      ),
                      DropdownMenuItem(
                        value: ReasoningProtocol.standard,
                        child: Text(
                          context.tr('OpenAI-compatible', 'OpenAI compatible'),
                        ),
                      ),
                      DropdownMenuItem(
                        value: ReasoningProtocol.openAi,
                        child: Text(
                          context.tr(
                            'OpenAI with reasoning_effort',
                            'OpenAI avec reasoning_effort',
                          ),
                        ),
                      ),
                      DropdownMenuItem(
                        value: ReasoningProtocol.llamaCpp,
                        child: Text('llama.cpp / Inkling'),
                      ),
                    ],
                    onChanged: (protocol) {
                      if (protocol != null) {
                        viewModel.updateSettings(
                          settings.copyWith(reasoningProtocol: protocol),
                        );
                      }
                    },
                  ),
                ],
              ],
            );
          },
        ),
      ),
    );
  }
}

class _TokenLimitField extends StatefulWidget {
  const _TokenLimitField({required this.value, required this.onChanged});

  final int value;
  final ValueChanged<int> onChanged;

  @override
  State<_TokenLimitField> createState() => _TokenLimitFieldState();
}

class _TokenLimitFieldState extends State<_TokenLimitField> {
  final _focus = FocusNode();
  late final _controller = TextEditingController(text: '${widget.value}');

  @override
  void didUpdateWidget(covariant _TokenLimitField oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!_focus.hasFocus && oldWidget.value != widget.value) {
      _controller.text = '${widget.value}';
    }
  }

  @override
  void dispose() {
    _controller.dispose();
    _focus.dispose();
    super.dispose();
  }

  int? _parse(String? raw) {
    final value = int.tryParse(raw ?? '');
    return value != null && value >= 1 && value <= 131072 ? value : null;
  }

  @override
  Widget build(BuildContext context) => TextFormField(
    controller: _controller,
    focusNode: _focus,
    keyboardType: TextInputType.number,
    decoration: InputDecoration(
      labelText: context.tr(
        'Maximum response length',
        'Longueur maximale de réponse',
      ),
      suffixText: 'tokens',
    ),
    autovalidateMode: AutovalidateMode.onUserInteraction,
    validator: (raw) => _parse(raw) == null
        ? context.tr(
            'Enter a value between 1 and 131,072.',
            'Saisissez une valeur entre 1 et 131 072.',
          )
        : null,
    onChanged: (raw) {
      final value = _parse(raw);
      if (value != null) widget.onChanged(value);
    },
    onTapOutside: (_) => _focus.unfocus(),
    textInputAction: TextInputAction.done,
  );
}
