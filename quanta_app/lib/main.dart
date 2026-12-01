import 'package:material_ui/material_ui.dart';

import 'ui/core/quanta_theme.dart';
import 'ui/features/chat/chat_screen.dart';
import 'ui/features/chat/chat_view_model.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  final viewModel = ChatViewModel()..init();
  runApp(QuantaApp(viewModel: viewModel));
}

class QuantaApp extends StatelessWidget {
  const QuantaApp({super.key, required this.viewModel});

  final ChatViewModel viewModel;

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: viewModel,
      builder: (context, _) {
        return MaterialApp(
          title: 'Tarkh',
          debugShowCheckedModeBanner: false,
          theme: QuantaTheme.light(),
          darkTheme: QuantaTheme.dark(),
          themeMode: viewModel.settings.themeMode,
          locale: Locale(viewModel.settings.language.name),
          supportedLocales: const [Locale('en'), Locale('fr')],
          localizationsDelegates: GlobalMaterialLocalizations.delegates,
          home: ChatScreen(viewModel: viewModel),
        );
      },
    );
  }
}
