import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'core/app_state.dart';
import 'core/theme.dart';
import 'pages/login.dart';
import 'pages/shell.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(SincoApp(state: AppState(await SharedPreferences.getInstance())));
}

class SincoApp extends StatelessWidget {
  const SincoApp({super.key, required this.state});
  final AppState state;

  @override
  Widget build(BuildContext context) => AppScope(
        state: state,
        child: Builder(
          builder: (context) => MaterialApp(
            title: 'Sinco',
            locale: const Locale.fromSubtags(languageCode: 'zh', scriptCode: 'Hant', countryCode: 'TW'),
            supportedLocales: const [Locale.fromSubtags(languageCode: 'zh', scriptCode: 'Hant', countryCode: 'TW')],
            localizationsDelegates: GlobalMaterialLocalizations.delegates,
            debugShowCheckedModeBanner: false,
            theme: sincoTheme(AppScope.of(context).accent),
            home: AppScope.of(context).publicBuild && AppScope.of(context).link == LinkState.signedOut ? const LoginPage() : const Shell(),
          ),
        ),
      );
}
