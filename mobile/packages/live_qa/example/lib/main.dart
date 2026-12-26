import 'package:material_ui/material_ui.dart';
import 'package:live_qa/live_qa.dart';

/// 單獨試用這個畫面：flutter run --dart-define=SERVER=https://<你的伺服器>/
/// 沒給 SERVER 時（網頁版）連到提供這個頁面的伺服器。
void main() {
  const server = String.fromEnvironment('SERVER');
  runApp(
    MaterialApp(
      title: '即時影像問答',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF7C5CFF), brightness: Brightness.dark),
      ),
      home: LiveQaScreen(server: server.isEmpty ? Uri.base.resolve('/') : Uri.parse(server)),
    ),
  );
}
