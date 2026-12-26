import 'dart:async';

import 'package:material_ui/material_ui.dart';

import '../core/app_state.dart';
import '../core/chat_controller.dart';
import '../core/theme.dart';
import '../widgets/buttons.dart';
import 'chat.dart';
import 'home.dart';
import 'settings.dart';
import 'vision.dart';

class Shell extends StatefulWidget {
  const Shell({super.key});
  @override
  State<Shell> createState() => _ShellState();
}

class _ShellState extends State<Shell> with WidgetsBindingObserver {
  late final AppState _app = AppScope.read(context);
  late final _chat = ChatController(_app);
  Timer? _timer;
  int _tab = 0;

  static const _tabs = [
    (Icons.blur_circular_rounded, '首頁'),
    (Icons.forum_rounded, '對話'),
    (Icons.center_focus_strong_rounded, '影像'),
    (Icons.tune_rounded, '設定'),
  ];

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    WidgetsBinding.instance.addPostFrameCallback((_) => _app.refresh());
    _startTimer();
  }

  void _startTimer() {
    _timer?.cancel();
    _timer = Timer.periodic(const Duration(seconds: 30), (_) => _app.refresh());
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) {
      _app.refresh();
      _startTimer();
    } else {
      _timer?.cancel(); // 在背景不耗電輪詢
    }
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _timer?.cancel();
    _chat.dispose();
    super.dispose();
  }

  void _go(int tab) {
    FocusManager.instance.primaryFocus?.unfocus();
    setState(() => _tab = tab);
  }

  @override
  Widget build(BuildContext context) {
    final pages = [
      HomePage(onOpenTab: _go, chat: _chat),
      ChatPage(chat: _chat),
      const VisionPage(),
      const SettingsPage(),
    ];
    return PopScope(
      canPop: _tab == 0,
      onPopInvokedWithResult: (popped, _) => popped ? null : _go(0),
      child: Scaffold(
        body: SafeArea(
          bottom: false,
          child: Stack(children: [
            // 切換時保留每一頁的狀態（輸入到一半的字、已選的照片）。
            for (final (i, page) in pages.indexed)
              Offstage(
                offstage: i != _tab,
                child: TickerMode(
                  enabled: i == _tab,
                  child: AnimatedSlide(
                    offset: Offset(i == _tab || context.calm ? 0 : (i < _tab ? -.06 : .06), 0),
                    duration: const Duration(milliseconds: 260),
                    curve: Curves.easeOutCubic,
                    child: page,
                  ),
                ),
              ),
          ]),
        ),
        bottomNavigationBar: _NavBar(tabs: _tabs, index: _tab, onTap: _go),
      ),
    );
  }
}

class _NavBar extends StatelessWidget {
  const _NavBar({required this.tabs, required this.index, required this.onTap});
  final List<(IconData, String)> tabs;
  final int index;
  final ValueChanged<int> onTap;

  @override
  Widget build(BuildContext context) {
    final color = Theme.of(context).colorScheme.primary;
    return SafeArea(
      top: false,
      minimum: const EdgeInsets.only(bottom: 10),
      child: Container(
        margin: const EdgeInsets.fromLTRB(16, 6, 16, 0),
        height: 68,
        decoration: BoxDecoration(
          color: Hue.surface,
          borderRadius: BorderRadius.circular(26),
          border: Border.all(color: Hue.line),
        ),
        child: Stack(children: [
          AnimatedAlign(
            alignment: Alignment(-1 + 2 * index / (tabs.length - 1), 0),
            duration: Duration(milliseconds: context.calm ? 0 : 460),
            curve: Curves.easeOutBack,
            child: FractionallySizedBox(
              widthFactor: 1 / tabs.length,
              child: Container(
                margin: const EdgeInsets.all(7),
                decoration: BoxDecoration(
                  color: color.withValues(alpha: .17),
                  borderRadius: BorderRadius.circular(20),
                ),
              ),
            ),
          ),
          Row(children: [
            for (final (i, (icon, label)) in tabs.indexed)
              Expanded(
                child: Pressable(
                  label: label,
                  selected: i == index,
                  depth: .1,
                  onTap: () => onTap(i),
                  child: SizedBox(
                    height: 66,
                    child: Column(mainAxisAlignment: MainAxisAlignment.center, children: [
                      AnimatedScale(
                        scale: i == index ? 1.15 : 1,
                        duration: const Duration(milliseconds: 300),
                        curve: Curves.easeOutBack,
                        child: Icon(icon, size: 23, color: i == index ? color : Hue.dim),
                      ),
                      const SizedBox(height: 4),
                      Text(label,
                          textScaler: MediaQuery.textScalerOf(context).clamp(maxScaleFactor: 1.2),
                          style: TextStyle(fontSize: 12, fontWeight: FontWeight.w700, color: i == index ? color : Hue.dim)),
                    ]),
                  ),
                ),
              ),
          ]),
        ]),
      ),
    );
  }
}
