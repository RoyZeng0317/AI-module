import 'package:material_ui/material_ui.dart';

import '../core/api.dart';
import '../core/app_state.dart';
import '../core/theme.dart';
import '../widgets/buttons.dart';
import '../widgets/common.dart';
import 'login.dart';

class SettingsPage extends StatefulWidget {
  const SettingsPage({super.key});
  @override
  State<SettingsPage> createState() => _SettingsPageState();
}

class _SettingsPageState extends State<SettingsPage> {
  final _server = TextEditingController();
  bool _busy = false;
  String? _error;

  @override
  void initState() {
    super.initState();
    _server.text = AppScope.read(context).api?.baseUri.toString() ?? '';
  }

  @override
  void dispose() {
    _server.dispose();
    super.dispose();
  }

  Future<void> _connect() async {
    FocusManager.instance.primaryFocus?.unfocus();
    setState(() {
      _busy = true;
      _error = null;
    });
    final app = AppScope.read(context);
    try {
      await app.connect(_server.text);
      _server.text = app.api!.baseUri.toString();
      if (mounted) toast(context, app.link == LinkState.signedOut ? '連上了，請在下面登入' : '連上了');
    } on ApiException catch (e) {
      if (mounted) setState(() => _error = e.message);
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final app = AppScope.of(context);
    final text = Theme.of(context).textTheme;
    final personas = ['sinco', ...app.commands.arguments['character'] ?? const <String>[]];
    return ListView(
      padding: const EdgeInsets.fromLTRB(20, 14, 20, 24),
      children: [
        Text('設定', style: text.titleLarge),
        const SizedBox(height: 14),
        if (!app.publicBuild) Panel(
          child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            Text('你的電腦', style: text.titleMedium),
            const SizedBox(height: 4),
            Text('填入執行 Sinco 那台電腦的網址。建議用 Tailscale，在外面也連得到，而且連線有加密。', style: text.bodySmall),
            const SizedBox(height: 14),
            TextField(
              controller: _server,
              keyboardType: TextInputType.url,
              autocorrect: false,
              textInputAction: TextInputAction.done,
              onSubmitted: (_) => _connect(),
              decoration: InputDecoration(
                labelText: '伺服器網址',
                floatingLabelBehavior: FloatingLabelBehavior.never,
                hintText: 'https://名稱.ts.net/AI-Module',
                errorText: _error,
                errorMaxLines: 4,
                filled: true,
                fillColor: Hue.raised,
                border: OutlineInputBorder(borderRadius: BorderRadius.circular(18), borderSide: BorderSide.none),
              ),
            ),
            const SizedBox(height: 14),
            GelButton(text: _busy ? '連線中' : '測試並連線', icon: Icons.bolt_rounded, busy: _busy, onTap: _connect),
          ]),
        ),
        if (!app.publicBuild) const SizedBox(height: 12),
        if (app.account != null || app.link == LinkState.signedOut) ...[const AccountPanel(), const SizedBox(height: 12)],
        Panel(
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text('顏色', style: text.titleMedium),
            const SizedBox(height: 12),
            Wrap(spacing: 10, runSpacing: 10, children: [
              for (final a in Accent.values) _Swatch(accent: a, selected: a == app.accent, onTap: () => app.setAccent(a)),
            ]),
          ]),
        ),
        if (!app.simple && personas.length > 1) ...[
          const SizedBox(height: 12),
          Panel(
            child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text('聊天角色', style: text.titleMedium),
              const SizedBox(height: 12),
              Wrap(spacing: 10, runSpacing: 10, children: [
                for (final p in personas) Pill(text: p, selected: p == app.persona, onTap: () => app.setPersona(p)),
              ]),
            ]),
          ),
        ],
        const SizedBox(height: 12),
        Panel(
          padding: const EdgeInsets.symmetric(vertical: 6),
          child: Material(
            type: MaterialType.transparency,
            child: Column(children: [
              SwitchListTile(
                title: const Text('按鈕震動回饋'),
                value: app.haptics,
                onChanged: app.setHaptics,
              ),
              SwitchListTile(
                title: const Text('減少動態效果'),
                subtitle: Text('關掉彈跳與持續動畫，也比較省電', style: text.bodySmall),
                value: app.reduceMotion,
                onChanged: app.setReduceMotion,
              ),
            ]),
          ),
        ),
      ],
    );
  }
}

class _Swatch extends StatelessWidget {
  const _Swatch({required this.accent, required this.selected, required this.onTap});
  final Accent accent;
  final bool selected;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) => Pressable(
        onTap: onTap,
        label: accent.label,
        selected: selected,
        child: AnimatedContainer(
          duration: const Duration(milliseconds: 260),
          padding: const EdgeInsets.fromLTRB(8, 8, 16, 8),
          decoration: BoxDecoration(
            color: Hue.raised,
            borderRadius: BorderRadius.circular(20),
            border: Border.all(color: selected ? accent.color : Hue.line, width: 2),
          ),
          child: Row(mainAxisSize: MainAxisSize.min, children: [
            Container(
              width: 34,
              height: 34,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                gradient: LinearGradient(colors: [accent.color, accent.partner]),
              ),
              child: selected ? const Icon(Icons.check_rounded, size: 20, color: Hue.onAccent) : null,
            ),
            const SizedBox(width: 10),
            Text(accent.label, style: const TextStyle(fontWeight: FontWeight.w700)),
          ]),
        ),
      );
}
