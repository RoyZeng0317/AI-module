import 'package:material_ui/material_ui.dart';

import '../core/api.dart';
import '../core/app_state.dart';
import '../core/theme.dart';
import '../widgets/buttons.dart';
import '../widgets/common.dart';
import '../widgets/orb.dart';

/// 對外公開的版本一打開就是這個畫面；登入後由 main.dart 換成主畫面。
class LoginPage extends StatefulWidget {
  const LoginPage({super.key});
  @override
  State<LoginPage> createState() => _LoginPageState();
}

class _LoginPageState extends State<LoginPage> {
  @override
  void initState() {
    super.initState();
    // 用到一半登入過期：語音、即時影像這些疊在上面的畫面也要收起來
    WidgetsBinding.instance.addPostFrameCallback((_) => Navigator.of(context).popUntil((r) => r.isFirst));
  }

  @override
  Widget build(BuildContext context) => Scaffold(
        body: SafeArea(
          child: Center(
            child: SingleChildScrollView(
              padding: const EdgeInsets.all(24),
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 420),
                child: Column(children: [
                  const SincoOrb(size: 180, mood: OrbMood.idle),
                  Text('Sinco', style: Theme.of(context).textTheme.headlineMedium),
                  const SizedBox(height: 20),
                  const Panel(child: LoginForm()),
                ]),
              ),
            ),
          ),
        ),
      );
}

/// 登入與註冊共用的表單；管理員也從這裡登入。
class LoginForm extends StatefulWidget {
  const LoginForm({super.key});
  @override
  State<LoginForm> createState() => _LoginFormState();
}

class _LoginFormState extends State<LoginForm> {
  bool _register = false;

  @override
  Widget build(BuildContext context) => Column(children: [
        AccountForm(
          key: ValueKey(_register),
          fields: ['帳號', _register ? '密碼（至少 8 個字）' : '密碼'],
          action: _register ? '建立帳號' : '登入',
          onSubmit: (v) => AppScope.read(context).login(v[0], v[1], register: _register),
        ),
        const SizedBox(height: 12),
        Pill(text: _register ? '已經有帳號，直接登入' : '還沒有帳號？建立一個', onTap: () => setState(() => _register = !_register)),
      ]);
}

/// 幾個欄位加一顆按鈕；失敗的原因顯示在按鈕上面。除了「帳號」，其餘都是密碼欄。
class AccountForm extends StatefulWidget {
  const AccountForm({super.key, required this.fields, required this.action, required this.onSubmit, this.done});
  final List<String> fields;
  final String action;
  final Future<void> Function(List<String> values) onSubmit;

  /// 成功後的提示。
  final String? done;

  @override
  State<AccountForm> createState() => _AccountFormState();
}

class _AccountFormState extends State<AccountForm> {
  late final _inputs = [for (final _ in widget.fields) TextEditingController()];
  bool _busy = false;
  String? _error;

  @override
  void dispose() {
    for (final c in _inputs) {
      c.dispose();
    }
    super.dispose();
  }

  Future<void> _submit() async {
    if (_busy) return;
    FocusManager.instance.primaryFocus?.unfocus();
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      await widget.onSubmit([for (final c in _inputs) c.text]);
      if (!mounted) return;
      for (final c in _inputs) {
        c.clear();
      }
      if (widget.done != null) toast(context, widget.done!);
    } on ApiException catch (e) {
      if (mounted) setState(() => _error = e.message);
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) => AutofillGroup(
        child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
          for (final (i, label) in widget.fields.indexed) ...[
            TextField(
              controller: _inputs[i],
              obscureText: label != '帳號',
              autocorrect: false,
              enableSuggestions: false,
              autofillHints: [
                label == '帳號' ? AutofillHints.username : label.contains('至少') ? AutofillHints.newPassword : AutofillHints.password,
              ],
              textInputAction: i == widget.fields.length - 1 ? TextInputAction.done : TextInputAction.next,
              onSubmitted: i == widget.fields.length - 1 ? (_) => _submit() : null,
              decoration: InputDecoration(
                labelText: label,
                filled: true,
                fillColor: Hue.raised,
                border: OutlineInputBorder(borderRadius: BorderRadius.circular(18), borderSide: BorderSide.none),
              ),
            ),
            const SizedBox(height: 12),
          ],
          if (_error != null)
            Padding(padding: const EdgeInsets.only(bottom: 12), child: Text(_error!, style: const TextStyle(color: Hue.danger))),
          GelButton(text: _busy ? '請稍候' : widget.action, busy: _busy, onTap: _submit),
        ]),
      );
}

/// 設定裡的「我的帳號」。
class AccountPanel extends StatelessWidget {
  const AccountPanel({super.key});

  @override
  Widget build(BuildContext context) {
    final app = AppScope.of(context);
    final text = Theme.of(context).textTheme;
    final who = app.account;
    if (who == null) {
      return Panel(
        child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
          Text('登入', style: text.titleMedium),
          const SizedBox(height: 12),
          const LoginForm(),
        ]),
      );
    }
    return Panel(
      child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
        Text(who.admin ? '管理員帳號' : '我的帳號', style: text.bodySmall),
        Row(children: [
          Expanded(child: Text(who.name.isEmpty ? '管理員' : who.name, style: text.titleMedium)),
          Pill(text: '登出', onTap: app.logout),
        ]),
        if (!who.admin)
          for (final (title, note, form) in [
            (
              '更換密碼',
              '換好之後，其他裝置要重新登入。',
              AccountForm(
                fields: const ['目前的密碼', '新密碼（至少 8 個字）'],
                action: '更換密碼',
                done: '已更換密碼',
                onSubmit: (v) => app.changePassword(v[0], v[1]),
              ),
            ),
            (
              '刪除帳號',
              '帳號和所有對話都會刪除，不能復原。',
              AccountForm(fields: const ['輸入密碼確認'], action: '永久刪除我的帳號', onSubmit: (v) => app.deleteAccount(v[0])),
            ),
          ])
            Material(
              type: MaterialType.transparency,
              child: ExpansionTile(
                title: Text(title),
                tilePadding: EdgeInsets.zero,
                shape: const Border(),
                childrenPadding: const EdgeInsets.only(bottom: 12),
                expandedCrossAxisAlignment: CrossAxisAlignment.stretch,
                children: [Text(note, style: text.bodySmall), const SizedBox(height: 12), form],
              ),
            ),
      ]),
    );
  }
}
