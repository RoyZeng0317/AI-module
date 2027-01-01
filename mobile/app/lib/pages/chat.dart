import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import '../core/api.dart';
import '../core/app_state.dart';
import '../core/chat_controller.dart';
import '../core/reply.dart';
import '../core/theme.dart';
import '../widgets/buttons.dart';
import '../widgets/common.dart';
import '../widgets/linked_text.dart';
import '../widgets/orb.dart';

class ChatPage extends StatefulWidget {
  const ChatPage({super.key, required this.chat});
  final ChatController chat;

  @override
  State<ChatPage> createState() => _ChatPageState();
}

class _ChatPageState extends State<ChatPage> {
  final _input = TextEditingController();
  final _scroll = ScrollController();
  final _focus = FocusNode();
  ChatController get _chat => widget.chat;

  static const _starters = ['你可以做什麼？', '用 Python 寫一個倒數計時器', '台北今天天氣如何？'];

  @override
  void dispose() {
    _input.dispose();
    _scroll.dispose();
    _focus.dispose();
    super.dispose();
  }

  void _send([String? text]) {
    final message = text ?? _input.text;
    if (message.trim().isEmpty || _chat.thinking) return;
    _input.clear();
    _chat.send(message);
    // 清單是反向的，0 就是最新訊息。
    if (_scroll.hasClients) _scroll.jumpTo(0);
  }

  void _fill(String text) {
    _input.value = TextEditingValue(text: text, selection: TextSelection.collapsed(offset: text.length));
    _focus.requestFocus();
  }

  @override
  Widget build(BuildContext context) {
    final app = AppScope.of(context);
    return ListenableBuilder(
      listenable: _chat,
      builder: (context, _) => Column(children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(20, 12, 16, 8),
          child: Row(children: [
            Expanded(
              child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                Text(_chat.title, maxLines: 1, overflow: TextOverflow.ellipsis, style: Theme.of(context).textTheme.titleLarge),
                Text(app.persona == 'sinco' ? '和 Sinco 對話' : '和 ${app.persona} 對話',
                    maxLines: 1, overflow: TextOverflow.ellipsis, style: Theme.of(context).textTheme.bodySmall),
              ]),
            ),
            if (_chat.messages.isNotEmpty) ...[
              RoundButton(
                icon: Icons.copy_rounded,
                label: '複製整段對話',
                onTap: () {
                  Clipboard.setData(ClipboardData(text: _chat.markdown));
                  toast(context, '已複製整段對話（Markdown）');
                },
              ),
              const SizedBox(width: 8),
              RoundButton(icon: Icons.add_rounded, label: '新對話', onTap: _chat.newConversation),
              const SizedBox(width: 8),
            ],
            RoundButton(
              icon: Icons.history_rounded,
              label: '過去的對話',
              onTap: app.api == null
                  ? null
                  : () => showModalBottomSheet<void>(
                        context: context,
                        isScrollControlled: true,
                        builder: (_) => _HistorySheet(chat: _chat),
                      ),
            ),
          ]),
        ),
        Expanded(child: _chat.messages.isEmpty && !_chat.thinking ? _empty(context) : _list()),
        _composer(context, app),
      ]),
    );
  }

  Widget _empty(BuildContext context) => Center(
        child: SingleChildScrollView(
          padding: const EdgeInsets.symmetric(horizontal: 24),
          child: Column(children: [
            const SincoOrb(size: 150),
            Text('從哪裡開始？', style: Theme.of(context).textTheme.titleLarge),
            const SizedBox(height: 16),
            Wrap(alignment: WrapAlignment.center, spacing: 10, runSpacing: 10, children: [
              for (final (i, s) in _starters.indexed) Rise(order: i, child: Pill(text: s, onTap: () => _send(s))),
            ]),
          ]),
        ),
      );

  Widget _list() {
    final items = _chat.messages;
    final extra = _chat.thinking ? 1 : 0;
    return ListView.builder(
      controller: _scroll,
      reverse: true,
      padding: const EdgeInsets.fromLTRB(16, 8, 16, 12),
      itemCount: items.length + extra,
      itemBuilder: (_, i) {
        if (i < extra) return const Rise(key: ValueKey('thinking'), child: _Thinking());
        final message = items[items.length - 1 - (i - extra)];
        return Rise(
          key: ObjectKey(message),
          child: _Bubble(message: message, onRetry: message.retry == null || _chat.thinking ? null : () => _chat.retry(message)),
        );
      },
    );
  }

  Widget _composer(BuildContext context, AppState app) => Padding(
        padding: const EdgeInsets.fromLTRB(16, 4, 16, 6),
        child: ValueListenableBuilder(
          valueListenable: _input,
          builder: (context, value, _) {
            final options = suggest(app.commands, value.text);
            return Column(mainAxisSize: MainAxisSize.min, children: [
              SoftSize(
                alignment: Alignment.bottomCenter,
                child: options.isEmpty
                    ? const SizedBox(width: double.infinity)
                    : SizedBox(
                        height: 60,
                        child: ListView.separated(
                          scrollDirection: Axis.horizontal,
                          itemCount: options.length,
                          separatorBuilder: (_, _) => const SizedBox(width: 8),
                          itemBuilder: (_, i) => Center(child: Pill(text: options[i].trim(), onTap: () => _fill(options[i]))),
                        ),
                      ),
              ),
              Container(
                decoration: BoxDecoration(
                  color: Hue.surface,
                  borderRadius: BorderRadius.circular(26),
                  border: Border.all(color: Hue.line),
                ),
                padding: const EdgeInsets.all(6),
                child: Row(crossAxisAlignment: CrossAxisAlignment.end, children: [
                  if (!app.simple) RoundButton(icon: Icons.memory_rounded, label: '選擇模型，目前是 ${app.mode}', onTap: () => _pickModel(context)),
                  Expanded(
                    child: TextField(
                      controller: _input,
                      focusNode: _focus,
                      minLines: 1,
                      maxLines: 5,
                      style: Theme.of(context).textTheme.bodyLarge,
                      decoration: InputDecoration(
                        hintText: app.simple ? '問 Sinco 任何問題' : '問 Sinco，或輸入 / 看指令',
                        hintStyle: const TextStyle(color: Hue.dim),
                        hintMaxLines: 1,
                        border: InputBorder.none,
                        isDense: true,
                        contentPadding: const EdgeInsets.symmetric(horizontal: 12, vertical: 13),
                      ),
                    ),
                  ),
                  RoundButton(
                    icon: _chat.thinking ? Icons.stop_rounded : Icons.arrow_upward_rounded,
                    label: _chat.thinking ? '停止' : '送出',
                    filled: true,
                    onTap: _chat.thinking ? _chat.stop : (value.text.trim().isEmpty ? null : _send),
                  ),
                ]),
              ),
            ]);
          },
        ),
      );

  void _pickModel(BuildContext context) => showModalBottomSheet<void>(
        context: context,
        isScrollControlled: true,
        builder: (context) {
          final app = AppScope.of(context);
          return ListView(
            shrinkWrap: true,
            padding: EdgeInsets.fromLTRB(20, 0, 20, 20 + MediaQuery.paddingOf(context).bottom),
            children: [
              Text('選擇模型', style: Theme.of(context).textTheme.titleLarge),
              const SizedBox(height: 12),
              for (final mode in app.commands.modes)
                Padding(
                  padding: const EdgeInsets.only(bottom: 10),
                  child: Pill(
                    text: app.commands.modeLabels[mode] ?? mode,
                    selected: mode == app.mode,
                    onTap: () {
                      app.setMode(mode);
                      Navigator.pop(context);
                    },
                  ),
                ),
            ],
          );
        },
      );
}

class _Thinking extends StatelessWidget {
  const _Thinking();
  @override
  Widget build(BuildContext context) => Semantics(
        liveRegion: true,
        child: const Row(children: [
          SincoOrb(size: 76, mood: OrbMood.thinking),
          SizedBox(width: 6),
          Text('正在想…', style: TextStyle(color: Hue.dim)),
        ]),
      );
}

class _Bubble extends StatelessWidget {
  const _Bubble({required this.message, this.onRetry});
  final ChatMessage message;
  final VoidCallback? onRetry;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final body = Theme.of(context).textTheme.bodyLarge!;
    final user = message.sender == Sender.user;
    if (message.sender == Sender.notice) {
      return Padding(
        padding: const EdgeInsets.symmetric(vertical: 8, horizontal: 12),
        child: Text(message.text, textAlign: TextAlign.center, style: Theme.of(context).textTheme.bodySmall),
      );
    }
    final bubble = Container(
      constraints: BoxConstraints(maxWidth: MediaQuery.sizeOf(context).width * .84),
      margin: const EdgeInsets.symmetric(vertical: 6),
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 11),
      decoration: BoxDecoration(
        color: switch (message.sender) {
          Sender.user => scheme.primary,
          Sender.error => Color.alphaBlend(Hue.danger.withValues(alpha: .13), Hue.surface),
          _ => Hue.surface,
        },
        border: user ? null : Border.all(color: message.sender == Sender.error ? Hue.danger.withValues(alpha: .5) : Hue.line),
        borderRadius: BorderRadius.circular(22).copyWith(
          bottomRight: user ? const Radius.circular(6) : null,
          bottomLeft: user ? null : const Radius.circular(6),
        ),
      ),
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        if (user)
          Text(message.text, style: body.copyWith(color: Hue.onAccent))
        else
          for (final part in splitReply(message.text))
            part.code ? _CodeBlock(part.text) : _Reveal(message: message, text: part.text, style: body),
        if (onRetry != null)
          Padding(
            padding: const EdgeInsets.only(top: 10, bottom: 4),
            child: Pill(text: '再試一次', icon: Icons.refresh_rounded, onTap: onRetry),
          ),
        if (message.trace.isNotEmpty) _Trace(message.trace),
      ]),
    );
    return Align(
      alignment: user ? Alignment.centerRight : Alignment.centerLeft,
      child: GestureDetector(
        onLongPress: () {
          Clipboard.setData(ClipboardData(text: user ? message.text : plainText(message.text)));
          AppScope.read(context).tap();
          toast(context, '已複製這則訊息');
        },
        child: bubble,
      ),
    );
  }
}

/// 剛收到的回覆逐字出現；點一下就直接顯示全文。
class _Reveal extends StatefulWidget {
  const _Reveal({required this.message, required this.text, required this.style});
  final ChatMessage message;
  final String text;
  final TextStyle style;
  @override
  State<_Reveal> createState() => _RevealState();
}

class _RevealState extends State<_Reveal> with SingleTickerProviderStateMixin {
  // 用 characters 切，表情符號才不會被切成亂碼。
  late final _plain = findLinks(widget.text).map((p) => p.text).join();
  late final _chars = _plain.characters.toList();
  late final _c = AnimationController(
    vsync: this,
    duration: Duration(milliseconds: (_chars.length * 22).clamp(200, 2600)),
  )..addStatusListener((s) => s.isCompleted ? widget.message.fresh = false : null);

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (!widget.message.fresh || context.calm) {
      _c.value = 1;
    } else if (!_c.isAnimating) {
      _c.forward();
    }
  }

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => AnimatedBuilder(
        animation: _c,
        builder: (_, _) => _c.isCompleted
            ? LinkedText(widget.text, style: widget.style)
            : Semantics(
                label: _plain,
                excludeSemantics: true,
                child: GestureDetector(
                  onTap: () => _c.value = 1,
                  child: Text(_chars.take((_chars.length * _c.value).ceil()).join(), style: widget.style),
                ),
              ),
      );
}

class _CodeBlock extends StatelessWidget {
  const _CodeBlock(this.code);
  final String code;

  @override
  Widget build(BuildContext context) => Container(
        margin: const EdgeInsets.symmetric(vertical: 6),
        decoration: BoxDecoration(color: Hue.bg, borderRadius: BorderRadius.circular(16), border: Border.all(color: Hue.line)),
        child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
          Row(mainAxisAlignment: MainAxisAlignment.spaceBetween, children: [
            Padding(
              padding: const EdgeInsets.only(left: 14),
              child: Text('程式碼', style: Theme.of(context).textTheme.bodySmall),
            ),
            IconButton(
              tooltip: '複製程式碼',
              icon: const Icon(Icons.copy_rounded, size: 18, color: Hue.dim),
              onPressed: () {
                Clipboard.setData(ClipboardData(text: code));
                AppScope.read(context).tap();
                toast(context, '已複製程式碼');
              },
            ),
          ]),
          // 橫向捲動，縮排才不會因為自動換行而看不懂。
          SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            padding: const EdgeInsets.fromLTRB(14, 0, 14, 14),
            child: Text(
              code,
              style: const TextStyle(
                  fontFamily: 'monospace', fontFamilyFallback: ['Menlo', 'Courier'], fontSize: 13.5, height: 1.5),
            ),
          ),
        ]),
      );
}

class _Trace extends StatefulWidget {
  const _Trace(this.text);
  final String text;
  @override
  State<_Trace> createState() => _TraceState();
}

class _TraceState extends State<_Trace> {
  bool _open = false;
  @override
  Widget build(BuildContext context) => SoftSize(
        alignment: Alignment.topLeft,
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Pressable(
            label: _open ? '收起處理紀錄' : '查看處理紀錄',
            onTap: () => setState(() => _open = !_open),
            child: Padding(
              padding: const EdgeInsets.only(top: 12, bottom: 6),
              child: Row(mainAxisSize: MainAxisSize.min, children: [
                AnimatedRotation(
                  turns: _open ? .25 : 0,
                  duration: const Duration(milliseconds: 240),
                  child: const Icon(Icons.chevron_right_rounded, size: 18, color: Hue.dim),
                ),
                const Text('怎麼得到這個回答', style: TextStyle(fontSize: 13, color: Hue.dim)),
              ]),
            ),
          ),
          if (_open) Text(widget.text, style: Theme.of(context).textTheme.bodySmall),
        ]),
      );
}

class _HistorySheet extends StatefulWidget {
  const _HistorySheet({required this.chat});
  final ChatController chat;
  @override
  State<_HistorySheet> createState() => _HistorySheetState();
}

class _HistorySheetState extends State<_HistorySheet> {
  late final SincoApi _api = widget.chat.app.api!;
  List<ConversationSummary>? _items;
  String? _error;
  bool _opening = false;

  Future<void> _open(ConversationSummary c) async {
    if (_opening) return; // 連點兩下時只關一次，不然會把主畫面也關掉
    _opening = true;
    await _guard(() async {
      await widget.chat.open(c);
      if (mounted && ModalRoute.of(context)!.isCurrent) Navigator.pop(context);
    });
    _opening = false;
  }

  @override
  void dispose() {
    widget.chat.cancelOpen();
    super.dispose();
  }

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    setState(() => _error = null);
    try {
      final items = await _api.conversations();
      if (mounted) setState(() => _items = items);
    } on ApiException catch (e) {
      if (mounted) setState(() => _error = e.message);
    }
  }

  Future<void> _guard(Future<void> Function() action) async {
    try {
      await action();
    } on ApiException catch (e) {
      if (mounted) setState(() => _error = e.message);
    }
  }

  Future<void> _rename(ConversationSummary c) async {
    final field = TextEditingController(text: c.title);
    final title = await showDialog<String>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('重新命名'),
        content: TextField(controller: field, autofocus: true, maxLength: 60, onSubmitted: (v) => Navigator.pop(context, v)),
        actions: [
          TextButton(onPressed: () => Navigator.pop(context), child: const Text('取消')),
          TextButton(onPressed: () => Navigator.pop(context, field.text), child: const Text('儲存')),
        ],
      ),
    );
    if (title == null || title.trim().isEmpty) return;
    await _guard(() async {
      await _api.renameConversation(c.id, title.trim());
      if (widget.chat.conversationId == c.id) widget.chat.setTitle(title.trim());
      await _load();
    });
  }

  Future<void> _delete(ConversationSummary c) async {
    final sure = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('刪除這段對話？'),
        content: Text('「${c.title}」刪除後無法復原。'),
        actions: [
          TextButton(onPressed: () => Navigator.pop(context, false), child: const Text('保留')),
          TextButton(
            onPressed: () => Navigator.pop(context, true),
            child: const Text('刪除', style: TextStyle(color: Hue.danger)),
          ),
        ],
      ),
    );
    if (sure != true) return;
    await _guard(() async {
      await _api.deleteConversation(c.id);
      if (widget.chat.conversationId == c.id) widget.chat.newConversation();
      await _load();
    });
  }

  @override
  Widget build(BuildContext context) => SizedBox(
        height: MediaQuery.sizeOf(context).height * .72,
        child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(20, 0, 20, 10),
            child: Text('過去的對話', style: Theme.of(context).textTheme.titleLarge),
          ),
          if (_error != null)
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 6),
              child: Text(_error!, style: const TextStyle(color: Hue.danger)),
            ),
          Expanded(
            child: _items == null
                ? Center(child: _error == null ? const CircularProgressIndicator() : Pill(text: '再試一次', onTap: _load))
                : _items!.isEmpty
                    ? const Center(child: Text('還沒有對話，聊過之後會出現在這裡', style: TextStyle(color: Hue.dim)))
                    : ListView.builder(
                        padding: EdgeInsets.fromLTRB(12, 0, 12, 16 + MediaQuery.paddingOf(context).bottom),
                        itemCount: _items!.length,
                        itemBuilder: (context, i) {
                          final c = _items![i];
                          return ListTile(
                            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(18)),
                            selected: c.id == widget.chat.conversationId,
                            selectedTileColor: Hue.raised,
                            title: Text(c.title, maxLines: 1, overflow: TextOverflow.ellipsis),
                            subtitle: Text(timeAgo(c.updatedAt), style: Theme.of(context).textTheme.bodySmall),
                            onTap: () => _open(c),
                            trailing: PopupMenuButton<VoidCallback>(
                              tooltip: '更多',
                              onSelected: (run) => run(),
                              itemBuilder: (_) => [
                                PopupMenuItem(value: () => _rename(c), child: const Text('重新命名')),
                                PopupMenuItem(value: () => _delete(c), child: const Text('刪除', style: TextStyle(color: Hue.danger))),
                              ],
                            ),
                          );
                        },
                      ),
          ),
        ]),
      );
}
