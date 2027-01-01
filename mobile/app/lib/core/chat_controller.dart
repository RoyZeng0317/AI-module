import 'dart:async';

import 'package:flutter/foundation.dart';

import 'api.dart';
import 'app_state.dart';

enum Sender { user, sinco, notice, error }

class ChatMessage {
  ChatMessage(this.sender, this.text, {this.trace = '', this.fresh = false, this.retry});
  final Sender sender;
  final String text;
  final String trace;

  /// 剛收到的回覆才播放逐字效果；播完或捲回來時不再重播。
  bool fresh;

  /// 失敗訊息：按「再試一次」要重送的文字。
  final String? retry;
}

/// 對話內容與斜線指令。放在分頁之上，切換分頁不會中斷回覆。
class ChatController extends ChangeNotifier {
  ChatController(this.app) : _server = app.api?.baseUri, _account = app.account?.name {
    app.addListener(_onApp);
  }
  final AppState app;

  /// 語音頁還沒送出的字，離開再回來還在。
  String voiceDraft = '';

  final messages = <ChatMessage>[];
  String? conversationId;
  String title = '新對話';
  bool thinking = false;
  Completer<void>? _abort;

  /// 每次切換對話就加一；晚到的回覆若屬於舊對話就丟棄。
  int _session = 0;

  /// 每次送出或切換就加一；讀取舊對話時若使用者已經做了別的事，就不要蓋掉。
  int _activity = 0;

  Uri? _server;
  String? _account;

  void _onApp() {
    final now = app.api?.baseUri, who = app.account?.name ?? _account; // 登入過期時先留著，同一個人登入後可以接著聊
    if (now == _server && who == _account) return;
    final first = _server == null || now == _server && _account == null;
    _server = now;
    _account = who;
    if (!first) newConversation(); // 對話屬於原本那台伺服器上的那個人
  }

  @override
  void dispose() {
    app.removeListener(_onApp);
    stop();
    _session++;
    super.dispose();
  }

  /// 回傳這次得到的回答、錯誤或說明；中途換了對話就回傳 null。
  Future<ChatMessage?> send(String raw) async {
    final text = raw.trim();
    if (text.isEmpty || thinking) return null;
    _activity++;
    if (text.toLowerCase() == '/clear') {
      await _clear();
      return messages.lastOrNull;
    }
    if (_runLocal(text)) return messages.lastOrNull;
    messages.add(ChatMessage(Sender.user, text));
    return _ask(text);
  }

  Future<ChatMessage?> retry(ChatMessage failed) async {
    final at = messages.indexOf(failed);
    if (thinking || at < 0) return null;
    messages.removeAt(at);
    // 後面已經聊了別的：把問題再寫一次，回答才不會接在別的對話下面
    if (messages.skip(at).any((m) => m.sender == Sender.user)) messages.add(ChatMessage(Sender.user, failed.retry!));
    _activity++;
    return _ask(failed.retry!);
  }

  Future<ChatMessage?> _ask(String text) async {
    final api = app.api;
    if (api == null) {
      final error = ChatMessage(Sender.error, '還沒連上伺服器，請先到「設定」輸入網址', retry: text);
      messages.add(error);
      notifyListeners();
      return error;
    }
    final session = _session;
    final abort = _abort = Completer<void>();
    thinking = true;
    notifyListeners();
    try {
      var id = conversationId;
      if (id == null) {
        id = (await api.createConversation()).id;
        if (session != _session) return null;
        conversationId = id;
      }
      final reply = await api.chat(text,
          conversationId: id, mode: app.mode, persona: app.persona, abort: abort.future);
      if (session != _session) return null;
      final answer = ChatMessage(Sender.sinco, reply.text, trace: reply.trace, fresh: true);
      messages.add(answer);
      if (title == '新對話') title = text.split('\n').first;
      unawaited(app.refresh());
      return answer;
    } on ApiException catch (e) {
      if (session != _session) return null;
      if (e.status == 404) conversationId = null; // 對話已在別處刪除，重試時另開一個
      final error = ChatMessage(Sender.error, e.message, retry: text);
      messages.add(error);
      return error;
    } finally {
      if (session == _session) {
        thinking = false;
        notifyListeners();
      }
    }
  }

  void stop() {
    if (_abort case final abort? when !abort.isCompleted) abort.complete();
  }

  void setTitle(String value) {
    title = value;
    notifyListeners();
  }

  void newConversation() {
    stop();
    _session++;
    _activity++;
    messages.clear();
    conversationId = null;
    title = '新對話';
    thinking = false;
    notifyListeners();
  }

  Future<void> open(ConversationSummary conversation) async {
    final activity = ++_activity; // 先加一：點回目前的對話，也代表不要剛才還在讀的那一段
    if (conversation.id == conversationId && messages.isNotEmpty) return; // 已經開著，別打斷正在進行的回答
    final loaded = await app.api!.messages(conversation.id);
    if (activity != _activity) return;
    newConversation();
    conversationId = conversation.id;
    title = conversation.title;
    messages.addAll([for (final m in loaded) ChatMessage(m.fromUser ? Sender.user : Sender.sinco, m.text)]);
    notifyListeners();
  }

  /// 使用者關掉歷史清單：還在讀的舊對話就不要再跳出來。
  void cancelOpen() => _activity++;

  /// 和網頁版的「清除對話」一樣：伺服器上的訊息也刪掉，但仍是同一段對話。
  Future<void> _clear() async {
    final session = _session;
    final id = conversationId;
    thinking = true; // 清完之前不能送出，否則伺服器可能把新訊息也清掉
    notifyListeners();
    try {
      if (id != null) await app.api?.clearConversation(id);
    } on ApiException catch (e) {
      if (session != _session) return;
      if (e.status != 404) return _notice('沒有清除成功：${e.message}');
      conversationId = null; // 對話已在別處刪除
    } finally {
      if (session == _session) {
        thinking = false;
        notifyListeners();
      }
    }
    if (session != _session) return;
    messages.clear();
    notifyListeners();
  }

  String get markdown => [
        '# $title',
        for (final m in messages)
          if (m.sender == Sender.user) '**你：** ${m.text}' else if (m.sender == Sender.sinco) '**${app.persona}：** ${m.text}',
      ].join('\n\n');

  /// 這幾個指令由介面自己處理（和網頁版、CLI 一致），其餘送給伺服器。
  bool _runLocal(String text) {
    if (!text.startsWith('/')) return false;
    final space = text.indexOf(' ');
    final name = (space < 0 ? text : text.substring(0, space)).toLowerCase();
    final arg = space < 0 ? '' : text.substring(space + 1).trim();
    if (app.simple && (name == '/model' || name == '/character')) return false;
    switch (name) {
      case '/model':
        if (app.commands.modes.contains(arg)) {
          app.setMode(arg);
          _notice('已切換模型：$arg');
        } else {
          _notice('可用的模型：${app.commands.modes.join('、')}\n目前是 ${app.mode}');
        }
      case '/character':
        final names = app.commands.arguments['character'] ?? const [];
        if (arg == 'sinco' || arg == 'default' || arg == 'reset') {
          app.setPersona('sinco');
          _notice('已換回一般的 Sinco');
        } else if (names.contains(arg)) {
          app.setPersona(arg);
          _notice('現在由「$arg」陪你聊天');
        } else {
          _notice('可用的角色：${['sinco', ...names].join('、')}');
        }
      case '/help':
        _notice('可用指令：\n${app.commands.commands.map((c) => '/\u2060$c').join('　')}');
      case '/chat':
        _notice('點右上角的複製按鈕，就能匯出這段對話');
      case '/conversations':
        if (arg == 'new') {
          newConversation();
        } else {
          _notice('點右上角的時鐘按鈕，就能看到過去的對話');
        }
      default:
        return false;
    }
    return true;
  }

  void _notice(String text) {
    messages.add(ChatMessage(Sender.notice, text));
    notifyListeners();
  }
}

/// 輸入「/」後的候選：先列指令，指令打完再列引數。
List<String> suggest(CommandCatalog catalog, String input) {
  if (!input.startsWith('/') || input.contains('\n')) return const [];
  final space = input.indexOf(' ');
  if (space < 0) {
    final typed = input.substring(1).toLowerCase();
    return [
      for (final c in catalog.commands)
        if (c.toLowerCase().startsWith(typed) && c.toLowerCase() != typed || catalog.arguments.containsKey(c) && c == typed)
          '/$c${catalog.arguments.containsKey(c) ? ' ' : ''}',
    ];
  }
  final name = input.substring(1, space);
  final typed = input.substring(space + 1);
  return [
    for (final a in catalog.arguments[name] ?? const <String>[])
      if (a.startsWith(typed) && a != typed) '/$name $a',
  ];
}
