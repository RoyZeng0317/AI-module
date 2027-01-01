import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:live_qa/live_qa.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:sinco_app/core/api.dart';
import 'package:sinco_app/core/app_state.dart';
import 'package:sinco_app/core/audio.dart';
import 'package:sinco_app/core/chat_controller.dart';
import 'package:sinco_app/core/reply.dart';
import 'package:sinco_app/core/theme.dart';
import 'package:sinco_app/core/voice_controller.dart';
import 'package:sinco_app/main.dart';
import 'package:sinco_app/pages/chat.dart';
import 'package:sinco_app/pages/voice.dart';

http.Response reply(Object body, [int status = 200]) => http.Response.bytes(utf8.encode(jsonEncode(body)), status);

/// 假的後端；[chat] 決定 /api/chat 怎麼回。
MockClient server({Future<http.Response> Function(Map body)? chat, List<String>? routes, Future<void>? hold, FakeVoice? voice}) => MockClient((r) async {
      switch (r.url.path) {
        case '/api/health':
          return reply({'status': 'ok'});
        case '/api/features':
          return routes == null ? reply({'detail': 'Not Found'}, 404) : reply({'api_version': 1, 'routes': routes});
        case '/api/commands':
          return reply({
            'commands': ['clear', 'help', 'memory', 'model'],
            'arg_suggestions': {
              'model': ['auto', 'code'],
              'memory': ['list', 'add'],
              'character': ['周柯宇'],
            },
            'model_modes': ['auto', 'code'],
            'model_labels': {'auto': '自動', 'code': '程式碼'},
          });
        case '/api/usage':
          return reply({'chars_used': 5000, 'char_limit': 20000, 'window_hours': 24});
        case '/api/gpu_info':
          return reply({'available': true, 'name': 'RTX 4060', 'used_memory_mb': 2048, 'total_memory_mb': 8188, 'temperature_c': 51});
        case '/api/notifications' || '/api/notifications/mark_all_read':
          return reply([{'message': '訓練完成', 'created_at': '2026-12-25T00:00:00+00:00', 'read': false}]);
        case '/api/conversations':
          return r.method == 'POST'
              ? reply({'id': 'c1', 'title': '新對話', 'updated_at': '2026-12-25T00:00:00+00:00'})
              : reply([{'id': 'old', 'title': '舊對話', 'updated_at': '2026-12-25T00:00:00+00:00'}]);
        case '/api/conversations/c1/clear':
          return reply({'id': 'c1'});
        case '/api/conversations/old':
          await hold;
          return reply({'messages': [{'role': 'user', 'content': '舊問題'}, {'role': 'assistant', 'content': '舊答案'}]});
        case '/api/voice/transcribe':
          voice!.uploads.add(r.bodyBytes);
          await voice.hold;
          return voice.heard == null ? reply({'detail': '語音辨識模型尚未訓練'}, 503) : reply({'text': voice.heard!});
        case '/api/voice/speak':
          voice!.spoken.add((jsonDecode(r.body) as Map)['text'] as String);
          return http.Response.bytes(voice.wav, 200);
        case '/api/chat':
          return (chat ?? (b) async => reply({'reply': '收到：${b['message']}', 'trace': '測試'}))(jsonDecode(r.body) as Map);
      }
      return reply({'detail': 'Not Found'}, 404);
    });

const voiceRoutes = ['/api/chat', VoiceController.listenRoute, VoiceController.speakRoute];

/// 假的語音後端。
class FakeVoice {
  String? heard = '今天天氣如何';
  Uint8List wav = Sound(Int16List(2400), 24000).toWav();
  Future<void>? hold;
  final uploads = <Uint8List>[], spoken = <String>[];
}

class FakeAudio implements AudioDevice {
  String? broken;
  Sound voice = Sound(Int16List(16000)..fillRange(0, 16000, 3000), 16000);
  Future<void>? opening;
  Completer<void>? playing;
  bool recording = false, disposed = false;

  @override
  void Function()? onInterrupted;

  @override
  double get level => .5;

  @override
  Future<void> start() async {
    await opening;
    if (broken != null) throw ApiException(broken!);
    recording = true;
  }

  @override
  Future<Sound> stop() async {
    recording = false;
    return voice;
  }

  @override
  Future<void> play(Sound sound, Future<void> stop) async {
    if (playing != null) await Future.any([playing!.future, stop]);
  }

  @override
  void dispose() => disposed = true;
}

Future<AppState> state(http.Client client, {Map<String, Object> prefs = const {'server': 'http://pc:8080'}}) async {
  SharedPreferences.setMockInitialValues(prefs);
  return AppState(await SharedPreferences.getInstance(), apiFactory: (u) => SincoApi(u, client: client));
}

void main() {
  test('伺服器網址整理', () {
    expect(parseServer('192.168.1.5:8080').toString(), 'http://192.168.1.5:8080');
    expect(parseServer(' pi.tail.ts.net/AI-Module/ ').toString(), 'https://pi.tail.ts.net/AI-Module');
    expect(parseServer('http://pi:1?a=b#c').toString(), 'http://pi:1');
    for (final bad in ['', '   ', 'a b', 'ftp://x', 'http://', 'http://x:99999', '://', 'javascript:alert(1)']) {
      expect(parseServer(bad), isNull, reason: bad);
    }
    expect(SincoApi(Uri.parse('https://pi/AI-Module')).uri('/api/chat').toString(), 'https://pi/AI-Module/api/chat');
  });

  test('壞掉的回應都變成看得懂的錯誤', () async {
    Future<String> error(http.Response r) async {
      final api = SincoApi(Uri.parse('http://x'), client: MockClient((_) async => r));
      try {
        await api.chat('hi');
        return '';
      } on ApiException catch (e) {
        return e.message;
      }
    }

    expect(await error(http.Response('<html>', 200)), contains('不是 Sinco'));
    expect(await error(http.Response('oops', 502)), contains('502'));
    expect(await error(reply({'detail': '請求過於頻繁'}, 429)), '請求過於頻繁');
    expect(await error(reply({'detail': [{'msg': 'x'}]}, 422)), contains('422'));
    expect(await error(reply({'wrong': 1})), contains('格式'));
    expect(await error(reply([1])), contains('格式'));
  });

  test('斜線指令候選', () async {
    final app = await state(server());
    await app.refresh();
    expect(suggest(app.commands, '/m'), ['/memory ', '/model ']);
    expect(suggest(app.commands, '/model '), ['/model auto', '/model code']);
    expect(suggest(app.commands, '/model auto'), isEmpty);
    expect(suggest(app.commands, '你好 /m'), isEmpty);
    expect(suggest(app.commands, '/沒有 '), isEmpty);
  });

  const wiki = 'https://zh.wikipedia.org/zh-tw/%E7%A5%9E%E7%B6%93';
  const answer = '【神經】\n內文。\n\n[https://zh.wikipedia.org/zh-tw/神經](<$wiki>)\n\n[甲 \\[乙\\] &lt;b&gt;](https://a.tw/x_(y))，https://b.tw/q?a=1&b=2。';

  test('複製程式碼不會改到內容，有來源的文章不當成程式碼', () {
    const code = 'def link():\n    return "[docs](https://example.com)"';
    expect(plainText(code), code);
    expect(splitReply(code).single.code, isTrue);
    for (final source in ['[神經](<$wiki>)', wiki]) {
      final article = 'Function is a relation.\n\n$source\n\nMore.';
      expect(splitReply(article).single.code, isFalse);
      expect(plainText(article), allOf(contains(wiki), isNot(contains('](<'))));
    }
  });

  test('連結：只留下看得懂的字，網址不變', () {
    final pieces = findLinks(answer);
    expect(pieces.map((p) => p.text).join(), '【神經】\n內文。\n\nhttps://zh.wikipedia.org/zh-tw/神經\n\n甲 [乙] <b>，https://b.tw/q?a=1&b=2。');
    expect(pieces.map((p) => p.url).nonNulls, [wiki, 'https://a.tw/x_(y)', 'https://b.tw/q?a=1&b=2']);
    expect(plainText(answer), '【神經】\n內文。\n\n$wiki\n\n甲 [乙] <b> https://a.tw/x_(y)，https://b.tw/q?a=1&b=2。');
    expect(spokenText(answer), '【神經】\n內文。\n\n\n\n甲 [乙] <b>，。');
    String links(String text) => findLinks(text).map((p) => p.url).nonNulls.join(' ');
    for (final (text, want) in [
      ('(https://a.tw/b).', 'https://a.tw/b'),
      ('**https://a.tw/b**', 'https://a.tw/b'),
      ("'https://a.tw/b' x", 'https://a.tw/b'),
      ('"https://a.tw/b"', 'https://a.tw/b'),
      ('<https://a.tw/b>', 'https://a.tw/b'),
      ('看https://a.tw喔', 'https://a.tw'),
      ('網址:https://a.tw/b', 'https://a.tw/b'),
      ('URL:https://a.tw/b', 'https://a.tw/b'),
      ('__https://a.tw/b__', 'https://a.tw/b'),
      ('[https://a.tw/b]', 'https://a.tw/b'),
      ('https://例子.台灣/a', 'https://例子.台灣/a'),
      ('https://www.例子.台灣', 'https://www.例子.台灣'),
      ('https://a.tw/a/../b?x=%3f%41', 'https://a.tw/a/../b?x=%3f%41'),
      ('`https://a.tw`', ''),
      ('```\n[a](https://a.tw)\n```', ''),
      ('[x](javascript:alert(1)) [y](file:///etc)', ''),
      ('https://', ''),
      ('', ''),
    ]) {
      expect(links(text), want, reason: text);
      expect(findLinks(text).map((p) => p.text).join(), text);
    }
    for (final fake in ['https://bank.tw', 'www.bank.tw', 'https：//bank.tw', ' https://bank.tw']) {
      expect(findLinks('[$fake](https://evil.tw/a)').single.text, 'https://evil.tw/a'); // 不讓標籤假冒別的網站
    }
    expect(findLinks('[https://例子.台灣/神](<https://例子.台灣/%E7%A5%9E>)').single.text, 'https://例子.台灣/神');
    expect(findLinks('[${'長' * 1500}](<https://a.tw>)').single.url, 'https://a.tw');
    final clock = Stopwatch()..start();
    for (final c in ['[', r'\[', '(', 'https://a', '[a](', '\\', '`', ')', 'https://a.tw/)']) {
      findLinks(c * 20000);
    }
    expect(clock.elapsedMilliseconds, lessThan(5000));
  });

  testWidgets('回覆裡的連結點了會打開，打不開就複製', (tester) async {
    final opened = <String>[], copied = <String>[];
    var works = true;
    final messenger = tester.binding.defaultBinaryMessenger;
    messenger.setMockMethodCallHandler(const MethodChannel('plugins.flutter.io/url_launcher'), (call) async {
      opened.add((call.arguments as Map)['url'] as String);
      return works;
    });
    messenger.setMockMethodCallHandler(SystemChannels.platform, (call) async {
      if (call.method == 'Clipboard.setData') copied.add((call.arguments as Map)['text'] as String);
      return null;
    });
    addTearDown(() => messenger.setMockMethodCallHandler(SystemChannels.platform, null));
    final app = await state(server());
    final chat = ChatController(app)..messages.add(ChatMessage(Sender.sinco, answer));
    await tester.pumpWidget(AppScope(state: app, child: MaterialApp(home: Scaffold(body: ChatPage(chat: chat)))));
    await tester.pump(const Duration(seconds: 1));
    final link = find.textRange.ofSubstring('zh-tw/神經');
    await tester.tapOnText(link);
    await tester.pump();
    expect(opened, [wiki]);
    works = false;
    await tester.tapOnText(link);
    await tester.pump(const Duration(milliseconds: 300));
    expect(copied, [wiki]);
    expect(find.textContaining('已改成複製網址'), findsOneWidget);
    await tester.longPress(find.textContaining('內文'));
    expect(copied.last, plainText(answer));
    await tester.pumpWidget(const SizedBox());
  });

  test('程式碼區塊', () {
    expect(splitReply('你好').single.code, isFalse);
    expect(splitReply('def f():\n  pass').single.code, isTrue);
    final mixed = splitReply('先看：\n```python\nx = 1\n```\n完成');
    expect(mixed.map((p) => p.code), [false, true, false]);
    expect(mixed[1].text, 'x = 1');
    expect(splitReply('```py\n沒關').single.text, '沒關');
    expect(splitReply('```\n```').single.text, isNotEmpty);
    expect(splitReply('').single.text, '');
  });

  test('舊伺服器只解鎖基本功能，新伺服器照路由解鎖', () async {
    final old = await state(server());
    await old.refresh();
    expect(old.link, LinkState.online);
    expect(old.hasRoute('/api/chat'), isTrue);
    expect(old.hasRoute('/ws/live'), isFalse);
    final now = await state(server(routes: ['/api/chat', '/ws/live']));
    await now.refresh();
    expect(now.hasRoute('/ws/live'), isTrue);
    expect(now.usage!.ratio, .25);
  });

  test('連線失敗不會蓋掉原本能用的伺服器', () async {
    final app = await state(MockClient((r) async => r.url.host == 'pc' ? server().send(r).then(http.Response.fromStream) : throw 'x'));
    await expectLater(app.connect('bad:1'), throwsA(isA<ApiException>()));
    expect(app.api!.baseUri.host, 'pc');
  });

  test('切換對話後，晚到的回覆不會跑進新對話', () async {
    final gate = Completer<http.Response>();
    final app = await state(server(chat: (_) => gate.future));
    final chat = ChatController(app);
    final sending = chat.send('慢問題');
    await pumpEventQueue();
    expect(chat.thinking, isTrue);
    await chat.open(const ConversationSummary('old', '舊對話', null));
    gate.complete(reply({'reply': '晚到', 'trace': ''}));
    await sending;
    expect(chat.messages.map((m) => m.text), ['舊問題', '舊答案']);
    expect(chat.thinking, isFalse);
  });

  test('讀取舊對話時先送出訊息就不會被蓋掉；/clear 保留同一段對話', () async {
    final gate = Completer<void>();
    final app = await state(server(hold: gate.future));
    final chat = ChatController(app);
    final opening = chat.open(const ConversationSummary('old', '舊對話', null));
    await chat.send('新問題');
    gate.complete();
    await opening;
    expect(chat.messages.map((m) => m.text), ['新問題', '收到：新問題']);
    final again = Completer<void>();
    final slow = ChatController(await state(server(hold: again.future)));
    await slow.send('嗨');
    final pending = slow.open(const ConversationSummary('old', '舊對話', null));
    await slow.open(const ConversationSummary('c1', '嗨', null)); // 又點回目前的對話
    again.complete();
    await pending;
    expect(slow.conversationId, 'c1');
    await chat.send('/clear');
    expect(chat.messages, isEmpty);
    expect(chat.conversationId, 'c1');
    await app.connect('other:1');
    expect(chat.conversationId, isNull); // 換伺服器後，對話編號不能沿用
  });

  test('重試較早的問題會再列出問題；清除途中不接受新訊息', () async {
    var fail = true;
    final app = await state(server(chat: (b) async => fail ? reply({}, 500) : reply({'reply': 'ok'})));
    final chat = ChatController(app);
    await chat.send('甲');
    final failed = chat.messages.last;
    fail = false;
    await chat.send('乙');
    await chat.retry(failed);
    expect(chat.messages.map((m) => m.text), ['甲', '乙', 'ok', '甲', 'ok']);
    final clearing = chat.send('/clear');
    await chat.send('清到一半送出');
    await clearing;
    expect(chat.messages, isEmpty);
    expect(chat.thinking, isFalse);
  });

  testWidgets('連點兩下歷史對話不會關掉主畫面', (tester) async {
    final app = await state(server());
    await tester.pumpWidget(SincoApp(state: app));
    Future<void> settle() async {
      for (var i = 0; i < 8; i++) {
        await tester.pump(const Duration(milliseconds: 200));
      }
    }

    await settle();
    await tester.tap(find.bySemanticsLabel('對話').last);
    await settle();
    await tester.tap(find.byIcon(Icons.history_rounded));
    await settle();
    final item = find.text('舊對話');
    await tester.tap(item);
    await tester.tap(item);
    await settle();
    expect(find.text('舊答案'), findsOneWidget);
    expect(find.bySemanticsLabel('首頁'), findsWidgets);
    await tester.pumpWidget(const SizedBox());
  });

  test('失敗可以重試，而且不會重複使用者訊息', () async {
    var calls = 0;
    final app = await state(server(chat: (b) async => ++calls == 1 ? reply({'detail': '忙線'}, 503) : reply({'reply': 'ok', 'trace': ''})));
    final chat = ChatController(app);
    await chat.send('嗨');
    expect(chat.messages.last.sender, Sender.error);
    await chat.retry(chat.messages.last);
    expect(chat.messages.map((m) => m.text), ['嗨', 'ok']);
  });

  test('連按送出只會送一次；停止後可以再問', () async {
    var calls = 0;
    final app = await state(server(chat: (_) async {
      calls++;
      await Future<void>.delayed(const Duration(milliseconds: 20));
      return reply({'reply': 'ok', 'trace': ''});
    }));
    final chat = ChatController(app);
    await Future.wait([chat.send('a'), chat.send('b'), chat.send('c')]);
    expect(calls, 1);
    await chat.send('   ');
    expect(calls, 1);
  });

  Future<(VoiceController, ChatController, AppState, List<String>)> talk(FakeVoice voice, FakeAudio audio, {Duration max = const Duration(minutes: 1)}) async {
    final app = await state(server(routes: voiceRoutes, voice: voice));
    await app.refresh();
    final chat = ChatController(app);
    final heard = <String>[];
    return (VoiceController(app, chat, audio, onHeard: heard.add, maxLength: max), chat, app, heard);
  }

  test('WAV 存了再讀回來一樣，壞檔案有說明', () {
    final sound = Sound(Int16List.fromList([1, -2, 32767, -32768]), 24000);
    final wav = sound.toWav();
    final back = Sound.fromWav(wav);
    expect((back.samples, back.rate).toString(), (sound.samples, 24000).toString());
    for (final length in [0, 11, 12, 30, 42]) {
      expect(() => Sound.fromWav(wav.sublist(0, length)), throwsA(isA<ApiException>()), reason: '$length');
    }
    expect(() => Sound.fromWav(wav..[20] = 3), throwsA(isA<ApiException>())); // 浮點格式
  });

  test('語音：說話、確認、回答、唸出來、打斷', () async {
    final back = FakeVoice(), audio = FakeAudio()..playing = Completer();
    final (voice, chat, _, heard) = await talk(back, audio);
    await voice.toggle();
    expect(voice.stage, VoiceStage.recording);
    await voice.toggle();
    expect(heard, ['今天天氣如何']);
    expect(latin1.decode(back.uploads.single), contains('RIFF'));
    final answer = voice.send('改過的字');
    await pumpEventQueue();
    expect(voice.stage, VoiceStage.speaking);
    expect(chat.messages.map((m) => m.text), ['改過的字', '收到：改過的字']);
    expect(back.spoken, ['收到：改過的字']);
    await voice.toggle(); // 打斷，直接換我說
    await answer;
    expect(voice.stage, VoiceStage.recording);
    voice.leave();
    expect(audio.recording, isFalse);
    expect(voice.stage, VoiceStage.idle);
  });

  test('語音：出錯都有說明而且能再來一次', () async {
    final back = FakeVoice(), audio = FakeAudio();
    final (voice, chat, app, heard) = await talk(back, audio);
    Future<String> say() async {
      await voice.toggle();
      if (voice.stage == VoiceStage.recording) await voice.toggle();
      expect(voice.stage, VoiceStage.idle);
      return voice.error;
    }

    audio.broken = '沒有麥克風權限';
    expect(await say(), '沒有麥克風權限');
    audio.broken = null;
    final good = audio.voice;
    audio.voice = Sound(Int16List(1600), 16000);
    expect(await say(), contains('太短'));
    audio.voice = Sound(Int16List(16000), 16000);
    expect(await say(), contains('沒有收到聲音'));
    audio.voice = good;
    back.heard = '';
    expect(await say(), contains('沒聽清楚'));
    back.heard = null;
    expect(await say(), '語音辨識模型尚未訓練');
    expect(heard, isEmpty);
    back.wav = Uint8List(3);
    await voice.send('嗨');
    expect(voice.error, contains('聲音檔'));
    expect(chat.messages.last.text, '收到：嗨'); // 唸不出來，文字回答還在
    back.heard = '好';
    expect(await say(), '');
    app.setVoiceSpeak(false);
    await voice.send('不要唸');
    expect(back.spoken.length, 1);
    await voice.speak('${'字' * 1999}😀尾');
    expect(back.spoken.last, '${'字' * 1999}😀');
  });

  test('語音：來電中斷或切到背景，已經說的不會丟掉', () async {
    final hold = Completer<void>();
    final back = FakeVoice(), audio = FakeAudio()..playing = Completer();
    final (voice, _, _, heard) = await talk(back, audio);
    audio.onInterrupted!(); // 沒在錄音就不理會
    expect(voice.stage, VoiceStage.idle);
    await voice.toggle();
    audio.onInterrupted!();
    await pumpEventQueue();
    expect((heard.length, audio.recording, voice.stage), (1, false, VoiceStage.idle));
    back.hold = hold.future;
    await voice.toggle();
    voice.background();
    voice.background(); // hidden 之後還有 paused
    hold.complete();
    await pumpEventQueue();
    expect((heard.length, audio.recording), (2, false));
    voice.speak('嗨').ignore();
    await pumpEventQueue();
    expect(voice.stage, VoiceStage.speaking);
    voice.background();
    expect(voice.stage, VoiceStage.idle);
  });

  test('語音：途中取消、時間到都不會卡住', () async {
    final opening = Completer<void>(), hold = Completer<void>();
    final back = FakeVoice()..hold = hold.future, audio = FakeAudio()..opening = opening.future;
    final (voice, _, _, heard) = await talk(back, audio, max: const Duration(milliseconds: 40));
    final first = voice.toggle();
    await voice.toggle(); // 麥克風還沒打開就取消
    opening.complete();
    await first;
    expect((audio.recording, voice.stage), (false, VoiceStage.idle));
    await voice.toggle(); // 沒按「說完了」，時間到自動結束
    await Future<void>.delayed(const Duration(milliseconds: 80));
    expect(voice.stage, VoiceStage.transcribing);
    await voice.toggle();
    hold.complete();
    await pumpEventQueue();
    expect((heard.length, voice.stage, voice.error), (0, VoiceStage.idle, ''));
  });

  testWidgets('語音頁面：從首頁進去、切到背景就停、看全文回到對話', (tester) async {
    final back = FakeVoice(), audio = FakeAudio();
    final app = await state(server(routes: voiceRoutes, voice: back));
    await tester.pumpWidget(SincoApp(state: app));
    Future<void> settle() async {
      for (var i = 0; i < 8; i++) {
        await tester.pump(const Duration(milliseconds: 200));
      }
    }

    await settle();
    final chat = ChatController(app);
    int? closed;
    tester.state<NavigatorState>(find.byType(Navigator).first).push(MaterialPageRoute<int>(builder: (_) => VoicePage(chat: chat, audio: audio))).ignore();
    await settle();
    await tester.tap(find.text('開始說話'));
    await settle();
    expect(find.textContaining('我在聽'), findsOneWidget);
    tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.inactive);
    await settle();
    expect(audio.recording, isTrue); // 只是權限視窗或通知，不算離開
    for (final s in [AppLifecycleState.hidden, AppLifecycleState.paused, AppLifecycleState.hidden, AppLifecycleState.inactive, AppLifecycleState.resumed]) {
      tester.binding.handleAppLifecycleStateChanged(s);
    }
    await settle();
    expect(audio.recording, isFalse);
    await tester.enterText(find.byType(TextField), '先打的字');
    await tester.pump();
    await tester.tap(find.text('開始說話'));
    await settle();
    await tester.tap(find.text('說完了'));
    await settle();
    expect(find.text('先打的字\n今天天氣如何'), findsOneWidget);
    await tester.enterText(find.byType(TextField), '');
    await tester.pump();
    for (final start in ['開始說話', '重說一次']) {
      await tester.tap(find.text(start));
      await settle();
      final done = tester.getCenter(find.text('說完了'));
      await tester.tapAt(done);
      await tester.pump(const Duration(milliseconds: 80));
      await tester.tapAt(done); // 連點的第二下不會變成取消或重錄
      await settle();
      expect(find.text('今天天氣如何'), findsOneWidget); // 沒改過就重說：換掉，不是接下去
    }
    final nav = tester.state<NavigatorState>(find.byType(Navigator).first);
    nav.pop();
    await settle();
    nav.push(MaterialPageRoute<int>(builder: (_) => VoicePage(chat: chat, audio: audio))).then((tab) => closed = tab).ignore();
    await settle();
    expect(find.text('今天天氣如何'), findsOneWidget); // 沒送出的字還在
    await tester.tap(find.byIcon(Icons.arrow_upward_rounded));
    await settle();
    expect(back.spoken.length, 1);
    await tester.tap(find.text('看全文'));
    await settle();
    expect(closed, 1);
    expect(audio.disposed, isTrue);
    await tester.pumpWidget(const SizedBox());
  });

  testWidgets('即時影像問答從首頁打開，也回得來', (tester) async {
    final app = await state(server(routes: [...voiceRoutes, '/ws/live'], voice: FakeVoice()));
    await tester.pumpWidget(SincoApp(state: app));
    Future<void> settle() async {
      for (var i = 0; i < 8; i++) {
        await tester.pump(const Duration(milliseconds: 200));
      }
    }

    await settle();
    await tester.ensureVisible(find.text('即時影像問答'));
    await tester.tap(find.text('即時影像問答'));
    await settle();
    final screen = find.byType(LiveQaScreen);
    expect(screen, findsOneWidget);
    expect(Theme.of(tester.element(screen)).scaffoldBackgroundColor, Hue.bg);
    await tester.tap(find.byType(BackButton));
    await settle();
    expect(screen, findsNothing);
    await tester.pumpWidget(const SizedBox());
  });

  for (final (name, size, scale) in [('小手機', Size(320, 568), 1.0), ('一般手機', Size(412, 892), 1.0), ('大字體', Size(360, 740), 2.0), ('橫放', Size(844, 390), 1.0), ('平板', Size(1024, 1366), 1.3)]) {
    testWidgets('每一頁都不會跑版：$name', (tester) async {
      tester.view.physicalSize = size;
      tester.view.devicePixelRatio = 1;
      tester.platformDispatcher.textScaleFactorTestValue = scale;
      addTearDown(tester.view.reset);
      addTearDown(tester.platformDispatcher.clearAllTestValues);
      final long = 'def f():\n    ${'x' * 300}';
      final app = await state(server(routes: [...voiceRoutes, '/api/detect'], voice: FakeVoice(), chat: (_) async => reply({'reply': long, 'trace': '很長的紀錄' * 40})),
          prefs: {'server': 'http://pc:8080', 'reduceMotion': name != '一般手機'});
      await tester.pumpWidget(SincoApp(state: app));
      Future<void> settle() async {
        for (var i = 0; i < 12; i++) {
          await tester.pump(const Duration(milliseconds: 250));
        }
      }

      await settle();
      expect(find.text('已連線'), findsOneWidget);
      for (final tab in ['對話', '影像', '設定', '對話']) {
        await tester.tap(find.bySemanticsLabel(tab).last);
        await settle();
      }
      await tester.enterText(find.byType(TextField).first, '/');
      await settle();
      expect(find.text('/clear'), findsOneWidget);
      await tester.enterText(find.byType(TextField).first, '長' * 200);
      await settle();
      await tester.tap(find.byIcon(Icons.arrow_upward_rounded));
      await settle();
      expect(find.text('程式碼'), findsOneWidget);
      await tester.tap(find.text('怎麼得到這個回答'));
      await settle();
      final chat = ChatController(app);
      await tester.runAsync(() => chat.send('很長的問題' * 40));
      final audio = FakeAudio()..playing = Completer();
      unawaited(tester.state<NavigatorState>(find.byType(Navigator).first).push(MaterialPageRoute<int>(builder: (_) => VoicePage(chat: chat, audio: audio))));
      await settle();
      final talk = find.byIcon(Icons.mic_rounded);
      await tester.ensureVisible(talk);
      await tester.tap(talk);
      await settle();
      await tester.ensureVisible(find.text('說完了'));
      await tester.tap(find.text('說完了'));
      await settle();
      await tester.tap(find.byIcon(Icons.arrow_upward_rounded).last);
      await settle();
      expect(find.text('正在說'), findsOneWidget);
      tester.view.viewInsets = FakeViewPadding(bottom: size.height * .55); // 開著鍵盤打很長的字
      await tester.enterText(find.byType(TextField).last, '很長的一段話' * 20);
      await settle();
      await tester.pumpWidget(const SizedBox());
    });
  }

  group('對外公開的版本', () {
    /// 假的登入：帳號小明，密碼 password-1。
    final sent = <String>[];
    MockClient accounts({bool admin = false}) {
      final inner = server(routes: [...voiceRoutes.take(1), '/api/detect']);
      var valid = false;
      return MockClient((r) async {
        final path = r.url.path, cookie = r.headers['cookie'] ?? '';
        sent.add('${r.method} $path');
        final who = {'role': admin ? 'admin' : 'user', 'name': '小明'};
        if (path == '/api/account/login') {
          if ((jsonDecode(r.body) as Map)['password'] != 'password-1') return reply({'detail': '帳號或密碼不對'}, 401);
          valid = true;
          return http.Response.bytes(utf8.encode(jsonEncode(who)), 200,
              headers: {'set-cookie': 'sinco_user=abc; HttpOnly; expires=Fri, 01 Jan 2027 00:00:00 GMT; Path=/,sinco_admin=""; Max-Age=0'});
        }
        final signedIn = valid && cookie == 'sinco_user=abc';
        if (path == '/api/account/session') return reply(signedIn ? who : {'role': null, 'name': null});
        if (path == '/api/account/logout') {
          valid = false;
          return reply({'role': null, 'name': null});
        }
        if (path == '/test/expire') valid = false;
        if (!signedIn) return reply({'detail': '請先登入'}, 401);
        if (path == '/api/detect') {
          return reply({'detections': [{'label': 'cat', 'name': '貓', 'confidence': .91, 'box': [1, 2, 3, 4]}], 'width': 10, 'height': 10});
        }
        return inner.send(http.Request(r.method, r.url)..bodyBytes = r.bodyBytes).then(http.Response.fromStream);
      });
    }

    Future<AppState> open(http.Client client, {String server = 'https://sinco.example', Map<String, Object> prefs = const {}}) async {
      SharedPreferences.setMockInitialValues(prefs);
      return AppState(await SharedPreferences.getInstance(), publicServer: server, apiFactory: (u) => SincoApi(u, client: client));
    }

    testWidgets('先登入才能用，而且看不到開發用的內容', (tester) async {
      tester.view.physicalSize = const Size(412, 1800);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.reset);
      final app = await open(accounts());
      await tester.pumpWidget(SincoApp(state: app));
      Future<void> settle() async {
        for (var i = 0; i < 12; i++) {
          await tester.pump(const Duration(milliseconds: 250));
        }
      }

      await settle();
      expect(find.text('登入'), findsOneWidget);
      expect(find.text('首頁'), findsNothing);
      await tester.enterText(find.byType(TextField).first, '小明');
      await tester.enterText(find.byType(TextField).last, 'wrong');
      await tester.tap(find.text('登入'));
      await settle();
      expect(find.text('帳號或密碼不對'), findsOneWidget);
      await tester.enterText(find.byType(TextField).last, 'password-1');
      await tester.tap(find.text('登入'));
      await settle();
      expect(find.text('小明'), findsWidgets);
      final dev = RegExp('連線|伺服器|網址|信心|門檻|模型|RTX|GB|CPU|電腦|角色|%.*%|後端');
      for (final tab in ['首頁', '對話', '影像', '設定']) {
        await tester.tap(find.bySemanticsLabel(tab).last);
        await settle();
        expect(find.textContaining(dev), findsNothing, reason: tab);
        expect(find.byIcon(Icons.memory_rounded), findsNothing);
      }
      expect(sent, isNot(contains('GET /api/gpu_info')));
      await tester.tap(find.text('登出'));
      await settle();
      expect(find.text('登入'), findsOneWidget);
      expect(app.api!.cookie, isEmpty);
      await tester.pumpWidget(const SizedBox());
    });

    test('登入會記住；過期就回到登入畫面', () async {
      final client = accounts();
      final app = await open(client);
      expect(app.link, LinkState.signedOut);
      await app.login('小明', 'password-1');
      expect((app.link, app.account!.name, app.api!.cookie), (LinkState.online, '小明', 'sinco_user=abc'));
      final again = AppState(await SharedPreferences.getInstance(), publicServer: 'https://sinco.example', apiFactory: (u) => SincoApi(u, client: client));
      await again.refresh();
      expect(again.link, LinkState.online);
      final other = AppState(await SharedPreferences.getInstance(), publicServer: 'https://other.example', apiFactory: (u) => SincoApi(u, client: client));
      expect(other.api!.cookie, isEmpty); // 憑證不會送給別台伺服器
      await client.get(Uri.parse('https://sinco.example/test/expire'));
      await expectLater(again.api!.chat('hi'), throwsA(isA<ApiException>()));
      expect((again.link, again.account), (LinkState.signedOut, null));
    });

    test('一般使用者：已讀記在手機上，不能換模型，錯誤不提伺服器', () async {
      final app = await open(accounts());
      await app.login('小明', 'password-1');
      expect(app.unread, 1);
      await app.markNotificationsRead();
      await app.refresh();
      expect(app.unread, 0);
      expect(sent, isNot(contains('POST /api/notifications/mark_all_read')));
      final chat = ChatController(app);
      await chat.send('/model code');
      expect((app.mode, chat.messages.last.text), ('auto', '收到：/model code'));
      for (final r in [http.Response('<html>', 502), http.Response('<html>', 200), reply({'detail': r'C:\secret.py'}, 500), reply([1])]) {
        final api = SincoApi(Uri.parse('http://x'), client: MockClient((_) async => r))..plain = true;
        await expectLater(api.chat('hi'), throwsA(predicate((e) => !RegExp('伺服器|電腦|secret|50').hasMatch('$e'))));
      }
    });

    test('自己用的版本：登入管理員後才解鎖，換人登入就換一段對話', () async {
      final app = await open(accounts(admin: true), server: '', prefs: {'server': 'http://pc:8080'});
      await app.refresh();
      expect((app.link, app.publicBuild), (LinkState.signedOut, false));
      final chat = ChatController(app);
      await app.login('小明', 'password-1');
      expect((app.simple, app.gpu?.name), (false, 'RTX 4060'));
      await chat.send('你好');
      app.account = const Account('別人', admin: false);
      app.setHaptics(false);
      expect(chat.messages, isEmpty);
    });
  });

  test('辨識結果格式', () async {
    final api = SincoApi(Uri.parse('http://x'), client: MockClient((r) async => reply(r.url.queryParameters['conf'] == '0.15'
        ? {'detections': [{'label': 'cat', 'confidence': .9, 'box': [1, 2, 3, 4]}], 'width': 10, 'height': 10}
        : {})));
    expect((await api.detect(Uint8List(3))).items.single.label, 'cat');
  });
}
