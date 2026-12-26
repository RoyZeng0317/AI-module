import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:sinco_app/core/api.dart';
import 'package:sinco_app/core/app_state.dart';
import 'package:sinco_app/core/chat_controller.dart';
import 'package:sinco_app/core/reply.dart';
import 'package:sinco_app/main.dart';

http.Response reply(Object body, [int status = 200]) => http.Response.bytes(utf8.encode(jsonEncode(body)), status);

/// 假的後端；[chat] 決定 /api/chat 怎麼回。
MockClient server({Future<http.Response> Function(Map body)? chat, List<String>? routes, Future<void>? hold}) => MockClient((r) async {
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
        case '/api/chat':
          return (chat ?? (b) async => reply({'reply': '收到：${b['message']}', 'trace': '測試'}))(jsonDecode(r.body) as Map);
      }
      return reply({'detail': 'Not Found'}, 404);
    });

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

  for (final (name, size, scale) in [('小手機', Size(320, 568), 1.0), ('一般手機', Size(412, 892), 1.0), ('大字體', Size(360, 740), 2.0), ('橫放', Size(844, 390), 1.0), ('平板', Size(1024, 1366), 1.3)]) {
    testWidgets('每一頁都不會跑版：$name', (tester) async {
      tester.view.physicalSize = size;
      tester.view.devicePixelRatio = 1;
      tester.platformDispatcher.textScaleFactorTestValue = scale;
      addTearDown(tester.view.reset);
      addTearDown(tester.platformDispatcher.clearAllTestValues);
      final long = 'def f():\n    ${'x' * 300}';
      final app = await state(server(routes: ['/api/chat', '/api/detect'], chat: (_) async => reply({'reply': long, 'trace': '很長的紀錄' * 40})),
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
      await tester.pumpWidget(const SizedBox());
    });
  }

  test('辨識結果格式', () async {
    final api = SincoApi(Uri.parse('http://x'), client: MockClient((r) async => reply(r.url.queryParameters['conf'] == '0.15'
        ? {'detections': [{'label': 'cat', 'confidence': .9, 'box': [1, 2, 3, 4]}], 'width': 10, 'height': 10}
        : {})));
    expect((await api.detect(Uint8List(3))).items.single.label, 'cat');
  });
}
