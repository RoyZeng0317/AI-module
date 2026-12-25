import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:image/image.dart' as img;
import 'package:live_qa/src/frame_encoder.dart';
import 'package:live_qa/src/live_client.dart';
import 'package:live_qa/src/live_screen.dart';
import 'package:live_qa/src/overlay.dart';
import 'package:live_qa/src/voice.dart';
import 'package:material_ui/material_ui.dart';
import 'package:web_socket_channel/web_socket_channel.dart';

class _Sink implements WebSocketSink {
  final sent = <dynamic>[];
  bool closed = false;

  @override
  void add(dynamic data) => sent.add(data);
  @override
  Future<void> close([int? code, String? reason]) async => closed = true;
  @override
  dynamic noSuchMethod(Invocation invocation) => super.noSuchMethod(invocation);
}

class _Channel implements WebSocketChannel {
  _Channel([this._ready]);

  final Future<void>? _ready;
  final incoming = StreamController<dynamic>();
  @override
  final _Sink sink = _Sink();
  @override
  Future<void> get ready => _ready ?? Future.value();
  @override
  Stream<dynamic> get stream => incoming.stream;
  @override
  dynamic noSuchMethod(Invocation invocation) => super.noSuchMethod(invocation);

  void push(Object message) => incoming.add(jsonEncode(message));
}

final _scene = {
  'type': 'scene',
  'width': 100,
  'height': 200,
  'error': null,
  'detections': [
    {
      'label': 'cat',
      'name': '貓',
      'confidence': 0.9,
      'box': [10, 20, 60, 120],
    },
  ],
};

LiveClient _client(List<_Channel> opened, {bool speech = false}) => LiveClient(
  Uri.parse('https://pi.example/AI-Module'),
  connect: (uri) {
    opened.add(_Channel());
    return opened.last;
  },
  httpClient: MockClient((_) async => http.Response('{"speech_ready": $speech}', 200)),
);

/// 左上紅、右上綠、左下藍、右下白，用來看轉正有沒有轉對。
RawFrame _corners({required int turns, bool mirror = false}) {
  const w = 40, h = 20;
  final bytes = Uint8List(w * h * 4);
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      final (r, g, b) = y < h / 2
          ? (x < w / 2 ? (255, 0, 0) : (0, 255, 0))
          : (x < w / 2 ? (0, 0, 255) : (255, 255, 255));
      bytes.setAll((y * w + x) * 4, [b, g, r, 255]);
    }
  }
  return RawFrame(width: w, height: h, planes: [RawPlane(bytes, w * 4, 4)], quarterTurns: turns, mirror: mirror);
}

String _cornerNames(Uint8List jpeg) {
  final image = img.decodeJpg(jpeg)!;
  String name(int x, int y) {
    final p = image.getPixel(x, y);
    return p.r > 128 ? (p.g > 128 ? 'W' : 'R') : (p.g > 128 ? 'G' : 'B');
  }

  final r = image.width - 4, b = image.height - 4;
  return '${image.width}x${image.height} ${name(3, 3)}${name(r, 3)}${name(3, b)}${name(r, b)}';
}

void main() {
  group('網址', () {
    test('保留子路徑並選對協定', () {
      expect(
        endpoint(Uri.parse('https://a/AI-Module'), 'ws/live', socket: true).toString(),
        'wss://a/AI-Module/ws/live',
      );
      expect(endpoint(Uri.parse('http://a:8080/'), 'ws/live', socket: true).toString(), 'ws://a:8080/ws/live');
      expect(endpoint(Uri.parse('http://a:8080'), 'api/live/status').toString(), 'http://a:8080/api/live/status');
    });
  });

  group('畫面轉正', () {
    test('四個方向與鏡像', () {
      expect(_cornerNames(encodeFrame(_corners(turns: 0))), '40x20 RGBW');
      expect(_cornerNames(encodeFrame(_corners(turns: 1))), '20x40 BRWG');
      expect(_cornerNames(encodeFrame(_corners(turns: 2))), '40x20 WBGR');
      expect(_cornerNames(encodeFrame(_corners(turns: 3))), '20x40 GWRB');
      expect(_cornerNames(encodeFrame(_corners(turns: 0, mirror: true))), '40x20 GRWB');
    });

    test('Android 感光元件角度', () {
      expect(androidQuarterTurns(sensorDegrees: 90, deviceDegrees: 0, front: false), 1);
      expect(androidQuarterTurns(sensorDegrees: 90, deviceDegrees: 90, front: false), 0);
      expect(androidQuarterTurns(sensorDegrees: 90, deviceDegrees: 270, front: false), 2);
      expect(androidQuarterTurns(sensorDegrees: 270, deviceDegrees: 0, front: true), 3);
      expect(androidQuarterTurns(sensorDegrees: 270, deviceDegrees: 90, front: true), 0);
    });

    test('YUV420 交錯色度與列填充', () {
      const w = 32, h = 16, stride = 40;
      // 純紅：Y=76 U=85 V=255
      final y = Uint8List(stride * h)..fillRange(0, stride * h, 76);
      final u = Uint8List(stride * (h ~/ 2) - 1)..fillRange(0, stride * (h ~/ 2) - 1, 85);
      final v = Uint8List(stride * (h ~/ 2) - 1)..fillRange(0, stride * (h ~/ 2) - 1, 255);
      final jpeg = encodeFrame(
        RawFrame(
          width: w,
          height: h,
          quarterTurns: 1,
          planes: [RawPlane(y, stride, 1), RawPlane(u, stride, 2), RawPlane(v, stride, 2)],
        ),
      );
      final image = img.decodeJpg(jpeg)!;
      expect((image.width, image.height), (16, 32));
      final p = image.getPixel(8, 8);
      expect(p.r, greaterThan(230));
      expect(p.g, lessThan(30));
      expect(p.b, lessThan(30));
    });

    test('大畫面縮到 640', () {
      final frame = RawFrame(
        width: 1280,
        height: 720,
        quarterTurns: 1,
        planes: [RawPlane(Uint8List(1280 * 720 * 4), 1280 * 4, 4)],
      );
      final image = img.decodeJpg(encodeFrame(frame))!;
      expect((image.width, image.height), (360, 640));
    });
  });

  group('錄音', () {
    test('停頓後自動結束，太安靜或太久也會停', () {
      final talk = EndOfSpeech();
      expect(talk.add(0.2, 1), isFalse);
      expect(talk.add(0.001, 1), isFalse);
      expect(talk.add(0.001, 0.4), isTrue);
      final silent = EndOfSpeech();
      expect(silent.add(0.001, 5.9), isFalse);
      expect(silent.add(0.001, 0.2), isTrue);
      expect(silent.heard, isFalse);
      expect((EndOfSpeech()..add(0.2, 11)).add(0.2, 1.1), isTrue);
    });

    test('WAV 檔頭', () {
      final wav = wavFromPcm(Uint8List(3200));
      final data = ByteData.sublistView(wav);
      expect(wav.length, 3244);
      expect(String.fromCharCodes(wav.sublist(0, 4)), 'RIFF');
      expect(data.getUint32(24, Endian.little), 16000);
      expect(data.getUint32(40, Endian.little), 3200);
    });

    test('音量容許奇數長度', () {
      expect(loudness(Uint8List(0)), 0);
      expect(loudness(Uint8List(1)), 0);
      expect(loudness(Uint8List.fromList([0xff, 0x7f, 0x01])), closeTo(1, 0.01));
    });
  });

  test('朗讀只用離線聲音，台灣中文優先', () {
    final voices = [
      {'name': 'Google 國語（臺灣）', 'locale': 'zh-TW'},
      {'name': 'cmn-tw-x-ctc-network', 'locale': 'zh-TW', 'network_required': '1'},
      {'name': 'cmn-cn-local', 'locale': 'zh-CN', 'network_required': '0'},
      {'name': 'cmn-tw-local', 'locale': 'zh_TW', 'network_required': '0'},
    ];
    expect(pickOfflineVoice(voices, 'zh')!['name'], 'cmn-tw-local');
    expect(pickOfflineVoice(voices.sublist(0, 2), 'zh'), isNull);
    expect(pickOfflineVoice(voices, 'en'), isNull);
  });

  group('連線', () {
    testWidgets('一次只送一格，沒回應就重連', (tester) async {
      final opened = <_Channel>[];
      final client = _client(opened);
      await client.open();
      await tester.pump();
      client.sendFrame(Uint8List(3));
      client.sendFrame(Uint8List(3));
      expect(opened.single.sink.sent, hasLength(1));
      opened.single.push(_scene);
      await tester.pump();
      expect(client.detections.single.box, const Rect.fromLTRB(0.1, 0.1, 0.6, 0.6));
      client.sendFrame(Uint8List(3));
      await tester.pump(LiveClient.replyTimeout);
      expect(client.online, isFalse);
      expect(opened.single.sink.closed, isTrue);
      await tester.pump(const Duration(seconds: 1));
      await tester.pump();
      expect(opened, hasLength(2));
      expect(client.online, isTrue);
      client.dispose();
    });

    testWidgets('問到一半斷線會有答覆，亂碼訊息不會當掉', (tester) async {
      final opened = <_Channel>[];
      final client = _client(opened);
      final answers = <Answer>[];
      client.answers.listen(answers.add);
      expect(client.ask('有人嗎'), isFalse);
      await client.open();
      expect(client.ask('有人嗎'), isTrue);
      expect(client.ask('第二題'), isFalse);
      opened.single.incoming.add('garbage');
      opened.single.push({'type': 'scene', 'width': 1, 'height': 1, 'detections': 'oops'});
      await tester.pump();
      expect(client.online, isTrue);
      await opened.single.incoming.close();
      await tester.pump();
      expect(answers.single.isError, isTrue);
      expect(client.waitingForAnswer, isFalse);
      client.dispose();
      await tester.pump(const Duration(seconds: 10));
      expect(opened, hasLength(1));
    });
  });

  testWidgets('等太久的答案不會變成下一題的答案', (tester) async {
    final opened = <_Channel>[];
    final client = _client(opened);
    final answers = <Answer>[];
    client.answers.listen(answers.add);
    await client.open();
    client.ask('第一題');
    await tester.pump(LiveClient.answerTimeout);
    expect(answers.single.isError, isTrue);
    await tester.pump(const Duration(seconds: 1));
    await tester.pump();
    expect(client.ask('第二題'), isTrue);
    opened.first.push({'type': 'answer', 'text': '第一題的答案', 'lang': 'zh'});
    await tester.pump();
    expect(answers, hasLength(1));
    opened.last.push({'type': 'answer', 'text': '第二題的答案', 'lang': 'zh'});
    await tester.pump();
    expect(answers.last.text, '第二題的答案');
    client.dispose();
  });

  testWidgets('暫停後舊連線才失敗，不會在背景重連或弄斷新連線', (tester) async {
    final first = Completer<void>();
    final opened = <_Channel>[];
    final client = LiveClient(
      Uri.parse('https://x/'),
      connect: (_) {
        opened.add(_Channel(opened.isEmpty ? first.future : null));
        return opened.last;
      },
      httpClient: MockClient((_) async => http.Response('{}', 200)),
    );
    unawaited(client.open());
    client.pause();
    await client.open();
    expect(client.online, isTrue);
    first.completeError('timeout');
    await tester.pump(const Duration(seconds: 10));
    expect(client.online, isTrue);
    expect(opened, hasLength(2));
    client.dispose();
  });

  test('鎖定的是點到的那一個，不是同類的另一個', () {
    Detection cup(double x) => Detection('cup', '杯子', 0.9, Rect.fromLTWH(x, 0.4, 0.1, 0.1));
    final left = cup(0.1), right = cup(0.7);
    expect(follow(cup(0.68), [left, right]), same(right));
    expect(follow(cup(0.12), [right, left]), same(left));
    expect(follow(cup(0.1), [right]), isNull);
  });

  group('畫面', () {
    for (final (name, size, scale) in [
      ('小手機', const Size(320, 568), 1.0),
      ('一般手機', const Size(390, 844), 1.0),
      ('大字體', const Size(360, 640), 2.0),
      ('橫放', const Size(844, 390), 1.0),
      ('平板', const Size(1024, 1366), 1.0),
    ]) {
      testWidgets('$name 不會爆版，問答完整', (tester) async {
        tester.view.physicalSize = size;
        tester.view.devicePixelRatio = 1;
        tester.platformDispatcher.textScaleFactorTestValue = scale;
        addTearDown(tester.view.reset);
        addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
        final opened = <_Channel>[];
        final client = _client(opened);
        await tester.pumpWidget(
          MaterialApp(
            home: LiveQaScreen(server: Uri.parse('https://x/'), client: client),
          ),
        );
        await tester.pump(const Duration(milliseconds: 300));
        opened.single.push(_scene);
        await tester.pump(const Duration(milliseconds: 300));
        await tester.tap(find.text('這是什麼？'));
        await tester.pump(const Duration(milliseconds: 300));
        expect(jsonDecode(opened.single.sink.sent.single as String), {'type': 'ask', 'text': '這是什麼？'});
        opened.single.push({'type': 'answer', 'text': '畫面中我看到1 隻貓。', 'trace': '', 'lang': 'zh'});
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 600));
        expect(find.text('畫面中我看到1 隻貓。'), findsOneWidget);
        // 語音模型還沒好：引導到鍵盤，而不是沒反應
        await tester.tap(find.bySemanticsLabel('用說的發問'));
        await tester.pump(const Duration(milliseconds: 600));
        expect(find.byType(TextField), findsOneWidget);
        expect(find.textContaining('語音辨識模型還沒訓練好'), findsOneWidget);
        await tester.pump(const Duration(seconds: 7));
        await tester.pumpWidget(const SizedBox());
        client.dispose();
        await tester.pump(const Duration(seconds: 1));
      });
    }
  });
}
