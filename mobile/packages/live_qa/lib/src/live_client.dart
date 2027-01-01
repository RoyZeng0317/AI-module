import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter/painting.dart';
import 'package:http/http.dart' as http;
import 'package:web_socket_channel/web_socket_channel.dart';

import 'socket_web.dart' if (dart.library.io) 'socket_io.dart';

/// 後端路由都接在 [server] 後面，保留子路徑（例如 https://pi.ts.net/AI-Module）。
Uri endpoint(Uri server, String path, {bool socket = false}) {
  final base = server.path.endsWith('/') ? server.path : '${server.path}/';
  final secure = server.scheme == 'https' || server.scheme == 'wss';
  return server.replace(scheme: socket ? (secure ? 'wss' : 'ws') : (secure ? 'https' : 'http'), path: '$base$path');
}

class Detection {
  const Detection(this.label, this.name, this.confidence, this.box, {this.unit = '個'});

  final String label;
  final String name;
  final double confidence;

  /// 量詞，例如「隻」。
  final String unit;

  /// 以畫面寬高為 1 的比例座標。
  final Rect box;

  static List<Detection> parse(Map<String, dynamic> scene) {
    final w = (scene['width'] as num? ?? 0).toDouble();
    final h = (scene['height'] as num? ?? 0).toDouble();
    if (w <= 0 || h <= 0) return const [];
    return [
      for (final item in scene['detections'] as List)
        Detection(
          item['label'] as String,
          (item['name'] ?? item['label']) as String,
          (item['confidence'] as num).toDouble(),
          Rect.fromLTRB(
            ((item['box'][0] as num) / w).clamp(0.0, 1.0),
            ((item['box'][1] as num) / h).clamp(0.0, 1.0),
            ((item['box'][2] as num) / w).clamp(0.0, 1.0),
            ((item['box'][3] as num) / h).clamp(0.0, 1.0),
          ),
          unit: (item['unit'] ?? '個') as String,
        ),
    ];
  }
}

class Answer {
  const Answer(this.text, {this.lang = 'zh', this.isError = false});

  final String text;
  final String lang;
  final bool isError;
}

/// 一條 /ws/live 連線：送畫面、收偵測結果、送問題、收答案；斷線自動重連。
class LiveClient extends ChangeNotifier {
  LiveClient(this.server, {String cookie = '', WebSocketChannel Function(Uri)? connect, http.Client? httpClient})
    : _headers = {if (cookie.isNotEmpty) 'cookie': cookie},
      _connect = connect ?? ((uri) => connectSocket(uri, {if (cookie.isNotEmpty) 'cookie': cookie})),
      _http = httpClient ?? http.Client();

  static const replyTimeout = Duration(seconds: 12);
  static const answerTimeout = Duration(seconds: 60);

  final Uri server;

  /// 登入憑證；後端只服務登入的人。
  final Map<String, String> _headers;
  final WebSocketChannel Function(Uri) _connect;
  final http.Client _http;

  final _answers = StreamController<Answer>.broadcast();
  WebSocketChannel? _channel;
  StreamSubscription<dynamic>? _subscription;
  Timer? _retry, _frameTimer, _answerTimer;
  int _failures = 0;
  bool _closed = false;

  bool online = false;
  bool speechReady = false;
  List<Detection> detections = const [];

  /// 伺服器對目前畫面的說明，例如偵測失敗。
  String? sceneError;

  Stream<Answer> get answers => _answers.stream;
  bool get waitingForAnswer => _answerTimer != null;

  /// 上一格還沒回來就不送下一格，慢的伺服器才不會越積越多。
  bool get canSendFrame => online && _frameTimer == null;

  Future<void> open() async {
    if (_closed || _channel != null) return;
    _retry?.cancel();
    WebSocketChannel? channel;
    try {
      channel = _channel = _connect(endpoint(server, 'ws/live', socket: true));
      _subscription = channel.stream.listen(_receive, onDone: () => _lost(channel!), onError: (_) => _lost(channel!));
      await channel.ready;
    } catch (_) {
      // 只處理這一次的連線：等待期間可能已經暫停，或換成另一條新的連線
      if (channel == _channel) _lost(channel);
      return;
    }
    if (_closed || channel != _channel) return;
    _failures = 0;
    online = true;
    notifyListeners();
    unawaited(_checkSpeech());
  }

  Future<void> _checkSpeech() async {
    try {
      final response = await _http.get(endpoint(server, 'api/live/status'), headers: _headers);
      speechReady = response.statusCode == 200 && jsonDecode(response.body)['speech_ready'] == true;
    } catch (_) {
      speechReady = false;
    }
    if (!_closed) notifyListeners();
  }

  void _lost(WebSocketChannel? channel) {
    if (_closed || channel != _channel) return;
    _subscription?.cancel();
    unawaited(channel?.sink.close().catchError((_) {}));
    _channel = null;
    online = false;
    detections = const [];
    sceneError = null;
    _frameTimer?.cancel();
    _frameTimer = null;
    if (waitingForAnswer) _finish(const Answer('連線中斷了，請再問一次。', isError: true));
    _retry?.cancel();
    _retry = Timer(Duration(seconds: 1 << _failures.clamp(0, 3)), open);
    _failures++;
    notifyListeners();
  }

  void _receive(dynamic raw) {
    final Map<String, dynamic> message;
    try {
      message = jsonDecode(raw as String) as Map<String, dynamic>;
      if (message['type'] == 'scene') {
        detections = Detection.parse(message);
        sceneError = message['error'] as String?;
        _frameTimer?.cancel();
        _frameTimer = null;
        notifyListeners();
        return;
      }
    } catch (_) {
      return;
    }
    _finish(
      Answer('${message['text']}', lang: message['lang'] == 'en' ? 'en' : 'zh', isError: message['type'] != 'answer'),
    );
  }

  void _finish(Answer answer) {
    _answerTimer?.cancel();
    _answerTimer = null;
    _answers.add(answer);
    if (!_closed) notifyListeners();
  }

  void sendFrame(Uint8List jpeg) {
    if (!canSendFrame) return;
    final channel = _channel!;
    _frameTimer = Timer(replyTimeout, () => _lost(channel));
    channel.sink.add(jpeg);
  }

  /// 回傳 false 代表現在不能問（離線，或上一題還沒答完）。
  ///
  /// [target] 是使用者點選的框，後端只針對那一個回答顏色與位置。
  bool ask(String text, {Rect? target}) {
    if (!online || waitingForAnswer) return false;
    final channel = _channel!;
    _answerTimer = Timer(answerTimeout, () {
      _finish(const Answer('等太久沒有回覆，請再問一次。', isError: true));
      _lost(channel); // 換一條連線，遲來的答案才不會被當成下一題的
    });
    channel.sink.add(
      jsonEncode({
        'type': 'ask',
        'text': text,
        if (target != null) 'target': [target.left, target.top, target.right, target.bottom],
      }),
    );
    notifyListeners();
    return true;
  }

  /// 把錄音交給伺服器上自己訓練的語音辨識；失敗時丟出可以直接顯示的文字。
  Future<String> transcribe(Uint8List wav) async {
    final http.Response response;
    try {
      response = await _http
          .post(endpoint(server, 'api/live/listen'), headers: {..._headers, 'content-type': 'audio/wav'}, body: wav)
          .timeout(const Duration(seconds: 30));
    } catch (_) {
      throw '語音送不出去，請檢查網路。';
    }
    Object? body;
    try {
      body = jsonDecode(utf8.decode(response.bodyBytes));
    } catch (_) {}
    if (response.statusCode == 200 && body is Map) return '${body['text']}'.trim();
    throw body is Map && body['detail'] is String ? body['detail'] as String : '語音辨識失敗（${response.statusCode}）';
  }

  /// App 進背景時關掉連線，回來再 [open]。
  void pause() {
    _retry?.cancel();
    _frameTimer?.cancel();
    _frameTimer = null;
    final channel = _channel;
    _channel = null;
    _subscription?.cancel();
    unawaited(channel?.sink.close().catchError((_) {}));
    online = false;
    detections = const [];
    if (waitingForAnswer) _finish(const Answer('連線中斷了，請再問一次。', isError: true));
    if (!_closed) notifyListeners();
  }

  @override
  void dispose() {
    _closed = true;
    pause();
    _answers.close();
    _http.close();
    super.dispose();
  }
}
