import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http;

/// 給使用者看的錯誤：[message] 一律是可以直接顯示的中文。
class ApiException implements Exception {
  const ApiException(this.message, {this.status});
  final String message;
  final int? status;
  @override
  String toString() => message;
}

/// 登入的人。管理員看得到全部功能，一般使用者是對外公開的版本。
class Account {
  const Account(this.name, {required this.admin});
  final String name;
  final bool admin;
}

class ChatReply {
  const ChatReply(this.text, this.trace);
  final String text;
  final String trace;
}

class ConversationSummary {
  const ConversationSummary(this.id, this.title, this.updatedAt);
  final String id;
  final String title;
  final DateTime? updatedAt;
}

class StoredMessage {
  const StoredMessage(this.fromUser, this.text);
  final bool fromUser;
  final String text;
}

class Detection {
  const Detection(this.label, this.confidence, this.box);
  final String label;
  final double confidence;

  /// 原圖像素座標：[x1, y1, x2, y2]
  final List<double> box;
}

class DetectionResult {
  const DetectionResult(this.items, this.width, this.height);
  final List<Detection> items;
  final double width;
  final double height;
}

class CommandCatalog {
  const CommandCatalog(this.commands, this.arguments, this.modes, this.modeLabels);
  final List<String> commands;
  final Map<String, List<String>> arguments;
  final List<String> modes;
  final Map<String, String> modeLabels;
  static const empty = CommandCatalog([], {}, ['auto', 'sinco', 'code'], {});
}

class Usage {
  const Usage(this.used, this.limit, this.windowHours);
  final int used;
  final int limit;
  final int windowHours;
  double get ratio => limit <= 0 ? 0 : (used / limit).clamp(0, 1).toDouble();
}

class GpuInfo {
  const GpuInfo(this.available, this.name, this.usedMb, this.totalMb, this.temperature);
  final bool available;
  final String? name;
  final num? usedMb;
  final num? totalMb;
  final num? temperature;
}

class AppNotification {
  const AppNotification(this.message, this.createdAt, this.read);
  final String message;
  final DateTime? createdAt;
  final bool read;
}

/// 把使用者輸入的伺服器位址整理成標準網址；看不懂就回傳 null。
Uri? parseServer(String input) {
  var text = input.trim();
  if (text.isEmpty || text.contains(RegExp(r'\s'))) return null;
  if (!text.contains('://')) {
    text = '${text.split('/').first.endsWith('.ts.net') ? 'https' : 'http'}://$text';
  }
  final uri = Uri.tryParse(text);
  if (uri == null || uri.host.isEmpty || !(uri.isScheme('http') || uri.isScheme('https'))) return null;
  if (uri.hasPort && (uri.port < 1 || uri.port > 65535)) return null;
  return Uri(
    scheme: uri.scheme,
    host: uri.host,
    port: uri.hasPort ? uri.port : null,
    path: uri.path.replaceFirst(RegExp(r'/+$'), ''),
  );
}

/// web/backend/app.py 的用戶端。所有失敗都轉成 [ApiException]。
class SincoApi {
  SincoApi(this.baseUri, {http.Client? client}) : _client = client ?? http.Client();

  /// 伺服器網址，含子路徑（例如 https://pi.example.ts.net/AI-Module）。
  final Uri baseUri;
  final http.Client _client;

  /// 登入憑證（後端 set-cookie 給的），每次請求都帶著。
  String cookie = '';

  /// 對外公開的版本：錯誤只說使用者能處理的事，不提伺服器與網址。
  bool plain = false;

  /// 登入過期。
  void Function()? onSignedOut;

  static const _short = Duration(seconds: 12);

  /// 本機模型在 CPU 上可能要想很久。
  static const _long = Duration(minutes: 3);

  Uri uri(String path, [Map<String, String>? query]) =>
      baseUri.replace(path: '${baseUri.path}$path', queryParameters: query);

  void close() => _client.close();

  Future<dynamic> _json(String method, String path, {Object? body, Duration timeout = _short, Future<void>? abort}) {
    final request = http.AbortableRequest(method, uri(path), abortTrigger: abort);
    if (body != null) {
      request.headers['content-type'] = 'application/json; charset=utf-8';
      request.body = jsonEncode(body);
    }
    return _send(request, timeout);
  }

  Future<dynamic> _send(http.BaseRequest request, Duration timeout) async {
    final data = _decode(await _fetch(request, timeout));
    if (data == null) throw ApiException(plain ? 'Sinco 現在沒有回應，請稍後再試' : '這個網址有回應，但不是 Sinco 伺服器');
    return data;
  }

  /// 後端用 cookie 記住登入；多個 set-cookie 會被合併成一行。
  void _remember(String? header) {
    if (header == null) return;
    final kept = {for (final c in cookie.split('; ')) if (c.contains('=')) c.split('=').first: c};
    for (final m in RegExp('(sinco_(?:admin|user))=([^;,]*)').allMatches(header)) {
      m[2]!.replaceAll('"', '').isEmpty ? kept.remove(m[1]) : kept[m[1]!] = m[0]!;
    }
    cookie = kept.values.join('; ');
  }

  static dynamic _decode(Uint8List bytes) {
    try {
      return jsonDecode(utf8.decode(bytes));
    } on FormatException {
      return null;
    }
  }

  Future<Uint8List> _fetch(http.BaseRequest request, Duration timeout) async {
    final http.Response response;
    if (cookie.isNotEmpty) request.headers['cookie'] = cookie;
    try {
      response = await _client.send(request).then(http.Response.fromStream).timeout(timeout);
    } on TimeoutException {
      throw ApiException(plain ? 'Sinco 想太久了，請稍後再試' : '伺服器太久沒有回應，請稍後再試');
    } on http.RequestAbortedException {
      throw ApiException(plain ? '已停止' : '已停止等待，不過伺服器可能還是會把這題算完');
    } catch (_) {
      throw ApiException(plain ? 'Sinco 現在沒有回應，請檢查手機的網路，或稍後再試' : '連不上伺服器，請確認電腦上的 Sinco 有開，而且手機連得到它');
    }
    _remember(response.headers['set-cookie']);
    if (response.statusCode >= 400) {
      final data = _decode(response.bodyBytes);
      final detail = data is Map ? data['detail'] : null;
      if (response.statusCode == 401 && !request.url.path.contains('/api/account/')) onSignedOut?.call();
      if (plain && (response.statusCode >= 500 || detail is! String || detail.isEmpty)) {
        throw ApiException('Sinco 暫時沒辦法處理，請稍後再試一次', status: response.statusCode);
      }
      if (response.statusCode == 500) {
        // 沒被攔截的程式錯誤：原文可能是一大段英文，只留第一行的開頭方便查問題。
        final line = '$detail'.split('\n').first;
        throw ApiException('Sinco 在電腦上執行時出錯了，請看電腦的紀錄\n（${line.length > 90 ? '${line.substring(0, 90)}…' : line}）', status: 500);
      }
      throw ApiException(
        detail is String && detail.isNotEmpty ? detail : '伺服器回報錯誤（${response.statusCode}）',
        status: response.statusCode,
      );
    }
    return response.bodyBytes;
  }

  static T _parse<T>(T Function() read) {
    try {
      return read();
    } on ApiException {
      rethrow;
    } catch (_) {
      throw const ApiException('收到的資料格式看不懂，請把 App 更新到最新版');
    }
  }

  Future<void> health() async {
    final data = await _json('GET', '/api/health');
    if (data is! Map || data['status'] != 'ok') {
      throw const ApiException('這個網址有回應，但不是 Sinco 伺服器');
    }
  }

  /// 現在登入的人；null 代表要先登入。
  Future<Account?> session() async {
    try {
      return _account(await _json('GET', '/api/account/session'));
    } on ApiException catch (e) {
      if (e.status == 404) return const Account('', admin: true); // 還沒有登入功能的舊伺服器
      rethrow;
    }
  }

  Future<Account?> login(String name, String password, {bool register = false}) async => _account(await _json(
      'POST', register ? '/api/account/register' : '/api/account/login',
      body: {'username': name, 'password': password}));

  Future<void> logout() => _json('POST', '/api/account/logout');

  Future<void> changePassword(String old, String next) =>
      _json('POST', '/api/account/password', body: {'password': old, 'new_password': next});

  Future<void> deleteAccount(String password) => _json('POST', '/api/account/delete', body: {'password': password});

  static Account? _account(dynamic data) => _parse(
      () => data['role'] == null ? null : Account(data['name'] as String? ?? '', admin: data['role'] == 'admin'));

  /// 伺服器有哪些路由。舊版伺服器沒有這支 API，就只當作有基本功能。
  Future<Set<String>> routes() async {
    final dynamic data;
    try {
      data = await _json('GET', '/api/features');
    } on ApiException catch (e) {
      if (e.status == 404) return const {'/api/chat', '/api/detect', '/api/notifications'};
      rethrow;
    }
    return _parse(() => {for (final r in data['routes'] as List) r as String});
  }

  Future<CommandCatalog> commands() async {
    final data = await _json('GET', '/api/commands');
    return _parse(() => CommandCatalog(
          List<String>.from(data['commands'] as List),
          {
            for (final e in (data['arg_suggestions'] as Map).entries)
              e.key as String: List<String>.from(e.value as List),
          },
          List<String>.from(data['model_modes'] as List),
          Map<String, String>.from(data['model_labels'] as Map),
        ));
  }

  Future<ChatReply> chat(String message,
      {String? conversationId, String mode = 'auto', String persona = 'sinco', Future<void>? abort}) async {
    final data = await _json('POST', '/api/chat', timeout: _long, abort: abort, body: {
      'message': message,
      'conversation_id': conversationId,
      'force_mode': mode,
      'persona': persona,
    });
    return _parse(() => ChatReply(data['reply'] as String, data['trace']?.toString() ?? ''));
  }

  Future<List<ConversationSummary>> conversations() async {
    final data = await _json('GET', '/api/conversations');
    return _parse(() => [for (final c in data as List) _summary(c as Map)]);
  }

  Future<ConversationSummary> createConversation() async {
    final data = await _json('POST', '/api/conversations');
    return _parse(() => _summary(data as Map));
  }

  Future<List<StoredMessage>> messages(String id) async {
    final data = await _json('GET', '/api/conversations/$id');
    return _parse(() => [
          for (final m in data['messages'] as List) StoredMessage(m['role'] == 'user', m['content'] as String),
        ]);
  }

  Future<void> renameConversation(String id, String title) =>
      _json('PATCH', '/api/conversations/$id', body: {'title': title});

  Future<void> clearConversation(String id) => _json('POST', '/api/conversations/$id/clear');

  Future<void> deleteConversation(String id) => _json('DELETE', '/api/conversations/$id');

  static ConversationSummary _summary(Map c) =>
      ConversationSummary(c['id'] as String, c['title'] as String, _time(c['updated_at']));

  static DateTime? _time(Object? value) => value is String ? DateTime.tryParse(value)?.toLocal() : null;

  Future<DetectionResult> detect(Uint8List image, {double conf = .15}) async {
    final request = http.MultipartRequest('POST', uri('/api/detect', {'conf': '$conf'}))
      ..files.add(http.MultipartFile.fromBytes('frame', image, filename: 'photo.jpg'));
    final data = await _send(request, _long);
    return _parse(() {
      if (data['error'] != null) throw const ApiException('這個檔案不是看得懂的圖片');
      return DetectionResult(
        [
          for (final d in data['detections'] as List)
            Detection((d['name'] ?? d['label']) as String, (d['confidence'] as num).toDouble(),
                [for (final v in d['box'] as List) (v as num).toDouble()]),
        ],
        (data['width'] as num).toDouble(),
        (data['height'] as num).toDouble(),
      );
    });
  }

  /// 16-bit PCM 的 WAV 轉成文字；聽不清楚時是空字串。
  Future<String> transcribe(Uint8List wav, {Future<void>? abort}) async {
    final request = http.AbortableMultipartRequest('POST', uri('/api/voice/transcribe'), abortTrigger: abort)
      ..files.add(http.MultipartFile.fromBytes('audio', wav, filename: 'voice.wav'));
    final data = await _send(request, _long);
    return _parse(() => (data['text'] as String).trim());
  }

  /// 把文字唸出來，回傳 WAV。
  Future<Uint8List> speak(String text, {Future<void>? abort}) {
    final request = http.AbortableRequest('POST', uri('/api/voice/speak'), abortTrigger: abort)
      ..headers['content-type'] = 'application/json; charset=utf-8'
      ..body = jsonEncode({'text': text});
    return _fetch(request, _long);
  }

  Future<Usage> usage() async {
    final data = await _json('GET', '/api/usage');
    return _parse(() => Usage(data['chars_used'] as int, data['char_limit'] as int, data['window_hours'] as int));
  }

  Future<GpuInfo> gpu() async {
    final data = await _json('GET', '/api/gpu_info');
    return _parse(() => GpuInfo(data['available'] == true, data['name'] as String?, data['used_memory_mb'] as num?,
        data['total_memory_mb'] as num?, data['temperature_c'] as num?));
  }

  Future<List<AppNotification>> notifications() async => _notifications(await _json('GET', '/api/notifications'));

  Future<List<AppNotification>> markNotificationsRead() async =>
      _notifications(await _json('POST', '/api/notifications/mark_all_read'));

  static List<AppNotification> _notifications(dynamic data) => _parse(() => [
        for (final n in data as List)
          AppNotification(n['message'] as String, _time(n['created_at']), n['read'] == true),
      ]);
}
