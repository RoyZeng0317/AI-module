import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'api.dart';
import 'theme.dart';

enum LinkState { unset, connecting, online, offline, signedOut }

/// 對外公開的版本在建置時就決定網址：`--dart-define=SINCO_SERVER=https://…`。
/// 沒有設定時是自己用的版本，可以在「設定」改網址。
const _builtInServer = String.fromEnvironment('SINCO_SERVER');

/// 全 App 共用的狀態：設定、連線、伺服器提供的功能與用量。
class AppState extends ChangeNotifier {
  AppState(this._prefs, {SincoApi Function(Uri)? apiFactory, String publicServer = _builtInServer})
      : _apiFactory = apiFactory ?? SincoApi.new,
        publicBuild = publicServer.isNotEmpty {
    accent = Accent.values.asNameMap()[_prefs.getString('accent')] ?? Accent.mint;
    reduceMotion = _prefs.getBool('reduceMotion') ?? false;
    haptics = _prefs.getBool('haptics') ?? true;
    voiceSpeak = _prefs.getBool('voiceSpeak') ?? true;
    voiceAutoSend = _prefs.getBool('voiceAutoSend') ?? false;
    mode = _prefs.getString('mode') ?? 'auto';
    persona = _prefs.getString('persona') ?? 'sinco';
    final saved = parseServer(publicBuild ? publicServer : _prefs.getString('server') ?? '');
    if (saved != null) {
      final api = _use(saved);
      if (_prefs.getString('sessionServer') == '$saved') api.cookie = _prefs.getString('session') ?? '';
      link = publicBuild && api.cookie.isEmpty ? LinkState.signedOut : LinkState.connecting;
    }
  }

  final SharedPreferences _prefs;
  final SincoApi Function(Uri) _apiFactory;

  /// 對外公開的版本：固定網址、沒有任何連線設定。
  final bool publicBuild;

  /// 登入的人；還不知道或還沒登入時是 null。
  Account? account;

  /// 只顯示一般使用者需要的東西：沒有信心度、模型、顯示卡這些開發用的內容。
  bool get simple => publicBuild || account?.admin == false;

  late Accent accent;
  late bool reduceMotion;
  late bool haptics;
  late bool voiceSpeak;
  late bool voiceAutoSend;
  late String mode;
  late String persona;

  SincoApi? _api;
  SincoApi? get api => _api;
  LinkState link = LinkState.unset;
  String linkError = '';

  Set<String> routes = const {};
  CommandCatalog commands = CommandCatalog.empty;
  Usage? usage;
  GpuInfo? gpu;
  List<AppNotification> notifications = const [];
  int get unread => notifications.where((n) => !n.read).length;

  bool hasRoute(String? route) => route == null || (link == LinkState.online && routes.contains(route));

  SincoApi _use(Uri uri) {
    final api = _apiFactory(uri)..plain = publicBuild;
    api.onSignedOut = () {
      if (api == _api) _signedOut();
    };
    return _api = api;
  }

  void _signedOut() {
    account = null;
    usage = null;
    gpu = null;
    notifications = const [];
    link = LinkState.signedOut;
    _saveSession('');
    notifyListeners();
  }

  void _saveSession(String cookie) {
    _api?.cookie = cookie;
    _prefs.setString('session', cookie);
    _prefs.setString('sessionServer', '${_api?.baseUri}');
  }

  Future<void> login(String name, String password, {bool register = false}) async {
    final api = _api;
    if (api == null) throw const ApiException('請先填入伺服器網址');
    await api.login(name, password, register: register);
    _saveSession(api.cookie);
    await refresh();
  }

  /// 就算伺服器沒回應，這支手機也要登出。
  Future<void> logout() async {
    try {
      await _api?.logout();
    } on ApiException catch (_) {}
    _signedOut();
  }

  Future<void> changePassword(String old, String next) async {
    await _api!.changePassword(old, next);
    _saveSession(_api!.cookie);
  }

  Future<void> deleteAccount(String password) async {
    await _api!.deleteAccount(password);
    _signedOut();
  }

  /// 先測試再儲存；失敗時丟出 [ApiException]，原本的設定不變。
  Future<void> connect(String input) async {
    final uri = parseServer(input);
    if (uri == null) throw const ApiException('網址格式不對，例如 192.168.1.20:8080 或 https://名稱.ts.net/AI-Module');
    final next = _apiFactory(uri);
    try {
      await next.health();
    } on ApiException {
      next.close();
      rethrow;
    }
    next.close();
    if (uri != _api?.baseUri) { // 同一台就不用換連線，也不會打斷正在進行的對話
      _api?.close();
      _use(uri);
      account = null;
      _saveSession(''); // 登入憑證只給原本那台伺服器
    }
    await _prefs.setString('server', uri.toString());
    await refresh();
  }

  Future<void> refresh() async {
    final api = _api;
    if (api == null) return;
    if (link != LinkState.online && link != LinkState.signedOut) {
      link = LinkState.connecting;
      notifyListeners();
    }
    try {
      final who = await api.session();
      if (api != _api) return;
      if (who == null) {
        _signedOut();
        return;
      }
      account = who;
      if (simple) {
        mode = 'auto';
        persona = 'sinco';
      }
      final (nextRoutes, nextCommands) = await (api.routes(), api.commands()).wait;
      if (api != _api) return;
      routes = nextRoutes;
      commands = nextCommands;
      link = LinkState.online;
      linkError = '';
    } catch (e) {
      if (api != _api) return;
      link = LinkState.offline;
      final cause = e is ParallelWaitError ? (e.errors.$1 ?? e.errors.$2)?.error : e;
      linkError = cause is ApiException ? cause.message : '連線失敗';
      notifyListeners();
      return;
    }
    notifyListeners();
    // 這三項只是輔助資訊，任何一項失敗都不影響連線狀態。
    await Future.wait([
      api.usage().then((v) => api == _api ? usage = v : null).catchError((_) => null),
      if (!simple) api.gpu().then((v) => api == _api ? gpu = v : null).catchError((_) => null),
      api.notifications().then((v) => api == _api ? notifications = _seen(v) : null).catchError((_) => null),
    ]);
    if (api == _api) notifyListeners();
  }

  /// 伺服器上的已讀是全站共用的，只有管理員能改；一般使用者的已讀記在手機上。
  List<AppNotification> _seen(List<AppNotification> items) {
    if (!simple) return items;
    final seen = _prefs.getInt('noticesSeen') ?? 0;
    return [for (final n in items) AppNotification(n.message, n.createdAt, (n.createdAt?.millisecondsSinceEpoch ?? 0) <= seen)];
  }

  Future<void> markNotificationsRead() async {
    final api = _api;
    if (api == null || unread == 0) return;
    if (simple) {
      final latest = notifications.map((n) => n.createdAt?.millisecondsSinceEpoch ?? 0).reduce(math.max);
      await _prefs.setInt('noticesSeen', latest);
      notifications = _seen(notifications);
      notifyListeners();
      return;
    }
    notifications = await api.markNotificationsRead();
    notifyListeners();
  }

  void setAccent(Accent value) {
    accent = value;
    _prefs.setString('accent', value.name);
    notifyListeners();
  }

  void setReduceMotion(bool value) {
    reduceMotion = value;
    _prefs.setBool('reduceMotion', value);
    notifyListeners();
  }

  void setHaptics(bool value) {
    haptics = value;
    _prefs.setBool('haptics', value);
    notifyListeners();
  }

  void setVoiceSpeak(bool value) {
    voiceSpeak = value;
    _prefs.setBool('voiceSpeak', value);
    notifyListeners();
  }

  void setVoiceAutoSend(bool value) {
    voiceAutoSend = value;
    _prefs.setBool('voiceAutoSend', value);
    notifyListeners();
  }

  void setMode(String value) {
    mode = value;
    _prefs.setString('mode', value);
    notifyListeners();
  }

  void setPersona(String value) {
    persona = value;
    _prefs.setString('persona', value);
    notifyListeners();
  }

  void tap() {
    if (haptics) HapticFeedback.lightImpact();
  }
}

class AppScope extends InheritedNotifier<AppState> {
  const AppScope({super.key, required AppState state, required super.child}) : super(notifier: state);
  static AppState of(BuildContext context) => context.dependOnInheritedWidgetOfExactType<AppScope>()!.notifier!;
  static AppState read(BuildContext context) => context.getInheritedWidgetOfExactType<AppScope>()!.notifier!;
}

extension MotionContext on BuildContext {
  /// App 設定或系統的「減少動態效果」任一開啟，就只保留必要的變化。
  bool get calm => AppScope.of(this).reduceMotion || MediaQuery.disableAnimationsOf(this);
}
