import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'api.dart';
import 'theme.dart';

enum LinkState { unset, connecting, online, offline }

/// 全 App 共用的狀態：設定、連線、伺服器提供的功能與用量。
class AppState extends ChangeNotifier {
  AppState(this._prefs, {SincoApi Function(Uri)? apiFactory}) : _apiFactory = apiFactory ?? SincoApi.new {
    accent = Accent.values.asNameMap()[_prefs.getString('accent')] ?? Accent.mint;
    reduceMotion = _prefs.getBool('reduceMotion') ?? false;
    haptics = _prefs.getBool('haptics') ?? true;
    voiceSpeak = _prefs.getBool('voiceSpeak') ?? true;
    voiceAutoSend = _prefs.getBool('voiceAutoSend') ?? false;
    mode = _prefs.getString('mode') ?? 'auto';
    persona = _prefs.getString('persona') ?? 'sinco';
    final saved = parseServer(_prefs.getString('server') ?? '');
    if (saved != null) {
      _api = _apiFactory(saved);
      link = LinkState.connecting;
    }
  }

  final SharedPreferences _prefs;
  final SincoApi Function(Uri) _apiFactory;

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
    if (uri == _api?.baseUri) {
      next.close(); // 同一台，不用換連線，也不會打斷正在進行的對話
    } else {
      _api?.close();
      _api = next;
    }
    await _prefs.setString('server', uri.toString());
    await refresh();
  }

  Future<void> refresh() async {
    final api = _api;
    if (api == null) return;
    if (link != LinkState.online) {
      link = LinkState.connecting;
      notifyListeners();
    }
    try {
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
      api.gpu().then((v) => api == _api ? gpu = v : null).catchError((_) => null),
      api.notifications().then((v) => api == _api ? notifications = v : null).catchError((_) => null),
    ]);
    if (api == _api) notifyListeners();
  }

  Future<void> markNotificationsRead() async {
    final api = _api;
    if (api == null || unread == 0) return;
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
