import 'dart:async';

import 'package:flutter/foundation.dart';

import 'api.dart';
import 'app_state.dart';
import 'audio.dart';
import 'chat_controller.dart';
import 'reply.dart';

enum VoiceStage { idle, starting, recording, transcribing, thinking, preparing, speaking }

/// 一輪語音對話：錄音 → 轉成文字 → （使用者確認）→ 問 Sinco → 唸出回答。
/// 對話本身就是 [ChatController]，所以「對話」頁看得到同樣的內容。
class VoiceController extends ChangeNotifier {
  VoiceController(this.app, this.chat, this.audio, {required this.onHeard, this.maxLength = const Duration(minutes: 1)}) {
    audio.onInterrupted = _keepHeard;
  }
  final AppState app;
  final ChatController chat;
  final AudioDevice audio;

  /// 聽到的文字，交給使用者確認。
  final ValueChanged<String> onHeard;
  final Duration maxLength;

  static const listenRoute = '/api/voice/transcribe', speakRoute = '/api/voice/speak';

  /// 後端一次最多唸這麼多字。
  static const _speakLimit = 2000;

  VoiceStage stage = VoiceStage.idle;
  String error = '';
  DateTime since = DateTime.now();

  /// 回答太長，只唸前面一段。
  bool shortened = false;

  /// 每次開始、取消就加一；晚到的結果若屬於上一輪就丟棄。
  int _turn = 0;
  Completer<void> _stop = Completer();
  Timer? _limit;
  bool _disposed = false;

  /// 大按鈕：開始說、說完了、取消、打斷，都是同一顆。
  Future<void> toggle() async {
    switch (stage) {
      case VoiceStage.recording:
        await _finish(_turn);
      case VoiceStage.thinking:
        chat.stop(); // 停止的說明會出現在回答的位置
      case VoiceStage.starting || VoiceStage.transcribing:
        leave();
      default:
        await _listen();
    }
  }

  int _begin(VoiceStage next) {
    _limit?.cancel();
    if (!_stop.isCompleted) _stop.complete();
    _stop = Completer();
    _set(next);
    return ++_turn;
  }

  void _set(VoiceStage next, [String message = '']) {
    stage = next;
    error = message;
    since = DateTime.now();
    if (!_disposed) notifyListeners();
  }

  /// 放下手上的事：不再聽、不再唸。已經送出的問題會繼續，回答留在對話裡。
  void leave() {
    final recording = stage == VoiceStage.recording;
    _begin(VoiceStage.idle);
    if (recording) audio.stop().ignore();
  }

  /// 錄到一半被打斷：已經說的先轉成文字，不要丟掉。
  void _keepHeard() {
    if (stage == VoiceStage.recording) _finish(_turn);
  }

  /// App 切到背景：關掉麥克風和聲音，剛說的話還是會轉成文字。
  void background() {
    if (stage == VoiceStage.recording) {
      _keepHeard();
    } else if (stage != VoiceStage.transcribing) {
      leave();
    }
  }

  @override
  void dispose() {
    _disposed = true;
    leave();
    super.dispose();
  }

  Future<void> _listen() async {
    final turn = _begin(VoiceStage.starting);
    try {
      await audio.start();
    } on ApiException catch (e) {
      if (turn == _turn) _set(VoiceStage.idle, e.message);
      return;
    }
    if (turn != _turn) {
      // 打開麥克風的途中就取消了
      if (stage != VoiceStage.starting && stage != VoiceStage.recording) audio.stop().ignore();
      return;
    }
    _set(VoiceStage.recording);
    _limit = Timer(maxLength, () {
      if (turn == _turn && stage == VoiceStage.recording) _finish(turn);
    });
  }

  Future<void> _finish(int turn) async {
    _limit?.cancel();
    final quick = DateTime.now().difference(since) < const Duration(seconds: 1);
    _set(VoiceStage.transcribing);
    final stop = _stop.future;
    try {
      final sound = await audio.stop();
      if (turn != _turn) return;
      if (sound.length < const Duration(milliseconds: 400) && quick) throw const ApiException('太短了。按一下開始，說完再按一下');
      // 錄很久卻沒有資料，是麥克風沒送聲音，不是說太短
      if (sound.length < const Duration(milliseconds: 400) || sound.peak < .004) throw const ApiException('沒有收到聲音，請確認麥克風沒有被擋住或靜音');
      final text = await _api.transcribe(sound.toWav(), abort: stop);
      if (turn != _turn) return;
      if (text.isEmpty) throw const ApiException('沒聽清楚，請靠近一點再說一次，或直接打字');
      _set(VoiceStage.idle);
      onHeard(text);
    } on ApiException catch (e) {
      if (turn == _turn) _set(VoiceStage.idle, e.message);
    }
  }

  SincoApi get _api => app.api ?? (throw const ApiException('還沒連上伺服器，請先到「設定」輸入網址'));

  /// 送出問題，並唸出回答。
  Future<void> send(String text) => _answer(() => chat.send(text));

  Future<void> retry(ChatMessage failed) => _answer(() => chat.retry(failed));

  Future<void> _answer(Future<ChatMessage?> Function() ask) async {
    if (chat.thinking) return;
    if (stage == VoiceStage.recording) audio.stop().ignore();
    final turn = _begin(VoiceStage.thinking);
    final reply = await ask();
    if (turn != _turn) return;
    _set(VoiceStage.idle);
    if (reply?.sender == Sender.sinco && app.voiceSpeak && app.hasRoute(speakRoute)) await speak(reply!.text);
  }

  Future<void> speak(String text) async {
    text = spokenText(text);
    if (text.isEmpty) return;
    final turn = _begin(VoiceStage.preparing);
    final stop = _stop.future;
    // 用完整的字元切，表情符號才不會被切成一半
    final short = text.length > _speakLimit ? String.fromCharCodes(text.runes.take(_speakLimit)) : text;
    shortened = short.length < text.length;
    try {
      final sound = Sound.fromWav(await _api.speak(short, abort: stop));
      if (turn != _turn) return;
      _set(VoiceStage.speaking);
      await audio.play(sound, stop);
      if (turn == _turn) _set(VoiceStage.idle);
    } on ApiException catch (e) {
      if (turn == _turn) _set(VoiceStage.idle, e.message);
    }
  }
}
