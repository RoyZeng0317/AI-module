import 'dart:async';

import 'package:material_ui/material_ui.dart';
import 'package:wakelock_plus/wakelock_plus.dart';

import '../core/app_state.dart';
import '../core/audio.dart';
import '../core/chat_controller.dart';
import '../core/theme.dart';
import '../core/voice_controller.dart';
import '../widgets/buttons.dart';
import '../widgets/common.dart';
import '../widgets/linked_text.dart';
import '../widgets/orb.dart';

/// 語音對話。關閉時回傳 1，代表要切到「對話」分頁看全文。
class VoicePage extends StatefulWidget {
  const VoicePage({super.key, required this.chat, this.audio});
  final ChatController chat;
  final AudioDevice? audio;

  @override
  State<VoicePage> createState() => _VoicePageState();
}

class _VoicePageState extends State<VoicePage> with WidgetsBindingObserver {
  late final AppState _app = AppScope.read(context);
  late final AudioDevice _audio = widget.audio ?? PhoneAudio();
  late final _voice = VoiceController(_app, widget.chat, _audio, onHeard: _heard);
  late final _draft = TextEditingController(text: widget.chat.voiceDraft);
  final _focus = FocusNode();
  Timer? _clock, _settle;
  String _heardText = '';

  /// 聽到的字還沒被改過：再說一次就是要重來，不是接下去。
  bool get _untouched => _heardText.isNotEmpty && _draft.text == _heardText;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _voice.addListener(_onVoice);
  }

  void _onVoice() {
    // 按鈕剛換成別的意思，連點的第二下不算
    _settle?.cancel();
    _settle = Timer(const Duration(milliseconds: 400), () {});
    // 說話和聽回答時不會碰螢幕，別讓它自動鎖住
    WakelockPlus.toggle(enable: _voice.stage != VoiceStage.idle).ignore();
    _clock?.cancel();
    if (_voice.stage == VoiceStage.recording) {
      _clock = Timer.periodic(const Duration(milliseconds: 250), (_) => setState(() {}));
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.paused || state == AppLifecycleState.hidden) _voice.background();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _clock?.cancel();
    _voice.dispose();
    _settle?.cancel();
    WakelockPlus.disable().ignore();
    widget.chat.voiceDraft = _draft.text;
    _audio.dispose();
    _draft.dispose();
    _focus.dispose();
    super.dispose();
  }

  void _heard(String text) {
    // 自己打的或改過的字不蓋掉，接在後面
    final before = _untouched ? '' : _draft.text.trimRight();
    _heardText = before.isEmpty ? text : '';
    final all = before.isEmpty ? text : '$before\n$text';
    _draft.value = TextEditingValue(text: all, selection: TextSelection.collapsed(offset: all.length));
    final state = WidgetsBinding.instance.lifecycleState;
    final away = state == AppLifecycleState.paused || state == AppLifecycleState.hidden;
    if (_app.voiceAutoSend && !away) _send();
  }

  /// 正在聽的時候先不送，不然剛說的話會不見。
  bool get _listening => _voice.stage == VoiceStage.starting || _voice.stage == VoiceStage.recording || _voice.stage == VoiceStage.transcribing;

  void _talk() {
    if (_settle?.isActive ?? false) return;
    if (_voice.stage == VoiceStage.idle && widget.chat.thinking) {
      widget.chat.stop();
    } else {
      _voice.toggle();
    }
  }

  void _send() {
    final text = _draft.text;
    if (text.trim().isEmpty || widget.chat.thinking || _listening) return;
    _draft.clear();
    _focus.unfocus();
    _voice.send(text);
  }

  @override
  Widget build(BuildContext context) => Scaffold(
        body: SafeArea(
          child: ListenableBuilder(
            listenable: Listenable.merge([_voice, widget.chat, _draft]),
            builder: (context, _) => LayoutBuilder(builder: (context, box) => _body(context, box.maxHeight < 260)),
          ),
        ),
      );

  /// [tight]：手機橫放又開著鍵盤，只留下輸入框和中間能捲動的部分。
  Widget _body(BuildContext context, bool tight) {
    final app = AppScope.of(context);
    final text = Theme.of(context).textTheme;
    final chat = widget.chat;
    // 在「對話」分頁問的還沒答完，也算正在想
    final stage = chat.thinking && _voice.stage == VoiceStage.idle ? VoiceStage.thinking : _voice.stage;
    final ready = app.hasRoute(VoiceController.listenRoute);
    final last = chat.messages.isEmpty || chat.messages.last.sender == Sender.user ? null : chat.messages.last;
    final asked = chat.messages.where((m) => m.sender == Sender.user).lastOrNull;
    final canAnswer = stage == VoiceStage.idle || stage == VoiceStage.preparing || stage == VoiceStage.speaking;
    final error = ready ? _voice.error : '目前連不上語音功能，還是可以打字問。';
    final (label, icon) = switch (stage) {
      VoiceStage.recording => ('說完了', Icons.check_rounded),
      VoiceStage.idle => (_untouched ? '重說一次' : '開始說話', Icons.mic_rounded),
      VoiceStage.preparing || VoiceStage.speaking => ('打斷，換我說', Icons.mic_rounded),
      _ => ('取消', Icons.close_rounded),
    };

    return Column(children: [
      if (!tight)
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 10, 16, 0),
          child: Row(children: [
            RoundButton(icon: Icons.arrow_back_rounded, label: '返回', onTap: () => Navigator.maybePop(context)),
            const SizedBox(width: 14),
            Expanded(child: Text('語音對話', maxLines: 1, overflow: TextOverflow.ellipsis, style: text.titleLarge)),
          ]),
        ),
      Expanded(
        child: LayoutBuilder(
          builder: (context, box) => SingleChildScrollView(
            padding: const EdgeInsets.symmetric(horizontal: 20),
            child: ConstrainedBox(
              constraints: BoxConstraints(minHeight: box.maxHeight, minWidth: double.infinity),
              child: Column(mainAxisAlignment: MainAxisAlignment.center, children: [
                SincoOrb(
                  size: (box.maxHeight - (last != null && canAnswer ? 400 : 200)).clamp(110, 300).toDouble(),
                  level: () => _audio.level,
                  mood: switch (stage) {
                    _ when app.link == LinkState.offline => OrbMood.asleep,
                    VoiceStage.recording => OrbMood.listening,
                    VoiceStage.speaking => OrbMood.speaking,
                    VoiceStage.idle => OrbMood.idle,
                    _ => OrbMood.thinking,
                  },
                ),
                const SizedBox(height: 8),
                Semantics(
                  liveRegion: stage != VoiceStage.recording, // 錄音秒數不用一直唸
                  child: Text(_status(stage, ready), textAlign: TextAlign.center, style: text.titleLarge),
                ),
                if (error.isNotEmpty)
                  Padding(
                    padding: const EdgeInsets.only(top: 8),
                    child: Semantics(
                      liveRegion: true,
                      child: Text(error, textAlign: TextAlign.center, style: const TextStyle(color: Hue.danger, height: 1.5)),
                    ),
                  ),
                if (last != null && canAnswer) ...[const SizedBox(height: 14), _answer(last, asked, text)],
                const SizedBox(height: 18),
                GelButton(
                  text: label,
                  icon: icon,
                  onTap: !ready && stage == VoiceStage.idle ? null : _talk,
                ),
                const SizedBox(height: 14),
                Wrap(spacing: 10, runSpacing: 10, alignment: WrapAlignment.center, children: [
                  Pill(
                    text: '唸出回答',
                    icon: app.voiceSpeak ? Icons.volume_up_rounded : Icons.volume_off_rounded,
                    selected: app.voiceSpeak,
                    onTap: () {
                      app.setVoiceSpeak(!app.voiceSpeak);
                      if (!app.voiceSpeak && (stage == VoiceStage.preparing || stage == VoiceStage.speaking)) _voice.leave();
                    },
                  ),
                  Pill(
                    text: '聽完直接送出',
                    icon: Icons.bolt_rounded,
                    selected: app.voiceAutoSend,
                    onTap: () => app.setVoiceAutoSend(!app.voiceAutoSend),
                  ),
                ]),
                const SizedBox(height: 14),
              ]),
            ),
          ),
        ),
      ),
      Container(
        margin: const EdgeInsets.fromLTRB(16, 4, 16, 12),
        padding: const EdgeInsets.all(8),
        decoration: BoxDecoration(
          color: Hue.surface,
          borderRadius: BorderRadius.circular(26),
          border: Border.all(color: Hue.line),
        ),
        child: Row(crossAxisAlignment: CrossAxisAlignment.end, children: [
          Expanded(
            child: TextField(
              controller: _draft,
              focusNode: _focus,
              minLines: 1,
              maxLines: tight ? 1 : 3,
              style: text.bodyLarge,
              decoration: const InputDecoration(
                hintText: '你說的話會出現在這裡',
                hintStyle: TextStyle(color: Hue.dim),
                hintMaxLines: 1,
                border: InputBorder.none,
                isDense: true,
                contentPadding: EdgeInsets.symmetric(horizontal: 12, vertical: 13),
              ),
            ),
          ),
          RoundButton(
            icon: Icons.arrow_upward_rounded,
            label: '送出',
            filled: true,
            onTap: chat.thinking || _listening || _draft.text.trim().isEmpty ? null : _send,
          ),
        ]),
      ),
    ]);
  }

  String _status(VoiceStage stage, bool ready) {
    final seconds = DateTime.now().difference(_voice.since).inSeconds;
    return switch (stage) {
      VoiceStage.starting => '正在打開麥克風…',
      VoiceStage.recording => '我在聽　${seconds ~/ 60}:${'${seconds % 60}'.padLeft(2, '0')}',
      VoiceStage.transcribing => '正在聽懂你說的話…',
      VoiceStage.thinking => '想一想…',
      VoiceStage.preparing => '準備開口…',
      VoiceStage.speaking => _voice.shortened ? '正在說（太長了，只唸前面一段）' : '正在說',
      _ when _voice.error.isEmpty && _untouched => '這樣對嗎？可以改完再送出',
      _ when _draft.text.trim().isNotEmpty => '寫好就送出',
      _ => ready ? '想聊什麼？' : '現在還不能用說的',
    };
  }

  Widget _answer(ChatMessage last, ChatMessage? asked, TextTheme text) => Panel(
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          if (asked != null && last.sender != Sender.notice)
            Text('你：${asked.text}', maxLines: 2, overflow: TextOverflow.ellipsis, style: text.bodySmall),
          const SizedBox(height: 6),
          ConstrainedBox(
            constraints: const BoxConstraints(maxHeight: 170),
            child: SingleChildScrollView(child: LinkedText(last.text, style: text.bodyLarge, selectable: true)),
          ),
          const SizedBox(height: 10),
          Wrap(spacing: 8, runSpacing: 8, children: [
            if (last.retry != null)
              Pill(text: '再試一次', icon: Icons.refresh_rounded, onTap: () => _voice.retry(last))
            else if (last.sender == Sender.sinco && _app.hasRoute(VoiceController.speakRoute))
              Pill(text: '再唸一次', icon: Icons.replay_rounded, onTap: () => _voice.speak(last.text)),
            Pill(text: '看全文', icon: Icons.forum_rounded, onTap: () => Navigator.pop(context, 1)),
          ]),
        ]),
      );
}
