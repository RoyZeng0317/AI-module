import 'dart:async';

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';

import 'frame_source.dart';
import 'live_client.dart';
import 'mic_orb.dart';
import 'overlay.dart';
import 'voice.dart';

const maxQuestionChars = 200;

/// 即時影像問答的完整畫面：看鏡頭、點物件、用說的或打字發問、朗讀答案。
class LiveQaScreen extends StatefulWidget {
  const LiveQaScreen({super.key, required this.server, this.cookie = '', @visibleForTesting this.client});

  /// 後端網址，可含子路徑。手機要連 https，相機與麥克風才能用。
  final Uri server;

  /// 登入憑證，例如 `sinco_user=…`。
  final String cookie;
  final LiveClient? client;

  @override
  State<LiveQaScreen> createState() => _LiveQaScreenState();
}

class _Turn {
  _Turn(this.question);

  final String question;
  Answer? answer;
}

class _LiveQaScreenState extends State<LiveQaScreen> with WidgetsBindingObserver {
  late final LiveClient _client = widget.client ?? LiveClient(widget.server, cookie: widget.cookie);
  final _recorder = VoiceRecorder();
  final _speaker = Speaker();
  final _input = TextEditingController();
  final _inputFocus = FocusNode();
  final _scroll = ScrollController();
  final _turns = <_Turn>[];
  late final StreamSubscription<Answer> _answers;

  List<CameraDescription> _cameras = const [];
  int _cameraIndex = 0;
  CameraController? _camera;
  FrameSource? _frames;
  String? _cameraError;
  int _cameraRun = 0;
  bool _suspended = false;

  bool _typing = false, _listening = false, _discardRecording = false, _transcribing = false, _readAloud = true;
  Detection? _target;
  int _targetMissing = 0;
  String? _noticeText;
  Timer? _noticeTimer;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _answers = _client.answers.listen(_onAnswer);
    _client.addListener(_onClient);
    _client.open();
    _openCamera();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _cameraRun++;
    _closeCamera();
    _noticeTimer?.cancel();
    _answers.cancel();
    _client.removeListener(_onClient);
    if (widget.client == null) _client.dispose();
    _speaker.stop();
    _recorder.dispose();
    _input.dispose();
    _inputFocus.dispose();
    _scroll.dispose();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    // 權限視窗只會觸發 inactive；真的離開畫面才放掉相機與連線
    if (state == AppLifecycleState.paused) {
      _suspended = true;
      _cameraRun++;
      _closeCamera();
      _client.pause();
      _speaker.stop();
      if (_listening) {
        _discardRecording = true; // 離開 App 了，不要把錄到一半的聲音送出去
        _recorder.stop();
      }
      setState(() {});
    } else if (state == AppLifecycleState.resumed && _suspended) {
      _suspended = false;
      _client.open();
      _openCamera();
    }
  }

  // --- 相機 ---

  Future<void> _openCamera() async {
    final run = ++_cameraRun;
    setState(() => _cameraError = null);
    CameraController? controller;
    try {
      if (_cameras.isEmpty) {
        _cameras = await availableCameras();
        final back = _cameras.indexWhere((c) => c.lensDirection == CameraLensDirection.back);
        _cameraIndex = back < 0 ? 0 : back;
      }
      if (_cameras.isEmpty) throw CameraException('noCamera', null);
      controller = CameraController(
        _cameras[_cameraIndex],
        ResolutionPreset.medium,
        enableAudio: false,
        imageFormatGroup: defaultTargetPlatform == TargetPlatform.iOS
            ? ImageFormatGroup.bgra8888
            : ImageFormatGroup.yuv420,
      );
      await controller.initialize();
      if (run != _cameraRun || !mounted) {
        await controller.dispose();
        return;
      }
      final frames = FrameSource(controller, wanted: () => _client.canSendFrame, onFrame: _client.sendFrame);
      await frames.start();
      if (run != _cameraRun || !mounted) {
        await frames.stop();
        await controller.dispose();
        return;
      }
      setState(() {
        _camera = controller;
        _frames = frames;
      });
    } catch (error) {
      unawaited(controller?.dispose().catchError((_) {}));
      if (run != _cameraRun || !mounted) return;
      final code = switch (error) {
        CameraException(:final code) || PlatformException(:final code) => code.toLowerCase(),
        _ => '',
      };
      setState(() {
        _cameraError = code.contains('denied') || code.contains('permission') || code.contains('notallowed')
            ? '沒有相機權限。請到手機設定開啟相機權限，再按重試。'
            : code == 'nocamera' || code.contains('notfound')
            ? '找不到相機。'
            : code == 'cameranotsupported'
            ? '瀏覽器要用 https 開啟這個網頁才能使用相機。'
            : '相機打不開，可能有其他 App 正在使用。${code.isEmpty ? '' : '（$code）'}';
      });
    }
  }

  Future<void> _closeCamera() async {
    final frames = _frames, camera = _camera;
    _frames = null;
    _camera = null;
    await frames?.stop();
    await camera?.dispose();
  }

  Future<void> _flipCamera() async {
    HapticFeedback.selectionClick();
    final next = _cameras.indexWhere((c) => c.lensDirection != _cameras[_cameraIndex].lensDirection);
    _cameraRun++;
    final closing = _closeCamera();
    setState(() {
      _cameraIndex = next < 0 ? (_cameraIndex + 1) % _cameras.length : next;
      _target = null;
    });
    await closing;
    if (mounted) await _openCamera();
  }

  // --- 問答 ---

  void _onClient() {
    if (!mounted) return;
    setState(() {
      final target = _target;
      if (target == null) return;
      final found = follow(target, _client.detections);
      // 偵測偶爾漏一兩格，連續不見才解除鎖定
      if (found != null) {
        _target = found;
        _targetMissing = 0;
      } else if (++_targetMissing > 5) {
        _target = null;
      }
    });
  }

  void _onAnswer(Answer answer) {
    if (!mounted) return;
    setState(() {
      if (_turns.isNotEmpty && _turns.last.answer == null) {
        _turns.last.answer = answer;
      } else {
        _turns.add(_Turn('')..answer = answer);
      }
    });
    _scrollToEnd();
    if (_readAloud && !answer.isError && !_listening) {
      _speaker.say(answer.text, answer.lang).then((spoken) {
        if (!spoken && mounted && _readAloud) {
          setState(() => _readAloud = false);
          _notice('手機裡沒有離線的${answer.lang == 'zh' ? '中文' : '英文'}語音，先只顯示文字。可以在系統的文字轉語音設定下載。');
        }
      });
    }
  }

  void _ask(String text) {
    text = text.trim();
    if (text.isEmpty) return;
    if (!_client.ask(text, target: _target?.box)) {
      _notice(_client.online ? '上一個問題還在回答，請稍等。' : '還在準備，請稍後再問一次。');
      return;
    }
    _speaker.stop();
    HapticFeedback.lightImpact();
    setState(() {
      _turns.add(_Turn(text));
      if (_turns.length > 50) _turns.removeAt(0);
      if (_input.text.trim() == text) _input.clear();
    });
    _scrollToEnd();
  }

  void _scrollToEnd() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scroll.hasClients) {
        _scroll.animateTo(
          _scroll.position.maxScrollExtent,
          duration: const Duration(milliseconds: 260),
          curve: Curves.easeOut,
        );
      }
    });
  }

  /// 顯示在面板裡，不用 SnackBar：它會蓋住麥克風和輸入框。
  void _notice(String text) {
    _noticeTimer?.cancel();
    _noticeTimer = Timer(const Duration(seconds: 6), () => setState(() => _noticeText = null));
    setState(() => _noticeText = text);
  }

  void _openKeyboard() {
    setState(() => _typing = true);
    WidgetsBinding.instance.addPostFrameCallback((_) => _inputFocus.requestFocus());
  }

  Future<void> _onOrb() async {
    if (_listening) {
      await _recorder.stop();
      return;
    }
    if (_speaker.speaking.value) {
      await _speaker.stop();
      return;
    }
    if (!_client.online) {
      _notice('還在準備，請稍後再問一次。');
      return;
    }
    if (!_client.speechReady) {
      _notice('語音辨識模型還沒訓練好，可以先用鍵盤上的麥克風說話。');
      _openKeyboard();
      return;
    }
    _discardRecording = false;
    setState(() => _listening = true);
    HapticFeedback.mediumImpact();
    var started = false;
    try {
      started = await _recorder.start(_onRecorded);
    } catch (_) {}
    if (!started && mounted) {
      setState(() => _listening = false);
      _notice('無法使用麥克風，請到手機設定開啟麥克風權限。');
    }
  }

  Future<void> _onRecorded(Uint8List? wav) async {
    if (!mounted) return;
    setState(() => _listening = false);
    if (_discardRecording) return;
    if (wav == null) {
      _notice('沒有聽到聲音，再按一次麥克風試試。');
      return;
    }
    setState(() => _transcribing = true);
    try {
      final text = await _client.transcribe(wav);
      if (!mounted) return;
      if (text.isEmpty) {
        _notice('聽不清楚，請再說一次。');
      } else {
        _ask(text.length > maxQuestionChars ? text.substring(0, maxQuestionChars) : text);
      }
    } catch (error) {
      if (mounted) _notice('$error');
    } finally {
      if (mounted) setState(() => _transcribing = false);
    }
  }

  // --- 畫面 ---

  List<String> get _suggestions {
    final target = _target;
    if (target != null) return ['${target.name}是什麼顏色？', '${target.name}在哪裡？', '有幾${target.unit}${target.name}？'];
    final names = {for (final d in _client.detections) d.label: d.name};
    final thing = names.entries.where((e) => e.key != 'person').firstOrNull;
    return [
      '這是什麼？',
      if (names.containsKey('person')) '有幾個人？',
      if (thing != null) '${thing.value}是什麼顏色？',
      if (thing != null) '${thing.value}在哪裡？',
      if (names.isEmpty) '左邊有什麼？',
    ];
  }

  @override
  Widget build(BuildContext context) {
    final keyboardUp = MediaQuery.viewInsetsOf(context).bottom > 0;
    return Scaffold(
      body: AnimatedContainer(
        duration: const Duration(milliseconds: 600),
        decoration: BoxDecoration(gradient: _background(Theme.of(context).colorScheme)),
        child: SafeArea(
          child: LayoutBuilder(
            builder: (context, constraints) {
              final wide = constraints.maxWidth > constraints.maxHeight * 1.1 && constraints.maxWidth > 560;
              final stage = Padding(padding: const EdgeInsets.fromLTRB(12, 0, 12, 8), child: _stage(context));
              if (wide) {
                return Row(
                  children: [
                    Expanded(
                      child: Column(
                        children: [
                          _topBar(context),
                          Expanded(child: stage),
                        ],
                      ),
                    ),
                    SizedBox(width: (constraints.maxWidth * 0.42).clamp(260, 420), child: _panel(context, fill: true)),
                  ],
                );
              }
              return Column(
                children: [
                  if (!keyboardUp) _topBar(context),
                  Expanded(child: stage),
                  ConstrainedBox(
                    constraints: BoxConstraints(maxHeight: constraints.maxHeight * (keyboardUp ? 0.62 : 0.5)),
                    child: _panel(context, fill: false),
                  ),
                ],
              );
            },
          ),
        ),
      ),
    );
  }

  LinearGradient _background(ColorScheme c) => LinearGradient(
    begin: Alignment.topLeft,
    end: Alignment.bottomRight,
    colors: [
      Color.alphaBlend((_listening ? c.error : c.primary).withValues(alpha: 0.24), c.surface),
      c.surface,
      Color.alphaBlend(c.tertiary.withValues(alpha: 0.18), c.surface),
    ],
  );

  Widget _topBar(BuildContext context) {
    final theme = Theme.of(context);
    final (color, text) = !_client.online
        ? (theme.colorScheme.error, '準備中')
        : _camera == null
        ? (theme.colorScheme.outline, '相機未開')
        : (const Color(0xFF3DDC84), '即時');
    return Padding(
      padding: const EdgeInsets.fromLTRB(8, 4, 8, 6),
      child: Row(
        children: [
          if (Navigator.of(context).canPop()) const BackButton() else const SizedBox(width: 8),
          Expanded(
            child: Text(
              '即時影像問答',
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.titleLarge?.copyWith(fontWeight: FontWeight.w700),
            ),
          ),
          Semantics(
            liveRegion: true,
            child: AnimatedContainer(
              duration: const Duration(milliseconds: 300),
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
              decoration: BoxDecoration(
                color: color.withValues(alpha: 0.16),
                borderRadius: BorderRadius.circular(20),
                border: Border.all(color: color.withValues(alpha: 0.6)),
              ),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Icon(Icons.circle, size: 9, color: color),
                  const SizedBox(width: 6),
                  Text(text, style: theme.textTheme.labelLarge),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _stage(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final camera = _camera;
    final glow = _listening ? colors.error : (_client.waitingForAnswer ? colors.tertiary : colors.primary);
    Widget frame(Widget child) => AnimatedContainer(
      duration: const Duration(milliseconds: 350),
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(26),
        border: Border.all(color: glow, width: 2.5),
        boxShadow: [BoxShadow(color: glow.withValues(alpha: 0.45), blurRadius: 26)],
        color: Colors.black,
      ),
      child: ClipRRect(borderRadius: BorderRadius.circular(23), child: child),
    );
    if (camera == null) {
      return frame(
        Center(
          child: Padding(
            padding: const EdgeInsets.all(24),
            child: _cameraError == null
                ? const CircularProgressIndicator()
                : Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      const Icon(Icons.videocam_off_rounded, size: 44, color: Colors.white70),
                      const SizedBox(height: 12),
                      Text(
                        _cameraError!,
                        textAlign: TextAlign.center,
                        style: const TextStyle(color: Colors.white, fontSize: 16),
                      ),
                      const SizedBox(height: 16),
                      FilledButton.icon(
                        onPressed: _openCamera,
                        icon: const Icon(Icons.refresh_rounded),
                        label: const Text('重試'),
                      ),
                    ],
                  ),
          ),
        ),
      );
    }
    // 整個鏡頭畫面都顯示、不裁切：伺服器看到的跟螢幕上的一樣，數量與左右才對得上
    return Center(
      child: frame(
        CameraPreview(
          camera,
          child: Stack(
            fit: StackFit.expand,
            children: [
              TargetLayer(
                detections: _client.detections,
                selected: _target,
                onTap: (d) {
                  HapticFeedback.selectionClick();
                  setState(() => _target = d);
                },
              ),
              if (_cameras.length > 1)
                Positioned(
                  right: 10,
                  bottom: 10,
                  child: IconButton.filledTonal(
                    tooltip: '切換前後鏡頭',
                    iconSize: 26,
                    constraints: const BoxConstraints(minWidth: 52, minHeight: 52),
                    onPressed: _flipCamera,
                    icon: const Icon(Icons.cameraswitch_rounded),
                  ),
                ),
              if (_client.sceneError != null)
                Positioned(
                  left: 10,
                  right: 72,
                  bottom: 14,
                  child: DecoratedBox(
                    decoration: BoxDecoration(color: Colors.black87, borderRadius: BorderRadius.circular(14)),
                    child: Padding(
                      padding: const EdgeInsets.all(10),
                      child: Text(_client.sceneError!, style: const TextStyle(color: Colors.white)),
                    ),
                  ),
                ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _panel(BuildContext context, {required bool fill}) {
    final colors = Theme.of(context).colorScheme;
    final transcript = _transcript(context, shrink: !fill);
    return Container(
      margin: const EdgeInsets.fromLTRB(8, 0, 8, 8),
      padding: const EdgeInsets.fromLTRB(12, 12, 12, 8),
      decoration: BoxDecoration(
        color: colors.surfaceContainerHigh.withValues(alpha: 0.92),
        borderRadius: BorderRadius.circular(28),
        border: Border.all(color: colors.outlineVariant),
      ),
      child: Column(
        mainAxisSize: fill ? MainAxisSize.max : MainAxisSize.min,
        children: [
          if (fill) Expanded(child: transcript) else Flexible(child: transcript),
          AnimatedSize(
            duration: const Duration(milliseconds: 200),
            child: _noticeText == null
                ? const SizedBox(width: double.infinity)
                : Semantics(
                    liveRegion: true,
                    child: Container(
                      width: double.infinity,
                      margin: const EdgeInsets.only(top: 8),
                      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
                      decoration: BoxDecoration(
                        color: colors.tertiaryContainer,
                        borderRadius: BorderRadius.circular(16),
                      ),
                      child: Text(_noticeText!, style: TextStyle(color: colors.onTertiaryContainer)),
                    ),
                  ),
          ),
          const SizedBox(height: 8),
          _chips(),
          const SizedBox(height: 4),
          AnimatedSwitcher(duration: const Duration(milliseconds: 220), child: _typing ? _textRow() : _voiceRow()),
        ],
      ),
    );
  }

  Widget _transcript(BuildContext context, {required bool shrink}) {
    final theme = Theme.of(context);
    if (_turns.isEmpty) {
      return SingleChildScrollView(
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 6),
          child: Text('把鏡頭對準東西，點畫面上的框，或直接問我。', textAlign: TextAlign.center, style: theme.textTheme.titleMedium),
        ),
      );
    }
    return ListView.builder(
      controller: _scroll,
      shrinkWrap: shrink,
      padding: EdgeInsets.zero,
      itemCount: _turns.length,
      itemBuilder: (context, i) => _TurnView(key: ObjectKey(_turns[i]), turn: _turns[i]),
    );
  }

  Widget _chips() {
    return SizedBox(
      height: 48,
      child: ListView.separated(
        scrollDirection: Axis.horizontal,
        itemCount: _suggestions.length,
        separatorBuilder: (_, _) => const SizedBox(width: 8),
        itemBuilder: (context, i) {
          final text = _suggestions[i];
          return FilledButton.tonalIcon(
            key: ValueKey(text),
            onPressed: () => _ask(text),
            icon: _target == null ? null : Icon(Icons.center_focus_strong_rounded, color: targetColor(_target!.label)),
            label: Text(text),
          );
        },
      ),
    );
  }

  Widget _voiceRow() {
    return ValueListenableBuilder<bool>(
      key: const ValueKey('voice'),
      valueListenable: _speaker.speaking,
      builder: (context, speaking, _) {
        final busy = _transcribing || _client.waitingForAnswer;
        final state = _listening
            ? OrbState.listening
            : busy
            ? OrbState.thinking
            : speaking
            ? OrbState.speaking
            : OrbState.idle;
        return Row(
          mainAxisAlignment: MainAxisAlignment.spaceEvenly,
          children: [
            _sideButton(Icons.keyboard_rounded, '打字發問', _openKeyboard),
            MicOrb(state: state, level: _recorder.level, onPressed: state == OrbState.thinking ? null : _onOrb),
            _sideButton(
              _readAloud ? Icons.volume_up_rounded : Icons.volume_off_rounded,
              _readAloud ? '關閉朗讀' : '開啟朗讀',
              () {
                if (_readAloud) _speaker.stop();
                setState(() => _readAloud = !_readAloud);
              },
            ),
          ],
        );
      },
    );
  }

  Widget _sideButton(IconData icon, String tooltip, VoidCallback onPressed) => IconButton.filledTonal(
    tooltip: tooltip,
    iconSize: 28,
    constraints: const BoxConstraints(minWidth: 60, minHeight: 60),
    onPressed: onPressed,
    icon: AnimatedSwitcher(
      duration: const Duration(milliseconds: 180),
      child: Icon(icon, key: ValueKey(icon)),
    ),
  );

  Widget _textRow() {
    return Padding(
      key: const ValueKey('text'),
      padding: const EdgeInsets.symmetric(vertical: 8),
      child: Row(
        children: [
          IconButton(
            tooltip: '改用說的',
            constraints: const BoxConstraints(minWidth: 48, minHeight: 48),
            onPressed: () {
              _inputFocus.unfocus();
              setState(() => _typing = false);
            },
            icon: const Icon(Icons.mic_rounded),
          ),
          Expanded(
            child: TextField(
              controller: _input,
              focusNode: _inputFocus,
              maxLength: maxQuestionChars,
              textInputAction: TextInputAction.send,
              onSubmitted: (text) {
                _ask(text);
                _inputFocus.requestFocus();
              },
              decoration: InputDecoration(
                hintText: '問問畫面裡的東西',
                counterText: '',
                filled: true,
                border: OutlineInputBorder(borderRadius: BorderRadius.circular(24), borderSide: BorderSide.none),
                contentPadding: const EdgeInsets.symmetric(horizontal: 18, vertical: 12),
              ),
            ),
          ),
          const SizedBox(width: 6),
          IconButton.filled(
            tooltip: '送出',
            constraints: const BoxConstraints(minWidth: 48, minHeight: 48),
            onPressed: () => _ask(_input.text),
            icon: const Icon(Icons.arrow_upward_rounded),
          ),
        ],
      ),
    );
  }
}

/// 一問一答；答案出現時滑入。
class _TurnView extends StatelessWidget {
  const _TurnView({super.key, required this.turn});

  final _Turn turn;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final answer = turn.answer;
    return Padding(
      padding: const EdgeInsets.only(bottom: 10),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          if (turn.question.isNotEmpty)
            Align(
              alignment: Alignment.centerRight,
              child: Container(
                margin: const EdgeInsets.only(left: 48, bottom: 6),
                padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
                decoration: BoxDecoration(color: colors.primaryContainer, borderRadius: BorderRadius.circular(18)),
                child: Text(turn.question, style: TextStyle(color: colors.onPrimaryContainer, fontSize: 15)),
              ),
            ),
          AnimatedSwitcher(
            duration: const Duration(milliseconds: 320),
            transitionBuilder: (child, a) => FadeTransition(
              opacity: a,
              child: SlideTransition(
                position: Tween(begin: const Offset(-0.06, 0.2), end: Offset.zero).animate(a),
                child: child,
              ),
            ),
            child: answer == null
                ? const Align(
                    key: ValueKey('wait'),
                    alignment: Alignment.centerLeft,
                    child: Padding(
                      padding: EdgeInsets.all(8),
                      child: SizedBox(width: 72, child: LinearProgressIndicator(minHeight: 5)),
                    ),
                  )
                : Align(
                    key: const ValueKey('answer'),
                    alignment: Alignment.centerLeft,
                    child: Semantics(
                      liveRegion: true,
                      child: Text(
                        answer.text,
                        style: theme.textTheme.titleMedium?.copyWith(
                          fontSize: 18,
                          height: 1.4,
                          color: answer.isError ? colors.error : colors.onSurface,
                        ),
                      ),
                    ),
                  ),
          ),
        ],
      ),
    );
  }
}
