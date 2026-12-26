import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:audioplayers/audioplayers.dart';
import 'package:record/record.dart';

import 'api.dart';

/// 16-bit PCM 的聲音。
class Sound {
  const Sound(this.samples, this.rate, {this.channels = 1});
  final Int16List samples;
  final int rate;
  final int channels;

  Duration get length => Duration(microseconds: samples.length * 1000000 ~/ channels ~/ rate);

  double get peak => samples.fold(0, (a, s) => math.max(a, s.abs())) / 32768;

  /// 從 [from] 開始的一小段有多大聲，換算成適合畫動畫的 0 到 1。
  double loudness(Duration from) {
    final start = from.inMicroseconds * rate ~/ 1000000 * channels;
    if (start >= samples.length) return 0;
    return loudnessOf(Int16List.sublistView(samples, start, math.min(samples.length, start + rate * channels ~/ 25)));
  }

  static double loudnessOf(Int16List part) {
    if (part.isEmpty) return 0;
    final sum = part.fold<double>(0, (a, s) => a + s * s);
    return math.min(1, math.sqrt(sum / part.length) / 32768 * 6);
  }

  Uint8List toWav() {
    final bytes = ByteData(44 + samples.length * 2);
    void text(int at, String s) {
      for (final (i, c) in s.codeUnits.indexed) {
        bytes.setUint8(at + i, c);
      }
    }

    text(0, 'RIFF');
    bytes.setUint32(4, bytes.lengthInBytes - 8, Endian.little);
    text(8, 'WAVEfmt ');
    bytes.setUint32(16, 16, Endian.little);
    bytes.setUint16(20, 1, Endian.little);
    bytes.setUint16(22, channels, Endian.little);
    bytes.setUint32(24, rate, Endian.little);
    bytes.setUint32(28, rate * channels * 2, Endian.little);
    bytes.setUint16(32, channels * 2, Endian.little);
    bytes.setUint16(34, 16, Endian.little);
    text(36, 'data');
    bytes.setUint32(40, samples.length * 2, Endian.little);
    bytes.buffer.asInt16List(44).setAll(0, samples);
    return bytes.buffer.asUint8List();
  }

  factory Sound.fromWav(Uint8List wav) {
    const bad = ApiException('伺服器傳來的聲音檔看不懂');
    final data = ByteData.sublistView(wav);
    String text(int at) => String.fromCharCodes(wav, at, at + 4);
    if (wav.length < 12 || text(0) != 'RIFF' || text(8) != 'WAVE') throw bad;
    var rate = 0, channels = 0;
    for (var at = 12; at + 8 <= wav.length;) {
      final body = at + 8, size = data.getUint32(at + 4, Endian.little);
      final length = math.min(size, wav.length - body);
      switch (text(at)) {
        case 'fmt ':
          if (length < 16 || data.getUint16(body, Endian.little) != 1 || data.getUint16(body + 14, Endian.little) != 16) throw bad;
          channels = data.getUint16(body + 2, Endian.little);
          rate = data.getUint32(body + 4, Endian.little);
        case 'data':
          if (channels < 1 || channels > 2 || rate < 4000 || rate > 192000) throw bad;
          return Sound(_pcm(wav, body, length ~/ 2 ~/ channels * channels), rate, channels: channels);
      }
      at = body + size + size % 2;
    }
    throw bad;
  }

  /// 手機都是 little-endian，直接複製就好；一分多鐘的聲音逐一轉換會讓畫面卡住。
  static Int16List _pcm(Uint8List bytes, int at, int count) => bytes.sublist(at, at + count * 2).buffer.asInt16List();
}

/// 麥克風與喇叭。失敗一律丟出 [ApiException]。
abstract class AudioDevice {
  /// 現在的音量，0 到 1：錄音時是麥克風，播放時是喇叭。
  double get level;

  /// 錄音被來電、鬧鐘或拔掉耳機中斷時呼叫。
  void Function()? onInterrupted;

  /// 完成時已經開始收音。
  Future<void> start();

  /// 停止錄音，回傳錄到的聲音。
  Future<Sound> stop();

  /// 播完才完成；[stop] 完成時立刻安靜。
  Future<void> play(Sound sound, Future<void> stop);

  void dispose();
}

class PhoneAudio implements AudioDevice {
  static const _rate = 16000; // 語音辨識模型用的取樣率

  final _recorder = AudioRecorder();
  AudioPlayer? _player;
  final _bytes = BytesBuilder();
  Future<void>? _ended;
  double _mic = 0;
  (Sound, Stopwatch)? _playing;
  StreamSubscription<RecordState>? _state;

  @override
  void Function()? onInterrupted;

  @override
  double get level => switch (_playing) { (final sound, final clock) => sound.loudness(clock.elapsed), _ => _mic };

  @override
  Future<void> start() async {
    try {
      if (!await _recorder.hasPermission()) throw const ApiException('沒有麥克風權限，請到手機的系統設定，允許 Sinco 使用麥克風');
      _state ??= _recorder.onStateChanged().listen((s) {
        if (s != RecordState.record) onInterrupted?.call();
      }, onError: (_) {});
      _bytes.clear();
      final stream = await _recorder.startStream(const RecordConfig(encoder: AudioEncoder.pcm16bits, sampleRate: _rate, numChannels: 1));
      final ended = Completer<void>();
      _ended = ended.future;
      stream.listen((chunk) {
        _bytes.add(chunk);
        _mic = Sound.loudnessOf(Sound._pcm(chunk, 0, chunk.length ~/ 2));
      }, onError: (_) {}, onDone: ended.complete);
    } on ApiException {
      rethrow;
    } catch (_) {
      throw const ApiException('麥克風打不開，可能正被別的 App 使用');
    }
  }

  @override
  Future<Sound> stop() async {
    try {
      await _recorder.stop();
      await _ended?.timeout(const Duration(milliseconds: 500), onTimeout: () {}); // 等最後一小段送達
    } catch (_) {
      throw const ApiException('錄音中斷了，請再說一次');
    } finally {
      _ended = null;
      _mic = 0;
    }
    final bytes = _bytes.takeBytes();
    return Sound(Sound._pcm(bytes, 0, bytes.length ~/ 2), _rate);
  }

  @override
  Future<void> play(Sound sound, Future<void> stop) async {
    if (sound.samples.isEmpty) return;
    try {
      final player = _player ??= AudioPlayer();
      // 唸完就把喇叭還給原本在放的音樂
      await player.setAudioContext(AudioContext(
        android: const AudioContextAndroid(contentType: AndroidContentType.speech, audioFocus: AndroidAudioFocus.gainTransient),
      ));
      final done = player.onPlayerComplete.first.then((_) {}, onError: (_) {});
      await player.play(BytesSource(sound.toWav(), mimeType: 'audio/wav'));
      _playing = (sound, Stopwatch()..start());
      // 藍牙耳機中途斷線之類的情況收不到「播完」，時間到就當作播完
      await Future.any([done, stop, Future<void>.delayed(sound.length + const Duration(seconds: 3))]);
      await player.stop();
    } catch (_) {
      throw const ApiException('聲音播不出來，請再試一次');
    } finally {
      _playing = null;
    }
  }

  @override
  void dispose() {
    _state?.cancel().ignore();
    _recorder.dispose().ignore();
    _player?.dispose().ignore();
  }
}
