import 'dart:async';
import 'dart:math';
import 'dart:typed_data';

import 'package:flutter/foundation.dart';
import 'package:flutter_tts/flutter_tts.dart';
import 'package:record/record.dart';

const sampleRate = 16000;

/// 16-bit 單聲道 PCM 加上 WAV 檔頭。
Uint8List wavFromPcm(Uint8List pcm) {
  final header = ByteData(44);
  void tag(int at, String text) {
    for (var i = 0; i < 4; i++) {
      header.setUint8(at + i, text.codeUnitAt(i));
    }
  }

  tag(0, 'RIFF');
  header.setUint32(4, 36 + pcm.length, Endian.little);
  tag(8, 'WAVE');
  tag(12, 'fmt ');
  header.setUint32(16, 16, Endian.little);
  header.setUint16(20, 1, Endian.little);
  header.setUint16(22, 1, Endian.little);
  header.setUint32(24, sampleRate, Endian.little);
  header.setUint32(28, sampleRate * 2, Endian.little);
  header.setUint16(32, 2, Endian.little);
  header.setUint16(34, 16, Endian.little);
  tag(36, 'data');
  header.setUint32(40, pcm.length, Endian.little);
  return (BytesBuilder()
        ..add(header.buffer.asUint8List())
        ..add(pcm))
      .toBytes();
}

/// 0..1 的音量（均方根）。
double loudness(Uint8List pcm) {
  final data = ByteData.sublistView(pcm);
  final count = pcm.length ~/ 2;
  if (count == 0) return 0;
  var sum = 0.0;
  for (var i = 0; i < count; i++) {
    final v = data.getInt16(i * 2, Endian.little) / 32768;
    sum += v * v;
  }
  return sqrt(sum / count);
}

/// 說完話停頓一下就算問完，不用再按一次。
class EndOfSpeech {
  static const speaking = 0.02, silenceSeconds = 1.3, maxSeconds = 12.0, noSpeechSeconds = 6.0;

  double _elapsed = 0, _quiet = 0;
  bool heard = false;

  /// 加入一段錄音，回傳 true 代表該停止了。
  bool add(double level, double seconds) {
    _elapsed += seconds;
    if (level > speaking) {
      heard = true;
      _quiet = 0;
    } else {
      _quiet += seconds;
    }
    return _elapsed >= maxSeconds || (heard ? _quiet >= silenceSeconds : _elapsed >= noSpeechSeconds);
  }
}

/// 錄音只留在記憶體，不寫成檔案。
class VoiceRecorder {
  final _recorder = AudioRecorder();
  final level = ValueNotifier<double>(0);
  StreamSubscription<Uint8List>? _subscription;

  /// 開始錄音；沒有麥克風權限時回傳 false。[onDone] 給 null 代表沒聽到聲音。
  Future<bool> start(void Function(Uint8List? wav) onDone) async {
    if (!await _recorder.hasPermission()) return false;
    final stream = await _recorder.startStream(
      const RecordConfig(encoder: AudioEncoder.pcm16bits, sampleRate: sampleRate, numChannels: 1),
    );
    final pcm = BytesBuilder();
    final end = EndOfSpeech();
    var finished = false;
    void finish() {
      if (finished) return;
      finished = true;
      level.value = 0;
      onDone(end.heard ? wavFromPcm(pcm.toBytes()) : null);
    }

    _subscription = stream.listen(
      (chunk) {
        if (finished) return;
        pcm.add(chunk);
        final loud = loudness(chunk);
        level.value = (loud * 6).clamp(0.0, 1.0);
        if (end.add(loud, chunk.length / 2 / sampleRate)) {
          finish();
          stop();
        }
      },
      onDone: finish,
      onError: (_) => finish(),
    );
    return true;
  }

  Future<void> stop() async {
    try {
      await _recorder.stop();
    } catch (_) {}
  }

  Future<void> dispose() async {
    await _subscription?.cancel();
    await _recorder.dispose();
    level.dispose();
  }
}

/// 用手機內建、不需要網路的聲音朗讀。
class Speaker {
  final _tts = FlutterTts();
  final speaking = ValueNotifier<bool>(false);
  List<Map<String, String>>? _voices;

  Speaker() {
    _tts.setStartHandler(() => speaking.value = true);
    _tts.setCompletionHandler(() => speaking.value = false);
    _tts.setCancelHandler(() => speaking.value = false);
    _tts.setErrorHandler((_) => speaking.value = false);
  }

  /// 回傳 false 代表手機上沒有這個語言的離線聲音。
  Future<bool> say(String text, String lang) async {
    try {
      _voices ??= [
        for (final v in (await _tts.getVoices as List? ?? const []))
          {for (final e in (v as Map).entries) '${e.key}': '${e.value}'},
      ];
      final voice = pickOfflineVoice(_voices!, lang);
      if (voice == null) {
        _voices = null; // 瀏覽器的清單比較晚才載入，下次再查一次
        return false;
      }
      await _tts.stop();
      await _tts.setVoice(voice);
      await _tts.speak(text);
      return true;
    } catch (error) {
      debugPrint('朗讀失敗：$error');
      return false;
    }
  }

  Future<void> stop() async {
    speaking.value = false;
    try {
      await _tts.stop();
    } catch (_) {}
  }
}

/// 台灣中文優先；需要連網的聲音（Google／Microsoft 雲端）一律跳過。
Map<String, String>? pickOfflineVoice(List<Map<String, String>> voices, String lang) {
  final offline = voices.where((v) {
    final name = v['name'] ?? '';
    final locale = (v['locale'] ?? '').toLowerCase();
    return locale.startsWith(lang) &&
        v['network_required'] != '1' &&
        !name.startsWith('Google ') &&
        !name.contains('Online') &&
        !name.endsWith('-network');
  }).toList();
  if (offline.isEmpty) return null;
  int rank(Map<String, String> v) {
    final locale = v['locale']!.toLowerCase().replaceAll('_', '-');
    final wanted = lang == 'zh' ? const ['zh-tw', 'cmn-hant-tw', 'zh-hant-tw', 'zh-cn'] : const ['en-us', 'en-gb'];
    final i = wanted.indexOf(locale);
    return i < 0 ? wanted.length : i;
  }

  offline.sort((a, b) => rank(a).compareTo(rank(b)));
  return {'name': offline.first['name']!, 'locale': offline.first['locale']!};
}
