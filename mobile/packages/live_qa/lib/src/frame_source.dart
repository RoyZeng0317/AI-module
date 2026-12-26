import 'dart:async';

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import 'blob_stub.dart' if (dart.library.js_interop) 'blob_web.dart';
import 'frame_encoder.dart';

/// 從相機取出 JPEG。手機用影像串流（不會有快門聲），瀏覽器用擷圖。
class FrameSource {
  FrameSource(this.controller, {required this.wanted, required this.onFrame});

  static const _interval = Duration(milliseconds: 150);

  final CameraController controller;

  /// 目前要不要下一格；不要時不做任何轉檔，省電。
  final bool Function() wanted;
  final void Function(Uint8List jpeg) onFrame;

  Timer? _timer;
  bool _busy = false, _stopped = false;
  DateTime _last = DateTime(0);

  Future<void> start() async {
    if (kIsWeb) {
      _timer = Timer.periodic(_interval, (_) => _guard(_snapshot));
    } else {
      await controller.startImageStream((image) {
        if (DateTime.now().difference(_last) < _interval) return;
        // 平面資料在 callback 結束後可能被重複使用，_raw() 要在這裡同步複製
        if (_busy || _stopped || !wanted()) return;
        final raw = _raw(image);
        _guard(() async => compute(encodeFrame, raw));
      });
    }
  }

  Future<void> _guard(Future<Uint8List> Function() produce) async {
    if (_busy || _stopped || !wanted()) return;
    _busy = true;
    _last = DateTime.now();
    try {
      final jpeg = await produce();
      if (!_stopped) onFrame(jpeg);
    } catch (error) {
      debugPrint('略過一格畫面：$error');
    } finally {
      _busy = false;
    }
  }

  Future<Uint8List> _snapshot() async {
    final picture = await controller.takePicture();
    try {
      return await picture.readAsBytes();
    } finally {
      releasePicture(picture.path);
    }
  }

  RawFrame _raw(CameraImage image) {
    final camera = controller.description;
    final front = camera.lensDirection == CameraLensDirection.front;
    final android = defaultTargetPlatform == TargetPlatform.android;
    const degrees = {
      DeviceOrientation.portraitUp: 0,
      DeviceOrientation.landscapeLeft: 90,
      DeviceOrientation.portraitDown: 180,
      DeviceOrientation.landscapeRight: 270,
    };
    return RawFrame(
      width: image.width,
      height: image.height,
      planes: [
        for (final p in image.planes) RawPlane(Uint8List.fromList(p.bytes), p.bytesPerRow, p.bytesPerPixel ?? 1),
      ],
      // iOS 的相機外掛已經把串流轉正（前鏡頭也已翻轉），Android 給的是感光元件原始方向
      quarterTurns: android
          ? androidQuarterTurns(
              sensorDegrees: camera.sensorOrientation,
              deviceDegrees: degrees[controller.value.deviceOrientation]!,
              front: front,
            )
          : 0,
      mirror: android && front,
    );
  }

  Future<void> stop() async {
    _stopped = true;
    _timer?.cancel();
    if (!kIsWeb && controller.value.isInitialized && controller.value.isStreamingImages) {
      try {
        await controller.stopImageStream();
      } catch (_) {}
    }
  }
}
