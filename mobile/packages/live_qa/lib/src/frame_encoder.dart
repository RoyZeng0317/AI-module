import 'dart:math';
import 'dart:typed_data';

import 'package:image/image.dart' as img;

/// 送給偵測模型的長邊。YOLO 內部也是縮到 640，送更大只會變慢。
const maxFrameSide = 640;

class RawPlane {
  const RawPlane(this.bytes, this.rowStride, this.pixelStride);

  final Uint8List bytes;
  final int rowStride;
  final int pixelStride;
}

/// 相機串流的一格原始畫面，可以整包丟進另一個 isolate。
class RawFrame {
  const RawFrame({
    required this.width,
    required this.height,
    required this.planes,
    required this.quarterTurns,
    this.mirror = false,
  });

  final int width;
  final int height;

  /// 一個平面＝BGRA（iOS）；三個平面＝YUV420（Android）。
  final List<RawPlane> planes;

  /// 順時針轉幾個 90 度才會是正的。
  final int quarterTurns;

  /// 轉正之後左右翻轉，讓前鏡頭送出的畫面跟螢幕上看到的一致。
  final bool mirror;
}

/// Android 感光元件通常是橫的，畫面要轉正 YOLO 才認得，「左邊」也才會是左邊。
int androidQuarterTurns({required int sensorDegrees, required int deviceDegrees, required bool front}) {
  final degrees = front ? sensorDegrees + deviceDegrees : sensorDegrees - deviceDegrees;
  return (degrees % 360) ~/ 90;
}

/// 縮小、轉正並壓成 JPEG。
Uint8List encodeFrame(RawFrame frame) {
  final turns = frame.quarterTurns % 4;
  final w = turns.isOdd ? frame.height : frame.width;
  final h = turns.isOdd ? frame.width : frame.height;
  final scale = min(1.0, maxFrameSide / max(w, h));
  final outW = max(1, (w * scale).round()), outH = max(1, (h * scale).round());
  final rgb = Uint8List(outW * outH * 3);
  final yuv = frame.planes.length >= 3;
  final p0 = frame.planes[0];
  var o = 0;
  for (var oy = 0; oy < outH; oy++) {
    final uy = min(h - 1, oy * h ~/ outH);
    for (var ox = 0; ox < outW; ox++) {
      final column = min(w - 1, ox * w ~/ outW);
      final ux = frame.mirror ? w - 1 - column : column;
      final (x, y) = switch (turns) {
        1 => (uy, frame.height - 1 - ux),
        2 => (frame.width - 1 - ux, frame.height - 1 - uy),
        3 => (frame.width - 1 - uy, ux),
        _ => (ux, uy),
      };
      if (yuv) {
        final u = frame.planes[1], v = frame.planes[2];
        final luma = p0.bytes[y * p0.rowStride + x * p0.pixelStride];
        final cb = u.bytes[(y >> 1) * u.rowStride + (x >> 1) * u.pixelStride] - 128;
        final cr = v.bytes[(y >> 1) * v.rowStride + (x >> 1) * v.pixelStride] - 128;
        rgb[o++] = (luma + 1.402 * cr).round().clamp(0, 255);
        rgb[o++] = (luma - 0.344 * cb - 0.714 * cr).round().clamp(0, 255);
        rgb[o++] = (luma + 1.772 * cb).round().clamp(0, 255);
      } else {
        final i = y * p0.rowStride + x * 4;
        rgb[o++] = p0.bytes[i + 2];
        rgb[o++] = p0.bytes[i + 1];
        rgb[o++] = p0.bytes[i];
      }
    }
  }
  return img.encodeJpg(img.Image.fromBytes(width: outW, height: outH, bytes: rgb.buffer, numChannels: 3), quality: 75);
}
