import 'dart:math';
import 'dart:ui' show lerpDouble;

import 'package:material_ui/material_ui.dart';

import 'live_client.dart';

/// 每種東西固定一個顏色，同一個東西的框才不會閃色。
Color targetColor(String label) {
  final seed = label.codeUnits.fold<int>(7, (a, b) => (a * 31 + b) & 0xffff);
  return HSVColor.fromAHSV(1, (seed % 360).toDouble(), 0.55, 1).toColor();
}

/// 可以點的物件：四角框會跟著東西平滑移動，點一下就鎖定它來發問。
class TargetLayer extends StatelessWidget {
  const TargetLayer({super.key, required this.detections, required this.selected, required this.onTap});

  final List<Detection> detections;

  /// 目前鎖定的那一個（同類的其他東西不算）。
  final Detection? selected;
  final ValueChanged<Detection?> onTap;

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, constraints) {
        final size = constraints.biggest;
        // 小的東西疊在上面，不然會被大框擋住點不到
        final sorted = [...detections]..sort((a, b) => _area(b.box).compareTo(_area(a.box)));
        final seen = <String, int>{};
        return Stack(
          clipBehavior: Clip.hardEdge,
          children: [
            Positioned.fill(
              child: GestureDetector(
                behavior: HitTestBehavior.opaque,
                excludeFromSemantics: true,
                onTap: () => onTap(null),
              ),
            ),
            for (final d in sorted) _target(d, seen.update(d.label, (n) => n + 1, ifAbsent: () => 0), size),
          ],
        );
      },
    );
  }

  static double _area(Rect r) => r.width * r.height;

  Widget _target(Detection d, int index, Size size) {
    final raw = Rect.fromLTRB(
      d.box.left * size.width,
      d.box.top * size.height,
      d.box.right * size.width,
      d.box.bottom * size.height,
    );
    // 太小的框也要有手指點得到的大小
    final rect = Rect.fromCenter(center: raw.center, width: max(48, raw.width), height: max(48, raw.height));
    final active = identical(selected, d);
    return AnimatedPositioned.fromRect(
      key: ValueKey('${d.label}$index'),
      duration: const Duration(milliseconds: 180),
      curve: Curves.easeOut,
      rect: rect,
      child: Semantics(
        button: true,
        selected: active,
        label: '${d.name}，點一下可以問它',
        child: GestureDetector(
          behavior: HitTestBehavior.opaque,
          onTap: () => onTap(active ? null : d),
          child: TweenAnimationBuilder<double>(
            tween: Tween(begin: 0, end: active ? 1 : 0),
            duration: const Duration(milliseconds: 220),
            curve: Curves.easeOutBack,
            builder: (context, t, _) => CustomPaint(
              painter: _BracketPainter(
                color: targetColor(d.label),
                t: t,
                name: d.name,
                dim: selected != null && !active,
              ),
              child: const SizedBox.expand(),
            ),
          ),
        ),
      ),
    );
  }
}

/// 新的一格畫面裡，哪一個是剛才鎖定的東西：同類、離原本位置最近，而且沒有跳太遠。
Detection? follow(Detection target, List<Detection> detections) {
  Detection? best;
  var distance = 0.35;
  for (final d in detections) {
    final gap = (d.box.center - target.box.center).distance;
    if (d.label == target.label && gap < distance) {
      best = d;
      distance = gap;
    }
  }
  return best;
}

class _BracketPainter extends CustomPainter {
  _BracketPainter({required this.color, required this.t, required this.name, required this.dim});

  final Color color;
  final double t;
  final String name;
  final bool dim;

  @override
  void paint(Canvas canvas, Size size) {
    final opacity = dim ? 0.35 : 1.0;
    final rect = (Offset.zero & size).deflate(2 + 2 * t);
    if (t > 0) {
      canvas.drawRRect(
        RRect.fromRectAndRadius(rect, const Radius.circular(14)),
        Paint()..color = color.withValues(alpha: 0.18 * t.clamp(0, 1)),
      );
    }
    final length = lerpDouble(0.22, 0.34, t)! * size.shortestSide;
    const r = 14.0;
    final path = Path();
    for (final (corner, dx, dy) in [
      (rect.topLeft, 1.0, 1.0),
      (rect.topRight, -1.0, 1.0),
      (rect.bottomRight, -1.0, -1.0),
      (rect.bottomLeft, 1.0, -1.0),
    ]) {
      path
        ..moveTo(corner.dx, corner.dy + dy * max(length, r))
        ..lineTo(corner.dx, corner.dy + dy * r)
        ..quadraticBezierTo(corner.dx, corner.dy, corner.dx + dx * r, corner.dy)
        ..lineTo(corner.dx + dx * max(length, r), corner.dy);
    }
    // 先畫深色底線，亮的背景上也看得到框
    for (final (width, c) in [
      (5.0 + t, Colors.black.withValues(alpha: 0.35 * opacity)),
      (3.0 + t, color.withValues(alpha: opacity)),
    ]) {
      canvas.drawPath(
        path,
        Paint()
          ..style = PaintingStyle.stroke
          ..strokeCap = StrokeCap.round
          ..strokeWidth = width
          ..color = c,
      );
    }
    final text = TextPainter(
      text: TextSpan(
        text: name,
        style: TextStyle(
          color: Colors.black.withValues(alpha: opacity),
          fontSize: 13,
          fontWeight: FontWeight.w700,
        ),
      ),
      textDirection: TextDirection.ltr,
      maxLines: 1,
      ellipsis: '…',
    )..layout(maxWidth: max(120, size.width - 28));
    final chip = RRect.fromRectAndRadius(
      Rect.fromLTWH(10, 10, text.width + 14, text.height + 6),
      const Radius.circular(20),
    );
    canvas.drawRRect(chip, Paint()..color = color.withValues(alpha: opacity));
    text.paint(canvas, const Offset(17, 13));
    text.dispose();
  }

  @override
  bool shouldRepaint(_BracketPainter old) => old.t != t || old.color != color || old.name != name || old.dim != dim;
}
