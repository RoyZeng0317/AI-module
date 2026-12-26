import 'dart:math';

import 'package:material_ui/material_ui.dart';

enum OrbState { idle, listening, thinking, speaking }

/// 主要的語音按鈕。動態直接反映現在的狀態：待機呼吸、聽音量、思考旋轉、說話波紋。
class MicOrb extends StatefulWidget {
  const MicOrb({super.key, required this.state, required this.level, required this.onPressed, this.size = 84});

  final OrbState state;
  final ValueNotifier<double> level;
  final VoidCallback? onPressed;
  final double size;

  @override
  State<MicOrb> createState() => _MicOrbState();
}

class _MicOrbState extends State<MicOrb> with SingleTickerProviderStateMixin {
  late final _loop = AnimationController(vsync: this, duration: const Duration(seconds: 3));
  bool _pressed = false;

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    // 使用者在系統設定關掉動畫時就不要一直動
    if (MediaQuery.disableAnimationsOf(context)) {
      _loop.stop();
    } else if (!_loop.isAnimating) {
      _loop.repeat();
    }
  }

  @override
  void dispose() {
    _loop.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final (icon, label) = switch (widget.state) {
      OrbState.idle => (Icons.mic_rounded, '用說的發問'),
      OrbState.listening => (Icons.stop_rounded, '說完了'),
      OrbState.thinking => (Icons.more_horiz_rounded, '正在想'),
      OrbState.speaking => (Icons.volume_off_rounded, '停止朗讀'),
    };
    final base = widget.state == OrbState.listening ? colors.error : colors.primary;
    final onBase = widget.state == OrbState.listening ? colors.onError : colors.onPrimary;
    return Semantics(
      button: true,
      enabled: widget.onPressed != null,
      label: label,
      excludeSemantics: true,
      onTap: widget.onPressed,
      child: Tooltip(
        message: label,
        child: GestureDetector(
          behavior: HitTestBehavior.opaque,
          onTapDown: (_) => setState(() => _pressed = true),
          onTapCancel: () => setState(() => _pressed = false),
          onTapUp: (_) => setState(() => _pressed = false),
          onTap: widget.onPressed,
          child: SizedBox.square(
            dimension: widget.size * 1.45,
            child: AnimatedScale(
              scale: _pressed ? 0.9 : 1,
              duration: const Duration(milliseconds: 120),
              child: CustomPaint(
                painter: _OrbPainter(_loop, widget.level, widget.state, base, colors.tertiary, widget.size / 2),
                child: Center(
                  child: AnimatedSwitcher(
                    duration: const Duration(milliseconds: 200),
                    transitionBuilder: (child, a) => ScaleTransition(scale: a, child: child),
                    child: Icon(icon, key: ValueKey(icon), size: widget.size * 0.42, color: onBase),
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _OrbPainter extends CustomPainter {
  _OrbPainter(this.loop, this.level, this.state, this.color, this.accent, this.radius)
    : super(repaint: Listenable.merge([loop, level]));

  final Animation<double> loop;
  final ValueNotifier<double> level;
  final OrbState state;
  final Color color, accent;
  final double radius;

  @override
  void paint(Canvas canvas, Size size) {
    final c = size.center(Offset.zero);
    final t = loop.value;
    void ring(double r, double alpha, [double width = 3]) => canvas.drawCircle(
      c,
      r,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = width
        ..color = color.withValues(alpha: alpha.clamp(0, 1)),
    );
    switch (state) {
      case OrbState.idle:
        final breathe = (sin(t * 2 * pi) + 1) / 2;
        canvas.drawCircle(c, radius * (1.1 + 0.1 * breathe), Paint()..color = color.withValues(alpha: 0.16));
      case OrbState.listening:
        canvas.drawCircle(c, radius * (1.05 + 0.38 * level.value), Paint()..color = color.withValues(alpha: 0.3));
        ring(radius * (1.12 + 0.3 * level.value), 0.7);
      case OrbState.thinking:
        canvas.drawArc(
          Rect.fromCircle(center: c, radius: radius * 1.18),
          t * 6 * pi,
          pi * 1.1,
          false,
          Paint()
            ..style = PaintingStyle.stroke
            ..strokeCap = StrokeCap.round
            ..strokeWidth = 4
            ..color = accent,
        );
      case OrbState.speaking:
        for (var i = 0; i < 3; i++) {
          final p = (t * 2 + i / 3) % 1;
          ring(radius * (1 + 0.42 * p), 0.7 * (1 - p));
        }
    }
    canvas.drawCircle(
      c,
      radius,
      Paint()
        ..shader = RadialGradient(
          center: const Alignment(-0.4, -0.5),
          radius: 1.1,
          colors: [Color.lerp(color, Colors.white, 0.28)!, color],
        ).createShader(Rect.fromCircle(center: c, radius: radius)),
    );
  }

  @override
  bool shouldRepaint(_OrbPainter old) => old.state != state || old.color != color || old.radius != radius;
}
