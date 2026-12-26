import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:material_ui/material_ui.dart';

import '../core/app_state.dart';
import '../core/theme.dart';

enum OrbMood { idle, thinking, asleep, listening, speaking }

/// Sinco 的樣子：一顆會呼吸、眨眼的液態球。思考時加速並有光點環繞，
/// 離線時變灰、閉上眼睛；聽和說的時候隨音量起伏。
class SincoOrb extends StatefulWidget {
  const SincoOrb({super.key, required this.size, this.mood = OrbMood.idle, this.onTap, this.level});
  final double size;
  final OrbMood mood;
  final VoidCallback? onTap;

  /// 現在的音量，0 到 1。
  final double Function()? level;

  @override
  State<SincoOrb> createState() => _SincoOrbState();
}

class _SincoOrbState extends State<SincoOrb> with TickerProviderStateMixin {
  // 所有波形的頻率都是整數，12 秒一圈才能無縫循環。
  late final _clock = AnimationController(vsync: this, duration: const Duration(seconds: 12));
  late final _poke = AnimationController(vsync: this, duration: const Duration(milliseconds: 700), value: 1);

  double _level = 0;

  /// 每一格往實際音量靠近一點，起伏才不會抖。
  double _smoothLevel() => _level += ((widget.level?.call() ?? 0) - _level) * .28;

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    context.calm ? _clock.stop() : _clock.repeat();
  }

  @override
  void dispose() {
    _clock.dispose();
    _poke.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final accent = AppScope.of(context).accent;
    final painted = RepaintBoundary(
      child: TweenAnimationBuilder<double>(
        tween: Tween(end: widget.mood == OrbMood.thinking ? 1 : 0),
        duration: const Duration(milliseconds: 500),
        builder: (_, energy, _) => TweenAnimationBuilder<double>(
          tween: Tween(end: widget.mood == OrbMood.asleep ? 0 : 1),
          duration: const Duration(milliseconds: 600),
          builder: (_, awake, _) => TweenAnimationBuilder<double>(
            tween: Tween(end: widget.mood == OrbMood.speaking ? 1 : 0),
            duration: const Duration(milliseconds: 250),
            builder: (_, talk, _) => AnimatedBuilder(
              animation: Listenable.merge([_clock, _poke]),
              builder: (_, _) => CustomPaint(
                size: Size.square(widget.size),
                painter: _OrbPainter(_clock.value, _poke.value, energy, awake, talk, _smoothLevel(), accent),
              ),
            ),
          ),
        ),
      ),
    );
    if (widget.onTap == null) return ExcludeSemantics(child: painted);
    return Semantics(
      button: true,
      label: '開始對話',
      child: GestureDetector(
        onTap: () {
          AppScope.read(context).tap();
          if (!context.calm) _poke.forward(from: 0);
          widget.onTap!();
        },
        child: painted,
      ),
    );
  }
}

class _OrbPainter extends CustomPainter {
  _OrbPainter(this.t, this.poke, this.energy, this.awake, this.talk, this.level, this.accent);
  final double t, poke, energy, awake, talk, level;
  final Accent accent;

  static const _gray = Color(0xFF5B6B64);

  Path _blob(Offset c, double r, double wobble, int speed, double phase) {
    const n = 72;
    final a = t * 2 * math.pi;
    final path = Path();
    for (var i = 0; i <= n; i++) {
      final th = i / n * 2 * math.pi;
      final d = math.sin(3 * th + speed * a + phase) * .5 +
          math.sin(2 * th - (speed + 1) * a + phase * 2) * .35 +
          math.sin(5 * th + (speed + 2) * a) * .15;
      final p = c + Offset(math.cos(th), math.sin(th)) * r * (1 + d * wobble);
      i == 0 ? path.moveTo(p.dx, p.dy) : path.lineTo(p.dx, p.dy);
    }
    return path..close();
  }

  @override
  void paint(Canvas canvas, Size size) {
    final c = size.center(Offset.zero);
    final bounce = math.sin(poke * math.pi * 3) * (1 - poke) * .12;
    final breath = math.sin(t * 2 * math.pi * 3) * .02;
    final r = size.width * .33 * (1 + breath + bounce);
    final main = Color.lerp(_gray, accent.color, awake)!;
    final partner = Color.lerp(_gray, accent.partner, awake)!;
    final wobble = (.05 + .05 * energy + .07 * level) * (.3 + .7 * awake);
    // energy 在動畫途中會變，速度必須維持整數，所以改用交叉淡化而不是連續加速。
    final speed = energy > .5 ? 5 : 1;

    canvas.drawCircle(
      c,
      size.width * .5,
      Paint()
        ..shader = ui.Gradient.radial(c, size.width * .5,
            [main.withValues(alpha: .34 * awake + .08), main.withValues(alpha: 0)], const [.35, 1]),
    );
    canvas.drawPath(_blob(c, r * (1.17 + .28 * level), wobble * 1.5, speed, 1.4), Paint()..color = main.withValues(alpha: .16));
    canvas.drawPath(_blob(c, r * (1.08 + .15 * level), wobble * 1.2, speed, 3.1), Paint()..color = partner.withValues(alpha: .22));
    final body = _blob(c, r, wobble, speed, 0);
    canvas.drawPath(
      body,
      Paint()
        ..shader = ui.Gradient.radial(
          c + Offset(-r * .35, -r * .45),
          r * 1.9,
          [Color.lerp(main, Colors.white, .62)!, main, Color.lerp(partner, Hue.bg, .15)!],
          const [0, .42, 1],
        ),
    );
    canvas.save();
    canvas.clipPath(body);
    canvas.drawOval(
      Rect.fromCenter(center: c + Offset(-r * .3, -r * .62), width: r * .95, height: r * .42),
      Paint()..color = Colors.white.withValues(alpha: .28),
    );
    canvas.restore();

    // 眼睛：每圈眨兩次，並慢慢左右看。
    final look = Offset(math.sin(t * 2 * math.pi * 2) * r * .09, math.cos(t * 2 * math.pi) * r * .04 - r * .06 * energy);
    var open = awake;
    for (final at in const [.18, .71]) {
      final d = (t - at).abs();
      if (d < .012) open *= d / .012;
    }
    final eye = Paint()..color = Hue.onAccent;
    for (final side in const [-1, 1]) {
      final h = math.max(r * .36 * open, r * .06);
      canvas.drawRRect(
        RRect.fromRectAndRadius(
          Rect.fromCenter(center: c + look + Offset(side * r * .3, r * .08), width: r * .19, height: h),
          Radius.circular(r * .1),
        ),
        eye,
      );
    }

    if (talk > .01) {
      canvas.drawOval(
        Rect.fromCenter(center: c + look + Offset(0, r * .44), width: r * .3 * talk, height: r * (.05 + .3 * level) * talk),
        eye,
      );
    }

    if (energy > .01) {
      for (var i = 0; i < 3; i++) {
        final a = t * 2 * math.pi * 6 + i * 2 * math.pi / 3;
        final p = c + Offset(math.cos(a) * r * 1.36, math.sin(a) * r * .5);
        final front = (math.sin(a) + 1) / 2;
        canvas.drawCircle(p, r * (.045 + .05 * front), Paint()..color = partner.withValues(alpha: energy * (.35 + .65 * front)));
      }
    }
  }

  @override
  bool shouldRepaint(_OrbPainter old) =>
      old.t != t || old.poke != poke || old.energy != energy || old.awake != awake || old.talk != talk || old.level != level || old.accent != accent;
}
