import 'package:material_ui/material_ui.dart';

import '../core/app_state.dart';
import '../core/theme.dart';

/// 進場：依 [order] 依序往上浮現，只播一次。
class Rise extends StatefulWidget {
  const Rise({super.key, required this.child, this.order = 0});
  final Widget child;
  final int order;

  @override
  State<Rise> createState() => _RiseState();
}

class _RiseState extends State<Rise> with SingleTickerProviderStateMixin {
  late final _c = AnimationController(vsync: this, duration: Duration(milliseconds: 420 + widget.order * 65));
  late final _a = CurvedAnimation(
    parent: _c,
    curve: Interval(widget.order * 65 / (420 + widget.order * 65), 1, curve: Curves.easeOutCubic),
  );

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (_c.value == 0) context.calm ? _c.value = 1 : _c.forward();
  }

  @override
  void dispose() {
    _a.dispose();
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => FadeTransition(
        opacity: _a,
        child: AnimatedBuilder(
          animation: _a,
          builder: (_, child) => Transform.translate(offset: Offset(0, 26 * (1 - _a.value)), child: child),
          child: widget.child,
        ),
      );
}

/// 內容變高變矮時平滑過渡；減少動態效果時直接切換（AnimatedSize 不接受 0 秒）。
class SoftSize extends StatelessWidget {
  const SoftSize({super.key, required this.child, this.alignment = Alignment.topCenter});
  final Widget child;
  final Alignment alignment;

  @override
  Widget build(BuildContext context) => context.calm
      ? child
      : AnimatedSize(
          duration: const Duration(milliseconds: 230),
          curve: Curves.easeOutCubic,
          alignment: alignment,
          child: child,
        );
}

class Panel extends StatelessWidget {
  const Panel({super.key, required this.child, this.padding = const EdgeInsets.all(18)});
  final Widget child;
  final EdgeInsets padding;

  @override
  Widget build(BuildContext context) => Container(
        width: double.infinity,
        padding: padding,
        decoration: BoxDecoration(
          color: Hue.surface,
          borderRadius: BorderRadius.circular(24),
          border: Border.all(color: Hue.line),
        ),
        child: child,
      );
}

/// 用量環：數值改變時會平滑轉動。
class Ring extends StatelessWidget {
  const Ring({super.key, required this.value, required this.color, required this.child, this.size = 72});
  final double value;
  final Color color;
  final Widget child;
  final double size;

  @override
  Widget build(BuildContext context) => SizedBox.square(
        dimension: size,
        child: Stack(alignment: Alignment.center, children: [
          Positioned.fill(
            child: TweenAnimationBuilder<double>(
              tween: Tween(begin: 0, end: value),
              duration: Duration(milliseconds: context.calm ? 0 : 900),
              curve: Curves.easeOutCubic,
              builder: (_, v, _) => ExcludeSemantics(
                child: CircularProgressIndicator(
                  value: v,
                  strokeWidth: 7,
                  strokeCap: StrokeCap.round,
                  color: color,
                  backgroundColor: Hue.raised,
                ),
              ),
            ),
          ),
          child,
        ]),
      );
}

void toast(BuildContext context, String text) => ScaffoldMessenger.of(context)
  ..hideCurrentSnackBar()
  ..showSnackBar(SnackBar(content: Text(text), duration: const Duration(seconds: 3)));

String timeAgo(DateTime? time) {
  if (time == null) return '';
  final d = DateTime.now().difference(time);
  if (d.inMinutes < 1) return '剛剛';
  if (d.inHours < 1) return '${d.inMinutes} 分鐘前';
  if (d.inDays < 1) return '${d.inHours} 小時前';
  if (d.inDays < 7) return '${d.inDays} 天前';
  return '${time.year}/${time.month}/${time.day}';
}
