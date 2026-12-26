import 'package:flutter/physics.dart';
import 'package:material_ui/material_ui.dart';

import '../core/app_state.dart';
import '../core/theme.dart';

/// 所有可按元件的共同手感：按下時縮小、放開時彈回，並有輕微震動。
class Pressable extends StatefulWidget {
  const Pressable({
    super.key,
    required this.child,
    required this.onTap,
    this.label,
    this.selected,
    this.depth = .06,
    this.onLongPress,
  });
  final Widget child;
  final VoidCallback? onTap;
  final VoidCallback? onLongPress;
  final String? label;
  final bool? selected;
  final double depth;

  @override
  State<Pressable> createState() => _PressableState();
}

class _PressableState extends State<Pressable> with SingleTickerProviderStateMixin {
  late final _press = AnimationController.unbounded(vsync: this, value: 0);
  bool _focused = false;

  static const _spring = SpringDescription(mass: 1, stiffness: 620, damping: 18);

  void _to(double target) {
    if (context.calm) {
      _press.value = 0;
    } else {
      _press.animateWith(SpringSimulation(_spring, _press.value, target, _press.velocity));
    }
  }

  @override
  void dispose() {
    _press.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final enabled = widget.onTap != null;
    return Semantics(
      button: true,
      enabled: enabled,
      selected: widget.selected,
      label: widget.label,
      excludeSemantics: widget.label != null,
      onTap: widget.onTap,
      child: FocusableActionDetector(
        enabled: enabled,
        onShowFocusHighlight: (v) => setState(() => _focused = v),
        actions: {
          ActivateIntent: CallbackAction<ActivateIntent>(onInvoke: (_) => widget.onTap?.call()),
        },
        child: GestureDetector(
          behavior: HitTestBehavior.opaque,
          excludeFromSemantics: true,
          onTapDown: enabled ? (_) => _to(1) : null,
          onTapCancel: enabled ? () => _to(0) : null,
          onTapUp: enabled ? (_) => _to(0) : null,
          onLongPress: widget.onLongPress,
          onTap: enabled
              ? () {
                  AppScope.read(context).tap();
                  widget.onTap!();
                }
              : null,
          child: AnimatedBuilder(
            animation: _press,
            builder: (_, child) => Transform.scale(scale: 1 - widget.depth * _press.value, child: child),
            child: DecoratedBox(
              position: DecorationPosition.foreground,
              decoration: BoxDecoration(
                borderRadius: BorderRadius.circular(20),
                border: _focused ? Border.all(color: Hue.text, width: 2) : null,
              ),
              child: widget.child,
            ),
          ),
        ),
      ),
    );
  }
}

/// 主要按鈕：漸層膠囊，出現時掃過一道光；忙碌時顯示進度。
class GelButton extends StatefulWidget {
  const GelButton({super.key, required this.text, required this.onTap, this.icon, this.busy = false});
  final String text;
  final IconData? icon;
  final VoidCallback? onTap;
  final bool busy;

  @override
  State<GelButton> createState() => _GelButtonState();
}

class _GelButtonState extends State<GelButton> with SingleTickerProviderStateMixin {
  late final _sheen = AnimationController(vsync: this, duration: const Duration(milliseconds: 1100));

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (!context.calm && !_sheen.isCompleted) _sheen.forward();
  }

  @override
  void dispose() {
    _sheen.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final accent = AppScope.of(context).accent;
    final enabled = widget.onTap != null && !widget.busy;
    return Pressable(
      onTap: enabled ? widget.onTap : null,
      label: widget.text,
      child: AnimatedOpacity(
        duration: const Duration(milliseconds: 200),
        opacity: enabled || widget.busy ? 1 : .45,
        child: Container(
          constraints: const BoxConstraints(minHeight: 52),
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(20),
            gradient: LinearGradient(
              colors: [Color.lerp(accent.color, Colors.white, .2)!, Color.lerp(accent.color, accent.partner, .5)!],
            ),
            boxShadow: [
              if (enabled) BoxShadow(color: accent.color.withValues(alpha: .28), blurRadius: 22, offset: const Offset(0, 8)),
            ],
          ),
          child: ClipRRect(
            borderRadius: BorderRadius.circular(20),
            child: Stack(
              alignment: Alignment.center,
              children: [
                Positioned.fill(
                  child: AnimatedBuilder(
                    animation: _sheen,
                    builder: (_, _) => FractionalTranslation(
                      translation: Offset(-1.2 + 2.4 * Curves.easeInOut.transform(_sheen.value), 0),
                      child: DecoratedBox(
                        decoration: BoxDecoration(
                          gradient: LinearGradient(
                            begin: const Alignment(-.5, -1),
                            end: const Alignment(.5, 1),
                            colors: [Colors.white.withValues(alpha: 0), Colors.white.withValues(alpha: .5), Colors.white.withValues(alpha: 0)],
                            stops: const [.35, .5, .65],
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
                Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 13),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: [
                      if (widget.busy)
                        const SizedBox.square(
                            dimension: 20, child: CircularProgressIndicator(strokeWidth: 2.6, color: Hue.onAccent))
                      else if (widget.icon != null)
                        Icon(widget.icon, size: 21, color: Hue.onAccent),
                      if (widget.busy || widget.icon != null) const SizedBox(width: 9),
                      Flexible(
                        child: Text(widget.text,
                            style: const TextStyle(color: Hue.onAccent, fontSize: 16, fontWeight: FontWeight.w800)),
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

/// 圓形圖示按鈕，觸控範圍固定 48。
class RoundButton extends StatelessWidget {
  const RoundButton({super.key, required this.icon, required this.label, required this.onTap, this.filled = false, this.badge = 0});
  final IconData icon;
  final String label;
  final VoidCallback? onTap;
  final bool filled;
  final int badge;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Tooltip(
      message: label,
      excludeFromSemantics: true,
      child: Pressable(
        label: badge > 0 ? '$label，$badge 則未讀' : label,
        depth: .14,
        onTap: onTap,
        child: AnimatedContainer(
          duration: const Duration(milliseconds: 220),
          width: 48,
          height: 48,
          decoration: BoxDecoration(
            shape: BoxShape.circle,
            color: filled ? (onTap == null ? Hue.raised : scheme.primary) : Hue.raised,
            border: Border.all(color: filled && onTap != null ? scheme.primary : Hue.line),
          ),
          child: Badge(
            isLabelVisible: badge > 0,
            label: Text('$badge'),
            backgroundColor: scheme.secondary,
            textColor: Hue.onAccent,
            alignment: const Alignment(.7, -.75),
            child: Center(
              child: AnimatedSwitcher(
                duration: const Duration(milliseconds: 240),
                transitionBuilder: (child, a) => RotationTransition(
                  turns: Tween(begin: .75, end: 1.0).animate(a),
                  child: ScaleTransition(scale: a, child: child),
                ),
                child: Icon(icon,
                    key: ValueKey(icon), size: 22, color: filled && onTap != null ? Hue.onAccent : (onTap == null ? Hue.dim : Hue.text)),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

/// 可選取的小膠囊。
class Pill extends StatelessWidget {
  const Pill({super.key, required this.text, required this.onTap, this.selected, this.icon});
  final String text;
  final VoidCallback? onTap;
  final bool? selected;
  final IconData? icon;

  @override
  Widget build(BuildContext context) {
    final color = Theme.of(context).colorScheme.primary;
    final on = selected ?? false;
    return Pressable(
      onTap: onTap,
      label: text,
      selected: selected,
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 220),
        constraints: const BoxConstraints(minHeight: 44),
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
        decoration: BoxDecoration(
          color: on ? color.withValues(alpha: .18) : Hue.raised,
          borderRadius: BorderRadius.circular(18),
          border: Border.all(color: on ? color : Hue.line, width: on ? 1.6 : 1),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            if (icon != null) ...[Icon(icon, size: 18, color: on ? color : Hue.dim), const SizedBox(width: 7)],
            Flexible(child: Text(text, style: TextStyle(fontSize: 14, fontWeight: FontWeight.w600, color: on ? color : Hue.text))),
          ],
        ),
      ),
    );
  }
}
