import 'package:flutter/gestures.dart';
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:url_launcher/url_launcher_string.dart';

import '../core/reply.dart';
import 'common.dart';

/// 文字裡的連結點一下就用瀏覽器打開。
class LinkedText extends StatefulWidget {
  const LinkedText(this.text, {super.key, this.style, this.selectable = false});
  final String text;
  final TextStyle? style;
  final bool selectable;

  @override
  State<LinkedText> createState() => _LinkedTextState();
}

class _LinkedTextState extends State<LinkedText> {
  late List<TextPiece> _pieces;
  late List<TapGestureRecognizer?> _taps;

  void _read() {
    _pieces = findLinks(widget.text);
    _taps = [
      for (final p in _pieces) p.url == null ? null : (TapGestureRecognizer()..onTap = () => _open(p.url!)),
    ];
  }

  void _drop() {
    for (final t in _taps) {
      t?.dispose();
    }
  }

  @override
  void initState() {
    super.initState();
    _read();
  }

  @override
  void didUpdateWidget(LinkedText old) {
    super.didUpdateWidget(old);
    if (old.text == widget.text) return;
    _drop();
    _read();
  }

  @override
  void dispose() {
    _drop();
    super.dispose();
  }

  Future<void> _open(String url) async {
    try {
      if (await launchUrlString(url, mode: LaunchMode.externalApplication)) return;
    } on PlatformException {
      // 下面改成複製網址
    }
    await Clipboard.setData(ClipboardData(text: url));
    if (mounted) toast(context, '瀏覽器打不開，已改成複製網址');
  }

  @override
  Widget build(BuildContext context) {
    final color = Theme.of(context).colorScheme.primary;
    final span = TextSpan(style: widget.style, children: [
      for (final (i, p) in _pieces.indexed)
        TextSpan(
          text: p.text,
          recognizer: _taps[i],
          style: p.url == null ? null : TextStyle(color: color, decoration: TextDecoration.underline, decorationColor: color),
        ),
    ]);
    return widget.selectable ? SelectableText.rich(span) : Text.rich(span);
  }
}
