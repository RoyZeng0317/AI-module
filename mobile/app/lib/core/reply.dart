class ReplyPart {
  const ReplyPart(this.text, {this.code = false});
  final String text;
  final bool code;
}

final _fence = RegExp(r'```[^\n]*\n([\s\S]*?)(?:\n?```|$)');
final _codeStart =
    RegExp(r'^\s*(def |class |import |from \w+ import|#include|function |const |let |var |public |<!DOCTYPE|<html)', caseSensitive: false);

/// 把回覆分成文字和程式碼。sinco 的程式碼模型常直接回傳沒有 ``` 的程式碼，
/// 所以「多行、而且第一行像程式碼」也當成程式碼。
List<ReplyPart> splitReply(String text) {
  final parts = <ReplyPart>[];
  var at = 0;
  void prose(String s) {
    if (s.trim().isNotEmpty) parts.add(ReplyPart(s.trim()));
  }

  for (final m in _fence.allMatches(text)) {
    prose(text.substring(at, m.start));
    if (m[1]!.trim().isNotEmpty) parts.add(ReplyPart(m[1]!, code: true));
    at = m.end;
  }
  if (at == 0 && text.trim().contains('\n') && _codeStart.hasMatch(text)) return [ReplyPart(text.trimRight(), code: true)];
  prose(text.substring(at));
  return parts.isEmpty ? [ReplyPart(text)] : parts;
}
