class ReplyPart {
  const ReplyPart(this.text, {this.code = false});
  final String text;
  final bool code;
}

final _fence = RegExp(r'```[^\n]*\n([\s\S]*?)(?:\n?```|$)');
final _codeStart =
    RegExp(r'^\s*(def |class |import |from \w+ import|#include|function |const |let |var |public |<!DOCTYPE|<html)', caseSensitive: false);

/// 後端的來源連結自己佔一行，程式碼不會這樣寫。
final _sourceLine = RegExp(r'^(?:\[.+\]\(<https?://[^\s<>]+>\)|https?://\S+)\r?$', multiLine: true, caseSensitive: false);

/// sinco 的程式碼模型常直接回傳沒有 ``` 的程式碼，所以「多行、而且第一行像程式碼」也當成程式碼；
/// 有來源連結的是文章（例如用 Function 開頭的英文條目）。
bool _isBareCode(String text) =>
    !text.contains('```') && text.trim().contains('\n') && _codeStart.hasMatch(text) && !_sourceLine.hasMatch(text);

/// 把回覆分成文字和程式碼。
List<ReplyPart> splitReply(String text) {
  if (_isBareCode(text)) return [ReplyPart(text.trimRight(), code: true)];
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
  prose(text.substring(at));
  return parts.isEmpty ? [ReplyPart(text)] : parts;
}

/// 一段文字；[url] 有值時是可以點的連結。網址保留原本的寫法，[Uri] 會改動中文網域和大小寫。
class TextPiece {
  const TextPiece(this.text, [this.url]);
  final String text;
  final String? url;
}

// 後端把中文網址寫成 [標籤](<網址>)，標籤裡的 \[]*_` 前面有反斜線（tranning/url_display.py）；
// 網頁版的 _inline() 認得同樣的寫法。程式碼原樣保留；標籤限制長度，一長串 [ 才不會卡住。
final _link = RegExp(
  r'```[\s\S]*?(?:```|$)|`[^`\n]+`'
  r'|\[((?:\\.|[^\[\]\\\n]){1,2000})\]\((?:<(https?://[^\s<>]+)>|(https?://(?:\([^\s<>()]*\)|[^\s<>()])+))\)'
  r'|(?<![A-Za-z0-9/])(https?://(?:(?:[A-Za-z0-9\-]+\.)*[^\x00-\x7F，。、；：！？（）「」『』【】《》\u3000](?:[A-Za-z0-9\-]|[^\x00-\x7F，。、；：！？（）「」『』【】《》\u3000])*(?:\.(?:[A-Za-z0-9\-]|[^\x00-\x7F，。、；：！？（）「」『』【】《》\u3000])+)+(?::\d+)?|[A-Za-z0-9.\-_~%:@\[\]]+)(?:[/?#][^\s<>"，。、；：！？（）「」『』【】《》]*)?)',
  caseSensitive: false,
);
final _escaped = RegExp(r'\\([\\\[\]*_`])');

/// 標籤看起來是網址；也抓得到全形冒號、開頭空白、只寫 www. 的寫法。
final _address = RegExp(r'^\s*(?:https?\s*[:：]\s*[/／]{2}|(?=www\.))(?:www\.)?([^/／:：?#\s]*)', caseSensitive: false);
String? _host(String s) => _address.firstMatch(s)?[1]?.toLowerCase();

/// 把 Markdown 連結和裸網址找出來，其餘文字原樣保留。
List<TextPiece> findLinks(String text) {
  final pieces = <TextPiece>[];
  var at = 0;
  for (final m in _link.allMatches(text)) {
    final bare = m[4] != null;
    if (!bare && m[1] == null) continue; // 程式碼
    final address = bare ? _trimUrl(m[4]!, m.start > 0 ? text[m.start - 1] : '') : (m[2] ?? m[3])!;
    if (Uri.tryParse(address)?.host.isEmpty ?? true) continue;
    if (m.start > at) pieces.add(TextPiece(text.substring(at, m.start)));
    at = bare ? m.start + address.length : m.end;
    var label = address;
    if (!bare) {
      final written = m[1]!.replaceAllMapped(_escaped, (e) => e[1]!).replaceAll('&lt;', '<').replaceAll('&gt;', '>');
      // 標籤寫的是另一個網站時，顯示真正會打開的網址
      final host = _host(written);
      if (host == null || host == _host(address)) label = written;
    }
    pieces.add(TextPiece(label, address));
  }
  if (at < text.length) pieces.add(TextPiece(text.substring(at)));
  return pieces;
}

/// 裸網址後面常緊接標點或引號；維基百科的 Foo_(bar) 要保留右括號。
String _trimUrl(String url, String before) {
  if (before == '_') url = url.replaceFirst(RegExp(r'_+$'), ''); // __粗體__
  if (before == "'" && url.contains("'")) url = url.substring(0, url.indexOf("'"));
  int count(String c) => c.allMatches(url).length;
  var end = url.length, round = count(')') - count('('), square = count(']') - count('[');
  for (; end > 0; end--) {
    final c = url[end - 1];
    if (c == ')' && round > 0) {
      round--;
    } else if (c == ']' && square > 0) {
      square--;
    } else if (!".,:;!?*'".contains(c)) {
      break;
    }
  }
  return url.substring(0, end);
}

/// 複製用的文字：網址可以直接貼到瀏覽器，程式碼原樣保留。
String plainText(String text) => _isBareCode(text)
    ? text
    : findLinks(text)
        .map((p) => p.url == null ? p.text : _host(p.text) != null ? p.url : '${p.text} ${p.url}')
        .join();

/// 唸出來的文字：網址一個字一個字唸沒有意義，跳過。
String spokenText(String text) =>
    findLinks(text).map((p) => p.url != null && _host(p.text) != null ? '' : p.text).join().trim();
