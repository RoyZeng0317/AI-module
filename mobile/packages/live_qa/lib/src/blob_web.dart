import 'package:web/web.dart' as web;

/// 瀏覽器每拍一張就佔一塊 blob，不釋放記憶體會一直長大。
void releasePicture(String path) => web.URL.revokeObjectURL(path);
