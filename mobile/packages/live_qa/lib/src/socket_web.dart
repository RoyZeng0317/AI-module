import 'package:web_socket_channel/web_socket_channel.dart';

/// 瀏覽器會自己帶 cookie。
WebSocketChannel connectSocket(Uri uri, Map<String, String> headers) => WebSocketChannel.connect(uri);
