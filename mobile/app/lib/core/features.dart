import 'package:live_qa/live_qa.dart';
import 'package:material_ui/material_ui.dart';

import '../pages/voice.dart';
import 'chat_controller.dart';

/// 首頁上的一個功能。
///
/// 要接上新功能：把 [page] 指到你的畫面，並把 [route] 設成它需要的後端路由
/// （ws 路由也可以）。伺服器的 GET /api/features 沒列出該路由時，按鈕會鎖住
/// 並說明原因。
class Feature {
  const Feature({
    required this.id,
    required this.title,
    required this.subtitle,
    required this.icon,
    required this.color,
    this.route,
    this.page,
    this.tab,
  });

  final String id;
  final String title;
  final String subtitle;
  final IconData icon;
  final Color color;
  final String? route;

  /// 獨立畫面；參數是伺服器網址（含子路徑）和目前的對話。關閉時可以回傳分頁編號，要求切過去。
  final Widget Function(Uri server, ChatController chat)? page;

  /// 或是切換到底部分頁的第幾頁。
  final int? tab;

  bool get built => page != null || tab != null;
}

final features = <Feature>[
  const Feature(
    id: 'chat',
    title: '對話',
    subtitle: '問問題、聊天、寫程式',
    icon: Icons.forum_rounded,
    color: Color(0xFF9FDDB4),
    route: '/api/chat',
    tab: 1,
  ),
  const Feature(
    id: 'vision',
    title: '影像辨識',
    subtitle: '拍照找出東西',
    icon: Icons.center_focus_strong_rounded,
    color: Color(0xFFF3BE73),
    route: '/api/detect',
    tab: 2,
  ),
  Feature(
    id: 'live',
    title: '即時影像問答',
    subtitle: '開著鏡頭邊看邊問',
    icon: Icons.videocam_rounded,
    color: Color(0xFF84C9F2),
    route: '/ws/live',
    page: (server, chat) => LiveQaScreen(server: server, cookie: chat.app.api?.cookie ?? ''),
  ),
  Feature(
    id: 'voice',
    title: '語音對話',
    subtitle: '用說的，也用聽的',
    icon: Icons.graphic_eq_rounded,
    color: Color(0xFFF79A86),
    route: '/api/voice/transcribe',
    page: (_, chat) => VoicePage(chat: chat),
  ),
];
