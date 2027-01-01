import 'package:material_ui/material_ui.dart';

import '../core/api.dart';
import '../core/app_state.dart';
import '../core/chat_controller.dart';
import '../core/features.dart';
import '../core/theme.dart';
import '../widgets/buttons.dart';
import '../widgets/common.dart';
import '../widgets/orb.dart';

class HomePage extends StatelessWidget {
  const HomePage({super.key, required this.onOpenTab, required this.chat});
  final ValueChanged<int> onOpenTab;
  final ChatController chat;

  Future<void> _open(BuildContext context, Feature f) async {
    final app = AppScope.read(context);
    if (app.link != LinkState.online) {
      toast(context, switch (app.link) {
        LinkState.unset => '先到「設定」連上你的電腦',
        LinkState.signedOut => '先到「設定」登入',
        _ => app.simple ? 'Sinco 還在睡，請稍後再試' : '目前連不上伺服器',
      });
    } else if (!f.built) {
      toast(context, '「${f.title}」的手機畫面還沒接上');
    } else if (!app.hasRoute(f.route)) {
      toast(context, '伺服器還沒有「${f.title}」，更新電腦上的 AI-module 後就會解鎖');
    } else if (f.tab != null) {
      onOpenTab(f.tab!);
    } else {
      final tab = await Navigator.of(context).push(MaterialPageRoute<int>(builder: (_) => f.page!(app.api!.baseUri, chat)));
      if (tab != null) onOpenTab(tab);
    }
  }

  @override
  Widget build(BuildContext context) {
    final app = AppScope.of(context);
    final text = Theme.of(context).textTheme;
    final online = app.link == LinkState.online;
    final hour = DateTime.now().hour;
    final greeting = hour < 5 ? '還沒睡？' : hour < 11 ? '早安' : hour < 18 ? '午安' : '晚安';
    return RefreshIndicator(
      onRefresh: app.refresh,
      child: ListView(
        padding: const EdgeInsets.fromLTRB(20, 14, 20, 24),
        children: [
          Row(children: [
            Expanded(child: Align(alignment: Alignment.centerLeft, child: app.simple ? Pill(text: app.account?.name ?? 'Sinco', icon: Icons.person_rounded, onTap: () => onOpenTab(3)) : _LinkChip(onTap: () => onOpenTab(3)))),
            RoundButton(
              icon: Icons.notifications_rounded,
              label: '通知',
              badge: app.unread,
              onTap: () => _showNotifications(context),
            ),
          ]),
          Center(
            child: SincoOrb(
              size: 232,
              mood: switch (app.link) {
                LinkState.online => OrbMood.idle,
                LinkState.connecting => OrbMood.thinking,
                _ => OrbMood.asleep,
              },
              onTap: () => !online && app.simple ? app.refresh() : onOpenTab(online ? 1 : 3),
            ),
          ),
          Rise(
            child: Column(children: [
              Text(switch (app.link) {
                LinkState.online => '$greeting，想做什麼？',
                LinkState.signedOut => '請先登入',
                _ => !app.simple ? '我在等你連線' : app.link == LinkState.offline ? 'Sinco 還在睡' : '正在叫醒 Sinco…',
              }, style: text.headlineMedium, textAlign: TextAlign.center),
              const SizedBox(height: 6),
              Text(
                switch (app.link) {
                  LinkState.online => '點我就能開始聊',
                  LinkState.connecting => app.simple ? '馬上就好' : '正在連線…',
                  LinkState.signedOut => '登入後就能用手機和 Sinco 說話',
                  LinkState.unset => '輸入電腦的網址，就能用手機和 Sinco 說話',
                  LinkState.offline => app.linkError,
                },
                style: text.bodyMedium!.copyWith(color: Hue.dim),
                textAlign: TextAlign.center,
              ),
              if (app.link == LinkState.signedOut) ...[
                const SizedBox(height: 18),
                GelButton(text: '登入', icon: Icons.person_rounded, onTap: () => onOpenTab(3)),
              ],
              if (app.link == LinkState.unset || app.link == LinkState.offline) ...[
                const SizedBox(height: 18),
                GelButton(
                  text: app.link == LinkState.unset ? '連接我的電腦' : app.simple ? '再試一次' : '重新連線',
                  icon: app.link == LinkState.unset ? Icons.link_rounded : Icons.refresh_rounded,
                  onTap: () => app.link == LinkState.unset ? onOpenTab(3) : app.refresh(),
                ),
              ],
            ]),
          ),
          const SizedBox(height: 26),
          LayoutBuilder(builder: (context, box) {
            // 字體放大時改成單欄，避免標題被切掉。
            final columns = MediaQuery.textScalerOf(context).scale(1) > 1.35 ? 1 : (box.maxWidth > 620 ? 4 : 2);
            final width = (box.maxWidth - 12 * (columns - 1)) / columns;
            return Wrap(spacing: 12, runSpacing: 12, children: [
              for (final (i, f) in features.where((f) => !app.simple || !online || app.hasRoute(f.route)).indexed)
                SizedBox(
                  width: width,
                  child: Rise(
                    order: i + 1,
                    child: FeatureTile(
                      feature: f,
                      unlocked: f.built && app.hasRoute(f.route),
                      note: online ? '尚未開放' : f.subtitle,
                      onTap: () => _open(context, f),
                    ),
                  ),
                ),
            ]);
          }),
          if (online && app.usage != null) ...[
            const SizedBox(height: 12),
            Rise(order: 6, child: _StatusPanel(usage: app.usage!, gpu: app.gpu)),
          ],
        ],
      ),
    );
  }

  void _showNotifications(BuildContext context) {
    final app = AppScope.read(context);
    final items = app.notifications;
    app.markNotificationsRead().catchError((_) {});
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      builder: (context) => ConstrainedBox(
        constraints: BoxConstraints(maxHeight: MediaQuery.sizeOf(context).height * .7),
        child: ListView(
          shrinkWrap: true,
          padding: EdgeInsets.fromLTRB(20, 0, 20, 24 + MediaQuery.paddingOf(context).bottom),
          children: [
            Text('通知', style: Theme.of(context).textTheme.titleLarge),
            const SizedBox(height: 12),
            if (items.isEmpty)
              const Padding(
                padding: EdgeInsets.symmetric(vertical: 28),
                child: Text('目前沒有通知', textAlign: TextAlign.center, style: TextStyle(color: Hue.dim)),
              ),
            for (final n in items)
              Padding(
                padding: const EdgeInsets.only(bottom: 10),
                child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Padding(
                    padding: const EdgeInsets.only(top: 7, right: 12),
                    child: Icon(Icons.circle, size: 9, color: n.read ? Hue.line : Theme.of(context).colorScheme.secondary),
                  ),
                  Expanded(
                    child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                      Text(n.message),
                      Text(timeAgo(n.createdAt), style: Theme.of(context).textTheme.bodySmall),
                    ]),
                  ),
                ]),
              ),
          ],
        ),
      ),
    );
  }
}

class _LinkChip extends StatelessWidget {
  const _LinkChip({required this.onTap});
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final link = AppScope.of(context).link;
    final (label, color) = switch (link) {
      LinkState.online => ('已連線', Theme.of(context).colorScheme.primary),
      LinkState.connecting => ('連線中', Theme.of(context).colorScheme.secondary),
      LinkState.offline => ('離線', Hue.danger),
      LinkState.unset => ('尚未設定', Hue.dim),
      LinkState.signedOut => ('還沒登入', Theme.of(context).colorScheme.secondary),
    };
    return Pressable(
      onTap: onTap,
      label: '連線狀態：$label',
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 300),
        padding: const EdgeInsets.symmetric(horizontal: 15, vertical: 11),
        decoration: BoxDecoration(
          color: color.withValues(alpha: .13),
          borderRadius: BorderRadius.circular(18),
        ),
        child: Row(mainAxisSize: MainAxisSize.min, children: [
          Icon(Icons.circle, size: 10, color: color),
          const SizedBox(width: 8),
          Text(label, style: TextStyle(color: color, fontWeight: FontWeight.w700, fontSize: 14)),
        ]),
      ),
    );
  }
}

class FeatureTile extends StatelessWidget {
  const FeatureTile({super.key, required this.feature, required this.unlocked, required this.note, required this.onTap});
  final Feature feature;
  final bool unlocked;

  /// 鎖住時顯示的說明。
  final String note;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final color = unlocked ? feature.color : Hue.dim;
    return Pressable(
      onTap: onTap,
      label: '${feature.title}，${unlocked ? feature.subtitle : '鎖定中，$note'}',
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 450),
        constraints: const BoxConstraints(minHeight: 148),
        padding: const EdgeInsets.all(16),
        decoration: BoxDecoration(
          borderRadius: BorderRadius.circular(24),
          border: Border.all(color: unlocked ? color.withValues(alpha: .38) : Hue.line),
          gradient: LinearGradient(
            begin: Alignment.topLeft,
            end: Alignment.bottomRight,
            colors: [
              Color.alphaBlend(color.withValues(alpha: unlocked ? .24 : .05), Hue.surface),
              Color.alphaBlend(color.withValues(alpha: unlocked ? .05 : 0), Hue.surface),
            ],
          ),
        ),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Row(mainAxisAlignment: MainAxisAlignment.spaceBetween, children: [
            Icon(feature.icon, size: 34, color: color),
            AnimatedSwitcher(
              duration: const Duration(milliseconds: 400),
              transitionBuilder: (c, a) => ScaleTransition(scale: a, child: c),
              child: Icon(unlocked ? Icons.arrow_outward_rounded : Icons.lock_rounded,
                  key: ValueKey(unlocked), size: 19, color: color),
            ),
          ]),
          const SizedBox(height: 22),
          Text(feature.title, style: Theme.of(context).textTheme.titleMedium!.copyWith(color: unlocked ? Hue.text : Hue.dim)),
          const SizedBox(height: 2),
          Text(unlocked ? feature.subtitle : note, style: Theme.of(context).textTheme.bodySmall),
        ]),
      ),
    );
  }
}

class _StatusPanel extends StatelessWidget {
  const _StatusPanel({required this.usage, required this.gpu});
  final Usage usage;
  final GpuInfo? gpu;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final small = Theme.of(context).textTheme.bodySmall!;
    final left = (usage.limit - usage.used).clamp(0, usage.limit);
    final g = gpu;
    return Panel(
      child: Row(children: [
        Ring(
          value: usage.ratio,
          color: usage.ratio > .85 ? Hue.danger : scheme.primary,
          child: Text('${(usage.ratio * 100).round()}%',
              textScaler: TextScaler.noScaling, style: const TextStyle(fontWeight: FontWeight.w800)),
        ),
        const SizedBox(width: 18),
        Expanded(
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text('還能聊 $left 字', style: Theme.of(context).textTheme.titleMedium),
            Text('每 ${usage.windowHours} 小時上限 ${usage.limit} 字', style: small),
            if (g != null) ...[
              const SizedBox(height: 6),
              Text(
                g.available
                    ? [
                        g.name ?? 'GPU',
                        if (g.usedMb != null && g.totalMb != null)
                          '${(g.usedMb! / 1024).toStringAsFixed(1)} / ${(g.totalMb! / 1024).toStringAsFixed(1)} GB',
                        if (g.temperature != null) '${g.temperature}°C',
                      ].join('　')
                    : '伺服器目前用 CPU 運算',
                style: small,
              ),
            ],
          ]),
        ),
      ]),
    );
  }
}
