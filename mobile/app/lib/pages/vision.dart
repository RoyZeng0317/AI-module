import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:image_picker/image_picker.dart';
import 'package:material_ui/material_ui.dart';

import '../core/api.dart';
import '../core/app_state.dart';
import '../core/theme.dart';
import '../widgets/buttons.dart';
import '../widgets/common.dart';

class VisionPage extends StatefulWidget {
  const VisionPage({super.key});
  @override
  State<VisionPage> createState() => _VisionPageState();
}

class _VisionPageState extends State<VisionPage> with TickerProviderStateMixin {
  final _picker = ImagePicker();
  late final _draw = AnimationController(vsync: this, duration: const Duration(milliseconds: 900));
  late final _scan = AnimationController(vsync: this, duration: const Duration(milliseconds: 1600));

  Uint8List? _image;
  DetectionResult? _result;
  String? _error;
  bool _busy = false;
  double _threshold = .35;
  int? _focus;

  @override
  void initState() {
    super.initState();
    _recoverLost();
  }

  /// Android 可能在拍照時回收 App；重開後把那張照片拿回來。
  Future<void> _recoverLost() async {
    if (defaultTargetPlatform != TargetPlatform.android) return;
    try {
      final file = (await _picker.retrieveLostData()).file;
      if (file != null && mounted) await _analyze(await file.readAsBytes());
    } on Exception catch (_) {}
  }

  @override
  void dispose() {
    _draw.dispose();
    _scan.dispose();
    super.dispose();
  }

  Future<void> _pick(ImageSource source) async {
    try {
      final file = await _picker.pickImage(source: source, maxWidth: 1600, maxHeight: 1600, imageQuality: 90);
      if (file == null || !mounted) return;
      await _analyze(await file.readAsBytes());
    } on PlatformException catch (e) {
      if (!mounted) return;
      setState(() => _error = e.code.contains('denied')
          ? '沒有${source == ImageSource.camera ? '相機' : '相簿'}權限，請到手機的系統設定開啟'
          : '打不開${source == ImageSource.camera ? '相機' : '相簿'}');
    }
  }

  Future<void> _analyze(Uint8List bytes) async {
    setState(() {
      _image = bytes;
      _result = null;
      _error = null;
      _focus = null;
    });
    final api = AppScope.read(context).api;
    if (api == null) {
      setState(() => _error = '還沒連上伺服器，請先到「設定」輸入網址');
      return;
    }
    setState(() => _busy = true);
    if (!context.calm) _scan.repeat(reverse: true);
    try {
      final result = await api.detect(bytes);
      if (!mounted) return;
      setState(() => _result = result);
      context.calm ? _draw.value = 1 : _draw.forward(from: 0);
    } on ApiException catch (e) {
      if (mounted) setState(() => _error = e.message);
    } finally {
      _scan.stop();
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final scheme = Theme.of(context).colorScheme;
    final simple = AppScope.of(context).simple;
    final shown = [
      for (final d in _result?.items ?? const <Detection>[])
        if (d.confidence >= _threshold) d,
    ];
    return ListView(
      padding: const EdgeInsets.fromLTRB(20, 14, 20, 24),
      children: [
        Text('影像辨識', style: text.titleLarge),
        Text('拍照或選一張圖，Sinco 會框出認得的東西', style: text.bodySmall),
        const SizedBox(height: 16),
        ClipRRect(
          borderRadius: BorderRadius.circular(28),
          child: Container(
            decoration: BoxDecoration(
              color: Hue.surface,
              borderRadius: BorderRadius.circular(28),
              border: Border.all(color: Hue.line),
            ),
            constraints: BoxConstraints(minHeight: 220, maxHeight: math.max(260, MediaQuery.sizeOf(context).height * .52)),
            child: _image == null ? _placeholder() : _photo(shown, scheme),
          ),
        ),
        const SizedBox(height: 14),
        Row(children: [
          Expanded(
            child: GelButton(
              text: _busy ? '辨識中' : '拍照',
              icon: Icons.photo_camera_rounded,
              busy: _busy,
              onTap: () => _pick(ImageSource.camera),
            ),
          ),
          const SizedBox(width: 12),
          Pill(text: '相簿', icon: Icons.photo_library_rounded, onTap: _busy ? null : () => _pick(ImageSource.gallery)),
        ]),
        if (_error != null)
          Padding(
            padding: const EdgeInsets.only(top: 14),
            child: Panel(
              child: Row(children: [
                const Icon(Icons.error_outline_rounded, color: Hue.danger),
                const SizedBox(width: 12),
                Expanded(child: Text(_error!)),
                if (_image != null) Pill(text: '重試', onTap: _busy ? null : () => _analyze(_image!)),
              ]),
            ),
          ),
        if (_result != null) ...[
          const SizedBox(height: 18),
          Text(shown.isEmpty ? '沒有找到認得的東西' : '找到 ${shown.length} 個', style: text.titleMedium),
          if (shown.isEmpty)
            Text(simple || _result!.items.isEmpty ? '換個角度，或讓主體更大、更亮一點再試' : '把門檻調低，可以看到比較沒把握的結果',
                style: text.bodySmall),
          const SizedBox(height: 10),
          Wrap(spacing: 8, runSpacing: 8, children: [
            for (final (i, d) in shown.indexed)
              Pill(
                text: simple ? d.label : '${d.label}  ${(d.confidence * 100).round()}%',
                selected: _focus == i,
                onTap: () => setState(() => _focus = _focus == i ? null : i),
              ),
          ]),
          const SizedBox(height: 10),
          if (!simple) Text('信心門檻 ${(_threshold * 100).round()}%', style: text.bodySmall),
          if (!simple) Slider(
            value: _threshold,
            min: .15,
            max: .9,
            divisions: 15,
            label: '${(_threshold * 100).round()}%',
            onChanged: (v) => setState(() {
              _threshold = v;
              _focus = null;
            }),
          ),
        ],
      ],
    );
  }

  Widget _placeholder() => const Center(
        child: Column(mainAxisSize: MainAxisSize.min, children: [
          Icon(Icons.center_focus_weak_rounded, size: 76, color: Hue.line),
          SizedBox(height: 8),
          Text('還沒有照片', style: TextStyle(color: Hue.dim)),
        ]),
      );

  Widget _photo(List<Detection> shown, ColorScheme scheme) => Center(
        child: Stack(children: [
          Image.memory(
            _image!,
            gaplessPlayback: true,
            semanticLabel: '選擇的照片',
            errorBuilder: (_, _, _) => const Padding(padding: EdgeInsets.all(40), child: Text('這張圖片無法顯示')),
          ),
          if (_busy)
            Positioned.fill(
              child: AnimatedBuilder(
                animation: _scan,
                builder: (_, _) => Align(
                  alignment: Alignment(0, _scan.value * 2 - 1),
                  child: Container(
                    height: 70,
                    decoration: BoxDecoration(
                      gradient: LinearGradient(
                        begin: Alignment.topCenter,
                        end: Alignment.bottomCenter,
                        colors: [
                          scheme.primary.withValues(alpha: 0),
                          scheme.primary.withValues(alpha: .55),
                          scheme.primary.withValues(alpha: 0),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
            ),
          if (_result != null)
            Positioned.fill(
              child: ExcludeSemantics(
                child: AnimatedBuilder(
                  animation: _draw,
                  builder: (_, _) => CustomPaint(
                    painter: BoxPainter(shown, _result!, _draw.value, _focus, scheme.primary, scheme.secondary),
                  ),
                ),
              ),
            ),
        ]),
      );
}

/// 框線沿著邊長「描」出來，畫完才浮出名稱。
class BoxPainter extends CustomPainter {
  BoxPainter(this.items, this.result, this.t, this.focus, this.color, this.focusColor);
  final List<Detection> items;
  final DetectionResult result;
  final double t;
  final int? focus;
  final Color color;
  final Color focusColor;

  @override
  void paint(Canvas canvas, Size size) {
    if (result.width <= 0 || result.height <= 0) return;
    final sx = size.width / result.width, sy = size.height / result.height;
    canvas.clipRect(Offset.zero & size);
    for (final (i, d) in items.indexed) {
      if (d.box.length < 4) continue;
      final active = focus == null || focus == i;
      final c = (focus == i ? focusColor : color).withValues(alpha: active ? 1 : .25);
      final rect = Rect.fromLTRB(d.box[0] * sx, d.box[1] * sy, d.box[2] * sx, d.box[3] * sy).deflate(1.5);
      final start = items.length == 1 ? 0.0 : .4 * i / (items.length - 1);
      final p = Curves.easeInOutCubic.transform(((t - start) / .6).clamp(0, 1));
      final path = Path()..addRRect(RRect.fromRectAndRadius(rect, const Radius.circular(10)));
      for (final m in path.computeMetrics()) {
        canvas.drawPath(
          m.extractPath(0, m.length * p),
          Paint()
            ..style = PaintingStyle.stroke
            ..strokeWidth = focus == i ? 4 : 2.6
            ..strokeCap = StrokeCap.round
            ..color = c,
        );
      }
      if (p < 1 || !active) continue;
      final label = TextPainter(
        text: TextSpan(
          text: ' ${d.label} ',
          style: TextStyle(color: Hue.onAccent, backgroundColor: c, fontSize: 13, fontWeight: FontWeight.w700),
        ),
        textDirection: TextDirection.ltr,
      )..layout(maxWidth: size.width);
      label.paint(
        canvas,
        Offset(
          (rect.left + 6).clamp(0, size.width - label.width),
          (rect.top + 6).clamp(0, size.height - label.height),
        ),
      );
      label.dispose();
    }
  }

  @override
  bool shouldRepaint(BoxPainter old) => true;
}
