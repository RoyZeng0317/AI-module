using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;
using Avalonia.Media.Imaging;
using Sinco.Core;

namespace Sinco.Controls;

/// <summary>圖片加上辨識框。框線沿著邊長「描」出來，畫完才浮出名稱。</summary>
public sealed class DetectionView : Control
{
    Bitmap? _image;
    DetectionResult? _result;
    IReadOnlyList<Detection> _shown = [];
    TimeSpan? _start;
    double _progress = 1;
    bool _scanning;
    double _scan;
    Detection? _focus;

    public Detection? Focused
    {
        get => _focus;
        set { _focus = value; InvalidateVisual(); }
    }

    public void SetImage(Bitmap? image)
    {
        var old = _image;
        (_image, _result, _shown, _focus) = (image, null, [], null);
        InvalidateVisual();
        old?.Dispose();
    }

    public bool Scanning
    {
        set
        {
            _scanning = value;
            _start = null;
            Animate();
        }
    }

    public void SetResult(DetectionResult result, IReadOnlyList<Detection> shown, bool draw)
    {
        (_result, _shown, _start) = (result, shown, null);
        _progress = draw && TopLevel.GetTopLevel(this)?.Classes.Contains("calm") != true ? 0 : 1;
        Animate();
    }

    void Animate()
    {
        InvalidateVisual();
        if ((_scanning && TopLevel.GetTopLevel(this)?.Classes.Contains("calm") != true) || _progress < 1)
            TopLevel.GetTopLevel(this)?.RequestAnimationFrame(now =>
            {
                _start ??= now;
                var t = (now - _start.Value).TotalSeconds;
                _scan = (1 - Math.Cos(t * 3)) / 2;
                if (!_scanning) _progress = Math.Min(1, t / .9);
                Animate();
            });
    }

    public override void Render(DrawingContext context)
    {
        if (_image is null || Bounds.Width < 1 || Bounds.Height < 1) return;
        var scale = Math.Min(Bounds.Width / _image.Size.Width, Bounds.Height / _image.Size.Height);
        var size = _image.Size * scale;
        var area = new Rect(new Point((Bounds.Width - size.Width) / 2, (Bounds.Height - size.Height) / 2), size);
        var accent = this.TryFindResource("Accent", out var a) && a is ISolidColorBrush b ? b.Color : Colors.White;
        var partner = this.TryFindResource("AccentPartner", out var p) && p is ISolidColorBrush q ? q.Color : Colors.White;
        using var clip = context.PushClip(new RoundedRect(area, 16));
        context.DrawImage(_image, area);
        if (_scanning)
        {
            var band = new Rect(area.X, area.Y + (area.Height + 90) * _scan - 90, area.Width, 90);
            context.FillRectangle(new LinearGradientBrush
            {
                StartPoint = new RelativePoint(0, 0, RelativeUnit.Relative),
                EndPoint = new RelativePoint(0, 1, RelativeUnit.Relative),
                GradientStops = { new(new Color(0, accent.R, accent.G, accent.B), 0), new(new Color(140, accent.R, accent.G, accent.B), .5), new(new Color(0, accent.R, accent.G, accent.B), 1) },
            }, band);
        }
        if (_result is not { Width: > 0, Height: > 0 }) return;
        double sx = area.Width / _result.Width, sy = area.Height / _result.Height;
        for (var i = 0; i < _shown.Count; i++)
        {
            var d = _shown[i];
            if (d.Box.Length < 4) continue;
            var active = _focus is null || _focus == d;
            var brush = new SolidColorBrush(_focus == d ? partner : accent, active ? 1 : .25);
            var rect = new Rect(new Point(area.X + d.Box[0] * sx, area.Y + d.Box[1] * sy), new Point(area.X + d.Box[2] * sx, area.Y + d.Box[3] * sy)).Deflate(1.5);
            if (rect.Width <= 0 || rect.Height <= 0) continue;
            var delay = _shown.Count == 1 ? 0 : .4 * i / (_shown.Count - 1);
            var t = Math.Clamp((_progress - delay) / .6, 0, 1);
            t = t * t * (3 - 2 * t);
            if (t <= 0) continue;
            var width = _focus == d ? 4 : 2.8;
            var length = 2 * (rect.Width + rect.Height) / width; // 虛線長度以線寬為單位
            var pen = new Pen(brush, width, t < 1 ? new DashStyle([length * t, length * 2], 0) : null, PenLineCap.Round);
            context.DrawRectangle(null, pen, new RoundedRect(rect, 9));
            if (t < 1 || !active) continue;
            var label = new FormattedText($"{d.Display} {d.Confidence * 100:0}%", System.Globalization.CultureInfo.CurrentCulture, FlowDirection.LeftToRight,
                new Typeface(GetValue(Avalonia.Controls.Documents.TextElement.FontFamilyProperty), weight: FontWeight.Bold), 13, new SolidColorBrush(Color.Parse("#0C1713")));
            var at = new Point(
                Math.Clamp(rect.X + 6, area.X, Math.Max(area.X, area.Right - label.Width - 14)),
                Math.Clamp(rect.Y + 6, area.Y, Math.Max(area.Y, area.Bottom - label.Height - 6)));
            context.DrawRectangle(brush, null, new RoundedRect(new Rect(at, new Size(label.Width + 14, label.Height + 6)), 8));
            context.DrawText(label, at + new Vector(7, 3));
        }
    }

}
