using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;
using Avalonia.VisualTree;

namespace Sinco.Controls;

public enum OrbMood { Idle, Thinking, Asleep, Listening, Speaking }

/// <summary>
/// Sinco 的樣子：一顆會呼吸、眨眼的液態球，眼睛會跟著滑鼠看。
/// 思考時加速並有光點環繞，離線時變灰、閉上眼睛；聽和說的時候隨音量起伏。
/// </summary>
public sealed class Orb : Control
{
    public static readonly StyledProperty<OrbMood> MoodProperty = AvaloniaProperty.Register<Orb, OrbMood>(nameof(Mood));
    public OrbMood Mood { get => GetValue(MoodProperty); set => SetValue(MoodProperty, value); }

    /// <summary>音量，0 到 1。</summary>
    public static readonly StyledProperty<double> LevelProperty = AvaloniaProperty.Register<Orb, double>(nameof(Level));
    public double Level { get => GetValue(LevelProperty); set => SetValue(LevelProperty, value); }

    static readonly Color Gray = Color.Parse("#5B6B64");
    static readonly Color Bg = Color.Parse("#0D1412");
    static readonly IBrush Eye = new SolidColorBrush(Color.Parse("#0C1713")).ToImmutable();

    double _time, _energy, _awake = 1, _level, _talk;
    TimeSpan? _last;
    bool _queued;
    Vector _look;
    Point? _pointer;
    TopLevel? _top;

    protected override void OnAttachedToVisualTree(VisualTreeAttachmentEventArgs e)
    {
        base.OnAttachedToVisualTree(e);
        _awake = Mood == OrbMood.Asleep ? 0 : 1;
        _top = TopLevel.GetTopLevel(this);
        if (_top is not null) _top.PointerMoved += OnTopPointerMoved;
        _last = null;
        Queue();
    }

    protected override void OnDetachedFromVisualTree(VisualTreeAttachmentEventArgs e)
    {
        base.OnDetachedFromVisualTree(e);
        if (_top is not null) _top.PointerMoved -= OnTopPointerMoved;
        _top = null;
    }

    void OnTopPointerMoved(object? sender, Avalonia.Input.PointerEventArgs e) => _pointer = e.GetPosition(this);

    protected override void OnPropertyChanged(AvaloniaPropertyChangedEventArgs change)
    {
        base.OnPropertyChanged(change);
        if (change.Property == MoodProperty || change.Property == LevelProperty) Queue();
    }

    void Queue()
    {
        if (_queued || _top is null) return;
        _queued = true;
        _top.RequestAnimationFrame(Tick);
    }

    void Tick(TimeSpan now)
    {
        _queued = false;
        if (_top is null) return;
        var dt = Math.Min((now - (_last ?? now)).TotalSeconds, .1);
        _last = now;
        var calm = _top.Classes.Contains("calm");
        var ease = calm ? 1 : 1 - Math.Exp(-dt * 6);
        _energy += ((Mood == OrbMood.Thinking ? 1 : 0) - _energy) * ease;
        _awake += ((Mood == OrbMood.Asleep ? 0 : 1) - _awake) * ease;
        _level += (Level - _level) * (calm ? 1 : 1 - Math.Exp(-dt * 16));
        _talk += ((Mood == OrbMood.Speaking ? 1 : 0) - _talk) * ease;
        if (!calm)
        {
            _time += dt * (1 + 2.6 * _energy);
            var center = new Point(Bounds.Width / 2, Bounds.Height / 2);
            var want = _pointer is { } p && Mood != OrbMood.Asleep ? (Vector)(p - center) : default;
            if (want.Length > 1) want *= Math.Min(1, want.Length / 260) / want.Length;
            _look += (want - _look) * (1 - Math.Exp(-dt * 7));
        }
        InvalidateVisual();
        // 減少動態效果，或視窗最小化時就停下來，不佔用電腦資源
        if (calm) return;
        if (_top is Window { WindowState: WindowState.Minimized })
        {
            Avalonia.Threading.DispatcherTimer.RunOnce(Queue, TimeSpan.FromMilliseconds(500));
            return;
        }
        Queue();
    }

    StreamGeometry Blob(Point c, double r, double wobble, double speed, double phase)
    {
        const int n = 72;
        var a = _time * .55;
        var geometry = new StreamGeometry();
        using var ctx = geometry.Open();
        for (var i = 0; i < n; i++)
        {
            var th = i * 2 * Math.PI / n;
            var d = Math.Sin(3 * th + speed * a + phase) * .5
                + Math.Sin(2 * th - speed * 1.6 * a + phase * 2) * .35
                + Math.Sin(5 * th + speed * 2.3 * a) * .15;
            var k = r * (1 + d * wobble);
            var p = new Point(c.X + Math.Cos(th) * k, c.Y + Math.Sin(th) * k);
            if (i == 0) ctx.BeginFigure(p, true);
            else ctx.LineTo(p);
        }
        ctx.EndFigure(true);
        return geometry;
    }

    static Color A(Color c, double alpha) => new((byte)(Math.Clamp(alpha, 0, 1) * 255), c.R, c.G, c.B);

    Color Resource(string key, Color fallback) =>
        this.TryFindResource(key, out var v) && v is ISolidColorBrush b ? b.Color : fallback;

    public override void Render(DrawingContext context)
    {
        var size = Math.Min(Bounds.Width, Bounds.Height);
        if (size <= 0) return;
        var c = new Point(Bounds.Width / 2, Bounds.Height / 2);
        var r = size * .33 * (1 + Math.Sin(_time * 1.6) * .02);
        var main = App.Mix(Gray, Resource("Accent", Gray), _awake);
        var partner = App.Mix(Gray, Resource("AccentPartner", Gray), _awake);
        var wobble = (.05 + .05 * _energy + .07 * _level) * (.3 + .7 * _awake);

        context.DrawEllipse(new RadialGradientBrush
        {
            GradientStops = { new(A(main, .08 + .34 * _awake), .35), new(A(main, 0), 1) },
        }, null, c, size / 2, size / 2);
        context.DrawGeometry(new SolidColorBrush(A(main, .16)), null, Blob(c, r * (1.17 + .28 * _level), wobble * 1.5, 1, 1.4));
        context.DrawGeometry(new SolidColorBrush(A(partner, .22)), null, Blob(c, r * (1.08 + .15 * _level), wobble * 1.2, 1.2, 3.1));
        var body = Blob(c, r, wobble, .9, 0);
        context.DrawGeometry(new RadialGradientBrush
        {
            Center = new RelativePoint(.32, .26, RelativeUnit.Relative),
            GradientOrigin = new RelativePoint(.32, .26, RelativeUnit.Relative),
            RadiusX = new RelativeScalar(.95, RelativeUnit.Relative),
            RadiusY = new RelativeScalar(.95, RelativeUnit.Relative),
            GradientStops = { new(App.Mix(main, Colors.White, .62), 0), new(main, .42), new(App.Mix(partner, Bg, .15), 1) },
        }, null, body);
        using (context.PushGeometryClip(body))
            context.DrawEllipse(new SolidColorBrush(Colors.White, .26), null, new Point(c.X - r * .3, c.Y - r * .62), r * .48, r * .21);

        // 約每四秒眨一次眼
        var blink = _time % 4.1;
        var open = _awake * (blink < .16 ? Math.Abs(blink - .08) / .08 : 1);
        var gaze = _look * r * .2;
        foreach (var side in new[] { -1, 1 })
        {
            var h = Math.Max(r * .36 * open, r * .06);
            var x = c.X + gaze.X + side * r * .3;
            var y = c.Y + gaze.Y + r * .06;
            context.DrawRectangle(Eye, null, new RoundedRect(new Rect(x - r * .095, y - h / 2, r * .19, h), r * .095));
        }
        if (_talk > .01) // 嘴巴
        {
            var w = r * .3 * _talk;
            var h = r * (.05 + .3 * _level) * _talk;
            context.DrawEllipse(Eye, null, new Point(c.X + gaze.X, c.Y + gaze.Y + r * .42), w / 2, h / 2);
        }
        if (_energy < .01) return;
        for (var i = 0; i < 3; i++)
        {
            var a = _time * 1.1 + i * 2 * Math.PI / 3;
            var front = (Math.Sin(a) + 1) / 2;
            var dot = r * (.045 + .05 * front);
            context.DrawEllipse(new SolidColorBrush(A(partner, _energy * (.35 + .65 * front))), null,
                new Point(c.X + Math.Cos(a) * r * 1.36, c.Y + Math.Sin(a) * r * .5), dot, dot);
        }
    }
}
