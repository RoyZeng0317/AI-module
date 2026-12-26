using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;

namespace Sinco.Controls;

/// <summary>功能方塊：一團光跟著滑鼠在方塊上移動。</summary>
public sealed class GlowTile : Button
{
    readonly RadialGradientBrush _light = new()
    {
        RadiusX = new RelativeScalar(230, RelativeUnit.Absolute),
        RadiusY = new RelativeScalar(230, RelativeUnit.Absolute),
    };
    Color _tint;

    public Color Tint
    {
        get => _tint;
        set
        {
            _tint = value;
            BorderBrush = new SolidColorBrush(value, .38);
            Light(null);
        }
    }

    public GlowTile() => Background = _light;

    void Light(Point? at)
    {
        var surface = Color.Parse("#17211E");
        var center = new RelativePoint(at ?? new Point(0, 0), RelativeUnit.Absolute);
        _light.Center = center;
        _light.GradientOrigin = center;
        _light.GradientStops = [new(App.Mix(surface, _tint, at is null ? .22 : .36), 0), new(App.Mix(surface, _tint, .05), 1)];
    }

    protected override void OnPointerMoved(PointerEventArgs e)
    {
        base.OnPointerMoved(e);
        Light(e.GetPosition(this));
    }

    protected override void OnPointerExited(PointerEventArgs e)
    {
        base.OnPointerExited(e);
        Light(null);
    }
}
