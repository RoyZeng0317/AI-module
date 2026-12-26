using Avalonia.Media.Imaging;
using SkiaSharp;

namespace Sinco.Core;

public static class ImageFile
{
    /// <summary>
    /// 解碼圖片並套用 EXIF 方向。手機照片常把方向寫在 EXIF 裡，Avalonia 不會自動轉正，
    /// 但後端的 OpenCV 會，兩邊不一致時框就會畫錯位置。
    /// </summary>
    public static Bitmap Decode(byte[] bytes)
    {
        using var codec = SKCodec.Create(new MemoryStream(bytes)) ?? throw new InvalidDataException();
        var origin = codec.EncodedOrigin;
        if (origin is SKEncodedOrigin.TopLeft or SKEncodedOrigin.Default) return new Bitmap(new MemoryStream(bytes));

        using var source = SKBitmap.Decode(codec) ?? throw new InvalidDataException();
        float w = source.Width, h = source.Height;
        var swap = origin is SKEncodedOrigin.LeftTop or SKEncodedOrigin.RightTop or SKEncodedOrigin.RightBottom or SKEncodedOrigin.LeftBottom;
        using var turned = new SKBitmap(swap ? source.Height : source.Width, swap ? source.Width : source.Height);
        using (var canvas = new SKCanvas(turned))
        {
            // (scaleX, skewX, transX, skewY, scaleY, transY)
            canvas.SetMatrix(origin switch
            {
                SKEncodedOrigin.TopRight => new SKMatrix(-1, 0, w, 0, 1, 0, 0, 0, 1),
                SKEncodedOrigin.BottomRight => new SKMatrix(-1, 0, w, 0, -1, h, 0, 0, 1),
                SKEncodedOrigin.BottomLeft => new SKMatrix(1, 0, 0, 0, -1, h, 0, 0, 1),
                SKEncodedOrigin.LeftTop => new SKMatrix(0, 1, 0, 1, 0, 0, 0, 0, 1),
                SKEncodedOrigin.RightTop => new SKMatrix(0, -1, h, 1, 0, 0, 0, 0, 1),
                SKEncodedOrigin.RightBottom => new SKMatrix(0, -1, h, -1, 0, w, 0, 0, 1),
                _ => new SKMatrix(0, 1, 0, -1, 0, w, 0, 0, 1),
            });
            canvas.DrawBitmap(source, 0, 0);
        }
        using var encoded = turned.Encode(SKEncodedImageFormat.Jpeg, 95);
        return new Bitmap(encoded.AsStream());
    }
}
