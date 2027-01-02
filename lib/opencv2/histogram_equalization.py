"""以 for 迴圈計算 Y/Cb/Cr、Y 直方圖與均衡化；不使用 NumPy。"""
import argparse, csv, json
from pathlib import Path
from PIL import Image

# 圖表中文字型依序嘗試；若第一個字型不存在，Matplotlib 會繼續找下一個。
# axes.unicode_minus=False 可避免部分中文字型把座標軸負號顯示成方框。

def _pyplot(show=False):
    """要畫圖時才載入，省下 matplotlib 與 numpy 的啟動時間。不顯示視窗時改用只存檔的模式，網頁後端才不會跳出視窗卡住。"""
    import matplotlib.pyplot as plt
    if not show:
        plt.switch_backend('Agg')
    plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Microsoft YaHei', 'Noto Sans CJK TC', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    return plt


PROJECT_DIR = Path(__file__).resolve().parents[2]
# 每列依序是(offset, R係數, G係數, B係數)，分別計算 Y亮度、Cb藍色色差、Cr紅色色差。
# 更動係數會改變像素在各通道的亮度／色差；尤其改 Y 係數會連帶改變直方圖與均衡化結果。
# 這組係數是有限範圍公式；任意更改可能造成偏色或亮度失真。
COEFFICIENTS = ((16, 65.738, 129.057, 25.064),
                (128, -37.945, -74.494, 112.439),
                (128, 112.439, -94.154, -18.285))


def byte(value):
    # 加0.5後轉整數，將非負值四捨五入；限制到8-bit灰階範圍0–255。
    # 改成 int(value) 會直接捨去小數，結果通常略暗；不要移除範圍限制。
    return max(0, min(255, int(value + .5)))


def rgb_to_ycbcr(image):
    """練習文件指定的有限範圍公式；各通道以灰階容器呈現。"""
    # 只接受非空RGB；輸出雖是灰階圖片，但Cb/Cr代表色差數值，不是亮度照片。
    if image.mode != 'RGB' or not image.width or not image.height:
        raise ValueError('輸入必須是非空 RGB 圖片')
    channels = [Image.new('L', image.size) for _ in range(3)]
    source, outputs = image.load(), [channel.load() for channel in channels]
    for y in range(image.height):
        for x in range(image.width):
            r, g, b = source[x, y]
            for pixels, (offset, cr, cg, cb) in zip(outputs, COEFFICIENTS):
                pixels[x, y] = byte(offset + (cr*r + cg*g + cb*b) / 256)
    return tuple(channels)


def histogram(image):
    # 建立256個bin，索引0–255各自記錄該灰階值的像素數；輸入須為非空L模式圖片。
    if image.mode != 'L' or not image.width or not image.height:
        raise ValueError('直方圖輸入必須是非空灰階圖片')
    counts, pixels = [0] * 256, image.load()
    for y in range(image.height):
        for x in range(image.width):
            counts[pixels[x, y]] += 1
    return counts


def equalization_table(counts):
    # 將直方圖累加成CDF，再建立256格LUT，讓原灰階值映射到新的0–255亮度。
    if len(counts) != 256 or any(type(n) is not int or n < 0 for n in counts) or not sum(counts):
        raise ValueError('需要256個非負整數bin，且總像素數須大於0')
    cdf, total = [], 0
    for count in counts:
        total += count
        cdf.append(total)
    # CDF中第一個非零值；扣除它可避免最低實際灰階被映射成非零起點。
    first = next(value for value in cdf if value)
    denominator = total - first
    lut = []
    for value in cdf:
        # CDF-min映射：輸出上限255決定對比範圍；調低255會縮窄亮度範圍、通常降低對比。
        # 整數運算採四捨五入；單一灰階時保留原圖，避免除以0。
        mapped = ((value-first)*255*2 + denominator) // (2*denominator) if denominator else len(lut)
        lut.append(max(0, min(255, mapped)))
    return cdf, lut


def apply_table(image, lut):
    # 逐像素查LUT套用映射；自訂LUT可改變亮度效果，但正常均衡化應使用上方計算結果。
    if image.mode != 'L' or len(lut) != 256 or any(type(n) is not int or not 0 <= n <= 255 for n in lut):
        raise ValueError('需要灰階圖片及256個0至255的整數映射值')
    result = Image.new('L', image.size)
    source, output = image.load(), result.load()
    for y in range(image.height):
        for x in range(image.width):
            output[x, y] = lut[source[x, y]]
    return result


def save_histogram(counts, title, path, show=False):
    plt = _pyplot(show)
    # 只影響直方圖圖檔外觀：figsize是英吋尺寸、dpi是解析度；調高dpi通常也會增大檔案。
    fig, axis = plt.subplots(figsize=(8, 4))
    # 256根柱分別代表灰階0–255；width調大柱子較粗，color只改顏色，不改像素統計。
    axis.bar(range(256), counts, width=1, color='#3070b0')
    axis.set(title=title, xlabel='灰階值', ylabel='像素數量', xlim=(0, 255))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    if not show:
        plt.close(fig)


def process(source, directory, show=False):
    plt = _pyplot(show)
    # source是輸入圖片路徑，directory是輸出資料夾；更改它們只改檔案來源／儲存位置。
    source, directory = Path(source).resolve(), Path(directory).resolve()
    with Image.open(source) as image:
        # 解碼後轉成RGB；後續Y/Cb/Cr與均衡化都由本檔手動計算，不使用Pillow內建轉換。
        rgb = image.convert('RGB')
    y, cb, cr = rgb_to_ycbcr(rgb)
    # 全域均衡化：整張圖片共用一份Y直方圖與LUT；暗部可能更清楚，也可能放大雜訊或壓縮局部細節。
    # 這不是CLAHE局部均衡化；離散像素映射也不保證均衡後直方圖完全平坦。
    before = histogram(y)
    cdf, lut = equalization_table(before)
    equalized = apply_table(y, lut)
    after = histogram(equalized)
    directory.mkdir(parents=True, exist_ok=True)
    images = {'Y': y, 'Cb': cb, 'Cr': cr}
    for name, image in images.items():
        image.save(directory / f'{source.stem}_{name}.png')
    save_histogram(before, '均衡化前 Y 通道直方圖', directory / f'{source.stem}_Y_histogram.png', show)
    save_histogram(after, '均衡化後 Y 通道直方圖', directory / f'{source.stem}_Y_equalized_histogram.png', show)
    equalized.save(directory / f'{source.stem}_Y_equalized.png')      # 直接存像素；經過 Matplotlib 會變成別的尺寸
    with (directory / f'{source.stem}_histogram.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(('gray_level', 'before_count', 'cdf_count', 'lut', 'after_count'))
        for level in range(256):
            writer.writerow((level, before[level], cdf[level], lut[level], after[level]))
    # figsize只控制比較圖尺寸，不影響處理結果；bbox_inches/pad_inches控制外圍留白。
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for axis, (title, image, cmap) in zip(axes, (
            ('RGB source', rgb, None), ('Y (limited range)', y, 'gray'),
            ('Y equalized', equalized, 'gray'))):
        axis.imshow(image, cmap=cmap, vmin=0 if cmap else None, vmax=255 if cmap else None)
        axis.set_title(title)
        axis.axis('off')
    fig.tight_layout()
    fig.savefig(directory / f'{source.stem}_comparison.png', dpi=150, bbox_inches='tight')
    report = dict(source=str(source), size=list(rgb.size), pixels=rgb.width*rgb.height,
                  y_range=[next(i for i,n in enumerate(before) if n), max(i for i,n in enumerate(before) if n)],
                  equalized_range=[next(i for i,n in enumerate(after) if n), max(i for i,n in enumerate(after) if n)],
                  mapping='CDF-min; round-half-up; constant images unchanged', coefficients=COEFFICIENTS)
    (directory / f'{source.stem}_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    # show()控制是否開啟圖表視窗；移除它不會改變前面已儲存的圖片、CSV或JSON。
    if show:
        plt.show()
    plt.close('all')        # 不關掉的話，網頁後端每處理一張圖就多佔一份記憶體
    return report


if __name__ == '__main__':
    # source可在命令列指定；未指定時使用專案內的Lenna範例。--output可改輸出資料夾。
    # argparse的type=Path會把命令列文字轉成Path物件，預設路徑則由PROJECT_DIR組成。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', nargs='?', type=Path,
                        default=PROJECT_DIR/'新手大禮包/直方圖均衡化/Lenna_RGB.tif')
    parser.add_argument('--output', type=Path, default=PROJECT_DIR/'output/image-processing/histogram')
    args = parser.parse_args()
    print(json.dumps(process(args.source, args.output, show=True), ensure_ascii=False, indent=2))
