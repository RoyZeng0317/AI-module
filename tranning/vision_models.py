"""影像分類用的進階模型：小資料也能從零訓練的 ViT、殘差＋SE 卷積網路，以及看模型在看哪裡的工具。

全部從隨機初始化開始，不下載任何預訓練權重（Rule 06）。

  - ViT（--arch vit）：原版 ViT 在小資料上從零訓練通常輸給 CNN，因為它沒有「相鄰像素有關」的先天假設。
    這裡用 Lee 等人（2021）的兩個改法補回來：
      * SPT（Shifted Patch Tokenization）：把圖往四個斜角各移半個 patch，和原圖疊在一起再切 patch，
        讓每個 patch 看得到鄰居，等於多了一點卷積的感受野。
      * LSA（Locality Self-Attention）：注意力分數不看自己（對角線遮掉），溫度改成可學習，
        注意力才會集中在少數相關 patch，不會平均攤開。
    另外加 stochastic depth（DropPath），小資料時減少過擬合。
  - ResNet-SE（--arch resnet_se）：殘差連接讓深層網路練得動；SE（Squeeze-and-Excitation）
    依整張圖的內容調整各通道的權重。比 FeatureCNN（三層卷積）更深，但仍只有約 1.2M 參數。
  - gradcam()：卷積網路的 Grad-CAM，畫出決定分類時最重要的區域。
  - attention_rollout()：ViT 用的注意力累乘，畫出 [CLS] 最後看哪些 patch。

兩個模型的最後一層前都有 nn.Dropout，所以 bayesian_utils 的 MC Dropout 信心估計照樣能用。
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from swin_transformer import DropPath


# --- ViT（SPT + LSA）---------------------------------------------------------

class ShiftedPatchTokenizer(nn.Module):
    """原圖＋四個斜角各移半個 patch 的版本疊成 5×C 通道，再切成 patch 並投影。"""

    def __init__(self, in_channels: int, dim: int, patch: int):
        super().__init__()
        self.patch = patch
        self.norm = nn.LayerNorm(5 * in_channels * patch * patch)
        self.proj = nn.Linear(5 * in_channels * patch * patch, dim)

    def forward(self, x):
        s = self.patch // 2
        x = torch.cat([x] + [_shift(x, dy, dx) for dy, dx in ((s, s), (s, -s), (-s, s), (-s, -s))], dim=1)
        x = F.unfold(x, self.patch, stride=self.patch).transpose(1, 2)    # (B, N, 5C·p·p)
        return self.proj(self.norm(x))


def _shift(x, dy: int, dx: int):
    """把圖往 (dy, dx) 平移，空出來的地方補 0，大小不變。"""
    h, w = x.shape[-2:]
    out = torch.zeros_like(x)
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[..., yd, xd] = x[..., ys, xs]
    return out


class LocalitySelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float, locality: bool = True):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.locality = locality
        # LSA 的可學習溫度：初始值等於一般注意力的 1/sqrt(d)，存成 log 確保永遠是正的。
        # 原版 ViT（locality=False）固定是 1/sqrt(d)，不可學習。
        scale = torch.tensor(-0.5 * math.log(self.head_dim))
        if locality:
            self.log_scale = nn.Parameter(scale)
        else:
            self.register_buffer("log_scale", scale)
        self.drop = nn.Dropout(dropout)
        self.keep_attention = False
        self.last_attention = None

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-2, -1)) * self.log_scale.exp()
        if self.locality:
            scores = scores.masked_fill(torch.eye(n, dtype=torch.bool, device=x.device), float("-inf"))
        attention = scores.softmax(-1)
        if self.keep_attention:
            self.last_attention = attention.detach()
        out = (self.drop(attention) @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class ViTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float, dropout: float, drop_path: float, locality: bool):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = LocalitySelfAttention(dim, heads, dropout, locality)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, dim), nn.Dropout(dropout))
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class SmallViT(nn.Module):
    """給小資料集的 ViT。image_size 必須是 patch 的倍數。spt/locality 關掉就是原版 ViT（比較用）。"""

    NO_DECAY = ("cls", "pos")         # 不做 weight decay 的參數名稱

    def __init__(self, num_classes: int, image_size: int = 32, patch: int = 4, dim: int = 192,
                 depth: int = 6, heads: int = 3, mlp_ratio: float = 2.0, dropout: float = 0.1,
                 head_dropout: float = 0.3, drop_path: float = 0.1, in_channels: int = 3,
                 spt: bool = True, locality: bool = True):
        super().__init__()
        if image_size % patch:
            raise ValueError(f"image_size={image_size} 必須是 patch={patch} 的倍數")
        if dim % heads:
            raise ValueError(f"dim={dim} 必須能被 heads={heads} 整除")
        self.image_size, self.patch = image_size, patch
        n = (image_size // patch) ** 2
        if spt:
            self.tokenizer = ShiftedPatchTokenizer(in_channels, dim, patch)
        else:
            self.tokenizer = nn.Sequential(nn.Conv2d(in_channels, dim, patch, stride=patch),
                                           nn.Flatten(2), _Transpose())
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, n + 1, dim))
        rates = torch.linspace(0, drop_path, depth).tolist()        # 越深的層越常被跳過
        self.blocks = nn.ModuleList(ViTBlock(dim, heads, mlp_ratio, dropout, r, locality) for r in rates)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(dim, num_classes))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        if x.shape[-1] != self.image_size or x.shape[-2] != self.image_size:
            raise ValueError(f"ViT 是用 {self.image_size}×{self.image_size} 訓練的，收到 {tuple(x.shape[-2:])}")
        x = self.tokenizer(x)
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], dim=1) + self.pos
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x)[:, 0])


class _Transpose(nn.Module):
    def forward(self, x):
        return x.transpose(1, 2)


# --- ResNet + SE --------------------------------------------------------------

class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, max(8, channels // reduction), 1),
                                nn.ReLU(inplace=True), nn.Conv2d(max(8, channels // reduction), channels, 1),
                                nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)


class SEBasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, drop_path: float):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), SqueezeExcite(cout))
        nn.init.zeros_(self.body[4].weight)       # 一開始殘差分支輸出 0，整個網路接近恆等，比較好練
        self.skip = nn.Identity() if stride == 1 and cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        return F.relu(self.skip(x) + self.drop_path(self.body(x)))


class ResNetSE(nn.Module):
    def __init__(self, num_classes: int, widths=(32, 64, 128, 256), blocks: int = 2,
                 dropout: float = 0.3, drop_path: float = 0.05, in_channels: int = 3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_channels, widths[0], 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        layers, cin = [], widths[0]
        total, i = len(widths) * blocks, 0
        for stage, width in enumerate(widths):
            for b in range(blocks):
                layers.append(SEBasicBlock(cin, width, 2 if stage and b == 0 else 1, drop_path * i / max(1, total - 1)))
                cin, i = width, i + 1
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                        nn.Linear(cin, num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        return self.classifier(self.features(self.stem(x)))


# --- 看模型在看哪裡 -------------------------------------------------------------

def last_conv_layer(model: nn.Module) -> nn.Module:
    """Grad-CAM 預設看最後一個卷積階段（還保留位置資訊、語意也最完整）。"""
    if hasattr(model, "features"):
        return model.features[-1]
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    if not convs:
        raise ValueError("這個模型沒有卷積層，ViT 請用 attention_rollout()")
    return convs[-1]


def gradcam(model: nn.Module, image: torch.Tensor, target: int | None = None,
            layer: nn.Module | None = None) -> tuple[torch.Tensor, int]:
    """回傳 (與輸入同大小、0～1 的熱度圖 H×W, 用來解釋的類別)。image 是 (1, C, H, W)。"""
    layer = layer or last_conv_layer(model)
    saved = {}
    hooks = [layer.register_forward_hook(lambda m, i, o: saved.__setitem__("act", o)),
             layer.register_full_backward_hook(lambda m, gi, go: saved.__setitem__("grad", go[0]))]
    was_training = model.training
    model.eval()
    try:
        image = image.clone().requires_grad_(True)
        logits = model(image)
        target = int(logits.argmax(1)) if target is None else target
        model.zero_grad()
        logits[0, target].backward()
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)
    weights = saved["grad"].mean(dim=(2, 3), keepdim=True)              # 每個通道的重要性
    cam = F.relu((weights * saved["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return (cam / cam.max().clamp_min(1e-8)).detach(), target


def attention_rollout(model: SmallViT, image: torch.Tensor) -> torch.Tensor:
    """Abnar & Zuidema（2020）：把每層的注意力（加上殘差的恆等）乘起來，看 [CLS] 最後從哪些 patch 拿資訊。

    回傳與輸入同大小、0～1 的熱度圖 H×W。
    """
    attns = [b.attn for b in model.blocks]
    was_training = model.training
    model.eval()
    for a in attns:
        a.keep_attention = True
    try:
        with torch.no_grad():
            model(image)
    finally:
        for a in attns:
            a.keep_attention = False
        model.train(was_training)
    n = attns[0].last_attention.shape[-1]
    rollout = torch.eye(n)
    for a in attns:
        layer = a.last_attention[0].mean(0).cpu()             # 各頭平均
        layer = 0.5 * layer + 0.5 * torch.eye(n)             # 殘差連接讓資訊也會原封不動傳下去
        rollout = (layer / layer.sum(-1, keepdim=True)) @ rollout
    side = model.image_size // model.patch
    cls_to_patches = rollout[0, 1:].reshape(1, 1, side, side)
    heat = F.interpolate(cls_to_patches, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    heat = heat - heat.min()
    return heat / heat.max().clamp_min(1e-8)


def default_patch(image_size: int, grid: int = 8) -> int:
    """挑一個能整除 image_size、切出來最接近 grid×grid 的 patch 大小（至少 2，才有東西可以平移）。"""
    divisors = [p for p in range(2, image_size + 1) if image_size % p == 0 and image_size // p >= 2]
    if not divisors:
        raise ValueError(f"image_size={image_size} 找不到合適的 patch，請改用像 32、64、96、224 這種尺寸")
    return min(divisors, key=lambda p: (abs(image_size / p - grid), p))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
