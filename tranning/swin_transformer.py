"""從零實作的 Swin Transformer 骨幹（Liu et al., 2021），不載入任何預訓練權重（Rule 06）。

`swin_detect.py`（物件偵測）與 `swin_handwriting.py`（手寫辨識）共用這一份骨幹。
跟論文版本不同的地方，都是為了手寫文字行（很寬、很扁、每張寬度不同）：

- 視窗可以是長方形（例如 4x16），每個 stage 各自設定。
- 每個 stage 的下採樣倍率可以是 (2,1)：只壓縮高度、保留寬度，CTC 才有足夠的時間步。
- `valid` 遮罩：同一批裡較短的圖右邊是補白，補白不參與注意力，所以一張圖的結果
  不會因為跟誰排在同一批而改變。
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

Pair = tuple[int, int]


@dataclass
class SwinConfig:
    in_channels: int = 3
    patch_size: int = 4
    stem: str = "patch"                           # "patch"：4x4 切塊（原版）；"conv"：3x3 卷積前端；"deep"：完整 CNN；
                                                  # "resdense"：deep 再加 ResNet 與 DenseNet 層
    embed_dim: int = 96
    depths: tuple[int, ...] = (2, 2, 6, 2)
    num_heads: tuple[int, ...] = (3, 6, 12, 24)
    windows: tuple[Pair, ...] = ((7, 7),) * 4
    merges: tuple[Pair, ...] = ((2, 2),) * 3      # 相鄰 stage 之間的下採樣倍率 (高, 寬)
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    drop_path: float = 0.1
    grad_checkpoint: bool = False                 # 用時間換顯存，8GB 顯卡跑大圖時打開

    def __post_init__(self):
        # JSON 讀回來會是 list，統一轉回 tuple
        self.depths, self.num_heads = tuple(self.depths), tuple(self.num_heads)
        self.windows = tuple(tuple(w) for w in self.windows)
        self.merges = tuple(tuple(m) for m in self.merges)
        if self.stem not in ("patch", "conv", "deep", "resdense"):
            raise ValueError(f"stem 只能是 patch、conv、deep 或 resdense，收到 {self.stem!r}")
        if self.stem != "patch" and self.patch_size != 4:
            raise ValueError("CNN 前端固定縮小 4 倍，patch_size 必須是 4")
        n = len(self.depths)
        if not (len(self.num_heads) == len(self.windows) == n and len(self.merges) == n - 1):
            raise ValueError("depths、num_heads、windows 長度要相同，merges 要少一個")
        for i, heads in enumerate(self.num_heads):
            if (self.embed_dim * 2 ** i) % heads:
                raise ValueError(f"stage {i} 的維度 {self.embed_dim * 2 ** i} 不能被 {heads} 個 head 整除")

    @property
    def row_stride(self) -> int:
        """第一個 stage 的高度縮小倍率；寬度一律是 patch_size。"""
        return 16 if self.stem in ("deep", "resdense") else self.patch_size

    @property
    def out_dims(self) -> list[int]:
        return [self.embed_dim * 2 ** i for i in range(len(self.depths))]


def window_partition(x: torch.Tensor, window: Pair) -> torch.Tensor:
    """(B, H, W, C) -> (B * 視窗數, 視窗高 * 視窗寬, C)；H、W 必須是視窗的倍數。"""
    b, h, w, c = x.shape
    wh, ww = window
    x = x.view(b, h // wh, wh, w // ww, ww, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, wh * ww, c)


def window_reverse(windows: torch.Tensor, window: Pair, h: int, w: int) -> torch.Tensor:
    wh, ww = window
    c = windows.shape[-1]
    x = windows.view(-1, h // wh, w // ww, wh, ww, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, h, w, c)


class DropPath(nn.Module):
    """Stochastic depth：訓練時隨機跳過整條殘差分支。"""

    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = 1 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.dim() - 1)).bernoulli_(keep)
        return x * mask / keep


class WindowAttention(nn.Module):
    def __init__(self, dim: int, window: Pair, heads: int, dropout: float):
        super().__init__()
        self.window, self.heads, self.dropout = window, heads, dropout
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        wh, ww = window
        self.bias_table = nn.Parameter(torch.zeros((2 * wh - 1) * (2 * ww - 1), heads))
        nn.init.trunc_normal_(self.bias_table, std=0.02)
        ys, xs = torch.meshgrid(torch.arange(wh), torch.arange(ww), indexing="ij")
        ys, xs = ys.flatten(), xs.flatten()
        index = (ys[:, None] - ys[None] + wh - 1) * (2 * ww - 1) + (xs[:, None] - xs[None] + ww - 1)
        self.register_buffer("bias_index", index, persistent=False)

    def forward(self, x, allowed=None):
        """allowed: (B*nW, N, N) 的 bool，True 代表這一對 token 可以互相看到。"""
        b, n, c = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        mask = self.bias_table[self.bias_index].permute(2, 0, 1).unsqueeze(0).to(q.dtype)
        if allowed is not None:
            mask = mask.masked_fill(~allowed.unsqueeze(1), float("-inf"))
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class SwinBlock(nn.Module):
    def __init__(self, dim: int, window: Pair, heads: int, shifted: bool,
                 mlp_ratio: float, dropout: float, drop_path: float):
        super().__init__()
        self.window, self.shifted = window, shifted
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window, heads, dropout)
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, dim), nn.Dropout(dropout))

    def _allowed(self, valid, h: int, w: int, shift: Pair):
        """哪些 token 可以互看：不能看補白，也不能看 cyclic shift 繞過來的另一側。"""
        wh, ww = self.window
        region = torch.zeros(1, h, w, 1, device=valid.device, dtype=torch.long)
        if shift[0]:
            region[:, h - wh:h - shift[0]] += 1
            region[:, h - shift[0]:] += 2
        if shift[1]:
            region[:, :, w - ww:w - shift[1]] += 3
            region[:, :, w - shift[1]:] += 6
        region = window_partition(region, self.window).squeeze(-1)
        same = region[:, :, None] == region[:, None, :]                         # (nW, N, N)
        keys = window_partition(valid.unsqueeze(-1), self.window).squeeze(-1)   # (B*nW, N)
        allowed = same.repeat(valid.shape[0], 1, 1) & keys[:, None, :]
        # 補白 token 自己看自己，避免整列都是 -inf 時 softmax 變成 NaN
        return allowed | torch.eye(allowed.shape[-1], dtype=torch.bool, device=valid.device)

    def forward(self, x, valid):
        b, h, w, c = x.shape
        wh, ww = self.window
        pad_h, pad_w = -h % wh, -w % ww
        y = F.pad(self.norm1(x), (0, 0, 0, pad_w, 0, pad_h))
        mask = F.pad(valid, (0, pad_w, 0, pad_h), value=False)
        ph, pw = h + pad_h, w + pad_w
        # 高度只有一個視窗時不平移，否則上下兩半反而互相看不到。
        # 寬度一律平移：要不要平移若取決於補白後的寬度，同一張圖換一批就會得到不同結果
        shift = (wh // 2 if self.shifted and ph > wh else 0, ww // 2 if self.shifted else 0)
        if any(shift):
            y = y.roll((-shift[0], -shift[1]), (1, 2))
            mask = mask.roll((-shift[0], -shift[1]), (1, 2))
        allowed = None if not any(shift) and bool(mask.all()) else self._allowed(mask, ph, pw, shift)
        y = self.attn(window_partition(y, self.window), allowed)
        y = window_reverse(y, self.window, ph, pw)
        if any(shift):
            y = y.roll(shift, (1, 2))
        x = x + self.drop_path(y[:, :h, :w])
        return x + self.drop_path(self.mlp(self.norm2(x)))


class PatchMerging(nn.Module):
    def __init__(self, dim: int, stride: Pair):
        super().__init__()
        self.stride = stride
        self.norm = nn.LayerNorm(dim * stride[0] * stride[1])
        self.reduce = nn.Linear(dim * stride[0] * stride[1], dim * 2, bias=False)

    def forward(self, x, valid):
        sh, sw = self.stride
        pad = (0, -x.shape[2] % sw, 0, -x.shape[1] % sh)
        x = F.pad(x, (0, 0) + pad)
        valid = F.pad(valid, pad, value=False)
        b, h, w, c = x.shape
        x = x.view(b, h // sh, sh, w // sw, sw, c).permute(0, 1, 3, 2, 4, 5).reshape(b, h // sh, w // sw, -1)
        valid = valid.view(b, h // sh, sh, w // sw, sw).any(4).any(2)
        return self.reduce(self.norm(x)), valid


class ConvStem(nn.Module):
    """CNN 前端：用重疊的 3x3 卷積看筆畫與轉角，縮小 4 倍後交給 Swin。

    跟 4x4 切塊的輸出形狀完全相同，後面的層不用改。正規化只在通道方向做，
    每層之後把補白欄清成 0，結果才不會因為同一批的補白寬度而改變。
    """

    def __init__(self, in_channels: int, dim: int):
        super().__init__()
        widths, strides = (in_channels, dim // 2, dim // 2, dim), (2, 1, 2)
        self.convs = nn.ModuleList(nn.Conv2d(a, b, 3, s, 1) for a, b, s in zip(widths, widths[1:], strides))
        self.norms = nn.ModuleList(nn.LayerNorm(w) for w in widths[1:])
        self.project = nn.Conv2d(dim, dim, 1)

    def forward(self, x, cols=None):
        """cols: (B,) 每張圖縮小 4 倍後的有效欄數。"""
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            x = F.gelu(norm(conv(x).permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
            if cols is not None:
                limit = cols * (1 if i == len(self.convs) - 1 else 2)
                x = x * (torch.arange(x.shape[-1], device=x.device)[None] < limit[:, None])[:, None, None]
        return self.project(x)


class DeepStem(nn.Module):
    """完整的 CNN 前段（給文字行用）：高度縮 16 倍、寬度縮 4 倍，再交給 Swin 看前後文。

    從零訓練、資料又少時，切塊或淺層卷積的 Swin 會卡在「全部輸出空白」；
    有 BatchNorm 的 CNN 先學會筆畫，CTC 才對得齊。評估時 BatchNorm 用固定的統計值，
    加上每層清掉補白欄，結果同樣不受同一批的其他圖影響。
    """

    POOLS = ((2, 2), (2, 2), (2, 1), (2, 1))

    def __init__(self, in_channels: int, dim: int):
        super().__init__()
        widths = (in_channels, dim // 4, dim // 2, dim, dim)
        self.convs = nn.ModuleList(nn.Conv2d(a, b, 3, 1, 1, bias=False) for a, b in zip(widths, widths[1:]))
        self.norms = nn.ModuleList(nn.BatchNorm2d(w) for w in widths[1:])

    def forward(self, x, cols=None):
        for i, (conv, norm, pool) in enumerate(zip(self.convs, self.norms, self.POOLS)):
            x = F.max_pool2d(F.relu(norm(conv(x))), pool)
            keep = None
            if cols is not None:
                limit = cols * (2 if i == 0 else 1)
                keep = (torch.arange(x.shape[-1], device=x.device)[None] < limit[:, None])[:, None, None]
                x = x * keep
            x = self.extra(i, x, keep)
        return x

    def extra(self, i: int, x, keep):
        return x


def _clear(x, keep):
    """每次卷積後把補白欄清成 0，否則鄰近的補白會慢慢滲進真正的筆畫。"""
    return x if keep is None else x * keep


class ResidualBlock(nn.Module):
    """ResNet 的基本區塊（He et al., 2015）：輸出 = 輸入 + 兩層卷積學到的修正。

    最後一個 BatchNorm 的倍率從 0 開始，剛加進去時輸出等於輸入，所以接在已經訓練好的模型裡
    不會打亂它，再由訓練慢慢學出修正量。
    """

    def __init__(self, dim: int):
        super().__init__()
        self.conv1, self.conv2 = (nn.Conv2d(dim, dim, 3, 1, 1, bias=False) for _ in range(2))
        self.norm1, self.norm2 = nn.BatchNorm2d(dim), nn.BatchNorm2d(dim)
        nn.init.zeros_(self.norm2.weight)

    def forward(self, x, keep=None):
        y = _clear(F.relu(self.norm1(self.conv1(x))), keep)
        return _clear(F.relu(x + self.norm2(self.conv2(y))), keep)


class DenseBlock(nn.Module):
    """DenseNet 的密集區塊（Huang et al., 2017）：每一層都看得到前面所有層的輸出，細筆畫不會越傳越淡。

    最後用 1x1 卷積（DenseNet 的 transition）縮回原本的通道數，再加回輸入；倍率同樣從 0 開始。
    """

    def __init__(self, dim: int, growth: int, layers: int = 4):
        super().__init__()
        widths = [dim + growth * i for i in range(layers + 1)]
        self.norms = nn.ModuleList(nn.BatchNorm2d(w) for w in widths[:-1])
        self.convs = nn.ModuleList(nn.Conv2d(w, growth, 3, 1, 1, bias=False) for w in widths[:-1])
        self.transition = nn.Conv2d(widths[-1], dim, 1, bias=False)
        self.norm = nn.BatchNorm2d(dim)
        nn.init.zeros_(self.norm.weight)

    def forward(self, x, keep=None):
        features = x
        for norm, conv in zip(self.norms, self.convs):
            new = _clear(conv(_clear(F.relu(norm(features)), keep)), keep)
            features = torch.cat([features, new], 1)
        return _clear(F.relu(x + self.norm(self.transition(features))), keep)


class ResDenseStem(DeepStem):
    """DeepStem 每次縮小後接 ResNet 區塊，最後一次縮小之前（高度還有 8 格）再接 DenseNet 區塊。

    原本的層名稱與形狀都不變，`--init-from` 可以直接沿用 deep 訓練好的權重。
    """

    def __init__(self, in_channels: int, dim: int):
        super().__init__(in_channels, dim)
        self.residual = nn.ModuleList(ResidualBlock(w) for w in (dim // 4, dim // 2, dim, dim))
        self.dense = DenseBlock(dim, dim // 4)

    def extra(self, i: int, x, keep):
        x = self.residual[i](x, keep)
        return self.dense(x, keep) if i == 2 else x


class SwinBackbone(nn.Module):
    """輸入 (B, C, H, W)，輸出每個 stage 的特徵圖 (B, dim, h, w)，解析度由大到小。"""

    def __init__(self, cfg: SwinConfig):
        super().__init__()
        self.cfg = cfg
        dims = cfg.out_dims
        stems = {"conv": ConvStem, "deep": DeepStem, "resdense": ResDenseStem}
        self.patch_embed = (stems[cfg.stem](cfg.in_channels, dims[0]) if cfg.stem in stems else
                            nn.Conv2d(cfg.in_channels, dims[0], cfg.patch_size, cfg.patch_size))
        self.patch_norm = nn.LayerNorm(dims[0])
        rates = torch.linspace(0, cfg.drop_path, sum(cfg.depths)).tolist()
        self.stages, self.merges, self.norms = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i, depth in enumerate(cfg.depths):
            self.stages.append(nn.ModuleList(
                SwinBlock(dims[i], cfg.windows[i], cfg.num_heads[i], j % 2 == 1,
                          cfg.mlp_ratio, cfg.dropout, rates.pop(0)) for j in range(depth)))
            self.norms.append(nn.LayerNorm(dims[i]))
            if i < len(cfg.depths) - 1:
                self.merges.append(PatchMerging(dims[i], cfg.merges[i]))
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, images, widths=None) -> list[torch.Tensor]:
        """widths: (B,) 每張圖補白前的實際像素寬度；不給就當作整張都有效。"""
        p = self.cfg.patch_size
        images = F.pad(images, (0, -images.shape[-1] % p, 0, -images.shape[-2] % self.cfg.row_stride))
        cols = None
        if widths is not None:
            cols = torch.div(widths.to(images.device) + p - 1, p, rounding_mode="floor")
        x = self.patch_embed(images, cols) if self.cfg.stem != "patch" else self.patch_embed(images)
        x = self.patch_norm(x.permute(0, 2, 3, 1))
        b, h, w, _ = x.shape
        valid = torch.ones(b, h, w, dtype=torch.bool, device=x.device)
        if cols is not None:
            valid &= (torch.arange(w, device=x.device)[None] < cols[:, None])[:, None, :]
        outputs = []
        for i, blocks in enumerate(self.stages):
            for block in blocks:
                if self.cfg.grad_checkpoint and self.training:
                    x = checkpoint(block, x, valid, use_reentrant=False)
                else:
                    x = block(x, valid)
            outputs.append(self.norms[i](x).permute(0, 3, 1, 2))
            if i < len(self.merges):
                x, valid = self.merges[i](x, valid)
        return outputs
