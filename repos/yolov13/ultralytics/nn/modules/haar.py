# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Haar 离散小波下采样：把 YOLOv13 里两处 2x2 平均池化换成完整的一层 Haar DWT。

- HyperACEHaar（yaml 第 9 层）：HyperACE 内部的 FuseModule 把 P3 缩到 P4 大小时，用 Haar DWT 代替平均池化。
- DownsampleHaar（yaml 第 11 层）：DownsampleConv 里的平均池化换成 Haar DWT。

平均池化只相当于 Haar 的 LL 子带（LL = 2 x 平均值），另外 3 个子带 LH、HL、HH 被扔掉；这里 4 个子带都送进
后面原有的 1x1 卷积。把 LL 对应的权重设成原权重的一半、LH/HL/HH 对应的权重设成 0，就退回原模型，
所以原模型是新模型的特例。原来的 FuseModule、HyperACE、DownsampleConv 一行没改，基线 yaml 照常可用。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import HyperACE
from .conv import Conv

__all__ = ("HyperACEHaar", "DownsampleHaar")


def haar_dwt(x):
    """一层二维 Haar 离散小波变换（正交归一化），没有可学习参数：(B, C, H, W) -> (B, 4C, H/2, W/2)。

    每个 2x2 小块 [a b; c d]：LL=(a+b+c+d)/2，LH=(a-b+c-d)/2，HL=(a+b-c-d)/2，HH=(a-b-c+d)/2。
    第 i 个输入通道的 4 个子带放在第 4i..4i+3 个输出通道（依次为 LL、LH、HL、HH）。
    变换正交，输出的平方和等于输入的平方和。H 或 W 为奇数时先在下侧、右侧补 0（正常输入不会出现）。
    """
    if x.shape[2] % 2 or x.shape[3] % 2:
        x = F.pad(x, (0, x.shape[3] % 2, 0, x.shape[2] % 2))
    a, b = x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2]
    c, d = x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]
    ll, lh = (a + b + c + d) / 2, (a - b + c - d) / 2
    hl, hh = (a + b - c - d) / 2, (a - b - c + d) / 2
    return torch.stack([ll, lh, hl, hh], dim=2).flatten(1, 2)


class HaarFuseModule(nn.Module):
    """FuseModule 的 Haar 版本：P3 用 Haar DWT（保留 4 个子带）代替 2x2 平均池化缩到 P4 大小，P5 照旧上采样。

    P3 的通道从 c_in 变成 4*c_in，所以 1x1 卷积的输入比原来多 3*c_in：
    N/S 从 4*c_in 变成 7*c_in（N 是 512 -> 896），L/X 从 3*c_in 变成 6*c_in；输出仍是 c_in。
    """

    def __init__(self, c_in, channel_adjust):
        """c_in 是 P4 的通道数；channel_adjust 和 FuseModule 相同（N/S 为 True，L/X 为 False）。"""
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        c_cat = (4 if channel_adjust else 3) * c_in  # 原 FuseModule 拼接后的通道数
        self.conv_out = Conv(c_cat + 3 * c_in, c_in, 1)

    def forward(self, x):
        """x 是 [P3, P4, P5] 三个特征图，输出和 P4 同尺寸、c_in 个通道。"""
        return self.conv_out(torch.cat([haar_dwt(x[0]), x[1], self.upsample(x[2])], dim=1))


class HyperACEHaar(HyperACE):
    """HyperACE 的 Haar 版本：构造参数和 HyperACE 完全相同，只把内部的 FuseModule 换成 HaarFuseModule。"""

    def __init__(self, c1, c2, n=1, num_hyperedges=8, dsc3k=True, shortcut=False, e1=0.5, e2=1, context="both", channel_adjust=True):
        """参数含义见 HyperACE；cv1、cv2、两个 C3AH 超图分支和低阶分支都不变。"""
        super().__init__(c1, c2, n, num_hyperedges, dsc3k, shortcut, e1, e2, context, channel_adjust)
        self.fuse = HaarFuseModule(c1, channel_adjust)


class DownsampleHaar(nn.Module):
    """DownsampleConv 的 Haar 版本：平均池化换成 Haar DWT，后面 1x1 卷积的输入通道变成 4 倍。"""

    def __init__(self, in_channels, channel_adjust=True):
        """参数含义见 DownsampleConv。

        N/S（channel_adjust=True）：和原来一样用带 BN、SiLU 的 Conv，输入 4*c、输出 2*c（N 是 512 -> 256）。
        L/X（channel_adjust=False）：原来池化后直接输出 c 个通道；这里用不带 BN 和激活的 1x1 卷积把 4*c 压回 c，
        这样原模型仍是特例（每个输出通道只在同一输入通道的 LL 上取 1/2）。
        """
        super().__init__()
        if channel_adjust:
            self.channel_adjust = Conv(4 * in_channels, 2 * in_channels, 1)
        else:
            self.channel_adjust = nn.Conv2d(4 * in_channels, in_channels, 1, bias=False)

    def forward(self, x):
        """(B, c, H, W) -> N/S: (B, 2c, H/2, W/2)；L/X: (B, c, H/2, W/2)。"""
        return self.channel_adjust(haar_dwt(x))
