"""Module 1: Stroke-Topology Enhancement Module (STEM).

Implements, from SAFRAN_Research_Approach.docx Section 7:
    S    = Psi(I)                                  stroke-topology map
    F_v  = E_v(I)                                   visual encoder
    F_s  = E_s(S)                                   stroke encoder
    F_0  = phi(W_v F_v + W_s F_s + b_f)              fused feature

Psi is implemented as a "learned gradient-sensitive filter" (the doc's third
suggested option): a depthwise 3x3 conv initialized to Sobel x/y kernels,
followed by a couple of learnable refinement conv layers, so the network
starts from a real edge detector and can adapt it during training.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size, stride=stride,
            padding=kernel_size // 2, groups=groups, bias=False,
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class StrokeTopologyFilter(nn.Module):
    """Psi(.): grayscale -> Sobel-initialized edge response -> learned refinement."""

    def __init__(self, out_channels: int = 8):
        super().__init__()
        sobel = nn.Conv2d(1, 2, kernel_size=3, padding=1, bias=False)
        with torch.no_grad():
            gx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
            gy = gx.t()
            sobel.weight[0, 0] = gx
            sobel.weight[1, 0] = gy
        self.sobel = sobel
        self.refine = nn.Sequential(
            _ConvBNAct(2, 16, 3),
            _ConvBNAct(16, out_channels, 3),
        )

    @staticmethod
    def _to_grayscale(x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1:
            return x
        weights = x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        return (x * weights).sum(dim=1, keepdim=True)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        gray = self._to_grayscale(image)
        edges = self.sobel(gray)
        return self.refine(edges)


class _ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = _ConvBNAct(channels, channels, 3)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.GELU()

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn2(self.conv2(out))
        return self.act(out + x)


class VisualEncoder(nn.Module):
    """E_v(.): stride-4 lightweight CNN backbone over the raw image."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.stem = nn.Sequential(
            _ConvBNAct(in_channels, out_channels // 2, kernel_size=7, stride=2),
            _ConvBNAct(out_channels // 2, out_channels, kernel_size=3, stride=2),
        )
        self.res = _ResBlock(out_channels)

    def forward(self, x):
        return self.res(self.stem(x))


class StrokeEncoder(nn.Module):
    """E_s(.): stride-4 lightweight CNN backbone over the stroke-topology map."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.stem = nn.Sequential(
            _ConvBNAct(in_channels, out_channels // 2, kernel_size=7, stride=2),
            _ConvBNAct(out_channels // 2, out_channels, kernel_size=3, stride=2),
        )
        self.res = _ResBlock(out_channels)

    def forward(self, x):
        return self.res(self.stem(x))


class STEM(nn.Module):
    """Full Stroke-Topology Enhancement Module.

    Returns a dict with:
        fused         F_0, the fused feature map fed to FMPE               [B, d_model, H/4, W/4]
        stroke_map    S,   the raw stroke-topology map (L_stroke target)   [B, stroke_ch, H, W]
        stroke_feat   F_s, the stroke encoder feature (for per-token
                      stroke descriptors used by SARA's R_stroke term)     [B, out_ch, H/4, W/4]
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 64,
                 d_model: int = 128, stroke_channels: int = 8):
        super().__init__()
        self.psi = StrokeTopologyFilter(out_channels=stroke_channels)
        self.visual_encoder = VisualEncoder(in_channels, out_channels)
        self.stroke_encoder = StrokeEncoder(stroke_channels, out_channels)
        self.proj_v = nn.Conv2d(out_channels, d_model, kernel_size=1)
        self.proj_s = nn.Conv2d(out_channels, d_model, kernel_size=1)
        self.bias = nn.Parameter(torch.zeros(1, d_model, 1, 1))
        self.act = nn.GELU()

    def forward(self, image: torch.Tensor) -> dict:
        stroke_map = self.psi(image)
        f_v = self.visual_encoder(image)
        f_s = self.stroke_encoder(stroke_map)

        if f_v.shape[-2:] != f_s.shape[-2:]:
            f_s = F.interpolate(f_s, size=f_v.shape[-2:], mode="bilinear", align_corners=False)

        fused = self.act(self.proj_v(f_v) + self.proj_s(f_s) + self.bias)
        return {"fused": fused, "stroke_map": stroke_map, "stroke_feat": f_s}
