import math

import torch
import torch.nn as nn

try:
    from .lformer import (
        F_light_prior_estimater,
        L_net,
        N_net,
        OverlapPatchEmbed,
        crossTransformerBlock,
    )
except ImportError:
    from lformer import (
        F_light_prior_estimater,
        L_net,
        N_net,
        OverlapPatchEmbed,
        crossTransformerBlock,
    )


class RGBHVITransform(nn.Module):
    def __init__(self):
        super().__init__()
        self.density_k = nn.Parameter(torch.full([1], 0.2))

    def _rgb_to_hs(self, img: torch.Tensor):
        eps = 1e-8
        r = img[:, 0:1, :, :]
        g = img[:, 1:2, :, :]
        b = img[:, 2:3, :, :]

        value, max_idx = img.max(dim=1, keepdim=True)
        img_min = img.min(dim=1, keepdim=True)[0]
        delta = value - img_min

        hue = torch.zeros_like(value)
        valid = delta > eps

        r_mask = (max_idx == 0) & valid
        g_mask = (max_idx == 1) & valid
        b_mask = (max_idx == 2) & valid

        hue[r_mask] = torch.remainder(((g - b) / (delta + eps))[r_mask], 6.0)
        hue[g_mask] = (((b - r) / (delta + eps)) + 2.0)[g_mask]
        hue[b_mask] = (((r - g) / (delta + eps)) + 4.0)[b_mask]
        hue = hue / 6.0

        saturation = delta / (value + eps)
        saturation[value <= eps] = 0.0
        return hue, saturation

    def _illumination_to_hv(self, hue: torch.Tensor, saturation: torch.Tensor, illum: torch.Tensor):
        eps = 1e-8
        k = torch.clamp(self.density_k, min=0.0).view(1, 1, 1, 1)
        color_sensitive = ((illum * 0.5 * math.pi).sin() + eps).pow(k)
        h = 2.0 * math.pi * hue
        h_cos = torch.cos(h)
        h_sin = torch.sin(h)
        H = color_sensitive * saturation * h_cos
        V = color_sensitive * saturation * h_sin
        return torch.cat([H, V, illum], dim=1)

    def HVIT(self, img: torch.Tensor) -> torch.Tensor:
        hue, saturation = self._rgb_to_hs(img)
        value = img.max(dim=1, keepdim=True)[0]
        return self._illumination_to_hv(hue, saturation, value)

    def HVITWithIllum(self, img: torch.Tensor, illum: torch.Tensor) -> torch.Tensor:
        hue, saturation = self._rgb_to_hs(img)
        illum = torch.clamp(illum, 1e-4, 1.0)
        return self._illumination_to_hv(hue, saturation, illum)

    def PHVIT(self, img: torch.Tensor) -> torch.Tensor:
        eps = 1e-8
        H = torch.clamp(img[:, 0:1, :, :], -1.0, 1.0)
        V = torch.clamp(img[:, 1:2, :, :], -1.0, 1.0)
        I = torch.clamp(img[:, 2:3, :, :], 0.0, 1.0)

        k = torch.clamp(self.density_k, min=0.0).view(1, 1, 1, 1)
        color_sensitive = ((I * 0.5 * math.pi).sin() + eps).pow(k)

        H_norm = torch.clamp(H / (color_sensitive + eps), -1.0, 1.0)
        V_norm = torch.clamp(V / (color_sensitive + eps), -1.0, 1.0)
        h = torch.atan2(V_norm + eps, H_norm + eps) / (2.0 * math.pi)
        h = torch.remainder(h, 1.0)
        s = torch.sqrt(H_norm.pow(2) + V_norm.pow(2) + eps)
        s = torch.clamp(s, 0.0, 1.0)
        v = torch.clamp(I, 0.0, 1.0)

        hi = torch.floor(h * 6.0).long() % 6
        f = h * 6.0 - hi.float()
        p = v * (1.0 - s)
        q = v * (1.0 - f * s)
        t = v * (1.0 - (1.0 - f) * s)

        r = torch.zeros_like(h)
        g = torch.zeros_like(h)
        b = torch.zeros_like(h)

        hi0 = hi == 0
        hi1 = hi == 1
        hi2 = hi == 2
        hi3 = hi == 3
        hi4 = hi == 4
        hi5 = hi == 5

        r[hi0] = v[hi0]
        g[hi0] = t[hi0]
        b[hi0] = p[hi0]

        r[hi1] = q[hi1]
        g[hi1] = v[hi1]
        b[hi1] = p[hi1]

        r[hi2] = p[hi2]
        g[hi2] = v[hi2]
        b[hi2] = t[hi2]

        r[hi3] = p[hi3]
        g[hi3] = q[hi3]
        b[hi3] = v[hi3]

        r[hi4] = t[hi4]
        g[hi4] = p[hi4]
        b[hi4] = v[hi4]

        r[hi5] = v[hi5]
        g[hi5] = p[hi5]
        b[hi5] = q[hi5]

        return torch.cat([r, g, b], dim=1)


class TinyUNet(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, base_ch: int = 3):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)

        self.e_conv1 = nn.Conv2d(in_ch, base_ch, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(base_ch, base_ch, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(base_ch, base_ch, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(base_ch, base_ch, 3, 1, 1, bias=True)

        self.d_conv5 = nn.Conv2d(base_ch * 2, base_ch, 3, 1, 1, bias=True)
        self.d_conv6 = nn.Conv2d(base_ch * 2, base_ch, 3, 1, 1, bias=True)
        self.d_conv7 = nn.Conv2d(base_ch * 2, out_ch, 3, 1, 1, bias=True)

        self.encoder = nn.ModuleList(
            [self.e_conv1, self.e_conv2, self.e_conv3, self.e_conv4]
        )
        self.decoder = nn.ModuleList([self.d_conv5, self.d_conv6, self.d_conv7])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.relu(self.e_conv1(x))
        e2 = self.relu(self.e_conv2(e1))
        e3 = self.relu(self.e_conv3(e2))
        e4 = self.relu(self.e_conv4(e3))

        d1 = self.relu(self.d_conv5(torch.cat([e3, e4], dim=1)))
        d2 = self.relu(self.d_conv6(torch.cat([e2, d1], dim=1)))
        return torch.tanh(self.d_conv7(torch.cat([e1, d2], dim=1)))


class LEnhanceUNet(nn.Module):
    def __init__(self, in_channel: int = 1, factors: int = 5, base_ch: int = 3):
        super().__init__()
        self.factors = factors
        self.unet = TinyUNet(
            in_ch=in_channel,
            out_ch=self.factors + 1,
            base_ch=base_ch,
        )

        self.encoder = self.unet.encoder
        self.decoder = self.unet.decoder
        self.unet.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            m.weight.data.normal_(0.0, 0.04)
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        params = self.unet(input)
        r_list = torch.split(params, 1, dim=1)

        x = input
        for _ in range(5):
            for j in range(self.factors + 1):
                x = x + r_list[j] * (torch.pow(x, 2) - x)
        return torch.clamp(x, 1e-4, 1.0)


class REFNet(nn.Module):
    def __init__(
        self,
        num: int = 64,
        num_heads: int = 1,
        num_blocks: int = 2,
        inp_channels: int = 3,
        out_channels: int = 2,
        ffn_expansion_factor: float = 2.66,
        bias: bool = False,
        layer_norm_type: str = "WithBias",
    ):
        super().__init__()
        self.patch_embed = OverlapPatchEmbed(inp_channels, num)
        self.encoder = nn.Sequential(
            *[
                crossTransformerBlock(
                    dim=num,
                    num_heads=num_heads,
                    ffn_expansion_factor=ffn_expansion_factor,
                    bias=bias,
                    LayerNorm_type=layer_norm_type,
                )
                for _ in range(num_blocks)
            ]
        )
        self.output = nn.Conv2d(num, out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, input: torch.Tensor, fea: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(input)
        x, _ = self.encoder([x, fea])
        out = self.output(x)
        return torch.tanh(out) + input[:, :2, :, :]


class net(nn.Module):
    def __init__(self):
        super(net, self).__init__()
        self.L_net = L_net(num=48)
        self.N_net = N_net(num=64)
        self.illp = F_light_prior_estimater(n_fea_middle=64)
        self.REF_net = REFNet(num=64, inp_channels=3, out_channels=2)
        self.L_enhance_net = LEnhanceUNet(in_channel=1, factors=5, base_ch=3)
        self.hvi = RGBHVITransform()

    def forward(self, input: torch.Tensor):
        x = self.N_net(input)
        y, _ = self.illp(x)

        L = torch.clamp(self.L_net(x), 1e-4, 1.0)
        hvi_low = self.hvi.HVITWithIllum(x, L)
        hv_low = hvi_low[:, :2, :, :]

        hv_enh = self.REF_net(hvi_low, y)
        Len = self.L_enhance_net(L)

        low_recon = self.hvi.PHVIT(hvi_low) #重建出来的低光图
        output_hvi = torch.cat([hv_enh, Len], dim=1)
        I = self.hvi.PHVIT(output_hvi)#反变换

        with torch.no_grad():
            gt1 = torch.clamp(x / (L + 1e-4), 0.0, 1.0)
            gt1_hv = self.hvi.HVITWithIllum(gt1, Len)[:, :2, :, :]

        return L, Len, hv_low, hv_enh, x, low_recon, gt1, gt1_hv, I
