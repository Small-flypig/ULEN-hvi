import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

try:
    from .lformer import L_net
except ImportError:
    from lformer import L_net

# preprocessed
class N_net(nn.Module):
    def __init__(self, num=64):
        super(N_net, self).__init__()
        self.N_net = nn.Sequential(
            #在输入图像的边缘周围添加一圈像素，以处理卷积操作可能导致的边缘信息丢失
            nn.ReflectionPad2d(1),
            nn.Conv2d(3, num, 3, 1, 0),#num是输出通道数量
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(num, num, 3, 1, 0),
            nn.ReLU(),               
            nn.ReflectionPad2d(1),
            nn.Conv2d(num, num, 3, 1, 0),
            nn.ReLU(),               
            nn.ReflectionPad2d(1),
            nn.Conv2d(num, num, 3, 1, 0),            
            nn.ReLU(),   
            nn.ReflectionPad2d(1),
            nn.Conv2d(num, 3, 3, 1, 0),
        )

    def forward(self, input):
        # Predict noise residual instead of the denoised image directly.
        return self.N_net(input)
    
# class N_net(nn.Module):
#     def __init__(self, chan_embed=48):
#         super(N_net, self).__init__()

#         self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)
#         self.conv1 = nn.Conv2d(3, chan_embed, 3, padding=1)
#         self.conv2 = nn.Conv2d(chan_embed, chan_embed, 3, padding=1)
#         self.conv3 = nn.Conv2d(chan_embed, 3, 1)
#         #self.out_act = nn.Sigmoid()

#     def forward(self, x):
#         x = self.act(self.conv1(x))
#         x = self.act(self.conv2(x))
#         x = self.conv3(x)
#         #x = self.out_act(x)
#         return x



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

    def _illumination_to_hv(
        self, hue: torch.Tensor, saturation: torch.Tensor, illum: torch.Tensor
    ) -> torch.Tensor:
        eps = 1e-8
        k = torch.clamp(self.density_k, min=0.0).view(1, 1, 1, 1)
        color_sensitive = ((illum * 0.5 * math.pi).sin() + eps).pow(k)
        h = 2.0 * math.pi * hue
        h_cos = torch.cos(h)
        h_sin = torch.sin(h)
        H = color_sensitive * saturation * h_cos
        V = color_sensitive * saturation * h_sin
        return torch.cat([H, V, illum], dim=1)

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


class LayerNorm(nn.Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(1, keepdim=True)
        var = (x - mean).pow(2).mean(1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class NormDownsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, scale: float = 0.5, use_norm: bool = False):
        super().__init__()
        self.use_norm = use_norm
        self.prelu = nn.PReLU()
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.UpsamplingBilinear2d(scale_factor=scale),
        )
        self.norm = LayerNorm(out_ch) if use_norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.prelu(self.down(x))
        return self.norm(x)


class NormUpsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, scale: int = 2, use_norm: bool = False):
        super().__init__()
        self.use_norm = use_norm
        self.prelu = nn.PReLU()
        self.up_scale = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.UpsamplingBilinear2d(scale_factor=scale),
        )
        self.up = nn.Conv2d(out_ch * 2, out_ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.norm = LayerNorm(out_ch) if use_norm else nn.Identity()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = self.up_scale(x)
        x = torch.cat([x, y], dim=1)
        x = self.prelu(self.up(x))
        return self.norm(x)


class CAB(nn.Module):
    def __init__(self, dim: int, num_heads: int, bias: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(
            dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias
        )
        self.kv = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(
            dim * 2,
            dim * 2,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=dim * 2,
            bias=bias,
        )
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape

        q = self.q_dwconv(self.q(x))
        kv = self.kv_dwconv(self.kv(y))
        k, v = kv.chunk(2, dim=1)

        q = rearrange(q, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        k = rearrange(k, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        v = rearrange(v, "b (head c) h w -> b head c (h w)", head=self.num_heads)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = F.softmax(attn, dim=-1)

        out = attn @ v
        out = rearrange(out, "b head c (h w) -> b (head c) h w", head=self.num_heads, h=h, w=w)
        return self.project_out(out)


class IEL(nn.Module):
    def __init__(self, dim: int, ffn_expansion_factor: float = 2.66, bias: bool = False):
        super().__init__()
        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(
            hidden_features * 2,
            hidden_features * 2,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=hidden_features * 2,
            bias=bias,
        )
        self.dwconv1 = nn.Conv2d(
            hidden_features,
            hidden_features,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=hidden_features,
            bias=bias,
        )
        self.dwconv2 = nn.Conv2d(
            hidden_features,
            hidden_features,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=hidden_features,
            bias=bias,
        )
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)
        self.tanh = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x1 = self.tanh(self.dwconv1(x1)) + x1
        x2 = self.tanh(self.dwconv2(x2)) + x2
        x = x1 * x2
        return self.project_out(x)


class HVLCA(nn.Module):
    def __init__(self, dim: int, num_heads: int, bias: bool = False):
        super().__init__()
        self.norm = LayerNorm(dim)
        self.ffn = CAB(dim, num_heads, bias=bias)
        self.gdfn = IEL(dim, bias=bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x + self.ffn(self.norm(x), self.norm(y))
        x = self.gdfn(self.norm(x))
        return x


class ILCA(nn.Module):
    def __init__(self, dim: int, num_heads: int, bias: bool = False):
        super().__init__()
        self.norm = LayerNorm(dim)
        self.ffn = CAB(dim, num_heads, bias=bias)
        self.gdfn = IEL(dim, bias=bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x + self.ffn(self.norm(x), self.norm(y))
        x = x + self.gdfn(self.norm(x))
        return x


class HVIEnhanceUNet(nn.Module):
    def __init__(
        self,
        channels=(36, 36, 72, 144),
        heads=(1, 2, 4, 8),
        norm: bool = False,
    ):
        super().__init__()

        ch1, ch2, ch3, ch4 = channels
        head1, head2, head3, head4 = heads
        _ = head1  # kept for readability with CIDNet channel/head settings

        self.hv_enc0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(3, ch1, 3, stride=1, padding=0, bias=False),
        )
        self.hv_enc1 = NormDownsample(ch1, ch2, use_norm=norm)
        self.hv_enc2 = NormDownsample(ch2, ch3, use_norm=norm)
        self.hv_enc3 = NormDownsample(ch3, ch4, use_norm=norm)

        self.hv_dec3 = NormUpsample(ch4, ch3, use_norm=norm)
        self.hv_dec2 = NormUpsample(ch3, ch2, use_norm=norm)
        self.hv_dec1 = NormUpsample(ch2, ch1, use_norm=norm)
        self.hv_out = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(ch1, 2, 3, stride=1, padding=0, bias=False),
        )

        self.i_enc0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(1, ch1, 3, stride=1, padding=0, bias=False),
        )
        self.i_enc1 = NormDownsample(ch1, ch2, use_norm=norm)
        self.i_enc2 = NormDownsample(ch2, ch3, use_norm=norm)
        self.i_enc3 = NormDownsample(ch3, ch4, use_norm=norm)

        self.i_dec3 = NormUpsample(ch4, ch3, use_norm=norm)
        self.i_dec2 = NormUpsample(ch3, ch2, use_norm=norm)
        self.i_dec1 = NormUpsample(ch2, ch1, use_norm=norm)
        self.i_out = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(ch1, 1, 3, stride=1, padding=0, bias=False),
        )

        self.hv_lca1 = HVLCA(ch2, head2)
        self.hv_lca2 = HVLCA(ch3, head3)
        self.hv_lca3 = HVLCA(ch4, head4)
        self.hv_lca4 = HVLCA(ch4, head4)
        self.hv_lca5 = HVLCA(ch3, head3)
        self.hv_lca6 = HVLCA(ch2, head2)

        self.i_lca1 = ILCA(ch2, head2)
        self.i_lca2 = ILCA(ch3, head3)
        self.i_lca3 = ILCA(ch4, head4)
        self.i_lca4 = ILCA(ch4, head4)
        self.i_lca5 = ILCA(ch3, head3)
        self.i_lca6 = ILCA(ch2, head2)

    def forward(self, hvi: torch.Tensor):
        illum = hvi[:, 2:3, :, :]

        i0 = self.i_enc0(illum)
        i1 = self.i_enc1(i0)
        hv0 = self.hv_enc0(hvi)
        hv1 = self.hv_enc1(hv0)

        i_skip0 = i0
        hv_skip0 = hv0

        i2 = self.i_lca1(i1, hv1)
        hv2 = self.hv_lca1(hv1, i1)
        i_skip1 = i2
        hv_skip1 = hv2
        i2 = self.i_enc2(i2)
        hv2 = self.hv_enc2(hv2)

        i3 = self.i_lca2(i2, hv2)
        hv3 = self.hv_lca2(hv2, i2)
        i_skip2 = i3
        hv_skip2 = hv3
        i3 = self.i_enc3(i3)
        hv3 = self.hv_enc3(hv3)

        i4 = self.i_lca3(i3, hv3)
        hv4 = self.hv_lca3(hv3, i3)

        i4_next = self.i_lca4(i4, hv4)
        hv4_next = self.hv_lca4(hv4, i4)
        i4 = i4_next
        hv4 = hv4_next

        hv3 = self.hv_dec3(hv4, hv_skip2)
        i3 = self.i_dec3(i4, i_skip2)

        i2 = self.i_lca5(i3, hv3)
        hv2 = self.hv_lca5(hv3, i3)

        hv2 = self.hv_dec2(hv2, hv_skip1)
        i2 = self.i_dec2(i2, i_skip1)

        i1 = self.i_lca6(i2, hv2)
        hv1 = self.hv_lca6(hv2, i2)

        i1 = self.i_dec1(i1, i_skip0)
        hv1 = self.hv_dec1(hv1, hv_skip0)

        i_out = self.i_out(i1)
        hv_out = self.hv_out(hv1)

        enhanced_hvi = torch.cat([hv_out, i_out], dim=1) + hvi
        return enhanced_hvi[:, :2, :, :], enhanced_hvi[:, 2:3, :, :]


class net(nn.Module):
    def __init__(self):
        super().__init__()
        self.L_net = L_net(num=48)
        self.N_net = N_net()
        self.hvi = RGBHVITransform()
        self.hvi_enhance_net = HVIEnhanceUNet(channels=(36, 36, 72, 144), heads=(1, 2, 4, 8))


    def forward(self, input: torch.Tensor):
        noise = self.N_net(input)
        x = torch.clamp(input - noise, 0.0, 1.0)

        L = torch.clamp(self.L_net(x), 1e-4, 1.0)
        hvi_low = self.hvi.HVITWithIllum(x, L)
        hv_low = hvi_low[:, :2, :, :]

        hv_enh, Len = self.hvi_enhance_net(hvi_low)
        Len = torch.clamp(Len, 1e-4, 1.0)

        low_recon = self.hvi.PHVIT(hvi_low)
        output_hvi = torch.cat([hv_enh, Len], dim=1)
        I = self.hvi.PHVIT(output_hvi)

        with torch.no_grad():
            gt1 = torch.clamp(x / (L + 1e-4), 0.0, 1.0)
            gt1_hv = self.hvi.HVITWithIllum(gt1, Len)[:, :2, :, :]

        return L, Len, hv_low, hv_enh, x, low_recon, gt1, gt1_hv, I#光照，增强后光照，hv_low, hv_enh，去噪后input,low_recon, gt1, gt1_hv,最后结果
