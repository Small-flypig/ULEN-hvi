import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .lformer import (
        L_net,
        R_net,
        N_net,
        L_enhance_net,
        dct_2d,
        idct_2d,
        low_pass,
        low_pass_and_shuffle,
        high_pass,
    )
except ImportError:
    from lformer import (
        L_net,
        R_net,
        N_net,
        L_enhance_net,
        dct_2d,
        idct_2d,
        low_pass,
        low_pass_and_shuffle,
        high_pass,
    )


class ReflectancePriorEstimator(nn.Module):
    def __init__(self, n_fea_middle: int, n_fea_out: int = 3, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

        self.register_buffer(
            "ycbcr_cb", torch.tensor([-0.168736, -0.331264, 0.5]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "ycbcr_cr", torch.tensor([0.5, -0.418688, -0.081312]).view(1, 3, 1, 1)
        )

        # Original reflectance priors use 16 channels:
        # img(3) + mean_c(1) + frequency priors ff(12).
        # We append Multinex color priors [Cb, Cr, r, g, S], giving 21 channels.
        self.conv1 = nn.Conv2d(21, n_fea_middle, kernel_size=1, bias=True)

        # 64 channels are no longer divisible by 21, so use full-channel mixing here.
        self.depth_conv = nn.Conv2d(
            n_fea_middle,
            n_fea_middle,
            kernel_size=5,
            padding=2,
            bias=True,
            groups=1,
        )
        self.conv2 = nn.Conv2d(n_fea_middle, n_fea_out, kernel_size=1, bias=True)

    def _color_priors(self, img: torch.Tensor) -> torch.Tensor:
        r = img[:, 0:1, :, :]
        g = img[:, 1:2, :, :]
        b = img[:, 2:3, :, :]

        cb = (img * self.ycbcr_cb).sum(dim=1, keepdim=True)
        cr = (img * self.ycbcr_cr).sum(dim=1, keepdim=True)

        denom = (r + g + b).clamp_min(self.eps)
        r_chroma = r / denom
        g_chroma = g / denom

        mx = torch.maximum(r, torch.maximum(g, b))
        mn = torch.minimum(r, torch.minimum(g, b))
        sat = (mx - mn) / mx.clamp_min(self.eps)

        return torch.cat([cb, cr, r_chroma, g_chroma, sat], dim=1)

    def forward(self, img: torch.Tensor):
        _, _, h, w = img.shape
        depth = min(h, w) // 10
        mean_c = img.mean(dim=1, keepdim=True)

        f0 = dct_2d(img, norm="ortho")
        f1 = low_pass(f0, 3 * depth).to(img.device)
        f2 = low_pass_and_shuffle(f0, depth).to(img.device)
        f3 = high_pass(low_pass(f0, 4 * depth), 2 * depth).to(img.device)
        f4 = high_pass(f0, 5 * depth).to(img.device)
        ff = torch.cat([f1, f2, f3, f4], dim=1)
        ff = idct_2d(ff, norm="ortho")

        color_priors = self._color_priors(img)
        prior_input = torch.cat([img, mean_c, ff, color_priors], dim=1)

        x = self.conv1(prior_input)
        prior_fea = self.depth_conv(x)
        prior_map = self.conv2(prior_fea)
        return prior_fea, prior_map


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
        out = torch.tanh(self.d_conv7(torch.cat([e1, d2], dim=1)))
        return out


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
        return x


SAT_WEIGHT_THRESHOLD = 96.0 / 255.0
SAT_BOX_BLUR_RADIUS = 5
SAT_LPF_RADIUS = 9
LOW_SAT_HV_WEIGHT = 1.0
HIGH_SAT_HV_WEIGHT = 0.0
GREEN_G_CHROMA_THRESHOLD = 0.38
GREEN_DOMINANCE_MARGIN = 0.02
GREEN_MIN_INTENSITY = 0.18


def box_blur2d(x, radius=SAT_BOX_BLUR_RADIUS):
    if radius <= 0:
        return x
    kernel_size = radius * 2 + 1
    x = F.pad(x, (radius, radius, radius, radius), mode="replicate")
    return F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=0)


def low_pass_filter2d(x, radius=SAT_LPF_RADIUS):
    if radius <= 0:
        return x
    inner_radius = max(radius // 2, 1)
    return box_blur2d(box_blur2d(x, radius=inner_radius), radius=radius)


def compute_saturation_map(img, eps=1e-8):
    img = torch.clamp(img, 0.0, 1.0)
    max_rgb = torch.max(img, dim=1, keepdim=True)[0]
    min_rgb = torch.min(img, dim=1, keepdim=True)[0]
    sat = (max_rgb - min_rgb) / (max_rgb + eps)
    return torch.where(max_rgb > eps, sat, torch.zeros_like(sat))


def compute_green_rescue_mask(img, g_chroma_threshold=GREEN_G_CHROMA_THRESHOLD, dominance_margin=GREEN_DOMINANCE_MARGIN, min_intensity=GREEN_MIN_INTENSITY, eps=1e-8):
    img = torch.clamp(img, 0.0, 1.0)
    r = img[:, 0:1, :, :]
    g = img[:, 1:2, :, :]
    b = img[:, 2:3, :, :]
    denom = (r + g + b).clamp_min(eps)
    g_chroma = g / denom
    green_region = (
        (g_chroma >= g_chroma_threshold)
        & (g >= r + dominance_margin)
        & (g >= b + dominance_margin)
        & (g >= min_intensity)
    )
    return green_region.to(dtype=img.dtype), g_chroma


def make_saturation_weight_mask(img, threshold=SAT_WEIGHT_THRESHOLD, blur_radius=SAT_BOX_BLUR_RADIUS, low_weight=LOW_SAT_HV_WEIGHT, high_weight=HIGH_SAT_HV_WEIGHT):
    sat = compute_saturation_map(img)
    sat_blur = box_blur2d(sat, radius=blur_radius)
    low_region = (sat_blur < threshold).to(dtype=img.dtype)
    green_rescue_mask, _ = compute_green_rescue_mask(img)
    rescued_green = low_region * green_rescue_mask
    low_region = torch.clamp(low_region - rescued_green, 0.0, 1.0)
    weight = low_region * low_weight + (1.0 - low_region) * high_weight
    return weight.detach(), sat, sat_blur


class RGBHVITransform(nn.Module):
    def __init__(self):
        super().__init__()
        self.density_k = nn.Parameter(torch.full([1], 0.2))

    def rgb_to_hs(self, img):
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

    def HVIT(self, img):
        eps = 1e-8
        hue, saturation = self.rgb_to_hs(img)
        illum = torch.clamp(torch.max(img, dim=1, keepdim=True)[0], 1e-4, 1.0)
        k = torch.clamp(self.density_k, min=0.0).view(1, 1, 1, 1)
        color_sensitive = ((illum * 0.5 * math.pi).sin() + eps).pow(k)
        h = 2.0 * math.pi * hue
        H = color_sensitive * saturation * torch.cos(h)
        V = color_sensitive * saturation * torch.sin(h)
        return torch.cat([H, V, illum], dim=1)

    def PHVIT(self, img):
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
        s = torch.clamp(torch.sqrt(H_norm.pow(2) + V_norm.pow(2) + eps), 0.0, 1.0)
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


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class MultiKernelDWBranch(nn.Module):
    def __init__(self, channels, kernel_size):
        super().__init__()
        self.body = nn.Conv2d(channels, channels, kernel_size=kernel_size, stride=1, padding=kernel_size // 2, groups=channels, bias=True)

    def forward(self, x):
        return self.body(x)


class DarkIRHVDecoderBlock(nn.Module):
    def __init__(self, channels, dw_expand=2, ffn_expand=2, kernels=(1, 3, 5), extra_depth_wise=True):
        super().__init__()
        self.channels = channels
        dw_channels = channels * dw_expand
        ffn_channels = channels * ffn_expand
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, dw_channels, kernel_size=1, stride=1, padding=0, groups=1, bias=True)
        self.extra_conv = nn.Conv2d(dw_channels, dw_channels, kernel_size=3, stride=1, padding=1, groups=channels, bias=True) if extra_depth_wise else nn.Identity()
        self.branches = nn.ModuleList([MultiKernelDWBranch(dw_channels, kernel_size=k) for k in kernels])
        self.sg1 = SimpleGate()
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw_channels // 2, dw_channels // 2, kernel_size=1, stride=1, padding=0, groups=1, bias=True))
        self.conv3 = nn.Conv2d(dw_channels // 2, channels, kernel_size=1, stride=1, padding=0, groups=1, bias=True)
        self.norm2 = LayerNorm2d(channels)
        self.conv4 = nn.Conv2d(channels, ffn_channels, kernel_size=1, stride=1, padding=0, groups=1, bias=True)
        self.sg2 = SimpleGate()
        self.conv5 = nn.Conv2d(ffn_channels // 2, channels, kernel_size=1, stride=1, padding=0, groups=1, bias=True)
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, inp):
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.extra_conv(x)
        branch_sum = 0
        for branch in self.branches:
            branch_sum = branch_sum + branch(x)
        x = self.sg1(branch_sum)
        x = self.sca(x) * x
        x = self.conv3(x)
        y = inp + self.beta * x
        x = self.norm2(y)
        x = self.conv4(x)
        x = self.sg2(x)
        x = self.conv5(x)
        return y + self.gamma * x


class HVWeightedDarkIRRefine(nn.Module):
    def __init__(self, in_ch=7, hidden_ch=24, alpha_init=0.1, kernels=(1, 3, 5)):
        super().__init__()
        self.in_proj = nn.Conv2d(in_ch, hidden_ch, kernel_size=1, stride=1, padding=0, bias=True)
        self.body = DarkIRHVDecoderBlock(hidden_ch, kernels=kernels)
        self.out = nn.Conv2d(hidden_ch, 2, kernel_size=1, stride=1, padding=0, bias=True)
        self.alpha = nn.Parameter(torch.tensor(alpha_init))

    def forward(self, hv_raw, hv_blur, hv_lpf, sat_weight_mask):
        mask = F.interpolate(sat_weight_mask.detach().float(), size=hv_raw.shape[-2:], mode="nearest")
        x = torch.cat([hv_raw, hv_blur, hv_lpf, mask], dim=1)
        x = self.body(self.in_proj(x))
        delta_hv = torch.tanh(self.out(x))
        hv_final = hv_raw + self.alpha * delta_hv * mask
        return hv_final, delta_hv


class net(nn.Module):
    def __init__(self):
        super(net, self).__init__()
        self.L_net = L_net(num=48)
        self.R_net = R_net(num=64)
        self.N_net = N_net(num=64)
        self.illp = ReflectancePriorEstimator(n_fea_middle=64)
        self.L_enhance_net = L_enhance_net(in_channel=1, num=32)
        self.hvi = RGBHVITransform()
        self.hv_refine = HVWeightedDarkIRRefine(in_ch=7, hidden_ch=24)

    def forward(self, input):
        x = self.N_net(input)
        y, _ = self.illp(x)
        L = self.L_net(x)
        R_raw = torch.clamp(self.R_net(x, y), 0.0, 1.0)
        r_hvi = self.hvi.HVIT(R_raw)
        hv_raw = r_hvi[:, :2, :, :]
        sat_weight_mask, _, _ = make_saturation_weight_mask(input)
        hv_blur = box_blur2d(hv_raw, radius=SAT_BOX_BLUR_RADIUS)
        hv_lpf = low_pass_filter2d(hv_raw, radius=SAT_LPF_RADIUS)
        hv_enh, _ = self.hv_refine(hv_raw, hv_blur, hv_lpf, sat_weight_mask)
        R = self.hvi.PHVIT(torch.cat([hv_enh, r_hvi[:, 2:3, :, :]], dim=1))
        alpha = self.L_enhance_net(L)
        el = torch.pow(torch.clamp(L, min=1e-4), alpha)
        I = el * R
        return L, el, R, x, I, hv_raw, hv_enh, sat_weight_mask
