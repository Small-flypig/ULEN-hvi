import math
try:
    from kornia.filters import bilateral_blur
except ImportError:
    bilateral_blur = None
import torch
try:
    import torchvision
except ImportError:
    torchvision = None
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

try:
    from .lformer import L_net, N_net
except ImportError:
    from lformer import L_net, N_net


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

    def illumination_to_hv(self, hue, saturation, illum):
        eps = 1e-8
        k = torch.clamp(self.density_k, min=0.0).view(1, 1, 1, 1)
        color_sensitive = ((illum * 0.5 * math.pi).sin() + eps).pow(k)
        h = 2.0 * math.pi * hue
        h_cos = torch.cos(h)
        h_sin = torch.sin(h)
        H = color_sensitive * saturation * h_cos
        V = color_sensitive * saturation * h_sin
        return torch.cat([H, V, illum], dim=1)

    def HVITWithIllum(self, img, illum):
        hue, saturation = self.rgb_to_hs(img)
        illum = torch.clamp(illum, 1e-4, 1.0)
        return self.illumination_to_hv(hue, saturation, illum)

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


SAT_MASK_THRESHOLD = 84.0 / 255.0
SAT_BOX_BLUR_RADIUS = 5


def box_blur2d(x, radius=SAT_BOX_BLUR_RADIUS):
    if radius <= 0:
        return x
    kernel_size = radius * 2 + 1
    x = F.pad(x, (radius, radius, radius, radius), mode="replicate")
    return F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=0)


def compute_saturation_map(img, eps=1e-8):
    img = torch.clamp(img, 0.0, 1.0)
    max_rgb = torch.max(img, dim=1, keepdim=True)[0]
    min_rgb = torch.min(img, dim=1, keepdim=True)[0]
    sat = (max_rgb - min_rgb) / (max_rgb + eps)
    return torch.where(max_rgb > eps, sat, torch.zeros_like(sat))


def make_low_saturation_mask(img, threshold=SAT_MASK_THRESHOLD, blur_radius=SAT_BOX_BLUR_RADIUS):
    sat = compute_saturation_map(img)
    sat_blur = box_blur2d(sat, radius=blur_radius)
    low_sat_mask = (sat_blur < threshold).to(dtype=img.dtype)
    return low_sat_mask.detach(), sat, sat_blur


class LowSatHVBlurFuse(nn.Module):
    def __init__(self, channels, blur_radius=SAT_BOX_BLUR_RADIUS):
        super().__init__()
        self.blur_radius = blur_radius
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.PReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
        )
        nn.init.zeros_(self.fuse[-1].weight)

    def forward(self, hv_feat, low_sat_mask):
        if low_sat_mask is None:
            return hv_feat
        mask = F.interpolate(low_sat_mask, size=hv_feat.shape[-2:], mode="nearest")
        hv_blur = box_blur2d(hv_feat, radius=self.blur_radius)
        hv_low_sat_blur = hv_feat * (1.0 - mask) + hv_blur * mask
        return hv_feat + self.fuse(torch.cat([hv_feat, hv_low_sat_blur], dim=1))


class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first. 
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with 
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs 
    with shape (batch_size, channels, height, width).
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_first"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class NormDownsample(nn.Module):
    def __init__(self, in_ch, out_ch, scale=0.5, use_norm=False):
        super(NormDownsample, self).__init__()
        self.use_norm = use_norm
        if self.use_norm:
            self.norm = LayerNorm(out_ch)
        self.prelu = nn.PReLU()
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.UpsamplingBilinear2d(scale_factor=scale),
        )

    def forward(self, x):
        x = self.down(x)
        x = self.prelu(x)
        if self.use_norm:
            x = self.norm(x)
            return x
        else:
            return x


class NormUpsample(nn.Module):
    def __init__(self, in_ch, out_ch, scale=2, use_norm=False):
        super(NormUpsample, self).__init__()
        self.use_norm = use_norm
        if self.use_norm:
            self.norm = LayerNorm(out_ch)
        self.prelu = nn.PReLU()
        self.up_scale = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.UpsamplingBilinear2d(scale_factor=scale),
        )
        self.up = nn.Conv2d(out_ch * 2, out_ch, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x, y):
        x = self.up_scale(x)
        x = torch.cat([x, y], dim=1)
        x = self.up(x)
        x = self.prelu(x)
        if self.use_norm:
            return self.norm(x)
        else:
            return x


class CAB(nn.Module):
    def __init__(self, dim, num_heads, bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        self.kv = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(dim * 2, dim * 2, kernel_size=3, stride=1, padding=1, groups=dim * 2, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x, y):
        b, _, h, w = x.shape

        q = self.q_dwconv(self.q(x))#相当于深度可分离卷积反过来，先逐点卷积，再逐深度卷积，# 先用 1×1 卷积从 x 生成 Query，再用 3×3 depth-wise 卷积加入局部信息。
        kv = self.kv_dwconv(self.kv(y))
        k, v = kv.chunk(2, dim=1)#将kv平分为两份，在通道维度

        q = rearrange(q, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        k = rearrange(k, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        v = rearrange(v, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        # 将 q 拆成多头形式，并把空间维 H,W 展平
        # 输入 q: [B, C, H, W]
        # 输出 q: [B, head, C/head, H*W]
        # 这里每个 head 负责一部分通道

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        # 计算注意力矩阵
        # q: [B, head, C/head, H*W]
        # k.transpose(-2, -1): [B, head, H*W, C/head]
        # q @ k^T 后输出: [B, head, C/head, C/head]
        #
        # 注意：这里注意力是在“通道维”上计算，而不是直接在 H*W 空间位置上计算。
        # 这和 Restormer/MDTA 类似，能降低高分辨率图像中的注意力计算量。
        #
        # self.temperature: [head, 1, 1]，对每个 head 的注意力分数进行缩放
        attn = F.softmax(attn, dim=-1)

        out = attn @ v
        out = rearrange(out, "b head c (h w) -> b (head c) h w", head=self.num_heads, h=h, w=w)
        return self.project_out(out)


class IEL(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=2.66, bias=False):
        super().__init__()
        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1, groups=hidden_features * 2, bias=bias)
        self.dwconv1 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, groups=hidden_features, bias=bias)
        self.dwconv2 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, groups=hidden_features, bias=bias)
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x1 = self.tanh(self.dwconv1(x1)) + x1
        x2 = self.tanh(self.dwconv2(x2)) + x2
        x = x1 * x2
        return self.project_out(x)


class HVLCA(nn.Module):
    def __init__(self, dim, num_heads, bias=False):
        super().__init__()
        self.norm = LayerNorm(dim)
        self.ffn = CAB(dim, num_heads, bias=bias)
        self.gdfn = IEL(dim, bias=bias)

    def forward(self, x, y):
        x = x + self.ffn(self.norm(x), self.norm(y))
        x = self.gdfn(self.norm(x))#这里的前馈网络没有残差处理，这样效果会更好吗？如果我加上残差处理会不会好一些，具体我也不知道
        return x


class ILCA(nn.Module):
    def __init__(self, dim, num_heads, bias=False):
        super().__init__()
        self.norm = LayerNorm(dim)
        self.ffn = CAB(dim, num_heads, bias=bias)
        self.gdfn = IEL(dim, bias=bias)

    def forward(self, x, y):
        x = x + self.ffn(self.norm(x), self.norm(y))
        x = x + self.gdfn(self.norm(x))
        return x


class PriorFuseBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.PReLU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
        )

    def forward(self, x):
        return self.block(x)


# class PriorSpatialAttention(nn.Module):
#     # 轻量先验空间注意力模块
#     # 思路参考 CBAM 的 avg/max 空间汇聚和 ESA 的降维-池化-恢复结构
#     # 这里不做传统 self-attention，只用卷积和池化生成空间权重
#     def __init__(self, feat_ch, prior_ch, attn_ch=None):
#         super().__init__()

#         if attn_ch is None:
#             attn_ch = max(feat_ch // 4, 16)

#         self.feat_reduce = nn.Conv2d(feat_ch, attn_ch, kernel_size=1, stride=1, padding=0, bias=True)
#         self.prior_proj = nn.Sequential(
#             nn.Conv2d(prior_ch, attn_ch, kernel_size=1, stride=1, padding=0, bias=True),
#             nn.PReLU(),
#             nn.Conv2d(attn_ch, attn_ch, kernel_size=3, stride=1, padding=1, bias=True),
#         )

#         self.mix_conv = nn.Sequential(
#             nn.Conv2d(attn_ch + 2, attn_ch, kernel_size=3, stride=1, padding=1, bias=True),
#             nn.PReLU(),
#         )
#         self.down = nn.Conv2d(attn_ch, attn_ch, kernel_size=3, stride=2, padding=1, bias=True)
#         self.avg_pool = nn.AvgPool2d(kernel_size=7, stride=3, padding=3)
#         self.max_pool = nn.MaxPool2d(kernel_size=7, stride=3, padding=3)
#         self.context = nn.Sequential(
#             nn.Conv2d(attn_ch * 2, attn_ch, kernel_size=3, stride=1, padding=1, bias=True),
#             nn.PReLU(),
#             nn.Conv2d(attn_ch, attn_ch, kernel_size=3, stride=1, padding=1, bias=True),
#         )
#         self.expand = nn.Conv2d(attn_ch, feat_ch, kernel_size=1, stride=1, padding=0, bias=True)
#         self.alpha = nn.Parameter(torch.zeros(1))

#     def forward(self, feat, prior):
#         # feat:        [B,C,H,W]，当前 I/HV 分支特征
#         # prior:       [B,Cp,H,W]，对应分支使用的先验特征
#         # avg_map:     [B,1,H,W]，沿通道维求均值后的空间提示
#         # max_map:     [B,1,H,W]，沿通道维求最大值后的空间提示
#         # attn:        [B,C,H,W]，生成的空间调制权重
#         # 输出:        [B,C,H,W]，残差式空间注意力增强后的特征
#         h, w = feat.shape[-2:]

#         x = self.feat_reduce(feat)
#         p = self.prior_proj(prior)
#         x = x + p

#         avg_map = torch.mean(x, dim=1, keepdim=True)
#         max_map = torch.max(x, dim=1, keepdim=True)[0]
#         x = self.mix_conv(torch.cat([x, avg_map, max_map], dim=1))

#         x_down = self.down(x)
#         x_avg = self.avg_pool(x_down)
#         x_max = self.max_pool(x_down)
#         x_context = self.context(torch.cat([x_avg, x_max], dim=1))

#         x_context = F.interpolate(x_context, size=x_down.shape[-2:], mode="bilinear", align_corners=False)
#         x_context = x_context + x_down
#         x_context = F.interpolate(x_context, size=(h, w), mode="bilinear", align_corners=False)

#         attn = torch.sigmoid(self.expand(x_context))
#         return feat + self.alpha * feat * attn
class PriorSpatialAttention(nn.Module):  # 定义先验引导的空间注意力模块；in: feat[B,C,H,W], prior[B,Cp,H,W] out: [B,C,H,W]
    # 轻量先验空间注意力模块
    # 思路参考 CBAM 的 avg/max 空间汇聚和 ESA 的降维-池化-恢复结构
    # 这里不做传统 self-attention，只用卷积和池化生成空间权重

    def __init__(self, feat_ch, prior_ch, attn_ch=None):  # 初始化模块；feat_ch=C, prior_ch=Cp, attn_ch=A
        super().__init__()  # 调用父类初始化；无形状变化

        if attn_ch is None:  # 如果没有手动指定注意力中间通道数
            attn_ch = max(feat_ch // 4, 16)  # 设置 A=max(C/4,16)；降低计算量，同时保证最小表达能力

        self.feat_reduce = nn.Conv2d(feat_ch, attn_ch, kernel_size=1, stride=1, padding=0, bias=True)  # in:[B,C,H,W] out:[B,A,H,W]；1×1卷积压缩当前分支特征通道

        self.prior_proj = nn.Sequential(  # 先验特征投影模块；in:[B,Cp,H,W] out:[B,A,H,W]
            nn.Conv2d(prior_ch, attn_ch, kernel_size=1, stride=1, padding=0, bias=True),  # in:[B,Cp,H,W] out:[B,A,H,W]；1×1卷积把先验通道映射到A
            nn.PReLU(),  # in:[B,A,H,W] out:[B,A,H,W]；非线性激活，增强表达能力
            nn.Conv2d(attn_ch, attn_ch, kernel_size=3, stride=1, padding=1, bias=True),  # in:[B,A,H,W] out:[B,A,H,W]；3×3卷积提取局部先验结构
        )

        self.mix_conv = nn.Sequential(  # 融合特征、通道均值图、通道最大图；in:[B,A+2,H,W] out:[B,A,H,W]
            nn.Conv2d(attn_ch + 2, attn_ch, kernel_size=3, stride=1, padding=1, bias=True),  # in:[B,A+2,H,W] out:[B,A,H,W]；融合空间统计提示和特征
            nn.PReLU(),  # in:[B,A,H,W] out:[B,A,H,W]；非线性激活
        )

        self.down = nn.Conv2d(attn_ch, attn_ch, kernel_size=3, stride=2, padding=1, bias=True)  # in:[B,A,H,W] out:[B,A,ceil(H/2),ceil(W/2)]；下采样扩大感受野

        self.avg_pool = nn.AvgPool2d(kernel_size=7, stride=3, padding=3)  # in:[B,A,Hd,Wd] out:[B,A,ceil(Hd/3),ceil(Wd/3)]；空间平均池化，提取平滑上下文

        self.max_pool = nn.MaxPool2d(kernel_size=7, stride=3, padding=3)  # in:[B,A,Hd,Wd] out:[B,A,ceil(Hd/3),ceil(Wd/3)]；空间最大池化，突出强响应区域

        self.context = nn.Sequential(  # 上下文融合模块；in:[B,2A,Hc,Wc] out:[B,A,Hc,Wc]
            nn.Conv2d(attn_ch * 2, attn_ch, kernel_size=3, stride=1, padding=1, bias=True),  # in:[B,2A,Hc,Wc] out:[B,A,Hc,Wc]；融合avg/max池化上下文
            nn.PReLU(),  # in:[B,A,Hc,Wc] out:[B,A,Hc,Wc]；非线性激活
            nn.Conv2d(attn_ch, attn_ch, kernel_size=3, stride=1, padding=1, bias=True),  # in:[B,A,Hc,Wc] out:[B,A,Hc,Wc]；进一步提取上下文特征
        )

        self.expand = nn.Conv2d(attn_ch, feat_ch, kernel_size=1, stride=1, padding=0, bias=True)  # in:[B,A,H,W] out:[B,C,H,W]；把注意力特征恢复到原特征通道数

        self.alpha = nn.Parameter(torch.zeros(1))  # 可学习缩放系数；初始为0，使模块初期等价于恒等映射，训练更稳定

    def forward(self, feat, prior):  # 前向传播；in: feat[B,C,H,W], prior[B,Cp,H,W] out:[B,C,H,W]
        # feat:        [B,C,H,W]，当前 I/HV 分支特征
        # prior:       [B,Cp,H,W]，对应分支使用的先验特征
        # avg_map:     [B,1,H,W]，沿通道维求均值后的空间提示
        # max_map:     [B,1,H,W]，沿通道维求最大值后的空间提示
        # attn:        [B,C,H,W]，生成的空间调制权重
        # 输出:        [B,C,H,W]，残差式空间注意力增强后的特征

        h, w = feat.shape[-2:]  # in: feat[B,C,H,W] out: h=H,w=W；保存原始空间尺寸，后面上采样恢复用

        x = self.feat_reduce(feat)  # in:[B,C,H,W] out:[B,A,H,W]；压缩当前分支特征通道
        p = self.prior_proj(prior)  # in:[B,Cp,H,W] out:[B,A,H,W]；把先验特征映射到同一通道空间
        x = x + p  # in: x[B,A,H,W], p[B,A,H,W] out:[B,A,H,W]；当前特征与先验特征相加融合

        #这部分是通道层面的操作
        avg_map = torch.mean(x, dim=1, keepdim=True)  # in:[B,A,H,W] out:[B,1,H,W]；沿通道维做平均池化，得到整体空间响应
        max_map = torch.max(x, dim=1, keepdim=True)[0]  # in:[B,A,H,W] out:[B,1,H,W]；沿通道维做最大池化，得到最强空间响应
        x = self.mix_conv(torch.cat([x, avg_map, max_map], dim=1))  # in:[B,A+2,H,W] out:[B,A,H,W]；拼接原特征、均值图、最大图并融合

        #这里是空间层面的操作，在低尺度下采样更全局的信息
        x_down = self.down(x)  # in:[B,A,H,W] out:[B,A,Hd,Wd]；stride=2下采样，Hd=ceil(H/2), Wd=ceil(W/2)
        x_avg = self.avg_pool(x_down)  # in:[B,A,Hd,Wd] out:[B,A,Hc,Wc]；7×7空间平均池化，获得低频上下文
        x_max = self.max_pool(x_down)  # in:[B,A,Hd,Wd] out:[B,A,Hc,Wc]；7×7空间最大池化，保留显著响应区域
        x_context = self.context(torch.cat([x_avg, x_max], dim=1))  # in:[B,2A,Hc,Wc] out:[B,A,Hc,Wc]；拼接平均/最大上下文并卷积融合

        x_context = F.interpolate(x_context, size=x_down.shape[-2:], mode="bilinear", align_corners=False)  # in:[B,A,Hc,Wc] out:[B,A,Hd,Wd]；上采样回下采样特征尺寸
        x_context = x_context + x_down  # in: 两者[B,A,Hd,Wd] out:[B,A,Hd,Wd]；上下文特征与局部下采样特征残差融合
        x_context = F.interpolate(x_context, size=(h, w), mode="bilinear", align_corners=False)  # in:[B,A,Hd,Wd] out:[B,A,H,W]；恢复到原始空间尺寸

        attn = torch.sigmoid(self.expand(x_context))  # in:[B,A,H,W] out:[B,C,H,W]；恢复通道后用sigmoid生成0~1的通道级空间注意力权重
        return feat + self.alpha * feat * attn  # in: feat[B,C,H,W], attn[B,C,H,W] out:[B,C,H,W]；残差式注意力增强，alpha控制先验调制强度


class SPADE(nn.Module):
    def __init__(self, param_free_norm_type, ks, norm_nc, label_nc):
        super().__init__()

        if param_free_norm_type == 'instance':
            self.param_free_norm = nn.InstanceNorm2d(norm_nc, affine=False)
        elif param_free_norm_type == 'batch':
            self.param_free_norm = nn.BatchNorm2d(norm_nc, affine=False)
        else:
            raise ValueError('%s is not a recognized param-free norm type in SPADE' % param_free_norm_type)

        nhidden = 128
        pw = ks // 2
        self.mlp_shared = nn.Sequential(
            nn.Conv2d(label_nc, nhidden, kernel_size=ks, padding=pw),
            nn.ReLU()
        )
        self.mlp_gamma = nn.Conv2d(nhidden, norm_nc, kernel_size=ks, padding=pw)
        self.mlp_beta = nn.Conv2d(nhidden, norm_nc, kernel_size=ks, padding=pw)

    def forward(self, x, segmap):
        normalized = self.param_free_norm(x)
        segmap = F.interpolate(segmap, size=x.size()[2:], mode='nearest')
        actv = self.mlp_shared(segmap)
        gamma = self.mlp_gamma(actv)
        beta = self.mlp_beta(actv)
        out = normalized * (1 + gamma) + beta
        return out


def sgemConv(in_channels, out_channels, kernel_size=3, stride=1, dilation=1, bias=True):
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            padding=((kernel_size - 1) // 2) * dilation,
            bias=bias,
        ),
        nn.LeakyReLU(0.1, inplace=True)
    )


class SgemResnetBlock(nn.Module):
    def __init__(self, in_channels, kernel_size, dilation, bias):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=kernel_size,
                stride=1,
                dilation=dilation[0],
                padding=((kernel_size - 1) // 2) * dilation[0],
                bias=bias,
            ),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=kernel_size,
                stride=1,
                dilation=dilation[1],
                padding=((kernel_size - 1) // 2) * dilation[1],
                bias=bias,
            ),
        )

    def forward(self, x):
        out = self.stem(x) + x
        return out


def sgemResnetBlock(in_channels, kernel_size=3, dilation=[1, 1], bias=True):
    return SgemResnetBlock(in_channels, kernel_size, dilation, bias=bias)


def kernel2dConv(feat_in, kernel, ksize):
    channels = feat_in.size(1)
    n, kernels, h, w = kernel.size()
    pad = (ksize - 1) // 2

    feat_in = F.pad(feat_in, (pad, pad, pad, pad), mode="replicate")
    feat_in = feat_in.unfold(2, ksize, 1).unfold(3, ksize, 1)
    feat_in = feat_in.permute(0, 2, 3, 1, 5, 4).contiguous()
    feat_in = feat_in.reshape(n, h, w, channels, -1)

    kernel = kernel.permute(0, 2, 3, 1).reshape(n, h, w, channels, ksize, ksize)
    kernel = kernel.permute(0, 1, 2, 3, 5, 4).reshape(n, h, w, channels, -1)
    feat_out = torch.sum(feat_in * kernel, -1)
    feat_out = feat_out.permute(0, 3, 1, 2).contiguous()
    return feat_out


class SgemResnetBlock2(nn.Module):
    def __init__(self, dim, padding_type, activation=nn.ReLU(True), use_dropout=False):
        super().__init__()
        self.conv_block = self.buildConvBlock(dim, padding_type, activation, use_dropout)

    def buildConvBlock(self, dim, padding_type, activation, use_dropout):
        conv_block = []
        p = 0
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)

        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=p), activation]
        if use_dropout:
            conv_block += [nn.Dropout(0.5)]

        p = 0
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)
        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=p)]

        return nn.Sequential(*conv_block)

    def forward(self, x):
        out = x + self.conv_block(x)
        return out


class GlobalGenerator3(nn.Module):
    def __init__(self, input_nc, output_nc, ngf=32, n_blocks=3, padding_type='reflect'):
        super().__init__()  # 输入: 无; 输出: 初始化模块; 作用: 调用父类构造函数
        activation = nn.ReLU(True)  # 输入: 特征 [B,C,H,W]; 输出: 同形状 [B,C,H,W]; 作用: 定义默认激活函数

        n_downsampling = 2  # 输入: 无; 输出: 标量; 作用: 指定下采样次数
        model1 = [nn.Conv2d(input_nc, ngf, kernel_size=3, stride=1, padding=1), activation]  # 输入: [B,input_nc,H,W]; 输出: [B,ngf,H,W]; 作用: 第一层浅层特征提取
        mult = 2 ** 0  # 输入: 无; 输出: 标量 1; 作用: 当前尺度通道倍率
        model2 = [nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1), activation]  # 输入: [B,ngf,H,W]; 输出: [B,2*ngf,H/2,W/2]; 作用: 第一次下采样编码
        mult = 2 ** 1  # 输入: 无; 输出: 标量 2; 作用: 更新到下一尺度通道倍率
        model3 = [nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1), activation]  # 输入: [B,2*ngf,H/2,W/2]; 输出: [B,4*ngf,H/4,W/4]; 作用: 第二次下采样编码

        model4 = []  # 输入: 无; 输出: 空列表; 作用: 存放瓶颈残差块
        mult = 2 ** n_downsampling  # 输入: 无; 输出: 标量 4; 作用: 瓶颈层通道倍率
        for i in range(n_blocks):
            model4 += [SgemResnetBlock2(ngf * mult, padding_type=padding_type, activation=activation)]  # 输入: [B,4*ngf,H/4,W/4]; 输出: 同形状; 作用: 堆叠瓶颈残差增强块

        self.model1 = nn.Sequential(*model1)  # 输入: [B,input_nc,H,W]; 输出: [B,ngf,H,W]; 作用: 封装第一层编码器
        self.model2 = nn.Sequential(*model2)  # 输入: [B,ngf,H,W]; 输出: [B,2*ngf,H/2,W/2]; 作用: 封装第二层编码器
        self.model3 = nn.Sequential(*model3)  # 输入: [B,2*ngf,H/2,W/2]; 输出: [B,4*ngf,H/4,W/4]; 作用: 封装第三层编码器
        self.model4 = nn.Sequential(*model4)  # 输入: [B,4*ngf,H/4,W/4]; 输出: [B,4*ngf,H/4,W/4]; 作用: 封装瓶颈残差块

        ks_2d = 3  # 输入: 无; 输出: 标量 3; 作用: 动态卷积核大小
        self.ks_2d = ks_2d  # 输入: 无; 输出: 标量 3; 作用: 保存动态卷积核大小供 forward 使用

        mult = 2 ** n_downsampling  # 输入: 无; 输出: 标量 4; 作用: 第一阶段解码所用通道倍率
        self.deconv1 = nn.Conv2d(ngf * mult * 2, int(ngf * mult / 2) * 4, kernel_size=3, stride=1, padding=1)  # 输入: [B,8*ngf,H/4,W/4]; 输出: [B,8*ngf,H/4,W/4]; 作用: 为 PixelShuffle 做通道重排准备
        self.deconv11 = nn.Conv2d(int(ngf * mult / 2), int(ngf * mult / 2), kernel_size=3, stride=1, padding=1)  # 输入: [B,2*ngf,H/2,W/2]; 输出: [B,2*ngf,H/2,W/2]; 作用: 融合第一阶段边缘增强特征

        ch3 = int(ngf * mult / 2)  # 输入: 无; 输出: 通道数 2*ngf; 作用: 第一阶段草图分支特征通道数
        self.conv1_1 = sgemConv(1, ch3, kernel_size=3, stride=1)  # 输入: [B,1,H/2,W/2]; 输出: [B,ch3,H/2,W/2]; 作用: 提取第一阶段 sketch 特征
        self.fac_deblur1 = nn.Sequential(
            sgemConv(ch3, ch3, kernel_size=3),  # 输入: [B,ch3,H/2,W/2]; 输出: [B,ch3,H/2,W/2]; 作用: 进一步编码第一阶段 sketch 特征
            sgemResnetBlock(ch3, kernel_size=3),  # 输入: [B,ch3,H/2,W/2]; 输出: [B,ch3,H/2,W/2]; 作用: 残差增强第一阶段 sketch 特征
            sgemConv(ch3, ch3 * ks_2d ** 2, kernel_size=1),  # 输入: [B,ch3,H/2,W/2]; 输出: [B,ch3*9,H/2,W/2]; 作用: 预测逐像素动态卷积核
        )
        self.norm1 = SPADE('instance', 3, int(ngf * mult / 2), 1)  # 输入: 特征 [B,2*ngf,H/2,W/2] + sketch [B,1,H,W]; 输出: [B,2*ngf,H/2,W/2]; 作用: 用 sketch 调制第一阶段边缘特征

        mult = 2 ** (n_downsampling - 1)  # 输入: 无; 输出: 标量 2; 作用: 第二阶段解码所用通道倍率
        self.deconv2 = nn.Conv2d(ngf * mult * 2, int(ngf * mult / 2) * 4, kernel_size=3, stride=1, padding=1)  # 输入: [B,4*ngf,H/2,W/2]; 输出: [B,4*ngf,H/2,W/2]; 作用: 为第二次 PixelShuffle 做通道重排准备
        self.deconv22 = nn.Conv2d(int(ngf * mult / 2), int(ngf * mult / 2), kernel_size=3, stride=1, padding=1)  # 输入: [B,ngf,H,W]; 输出: [B,ngf,H,W]; 作用: 融合第二阶段边缘增强特征

        ch3 = int(ngf * mult / 2)  # 输入: 无; 输出: 通道数 ngf; 作用: 第二阶段草图分支特征通道数
        self.conv2_1 = sgemConv(1, ch3, kernel_size=3, stride=1)  # 输入: [B,1,H,W]; 输出: [B,ch3,H,W]; 作用: 提取第二阶段 sketch 特征
        self.fac_deblur2 = nn.Sequential(
            sgemConv(ch3, ch3, kernel_size=3),  # 输入: [B,ch3,H,W]; 输出: [B,ch3,H,W]; 作用: 进一步编码第二阶段 sketch 特征
            sgemResnetBlock(ch3, kernel_size=3),  # 输入: [B,ch3,H,W]; 输出: [B,ch3,H,W]; 作用: 残差增强第二阶段 sketch 特征
            sgemConv(ch3, ch3 * ks_2d ** 2, kernel_size=1),  # 输入: [B,ch3,H,W]; 输出: [B,ch3*9,H,W]; 作用: 预测第二阶段逐像素动态卷积核
        )
        self.norm2 = SPADE('instance', 3, int(ngf * mult / 2), 1)  # 输入: 特征 [B,ngf,H,W] + sketch [B,1,H,W]; 输出: [B,ngf,H,W]; 作用: 用 sketch 调制第二阶段边缘特征

        model_tail = []  # 输入: 无; 输出: 空列表; 作用: 存放输出头
        model_tail += [nn.Conv2d(ngf * 2, ngf, kernel_size=3, stride=1, padding=1)]  # 输入: [B,2*ngf,H,W]; 输出: [B,ngf,H,W]; 作用: 融合最终 skip 后特征
        model_tail += [activation, nn.Conv2d(ngf, output_nc, kernel_size=1, padding=0)]  # 输入: [B,ngf,H,W]; 输出: [B,output_nc,H,W]; 作用: 生成最终输出
        self.model_tail = nn.Sequential(*model_tail)  # 输入: [B,2*ngf,H,W]; 输出: [B,output_nc,H,W]; 作用: 封装输出头
        self.pixel_shuffle = nn.PixelShuffle(2)  # 输入: [B,4C,H,W]; 输出: [B,C,2H,2W]; 作用: 通过通道重排完成上采样

    def forward(self, input, sketch):
        feature1 = self.model1(input)  # 输入: input [B,input_nc,H,W]; 输出: [B,ngf,H,W]; 作用: 提取浅层编码特征
        feature2 = self.model2(feature1)  # 输入: [B,ngf,H,W]; 输出: [B,2*ngf,H/2,W/2]; 作用: 第一次下采样编码
        feature3 = self.model3(feature2)  # 输入: [B,2*ngf,H/2,W/2]; 输出: [B,4*ngf,H/4,W/4]; 作用: 第二次下采样编码
        feature4 = self.model4(feature3)  # 输入: [B,4*ngf,H/4,W/4]; 输出: [B,4*ngf,H/4,W/4]; 作用: 瓶颈残差增强
        feature4 = torch.cat([feature4, feature3], dim=1)  # 输入: 两个 [B,4*ngf,H/4,W/4]; 输出: [B,8*ngf,H/4,W/4]; 作用: 拼接瓶颈输出与 skip 特征

        feature = self.deconv1(feature4)  # 输入: [B,8*ngf,H/4,W/4]; 输出: [B,8*ngf,H/4,W/4]; 作用: 调整通道以便上采样
        feature = self.pixel_shuffle(feature)  # 输入: [B,8*ngf,H/4,W/4]; 输出: [B,2*ngf,H/2,W/2]; 作用: 第一次上采样
        feature = nn.ReLU(True)(feature)  # 输入: [B,2*ngf,H/2,W/2]; 输出: 同形状; 作用: 激活第一次上采样后的特征

        height = feature.shape[2]  # 输入: feature [B,2*ngf,H/2,W/2]; 输出: 标量 H/2; 作用: 读取当前特征高度
        width = feature.shape[3]  # 输入: feature [B,2*ngf,H/2,W/2]; 输出: 标量 W/2; 作用: 读取当前特征宽度
        sketch2 = F.interpolate(sketch, size=(height, width))  # 输入: sketch [B,1,H,W]; 输出: [B,1,H/2,W/2]; 作用: 将 sketch 缩放到当前特征分辨率
        sketch_feature = self.conv1_1(sketch2)  # 输入: [B,1,H/2,W/2]; 输出: [B,2*ngf,H/2,W/2]; 作用: 提取第一阶段 sketch 特征
        kernel_deblur = self.fac_deblur1(sketch_feature)  # 输入: [B,2*ngf,H/2,W/2]; 输出: [B,2*ngf*9,H/2,W/2]; 作用: 生成第一阶段动态卷积核

        feature_edge = kernel2dConv(feature, kernel_deblur, self.ks_2d)  # 输入: feature [B,2*ngf,H/2,W/2] + kernel [B,2*ngf*9,H/2,W/2]; 输出: [B,2*ngf,H/2,W/2]; 作用: 动态卷积提取边缘增强特征
        feature_edge = self.norm1(feature_edge, sketch)  # 输入: 特征 [B,2*ngf,H/2,W/2] + sketch [B,1,H,W]; 输出: [B,2*ngf,H/2,W/2]; 作用: 用 sketch 做条件归一化
        feature_edge = self.deconv11(feature_edge)  # 输入: [B,2*ngf,H/2,W/2]; 输出: [B,2*ngf,H/2,W/2]; 作用: 融合边缘增强分支
        feature_edge = nn.ReLU(True)(feature_edge)  # 输入: [B,2*ngf,H/2,W/2]; 输出: 同形状; 作用: 激活边缘增强特征
        feature = feature + feature_edge  # 输入: 两个 [B,2*ngf,H/2,W/2]; 输出: [B,2*ngf,H/2,W/2]; 作用: 残差式注入边缘增强信息
        feature = torch.cat([feature, feature2], dim=1)  # 输入: [B,2*ngf,H/2,W/2] 和 skip [B,2*ngf,H/2,W/2]; 输出: [B,4*ngf,H/2,W/2]; 作用: 拼接第一层 skip 特征

        feature = self.deconv2(feature)  # 输入: [B,4*ngf,H/2,W/2]; 输出: [B,4*ngf,H/2,W/2]; 作用: 调整通道以便第二次上采样
        feature = self.pixel_shuffle(feature)  # 输入: [B,4*ngf,H/2,W/2]; 输出: [B,ngf,H,W]; 作用: 第二次上采样恢复原分辨率
        feature = nn.ReLU(True)(feature)  # 输入: [B,ngf,H,W]; 输出: 同形状; 作用: 激活第二次上采样后的特征

        height = feature.shape[2]  # 输入: feature [B,ngf,H,W]; 输出: 标量 H; 作用: 读取当前特征高度
        width = feature.shape[3]  # 输入: feature [B,ngf,H,W]; 输出: 标量 W; 作用: 读取当前特征宽度
        sketch2 = F.interpolate(sketch, size=(height, width))  # 输入: sketch [B,1,H,W]; 输出: [B,1,H,W]; 作用: 对齐到当前分辨率
        sketch_feature = self.conv2_1(sketch2)  # 输入: [B,1,H,W]; 输出: [B,ngf,H,W]; 作用: 提取第二阶段 sketch 特征
        kernel_deblur = self.fac_deblur2(sketch_feature)  # 输入: [B,ngf,H,W]; 输出: [B,ngf*9,H,W]; 作用: 生成第二阶段动态卷积核

        feature_edge = kernel2dConv(feature, kernel_deblur, self.ks_2d)  # 输入: feature [B,ngf,H,W] + kernel [B,ngf*9,H,W]; 输出: [B,ngf,H,W]; 作用: 动态卷积提取第二阶段边缘增强特征
        feature_edge = self.norm2(feature_edge, sketch)  # 输入: 特征 [B,ngf,H,W] + sketch [B,1,H,W]; 输出: [B,ngf,H,W]; 作用: 用 sketch 做第二阶段条件归一化
        feature_edge = self.deconv22(feature_edge)  # 输入: [B,ngf,H,W]; 输出: [B,ngf,H,W]; 作用: 融合第二阶段边缘增强分支
        feature_edge = nn.ReLU(True)(feature_edge)  # 输入: [B,ngf,H,W]; 输出: 同形状; 作用: 激活第二阶段边缘增强特征
        feature = feature + feature_edge  # 输入: 两个 [B,ngf,H,W]; 输出: [B,ngf,H,W]; 作用: 残差式注入第二阶段边缘信息
        feature = torch.cat([feature, feature1], dim=1)  # 输入: [B,ngf,H,W] 和 skip [B,ngf,H,W]; 输出: [B,2*ngf,H,W]; 作用: 拼接浅层 skip 特征

        return self.model_tail(feature)  # 输入: [B,2*ngf,H,W]; 输出: [B,output_nc,H,W]; 作用: 生成最终输出结果


class StructurePriorRefinement(nn.Module):
    def __init__(self):
        super().__init__()
        self.structure_fuse = nn.Sequential(
            nn.Conv2d(2, 8, 3, padding=1, bias=True),
            nn.ReLU(),
            nn.Conv2d(8, 1, 3, padding=1, bias=True),
        )
        self.refinement2 = GlobalGenerator3(input_nc=2, output_nc=2, ngf=32, n_blocks=3)

    def forward(self, gradient, w_prior):
        # gradient:            [B,1,H,W]，结构梯度先验
        # w_prior:             [B,1,H,W]，W 结构先验
        # structure_prior:     [B,2,H,W]，两个结构先验按通道拼接
        # structure_guide:     [B,1,H,W]，两个结构先验先做一步小卷积融合后的引导图
        # structure_delta:     [B,2,H,W]，动态卷积增强分支预测的结构残差
        # structure_enhanced:  [B,2,H,W]，增量式增强后的结构先验
        structure_prior = torch.cat([gradient, w_prior], dim=1)#按通道维度拼接
        #torchvision.utils.save_image(gradient.detach().cpu(), "/data_share/zhh/ULEN/prior/gradient.png", normalize=True)
        #torchvision.utils.save_image(w_prior.detach().cpu(), "/data_share/zhh/ULEN/prior/w_prior.png", normalize=True)
        structure_guide = self.structure_fuse(structure_prior)#用简单的卷积网络融合
        #torchvision.utils.save_image(structure_guide.detach().cpu(), "/data_share/zhh/ULEN/prior/structure_guide.png", normalize=True)
        structure_delta = self.refinement2(structure_prior, structure_guide)#用融合的先验信息对先验进行自适应增强
        structure_enhanced = structure_prior + structure_delta#残差连接
        gradient_enhanced, w_prior_enhanced = torch.chunk(structure_enhanced, 2, dim=1)#分开
        return gradient_enhanced, w_prior_enhanced, structure_guide


def computeGradientPrior(image):
    # image: [B,3,H,W]
    gray = 0.299 * image[:, 0:1, :, :] + 0.587 * image[:, 1:2, :, :] + 0.114 * image[:, 2:3, :, :]
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=image.dtype, device=image.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=image.dtype, device=image.device).view(1, 1, 3, 3)
    grad_x = F.conv2d(gray, sobel_x, padding=1)
    grad_y = F.conv2d(gray, sobel_y, padding=1)
    gradient = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
    return gradient


def gaussianBasisFilters(scale, device, dtype, k=3):
    std = torch.pow(torch.tensor(2.0, dtype=dtype, device=device), scale)
    filtersize = torch.ceil(k * std + 0.5)
    x = torch.arange(start=-filtersize.item(), end=filtersize.item() + 1, dtype=dtype, device=device)
    yy, xx = torch.meshgrid(x, x, indexing="ij")

    g = torch.exp(-(yy / std) ** 2 / 2) * torch.exp(-(xx / std) ** 2 / 2)
    g = g / torch.sum(g)

    dgdx = -yy / (std ** 3 * 2 * math.pi) * torch.exp(-(yy / std) ** 2 / 2) * torch.exp(-(xx / std) ** 2 / 2)
    dgdx = dgdx / torch.sum(torch.abs(dgdx))

    dgdy = -xx / (std ** 3 * 2 * math.pi) * torch.exp(-(xx / std) ** 2 / 2) * torch.exp(-(yy / std) ** 2 / 2)
    dgdy = dgdy / torch.sum(torch.abs(dgdy))

    basis_filter = torch.stack([g, dgdx, dgdy], dim=0)[:, None, :, :]
    return basis_filter


def convolveGaussianFilters(batch, scale):
    E, El, Ell = torch.split(batch, 1, dim=1)
    E_out = []
    El_out = []
    Ell_out = []

    for s in range(len(scale)):
        w = gaussianBasisFilters(scale=scale[s:s + 1], device=batch.device, dtype=batch.dtype)
        pad = int(w.shape[2] / 2)
        E_out.append(F.conv2d(input=E[s:s + 1], weight=w, padding=pad))
        El_out.append(F.conv2d(input=El[s:s + 1], weight=w, padding=pad))
        Ell_out.append(F.conv2d(input=Ell[s:s + 1], weight=w, padding=pad))

    return torch.cat(E_out, dim=0), torch.cat(El_out, dim=0), torch.cat(Ell_out, dim=0)


def hatWw(E, Ex, Ey):
    eps = 1e-4
    Wx = Ex / (E + eps)
    Wy = Ey / (E + eps)
    return Wx ** 2 + Wy ** 2


class StructurePriorEstimator(nn.Module):
    def __init__(self):
        super().__init__()
        self.gcm = nn.Parameter(
            torch.tensor(
                [
                    [0.06, 0.63, 0.27],
                    [0.30, 0.04, -0.35],
                    [0.34, -0.60, 0.17],
                ],
                dtype=torch.float32,
            )
        )

        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 1, 3, padding=1),
        )

        # priorq.py 这条 W 先验分支保持冻结，不参与训练更新
        self.gcm.requires_grad_(False)
        for p in self.conv.parameters():
            p.requires_grad = False

    def computeWPrior(self, batch):
        with torch.no_grad():
            scale = torch.mean(self.conv(batch), dim=(1, 2, 3))
            scale = torch.clamp(scale, min=-2.5, max=2.5)

            in_shape = batch.shape
            batch_flat = batch.view(in_shape[:2] + (-1,))
            batch_e = torch.matmul(self.gcm.to(batch.device, dtype=batch.dtype), batch_flat)
            batch_e = batch_e.view((in_shape[0], 3) + in_shape[2:])

            E_out, El_out, Ell_out = convolveGaussianFilters(batch_e.float(), scale.float())
            E, Ex, Ey = torch.split(E_out, 1, dim=1)
            Ww = torch.atan(hatWw(E, Ex, Ey))
            return Ww.to(dtype=batch.dtype)

    def forward(self, image):
        gradient = computeGradientPrior(image)
        w_prior = self.computeWPrior(image)
        return gradient, w_prior


class LightPriorEstimator(nn.Module):
    def __init__(self, n_fea_middle=64, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.structure_prior = StructurePriorEstimator()
        self.structure_refinement = StructurePriorRefinement()
        self.conv1 = nn.Conv2d(3, n_fea_middle, kernel_size=1, bias=True)
        self.depth_conv = nn.Conv2d(n_fea_middle, n_fea_middle, kernel_size=5, padding=2, bias=True, groups=1)
        self.conv2 = nn.Conv2d(n_fea_middle, n_fea_middle, kernel_size=1, bias=True)

    def forward(self, img):
        # img:          [B,3,H,W]，输入 RGB 图像，三个通道分别是 R、G、B
        #
        # y709:         [B,1,H,W]，Rec.709 亮度先验
        # gradient:     [B,1,H,W]，结构梯度先验
        # w_prior:      [B,1,H,W]，priorq.py 对应的 W 结构先验
        #
        # gradient_enh: [B,1,H,W]，结构梯度先验经过 SGEM 风格动态卷积增强后的结果
        # w_prior_enh:  [B,1,H,W]，W 结构先验经过 SGEM 风格动态卷积增强后的结果
        #
        # light_prior:  [B,3,H,W]，按通道拼接后的原始光照/结构先验
        #               通道顺序是 [y709, gradient_enh, w_prior_enh]
        #
        # prior_fea:    [B,n_fea_middle,H,W]，原始 light_prior 经过卷积融合后的先验特征
        r = img[:, 0:1, :, :]
        g = img[:, 1:2, :, :]
        b = img[:, 2:3, :, :]

        y709 = 0.2126 * r + 0.7152 * g + 0.0722 * b
        gradient, w_prior = self.structure_prior(img)
        gradient_enh, w_prior_enh, structure_guide = self.structure_refinement(gradient, w_prior)

        light_prior = torch.cat([y709, gradient_enh, w_prior_enh], dim=1)
        x = self.conv1(light_prior)
        prior_fea = self.depth_conv(x)
        prior_fea = self.conv2(prior_fea)
        return prior_fea, light_prior


class ColorPriorEstimator(nn.Module):
    def __init__(self, n_fea_middle=64, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.conv1 = nn.Conv2d(3, n_fea_middle, kernel_size=1, bias=True)
        self.depth_conv = nn.Conv2d(n_fea_middle, n_fea_middle, kernel_size=5, padding=2, bias=True, groups=1)
        self.conv2 = nn.Conv2d(n_fea_middle, n_fea_middle, kernel_size=1, bias=True)

    def forward(self, img):
        # img:          [B,3,H,W]，输入 RGB 图像，三个通道分别是 R、G、B
        #
        # r_ratio:      [B,1,H,W]，r = R / (R+G+B+eps) 颜色先验
        # g_ratio:      [B,1,H,W]，g = G / (R+G+B+eps) 颜色先验
        # sat:          [B,1,H,W]，S 饱和度先验
        #
        # color_prior:  [B,3,H,W]，按通道拼接后的原始颜色先验
        #               通道顺序是 [r_ratio, g_ratio, sat]
        #
        # prior_fea:    [B,n_fea_middle,H,W]，原始 color_prior 经过卷积融合后的先验特征
        r = img[:, 0:1, :, :]
        g = img[:, 1:2, :, :]
        b = img[:, 2:3, :, :]

        denom = (r + g + b).clamp_min(self.eps)
        r_ratio = r / denom
        g_ratio = g / denom
        mx = torch.max(img, dim=1, keepdim=True)[0]
        mn = torch.min(img, dim=1, keepdim=True)[0]
        sat = (mx - mn) / mx.clamp_min(self.eps)

        color_prior = torch.cat([r_ratio, g_ratio, sat], dim=1)
        x = self.conv1(color_prior)
        prior_fea = self.depth_conv(x)
        prior_fea = self.conv2(prior_fea)
        return prior_fea, color_prior

SAT_MASK_THRESHOLD = 84.0 / 255.0
SAT_BOX_BLUR_RADIUS = 5
SAT_LPF_RADIUS = 9

def low_pass_filter2d(x, radius=SAT_LPF_RADIUS):
    if radius <= 0:
        return x
    inner_radius = max(radius // 2, 1)
    return box_blur2d(box_blur2d(x, radius=inner_radius), radius=radius)

class LowSatHVGatedBlurFuse(nn.Module):
    def __init__(self, feature_ch, hidden_ch=None, blur_radius=SAT_BOX_BLUR_RADIUS, lpf_radius=SAT_LPF_RADIUS, alpha_init=0.0, use_low_mask=True):
        super().__init__()
        self.use_low_mask = use_low_mask
        self.blur_radius = blur_radius
        self.lpf_radius = lpf_radius
        hidden_ch = hidden_ch if hidden_ch is not None else max(feature_ch // 2, 24)
        in_ch = feature_ch * 3 + (1 if use_low_mask else 0)
        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch, hidden_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.PReLU(),
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.PReLU(),
        )
        ms_in_ch = in_ch + hidden_ch
        self.ms3 = nn.Sequential(nn.Conv2d(ms_in_ch, hidden_ch, kernel_size=3, stride=1, padding=1, bias=True), nn.PReLU())
        self.ms5 = nn.Sequential(nn.Conv2d(ms_in_ch, hidden_ch, kernel_size=5, stride=1, padding=2, bias=True), nn.PReLU())
        self.ms7 = nn.Sequential(nn.Conv2d(ms_in_ch, hidden_ch, kernel_size=7, stride=1, padding=3, bias=True), nn.PReLU())
        self.out = nn.Sequential(
            nn.Conv2d(hidden_ch * 3, hidden_ch, kernel_size=1, stride=1, padding=0, bias=True),
            nn.PReLU(),
            nn.Conv2d(hidden_ch, 1, kernel_size=1, stride=1, padding=0, bias=True),
        )
        self.alpha = nn.Parameter(torch.tensor(alpha_init))

    def forward(self, hv_raw, hv_blur, hv_lpf, low_mask=None):
        if self.use_low_mask:
            if low_mask is None:
                raise ValueError("low_mask is required when use_low_mask=True")
            mask = F.interpolate(low_mask.detach().float(), size=hv_raw.shape[-2:], mode="nearest")
            x = torch.cat([hv_raw, hv_blur, hv_lpf, mask], dim=1)
        else:
            mask = None
            x = torch.cat([hv_raw, hv_blur, hv_lpf], dim=1)

        x2 = self.fuse(x)
        z = torch.cat([x, x2], dim=1)
        z3 = self.ms3(z)
        z5 = self.ms5(z)
        z7 = self.ms7(z)
        attn = torch.tanh(self.out(torch.cat([z3, z5, z7], dim=1)))
        if mask is not None:
            attn = attn * mask
        hv_final = hv_raw + self.alpha * hv_raw * attn
        return hv_final, attn

# class HVIEnhanceUNet(nn.Module):
#     # 定义一个 HVI 增强网络，整体是双分支 U-Net：
#     # HV 分支处理 H、V 颜色信息；I 分支处理光照强度信息。
#     def __init__(self,
#         channels=(36, 36, 72, 144),  # 每一层 U-Net 的通道数配置：ch1, ch2, ch3, ch4
#         heads=(1, 2, 4, 8),          # 每一层 LCA 注意力头数配置：head1, head2, head3, head4
#         prior_ch=64,
#         norm=False,                  # 是否在上下采样模块中使用归一化
#     ):
#         super().__init__()           # 初始化 nn.Module 父类

#         ch1, ch2, ch3, ch4 = channels  # 解包四个尺度的通道数
#         head1, head2, head3, head4 = heads  # 解包四个尺度的注意力头数
#         _ = head1  # head1 不直接使用，只是为了保持和 CIDNet 的通道/head 设置可读性一致

#         # -----------------------------
#         # HV 分支 Encoder
#         # 输入：hvi，通常是 [B, 3, H, W]
#         # 输出：不同尺度的 HV 特征
#         # -----------------------------

#         self.hv_enc0 = nn.Sequential(
#             nn.ReplicationPad2d(1),  # 对输入四周复制填充 1 个像素；输入 [B, 3, H, W]，输出 [B, 3, H+2, W+2]
#             nn.Conv2d(3, ch1, 3, stride=1, padding=0, bias=False),  # 3通道 HVI -> ch1通道；输出 [B, ch1, H, W]
#         )

#         self.hv_enc1 = NormDownsample(ch1, ch2, use_norm=norm)  # 下采样；输入 [B, ch1, H, W]，输出 [B, ch2, H/2, W/2]
#         self.hv_enc2 = NormDownsample(ch2, ch3, use_norm=norm)  # 下采样；输入 [B, ch2, H/2, W/2]，输出 [B, ch3, H/4, W/4]
#         self.hv_enc3 = NormDownsample(ch3, ch4, use_norm=norm)  # 下采样；输入 [B, ch3, H/4, W/4]，输出 [B, ch4, H/8, W/8]

#         # -----------------------------
#         # HV 分支 Decoder
#         # 输入：深层 HV 特征 + skip 特征
#         # 输出：逐步恢复空间分辨率
#         # -----------------------------

#         self.hv_dec3 = NormUpsample(ch4, ch3, use_norm=norm)  # 上采样；输入 [B, ch4, H/8, W/8] + skip [B, ch3, H/4, W/4]，输出 [B, ch3, H/4, W/4]
#         self.hv_dec2 = NormUpsample(ch3, ch2, use_norm=norm)  # 上采样；输入 [B, ch3, H/4, W/4] + skip [B, ch2, H/2, W/2]，输出 [B, ch2, H/2, W/2]
#         self.hv_dec1 = NormUpsample(ch2, ch1, use_norm=norm)  # 上采样；输入 [B, ch2, H/2, W/2] + skip [B, ch1, H, W]，输出 [B, ch1, H, W]
#         self.hv_sat_fuse2 = LowSatHVBlurFuse(ch3)  # H/4尺度：低饱和区域平滑HV特征后与原特征融合
#         self.hv_sat_fuse1 = LowSatHVBlurFuse(ch2)  # H/2尺度：低饱和区域平滑HV特征后与原特征融合
#         self.hv_sat_fuse0 = LowSatHVBlurFuse(ch1)  # 原尺度：低饱和区域平滑HV特征后与原特征融合

#         self.hv_out = nn.Sequential(
#             nn.ReplicationPad2d(1),  # 对 HV 解码特征四周复制填充 1 个像素；输入 [B, ch1, H, W]，输出 [B, ch1, H+2, W+2]
#             nn.Conv2d(ch1, 2, 3, stride=1, padding=0, bias=False),  # ch1通道 -> 2通道，输出预测的 H、V 残差；输出 [B, 2, H, W]
#         )

#         # -----------------------------
#         # I 分支 Encoder
#         # 输入：illum，即 HVI 中的第 3 个通道 I
#         # 输出：不同尺度的光照特征
#         # -----------------------------

#         self.i_enc0 = nn.Sequential(
#             nn.ReplicationPad2d(1),  # 对 I 通道复制填充 1 个像素；输入 [B, 1, H, W]，输出 [B, 1, H+2, W+2]
#             nn.Conv2d(1, ch1, 3, stride=1, padding=0, bias=False),  # 1通道 I -> ch1通道；输出 [B, ch1, H, W]
#         )

#         self.i_enc1 = NormDownsample(ch1, ch2, use_norm=norm)  # 下采样；输入 [B, ch1, H, W]，输出 [B, ch2, H/2, W/2]
#         self.i_enc2 = NormDownsample(ch2, ch3, use_norm=norm)  # 下采样；输入 [B, ch2, H/2, W/2]，输出 [B, ch3, H/4, W/4]
#         self.i_enc3 = NormDownsample(ch3, ch4, use_norm=norm)  # 下采样；输入 [B, ch3, H/4, W/4]，输出 [B, ch4, H/8, W/8]

#         # -----------------------------
#         # I 分支 Decoder
#         # 输入：深层 I 特征 + skip 特征
#         # 输出：逐步恢复空间分辨率
#         # -----------------------------

#         self.i_dec3 = NormUpsample(ch4, ch3, use_norm=norm)  # 上采样；输入 [B, ch4, H/8, W/8] + skip [B, ch3, H/4, W/4]，输出 [B, ch3, H/4, W/4]
#         self.i_dec2 = NormUpsample(ch3, ch2, use_norm=norm)  # 上采样；输入 [B, ch3, H/4, W/4] + skip [B, ch2, H/2, W/2]，输出 [B, ch2, H/2, W/2]
#         self.i_dec1 = NormUpsample(ch2, ch1, use_norm=norm)  # 上采样；输入 [B, ch2, H/2, W/2] + skip [B, ch1, H, W]，输出 [B, ch1, H, W]

#         self.i_out = nn.Sequential(
#             nn.ReplicationPad2d(1),  # 对 I 解码特征四周复制填充 1 个像素；输入 [B, ch1, H, W]，输出 [B, ch1, H+2, W+2]
#             nn.Conv2d(ch1, 1, 3, stride=1, padding=0, bias=False),  # ch1通道 -> 1通道，输出预测的 I 残差；输出 [B, 1, H, W]
#         )

#         # -----------------------------
#         # 先验编码分支
#         # 先把亮度先验、颜色先验各自融合，再在各尺度给 I/HV 提供额外 key/value 引导
#         # -----------------------------

#         self.light_prior_enc0 = nn.Sequential(nn.Conv2d(prior_ch, ch1, 1, 1, 0, bias=False), nn.PReLU())#对先验进行卷积，通道数变换；输入 [B, prior_ch, H, W]，输出 [B, ch1, H, W]
#         self.light_prior_enc1 = NormDownsample(ch1, ch2, use_norm=norm)
#         self.light_prior_enc2 = NormDownsample(ch2, ch3, use_norm=norm)
#         self.light_prior_enc3 = NormDownsample(ch3, ch4, use_norm=norm)

#         self.color_prior_enc0 = nn.Sequential(nn.Conv2d(prior_ch, ch1, 1, 1, 0, bias=False), nn.PReLU())
#         self.color_prior_enc1 = NormDownsample(ch1, ch2, use_norm=norm)
#         self.color_prior_enc2 = NormDownsample(ch2, ch3, use_norm=norm)
#         self.color_prior_enc3 = NormDownsample(ch3, ch4, use_norm=norm)

#         # -----------------------------
#         # 两步融合模块
#         # 第一步：先验与 HV / I 先做卷积融合，尽量保留原始 h v i 信息
#         # 第二步：再把融合后的结果送入交叉注意力作为 key/value
#         # -----------------------------

#         self.i_prior_fuse1 = PriorFuseBlock(ch2 * 2, ch2)
#         self.i_prior_fuse2 = PriorFuseBlock(ch3 * 2, ch3)
#         self.i_prior_fuse3 = PriorFuseBlock(ch4 * 2, ch4)
#         self.i_prior_fuse4 = PriorFuseBlock(ch4 * 2, ch4)
#         self.i_prior_fuse5 = PriorFuseBlock(ch3 * 2, ch3)
#         self.i_prior_fuse6 = PriorFuseBlock(ch2 * 2, ch2)

#         self.hv_prior_fuse1 = PriorFuseBlock(ch2 * 2, ch2)
#         self.hv_prior_fuse2 = PriorFuseBlock(ch3 * 2, ch3)
#         self.hv_prior_fuse3 = PriorFuseBlock(ch4 * 2, ch4)
#         self.hv_prior_fuse4 = PriorFuseBlock(ch4 * 2, ch4)
#         self.hv_prior_fuse5 = PriorFuseBlock(ch3 * 2, ch3)
#         self.hv_prior_fuse6 = PriorFuseBlock(ch2 * 2, ch2)

#         # -----------------------------
#         # 编码器外侧两层的先验空间注意力
#         # I 分支只使用亮度先验，HV 分支只使用颜色先验
#         # -----------------------------

#         self.i_spatial_attn1 = PriorSpatialAttention(ch2, ch2)
#         self.hv_spatial_attn1 = PriorSpatialAttention(ch2, ch2)
#         self.i_spatial_attn2 = PriorSpatialAttention(ch3, ch3)
#         self.hv_spatial_attn2 = PriorSpatialAttention(ch3, ch3)

#         # -----------------------------
#         # HV 分支使用的 LCA 模块
#         # 作用：用 I 分支的信息引导 HV 分支，帮助颜色恢复和颜色去噪
#         # -----------------------------

#         self.hv_lca1 = HVLCA(ch2, head2)  # 第 1 个 HV-LCA；处理 [B, ch2, H/2, W/2]
#         self.hv_lca2 = HVLCA(ch3, head3)  # 第 2 个 HV-LCA；处理 [B, ch3, H/4, W/4]
#         self.hv_lca3 = HVLCA(ch4, head4)  # 第 3 个 HV-LCA；处理 [B, ch4, H/8, W/8]
#         self.hv_lca4 = HVLCA(ch4, head4)  # 瓶颈处第 4 个 HV-LCA；继续处理 [B, ch4, H/8, W/8]
#         self.hv_lca5 = HVLCA(ch3, head3)  # 解码阶段第 5 个 HV-LCA；处理 [B, ch3, H/4, W/4]
#         self.hv_lca6 = HVLCA(ch2, head2)  # 解码阶段第 6 个 HV-LCA；处理 [B, ch2, H/2, W/2]

#         # -----------------------------
#         # I 分支使用的 LCA 模块
#         # 作用：用 HV 分支的信息引导 I 分支，帮助亮度增强并保持结构稳定
#         # -----------------------------

#         self.i_lca1 = ILCA(ch2, head2)  # 第 1 个 I-LCA；处理 [B, ch2, H/2, W/2]
#         self.i_lca2 = ILCA(ch3, head3)  # 第 2 个 I-LCA；处理 [B, ch3, H/4, W/4]
#         self.i_lca3 = ILCA(ch4, head4)  # 第 3 个 I-LCA；处理 [B, ch4, H/8, W/8]
#         self.i_lca4 = ILCA(ch4, head4)  # 瓶颈处第 4 个 I-LCA；继续处理 [B, ch4, H/8, W/8]
#         self.i_lca5 = ILCA(ch3, head3)  # 解码阶段第 5 个 I-LCA；处理 [B, ch3, H/4, W/4]
#         self.i_lca6 = ILCA(ch2, head2)  # 解码阶段第 6 个 I-LCA；处理 [B, ch2, H/2, W/2]

#     def forward(self, hvi, light_prior, color_prior, low_sat_mask=None):
#         # hvi：输入的 HVI 图像/特征，形状一般为 [B, 3, H, W]
#         # 其中 hvi[:, 0:1] 是 H，hvi[:, 1:2] 是 V，hvi[:, 2:3] 是 I

#         illum = hvi[:, 2:3, :, :]  # 取出 I 光照通道；输入 [B, 3, H, W]，输出 [B, 1, H, W]

#         #这里是加入了亮度和颜色先验的编码
#         light_p0 = self.light_prior_enc0(light_prior)
#         light_p1 = self.light_prior_enc1(light_p0)
#         light_p2 = self.light_prior_enc2(light_p1)
#         light_p3 = self.light_prior_enc3(light_p2)

#         color_p0 = self.color_prior_enc0(color_prior)
#         color_p1 = self.color_prior_enc1(color_p0)
#         color_p2 = self.color_prior_enc2(color_p1)
#         color_p3 = self.color_prior_enc3(color_p2)

#         # -----------------------------
#         # 第一层编码：原分辨率 H × W
#         # -----------------------------

#         i0 = self.i_enc0(illum)  # I 分支浅层特征提取；输入 [B, 1, H, W]，输出 [B, ch1, H, W]，也就是说，论文并不在原始尺度上进行注意力机制
#         i1 = self.i_enc1(i0)     # I 分支第一次下采样；输入 [B, ch1, H, W]，输出 [B, ch2, H/2, W/2]

#         hv0 = self.hv_enc0(hvi)  # HV 分支浅层特征提取；输入 [B, 3, H, W]，输出 [B, ch1, H, W]
#         hv1 = self.hv_enc1(hv0)  # HV 分支第一次下采样；输入 [B, ch1, H, W]，输出 [B, ch2, H/2, W/2]

#         i_skip0 = i0             # 保存 I 分支原分辨率 skip；形状 [B, ch1, H, W]
#         hv_skip0 = hv0           # 保存 HV 分支原分辨率 skip；形状 [B, ch1, H, W]

#         # -----------------------------
#         # 第二层编码：H/2 × W/2，第一次 I-HV 交叉注意力
#         # k,v 不只来自另一个分支，还先拼上对应的先验信息，再做一步卷积融合
#         # -----------------------------

#         i1 = self.i_spatial_attn1(i1, light_p1)      # 亮度先验先在空间上调制 I 分支；输入/输出 [B, ch2, H/2, W/2]
#         hv1 = self.hv_spatial_attn1(hv1, color_p1)   # 颜色先验先在空间上调制 HV 分支；输入/输出 [B, ch2, H/2, W/2]

#         i_kv1 = self.i_prior_fuse1(torch.cat([hv1, light_p1], dim=1)) + hv1#这里是简单的卷积残差连接。
#         hv_kv1 = self.hv_prior_fuse1(torch.cat([i1, color_p1], dim=1)) + i1

#         i2 = self.i_lca1(i1, i_kv1)      # 用 HV+亮度先验引导 I 特征；输入 i1/hv1 [B, ch2, H/2, W/2]，输出 i2 [B, ch2, H/2, W/2]
#         hv2 = self.hv_lca1(hv1, hv_kv1)  # 用 I+颜色先验引导 HV 特征；输入 hv1/i1 [B, ch2, H/2, W/2]，输出 hv2 [B, ch2, H/2, W/2]

#         i_skip1 = i2                   # 保存 I 分支 H/2 分辨率 skip；形状 [B, ch2, H/2, W/2]
#         hv_skip1 = hv2                 # 保存 HV 分支 H/2 分辨率 skip；形状 [B, ch2, H/2, W/2]

#         i2 = self.i_enc2(i2)           # I 分支第二次下采样；输入 [B, ch2, H/2, W/2]，输出 [B, ch3, H/4, W/4]
#         hv2 = self.hv_enc2(hv2)        # HV 分支第二次下采样；输入 [B, ch2, H/2, W/2]，输出 [B, ch3, H/4, W/4]

#         # -----------------------------
#         # 第三层编码：H/4 × W/4，第二次 I-HV 交叉注意力
#         # -----------------------------

#         i2 = self.i_spatial_attn2(i2, light_p2)      # 亮度先验先在空间上调制 I 分支；输入/输出 [B, ch3, H/4, W/4]
#         hv2 = self.hv_spatial_attn2(hv2, color_p2)   # 颜色先验先在空间上调制 HV 分支；输入/输出 [B, ch3, H/4, W/4]

#         i_kv2 = self.i_prior_fuse2(torch.cat([hv2, light_p2], dim=1)) + hv2
#         hv_kv2 = self.hv_prior_fuse2(torch.cat([i2, color_p2], dim=1)) + i2

#         i3 = self.i_lca2(i2, i_kv2)      # 用 HV 特征引导 I 特征；输入 [B, ch3, H/4, W/4]，输出 [B, ch3, H/4, W/4]
#         hv3 = self.hv_lca2(hv2, hv_kv2)  # 用 I 特征引导 HV 特征；输入 [B, ch3, H/4, W/4]，输出 [B, ch3, H/4, W/4]

#         i_skip2 = i3                   # 保存 I 分支 H/4 分辨率 skip；形状 [B, ch3, H/4, W/4]
#         hv_skip2 = hv3                 # 保存 HV 分支 H/4 分辨率 skip；形状 [B, ch3, H/4, W/4]

#         i3 = self.i_enc3(i3)           # I 分支第三次下采样；输入 [B, ch3, H/4, W/4]，输出 [B, ch4, H/8, W/8]
#         hv3 = self.hv_enc3(hv3)        # HV 分支第三次下采样；输入 [B, ch3, H/4, W/4]，输出 [B, ch4, H/8, W/8]

#         # -----------------------------
#         # 瓶颈层：H/8 × W/8，第三次交叉注意力
#         # -----------------------------

#         i_kv3 = self.i_prior_fuse3(torch.cat([hv3, light_p3], dim=1)) + hv3
#         hv_kv3 = self.hv_prior_fuse3(torch.cat([i3, color_p3], dim=1)) + i3

#         i4 = self.i_lca3(i3, i_kv3)      # 用 HV 深层特征引导 I 深层特征；输出 [B, ch4, H/8, W/8]
#         hv4 = self.hv_lca3(hv3, hv_kv3)  # 用 I 深层特征引导 HV 深层特征；输出 [B, ch4, H/8, W/8]

#         # -----------------------------
#         # 瓶颈层再次交叉注意力：进一步交换 I/HV 高层语义信息
#         # -----------------------------

#         i_kv4 = self.i_prior_fuse4(torch.cat([hv4, light_p3], dim=1)) + hv4
#         hv_kv4 = self.hv_prior_fuse4(torch.cat([i4, color_p3], dim=1)) + i4

#         i4_next = self.i_lca4(i4, i_kv4)      # 再次用 HV 引导 I；输入 [B, ch4, H/8, W/8]，输出 [B, ch4, H/8, W/8]
#         hv4_next = self.hv_lca4(hv4, hv_kv4)  # 再次用 I 引导 HV；输入 [B, ch4, H/8, W/8]，输出 [B, ch4, H/8, W/8]

#         i4 = i4_next                        # 更新 I 分支瓶颈特征；形状 [B, ch4, H/8, W/8]
#         hv4 = hv4_next                      # 更新 HV 分支瓶颈特征；形状 [B, ch4, H/8, W/8]

#         # -----------------------------
#         # 第一层解码：从 H/8 恢复到 H/4，并融合 skip
#         # -----------------------------

#         hv3 = self.hv_dec3(hv4, hv_skip2)  # HV 分支上采样并融合 H/4 skip；输出 [B, ch3, H/4, W/4]
#         hv3 = self.hv_sat_fuse2(hv3, low_sat_mask)
#         i3 = self.i_dec3(i4, i_skip2)      # I 分支上采样并融合 H/4 skip；输出 [B, ch3, H/4, W/4]

#         # -----------------------------
#         # 解码阶段 H/4 × W/4，第四次交叉注意力
#         # -----------------------------

#         i_kv5 = self.i_prior_fuse5(torch.cat([hv3, light_p2], dim=1)) + hv3
#         hv_kv5 = self.hv_prior_fuse5(torch.cat([i3, color_p2], dim=1)) + i3

#         i2 = self.i_lca5(i3, i_kv5)          # 用 HV 解码特征引导 I 解码特征；输出 [B, ch3, H/4, W/4]
#         hv2 = self.hv_lca5(hv3, hv_kv5)      # 用 I 解码特征引导 HV 解码特征；输出 [B, ch3, H/4, W/4]

#         # -----------------------------
#         # 第二层解码：从 H/4 恢复到 H/2，并融合 skip
#         # -----------------------------

#         hv2 = self.hv_dec2(hv2, hv_skip1)  # HV 分支上采样并融合 H/2 skip；输出 [B, ch2, H/2, W/2]
#         hv2 = self.hv_sat_fuse1(hv2, low_sat_mask)
#         i2 = self.i_dec2(i2, i_skip1)      # I 分支上采样并融合 H/2 skip；输出 [B, ch2, H/2, W/2]

#         # -----------------------------
#         # 解码阶段 H/2 × W/2，第五次交叉注意力
#         # -----------------------------

#         i_kv6 = self.i_prior_fuse6(torch.cat([hv2, light_p1], dim=1)) + hv2
#         hv_kv6 = self.hv_prior_fuse6(torch.cat([i2, color_p1], dim=1)) + i2

#         i1 = self.i_lca6(i2, i_kv6)          # 用 HV 特征引导 I 特征；输出 [B, ch2, H/2, W/2]
#         hv1 = self.hv_lca6(hv2, hv_kv6)      # 用 I 特征引导 HV 特征；输出 [B, ch2, H/2, W/2]

#         # -----------------------------
#         # 第三层解码：从 H/2 恢复到 H，并融合最浅层 skip
#         # -----------------------------

#         i1 = self.i_dec1(i1, i_skip0)      # I 分支上采样并融合原分辨率 skip；输出 [B, ch1, H, W]
#         hv1 = self.hv_dec1(hv1, hv_skip0)  # HV 分支上采样并融合原分辨率 skip；输出 [B, ch1, H, W]
#         hv1 = self.hv_sat_fuse0(hv1, low_sat_mask)

#         # -----------------------------
#         # 输出层：分别预测 I 残差和 HV 残差
#         # -----------------------------

#         i_out = self.i_out(i1)             # I 分支输出 1 通道光照残差；输入 [B, ch1, H, W]，输出 [B, 1, H, W]
#         hv_out = self.hv_out(hv1)          # HV 分支输出 2 通道颜色残差；输入 [B, ch1, H, W]，输出 [B, 2, H, W]

#         # -----------------------------
#         # 残差增强：预测的是 HVI 残差，加回原始 HVI
#         # -----------------------------

#         enhanced_hvi = torch.cat([hv_out, i_out], dim=1) + hvi
#         # torch.cat([hv_out, i_out], dim=1)：把 HV 残差和 I 残差拼接成 [B, 3, H, W]
#         # + hvi：残差连接，得到增强后的 HVI；输出 [B, 3, H, W]

#         return enhanced_hvi[:, :2, :, :], enhanced_hvi[:, 2:3, :, :]
#         # 返回两个部分：
#         # enhanced_hvi[:, :2, :, :]：增强后的 HV 通道，形状 [B, 2, H, W]
#         # enhanced_hvi[:, 2:3, :, :]：增强后的 I 通道，形状 [B, 1, H, W]
class HVIEnhanceUNet(nn.Module):
    # 定义一个 HVI 增强网络，整体是双分支 U-Net：
    # HV 分支处理 H、V 颜色信息；I 分支处理光照强度信息。
    def __init__(
        self,
        channels=(36, 36, 72, 144),  # 每一层 U-Net 的通道数配置：ch1, ch2, ch3, ch4
        heads=(1, 2, 4, 8),          # 每一层 LCA 注意力头数配置：head1, head2, head3, head4
        prior_ch=64,
        norm=False,                  # 是否在上下采样模块中使用归一化
    ):
        super().__init__()           # 初始化 nn.Module 父类

        ch1, ch2, ch3, ch4 = channels  # 解包四个尺度的通道数
        head1, head2, head3, head4 = heads  # 解包四个尺度的注意力头数
        _ = head1  # head1 不直接使用，只是为了保持和 CIDNet 的通道/head 设置可读性一致

        # -----------------------------
        # HV 分支 Encoder
        # 输入：hvi，通常是 [B, 3, H, W]
        # 输出：不同尺度的 HV 特征
        # -----------------------------

        self.hv_enc0 = nn.Sequential(
            nn.ReplicationPad2d(1),  # 对输入四周复制填充 1 个像素；输入 [B, 3, H, W]，输出 [B, 3, H+2, W+2]
            nn.Conv2d(3, ch1, 3, stride=1, padding=0, bias=False),  # 3通道 HVI -> ch1通道；输出 [B, ch1, H, W]
        )

        self.hv_enc1 = NormDownsample(ch1, ch2, use_norm=norm)  # 下采样；输入 [B, ch1, H, W]，输出 [B, ch2, H/2, W/2]
        self.hv_enc2 = NormDownsample(ch2, ch3, use_norm=norm)  # 下采样；输入 [B, ch2, H/2, W/2]，输出 [B, ch3, H/4, W/4]
        self.hv_enc3 = NormDownsample(ch3, ch4, use_norm=norm)  # 下采样；输入 [B, ch3, H/4, W/4]，输出 [B, ch4, H/8, W/8]

        # -----------------------------
        # HV 分支 Decoder
        # 输入：深层 HV 特征 + skip 特征
        # 输出：逐步恢复空间分辨率
        # -----------------------------

        self.hv_dec3 = NormUpsample(ch4, ch3, use_norm=norm)  # 上采样；输入 [B, ch4, H/8, W/8] + skip [B, ch3, H/4, W/4]，输出 [B, ch3, H/4, W/4]
        self.hv_dec2 = NormUpsample(ch3, ch2, use_norm=norm)  # 上采样；输入 [B, ch3, H/4, W/4] + skip [B, ch2, H/2, W/2]，输出 [B, ch2, H/2, W/2]
        self.hv_dec1 = NormUpsample(ch2, ch1, use_norm=norm)  # 上采样；输入 [B, ch2, H/2, W/2] + skip [B, ch1, H, W]，输出 [B, ch1, H, W]
        self.hv_low_sat_gate2 = LowSatHVGatedBlurFuse(ch3)
        self.hv_low_sat_gate1 = LowSatHVGatedBlurFuse(ch2)
        self.hv_low_sat_gate0 = LowSatHVGatedBlurFuse(ch1)

        self.hv_out = nn.Sequential(
            nn.ReplicationPad2d(1),  # 对 HV 解码特征四周复制填充 1 个像素；输入 [B, ch1, H, W]，输出 [B, ch1, H+2, W+2]
            nn.Conv2d(ch1, 2, 3, stride=1, padding=0, bias=False),  # ch1通道 -> 2通道，输出预测的 H、V 残差；输出 [B, 2, H, W]
        )

        # -----------------------------
        # I 分支 Encoder
        # 输入：illum，即 HVI 中的第 3 个通道 I
        # 输出：不同尺度的光照特征
        # -----------------------------

        self.i_enc0 = nn.Sequential(
            nn.ReplicationPad2d(1),  # 对 I 通道复制填充 1 个像素；输入 [B, 1, H, W]，输出 [B, 1, H+2, W+2]
            nn.Conv2d(1, ch1, 3, stride=1, padding=0, bias=False),  # 1通道 I -> ch1通道；输出 [B, ch1, H, W]
        )

        self.i_enc1 = NormDownsample(ch1, ch2, use_norm=norm)  # 下采样；输入 [B, ch1, H, W]，输出 [B, ch2, H/2, W/2]
        self.i_enc2 = NormDownsample(ch2, ch3, use_norm=norm)  # 下采样；输入 [B, ch2, H/2, W/2]，输出 [B, ch3, H/4, W/4]
        self.i_enc3 = NormDownsample(ch3, ch4, use_norm=norm)  # 下采样；输入 [B, ch3, H/4, W/4]，输出 [B, ch4, H/8, W/8]

        # -----------------------------
        # I 分支 Decoder
        # 输入：深层 I 特征 + skip 特征
        # 输出：逐步恢复空间分辨率
        # -----------------------------

        self.i_dec3 = NormUpsample(ch4, ch3, use_norm=norm)  # 上采样；输入 [B, ch4, H/8, W/8] + skip [B, ch3, H/4, W/4]，输出 [B, ch3, H/4, W/4]
        self.i_dec2 = NormUpsample(ch3, ch2, use_norm=norm)  # 上采样；输入 [B, ch3, H/4, W/4] + skip [B, ch2, H/2, W/2]，输出 [B, ch2, H/2, W/2]
        self.i_dec1 = NormUpsample(ch2, ch1, use_norm=norm)  # 上采样；输入 [B, ch2, H/2, W/2] + skip [B, ch1, H, W]，输出 [B, ch1, H, W]

        self.i_out = nn.Sequential(
            nn.ReplicationPad2d(1),  # 对 I 解码特征四周复制填充 1 个像素；输入 [B, ch1, H, W]，输出 [B, ch1, H+2, W+2]
            nn.Conv2d(ch1, 1, 3, stride=1, padding=0, bias=False),  # ch1通道 -> 1通道，输出预测的 I 残差；输出 [B, 1, H, W]
        )

        # -----------------------------
        # 先验编码分支
        # 先把亮度先验、颜色先验各自融合，再在各尺度给 I/HV 提供额外 key/value 引导
        # -----------------------------

        self.light_prior_enc0 = nn.Sequential(nn.Conv2d(prior_ch, ch1, 1, 1, 0, bias=False), nn.PReLU())#对先验进行卷积，通道数变换；输入 [B, prior_ch, H, W]，输出 [B, ch1, H, W]
        self.light_prior_enc1 = NormDownsample(ch1, ch2, use_norm=norm)
        self.light_prior_enc2 = NormDownsample(ch2, ch3, use_norm=norm)
        self.light_prior_enc3 = NormDownsample(ch3, ch4, use_norm=norm)

        self.color_prior_enc0 = nn.Sequential(nn.Conv2d(prior_ch, ch1, 1, 1, 0, bias=False), nn.PReLU())
        self.color_prior_enc1 = NormDownsample(ch1, ch2, use_norm=norm)
        self.color_prior_enc2 = NormDownsample(ch2, ch3, use_norm=norm)
        self.color_prior_enc3 = NormDownsample(ch3, ch4, use_norm=norm)

        # -----------------------------
        # 两步融合模块
        # 第一步：先验与 HV / I 先做卷积融合，尽量保留原始 h v i 信息
        # 第二步：再把融合后的结果送入交叉注意力作为 key/value
        # -----------------------------

        self.i_prior_fuse1 = PriorFuseBlock(ch2 * 2, ch2)
        self.i_prior_fuse2 = PriorFuseBlock(ch3 * 2, ch3)
        self.i_prior_fuse3 = PriorFuseBlock(ch4 * 2, ch4)
        self.i_prior_fuse4 = PriorFuseBlock(ch4 * 2, ch4)
        self.i_prior_fuse5 = PriorFuseBlock(ch3 * 2, ch3)
        self.i_prior_fuse6 = PriorFuseBlock(ch2 * 2, ch2)

        self.hv_prior_fuse1 = PriorFuseBlock(ch2 * 2, ch2)
        self.hv_prior_fuse2 = PriorFuseBlock(ch3 * 2, ch3)
        self.hv_prior_fuse3 = PriorFuseBlock(ch4 * 2, ch4)
        self.hv_prior_fuse4 = PriorFuseBlock(ch4 * 2, ch4)
        self.hv_prior_fuse5 = PriorFuseBlock(ch3 * 2, ch3)
        self.hv_prior_fuse6 = PriorFuseBlock(ch2 * 2, ch2)

        # -----------------------------
        # 编码器外侧两层的先验空间注意力
        # I 分支只使用亮度先验，HV 分支只使用颜色先验
        # -----------------------------

        self.i_spatial_attn1 = PriorSpatialAttention(ch2, ch2)
        self.hv_spatial_attn1 = PriorSpatialAttention(ch2, ch2)
        self.i_spatial_attn2 = PriorSpatialAttention(ch3, ch3)
        self.hv_spatial_attn2 = PriorSpatialAttention(ch3, ch3)

        # -----------------------------
        # HV 分支使用的 LCA 模块
        # 作用：用 I 分支的信息引导 HV 分支，帮助颜色恢复和颜色去噪
        # -----------------------------

        self.hv_lca1 = HVLCA(ch2, head2)  # 第 1 个 HV-LCA；处理 [B, ch2, H/2, W/2]
        self.hv_lca2 = HVLCA(ch3, head3)  # 第 2 个 HV-LCA；处理 [B, ch3, H/4, W/4]
        self.hv_lca3 = HVLCA(ch4, head4)  # 第 3 个 HV-LCA；处理 [B, ch4, H/8, W/8]
        self.hv_lca4 = HVLCA(ch4, head4)  # 瓶颈处第 4 个 HV-LCA；继续处理 [B, ch4, H/8, W/8]
        self.hv_lca5 = HVLCA(ch3, head3)  # 解码阶段第 5 个 HV-LCA；处理 [B, ch3, H/4, W/4]
        self.hv_lca6 = HVLCA(ch2, head2)  # 解码阶段第 6 个 HV-LCA；处理 [B, ch2, H/2, W/2]

        # -----------------------------
        # I 分支使用的 LCA 模块
        # 作用：用 HV 分支的信息引导 I 分支，帮助亮度增强并保持结构稳定
        # -----------------------------

        self.i_lca1 = ILCA(ch2, head2)  # 第 1 个 I-LCA；处理 [B, ch2, H/2, W/2]
        self.i_lca2 = ILCA(ch3, head3)  # 第 2 个 I-LCA；处理 [B, ch3, H/4, W/4]
        self.i_lca3 = ILCA(ch4, head4)  # 第 3 个 I-LCA；处理 [B, ch4, H/8, W/8]
        self.i_lca4 = ILCA(ch4, head4)  # 瓶颈处第 4 个 I-LCA；继续处理 [B, ch4, H/8, W/8]
        self.i_lca5 = ILCA(ch3, head3)  # 解码阶段第 5 个 I-LCA；处理 [B, ch3, H/4, W/4]
        self.i_lca6 = ILCA(ch2, head2)  # 解码阶段第 6 个 I-LCA；处理 [B, ch2, H/2, W/2]

    def forward(self, hvi, light_prior, color_prior, low_sat_mask=None):
        # hvi：输入的 HVI 图像/特征，形状一般为 [B, 3, H, W]
        # 其中 hvi[:, 0:1] 是 H，hvi[:, 1:2] 是 V，hvi[:, 2:3] 是 I

        illum = hvi[:, 2:3, :, :]  # 取出 I 光照通道；输入 [B, 3, H, W]，输出 [B, 1, H, W]

        #这里是加入了亮度和颜色先验的编码
        light_p0 = self.light_prior_enc0(light_prior)
        light_p1 = self.light_prior_enc1(light_p0)
        light_p2 = self.light_prior_enc2(light_p1)
        light_p3 = self.light_prior_enc3(light_p2)

        color_p0 = self.color_prior_enc0(color_prior)
        color_p1 = self.color_prior_enc1(color_p0)
        color_p2 = self.color_prior_enc2(color_p1)
        color_p3 = self.color_prior_enc3(color_p2)

        # -----------------------------
        # 第一层编码：原分辨率 H × W
        # -----------------------------

        i0 = self.i_enc0(illum)  # I 分支浅层特征提取；输入 [B, 1, H, W]，输出 [B, ch1, H, W]，也就是说，论文并不在原始尺度上进行注意力机制
        i1 = self.i_enc1(i0)     # I 分支第一次下采样；输入 [B, ch1, H, W]，输出 [B, ch2, H/2, W/2]

        hv0 = self.hv_enc0(hvi)  # HV 分支浅层特征提取；输入 [B, 3, H, W]，输出 [B, ch1, H, W]
        hv1 = self.hv_enc1(hv0)  # HV 分支第一次下采样；输入 [B, ch1, H, W]，输出 [B, ch2, H/2, W/2]

        i_skip0 = i0             # 保存 I 分支原分辨率 skip；形状 [B, ch1, H, W]
        hv_skip0 = hv0           # 保存 HV 分支原分辨率 skip；形状 [B, ch1, H, W]

        # -----------------------------
        # 第二层编码：H/2 × W/2，第一次 I-HV 交叉注意力
        # k,v 不只来自另一个分支，还先拼上对应的先验信息，再做一步卷积融合
        # -----------------------------

        i1 = self.i_spatial_attn1(i1, light_p1)      # 亮度先验先在空间上调制 I 分支；输入/输出 [B, ch2, H/2, W/2]
        hv1 = self.hv_spatial_attn1(hv1, color_p1)   # 颜色先验先在空间上调制 HV 分支；输入/输出 [B, ch2, H/2, W/2]

        i_kv1 = self.i_prior_fuse1(torch.cat([hv1, light_p1], dim=1)) + hv1#这里是简单的卷积残差连接。
        hv_kv1 = self.hv_prior_fuse1(torch.cat([i1, color_p1], dim=1)) + i1

        i2 = self.i_lca1(i1, i_kv1)      # 用 HV+亮度先验引导 I 特征；输入 i1/hv1 [B, ch2, H/2, W/2]，输出 i2 [B, ch2, H/2, W/2]
        hv2 = self.hv_lca1(hv1, hv_kv1)  # 用 I+颜色先验引导 HV 特征；输入 hv1/i1 [B, ch2, H/2, W/2]，输出 hv2 [B, ch2, H/2, W/2]

        i_skip1 = i2                   # 保存 I 分支 H/2 分辨率 skip；形状 [B, ch2, H/2, W/2]
        hv_skip1 = hv2                 # 保存 HV 分支 H/2 分辨率 skip；形状 [B, ch2, H/2, W/2]

        i2 = self.i_enc2(i2)           # I 分支第二次下采样；输入 [B, ch2, H/2, W/2]，输出 [B, ch3, H/4, W/4]
        hv2 = self.hv_enc2(hv2)        # HV 分支第二次下采样；输入 [B, ch2, H/2, W/2]，输出 [B, ch3, H/4, W/4]

        # -----------------------------
        # 第三层编码：H/4 × W/4，第二次 I-HV 交叉注意力
        # -----------------------------

        i2 = self.i_spatial_attn2(i2, light_p2)      # 亮度先验先在空间上调制 I 分支；输入/输出 [B, ch3, H/4, W/4]
        hv2 = self.hv_spatial_attn2(hv2, color_p2)   # 颜色先验先在空间上调制 HV 分支；输入/输出 [B, ch3, H/4, W/4]

        i_kv2 = self.i_prior_fuse2(torch.cat([hv2, light_p2], dim=1)) + hv2
        hv_kv2 = self.hv_prior_fuse2(torch.cat([i2, color_p2], dim=1)) + i2

        i3 = self.i_lca2(i2, i_kv2)      # 用 HV 特征引导 I 特征；输入 [B, ch3, H/4, W/4]，输出 [B, ch3, H/4, W/4]
        hv3 = self.hv_lca2(hv2, hv_kv2)  # 用 I 特征引导 HV 特征；输入 [B, ch3, H/4, W/4]，输出 [B, ch3, H/4, W/4]

        i_skip2 = i3                   # 保存 I 分支 H/4 分辨率 skip；形状 [B, ch3, H/4, W/4]
        hv_skip2 = hv3                 # 保存 HV 分支 H/4 分辨率 skip；形状 [B, ch3, H/4, W/4]

        i3 = self.i_enc3(i3)           # I 分支第三次下采样；输入 [B, ch3, H/4, W/4]，输出 [B, ch4, H/8, W/8]
        hv3 = self.hv_enc3(hv3)        # HV 分支第三次下采样；输入 [B, ch3, H/4, W/4]，输出 [B, ch4, H/8, W/8]

        # -----------------------------
        # 瓶颈层：H/8 × W/8，第三次交叉注意力
        # -----------------------------

        i_kv3 = self.i_prior_fuse3(torch.cat([hv3, light_p3], dim=1)) + hv3
        hv_kv3 = self.hv_prior_fuse3(torch.cat([i3, color_p3], dim=1)) + i3

        i4 = self.i_lca3(i3, i_kv3)      # 用 HV 深层特征引导 I 深层特征；输出 [B, ch4, H/8, W/8]
        hv4 = self.hv_lca3(hv3, hv_kv3)  # 用 I 深层特征引导 HV 深层特征；输出 [B, ch4, H/8, W/8]

        # -----------------------------
        # 瓶颈层再次交叉注意力：进一步交换 I/HV 高层语义信息
        # -----------------------------

        i_kv4 = self.i_prior_fuse4(torch.cat([hv4, light_p3], dim=1)) + hv4
        hv_kv4 = self.hv_prior_fuse4(torch.cat([i4, color_p3], dim=1)) + i4

        i4_next = self.i_lca4(i4, i_kv4)      # 再次用 HV 引导 I；输入 [B, ch4, H/8, W/8]，输出 [B, ch4, H/8, W/8]
        hv4_next = self.hv_lca4(hv4, hv_kv4)  # 再次用 I 引导 HV；输入 [B, ch4, H/8, W/8]，输出 [B, ch4, H/8, W/8]

        i4 = i4_next                        # 更新 I 分支瓶颈特征；形状 [B, ch4, H/8, W/8]
        hv4 = hv4_next                      # 更新 HV 分支瓶颈特征；形状 [B, ch4, H/8, W/8]

        # -----------------------------
        # 第一层解码：从 H/8 恢复到 H/4，并融合 skip
        # -----------------------------

        hv3 = self.hv_dec3(hv4, hv_skip2)  # HV 分支上采样并融合 H/4 skip；输出 [B, ch3, H/4, W/4]
        hv3_blur = box_blur2d(hv3, radius=SAT_BOX_BLUR_RADIUS)
        hv3_lpf = low_pass_filter2d(hv3, radius=SAT_LPF_RADIUS)
        hv3, _ = self.hv_low_sat_gate2(hv3, hv3_blur, hv3_lpf, low_sat_mask)
        i3 = self.i_dec3(i4, i_skip2)      # I 分支上采样并融合 H/4 skip；输出 [B, ch3, H/4, W/4]

        # -----------------------------
        # 解码阶段 H/4 × W/4，第四次交叉注意力
        # -----------------------------

        i_kv5 = self.i_prior_fuse5(torch.cat([hv3, light_p2], dim=1)) + hv3
        # hv_kv5 = self.hv_prior_fuse5(torch.cat([i3, color_p2], dim=1)) + i3
        hv_kv5 = i3

        i2 = self.i_lca5(i3, i_kv5)          # 用 HV 解码特征引导 I 解码特征；输出 [B, ch3, H/4, W/4]
        hv2 = self.hv_lca5(hv3, hv_kv5)      # 用 I 解码特征引导 HV 解码特征；输出 [B, ch3, H/4, W/4]

        # -----------------------------
        # 第二层解码：从 H/4 恢复到 H/2，并融合 skip
        # -----------------------------

        hv2 = self.hv_dec2(hv2, hv_skip1)  # HV 分支上采样并融合 H/2 skip；输出 [B, ch2, H/2, W/2]
        hv2_blur = box_blur2d(hv2, radius=SAT_BOX_BLUR_RADIUS)
        hv2_lpf = low_pass_filter2d(hv2, radius=SAT_LPF_RADIUS)
        hv2, _ = self.hv_low_sat_gate1(hv2, hv2_blur, hv2_lpf, low_sat_mask)
        i2 = self.i_dec2(i2, i_skip1)      # I 分支上采样并融合 H/2 skip；输出 [B, ch2, H/2, W/2]

        # -----------------------------
        # 解码阶段 H/2 × W/2，第五次交叉注意力
        # -----------------------------

        i_kv6 = self.i_prior_fuse6(torch.cat([hv2, light_p1], dim=1)) + hv2
        # hv_kv6 = self.hv_prior_fuse6(torch.cat([i2, color_p1], dim=1)) + i2
        hv_kv6 = i2

        i1 = self.i_lca6(i2, i_kv6)          # 用 HV 特征引导 I 特征；输出 [B, ch2, H/2, W/2]
        hv1 = self.hv_lca6(hv2, hv_kv6)      # 用 I 特征引导 HV 特征；输出 [B, ch2, H/2, W/2]

        # -----------------------------
        # 第三层解码：从 H/2 恢复到 H，并融合最浅层 skip
        # -----------------------------

        i1 = self.i_dec1(i1, i_skip0)      # I 分支上采样并融合原分辨率 skip；输出 [B, ch1, H, W]
        hv1 = self.hv_dec1(hv1, hv_skip0)  # HV 分支上采样并融合原分辨率 skip；输出 [B, ch1, H, W]
        hv1_blur = box_blur2d(hv1, radius=SAT_BOX_BLUR_RADIUS)
        hv1_lpf = low_pass_filter2d(hv1, radius=SAT_LPF_RADIUS)
        hv1, _ = self.hv_low_sat_gate0(hv1, hv1_blur, hv1_lpf, low_sat_mask)

        # -----------------------------
        # 输出层：分别预测 I 残差和 HV 残差
        # -----------------------------

        i_out = self.i_out(i1)             # I 分支输出 1 通道光照残差；输入 [B, ch1, H, W]，输出 [B, 1, H, W]
        hv_out = self.hv_out(hv1)          # HV 分支输出 2 通道颜色残差；输入 [B, ch1, H, W]，输出 [B, 2, H, W]

        # -----------------------------
        # 残差增强：预测的是 HVI 残差，加回原始 HVI
        # -----------------------------

        enhanced_hvi = torch.cat([hv_out, i_out], dim=1) + hvi
        # torch.cat([hv_out, i_out], dim=1)：把 HV 残差和 I 残差拼接成 [B, 3, H, W]
        # + hvi：残差连接，得到增强后的 HVI；输出 [B, 3, H, W]

        return enhanced_hvi[:, :2, :, :], enhanced_hvi[:, 2:3, :, :]
        # 返回两个部分：
        # enhanced_hvi[:, :2, :, :]：增强后的 HV 通道，形状 [B, 2, H, W]
        # enhanced_hvi[:, 2:3, :, :]：增强后的 I 通道，形状 [B, 1, H, W]


class net(nn.Module):
    def __init__(self):
        super().__init__()
        self.L_net = L_net(num=48)
        self.N_net = N_net(num=64)
        self.hvi = RGBHVITransform()
        self.light_prior = LightPriorEstimator(n_fea_middle=64)
        self.color_prior = ColorPriorEstimator(n_fea_middle=64)
        self.hvi_enhance_net = HVIEnhanceUNet(channels=(36, 36, 72, 144), heads=(1, 2, 4, 8), prior_ch=64)

    def forward(self, input):
        x = self.N_net(input) #这里面其实就是一个transformer+conv，从效果来看，没有明显的效果，而且感觉有点复杂了，感觉可以选择一些简单的好一点的网

        L = torch.clamp(self.L_net(x), 1e-4, 1.0)
        hvi_low = self.hvi.HVITWithIllum(x, L)
        hv_low = hvi_low[:, :2, :, :]

        light_prior_fea, _ = self.light_prior(x)
        color_prior_fea, _ = self.color_prior(x)
        low_sat_mask, _, _ = make_low_saturation_mask(input)

        hv_enh, Len = self.hvi_enhance_net(hvi_low, light_prior_fea, color_prior_fea, low_sat_mask)
        Len = torch.clamp(Len, 1e-4, 1.0)

        low_recon = self.hvi.PHVIT(hvi_low)
        output_hvi = torch.cat([hv_enh, Len], dim=1)
        I = self.hvi.PHVIT(output_hvi)

        with torch.no_grad():
            gt1 = torch.clamp(x / (L + 1e-4), 0.0, 1.0)
            """这里加一个小trick"""
            scale = 5.0 / 6.0
            gt1 = torch.clamp(gt1 * scale, 0.0, 1.0)
            #gt1 = bilateral_blur(gt1, (5, 5), 0.25, (1, 1)) 这个双边滤波先不加
            gt1_hv = self.hvi.HVITWithIllum(gt1, Len)[:, :2, :, :]

        return L, Len, hv_low, hv_enh, x, low_recon, gt1, gt1_hv, I, low_sat_mask#光照，增强后光照，hv_low, hv_enh，去噪后input,low_recon, gt1, gt1_hv,最后结果, 低饱和mask
