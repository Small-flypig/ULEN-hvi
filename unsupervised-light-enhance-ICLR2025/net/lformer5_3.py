import math

import torch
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
        self.normalized_shape = (normalized_shape, )
    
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
    def __init__(self,in_ch,out_ch,scale=0.5,use_norm=False):
        super(NormDownsample, self).__init__()
        self.use_norm=use_norm
        if self.use_norm:
            self.norm=LayerNorm(out_ch)
        self.prelu = nn.PReLU()
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, out_ch,kernel_size=3,stride=1, padding=1, bias=False),
            nn.UpsamplingBilinear2d(scale_factor=scale))
    def forward(self, x):
        x = self.down(x)
        x = self.prelu(x)
        if self.use_norm:
            x = self.norm(x)
            return x
        else:
            return x

class NormUpsample(nn.Module):
    def __init__(self, in_ch,out_ch,scale=2,use_norm=False):
        super(NormUpsample, self).__init__()
        self.use_norm=use_norm
        if self.use_norm:
            self.norm=LayerNorm(out_ch)
        self.prelu = nn.PReLU()
        self.up_scale = nn.Sequential(
            nn.Conv2d(in_ch,out_ch,kernel_size=3,stride=1, padding=1, bias=False),
            nn.UpsamplingBilinear2d(scale_factor=scale))
        self.up = nn.Conv2d(out_ch*2,out_ch,kernel_size=1,stride=1, padding=0, bias=False)
            
    def forward(self, x,y):
        x = self.up_scale(x)
        x = torch.cat([x, y],dim=1)
        x = self.up(x)
        x = self.prelu(x)
        if self.use_norm:
            return self.norm(x)
        else:
            return x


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
        self.kv_dwconv = nn.Conv2d(dim * 2,dim * 2,kernel_size=3,stride=1,padding=1,groups=dim * 2,bias=bias,)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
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
    def __init__(self, dim: int, ffn_expansion_factor: float = 2.66, bias: bool = False):
        super().__init__()
        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features * 2,hidden_features * 2,kernel_size=3,stride=1,padding=1,groups=hidden_features * 2,bias=bias,)
        self.dwconv1 = nn.Conv2d(hidden_features,hidden_features,kernel_size=3,stride=1,padding=1,groups=hidden_features,bias=bias,)
        self.dwconv2 = nn.Conv2d(hidden_features,hidden_features,kernel_size=3,stride=1,padding=1,groups=hidden_features,bias=bias,)
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)
        self.tanh = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x1 = self.tanh(self.dwconv1(x1)) + x1
        x2 = self.tanh(self.dwconv2(x2)) + x2
        x = x1 * x2
        return self.project_out(x)


class GT1EnhanceNet(nn.Module):
    def __init__(self, num=32):
        super(GT1EnhanceNet, self).__init__()
        self.body = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(3, num, 3, 1, 0),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(num, num, 3, 1, 0),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(num, 3, 3, 1, 0),
            nn.Tanh(),
        )

    def forward(self, input):
        residual = 0.1 * self.body(input)
        return torch.clamp(input + residual, 0.0, 1.0)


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
    # 定义一个 HVI 增强网络，整体是双分支 U-Net：
    # HV 分支处理 H、V 颜色信息；I 分支处理光照强度信息。
    def __init__(
        self,
        channels=(36, 36, 72, 144),  # 每一层 U-Net 的通道数配置：ch1, ch2, ch3, ch4
        heads=(1, 2, 4, 8),          # 每一层 LCA 注意力头数配置：head1, head2, head3, head4
        norm: bool = False,          # 是否在上下采样模块中使用归一化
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

    def forward(self, hvi: torch.Tensor):
        # hvi：输入的 HVI 图像/特征，形状一般为 [B, 3, H, W]
        # 其中 hvi[:, 0:1] 是 H，hvi[:, 1:2] 是 V，hvi[:, 2:3] 是 I

        illum = hvi[:, 2:3, :, :]  # 取出 I 光照通道；输入 [B, 3, H, W]，输出 [B, 1, H, W]

        # -----------------------------
        # 第一层编码：原分辨率 H × W
        # -----------------------------

        i0 = self.i_enc0(illum)  # I 分支浅层特征提取；输入 [B, 1, H, W]，输出 [B, ch1, H, W]
        i1 = self.i_enc1(i0)     # I 分支第一次下采样；输入 [B, ch1, H, W]，输出 [B, ch2, H/2, W/2]

        hv0 = self.hv_enc0(hvi)  # HV 分支浅层特征提取；输入 [B, 3, H, W]，输出 [B, ch1, H, W]
        hv1 = self.hv_enc1(hv0)  # HV 分支第一次下采样；输入 [B, ch1, H, W]，输出 [B, ch2, H/2, W/2]

        i_skip0 = i0             # 保存 I 分支原分辨率 skip；形状 [B, ch1, H, W]
        hv_skip0 = hv0           # 保存 HV 分支原分辨率 skip；形状 [B, ch1, H, W]

        # -----------------------------
        # 第二层编码：H/2 × W/2，第一次 I-HV 交叉注意力
        # -----------------------------

        i2 = self.i_lca1(i1, hv1)      # 用 HV 特征引导 I 特征；输入 i1/hv1 [B, ch2, H/2, W/2]，输出 i2 [B, ch2, H/2, W/2]
        hv2 = self.hv_lca1(hv1, i1)    # 用 I 特征引导 HV 特征；输入 hv1/i1 [B, ch2, H/2, W/2]，输出 hv2 [B, ch2, H/2, W/2]

        i_skip1 = i2                   # 保存 I 分支 H/2 分辨率 skip；形状 [B, ch2, H/2, W/2]
        hv_skip1 = hv2                 # 保存 HV 分支 H/2 分辨率 skip；形状 [B, ch2, H/2, W/2]

        i2 = self.i_enc2(i2)           # I 分支第二次下采样；输入 [B, ch2, H/2, W/2]，输出 [B, ch3, H/4, W/4]
        hv2 = self.hv_enc2(hv2)        # HV 分支第二次下采样；输入 [B, ch2, H/2, W/2]，输出 [B, ch3, H/4, W/4]

        # -----------------------------
        # 第三层编码：H/4 × W/4，第二次 I-HV 交叉注意力
        # -----------------------------

        i3 = self.i_lca2(i2, hv2)      # 用 HV 特征引导 I 特征；输入 [B, ch3, H/4, W/4]，输出 [B, ch3, H/4, W/4]
        hv3 = self.hv_lca2(hv2, i2)    # 用 I 特征引导 HV 特征；输入 [B, ch3, H/4, W/4]，输出 [B, ch3, H/4, W/4]

        i_skip2 = i3                   # 保存 I 分支 H/4 分辨率 skip；形状 [B, ch3, H/4, W/4]
        hv_skip2 = hv3                 # 保存 HV 分支 H/4 分辨率 skip；形状 [B, ch3, H/4, W/4]

        i3 = self.i_enc3(i3)           # I 分支第三次下采样；输入 [B, ch3, H/4, W/4]，输出 [B, ch4, H/8, W/8]
        hv3 = self.hv_enc3(hv3)        # HV 分支第三次下采样；输入 [B, ch3, H/4, W/4]，输出 [B, ch4, H/8, W/8]

        # -----------------------------
        # 瓶颈层：H/8 × W/8，第三次交叉注意力
        # -----------------------------

        i4 = self.i_lca3(i3, hv3)      # 用 HV 深层特征引导 I 深层特征；输出 [B, ch4, H/8, W/8]
        hv4 = self.hv_lca3(hv3, i3)    # 用 I 深层特征引导 HV 深层特征；输出 [B, ch4, H/8, W/8]

        # -----------------------------
        # 瓶颈层再次交叉注意力：进一步交换 I/HV 高层语义信息
        # -----------------------------

        i4_next = self.i_lca4(i4, hv4)      # 再次用 HV 引导 I；输入 [B, ch4, H/8, W/8]，输出 [B, ch4, H/8, W/8]
        hv4_next = self.hv_lca4(hv4, i4)    # 再次用 I 引导 HV；输入 [B, ch4, H/8, W/8]，输出 [B, ch4, H/8, W/8]

        i4 = i4_next                        # 更新 I 分支瓶颈特征；形状 [B, ch4, H/8, W/8]
        hv4 = hv4_next                      # 更新 HV 分支瓶颈特征；形状 [B, ch4, H/8, W/8]

        # -----------------------------
        # 第一层解码：从 H/8 恢复到 H/4，并融合 skip
        # -----------------------------

        hv3 = self.hv_dec3(hv4, hv_skip2)  # HV 分支上采样并融合 H/4 skip；输出 [B, ch3, H/4, W/4]
        i3 = self.i_dec3(i4, i_skip2)      # I 分支上采样并融合 H/4 skip；输出 [B, ch3, H/4, W/4]

        # -----------------------------
        # 解码阶段 H/4 × W/4，第四次交叉注意力
        # -----------------------------

        i2 = self.i_lca5(i3, hv3)          # 用 HV 解码特征引导 I 解码特征；输出 [B, ch3, H/4, W/4]
        hv2 = self.hv_lca5(hv3, i3)        # 用 I 解码特征引导 HV 解码特征；输出 [B, ch3, H/4, W/4]

        # -----------------------------
        # 第二层解码：从 H/4 恢复到 H/2，并融合 skip
        # -----------------------------

        hv2 = self.hv_dec2(hv2, hv_skip1)  # HV 分支上采样并融合 H/2 skip；输出 [B, ch2, H/2, W/2]
        i2 = self.i_dec2(i2, i_skip1)      # I 分支上采样并融合 H/2 skip；输出 [B, ch2, H/2, W/2]

        # -----------------------------
        # 解码阶段 H/2 × W/2，第五次交叉注意力
        # -----------------------------

        i1 = self.i_lca6(i2, hv2)          # 用 HV 特征引导 I 特征；输出 [B, ch2, H/2, W/2]
        hv1 = self.hv_lca6(hv2, i2)        # 用 I 特征引导 HV 特征；输出 [B, ch2, H/2, W/2]

        # -----------------------------
        # 第三层解码：从 H/2 恢复到 H，并融合最浅层 skip
        # -----------------------------

        i1 = self.i_dec1(i1, i_skip0)      # I 分支上采样并融合原分辨率 skip；输出 [B, ch1, H, W]
        hv1 = self.hv_dec1(hv1, hv_skip0)  # HV 分支上采样并融合原分辨率 skip；输出 [B, ch1, H, W]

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
        self.hvi_enhance_net = HVIEnhanceUNet(channels=(36, 36, 72, 144), heads=(1, 2, 4, 8))
        self.gt1enhance = GT1EnhanceNet(num=32)

    def forward(self, input: torch.Tensor):
        x = self.N_net(input) #这里面其实就是一个transformer+conv，从效果来看，没有明显的效果，而且感觉有点复杂了，感觉可以选择一些简单的好一点的网

        L = torch.clamp(self.L_net(x), 1e-4, 1.0)
        hvi_low = self.hvi.HVITWithIllum(x, L)
        hv_low = hvi_low[:, :2, :, :]

        hv_enh, Len = self.hvi_enhance_net(hvi_low)
        Len = torch.clamp(Len, 1e-4, 1.0)

        low_recon = self.hvi.PHVIT(hvi_low)
        output_hvi = torch.cat([hv_enh, Len], dim=1)
        I = self.hvi.PHVIT(output_hvi)

        gt1 = torch.clamp(x.detach() / (L.detach() + 1e-4), 0.0, 1.0)
        """这里加一个小trick"""
        scale = 5.0 / 6.0
        gt1 = torch.clamp(gt1 * scale, 0.0, 1.0)

        # 注释掉下一行就可以关闭这一步伪 gt1 微调
        gt1_train = self.gt1enhance(gt1)

        with torch.no_grad():
            gt1_fix = gt1.detach()
            gt1_hv = self.hvi.HVITWithIllum(gt1_fix, Len)[:, :2, :, :]

        return L, Len, hv_low, hv_enh, x, low_recon, gt1_fix, gt1_train, gt1_hv, I#光照，增强后光照，hv_low, hv_enh，去噪后input,low_recon, 固定gt1,可训练gt1, gt1_hv,最后结果
