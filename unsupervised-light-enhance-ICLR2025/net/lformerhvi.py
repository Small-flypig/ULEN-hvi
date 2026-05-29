import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

try:
    from .lformer import L_net, N_net, L_enhance_net, F_light_prior_estimater
except ImportError:
    from lformer import L_net, N_net, L_enhance_net, F_light_prior_estimater


class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_first"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)

        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class NormDownsample(nn.Module):
    def __init__(self, in_ch, out_ch, scale=0.5, use_norm=False):
        super().__init__()
        self.use_norm = use_norm
        if self.use_norm:
            self.norm = LayerNorm(out_ch)
        self.prelu = nn.PReLU()
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.UpsamplingBilinear2d(scale_factor=scale),
        )

    def forward(self, x):
        x = self.prelu(self.down(x))
        if self.use_norm:
            x = self.norm(x)
        return x


class NormUpsample(nn.Module):
    def __init__(self, in_ch, out_ch, scale=2, use_norm=False):
        super().__init__()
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
        x = self.prelu(self.up(x))
        if self.use_norm:
            x = self.norm(x)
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
        return self.project_out(x1 * x2)


class HVLCA(nn.Module):
    def __init__(self, dim, num_heads, bias=False):
        super().__init__()
        self.norm = LayerNorm(dim)
        self.ffn = CAB(dim, num_heads, bias=bias)
        self.gdfn = IEL(dim, bias=bias)

    def forward(self, x, y):
        x = x + self.ffn(self.norm(x), self.norm(y))
        x = x + self.gdfn(self.norm(x))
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


class ReflectanceCrossUNet(nn.Module):
    def __init__(self, channels=(36, 36, 72, 144), heads=(1, 2, 4, 8), prior_ch=64, norm=False):
        super().__init__()

        ch1, ch2, ch3, ch4 = channels
        _, head2, head3, head4 = heads

        # x 分支：输入去噪后的 RGB 图像 x，最后只从这个分支输出反射层 R
        self.x_enc0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(3, ch1, 3, stride=1, padding=0, bias=False),
        )
        self.x_enc1 = NormDownsample(ch1, ch2, use_norm=norm)
        self.x_enc2 = NormDownsample(ch2, ch3, use_norm=norm)
        self.x_enc3 = NormDownsample(ch3, ch4, use_norm=norm)

        self.x_dec3 = NormUpsample(ch4, ch3, use_norm=norm)
        self.x_dec2 = NormUpsample(ch3, ch2, use_norm=norm)
        self.x_dec1 = NormUpsample(ch2, ch1, use_norm=norm)
        self.x_out = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(ch1, 3, 3, stride=1, padding=0, bias=False),
        )

        # prior 分支：输入先验特征 y，只参与交叉注意力，不输出先验结果
        self.prior_enc0 = nn.Sequential(
            nn.Conv2d(prior_ch, ch1, 1, 1, 0, bias=False),
            nn.PReLU(),
        )
        self.prior_enc1 = NormDownsample(ch1, ch2, use_norm=norm)
        self.prior_enc2 = NormDownsample(ch2, ch3, use_norm=norm)
        self.prior_enc3 = NormDownsample(ch3, ch4, use_norm=norm)

        self.prior_dec3 = NormUpsample(ch4, ch3, use_norm=norm)
        self.prior_dec2 = NormUpsample(ch3, ch2, use_norm=norm)
        self.prior_dec1 = NormUpsample(ch2, ch1, use_norm=norm)

        self.x_lca1 = ILCA(ch2, head2)
        self.x_lca2 = ILCA(ch3, head3)
        self.x_lca3 = ILCA(ch4, head4)
        self.x_lca4 = ILCA(ch4, head4)
        self.x_lca5 = ILCA(ch3, head3)
        self.x_lca6 = ILCA(ch2, head2)

        self.prior_lca1 = ILCA(ch2, head2)
        self.prior_lca2 = ILCA(ch3, head3)
        self.prior_lca3 = ILCA(ch4, head4)
        self.prior_lca4 = ILCA(ch4, head4)
        self.prior_lca5 = ILCA(ch3, head3)
        self.prior_lca6 = ILCA(ch2, head2)

    def forward(self, x, prior):
        # x: 输入 RGB 图像 [B,3,H,W]
        # prior: 先验特征 [B,64,H,W]
        # 输出: 预测反射层 R [B,3,H,W]，prior 分支不输出
        x0 = self.x_enc0(x)
        p0 = self.prior_enc0(prior)

        x1 = self.x_enc1(x0)
        p1 = self.prior_enc1(p0)
        x1 = self.x_lca1(x1, p1)
        p1 = self.prior_lca1(p1, x1)
        x_skip0 = x0
        x_skip1 = x1
        p_skip0 = p0
        p_skip1 = p1

        x2 = self.x_enc2(x1)
        p2 = self.prior_enc2(p1)
        x2 = self.x_lca2(x2, p2)
        p2 = self.prior_lca2(p2, x2)
        x_skip2 = x2
        p_skip2 = p2

        x3 = self.x_enc3(x2)
        p3 = self.prior_enc3(p2)
        x3 = self.x_lca3(x3, p3)
        p3 = self.prior_lca3(p3, x3)

        x4 = self.x_lca4(x3, p3)
        p4 = self.prior_lca4(p3, x4)

        x3 = self.x_dec3(x4, x_skip2)
        p3 = self.prior_dec3(p4, p_skip2)
        x3 = self.x_lca5(x3, p3)
        p3 = self.prior_lca5(p3, x3)

        x2 = self.x_dec2(x3, x_skip1)
        p2 = self.prior_dec2(p3, p_skip1)
        x2 = self.x_lca6(x2, p2)
        p2 = self.prior_lca6(p2, x2)

        x1 = self.x_dec1(x2, x_skip0)
        p1 = self.prior_dec1(p2, p_skip0)
        _ = p1

        return self.x_out(x1)


class R_net_reflectance(nn.Module):
    def __init__(self, channels=(36, 36, 72, 144), heads=(1, 2, 4, 8), prior_ch=64, norm=False):
        super().__init__()
        self.reflectance_unet = ReflectanceCrossUNet(
            channels=channels,
            heads=heads,
            prior_ch=prior_ch,
            norm=norm,
        )

    def forward(self, input, fea):
        return self.reflectance_unet(input, fea)


class net(nn.Module):
    def __init__(self):
        super().__init__()
        self.L_net = L_net(num=48)
        self.R_net = R_net_reflectance(channels=(36, 36, 72, 144), heads=(1, 2, 4, 8), prior_ch=64)
        self.N_net = N_net(num=64)
        self.illp = F_light_prior_estimater(n_fea_middle=64)
        self.L_enhance_net = L_enhance_net(in_channel=1, num=32)

    def forward(self, input):
        x = self.N_net(input)
        y, _ = self.illp(x)
        L = self.L_net(x)
        R = self.R_net(x, y)
        alpha = self.L_enhance_net(L)
        I = torch.pow(L, alpha) * R
        return L, L, R, x, I
