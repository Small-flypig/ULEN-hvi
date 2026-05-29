import numbers

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

try:
    from .HVI_transform import RGB_HVI
except ImportError:
    from HVI_transform import RGB_HVI


def to3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFreeLayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFreeLayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBiasLayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBiasLayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class RestormerLayerNorm(nn.Module):
    def __init__(self, dim, layer_norm_type):
        super(RestormerLayerNorm, self).__init__()
        if layer_norm_type == 'BiasFree':
            self.body = BiasFreeLayerNorm(dim)
        else:
            self.body = WithBiasLayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to4d(self.body(to3d(x)), h, w)


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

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
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            dim * 3,
            dim * 3,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=dim * 3,
            bias=bias,
        )
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = attn @ v
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out = self.project_out(out)
        return out


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, layer_norm_type):
        super(TransformerBlock, self).__init__()

        self.norm1 = RestormerLayerNorm(dim, layer_norm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = RestormerLayerNorm(dim, layer_norm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)
        self.skip_scale = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.skip_scale2 = nn.Parameter(torch.ones(1, dim, 1, 1))

    def forward(self, x):
        x = x * self.skip_scale + self.attn(self.norm1(x))
        x = x * self.skip_scale2 + self.ffn(self.norm2(x))
        return x


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)
        return x


class N_net(nn.Module):
    def __init__(
        self,
        num=64,
        num_heads=1,
        num_blocks=2,
        inp_channels=3,
        out_channels=3,
        ffn_expansion_factor=2.66,
        bias=False,
        layer_norm_type='WithBias',
    ):
        super(N_net, self).__init__()
        self.patch_embed = OverlapPatchEmbed(inp_channels, num)
        self.encoder = nn.Sequential(
            *[
                TransformerBlock(
                    dim=num,
                    num_heads=num_heads,
                    ffn_expansion_factor=ffn_expansion_factor,
                    bias=bias,
                    layer_norm_type=layer_norm_type,
                )
                for i in range(num_blocks)
            ]
        )
        self.output = nn.Conv2d(num, out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, input):
        x = self.patch_embed(input)
        x = self.encoder(x)
        out = self.output(x)
        return torch.sigmoid(out) + input


class ChannelLayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6):
        super(ChannelLayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(1, keepdim=True)
        var = (x - mean).pow(2).mean(1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class NormDownsample(nn.Module):
    def __init__(self, in_ch, out_ch, scale=0.5, use_norm=False):
        super(NormDownsample, self).__init__()
        self.prelu = nn.PReLU()
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.UpsamplingBilinear2d(scale_factor=scale),
        )
        self.norm = ChannelLayerNorm(out_ch) if use_norm else nn.Identity()

    def forward(self, x):
        x = self.prelu(self.down(x))
        return self.norm(x)


class NormUpsample(nn.Module):
    def __init__(self, in_ch, out_ch, scale=2, use_norm=False):
        super(NormUpsample, self).__init__()
        self.prelu = nn.PReLU()
        self.up_scale = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.UpsamplingBilinear2d(scale_factor=scale),
        )
        self.up = nn.Conv2d(out_ch * 2, out_ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.norm = ChannelLayerNorm(out_ch) if use_norm else nn.Identity()

    def forward(self, x, y):
        x = self.up_scale(x)
        x = torch.cat([x, y], dim=1)
        x = self.prelu(self.up(x))
        return self.norm(x)


class CAB(nn.Module):
    def __init__(self, dim, num_heads, bias=False):
        super(CAB, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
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

    def forward(self, x, y):
        b, c, h, w = x.shape

        q = self.q_dwconv(self.q(x))
        kv = self.kv_dwconv(self.kv(y))
        k, v = kv.chunk(2, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = F.softmax(attn, dim=-1)

        out = attn @ v
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        return self.project_out(out)


class IEL(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=2.66, bias=False):
        super(IEL, self).__init__()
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

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x1 = self.tanh(self.dwconv1(x1)) + x1
        x2 = self.tanh(self.dwconv2(x2)) + x2
        x = x1 * x2
        return self.project_out(x)


class HVLCA(nn.Module):
    def __init__(self, dim, num_heads, bias=False):
        super(HVLCA, self).__init__()
        self.norm = ChannelLayerNorm(dim)
        self.ffn = CAB(dim, num_heads, bias=bias)
        self.gdfn = IEL(dim, bias=bias)

    def forward(self, x, y):
        x = x + self.ffn(self.norm(x), self.norm(y))
        x = self.gdfn(self.norm(x))
        return x


class ILCA(nn.Module):
    def __init__(self, dim, num_heads, bias=False):
        super(ILCA, self).__init__()
        self.norm = ChannelLayerNorm(dim)
        self.ffn = CAB(dim, num_heads, bias=bias)
        self.gdfn = IEL(dim, bias=bias)

    def forward(self, x, y):
        x = x + self.ffn(self.norm(x), self.norm(y))
        x = x + self.gdfn(self.norm(x))
        return x


class HVIEnhanceUNet(nn.Module):
    def __init__(self, channels=(36, 36, 72, 144), heads=(1, 2, 4, 8), norm=False):
        super(HVIEnhanceUNet, self).__init__()

        ch1, ch2, ch3, ch4 = channels
        head1, head2, head3, head4 = heads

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

    def forward(self, hvi):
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

        i4 = self.i_lca4(i4, hv4)
        hv4 = self.hv_lca4(hv4, i4)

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
        super(net, self).__init__()
        self.N_net = N_net(num=64)
        self.hvi = RGB_HVI()
        self.hvi_enhance_net = HVIEnhanceUNet(
            channels=(36, 36, 72, 144),
            heads=(1, 2, 4, 8),
        )

    def forward(self, input):
        x = self.N_net(input)

        # hvi_low: [B,3,H,W], channels = [H, V, I]
        hvi_low = self.hvi.HVIT(x)
        hv_low = hvi_low[:, :2, :, :]
        L = torch.clamp(hvi_low[:, 2:3, :, :], 1e-4, 1.0)

        hv_enh, Len = self.hvi_enhance_net(hvi_low)
        Len = torch.clamp(Len, 1e-4, 1.0)

        low_recon = self.hvi.PHVIT(hvi_low)
        output_hvi = torch.cat([hv_enh, Len], dim=1)
        I = self.hvi.PHVIT(output_hvi)

        with torch.no_grad():
            gt1 = torch.clamp(x / (L + 1e-4), 0.0, 1.0)
            gt1_hv = self.hvi.HVIT(gt1)[:, :2, :, :]

        return L, Len, hv_low, hv_enh, x, low_recon, gt1, gt1_hv, I
