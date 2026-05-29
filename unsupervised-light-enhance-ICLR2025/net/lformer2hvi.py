import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

try:
    from .lformer import L_net, N_net, dct_2d, idct_2d
except ImportError:
    from lformer import L_net, N_net, dct_2d, idct_2d


def _freq_mask_like(dct: torch.Tensor) -> torch.Tensor:
    h, w = dct.shape[-2], dct.shape[-1]
    vertical = torch.arange(0, h, device=dct.device)[..., None].repeat(1, w)
    horizontal = torch.arange(0, w, device=dct.device)[None, ...].repeat(h, 1)
    mask = vertical + horizontal
    while mask.ndim != dct.ndim:
        mask = mask.unsqueeze(0)
    return mask


def low_pass_device_safe(dct: torch.Tensor, threshold: int) -> torch.Tensor:
    h, w = dct.shape[-2], dct.shape[-1]
    threshold = int(max(0, min(int(threshold), h + w - 2)))
    mask = _freq_mask_like(dct)
    return torch.where(mask > threshold, torch.zeros_like(dct), dct)


def high_pass_device_safe(dct: torch.Tensor, threshold: int) -> torch.Tensor:
    h, w = dct.shape[-2], dct.shape[-1]
    threshold = int(max(0, min(int(threshold), h + w - 2)))
    mask = _freq_mask_like(dct)
    return torch.where(mask < threshold, torch.zeros_like(dct), dct)


def shuffle_one_frequency_level_device_safe(n: int, dct_tensor: torch.Tensor) -> torch.Tensor:
    h_num = torch.arange(n + 1, device=dct_tensor.device)
    h_num = h_num[torch.randperm(n + 1, device=dct_tensor.device)]
    v_num = n - h_num
    dct_tensor_copy = dct_tensor.clone()
    for i in range(n + 1):
        dct_tensor[:, :, i, n - i] = dct_tensor_copy[:, :, v_num[i], h_num[i]]
    return dct_tensor


def low_pass_and_shuffle_device_safe(dct: torch.Tensor, threshold: int) -> torch.Tensor:
    h, w = dct.shape[-2], dct.shape[-1]
    threshold = int(max(0, min(int(threshold), h + w - 2)))
    dct = low_pass_device_safe(dct, threshold)
    for i in range(threshold + 1):
        dct = shuffle_one_frequency_level_device_safe(i, dct)
    return dct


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

        self.conv1 = nn.Conv2d(21, n_fea_middle, kernel_size=1, bias=True)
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
        depth = max(1, min(h, w) // 10)
        mean_c = img.mean(dim=1, keepdim=True)

        f0 = dct_2d(img, norm="ortho")
        f1 = low_pass_device_safe(f0, 3 * depth)
        f2 = low_pass_and_shuffle_device_safe(f0, depth)
        f3 = high_pass_device_safe(low_pass_device_safe(f0, 4 * depth), 2 * depth)
        f4 = high_pass_device_safe(f0, 5 * depth)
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


class LayerNorm(nn.Module):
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
        x = self.down(x)
        x = self.prelu(x)
        if self.use_norm:
            return self.norm(x)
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
        x = self.up(x)
        x = self.prelu(x)
        if self.use_norm:
            return self.norm(x)
        return x


class CAB(nn.Module):
    def __init__(self, dim, num_heads, bias):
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
        x = x1 * x2
        return self.project_out(x)


class CrossBranchBlock(nn.Module):
    def __init__(self, dim, num_heads, bias=False):
        super().__init__()
        self.norm = LayerNorm(dim)
        self.gdfn = IEL(dim)
        self.ffn = CAB(dim, num_heads, bias=bias)

    def forward(self, x, y):
        # x: 当前分支特征 [B,C,H,W]
        # y: 另一个分支特征 [B,C,H,W]，作为 K/V 做通道交叉注意力
        x = x + self.ffn(self.norm(x), self.norm(y))
        x = x + self.gdfn(self.norm(x))
        return x


class ReflectanceCIDNet(nn.Module):
    def __init__(
        self,
        channels=(36, 36, 72, 144),
        heads=(1, 2, 4, 8),
        prior_ch=64,
        norm=False,
    ):
        super().__init__()

        ch1, ch2, ch3, ch4 = channels
        _, head2, head3, head4 = heads

        # x 分支，输入是 RGB 图像 x，不做 HVI 变换，最后只从这个分支输出反射层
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

        # prior 分支，输入是 ReflectancePriorEstimator 得到的先验特征 y
        # 这个分支只用于和 x 分支做交叉注意力，不单独输出先验图
        self.prior_enc0 = nn.Sequential(
            nn.Conv2d(prior_ch, ch1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.PReLU(ch1),
        )
        self.prior_enc1 = NormDownsample(ch1, ch2, use_norm=norm)
        self.prior_enc2 = NormDownsample(ch2, ch3, use_norm=norm)
        self.prior_enc3 = NormDownsample(ch3, ch4, use_norm=norm)

        self.prior_dec3 = NormUpsample(ch4, ch3, use_norm=norm)
        self.prior_dec2 = NormUpsample(ch3, ch2, use_norm=norm)
        self.prior_dec1 = NormUpsample(ch2, ch1, use_norm=norm)

        self.x_cross1 = CrossBranchBlock(ch2, head2)
        self.x_cross2 = CrossBranchBlock(ch3, head3)
        self.x_cross3 = CrossBranchBlock(ch4, head4)
        self.x_cross4 = CrossBranchBlock(ch4, head4)
        self.x_cross5 = CrossBranchBlock(ch3, head3)
        self.x_cross6 = CrossBranchBlock(ch2, head2)

        self.prior_cross1 = CrossBranchBlock(ch2, head2)
        self.prior_cross2 = CrossBranchBlock(ch3, head3)
        self.prior_cross3 = CrossBranchBlock(ch4, head4)
        self.prior_cross4 = CrossBranchBlock(ch4, head4)
        self.prior_cross5 = CrossBranchBlock(ch3, head3)
        self.prior_cross6 = CrossBranchBlock(ch2, head2)

    def forward(self, x, prior):
        # x: 输入 RGB 图像 [B,3,H,W]
        # prior: 反射层先验特征 [B,64,H,W]
        # 输出: 预测反射层 R [B,3,H,W]，prior 分支不单独输出
        x0 = self.x_enc0(x)
        p0 = self.prior_enc0(prior)

        x1 = self.x_enc1(x0)
        p1 = self.prior_enc1(p0)
        x1 = self.x_cross1(x1, p1)
        p1 = self.prior_cross1(p1, x1)
        x_skip0 = x0
        x_skip1 = x1
        p_skip0 = p0
        p_skip1 = p1

        x2 = self.x_enc2(x1)
        p2 = self.prior_enc2(p1)
        x2 = self.x_cross2(x2, p2)
        p2 = self.prior_cross2(p2, x2)
        x_skip2 = x2
        p_skip2 = p2

        x3 = self.x_enc3(x2)
        p3 = self.prior_enc3(p2)
        x3 = self.x_cross3(x3, p3)
        p3 = self.prior_cross3(p3, x3)

        x4 = self.x_cross4(x3, p3)
        p4 = self.prior_cross4(p3, x4)

        x3 = self.x_dec3(x4, x_skip2)
        p3 = self.prior_dec3(p4, p_skip2)
        x3 = self.x_cross5(x3, p3)
        p3 = self.prior_cross5(p3, x3)

        x2 = self.x_dec2(x3, x_skip1)
        p2 = self.prior_dec2(p3, p_skip1)
        x2 = self.x_cross6(x2, p2)
        p2 = self.prior_cross6(p2, x2)

        x1 = self.x_dec1(x2, x_skip0)
        p1 = self.prior_dec1(p2, p_skip0)
        _ = p1

        return self.x_out(x1)


class net(nn.Module):
    def __init__(self):
        super().__init__()
        self.L_net = L_net(num=48)
        self.R_net = ReflectanceCIDNet(prior_ch=64)
        self.N_net = N_net(num=64)
        self.illp = ReflectancePriorEstimator(n_fea_middle=64)
        self.L_enhance_net = LEnhanceUNet(in_channel=1, factors=5, base_ch=3)

    def forward(self, input):
        x = self.N_net(input)
        y, _ = self.illp(x)
        L = self.L_net(x)
        R = self.R_net(x, y)
        el = self.L_enhance_net(L)
        I = el * R
        return L, el, R, x, I

