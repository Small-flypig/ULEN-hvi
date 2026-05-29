import torch
import torch.nn as nn

try:
    from .lformer import (
        L_net,
        R_net,
        N_net,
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


class net(nn.Module):
    def __init__(self):
        super(net, self).__init__()
        self.L_net = L_net(num=48)
        self.R_net = R_net(num=64)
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
