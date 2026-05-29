import torch
import torch.nn as nn


class ZeroMeanPoissonGaussianNoise(nn.Module):
    def __init__(
        self,
        poisson_min=0.006,
        poisson_max=0.02,
        gaussian_min=0.003,
        gaussian_max=0.012,
        chroma_scale=0.02,
        noise_scale=0.05,
    ):
        super(ZeroMeanPoissonGaussianNoise, self).__init__()
        self.poisson_min = poisson_min
        self.poisson_max = poisson_max
        self.gaussian_min = gaussian_min
        self.gaussian_max = gaussian_max
        self.chroma_scale = chroma_scale
        self.noise_scale = noise_scale

    def sampleUniform(self, image, min_value, max_value):
        # image:       [B,3,H,W]
        # 输出:        [B,1,1,1]，每张图采样一个噪声强度
        b = image.shape[0]
        value = torch.rand(b, 1, 1, 1, device=image.device, dtype=image.dtype)
        value = min_value + (max_value - min_value) * value
        return value * self.noise_scale

    def forward(self, image):
        # image:          [B,3,H,W]，输入图像，范围一般是 [0,1]
        #
        # sigma_p:        [B,1,1,1]，Poisson 噪声强度
        # sigma_g:        [B,1,1,1]，Gaussian 噪声强度
        # luma:           [B,1,H,W]，亮度图，用来生成亮度主导的 Poisson 噪声
        # poisson_noise:  [B,1,H,W]，Poisson 噪声，理论期望为 0
        # gray_noise:     [B,1,H,W]，0 均值灰度 Gaussian 噪声
        # chroma_noise:   [B,3,H,W]，0 均值弱彩色 Gaussian 噪声
        # noise:          [B,3,H,W]，最终加入的 0 均值噪声
        # noisy:          [B,3,H,W]，加噪后的图像
        sigma_p = self.sampleUniform(image, self.poisson_min, self.poisson_max)
        sigma_g = self.sampleUniform(image, self.gaussian_min, self.gaussian_max)

        r = image[:, 0:1, :, :]
        g = image[:, 1:2, :, :]
        b = image[:, 2:3, :, :]
        luma = 0.299 * r + 0.587 * g + 0.114 * b

        poisson_lambda = torch.clamp(luma / torch.clamp(sigma_p, min=1e-8), min=0.0)
        poisson_sample = torch.poisson(poisson_lambda.float()).to(dtype=image.dtype) * sigma_p
        poisson_noise = poisson_sample - luma

        gray_noise = torch.randn_like(luma) * sigma_g
        chroma_noise = torch.randn_like(image) * sigma_g * self.chroma_scale

        noise = poisson_noise + gray_noise + chroma_noise
        noise = noise - noise.mean(dim=(1, 2, 3), keepdim=True)

        noisy = torch.clamp(image + noise, 0.0, 1.0)
        return noisy
