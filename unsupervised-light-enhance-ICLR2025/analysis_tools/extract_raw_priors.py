import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F


def loadImageAsTensor(image_path):
    # 输入:
    #   image_path: 图片路径
    #
    # 输出:
    #   img: [1,3,H,W]，RGB 图像，数值范围 [0,1]
    img = Image.open(image_path).convert("RGB")
    img = np.asarray(img).astype(np.float32) / 255.0
    img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    return img


def saveGrayMap(x, save_path, normalize=False):
    # 输入:
    #   x: [1,1,H,W]，单通道先验图
    #
    # 输出:
    #   保存为灰度 png 图片
    x = x.detach().cpu()[0, 0].float().numpy()

    if normalize:
        x_min = float(x.min())
        x_max = float(x.max())
        if x_max - x_min < 1e-12:
            x = np.zeros_like(x)
        else:
            x = (x - x_min) / (x_max - x_min)
    else:
        x = np.clip(x, 0.0, 1.0)

    x = (x * 255.0).round().clip(0, 255).astype(np.uint8)
    Image.fromarray(x).save(save_path)


def computeGradientPrior(image):
    # 输入:
    #   image: [B,3,H,W]，RGB 图像，数值范围 [0,1]
    #
    # 输出:
    #   gradient: [B,1,H,W]，灰度图 Sobel 梯度结构先验
    gray = 0.299 * image[:, 0:1, :, :] + 0.587 * image[:, 1:2, :, :] + 0.114 * image[:, 2:3, :, :]

    sobel_x = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        dtype=image.dtype,
        device=image.device,
    ).view(1, 1, 3, 3)
    sobel_y = torch.tensor(
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
        dtype=image.dtype,
        device=image.device,
    ).view(1, 1, 3, 3)

    grad_x = F.conv2d(gray, sobel_x, padding=1)
    grad_y = F.conv2d(gray, sobel_y, padding=1)
    gradient = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
    return gradient


def gaussianBasisFilters(scale, device, dtype, k=3):
    # 输入:
    #   scale: [1]，控制高斯核尺度
    #
    # 输出:
    #   basis_filter: [3,1,K,K]
    #   第 0 通道是高斯平滑核，第 1/2 通道是两个方向的导数核
    std = torch.pow(torch.tensor(2.0, dtype=dtype, device=device), scale)
    filtersize = torch.ceil(k * std + 0.5)

    x = torch.arange(
        start=-filtersize.item(),
        end=filtersize.item() + 1,
        dtype=dtype,
        device=device,
    )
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
    # 输入:
    #   batch: [B,3,H,W]，三个通道分别是 E, El, Ell
    #   scale: [B]，每张图对应一个高斯尺度
    #
    # 输出:
    #   E_out, El_out, Ell_out: 每个都是 [B,3,H,W]
    E, El, Ell = torch.split(batch, 1, dim=1)
    E_out = []
    El_out = []
    Ell_out = []

    for i in range(len(scale)):
        w = gaussianBasisFilters(scale=scale[i:i + 1], device=batch.device, dtype=batch.dtype)
        pad = int(w.shape[2] / 2)
        E_out.append(F.conv2d(input=E[i:i + 1], weight=w, padding=pad))
        El_out.append(F.conv2d(input=El[i:i + 1], weight=w, padding=pad))
        Ell_out.append(F.conv2d(input=Ell[i:i + 1], weight=w, padding=pad))

    return torch.cat(E_out, dim=0), torch.cat(El_out, dim=0), torch.cat(Ell_out, dim=0)


def hatWw(E, Ex, Ey):
    # 输入:
    #   E, Ex, Ey: [B,1,H,W]
    #
    # 输出:
    #   Ww: [B,1,H,W]
    eps = 1e-4
    Wx = Ex / (E + eps)
    Wy = Ey / (E + eps)
    return Wx ** 2 + Wy ** 2


def computeWPrior(image, scale_value=0.0):
    # 输入:
    #   image: [B,3,H,W]，RGB 图像，数值范围 [0,1]
    #   scale_value: 固定高斯尺度，默认 0.0，不使用任何卷积网络预测尺度
    #
    # 输出:
    #   w_prior: [B,1,H,W]，priorq.py 中 W 结构先验的公式结果
    b = image.shape[0]
    gcm = torch.tensor(
        [
            [0.06, 0.63, 0.27],
            [0.30, 0.04, -0.35],
            [0.34, -0.60, 0.17],
        ],
        dtype=image.dtype,
        device=image.device,
    )

    image_flat = image.reshape(image.shape[:2] + (-1,))
    image_e = torch.matmul(gcm, image_flat)
    image_e = image_e.reshape((b, 3) + image.shape[2:])

    scale = torch.full((b,), float(scale_value), dtype=image.dtype, device=image.device)
    E_out, El_out, Ell_out = convolveGaussianFilters(image_e.float(), scale.float())
    E, Ex, Ey = torch.split(E_out, 1, dim=1)

    w_prior = torch.atan(hatWw(E, Ex, Ey))
    return w_prior.to(dtype=image.dtype)


def computeLightPrior(image, scale_value=0.0):
    # 输入:
    #   image: [B,3,H,W]，RGB 图像，数值范围 [0,1]
    #
    # 输出:
    #   light_prior: [B,3,H,W]
    #   第 0 通道: lmax = max(R,G,B)
    #   第 1 通道: gradient 结构梯度先验
    #   第 2 通道: w_prior 结构先验
    #
    #   y709: [B,1,H,W]，Rec.709 亮度图，单独返回用于和 lmax 比较
    r = image[:, 0:1, :, :]
    g = image[:, 1:2, :, :]
    b = image[:, 2:3, :, :]

    lmax = torch.max(image, dim=1, keepdim=True)[0]
    y709 = 0.2126 * r + 0.7152 * g + 0.0722 * b
    gradient = computeGradientPrior(image)
    w_prior = computeWPrior(image, scale_value=scale_value)
    light_prior = torch.cat([lmax, gradient, w_prior], dim=1)
    return light_prior, lmax, y709, gradient, w_prior


def computeColorPrior(image, eps=1e-6):
    # 输入:
    #   image: [B,3,H,W]，RGB 图像，数值范围 [0,1]
    #
    # 输出:
    #   color_prior: [B,3,H,W]
    #   第 0 通道: r_ratio = R / (R+G+B+eps)
    #   第 1 通道: g_ratio = G / (R+G+B+eps)
    #   第 2 通道: sat = (max(R,G,B)-min(R,G,B)) / (max(R,G,B)+eps)
    r = image[:, 0:1, :, :]
    g = image[:, 1:2, :, :]

    denom = image.sum(dim=1, keepdim=True).clamp_min(eps)
    r_ratio = r / denom
    g_ratio = g / denom

    mx = torch.max(image, dim=1, keepdim=True)[0]
    mn = torch.min(image, dim=1, keepdim=True)[0]
    sat = (mx - mn) / mx.clamp_min(eps)

    color_prior = torch.cat([r_ratio, g_ratio, sat], dim=1)
    return color_prior, r_ratio, g_ratio, sat


def computeLformer21ColorPrior(image, eps=1e-6):
    # 输入:
    #   image: [B,3,H,W]，RGB 图像，数值范围 [0,1]
    #
    # 输出:
    #   lformer21_color_prior: [B,5,H,W]
    #   第 0 通道: cb = -0.168736R - 0.331264G + 0.5B
    #   第 1 通道: cr = 0.5R - 0.418688G - 0.081312B
    #   第 2 通道: r_chroma = R / (R+G+B+eps)
    #   第 3 通道: g_chroma = G / (R+G+B+eps)
    #   第 4 通道: sat = (max(R,G,B)-min(R,G,B)) / (max(R,G,B)+eps)
    r = image[:, 0:1, :, :]
    g = image[:, 1:2, :, :]
    b = image[:, 2:3, :, :]

    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b

    denom = (r + g + b).clamp_min(eps)
    r_chroma = r / denom
    g_chroma = g / denom

    mx = torch.maximum(r, torch.maximum(g, b))
    mn = torch.minimum(r, torch.minimum(g, b))
    sat = (mx - mn) / mx.clamp_min(eps)

    lformer21_color_prior = torch.cat([cb, cr, r_chroma, g_chroma, sat], dim=1)
    return lformer21_color_prior, cb, cr, r_chroma, g_chroma, sat


def tensorStats(name, x):
    x = x.detach().float()
    return "{}: min={:.6f}, max={:.6f}, mean={:.6f}".format(
        name,
        float(x.min()),
        float(x.max()),
        float(x.mean()),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="/data_share/zhh/ULEN/data/test/low/0801.jpg")
    parser.add_argument("--output_dir", type=str, default="/data_share/zhh/ULEN/prior_raw/0801")
    parser.add_argument("--lformer21_output_dir", type=str, default="", help="lformer2_1.py 中颜色先验的单独输出文件夹")
    parser.add_argument("--w_scale", type=float, default=0.0, help="W 结构先验的固定高斯尺度，默认 0.0")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.lformer21_output_dir:
        lformer21_output_dir = Path(args.lformer21_output_dir)
    else:
        lformer21_output_dir = output_dir.with_name(output_dir.name + "_lformer2_1")
    lformer21_output_dir.mkdir(parents=True, exist_ok=True)

    image = loadImageAsTensor(args.input)

    with torch.no_grad():
        light_prior, lmax, y709, gradient, w_prior = computeLightPrior(image, scale_value=args.w_scale)
        color_prior, r_ratio, g_ratio, sat = computeColorPrior(image)
        lformer21_color_prior, cb, cr, r_chroma, g_chroma, lformer21_sat = computeLformer21ColorPrior(image)

    saveGrayMap(lmax, output_dir / "lmax.png", normalize=False)
    saveGrayMap(y709, output_dir / "y709.png", normalize=False)
    saveGrayMap(gradient, output_dir / "gradient_norm.png", normalize=True)
    saveGrayMap(w_prior, output_dir / "w_prior_norm.png", normalize=True)
    saveGrayMap(r_ratio, output_dir / "r_ratio.png", normalize=False)
    saveGrayMap(g_ratio, output_dir / "g_ratio.png", normalize=False)
    saveGrayMap(sat, output_dir / "sat.png", normalize=False)

    torch.save(
        {
            "input": image.cpu(),
            "light_prior": light_prior.cpu(),
            "color_prior": color_prior.cpu(),
            "lmax": lmax.cpu(),
            "y709": y709.cpu(),
            "gradient": gradient.cpu(),
            "w_prior": w_prior.cpu(),
            "r_ratio": r_ratio.cpu(),
            "g_ratio": g_ratio.cpu(),
            "sat": sat.cpu(),
        },
        output_dir / "raw_priors.pt",
    )

    stats = [
        tensorStats("lmax", lmax),
        tensorStats("y709", y709),
        tensorStats("gradient", gradient),
        tensorStats("w_prior", w_prior),
        tensorStats("r_ratio", r_ratio),
        tensorStats("g_ratio", g_ratio),
        tensorStats("sat", sat),
    ]
    (output_dir / "stats.txt").write_text("\n".join(stats) + "\n", encoding="utf-8")

    saveGrayMap(cb, lformer21_output_dir / "cb_norm.png", normalize=True)
    saveGrayMap(cr, lformer21_output_dir / "cr_norm.png", normalize=True)
    saveGrayMap(r_chroma, lformer21_output_dir / "r_chroma.png", normalize=False)
    saveGrayMap(g_chroma, lformer21_output_dir / "g_chroma.png", normalize=False)
    saveGrayMap(lformer21_sat, lformer21_output_dir / "sat.png", normalize=False)

    torch.save(
        {
            "input": image.cpu(),
            "lformer21_color_prior": lformer21_color_prior.cpu(),
            "cb": cb.cpu(),
            "cr": cr.cpu(),
            "r_chroma": r_chroma.cpu(),
            "g_chroma": g_chroma.cpu(),
            "sat": lformer21_sat.cpu(),
        },
        lformer21_output_dir / "lformer2_1_color_priors.pt",
    )

    lformer21_stats = [
        tensorStats("cb", cb),
        tensorStats("cr", cr),
        tensorStats("r_chroma", r_chroma),
        tensorStats("g_chroma", g_chroma),
        tensorStats("sat", lformer21_sat),
    ]
    (lformer21_output_dir / "stats.txt").write_text("\n".join(lformer21_stats) + "\n", encoding="utf-8")

    print("Saved raw priors to:", output_dir)
    for item in stats:
        print(item)
    print("Saved lformer2_1 color priors to:", lformer21_output_dir)
    for item in lformer21_stats:
        print(item)


if __name__ == "__main__":
    main()
