import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def loadImage(image_path):
    # 输入: 图片路径
    # 输出: [1,3,H,W]，RGB，范围 [0,1]
    img = Image.open(image_path).convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor


def saveGray(x, save_path, mode="clamp"):
    # 输入: x [1,1,H,W]
    # mode:
    #   clamp: 直接截断到 [0,1] 保存
    #   signed: 按 [-1,1] -> [0,1] 保存，适合 H/V
    #   minmax: 单张图 min-max 可视化
    x = x.detach().cpu()[0, 0].float()
    if mode == "signed":
        x = (x + 1.0) * 0.5
        x = torch.clamp(x, 0.0, 1.0)
    elif mode == "minmax":
        x_min = x.min()
        x_max = x.max()
        if float(x_max - x_min) < 1e-12:
            x = torch.zeros_like(x)
        else:
            x = (x - x_min) / (x_max - x_min)
    else:
        x = torch.clamp(x, 0.0, 1.0)

    arr = (x.numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    Image.fromarray(arr).save(save_path)


def saveRgb(x, save_path):
    # 输入: x [1,3,H,W]，范围 [0,1]
    x = torch.clamp(x.detach().cpu()[0].float(), 0.0, 1.0)
    arr = (x.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    Image.fromarray(arr).save(save_path)


def getDensityK(checkpoint_path):
    # 输入: checkpoint 路径
    # 输出: hvi.density_k，按照当前网络写法 clamp 到非负
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if "hvi.density_k" not in state_dict:
        raise KeyError("checkpoint 中没有找到 hvi.density_k")
    k_raw = state_dict["hvi.density_k"].detach().float().view(1, 1, 1, 1)
    k = torch.clamp(k_raw, min=0.0)
    return k_raw, k


def rgbToHueSaturation(img):
    # 输入: img [B,3,H,W]，RGB，范围 [0,1]
    # 输出:
    #   hue:        [B,1,H,W]
    #   saturation: [B,1,H,W]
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


def hviWithMaxIllum(img, k):
    # 输入:
    #   img: [B,3,H,W]，RGB，范围 [0,1]
    #   k:   [1,1,1,1]，来自 checkpoint 的 density_k，并按网络逻辑截断到非负
    #
    # 输出:
    #   hvi: [B,3,H,W]，通道顺序 [H,V,I]
    #   I 使用 max(R,G,B)
    eps = 1e-8
    hue, saturation = rgbToHueSaturation(img)
    illum = torch.max(img, dim=1, keepdim=True)[0]
    illum = torch.clamp(illum, 1e-4, 1.0)

    color_sensitive = ((illum * 0.5 * math.pi).sin() + eps).pow(k)
    h = 2.0 * math.pi * hue
    H = color_sensitive * saturation * torch.cos(h)
    V = color_sensitive * saturation * torch.sin(h)
    return torch.cat([H, V, illum], dim=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="/data_share/zhh/ULEN/data/test/high")
    parser.add_argument("--output_dir", type=str, default="/data_share/zhh/ULEN/result/GT")
    parser.add_argument("--checkpoint", type=str, default="/data_share/zhh/ULEN/unsupervised-light-enhance-ICLR2025/weights/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1S/epoch_329.pth")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    h_dir = output_dir / "H_signed"
    v_dir = output_dir / "V_signed"
    h_minmax_dir = output_dir / "H_minmax"
    v_minmax_dir = output_dir / "V_minmax"
    i_dir = output_dir / "I_max"
    hvi_vis_dir = output_dir / "HVI_vis"
    tensor_dir = output_dir / "tensor"

    for folder in [h_dir, v_dir, h_minmax_dir, v_minmax_dir, i_dir, hvi_vis_dir, tensor_dir]:
        folder.mkdir(parents=True, exist_ok=True)

    k_raw, k = getDensityK(args.checkpoint)
    image_paths = sorted(
        [p for p in input_dir.iterdir() if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]]
    )

    print("checkpoint:", args.checkpoint)
    print("density_k raw:", float(k_raw.view(-1)[0]))
    print("density_k used after clamp:", float(k.view(-1)[0]))
    print("input images:", len(image_paths))
    print("output dir:", output_dir)

    for idx, image_path in enumerate(image_paths, 1):
        img = loadImage(image_path)
        with torch.no_grad():
            hvi = hviWithMaxIllum(img, k)
            H = hvi[:, 0:1, :, :]
            V = hvi[:, 1:2, :, :]
            I = hvi[:, 2:3, :, :]
            hvi_vis = torch.cat([(H + 1.0) * 0.5, (V + 1.0) * 0.5, I], dim=1)

        stem = image_path.stem
        saveGray(H, h_dir / (stem + ".png"), mode="signed")
        saveGray(V, v_dir / (stem + ".png"), mode="signed")
        saveGray(H, h_minmax_dir / (stem + ".png"), mode="minmax")
        saveGray(V, v_minmax_dir / (stem + ".png"), mode="minmax")
        saveGray(I, i_dir / (stem + ".png"), mode="clamp")
        saveRgb(hvi_vis, hvi_vis_dir / (stem + ".png"))
        torch.save(
            {
                "hvi": hvi.cpu(),
                "H": H.cpu(),
                "V": V.cpu(),
                "I": I.cpu(),
                "density_k_raw": k_raw.cpu(),
                "density_k_used": k.cpu(),
            },
            tensor_dir / (stem + ".pt"),
        )

        if idx % 50 == 0 or idx == len(image_paths):
            print("processed {}/{}".format(idx, len(image_paths)))


if __name__ == "__main__":
    main()
