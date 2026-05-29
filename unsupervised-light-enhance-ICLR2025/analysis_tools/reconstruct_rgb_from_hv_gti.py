import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def loadGray(path):
    # 输入: 灰度图路径
    # 输出: [1,1,H,W]，范围 [0,1]
    arr = np.asarray(Image.open(path).convert("L")).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)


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


def phvit(hv_i, k):
    # 输入:
    #   hv_i: [B,3,H,W]，通道顺序 [H,V,I]
    #   k:    [1,1,1,1]，来自 checkpoint 的 density_k，并按网络逻辑截断到非负
    #
    # 输出:
    #   rgb: [B,3,H,W]，范围 [0,1]
    eps = 1e-8
    H = torch.clamp(hv_i[:, 0:1, :, :], -1.0, 1.0)
    V = torch.clamp(hv_i[:, 1:2, :, :], -1.0, 1.0)
    I = torch.clamp(hv_i[:, 2:3, :, :], 0.0, 1.0)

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

    idx = hi.float()
    r = torch.where(idx == 0, v, torch.where(idx == 1, q, torch.where(idx == 2, p, torch.where(idx == 3, p, torch.where(idx == 4, t, v)))))
    g = torch.where(idx == 0, t, torch.where(idx == 1, v, torch.where(idx == 2, v, torch.where(idx == 3, q, torch.where(idx == 4, p, p)))))
    b = torch.where(idx == 0, p, torch.where(idx == 1, p, torch.where(idx == 2, t, torch.where(idx == 3, v, torch.where(idx == 4, v, q)))))
    out = torch.cat([r, g, b], dim=1)
    return torch.clamp(out, 0.0, 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hv_h_dir", type=str, default="/data_share/zhh/ULEN/result/S/HV_H")
    parser.add_argument("--hv_v_dir", type=str, default="/data_share/zhh/ULEN/result/S/HV_V")
    parser.add_argument("--i_dir", type=str, default="/data_share/zhh/ULEN/result/GT/I_max")
    parser.add_argument("--output_dir", type=str, default="/data_share/zhh/ULEN/result/S/HV_GT_I_recon")
    parser.add_argument("--checkpoint", type=str, default="/data_share/zhh/ULEN/unsupervised-light-enhance-ICLR2025/weights/myU3D_noise_hvi_CIDnet+nog+prior+5gt2p1S/epoch_329.pth")
    args = parser.parse_args()

    hv_h_dir = Path(args.hv_h_dir)
    hv_v_dir = Path(args.hv_v_dir)
    i_dir = Path(args.i_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    k_raw, k = getDensityK(args.checkpoint)
    image_paths = sorted([p for p in hv_h_dir.iterdir() if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]])

    print("checkpoint:", args.checkpoint)
    print("density_k raw:", float(k_raw.view(-1)[0]))
    print("density_k used after clamp:", float(k.view(-1)[0]))
    print("hv images:", len(image_paths))
    print("output dir:", output_dir)

    saved = 0
    missing = []
    for hv_h_path in image_paths:
        name = hv_h_path.name
        hv_v_path = hv_v_dir / name
        i_path = i_dir / name.replace(".jpg", ".png").replace(".jpeg", ".png")
        if not hv_v_path.exists() or not i_path.exists():
            missing.append(name)
            continue

        H = loadGray(hv_h_path) * 2.0 - 1.0
        V = loadGray(hv_v_path) * 2.0 - 1.0
        I = loadGray(i_path)
        rgb = phvit(torch.cat([H, V, I], dim=1), k)
        saveRgb(rgb, output_dir / name)
        saved += 1

        if saved % 50 == 0 or saved == len(image_paths):
            print("processed {}/{}".format(saved, len(image_paths)))

    print("saved:", saved)
    print("missing:", len(missing))


if __name__ == "__main__":
    main()
