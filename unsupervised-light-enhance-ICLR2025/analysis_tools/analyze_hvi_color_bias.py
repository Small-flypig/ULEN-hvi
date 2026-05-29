import argparse
import csv
import os
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def imageToArray(path):
    return np.array(Image.open(path).convert("RGB")).astype(np.float32) / 255.0


def grayToArray(path):
    return np.array(Image.open(path).convert("L")).astype(np.float32) / 255.0


def resizeArrayLike(src, ref):
    if src.shape[:2] == ref.shape[:2]:
        return src
    img = Image.fromarray(np.clip(src * 255.0, 0, 255).astype(np.uint8))
    img = img.resize((ref.shape[1], ref.shape[0]), Image.BICUBIC)
    return np.array(img).astype(np.float32) / 255.0


def y709(img):
    return 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]


def lmax(img):
    return np.max(img, axis=2)


def colorRatios(img):
    eps = 1e-6
    s = img.sum(axis=2) + eps
    return img[:, :, 0] / s, img[:, :, 1] / s, img[:, :, 2] / s


def redBias(pred, gt):
    diff = pred - gt
    return float(diff[:, :, 0].mean() - 0.5 * (diff[:, :, 1].mean() + diff[:, :, 2].mean()))


def purpleBias(pred, gt):
    diff = pred - gt
    return float(0.5 * (diff[:, :, 0].mean() + diff[:, :, 2].mean()) - diff[:, :, 1].mean())


def greenLossOnGreenPixels(pred, gt):
    green_mask = (gt[:, :, 1] > gt[:, :, 0] * 1.05) & (gt[:, :, 1] > gt[:, :, 2] * 1.05)
    if green_mask.mean() < 1e-4:
        return 0.0, 0.0
    pred_g_dom = pred[:, :, 1] - 0.5 * (pred[:, :, 0] + pred[:, :, 2])
    gt_g_dom = gt[:, :, 1] - 0.5 * (gt[:, :, 0] + gt[:, :, 2])
    return float((pred_g_dom[green_mask] - gt_g_dom[green_mask]).mean()), float(green_mask.mean())


def blockColorResidual(pred, gt, block_size):
    diff = pred - gt
    h, w = diff.shape[:2]
    vals = []
    for y in range(0, h, block_size):
        for x in range(0, w, block_size):
            block = diff[y:y + block_size, x:x + block_size, :]
            if block.size:
                vals.append(np.linalg.norm(block.mean(axis=(0, 1))))
    if not vals:
        return 0.0
    return float(np.mean(vals))


def loadGtHv(gt_tensor_dir, name):
    tensor_path = gt_tensor_dir / name.replace(".jpg", ".pt").replace(".png", ".pt")
    data = torch.load(tensor_path, map_location="cpu")
    h = data["H"].squeeze().numpy().astype(np.float32)
    v = data["V"].squeeze().numpy().astype(np.float32)
    i = data["I"].squeeze().numpy().astype(np.float32)
    return h, v, i


def loadVisHv(h_path, v_path):
    h = grayToArray(h_path) * 2.0 - 1.0
    v = grayToArray(v_path) * 2.0 - 1.0
    return h, v


def namesFromPsnrDir(path):
    names = set()
    if not path.is_dir():
        return names
    for item in path.iterdir():
        if not item.is_file():
            continue
        match = re.search(r"([0-9]{4}\.(jpg|png|jpeg))$", item.name, re.IGNORECASE)
        if match:
            names.add(match.group(1))
    return names


def groupForName(name, low_names, mid_names):
    if name in low_names:
        return "psnr_lt19"
    if name in mid_names:
        return "psnr_19_20"
    return "other"


def meanValue(rows, key):
    vals = [float(row[key]) for row in rows]
    return float(np.mean(vals)) if vals else 0.0


def writeGroupSummary(path, rows):
    keys = [
        "input_y709",
        "output_y709",
        "gt1_y709",
        "gt_y709",
        "output_red_bias",
        "output_purple_bias",
        "gt1_red_bias",
        "gt1_purple_bias",
        "output_green_loss",
        "gt1_green_loss",
        "output_hv_mae",
        "gt1_hv_mae",
        "output_block_color_error",
        "gt1_block_color_error",
    ]
    groups = ["psnr_lt19", "psnr_19_20", "other"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "count"] + keys)
        for group in groups:
            group_rows = [row for row in rows if row["group"] == group]
            writer.writerow([group, len(group_rows)] + ["{:.6f}".format(meanValue(group_rows, key)) for key in keys])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/data_share/zhh/ULEN/result/S")
    parser.add_argument("--input_dir", default="/data_share/zhh/ULEN/data/test/low")
    parser.add_argument("--gt_dir", default="/data_share/zhh/ULEN/data/test/high")
    parser.add_argument("--gt_hvi_tensor_dir", default="/data_share/zhh/ULEN/result/GT/tensor")
    parser.add_argument("--output_dir", default="/data_share/zhh/ULEN/result/S/analysis_hvi_color")
    parser.add_argument("--block_size", type=int, default=64)
    args = parser.parse_args()

    root = Path(args.root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gt_tensor_dir = Path(args.gt_hvi_tensor_dir)

    low_names = namesFromPsnrDir(root / "measure" / "psnr_lt19")
    mid_names = namesFromPsnrDir(root / "measure" / "psnr_19_20")
    image_names = sorted([p.name for p in (root / "I").glob("*.jpg")])

    rows = []
    for name in image_names:
        input_img = imageToArray(Path(args.input_dir) / name)
        output_img = imageToArray(root / "I" / name)
        gt1_img = imageToArray(root / "gt1" / name)
        gt_img = imageToArray(Path(args.gt_dir) / name)

        output_img = resizeArrayLike(output_img, gt_img)
        gt1_img = resizeArrayLike(gt1_img, gt_img)
        input_img = resizeArrayLike(input_img, gt_img)

        gt_h, gt_v, gt_i = loadGtHv(gt_tensor_dir, name)
        model_h, model_v = loadVisHv(root / "HV_H" / name, root / "HV_V" / name)
        gt1_h, gt1_v = loadVisHv(root / "gt1_hv_H" / name, root / "gt1_hv_V" / name)

        if model_h.shape != gt_h.shape:
            model_h = resizeArrayLike(model_h[:, :, None], gt_h[:, :, None]).squeeze()
            model_v = resizeArrayLike(model_v[:, :, None], gt_v[:, :, None]).squeeze()
            gt1_h = resizeArrayLike(gt1_h[:, :, None], gt_h[:, :, None]).squeeze()
            gt1_v = resizeArrayLike(gt1_v[:, :, None], gt_v[:, :, None]).squeeze()

        out_green_loss, green_ratio = greenLossOnGreenPixels(output_img, gt_img)
        gt1_green_loss, _ = greenLossOnGreenPixels(gt1_img, gt_img)
        out_r_ratio, out_g_ratio, out_b_ratio = colorRatios(output_img)
        gt_r_ratio, gt_g_ratio, gt_b_ratio = colorRatios(gt_img)

        row = {
            "name": name,
            "group": groupForName(name, low_names, mid_names),
            "input_y709": y709(input_img).mean(),
            "input_lmax": lmax(input_img).mean(),
            "output_y709": y709(output_img).mean(),
            "gt1_y709": y709(gt1_img).mean(),
            "gt_y709": y709(gt_img).mean(),
            "output_red_bias": redBias(output_img, gt_img),
            "output_purple_bias": purpleBias(output_img, gt_img),
            "gt1_red_bias": redBias(gt1_img, gt_img),
            "gt1_purple_bias": purpleBias(gt1_img, gt_img),
            "output_green_loss": out_green_loss,
            "gt1_green_loss": gt1_green_loss,
            "green_pixel_ratio": green_ratio,
            "output_r_ratio_diff": float((out_r_ratio - gt_r_ratio).mean()),
            "output_g_ratio_diff": float((out_g_ratio - gt_g_ratio).mean()),
            "output_b_ratio_diff": float((out_b_ratio - gt_b_ratio).mean()),
            "output_hv_mae": float((np.abs(model_h - gt_h) + np.abs(model_v - gt_v)).mean() * 0.5),
            "gt1_hv_mae": float((np.abs(gt1_h - gt_h) + np.abs(gt1_v - gt_v)).mean() * 0.5),
            "output_block_color_error": blockColorResidual(output_img, gt_img, args.block_size),
            "gt1_block_color_error": blockColorResidual(gt1_img, gt_img, args.block_size),
        }
        rows.append(row)

    per_image_path = output_dir / "per_image_hvi_color.csv"
    fieldnames = list(rows[0].keys())
    with open(per_image_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("{:.8f}".format(val) if isinstance(val, float) else val) for key, val in row.items()})

    summary_path = output_dir / "group_summary.csv"
    writeGroupSummary(summary_path, rows)

    print("paths compared:")
    print("input:", args.input_dir)
    print("output:", root / "I")
    print("gt1:", root / "gt1")
    print("model_hv:", root / "HV_H", root / "HV_V")
    print("gt1_hv:", root / "gt1_hv_H", root / "gt1_hv_V")
    print("gt_rgb:", args.gt_dir)
    print("gt_hvi_tensor:", args.gt_hvi_tensor_dir)
    print("saved:", per_image_path)
    print("saved:", summary_path)


if __name__ == "__main__":
    main()
