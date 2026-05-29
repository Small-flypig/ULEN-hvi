import argparse
import csv
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image


def loadRgb(path):
    img = Image.open(path).convert("RGB")
    return np.asarray(img).astype(np.float32) / 255.0


def loadGray(path):
    img = Image.open(path).convert("L")
    return np.asarray(img).astype(np.float32) / 255.0


def loadGrayWithFallback(primary_path, fallback_path):
    if Path(primary_path).exists():
        return loadGray(primary_path), "primary"
    if Path(fallback_path).exists():
        return loadGray(fallback_path), "fallback"
    raise FileNotFoundError(str(primary_path))


def resizeLike(src, ref_hw):
    if src.shape[:2] == ref_hw:
        return src
    if src.ndim == 2:
        img = Image.fromarray(np.clip(src * 255.0, 0, 255).astype(np.uint8), mode="L")
    else:
        img = Image.fromarray(np.clip(src * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    img = img.resize((ref_hw[1], ref_hw[0]), Image.BICUBIC)
    arr = np.asarray(img).astype(np.float32) / 255.0
    return arr


def y709(img):
    return 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]


def imax(img):
    return np.max(img, axis=2)


def colorRatios(img):
    eps = 1e-6
    s = img.sum(axis=2) + eps
    return img[:, :, 0] / s, img[:, :, 1] / s, img[:, :, 2] / s


def gradMean(x):
    dx = np.abs(x[:, 1:] - x[:, :-1]).mean()
    dy = np.abs(x[1:, :] - x[:-1, :]).mean()
    return float(dx + dy)


def hvGradMean(h, v):
    dx = np.sqrt((h[:, 1:] - h[:, :-1]) ** 2 + (v[:, 1:] - v[:, :-1]) ** 2).mean()
    dy = np.sqrt((h[1:, :] - h[:-1, :]) ** 2 + (v[1:, :] - v[:-1, :]) ** 2).mean()
    return float(dx + dy)


def corr(a, b):
    a = a.reshape(-1)
    b = b.reshape(-1)
    if a.std() < 1e-8 or b.std() < 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def edgeCorr(h, v, illum):
    hv_edge_x = np.sqrt((h[:, 1:] - h[:, :-1]) ** 2 + (v[:, 1:] - v[:, :-1]) ** 2)
    hv_edge_y = np.sqrt((h[1:, :] - h[:-1, :]) ** 2 + (v[1:, :] - v[:-1, :]) ** 2)
    i_edge_x = np.abs(illum[:, 1:] - illum[:, :-1])
    i_edge_y = np.abs(illum[1:, :] - illum[:-1, :])
    hv_edge = np.concatenate([hv_edge_x.reshape(-1), hv_edge_y.reshape(-1)])
    i_edge = np.concatenate([i_edge_x.reshape(-1), i_edge_y.reshape(-1)])
    return corr(hv_edge, i_edge)


def hueStats(h, v):
    angle = np.arctan2(v, h)
    mag = np.sqrt(h ** 2 + v ** 2)
    weight = mag / (mag.mean() + 1e-6)
    c = np.mean(np.cos(angle) * weight)
    s = np.mean(np.sin(angle) * weight)
    concentration = math.sqrt(c * c + s * s)
    return float(concentration)


def blockStd(x, block_size):
    h, w = x.shape[:2]
    vals = []
    for y in range(0, h, block_size):
        for x0 in range(0, w, block_size):
            block = x[y:y + block_size, x0:x0 + block_size]
            if block.size:
                vals.append(float(block.std()))
    return float(np.mean(vals)) if vals else 0.0


def parseGroups(measure_dir):
    groups = {}
    for group_dir in sorted(Path(measure_dir).glob("psnr_*")):
        if not group_dir.is_dir():
            continue
        names = set()
        for item in group_dir.iterdir():
            if not item.is_file():
                continue
            match = re.search(r"([0-9]{4}\.(jpg|png|jpeg))$", item.name, re.IGNORECASE)
            if match:
                names.add(match.group(1))
        groups[group_dir.name] = names
    return groups


def getGroup(name, groups):
    for group_name, names in groups.items():
        if name in names:
            return group_name
    return "unknown"


def meanRows(rows, key):
    vals = [float(row[key]) for row in rows]
    return float(np.mean(vals)) if vals else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/data_share/zhh/ULEN/result/S")
    parser.add_argument("--input_dir", default="/data_share/zhh/ULEN/data/test/low")
    parser.add_argument("--measure_dir", default="/data_share/zhh/ULEN/result/S/measure")
    parser.add_argument("--output_dir", default="/data_share/zhh/ULEN/result/S/analysis_hvi_bins_unsup")
    parser.add_argument("--block_size", type=int, default=64)
    args = parser.parse_args()

    root = Path(args.root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    groups = parseGroups(args.measure_dir)
    image_names = sorted([p.name for p in (root / "I").glob("*.jpg")])

    rows = []
    for name in image_names:
        output = loadRgb(root / "I" / name)
        hw = output.shape[:2]
        low = resizeLike(loadRgb(Path(args.input_dir) / name), hw)
        gt1 = resizeLike(loadRgb(root / "gt1" / name), hw)
        len_raw, len_source = loadGrayWithFallback(root / "Len" / name, root / "Lenmax" / name)
        l_raw, l_source = loadGrayWithFallback(root / "L" / name, root / "Lmax" / name)
        len_map = resizeLike(len_raw, hw)
        l_map = resizeLike(l_raw, hw)
        h = resizeLike(loadGray(root / "HV_H" / name), hw) * 2.0 - 1.0
        v = resizeLike(loadGray(root / "HV_V" / name), hw) * 2.0 - 1.0
        h_low = resizeLike(loadGray(root / "HVlow_H" / name), hw) * 2.0 - 1.0
        v_low = resizeLike(loadGray(root / "HVlow_V" / name), hw) * 2.0 - 1.0
        h_gt1 = resizeLike(loadGray(root / "gt1_hv_H" / name), hw) * 2.0 - 1.0
        v_gt1 = resizeLike(loadGray(root / "gt1_hv_V" / name), hw) * 2.0 - 1.0

        out_imax = imax(output)
        low_imax = imax(low)
        gt1_imax = imax(gt1)
        out_r, out_g, out_b = colorRatios(output)
        low_r, low_g, low_b = colorRatios(low)

        hv_mag = np.sqrt(h ** 2 + v ** 2)
        hv_low_mag = np.sqrt(h_low ** 2 + v_low ** 2)
        hv_gt1_mag = np.sqrt(h_gt1 ** 2 + v_gt1 ** 2)
        hv_delta = np.sqrt((h - h_low) ** 2 + (v - v_low) ** 2)
        hv_gt1_delta = np.sqrt((h_gt1 - h_low) ** 2 + (v_gt1 - v_low) ** 2)

        len_grad = gradMean(len_map)
        hv_grad = hvGradMean(h, v)
        low_hv_grad = hvGradMean(h_low, v_low)
        row = {
            "name": name,
            "group": getGroup(name, groups),
            "Len_source": len_source,
            "L_source": l_source,
            "input_y709": float(y709(low).mean()),
            "input_imax": float(low_imax.mean()),
            "input_imax_p90": float(np.percentile(low_imax, 90)),
            "L_mean": float(l_map.mean()),
            "L_vs_input_imax_mae": float(np.abs(l_map - low_imax).mean()),
            "Len_mean": float(len_map.mean()),
            "output_imax": float(out_imax.mean()),
            "output_y709": float(y709(output).mean()),
            "gt1_imax": float(gt1_imax.mean()),
            "Len_vs_output_imax_mae": float(np.abs(len_map - out_imax).mean()),
            "Len_vs_gt1_imax_mae": float(np.abs(len_map - gt1_imax).mean()),
            "HV_mag_mean": float(hv_mag.mean()),
            "HV_mag_std": float(hv_mag.std()),
            "HV_mag_p90": float(np.percentile(hv_mag, 90)),
            "HVlow_mag_mean": float(hv_low_mag.mean()),
            "gt1_HV_mag_mean": float(hv_gt1_mag.mean()),
            "HV_delta_from_low": float(hv_delta.mean()),
            "gt1_HV_delta_from_low": float(hv_gt1_delta.mean()),
            "HV_grad": hv_grad,
            "HVlow_grad": low_hv_grad,
            "Len_grad": len_grad,
            "HV_grad_to_Len_grad": float(hv_grad / (len_grad + 1e-6)),
            "HV_Len_edge_corr": edgeCorr(h, v, len_map),
            "HV_hue_concentration": hueStats(h, v),
            "HV_mag_block_std": blockStd(hv_mag, args.block_size),
            "output_sat_mean": float((out_imax - np.min(output, axis=2)).mean() / (out_imax.mean() + 1e-6)),
            "red_ratio_shift": float((out_r - low_r).mean()),
            "green_ratio_shift": float((out_g - low_g).mean()),
            "blue_ratio_shift": float((out_b - low_b).mean()),
            "purple_shift": float((0.5 * (out_r + out_b) - out_g - (0.5 * (low_r + low_b) - low_g)).mean()),
        }
        rows.append(row)

    per_image_path = output_dir / "per_image_unsup_hvi_features.csv"
    with open(per_image_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("{:.8f}".format(val) if isinstance(val, float) else val) for key, val in row.items()})

    group_order = ["psnr_lt19", "psnr_19_20", "psnr_20_21", "psnr_21_22", "psnr_ge22"]
    keys = [key for key in rows[0].keys() if key not in ["name", "group", "Len_source", "L_source"]]
    summary_path = output_dir / "group_unsup_hvi_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "count"] + keys)
        for group in group_order:
            sub = [row for row in rows if row["group"] == group]
            writer.writerow([group, len(sub)] + ["{:.8f}".format(meanRows(sub, key)) for key in keys])

    print("saved:", per_image_path)
    print("saved:", summary_path)


if __name__ == "__main__":
    main()
