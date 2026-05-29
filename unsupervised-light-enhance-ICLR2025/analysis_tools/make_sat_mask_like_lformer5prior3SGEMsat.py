import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


SAT_MASK_THRESHOLD = 84.0 / 255.0
SAT_BOX_BLUR_RADIUS = 5


def collect_images(input_dir):
    image_paths = []
    for ext in ["*.jpg", "*.png", "*.jpeg", "*.JPG", "*.PNG", "*.JPEG"]:
        image_paths.extend(Path(input_dir).glob(ext))
    return sorted(image_paths)


def load_rgb_tensor(path):
    img = np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)


def save_binary_mask(path, mask):
    x = mask.detach().cpu()[0, 0].float().numpy()
    x = (np.clip(x, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    Image.fromarray(x, mode="L").save(path)


def box_blur2d(x, radius=SAT_BOX_BLUR_RADIUS):
    if radius <= 0:
        return x
    kernel_size = radius * 2 + 1
    x = F.pad(x, (radius, radius, radius, radius), mode="replicate")
    return F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=0)


def compute_saturation_map(img, eps=1e-8):
    img = torch.clamp(img, 0.0, 1.0)
    max_rgb = torch.max(img, dim=1, keepdim=True)[0]
    min_rgb = torch.min(img, dim=1, keepdim=True)[0]
    sat = (max_rgb - min_rgb) / (max_rgb + eps)
    return torch.where(max_rgb > eps, sat, torch.zeros_like(sat))


def make_low_saturation_mask(img, threshold=SAT_MASK_THRESHOLD, blur_radius=SAT_BOX_BLUR_RADIUS):
    sat = compute_saturation_map(img)
    sat_blur = box_blur2d(sat, radius=blur_radius)
    low_sat_mask = (sat_blur < threshold).to(dtype=img.dtype)
    return low_sat_mask, sat, sat_blur


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="/data_share/zhh/ULEN/data/test/low")
    parser.add_argument("--output_dir", default="/data_share/zhh/ULEN/prior_raw/s_like_lformer5prior3SGEMsat")
    parser.add_argument("--save_low_mask", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    low_mask_dir = output_dir / "low_sat_mask"
    if args.save_low_mask:
        low_mask_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for image_path in collect_images(args.input_dir):
        stem = image_path.stem
        img = load_rgb_tensor(image_path)
        low_sat_mask, sat, sat_blur = make_low_saturation_mask(img)
        high_sat_mask = 1.0 - low_sat_mask

        save_binary_mask(output_dir / f"{stem}.png", high_sat_mask)
        if args.save_low_mask:
            save_binary_mask(low_mask_dir / f"{stem}.png", low_sat_mask)

        rows.append(
            (
                stem,
                float(high_sat_mask.mean()),
                float(low_sat_mask.mean()),
                float(sat.mean()),
                float(sat_blur.mean()),
            )
        )

    summary_path = output_dir / "summary.csv"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("name,high_sat_ratio,low_sat_ratio,sat_mean,sat_blur_mean\n")
        for row in rows:
            f.write("{},{:.8f},{:.8f},{:.8f},{:.8f}\n".format(*row))

    print("saved:", output_dir)
    print("images:", len(rows))
    print("threshold:", SAT_MASK_THRESHOLD)
    print("blur_radius:", SAT_BOX_BLUR_RADIUS)


if __name__ == "__main__":
    main()
