import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

SAT_MASK_THRESHOLD = 84.0 / 255.0
SAT_BOX_BLUR_RADIUS = 2


def load_rgb(path: Path) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def save_gray(x: torch.Tensor, path: Path) -> None:
    x = x.detach().cpu()[0, 0].float().clamp(0.0, 1.0).numpy()
    arr = (x * 255.0).round().clip(0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="L").save(path)


def save_rgb(x: torch.Tensor, path: Path) -> None:
    x = x.detach().cpu()[0].float().clamp(0.0, 1.0)
    arr = (x.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)


def box_blur2d(x: torch.Tensor, radius: int = SAT_BOX_BLUR_RADIUS) -> torch.Tensor:
    if radius <= 0:
        return x
    kernel_size = radius * 2 + 1
    x = F.pad(x, (radius, radius, radius, radius), mode="replicate")
    return F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=0)


def compute_saturation_map(img: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    img = torch.clamp(img, 0.0, 1.0)
    max_rgb = torch.max(img, dim=1, keepdim=True)[0]
    min_rgb = torch.min(img, dim=1, keepdim=True)[0]
    sat = (max_rgb - min_rgb) / (max_rgb + eps)
    return torch.where(max_rgb > eps, sat, torch.zeros_like(sat))


def make_low_saturation_mask(
    img: torch.Tensor,
    threshold: float = SAT_MASK_THRESHOLD,
    blur_radius: int = SAT_BOX_BLUR_RADIUS,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sat = compute_saturation_map(img)
    sat_blur = box_blur2d(sat, radius=blur_radius)
    low_sat_mask = (sat_blur < threshold).to(dtype=img.dtype)
    return low_sat_mask.detach(), sat, sat_blur


def iter_images(input_dir: Path):
    for path in sorted(input_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in VALID_SUFFIXES:
            yield path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract the low-saturation mask used by net/lformer5prior3SGEMsatold.py."
    )
    parser.add_argument("--input_dir", default="/data_share/zhh/ULEN/data/test/low")
    parser.add_argument("--output_dir", default="/data_share/zhh/ULEN/result/lformer5prior3SGEMsatold_mask_test_low")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    mask_dir = output_dir / "mask"
    sat_dir = output_dir / "saturation"
    sat_blur_dir = output_dir / "saturation_blur"
    overlay_dir = output_dir / "overlay_red_mask"
    tensor_dir = output_dir / "tensor"
    for directory in [mask_dir, sat_dir, sat_blur_dir, overlay_dir, tensor_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    rows = []
    image_paths = list(iter_images(input_dir))
    if not image_paths:
        raise RuntimeError(f"No images found in: {input_dir}")

    for idx, path in enumerate(image_paths, start=1):
        img = load_rgb(path)
        with torch.no_grad():
            mask, sat, sat_blur = make_low_saturation_mask(img)
            red = torch.zeros_like(img)
            red[:, 0:1, :, :] = 1.0
            overlay = img * (1.0 - 0.55 * mask) + red * (0.55 * mask)

        save_gray(mask, mask_dir / path.name)
        save_gray(sat, sat_dir / path.name)
        save_gray(sat_blur, sat_blur_dir / path.name)
        save_rgb(overlay, overlay_dir / path.name)
        torch.save(
            {
                "mask": mask.cpu(),
                "saturation": sat.cpu(),
                "saturation_blur": sat_blur.cpu(),
                "threshold": SAT_MASK_THRESHOLD,
                "blur_radius": SAT_BOX_BLUR_RADIUS,
            },
            tensor_dir / f"{path.stem}.pt",
        )
        rows.append(
            (
                path.name,
                float(mask.mean()),
                float(sat.mean()),
                float(sat_blur.mean()),
            )
        )
        if idx % 50 == 0 or idx == len(image_paths):
            print(f"processed {idx}/{len(image_paths)}")

    summary_path = output_dir / "summary.csv"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("name,mask_mean,saturation_mean,saturation_blur_mean\n")
        for row in rows:
            f.write("{},{:.8f},{:.8f},{:.8f}\n".format(*row))

    print("input_dir:", input_dir)
    print("output_dir:", output_dir)
    print("images:", len(image_paths))
    print("threshold:", SAT_MASK_THRESHOLD)
    print("blur_radius:", SAT_BOX_BLUR_RADIUS)
    print("mask: 1 means sat_blur < threshold, 0 means sat_blur >= threshold")


if __name__ == "__main__":
    main()
