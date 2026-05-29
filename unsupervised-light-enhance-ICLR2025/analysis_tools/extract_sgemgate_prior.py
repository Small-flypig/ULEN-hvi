import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SAT_GATE_BLUR_RADIUS = 2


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


def box_blur2d(x: torch.Tensor, radius: int = SAT_GATE_BLUR_RADIUS) -> torch.Tensor:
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


def compute_y709(img: torch.Tensor) -> torch.Tensor:
    img = torch.clamp(img, 0.0, 1.0)
    r = img[:, 0:1, :, :]
    g = img[:, 1:2, :, :]
    b = img[:, 2:3, :, :]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def make_hvi_gate_prior(img: torch.Tensor, blur_radius: int = SAT_GATE_BLUR_RADIUS):
    y709 = compute_y709(img)
    sat = compute_saturation_map(img)
    sat_blur = box_blur2d(sat, radius=blur_radius)
    gate_prior = torch.cat([y709, sat, sat_blur], dim=1)
    return gate_prior, y709, sat, sat_blur


def iter_images(input_dir: Path):
    for path in sorted(input_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in VALID_SUFFIXES:
            yield path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract [y709, saturation, saturation_blur] used by HVIChannelGate.")
    parser.add_argument("--input_dir", default="/data_share/zhh/ULEN/data/test/low")
    parser.add_argument("--output_dir", default="/data_share/zhh/ULEN/result/lformer5prior3SGEMgate_prior_test_low")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    y709_dir = output_dir / "y709"
    sat_dir = output_dir / "sat"
    sat_blur_dir = output_dir / "sat_blur_radius2"
    rgb_vis_dir = output_dir / "gate_prior_rgb_vis"
    tensor_dir = output_dir / "tensor"
    for directory in [y709_dir, sat_dir, sat_blur_dir, rgb_vis_dir, tensor_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    image_paths = list(iter_images(input_dir))
    if not image_paths:
        raise RuntimeError(f"No images found in: {input_dir}")

    rows = []
    for idx, image_path in enumerate(image_paths, start=1):
        img = load_rgb(image_path)
        with torch.no_grad():
            gate_prior, y709, sat, sat_blur = make_hvi_gate_prior(img)

        save_gray(y709, y709_dir / image_path.name)
        save_gray(sat, sat_dir / image_path.name)
        save_gray(sat_blur, sat_blur_dir / image_path.name)
        save_rgb(gate_prior, rgb_vis_dir / image_path.name)
        torch.save(
            {
                "gate_prior": gate_prior.cpu(),
                "y709": y709.cpu(),
                "sat": sat.cpu(),
                "sat_blur": sat_blur.cpu(),
                "sat_blur_radius": SAT_GATE_BLUR_RADIUS,
            },
            tensor_dir / f"{image_path.stem}.pt",
        )
        rows.append(
            (
                image_path.name,
                float(y709.min()),
                float(y709.max()),
                float(y709.mean()),
                float(sat.mean()),
                float(sat_blur.mean()),
            )
        )
        if idx % 50 == 0 or idx == len(image_paths):
            print(f"processed {idx}/{len(image_paths)}")

    with open(output_dir / "summary.csv", "w", encoding="utf-8") as f:
        f.write("name,y709_min,y709_max,y709_mean,sat_mean,sat_blur_mean\n")
        for row in rows:
            f.write("{},{:.8f},{:.8f},{:.8f},{:.8f},{:.8f}\n".format(*row))

    print("input_dir:", input_dir)
    print("output_dir:", output_dir)
    print("images:", len(image_paths))
    print("gate_prior channels: [y709, sat, sat_blur_radius2]")


if __name__ == "__main__":
    main()
