import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from kornia.filters import bilateral_blur


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Denoise images in a directory with kornia bilateral_blur."
    )
    parser.add_argument("--input_dir", type=str, required=True, help="Input image directory")
    parser.add_argument("--output_dir", type=str, required=True, help="Output image directory")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device used for filtering",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img).astype(np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[:, :, None]
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor


def tensor_to_pil(tensor: torch.Tensor, mode_hint: str) -> Image.Image:
    tensor = tensor.detach().clamp(0.0, 1.0).squeeze(0).cpu()
    arr = tensor.permute(1, 2, 0).numpy()
    if arr.shape[2] == 1:
        arr = arr[:, :, 0]
    arr = (arr * 255.0).round().astype(np.uint8)
    img = Image.fromarray(arr)
    if mode_hint in {"L", "RGB"} and img.mode != mode_hint:
        img = img.convert(mode_hint)
    return img


def denoise_image(input_path: Path, output_path: Path, device: torch.device) -> None:
    with Image.open(input_path) as img:
        mode_hint = img.mode if img.mode in {"L", "RGB"} else "RGB"
        img = img.convert(mode_hint)
        tensor = pil_to_tensor(img).to(device)
        denoised = bilateral_blur(tensor, (5, 5), 0.25, (1, 1))
        out_img = tensor_to_pil(denoised, mode_hint)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(output_path)


def collect_images(input_dir: Path):
    return sorted([p for p in input_dir.rglob("*") if is_image_file(p)])


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    device = resolve_device(args.device)
    image_paths = collect_images(input_dir)

    if not image_paths:
        print(f"No images found in {input_dir}")
        return

    print(f"Using device: {device}")
    print(f"Found {len(image_paths)} images")

    for idx, input_path in enumerate(image_paths, 1):
        relative_path = input_path.relative_to(input_dir)
        output_path = output_dir / relative_path
        denoise_image(input_path, output_path, device)
        print(f"[{idx}/{len(image_paths)}] {relative_path}")

    print(f"Saved denoised images to: {output_dir}")


if __name__ == "__main__":
    main()
