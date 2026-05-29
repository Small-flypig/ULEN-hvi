import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor, to_pil_image


PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from dct_util import dct_2d, idct_2d  # noqa: E402


VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def low_pass_device_safe(dct: torch.Tensor, threshold: int) -> torch.Tensor:
    h, w = dct.shape[-2], dct.shape[-1]
    if not (0 <= threshold <= h + w - 2):
        raise ValueError(f"Invalid threshold={threshold} for shape ({h}, {w})")

    device = dct.device
    vertical = torch.arange(0, h, device=device)[..., None].repeat(1, w)
    horizontal = torch.arange(0, w, device=device)[None, ...].repeat(h, 1)
    mask = vertical + horizontal

    while mask.ndim != dct.ndim:
        mask = mask.unsqueeze(0)

    return torch.where(mask > threshold, torch.zeros_like(dct), dct)


def load_rgb_tensor(image_path: Path, device: torch.device) -> torch.Tensor:
    img = Image.open(image_path).convert("RGB")
    tensor = pil_to_tensor(img).float() / 255.0
    return tensor.unsqueeze(0).to(device)


def save_rgb_tensor(img_tensor: torch.Tensor, save_path: Path) -> None:
    img_tensor = img_tensor.squeeze(0).detach().cpu().clamp(0.0, 1.0)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    to_pil_image(img_tensor).save(save_path)


def extract_lowpass_rgb(img: torch.Tensor, depth_scale: int = 3) -> torch.Tensor:
    _, _, h, w = img.shape
    depth = max(1, min(h, w) // 10)
    threshold = depth_scale * depth

    f0 = dct_2d(img, norm="ortho")
    f1 = low_pass_device_safe(f0, threshold)
    low_rgb = idct_2d(f1, norm="ortho")
    return low_rgb


def iter_images(input_dir: Path):
    for path in sorted(input_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in VALID_SUFFIXES:
            yield path


def main():
    parser = argparse.ArgumentParser(description="Extract low-frequency RGB images with f1 = low_pass(f0, 3*depth).")
    parser.add_argument(
        "--input_dir",
        type=str,
        default="/data_share/zhh/ULEN/data/test/low",
        help="Input low-light image directory",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/data_share/zhh/ULEN/result/lowpass_rgb_test_low",
        help="Output directory for low-frequency RGB images",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to run DCT/IDCT on",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    image_paths = list(iter_images(input_dir))
    if not image_paths:
        raise RuntimeError(f"No images found in: {input_dir}")

    print(f"Input dir: {input_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Device: {device}")
    print(f"Images: {len(image_paths)}")

    for idx, image_path in enumerate(image_paths, start=1):
        rel_path = image_path.relative_to(input_dir)
        save_path = output_dir / rel_path

        img = load_rgb_tensor(image_path, device)
        low_rgb = extract_lowpass_rgb(img, depth_scale=3)
        save_rgb_tensor(low_rgb, save_path)

        print(f"[{idx}/{len(image_paths)}] saved {save_path}")


if __name__ == "__main__":
    main()
