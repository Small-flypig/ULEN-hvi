import argparse
from pathlib import Path

import numpy as np
from PIL import Image


VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def iter_images(input_dir: Path):
    for path in sorted(input_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in VALID_SUFFIXES:
            yield path


def save_lmax_image(input_path: Path, output_path: Path) -> None:
    image = Image.open(input_path).convert("RGB")
    rgb = np.asarray(image, dtype=np.uint8)
    lmax = rgb.max(axis=2).astype(np.uint8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(lmax, mode="L").save(output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Extract max(R,G,B) single-channel images from an RGB image folder."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="/data_share/zhh/ULEN/data/test/low",
        help="Input image folder.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/data_share/zhh/ULEN/result/lmax_test_low",
        help="Output folder for max(R,G,B) grayscale images.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input folder not found: {input_dir}")

    image_paths = list(iter_images(input_dir))
    if not image_paths:
        raise RuntimeError(f"No images found in: {input_dir}")

    for idx, image_path in enumerate(image_paths, start=1):
        rel_path = image_path.relative_to(input_dir)
        save_path = output_dir / rel_path.with_suffix(".png")
        save_lmax_image(image_path, save_path)
        print(f"[{idx}/{len(image_paths)}] saved {save_path}")

    print(f"Done. Saved {len(image_paths)} max(R,G,B) images to: {output_dir}")


if __name__ == "__main__":
    main()
