# linear_enhance.py
import argparse
from pathlib import Path

import cv2
import numpy as np


def linear_enhance_image(img, scale):
    """
    整体线性比例增强:
        out = img * scale

    img:  输入图像, shape 可以是 [H, W] 或 [H, W, C]
    scale: 增强比例, 例如 1.2 / 1.5 / 2.0
    """

    dtype = img.dtype

    if dtype == np.uint8:
        max_value = 255
    elif dtype == np.uint16:
        max_value = 65535
    else:
        max_value = 1.0

    out = img.astype(np.float32) * scale
    out = np.clip(out, 0, max_value)

    return out.astype(dtype)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="输入图像文件夹路径"
    )

    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="输出图像文件夹路径"
    )

    parser.add_argument(
        "--scale",
        type=float,
        default=1.5,
        help="线性增强比例，例如 1.2、1.5、2.0"
    )

    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_suffixes = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]

    image_paths = [
        p for p in input_dir.rglob("*")
        if p.suffix.lower() in image_suffixes
    ]

    print(f"Found {len(image_paths)} images.")
    print(f"Scale factor: {args.scale}")

    for img_path in image_paths:
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)

        if img is None:
            print(f"Skip unreadable file: {img_path}")
            continue

        enhanced = linear_enhance_image(img, args.scale)

        relative_path = img_path.relative_to(input_dir)
        save_path = output_dir / relative_path
        save_path.parent.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(save_path), enhanced)

    print(f"Done. Results saved to: {output_dir}")


if __name__ == "__main__":
    main()