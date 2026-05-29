import argparse
import glob
import os

import numpy as np
from PIL import Image


parser = argparse.ArgumentParser(description="Linearly amplify all images in a folder.")
parser.add_argument("--input_dir", type=str, required=True, help="input image folder")
parser.add_argument("--output_dir", type=str, required=True, help="output image folder")
parser.add_argument(
    "--mode",
    type=str,
    default="auto",
    choices=["auto", "scale"],
    help="auto: min-max normalize each image; scale: multiply by factor",
)
parser.add_argument(
    "--factor",
    type=float,
    default=20.0,
    help="linear scale factor when mode=scale",
)
opt = parser.parse_args()


def is_image_file(path):
    ext = os.path.splitext(path)[1].lower()
    return ext in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"]


def amplify_image(input_path, output_path):
    img = Image.open(input_path).convert("RGB")
    arr = np.asarray(img).astype(np.float32)

    if opt.mode == "auto":
        min_v = arr.min()
        max_v = arr.max()
        if max_v > min_v:
            out = (arr - min_v) / (max_v - min_v) * 255.0
        else:
            out = np.zeros_like(arr)
    else:
        out = arr * opt.factor

    out = np.clip(out, 0, 255).astype(np.uint8)
    Image.fromarray(out).save(output_path)

    print(
        f"{os.path.basename(input_path)} | "
        f"min={arr.min():.4f} max={arr.max():.4f} -> {output_path}"
    )


def main():
    if not os.path.isdir(opt.input_dir):
        raise FileNotFoundError(opt.input_dir)

    os.makedirs(opt.output_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(opt.input_dir, "*")))
    files = [f for f in files if os.path.isfile(f) and is_image_file(f)]
    if not files:
        raise RuntimeError(f"no image files found in {opt.input_dir}")

    for input_path in files:
        output_path = os.path.join(opt.output_dir, os.path.basename(input_path))
        amplify_image(input_path, output_path)

    print(f"done: {len(files)} images saved to {opt.output_dir}")


if __name__ == "__main__":
    main()
