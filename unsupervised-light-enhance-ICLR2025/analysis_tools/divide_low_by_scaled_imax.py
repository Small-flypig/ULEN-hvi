import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def load_rgb_image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def load_gray_image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def save_rgb_image(path: Path, image: np.ndarray) -> None:
    image_u8 = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(image_u8, mode="RGB").save(path, quality=95)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Divide low-light RGB images by scaled Imax maps."
    )
    parser.add_argument(
        "--low_dir",
        type=str,
        default="/data_share/zhh/ULEN/data/test/low",
        help="Folder containing low-light RGB images.",
    )
    parser.add_argument(
        "--imax_dir",
        type=str,
        default="/data_share/zhh/ULEN/result/S/Imax",
        help="Folder containing Imax images.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/data_share/zhh/ULEN/result/S/low_div_Imax_x2",
        help="Folder to save RGB outputs.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=2.0,
        help="Scale factor applied to Imax before division.",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=1e-4,
        help="Small constant to avoid division by zero.",
    )
    args = parser.parse_args()

    low_dir = Path(args.low_dir)
    imax_dir = Path(args.imax_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    missing = []

    for low_path in sorted(low_dir.glob("*")):
        if not low_path.is_file():
            continue
        imax_path = imax_dir / low_path.name
        if not imax_path.exists():
            missing.append(low_path.name)
            continue

        low = load_rgb_image(low_path)
        imax = load_gray_image(imax_path)
        scaled_imax = imax * args.scale
        result = np.clip(low / (scaled_imax[..., None] + args.eps), 0.0, 1.0)
        save_rgb_image(output_dir / low_path.name, result)
        saved += 1

    print(f"saved={saved}")
    print(f"missing={len(missing)}")
    if missing:
        print("missing_files=" + ",".join(missing[:20]))


if __name__ == "__main__":
    main()
