import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def collect_images(input_dir):
    image_paths = []
    for ext in ["*.jpg", "*.png", "*.jpeg", "*.JPG", "*.PNG", "*.JPEG"]:
        image_paths.extend(Path(input_dir).glob(ext))
    return sorted(image_paths)


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0


def load_gray(path):
    return np.asarray(Image.open(path).convert("L")).astype(np.float32) / 255.0


def save_rgb(path, img):
    img = np.clip(img * 255.0, 0, 255).round().astype(np.uint8)
    Image.fromarray(img, mode="RGB").save(path)


def save_gray(path, img):
    img = np.clip(img * 255.0, 0, 255).round().astype(np.uint8)
    Image.fromarray(img, mode="L").save(path)


def get_font(size):
    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in font_paths:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def add_title(img, title):
    pil = Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(pil)
    font = get_font(max(14, pil.size[0] // 70))
    box = draw.textbbox((0, 0), title, font=font)
    w = box[2] - box[0]
    h = box[3] - box[1]
    draw.rectangle((0, 0, w + 14, h + 10), fill=(0, 0, 0))
    draw.text((7, 5), title, font=font, fill=(255, 255, 255))
    return np.asarray(pil).astype(np.float32) / 255.0


def normalize_mask(mask):
    mask = np.clip(mask, 0.0, 1.0).astype(np.float32)
    unique_values = np.unique(mask)
    if unique_values.size <= 1:
        return mask
    if unique_values.size <= 8 and unique_values.max() > unique_values.min():
        return (mask - unique_values.min()) / max(float(unique_values.max() - unique_values.min()), 1e-8)
    return mask


def make_overlay(img, mask, color, alpha_scale):
    color_map = np.zeros_like(img)
    color_map[:, :, 0] = float(color[0]) / 255.0
    color_map[:, :, 1] = float(color[1]) / 255.0
    color_map[:, :, 2] = float(color[2]) / 255.0
    alpha = np.clip(mask[:, :, None] * alpha_scale, 0.0, 1.0)
    return img * (1.0 - alpha) + color_map * alpha


def parse_color(text):
    parts = [int(x.strip()) for x in text.split(",")]
    if len(parts) != 3:
        raise ValueError("color must be r,g,b")
    return parts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", default="/data_share/zhh/ULEN/data/test/low")
    parser.add_argument("--mask_dir", default="/data_share/zhh/ULEN/myresult/unetpriorhhmak/sat_weight_mask")
    parser.add_argument("--output_dir", default="/data_share/zhh/ULEN/myresult/unetpriorhhmak/sat_weight_mask_overlay")
    parser.add_argument("--color", default="255,0,0")
    parser.add_argument("--alpha", type=float, default=0.55)
    parser.add_argument("--save_concat", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    overlay_dir = output_dir / "overlay"
    mask_vis_dir = output_dir / "mask_vis"
    concat_dir = output_dir / "concat"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    mask_vis_dir.mkdir(parents=True, exist_ok=True)
    if args.save_concat:
        concat_dir.mkdir(parents=True, exist_ok=True)

    color = parse_color(args.color)
    image_paths = collect_images(args.image_dir)
    rows = []
    missing = []

    for image_path in image_paths:
        stem = image_path.stem
        mask_path = None
        for ext in [".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"]:
            candidate = Path(args.mask_dir) / (stem + ext)
            if candidate.exists():
                mask_path = candidate
                break
        if mask_path is None:
            missing.append(stem)
            continue

        img = load_rgb(image_path)
        mask = load_gray(mask_path)
        if mask.shape != img.shape[:2]:
            mask = np.asarray(
                Image.fromarray((mask * 255.0).round().astype(np.uint8), mode="L").resize(
                    (img.shape[1], img.shape[0]), Image.BILINEAR
                )
            ).astype(np.float32) / 255.0

        mask_norm = normalize_mask(mask)
        overlay = make_overlay(img, mask_norm, color=color, alpha_scale=args.alpha)

        save_rgb(overlay_dir / "{}.png".format(stem), overlay)
        save_gray(mask_vis_dir / "{}.png".format(stem), mask_norm)

        if args.save_concat:
            mask_rgb = np.repeat(mask_norm[:, :, None], 3, axis=2)
            concat = np.concatenate(
                [
                    add_title(img, "input"),
                    add_title(mask_rgb, "mask"),
                    add_title(overlay, "overlay"),
                ],
                axis=1,
            )
            save_rgb(concat_dir / "{}.png".format(stem), concat)

        rows.append((stem, float(mask.mean()), float(mask_norm.mean())))

    summary_path = output_dir / "summary.csv"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("name,mask_mean,mask_norm_mean\n")
        for stem, mask_mean, mask_norm_mean in rows:
            f.write("{},{:.8f},{:.8f}\n".format(stem, mask_mean, mask_norm_mean))
        if missing:
            f.write("\nmissing_mask\n")
            for stem in missing:
                f.write("{}\n".format(stem))

    print("saved:", output_dir)
    print("images:", len(rows))
    print("missing:", len(missing))


if __name__ == "__main__":
    main()
