import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def loadRgb(path):
    return np.array(Image.open(path).convert("RGB")).astype(np.float32) / 255.0


def saveGray(path, img):
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(img, mode="L").save(path)


def saveRgb(path, img):
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(img, mode="RGB").save(path)


def getFont(size):
    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in font_paths:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def calcBrightness(img, mode):
    r = img[:, :, 0]
    g = img[:, :, 1]
    b = img[:, :, 2]
    if mode == "max":
        return np.maximum(np.maximum(r, g), b)
    if mode == "mean":
        return (r + g + b) / 3.0
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def makeDarkMask(brightness, percentile, threshold, soft, blur_ksize):
    if threshold >= 0:
        thr = threshold
    else:
        thr = float(np.percentile(brightness, percentile))

    if soft:
        eps = max(thr * 0.35, 1e-4)
        mask = np.clip((brightness - thr) / eps, 0.0, 1.0)
    else:
        # mask=1表示可信区域，可以用于监督；mask=0表示低亮度区域，不监督。
        mask = (brightness >= thr).astype(np.float32)

    if blur_ksize > 1:
        if blur_ksize % 2 == 0:
            blur_ksize += 1
        mask = cv2.GaussianBlur(mask, (blur_ksize, blur_ksize), 0)
        mask = np.clip(mask, 0.0, 1.0)

    dark = 1.0 - mask
    return mask, dark, thr


def makeMaskOverlay(input_img, dark):
    overlay = input_img.copy()
    red = np.zeros_like(input_img)
    red[:, :, 0] = 1.0
    alpha = dark[:, :, None] * 0.55
    overlay = overlay * (1.0 - alpha) + red * alpha
    return overlay


def addTitle(img, title):
    pil = Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(pil)
    font = getFont(max(14, pil.size[0] // 70))
    box = draw.textbbox((0, 0), title, font=font)
    w = box[2] - box[0]
    h = box[3] - box[1]
    draw.rectangle((0, 0, w + 14, h + 10), fill=(0, 0, 0))
    draw.text((7, 5), title, font=font, fill=(255, 255, 255))
    return np.array(pil).astype(np.float32) / 255.0


def concatForCheck(input_img, gt1_img, dark, supervise_mask, threshold):
    h, w = input_img.shape[:2]
    if gt1_img.shape[:2] != (h, w):
        gt1_img = np.array(
            Image.fromarray(np.clip(gt1_img * 255.0, 0, 255).astype(np.uint8)).resize(
                (w, h), Image.BICUBIC
            )
        ).astype(np.float32) / 255.0

    dark_rgb = np.repeat(dark[:, :, None], 3, axis=2)
    mask_rgb = np.repeat(supervise_mask[:, :, None], 3, axis=2)
    overlay = makeMaskOverlay(input_img, dark)

    panels = [
        addTitle(input_img, "input low"),
        addTitle(gt1_img, "pseudo gt1"),
        addTitle(dark_rgb, "dark region"),
        addTitle(mask_rgb, "supervise mask"),
        addTitle(overlay, "dark overlay thr={:.4f}".format(threshold)),
    ]
    return np.concatenate(panels, axis=1)


def collectImages(input_dir):
    image_paths = []
    for ext in ["*.jpg", "*.png", "*.jpeg", "*.JPG", "*.PNG", "*.JPEG"]:
        image_paths.extend(Path(input_dir).glob(ext))
    return sorted(image_paths)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="/data_share/zhh/ULEN/data/test/low")
    parser.add_argument("--gt1_dir", default="/data_share/zhh/ULEN/result/S/gt1")
    parser.add_argument("--output_dir", default="/data_share/zhh/ULEN/result/S/dark_mask_check")
    parser.add_argument("--brightness", choices=["y709", "max", "mean"], default="y709")
    parser.add_argument("--percentile", type=float, default=20.0)
    parser.add_argument("--threshold", type=float, default=-1.0)
    parser.add_argument("--soft", action="store_true")
    parser.add_argument("--blur_ksize", type=int, default=0)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    mask_dir = output_dir / "supervise_mask"
    dark_dir = output_dir / "dark_region"
    concat_dir = output_dir / "concat"
    mask_dir.mkdir(parents=True, exist_ok=True)
    dark_dir.mkdir(parents=True, exist_ok=True)
    concat_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    missing = []
    for input_path in collectImages(args.input_dir):
        name = input_path.name
        gt1_path = Path(args.gt1_dir) / name
        if not gt1_path.exists():
            missing.append(name)
            continue

        input_img = loadRgb(input_path)
        gt1_img = loadRgb(gt1_path)
        brightness = calcBrightness(input_img, args.brightness)
        supervise_mask, dark, threshold = makeDarkMask(
            brightness,
            args.percentile,
            args.threshold,
            args.soft,
            args.blur_ksize,
        )

        saveGray(mask_dir / name, supervise_mask)
        saveGray(dark_dir / name, dark)
        concat = concatForCheck(input_img, gt1_img, dark, supervise_mask, threshold)
        saveRgb(concat_dir / name, concat)
        rows.append((name, threshold, float(dark.mean()), float(supervise_mask.mean())))

    summary_path = output_dir / "summary.csv"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("name,threshold,dark_ratio,supervise_mask_mean\n")
        for name, threshold, dark_ratio, mask_mean in rows:
            f.write("{},{:.8f},{:.8f},{:.8f}\n".format(name, threshold, dark_ratio, mask_mean))
        if missing:
            f.write("\nmissing_gt1\n")
            for name in missing:
                f.write("{}\n".format(name))

    print("saved:", output_dir)
    print("count:", len(rows))
    print("missing_gt1:", len(missing))
    print("mask meaning: supervise_mask=1 supervised, supervise_mask=0 ignored")


if __name__ == "__main__":
    main()
