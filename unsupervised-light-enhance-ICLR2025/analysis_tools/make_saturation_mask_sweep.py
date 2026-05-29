import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def collect_images(input_dir):
    image_paths = []
    for ext in ["*.jpg", "*.png", "*.jpeg", "*.JPG", "*.PNG", "*.JPEG"]:
        image_paths.extend(Path(input_dir).glob(ext))
    return sorted(image_paths)


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0


def save_gray(path, img):
    img = np.clip(img * 255.0, 0, 255).round().astype(np.uint8)
    Image.fromarray(img, mode="L").save(path)


def save_rgb(path, img):
    img = np.clip(img * 255.0, 0, 255).round().astype(np.uint8)
    Image.fromarray(img, mode="RGB").save(path)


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


def compute_saturation_map(img, eps=1e-6):
    max_rgb = img.max(axis=2, keepdims=False)
    min_rgb = img.min(axis=2, keepdims=False)
    sat = (max_rgb - min_rgb) / np.maximum(max_rgb, eps)
    sat[max_rgb <= eps] = 0.0
    return sat.astype(np.float32)


def compute_green_chroma(img, eps=1e-6):
    r = img[:, :, 0]
    g = img[:, :, 1]
    b = img[:, :, 2]
    denom = np.maximum(r + g + b, eps)
    return g / denom


def box_blur_gray(img, radius):
    if radius <= 0:
        return img.astype(np.float32)
    u8 = np.clip(img * 255.0, 0, 255).round().astype(np.uint8)
    blur = Image.fromarray(u8, mode="L").filter(ImageFilter.BoxBlur(radius))
    return np.asarray(blur).astype(np.float32) / 255.0


def make_low_sat_mask(sat_blur, threshold_u8):
    threshold = float(threshold_u8) / 255.0
    low_region = (sat_blur < threshold).astype(np.float32)
    return low_region, threshold


def make_green_rescue_mask(img, green_g_chroma_thr, green_dom_margin, green_min_g):
    r = img[:, :, 0]
    g = img[:, :, 1]
    b = img[:, :, 2]
    g_chroma = compute_green_chroma(img)
    green = (
        (g_chroma >= green_g_chroma_thr)
        & (g >= r + green_dom_margin)
        & (g >= b + green_dom_margin)
        & (g >= green_min_g)
    )
    return green.astype(np.float32), g_chroma


def make_weight_mask(low_region, low_weight, high_weight):
    return low_region * float(low_weight) + (1.0 - low_region) * float(high_weight)


def make_overlay(img, low_region, rescued_green=None):
    overlay = img.copy()
    red = np.zeros_like(img)
    red[:, :, 0] = 1.0
    alpha = low_region[:, :, None] * 0.55
    overlay = overlay * (1.0 - alpha) + red * alpha
    if rescued_green is not None:
        green = np.zeros_like(img)
        green[:, :, 1] = 1.0
        alpha_g = rescued_green[:, :, None] * 0.55
        overlay = overlay * (1.0 - alpha_g) + green * alpha_g
    return overlay


def make_preview_row(input_img, low_region, rescued_green, weight_mask, radius, threshold_u8, low_ratio, rescue_ratio):
    low_rgb = np.repeat(low_region[:, :, None], 3, axis=2)
    rescue_rgb = np.repeat(rescued_green[:, :, None], 3, axis=2)
    weight_rgb = np.repeat(weight_mask[:, :, None], 3, axis=2)
    overlay = make_overlay(input_img, low_region, rescued_green)
    panels = [
        add_title(input_img, "input"),
        add_title(low_rgb, "low r{} t{}".format(radius, threshold_u8)),
        add_title(rescue_rgb, "green rescue"),
        add_title(weight_rgb, "weight mask"),
        add_title(overlay, "low={:.3f} rescue={:.3f}".format(low_ratio, rescue_ratio)),
    ]
    return np.concatenate(panels, axis=1)


def parse_int_list(text):
    values = []
    for item in text.split(","):
        item = item.strip()
        if item:
            values.append(int(item))
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="/data_share/zhh/ULEN/result/unetprior/I")
    parser.add_argument("--output_dir", default="/data_share/zhh/ULEN/myresult/unetprior_sat_mask_green_sweep")
    parser.add_argument("--thresholds", default="40,48,56,64,72,80,96")
    parser.add_argument("--box_blur_radii", default="2,3,5")
    parser.add_argument("--low_weight", type=float, default=1.0)
    parser.add_argument("--high_weight", type=float, default=0.25)
    parser.add_argument("--green_g_chroma_thr", type=float, default=0.38)
    parser.add_argument("--green_dom_margin", type=float, default=0.02)
    parser.add_argument("--green_min_g", type=float, default=0.18)
    parser.add_argument("--sample_names", default="0801,0802,0964,1000")
    args = parser.parse_args()

    thresholds = parse_int_list(args.thresholds)
    blur_radii = parse_int_list(args.box_blur_radii)
    sample_names = {name.strip() for name in args.sample_names.split(",") if name.strip()}
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    overview_dir = output_dir / "overview"
    overview_dir.mkdir(parents=True, exist_ok=True)

    combo_dirs = {}
    for radius in blur_radii:
        for thr in thresholds:
            combo_name = "r{:02d}_t{:03d}".format(radius, thr)
            combo_dir = output_dir / combo_name
            combo_dir.mkdir(parents=True, exist_ok=True)
            combo_dirs[(radius, thr)] = combo_dir

    rows = []
    preview_rows = {name: [] for name in sample_names}
    image_paths = collect_images(args.input_dir)

    for image_path in image_paths:
        name = image_path.name
        stem = image_path.stem
        img = load_rgb(image_path)
        sat = compute_saturation_map(img)
        green_rescue_base, g_chroma = make_green_rescue_mask(
            img,
            green_g_chroma_thr=args.green_g_chroma_thr,
            green_dom_margin=args.green_dom_margin,
            green_min_g=args.green_min_g,
        )

        for radius in blur_radii:
            sat_blur = box_blur_gray(sat, radius)
            for thr in thresholds:
                low_region_raw, threshold = make_low_sat_mask(sat_blur, thr)
                rescued_green = (low_region_raw * green_rescue_base).astype(np.float32)
                low_region = np.clip(low_region_raw - rescued_green, 0.0, 1.0)
                weight_mask = make_weight_mask(low_region, args.low_weight, args.high_weight)
                save_gray(combo_dirs[(radius, thr)] / "{}.png".format(stem), weight_mask)
                low_ratio = float(low_region.mean())
                rescue_ratio = float(rescued_green.mean())
                rows.append(
                    (
                        stem,
                        radius,
                        thr,
                        threshold,
                        low_ratio,
                        rescue_ratio,
                        float(weight_mask.mean()),
                        float(sat.mean()),
                        float(sat_blur.mean()),
                        float(g_chroma.mean()),
                    )
                )

                if stem in preview_rows:
                    preview_rows[stem].append(
                        make_preview_row(
                            img,
                            low_region,
                            rescued_green,
                            weight_mask,
                            radius,
                            thr,
                            low_ratio,
                            rescue_ratio,
                        )
                    )

    for stem, panels in preview_rows.items():
        if not panels:
            continue
        preview = np.concatenate(panels, axis=0)
        save_rgb(overview_dir / "{}_threshold_compare.png".format(stem), preview)

    summary_path = output_dir / "summary.csv"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("name,blur_radius,threshold_u8,threshold_01,low_ratio,rescue_green_ratio,weight_mean,sat_mean,sat_blur_mean,g_chroma_mean\n")
        for row in rows:
            f.write(
                "{},{},{},{:.8f},{:.8f},{:.8f},{:.8f},{:.8f},{:.8f},{:.8f}\n".format(
                    row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8], row[9]
                )
            )

    aggregate_path = output_dir / "aggregate_by_threshold.csv"
    with open(aggregate_path, "w", encoding="utf-8") as f:
        f.write("blur_radius,threshold_u8,threshold_01,images,low_ratio_mean,low_ratio_min,low_ratio_max,rescue_green_ratio_mean,weight_mean\n")
        for radius in blur_radii:
            for thr in thresholds:
                thr_rows = [row for row in rows if row[1] == radius and row[2] == thr]
                if not thr_rows:
                    continue
                low_ratios = np.array([row[4] for row in thr_rows], dtype=np.float32)
                rescue_ratios = np.array([row[5] for row in thr_rows], dtype=np.float32)
                weight_means = np.array([row[6] for row in thr_rows], dtype=np.float32)
                f.write(
                    "{},{},{:.8f},{},{:.8f},{:.8f},{:.8f},{:.8f},{:.8f}\n".format(
                        radius,
                        thr,
                        thr / 255.0,
                        len(thr_rows),
                        float(low_ratios.mean()),
                        float(low_ratios.min()),
                        float(low_ratios.max()),
                        float(rescue_ratios.mean()),
                        float(weight_means.mean()),
                    )
                )

    print("saved:", output_dir)
    print("images:", len(image_paths))
    print("blur_radii:", blur_radii)
    print("thresholds:", thresholds)
    print("overview:", overview_dir)
    print("summary:", summary_path)
    print("aggregate:", aggregate_path)


if __name__ == "__main__":
    main()
