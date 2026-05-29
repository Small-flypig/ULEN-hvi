import argparse
import os
import re
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def cellColumnIndex(cell_name):
    letters = "".join(re.findall("[A-Z]+", cell_name))
    idx = 0
    for ch in letters:
        idx = idx * 26 + ord(ch) - ord("A") + 1
    return idx - 1


def readSharedStrings(zip_file):
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    if "xl/sharedStrings.xml" not in zip_file.namelist():
        return []
    root = ET.fromstring(zip_file.read("xl/sharedStrings.xml"))
    strings = []
    for item in root.findall("a:si", ns):
        texts = []
        for text in item.findall(".//a:t", ns):
            texts.append(text.text or "")
        strings.append("".join(texts))
    return strings


def readMetricsXlsx(path):
    # 读取metrics.xlsx中的Metrics表，输出每张图对应的PSNR/SSIM/LPIPS
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(path) as zip_file:
        shared_strings = readSharedStrings(zip_file)
        sheet = ET.fromstring(zip_file.read("xl/worksheets/sheet1.xml"))

        rows = []
        for row in sheet.findall(".//a:sheetData/a:row", ns):
            values = {}
            for cell in row.findall("a:c", ns):
                cell_name = cell.attrib.get("r", "")
                value_node = cell.find("a:v", ns)
                value = "" if value_node is None else value_node.text
                if cell.attrib.get("t") == "s" and value != "":
                    value = shared_strings[int(value)]
                values[cellColumnIndex(cell_name)] = value

            if values:
                max_idx = max(values.keys())
                rows.append([values.get(i, "") for i in range(max_idx + 1)])

    header = rows[0]
    metrics = []
    for row in rows[1:]:
        item = {}
        for i, key in enumerate(header):
            if i < len(row):
                item[key] = row[i]
        if item.get("name"):
            metrics.append(item)
    return metrics


def getPsnrBin(psnr):
    if psnr < 19.0:
        return "psnr_lt19"
    if psnr < 20.0:
        return "psnr_19_20"
    if psnr < 21.0:
        return "psnr_20_21"
    if psnr < 22.0:
        return "psnr_21_22"
    return "psnr_ge22"


def getFont(size):
    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in font_paths:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def calculatePsnr(target, ref):
    # target/ref: RGB图像, numpy格式, 数值范围[0,255]
    img1 = np.array(target, dtype=np.float32)
    img2 = np.array(ref, dtype=np.float32)
    mse = np.mean(np.square(img1 - img2))
    if mse <= 1e-12:
        return float("inf")
    return 10.0 * np.log10(255.0 * 255.0 / mse)


def drawHeader(draw, image_width, header_h, item, gt1_psnr, font):
    left_text = "{}   PSNR {:.3f}   SSIM {:.4f}   LPIPS {:.4f}".format(
        item["name"], float(item["psnr"]), float(item["ssim"]), float(item["lpips"])
    )
    right_text = "gt1 PSNR {:.3f}".format(gt1_psnr)
    draw.rectangle((0, 0, image_width, header_h), fill=(20, 20, 20))
    draw.text((12, 6), left_text, font=font, fill=(255, 255, 255))
    right_box = draw.textbbox((0, 0), right_text, font=font)
    right_w = right_box[2] - right_box[0]
    draw.text((image_width - right_w - 12, 6), right_text, font=font, fill=(255, 255, 255))


def makePair(pred_path, gt_path, gt1_path, output_path, item):
    pred = Image.open(pred_path).convert("RGB")
    gt = Image.open(gt_path).convert("RGB")
    gt1 = Image.open(gt1_path).convert("RGB")
    gt = gt.resize(pred.size, Image.BICUBIC)
    gt1 = gt1.resize(pred.size, Image.BICUBIC)

    font_size = max(14, pred.size[0] // 80)
    font = getFont(font_size)
    header_h = max(28, font_size + 12)

    canvas = Image.new("RGB", (pred.size[0] * 3, pred.size[1] + header_h), (0, 0, 0))
    canvas.paste(pred, (0, header_h))
    canvas.paste(gt, (pred.size[0], header_h))
    canvas.paste(gt1, (pred.size[0] * 2, header_h))

    gt1_psnr = calculatePsnr(np.array(gt1), np.array(gt))
    draw = ImageDraw.Draw(canvas)
    drawHeader(draw, canvas.size[0], header_h, item, gt1_psnr, font)

    label_font = getFont(max(14, font_size))
    draw.rectangle((0, header_h, 80, header_h + 24), fill=(0, 0, 0))
    draw.rectangle((pred.size[0], header_h, pred.size[0] + 50, header_h + 24), fill=(0, 0, 0))
    draw.rectangle((pred.size[0] * 2, header_h, pred.size[0] * 2 + 60, header_h + 24), fill=(0, 0, 0))
    draw.text((8, header_h + 3), "Result", font=label_font, fill=(255, 255, 255))
    draw.text((pred.size[0] + 8, header_h + 3), "GT", font=label_font, fill=(255, 255, 255))
    draw.text((pred.size[0] * 2 + 8, header_h + 3), "gt1", font=label_font, fill=(255, 255, 255))

    canvas.save(output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", default="/data_share/zhh/ULEN/result/S/I")
    parser.add_argument("--gt_dir", default="/data_share/zhh/ULEN/data/test/high")
    parser.add_argument("--gt1_dir", default="/data_share/zhh/ULEN/result/S/gt1")
    parser.add_argument("--metrics_xlsx", default="/data_share/zhh/ULEN/result/S/metrics.xlsx")
    parser.add_argument("--output_root", default="/data_share/zhh/ULEN/result/S/measure")
    args = parser.parse_args()

    metrics = readMetricsXlsx(args.metrics_xlsx)
    bin_names = ["psnr_lt19", "psnr_19_20", "psnr_20_21", "psnr_21_22", "psnr_ge22"]
    for bin_name in bin_names:
        os.makedirs(os.path.join(args.output_root, bin_name), exist_ok=True)

    counts = {bin_name: 0 for bin_name in bin_names}
    missing = []
    for item in metrics:
        name = item["name"]
        pred_path = os.path.join(args.image_dir, name)
        gt_path = os.path.join(args.gt_dir, name)
        gt1_path = os.path.join(args.gt1_dir, name)
        if not os.path.exists(pred_path) or not os.path.exists(gt_path) or not os.path.exists(gt1_path):
            missing.append(name)
            continue

        psnr = float(item["psnr"])
        bin_name = getPsnrBin(psnr)
        output_name = "{:.3f}_{}".format(psnr, name)
        output_path = os.path.join(args.output_root, bin_name, output_name)
        makePair(pred_path, gt_path, gt1_path, output_path, item)
        counts[bin_name] += 1

    summary_path = os.path.join(args.output_root, "psnr_bins_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        for bin_name in bin_names:
            f.write("{}: {}\n".format(bin_name, counts[bin_name]))
        f.write("missing: {}\n".format(len(missing)))
        for name in missing:
            f.write(name + "\n")

    for bin_name in bin_names:
        print(bin_name, counts[bin_name])
    print("missing", len(missing))
    print("summary", summary_path)


if __name__ == "__main__":
    main()
