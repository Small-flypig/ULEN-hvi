import argparse
import os
import re
from zipfile import ZipFile
from xml.etree import ElementTree as ET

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


def getFont(image_width):
    font_size = max(14, image_width // 72)
    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in font_paths:
        if os.path.exists(path):
            return ImageFont.truetype(path, font_size)
    return ImageFont.load_default()


def drawOneImage(image_path, output_path, item):
    image = Image.open(image_path).convert("RGB")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = getFont(image.size[0])

    psnr = float(item["psnr"])
    ssim = float(item["ssim"])
    lpips = float(item["lpips"])
    lines = [
        "PSNR : {:.4f}".format(psnr),
        "SSIM : {:.4f}".format(ssim),
        "LPIPS: {:.4f}".format(lpips),
    ]

    padding = max(6, image.size[0] // 150)
    line_gap = max(2, image.size[0] // 420)
    text_boxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
    text_w = max(box[2] - box[0] for box in text_boxes)
    text_h = sum(box[3] - box[1] for box in text_boxes) + line_gap * (len(lines) - 1)
    box = (0, 0, text_w + padding * 2, text_h + padding * 2)

    draw.rectangle(box, fill=(0, 0, 0, 125))

    y = padding
    for line, text_box in zip(lines, text_boxes):
        draw.text((padding, y), line, font=font, fill=(255, 255, 255, 255))
        y += text_box[3] - text_box[1] + line_gap

    image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    image.save(output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", default="/data_share/zhh/ULEN/result/S/I")
    parser.add_argument("--metrics_xlsx", default="/data_share/zhh/ULEN/result/S/metrics.xlsx")
    parser.add_argument("--output_dir", default="/data_share/zhh/ULEN/result/S/measure")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    metrics = readMetricsXlsx(args.metrics_xlsx)

    saved = 0
    missing = []
    for item in metrics:
        name = item["name"]
        image_path = os.path.join(args.image_dir, name)
        output_path = os.path.join(args.output_dir, name)
        if not os.path.exists(image_path):
            missing.append(name)
            continue
        drawOneImage(image_path, output_path, item)
        saved += 1

    missing_path = os.path.join(args.output_dir, "missing.txt")
    with open(missing_path, "w", encoding="utf-8") as f:
        for name in missing:
            f.write(name + "\n")

    print("saved:", saved)
    print("missing:", len(missing))
    print("output_dir:", args.output_dir)


if __name__ == "__main__":
    main()
