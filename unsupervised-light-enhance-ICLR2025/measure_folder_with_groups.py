import argparse
import csv
import glob
import os
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import lpips
import numpy as np
import torch
from PIL import Image


def ssim(prediction, target):
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    img1 = prediction.astype(np.float64)
    img2 = target.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    return ssim_map.mean()


def calculateSsim(target, ref):
    # target/ref: RGB图像, numpy格式, 数值范围[0,255]
    img1 = np.array(target, dtype=np.float64)
    img2 = np.array(ref, dtype=np.float64)
    if not img1.shape == img2.shape:
        raise ValueError("Input images must have the same dimensions.")
    if img1.ndim == 2:
        return ssim(img1, img2)
    if img1.ndim == 3:
        if img1.shape[2] == 3:
            ssims = []
            for i in range(3):
                ssims.append(ssim(img1[:, :, i], img2[:, :, i]))
            return np.array(ssims).mean()
        if img1.shape[2] == 1:
            return ssim(np.squeeze(img1), np.squeeze(img2))
    raise ValueError("Wrong input image dimensions.")


def calculatePsnr(target, ref):
    # target/ref: RGB图像, numpy格式, 数值范围[0,255]
    img1 = np.array(target, dtype=np.float32)
    img2 = np.array(ref, dtype=np.float32)
    mse = np.mean(np.square(img1 - img2))
    if mse <= 1e-12:
        return float("inf")
    return 10.0 * np.log10(255.0 * 255.0 / mse)


def normalizeHigherBetter(values):
    values = np.array(values, dtype=np.float64)
    min_v = np.min(values)
    max_v = np.max(values)
    if max_v - min_v < 1e-12:
        return np.ones_like(values)
    return (values - min_v) / (max_v - min_v)


def normalizeLowerBetter(values):
    values = np.array(values, dtype=np.float64)
    min_v = np.min(values)
    max_v = np.max(values)
    if max_v - min_v < 1e-12:
        return np.ones_like(values)
    return (max_v - values) / (max_v - min_v)


def assignGroups(rows):
    psnr_scores = normalizeHigherBetter([row["psnr"] for row in rows])
    ssim_scores = normalizeHigherBetter([row["ssim"] for row in rows])
    lpips_scores = normalizeLowerBetter([row["lpips"] for row in rows])

    for i, row in enumerate(rows):
        row["score"] = float((psnr_scores[i] + ssim_scores[i] + lpips_scores[i]) / 3.0)

    sorted_rows = sorted(rows, key=lambda item: item["score"], reverse=True)
    n = len(sorted_rows)
    high_end = n // 3
    medium_end = 2 * n // 3
    for i, row in enumerate(sorted_rows):
        if i < high_end:
            row["group"] = "high"
        elif i < medium_end:
            row["group"] = "medium"
        else:
            row["group"] = "low"

    return sorted(rows, key=lambda item: item["name"])


def writeCsv(path, rows):
    fieldnames = ["name", "psnr", "ssim", "lpips", "score", "group"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "name": row["name"],
                "psnr": "{:.6f}".format(row["psnr"]),
                "ssim": "{:.6f}".format(row["ssim"]),
                "lpips": "{:.6f}".format(row["lpips"]),
                "score": "{:.6f}".format(row["score"]),
                "group": row["group"],
            })


def buildXlsxSheetRows(rows):
    sheet_rows = [["name", "psnr", "ssim", "lpips", "score", "group"]]
    for row in rows:
        sheet_rows.append([
            row["name"],
            "{:.6f}".format(row["psnr"]),
            "{:.6f}".format(row["ssim"]),
            "{:.6f}".format(row["lpips"]),
            "{:.6f}".format(row["score"]),
            row["group"],
        ])
    return sheet_rows


def writeXlsx(path, rows):
    sheet_rows = buildXlsxSheetRows(rows)
    shared_strings = []
    shared_string_index = {}

    def getSharedStringId(text):
        if text not in shared_string_index:
            shared_string_index[text] = len(shared_strings)
            shared_strings.append(text)
        return shared_string_index[text]

    row_xml_list = []
    for row_id, row in enumerate(sheet_rows, start=1):
        cell_xml_list = []
        for col_id, cell_value in enumerate(row, start=1):
            cell_ref = "{}{}".format(chr(ord("A") + col_id - 1), row_id)
            string_id = getSharedStringId(str(cell_value))
            cell_xml_list.append(
                '<c r="{}" t="s"><v>{}</v></c>'.format(cell_ref, string_id)
            )
        row_xml_list.append('<row r="{}">{}</row>'.format(row_id, "".join(cell_xml_list)))

    shared_xml_items = []
    for item in shared_strings:
        shared_xml_items.append("<si><t>{}</t></si>".format(escape(item)))

    content_types_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>
<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""

    rels_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""

    workbook_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="Metrics" sheetId="1" r:id="rId1"/></sheets>
</workbook>"""

    workbook_rels_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>
</Relationships>"""

    sheet_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<sheetData>{}</sheetData>
</worksheet>""".format("".join(row_xml_list))

    shared_strings_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="{0}" uniqueCount="{0}">{1}</sst>""".format(
        len(shared_strings), "".join(shared_xml_items)
    )

    styles_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>
<fills count="1"><fill><patternFill patternType="none"/></fill></fills>
<borders count="1"><border/></borders>
<cellStyleXfs count="1"><xf/></cellStyleXfs>
<cellXfs count="1"><xf xfId="0"/></cellXfs>
<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
</styleSheet>"""

    core_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
<dc:creator>Codex</dc:creator>
<cp:lastModifiedBy>Codex</cp:lastModifiedBy>
</cp:coreProperties>"""

    app_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
<Application>Codex</Application>
</Properties>"""

    with ZipFile(path, "w", compression=ZIP_DEFLATED) as zip_file:
        zip_file.writestr("[Content_Types].xml", content_types_xml)
        zip_file.writestr("_rels/.rels", rels_xml)
        zip_file.writestr("xl/workbook.xml", workbook_xml)
        zip_file.writestr("xl/_rels/workbook.xml.rels", workbook_rels_xml)
        zip_file.writestr("xl/worksheets/sheet1.xml", sheet_xml)
        zip_file.writestr("xl/sharedStrings.xml", shared_strings_xml)
        zip_file.writestr("xl/styles.xml", styles_xml)
        zip_file.writestr("docProps/core.xml", core_xml)
        zip_file.writestr("docProps/app.xml", app_xml)


def writeGroupFiles(output_dir, rows):
    for group_name in ["high", "medium", "low"]:
        group_rows = [row for row in rows if row["group"] == group_name]
        group_rows = sorted(group_rows, key=lambda item: item["score"], reverse=True)
        path = os.path.join(output_dir, "{}.txt".format(group_name))
        with open(path, "w", encoding="utf-8") as f:
            for row in group_rows:
                f.write(
                    "{}  psnr={:.4f}  ssim={:.4f}  lpips={:.4f}  score={:.4f}\n".format(
                        row["name"], row["psnr"], row["ssim"], row["lpips"], row["score"]
                    )
                )


def writeSummary(path, rows, missing_names):
    psnr_values = np.array([row["psnr"] for row in rows], dtype=np.float64)
    ssim_values = np.array([row["ssim"] for row in rows], dtype=np.float64)
    lpips_values = np.array([row["lpips"] for row in rows], dtype=np.float64)
    with open(path, "w", encoding="utf-8") as f:
        f.write("count: {}\n".format(len(rows)))
        f.write("avg_psnr: {:.6f}\n".format(float(psnr_values.mean())))
        f.write("avg_ssim: {:.6f}\n".format(float(ssim_values.mean())))
        f.write("avg_lpips: {:.6f}\n".format(float(lpips_values.mean())))
        f.write("high_count: {}\n".format(sum(row["group"] == "high" for row in rows)))
        f.write("medium_count: {}\n".format(sum(row["group"] == "medium" for row in rows)))
        f.write("low_count: {}\n".format(sum(row["group"] == "low" for row in rows)))
        if missing_names:
            f.write("missing_gt_count: {}\n".format(len(missing_names)))
            f.write("missing_gt_names:\n")
            for name in missing_names:
                f.write("{}\n".format(name))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", default="/data_share/zhh/ULEN/result/S/I")
    parser.add_argument("--gt_dir", default="/data_share/zhh/ULEN/data/test/high")
    parser.add_argument("--output_dir", default="/data_share/zhh/ULEN/result/S/I_metrics")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss_fn = lpips.LPIPS(net="alex").to(device)
    loss_fn.eval()

    rows = []
    missing_names = []
    image_paths = []
    for ext in ["*.jpg", "*.png", "*.jpeg", "*.JPG", "*.PNG", "*.JPEG"]:
        image_paths.extend(glob.glob(os.path.join(args.result_dir, ext)))
    image_paths = sorted(image_paths)

    with torch.no_grad():
        for item in image_paths:
            name = os.path.basename(item)
            gt_path = os.path.join(args.gt_dir, name)
            if not os.path.exists(gt_path):
                missing_names.append(name)
                continue

            pred_img = Image.open(item).convert("RGB")
            gt_img = Image.open(gt_path).convert("RGB")
            gt_w, gt_h = gt_img.size
            pred_img = pred_img.resize((gt_w, gt_h), Image.BICUBIC)

            pred_np = np.array(pred_img)
            gt_np = np.array(gt_img)
            score_psnr = calculatePsnr(pred_np, gt_np)
            score_ssim = calculateSsim(pred_np, gt_np)

            pred_lpips = lpips.im2tensor(cv2.resize(lpips.load_image(item), (gt_w, gt_h))).to(device)
            gt_lpips = lpips.im2tensor(lpips.load_image(gt_path)).to(device)
            score_lpips = float(loss_fn.forward(gt_lpips, pred_lpips).item())

            rows.append({
                "name": name,
                "psnr": float(score_psnr),
                "ssim": float(score_ssim),
                "lpips": score_lpips,
            })

    rows = assignGroups(rows)
    writeCsv(os.path.join(args.output_dir, "metrics.csv"), rows)
    writeXlsx(os.path.join(args.output_dir, "metrics.xlsx"), rows)
    writeGroupFiles(args.output_dir, rows)
    writeSummary(os.path.join(args.output_dir, "summary.txt"), rows, missing_names)

    print("saved:", args.output_dir)
    print("count:", len(rows))
    print("avg_psnr: {:.4f}".format(np.mean([row["psnr"] for row in rows])))
    print("avg_ssim: {:.4f}".format(np.mean([row["ssim"] for row in rows])))
    print("avg_lpips: {:.4f}".format(np.mean([row["lpips"] for row in rows])))


if __name__ == "__main__":
    main()
