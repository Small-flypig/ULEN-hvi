import argparse
import csv
import math
import os
from os.path import join, splitext

import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from data import get_eval_set
from net.lformer5prior3SG import net


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_checkpoint(model, ckpt_path, device):
    checkpoint = torch.load(ckpt_path, map_location=device)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    if isinstance(state_dict, dict) and state_dict:
        first_key = next(iter(state_dict))
        if first_key.startswith("module."):
            state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

    model.load_state_dict(state_dict, strict=True)


def normalize_to_image(tensor):
    tensor = tensor.detach().float().cpu()
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    min_value = tensor.min()
    max_value = tensor.max()
    if (max_value - min_value).abs() < 1e-8:
        tensor = torch.zeros_like(tensor)
    else:
        tensor = (tensor - min_value) / (max_value - min_value)
    return transforms.ToPILImage()(tensor)


def save_single_channel_minmax(tensor, name, output_dir):
    stem, ext = splitext(name)
    ext = ext if ext.lower() in [".jpg", ".jpeg", ".png", ".bmp"] else ".jpg"
    ensure_dir(output_dir)
    image = normalize_to_image(tensor)
    save_path = join(output_dir, stem + ext)
    if ext.lower() in [".jpg", ".jpeg"]:
        image.save(save_path, quality=95)
    else:
        image.save(save_path)


def tensor_stats(prefix, tensor):
    tensor = tensor.detach().float()
    return {
        f"{prefix}_min": f"{tensor.min().item():.8f}",
        f"{prefix}_max": f"{tensor.max().item():.8f}",
        f"{prefix}_mean": f"{tensor.mean().item():.8f}",
    }


def hv_color_sensitive(transform, illum):
    eps = 1e-8
    k = torch.clamp(transform.density_k, min=0.0).view(1, 1, 1, 1)
    return ((illum * 0.5 * math.pi).sin() + eps).pow(k)


def build_output_dirs(root):
    dirs = {
        "xL_H": join(root, "start_hv_x_L_minmax", "H"),
        "xL_V": join(root, "start_hv_x_L_minmax", "V"),
        "xL_color_sensitive": join(root, "start_hv_x_L_minmax", "color_sensitive"),
        "input_H": join(root, "input_hv_model_k_minmax", "H"),
        "input_V": join(root, "input_hv_model_k_minmax", "V"),
        "input_color_sensitive": join(root, "input_hv_model_k_minmax", "color_sensitive"),
    }
    for path in dirs.values():
        ensure_dir(path)
    return dirs


def parse_args():
    parser = argparse.ArgumentParser(
        description="Save the start H/V before HVI U-Net with eval2-style min-max visualization."
    )
    parser.add_argument("--data_test", required=True, help="low-light image folder")
    parser.add_argument("--model", required=True, help="checkpoint path")
    parser.add_argument("--output_folder", required=True, help="folder to save H/V outputs")
    parser.add_argument("--testBatchSize", type=int, default=1)
    parser.add_argument("--threads", type=int, default=0)
    return parser.parse_args()


def main():
    opt = parse_args()
    if opt.testBatchSize != 1:
        raise ValueError("testBatchSize must be 1 because filenames are saved one by one.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this model.")
    if not os.path.isdir(opt.data_test):
        raise FileNotFoundError(f"data_test not found: {opt.data_test}")
    if not os.path.isfile(opt.model):
        raise FileNotFoundError(f"model not found: {opt.model}")

    cudnn.benchmark = True
    device = torch.device("cuda")

    test_set = get_eval_set(opt.data_test)
    loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=opt.threads)

    model = net().to(device)
    load_checkpoint(model, opt.model, device)
    model.eval()

    output_dirs = build_output_dirs(opt.output_folder)
    density_k_raw = model.hvi.density_k.detach().float().cpu().view(-1)[0].item()
    density_k_used = torch.clamp(model.hvi.density_k.detach(), min=0.0).float().cpu().view(-1)[0].item()
    ensure_dir(opt.output_folder)
    with open(join(opt.output_folder, "start_hv_hyperparams.txt"), "w", encoding="utf-8") as f:
        f.write(f"density_k_raw: {density_k_raw:.8f}\n")
        f.write(f"density_k_used_after_clamp: {density_k_used:.8f}\n")
        f.write("start_hv_x_L: x=N_net(input), L=L_net(x), HV=HVITWithIllum(x,L), before HVI U-Net\n")
        f.write("input_hv_model_k: HVIT(input) recomputed with this model's density_k and maxRGB as illum\n")
        f.write("color_sensitive: ((illum * 0.5 * pi).sin() + eps).pow(k)\n")
        f.write("all H/V and color_sensitive maps use eval2.py per-image min-max visualization\n")

    rows = []
    with torch.inference_mode():
        for input_img, name in tqdm(loader):
            name = name[0]
            input_img = input_img.to(device, non_blocking=True)

            x = model.N_net(input_img)
            L = torch.clamp(model.L_net(x), 1e-4, 1.0)

            hue_x, sat_x = model.hvi.rgb_to_hs(x)
            hvi_xL = model.hvi.illumination_to_hv(hue_x, sat_x, L)
            hv_xL = torch.clamp(hvi_xL[:, :2], -1.0, 1.0)
            color_sensitive_xL = hv_color_sensitive(model.hvi, L)

            illum_input = torch.clamp(input_img.max(dim=1, keepdim=True).values, 1e-4, 1.0)
            hue_input, sat_input = model.hvi.rgb_to_hs(input_img)
            hvi_input = model.hvi.illumination_to_hv(hue_input, sat_input, illum_input)
            hv_input = torch.clamp(hvi_input[:, :2], -1.0, 1.0)
            color_sensitive_input = hv_color_sensitive(model.hvi, illum_input)

            save_single_channel_minmax(hv_xL[:, 0:1], name, output_dirs["xL_H"])
            save_single_channel_minmax(hv_xL[:, 1:2], name, output_dirs["xL_V"])
            save_single_channel_minmax(color_sensitive_xL, name, output_dirs["xL_color_sensitive"])
            save_single_channel_minmax(hv_input[:, 0:1], name, output_dirs["input_H"])
            save_single_channel_minmax(hv_input[:, 1:2], name, output_dirs["input_V"])
            save_single_channel_minmax(color_sensitive_input, name, output_dirs["input_color_sensitive"])

            row = {"name": name}
            row.update(tensor_stats("xL_H", hv_xL[:, 0:1]))
            row.update(tensor_stats("xL_V", hv_xL[:, 1:2]))
            row.update(tensor_stats("xL_color_sensitive", color_sensitive_xL))
            row.update(tensor_stats("input_H", hv_input[:, 0:1]))
            row.update(tensor_stats("input_V", hv_input[:, 1:2]))
            row.update(tensor_stats("input_color_sensitive", color_sensitive_input))
            rows.append(row)

    stats_path = join(opt.output_folder, "start_hv_stats.csv")
    with open(stats_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved start H/V maps to: {opt.output_folder}")
    print(f"density_k_raw={density_k_raw:.8f}, density_k_used_after_clamp={density_k_used:.8f}")


if __name__ == "__main__":
    main()
