import argparse
import csv
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

from data import get_eval_set
from net.lformer5prior3SGEMsatn import net


parser = argparse.ArgumentParser(description="HVI evaluation for net.lformer5prior3SGEMsatn")
parser.add_argument("--testBatchSize", type=int, default=1, help="testing batch size")
parser.add_argument("--threads", type=int, default=0, help="number of threads for data loader")
parser.add_argument("--data_test", type=str, required=True, help="low-light image folder")
parser.add_argument("--label_dir", type=str, default="", help="reference image folder for PSNR/SSIM")
parser.add_argument("--model", type=str, required=True, help="checkpoint path")
parser.add_argument("--output_folder", type=str, default="results_hvi_satn", help="save folder")
parser.add_argument(
    "--name_replace_from",
    type=str,
    default="",
    help="replace this substring in input filename when searching label",
)
parser.add_argument(
    "--name_replace_to",
    type=str,
    default="",
    help="replacement substring for label filename",
)
parser.add_argument(
    "--save_intermediates",
    action="store_true",
    help="also save extra intermediates such as X and low_recon",
)
parser.add_argument(
    "--save_input",
    action="store_true",
    help="save the input low-light image to output folder",
)
opt = parser.parse_args()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_checkpoint(model: torch.nn.Module, ckpt_path: str, device: torch.device) -> None:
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


def tensor_to_pil(img: torch.Tensor) -> Image.Image:
    img = img.detach().clamp(0.0, 1.0).cpu()
    if img.dim() == 4:
        img = img.squeeze(0)
    return transforms.ToPILImage()(img)


def hv_to_vis(hv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    h_map = ((hv[:, 0:1, :, :] + 1.0) * 0.5).clamp(0.0, 1.0)
    v_map = ((hv[:, 1:2, :, :] + 1.0) * 0.5).clamp(0.0, 1.0)
    return h_map, v_map


def save_tensor_image(img: torch.Tensor, save_path: str) -> None:
    tensor_to_pil(img).save(save_path)


def tensor_stats_str(name: str, tensor: torch.Tensor) -> str:
    tensor = tensor.detach()
    min_v = tensor.min().item()
    max_v = tensor.max().item()
    mean_v = tensor.mean().item()
    return f"{name}[min={min_v:.4f}, max={max_v:.4f}, mean={mean_v:.4f}]"


def create_gaussian_window(
    window_size: int = 11,
    sigma: float = 1.5,
    channel: int = 3,
    device: torch.device = torch.device("cuda"),
) -> torch.Tensor:
    coords = torch.arange(window_size, device=device).float() - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_1d = g.unsqueeze(1)
    window_2d = window_1d @ window_1d.t()
    window = window_2d.expand(channel, 1, window_size, window_size).contiguous()
    return window


def calculate_psnr_torch(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = torch.mean((pred - target) ** 2)
    if mse.item() == 0:
        return torch.tensor(float("inf"), device=pred.device)
    return 10 * torch.log10(1.0 / mse)


def calculate_ssim_torch(
    img1: torch.Tensor,
    img2: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    _, channel, _, _ = img1.size()
    window = create_gaussian_window(window_size, sigma, channel, img1.device)

    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return ssim_map.mean()


def resolve_reference_path(name: str, label_dir: str) -> Optional[Tuple[str, str]]:
    if not label_dir:
        return None

    ref_name = name
    if opt.name_replace_from:
        ref_name = ref_name.replace(opt.name_replace_from, opt.name_replace_to)

    ref_path = os.path.join(label_dir, ref_name)
    if os.path.isfile(ref_path):
        return ref_name, ref_path

    direct_path = os.path.join(label_dir, name)
    if os.path.isfile(direct_path):
        return name, direct_path

    return None


def save_core_intermediates(outputs: Dict[str, torch.Tensor], name: str, output_dirs: Dict[str, str]) -> None:
    save_tensor_image(outputs["L"], os.path.join(output_dirs["L"], name))
    save_tensor_image(outputs["Len"], os.path.join(output_dirs["Len"], name))
    save_tensor_image(outputs["gt1"], os.path.join(output_dirs["gt1"], name))
    save_tensor_image(outputs["gt1_raw"], os.path.join(output_dirs["gt1_raw"], name))
    save_tensor_image(outputs["noise"], os.path.join(output_dirs["noise"], name))
    hv_low_h, hv_low_v = hv_to_vis(outputs["HVlow"])
    hv_enh_h, hv_enh_v = hv_to_vis(outputs["HV"])

    save_tensor_image(hv_low_h, os.path.join(output_dirs["HVlow_H"], name))
    save_tensor_image(hv_low_v, os.path.join(output_dirs["HVlow_V"], name))
    save_tensor_image(hv_enh_h, os.path.join(output_dirs["HV_H"], name))
    save_tensor_image(hv_enh_v, os.path.join(output_dirs["HV_V"], name))

    gt1_h_h, gt1_h_v = hv_to_vis(outputs["gt1_hv"])
    save_tensor_image(gt1_h_h, os.path.join(output_dirs["gt1_hv_H"], name))
    save_tensor_image(gt1_h_v, os.path.join(output_dirs["gt1_hv_V"], name))


def save_extra_intermediates(outputs: Dict[str, torch.Tensor], name: str, output_dirs: Dict[str, str]) -> None:
    save_tensor_image(outputs["X"], os.path.join(output_dirs["X"], name))
    save_tensor_image(outputs["low_recon"], os.path.join(output_dirs["low_recon"], name))


def build_output_dirs(root: str, save_intermediates_flag: bool, save_input_flag: bool) -> Dict[str, str]:
    dirs = {
        "I": os.path.join(root, "I"),
        "L": os.path.join(root, "L"),
        "Len": os.path.join(root, "Len"),
        "gt1": os.path.join(root, "gt1"),
        "gt1_raw": os.path.join(root, "gt1_raw"),
        "noise": os.path.join(root, "noise"),
        "HVlow_H": os.path.join(root, "HVlow_H"),
        "HVlow_V": os.path.join(root, "HVlow_V"),
        "HV_H": os.path.join(root, "HV_H"),
        "HV_V": os.path.join(root, "HV_V"),
        "gt1_hv_H": os.path.join(root, "gt1_hv_H"),
        "gt1_hv_V": os.path.join(root, "gt1_hv_V"),
    }
    ensure_dir(root)
    for path in dirs.values():
        ensure_dir(path)

    if save_input_flag:
        dirs["input"] = os.path.join(root, "input")
        ensure_dir(dirs["input"])

    if save_intermediates_flag:
        extra_keys = [
            "X",
            "low_recon",
        ]
        for key in extra_keys:
            dirs[key] = os.path.join(root, key)
            ensure_dir(dirs[key])

    return dirs


def main() -> None:
    if opt.testBatchSize != 1:
        print("===> testBatchSize must be 1 for this script, force set to 1.")
        opt.testBatchSize = 1

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this model.")

    if not os.path.isdir(opt.data_test):
        raise FileNotFoundError(f"data_test not found: {opt.data_test}")
    if not os.path.isfile(opt.model):
        raise FileNotFoundError(f"model not found: {opt.model}")
    if opt.label_dir and not os.path.isdir(opt.label_dir):
        raise FileNotFoundError(f"label_dir not found: {opt.label_dir}")

    cudnn.benchmark = True
    device = torch.device("cuda")
    to_tensor = transforms.ToTensor()

    print("===> Loading dataset")
    test_set = get_eval_set(opt.data_test)
    testing_data_loader = DataLoader(
        dataset=test_set,
        num_workers=opt.threads,
        batch_size=opt.testBatchSize,
        shuffle=False,
    )

    print("===> Building net.lformer5prior3SGEMsatn model")
    model = net().to(device)
    load_checkpoint(model, opt.model, device)
    model.eval()
    print(f"===> Trainable params: {count_parameters(model)}")
    print(f"===> Loaded model: {opt.model}")

    output_dirs = build_output_dirs(opt.output_folder, opt.save_intermediates, opt.save_input)
    print(
        "===> Core maps will be saved to: "
        f"{output_dirs['I']}, {output_dirs['L']}, {output_dirs['Len']}, {output_dirs['gt1']}, {output_dirs['gt1_raw']}, {output_dirs['noise']}, "
        f"{output_dirs['HVlow_H']}, {output_dirs['HVlow_V']}, {output_dirs['HV_H']}, {output_dirs['HV_V']}, "
        f"{output_dirs['gt1_hv_H']}, {output_dirs['gt1_hv_V']}"
    )
    if opt.save_intermediates:
        print("===> Extra maps enabled: X, low_recon")

    metrics_rows: List[Dict[str, str]] = []
    psnr_values: List[float] = []
    ssim_values: List[float] = []
    missing_refs: List[str] = []

    print("===> Running evaluation")
    with torch.inference_mode():
        for batch_idx, batch in enumerate(testing_data_loader, 1):
            input_img, name = batch[0], batch[1][0]
            input_img = input_img.to(device, non_blocking=True)

            outputs_tuple = model(input_img)
            if len(outputs_tuple) != 11:
                raise RuntimeError(f"Expected 11 outputs from net.lformer5prior3SGEMsatn, got {len(outputs_tuple)}.")

            L, Len, HVlow, HV, X, low_recon, gt1, gt1_hv, I, gt1_raw, _ = outputs_tuple
            I = torch.clamp(I, 0.0, 1.0)
            L = torch.clamp(L, 0.0, 1.0)
            Len = torch.clamp(Len, 0.0, 1.0)
            X = torch.clamp(X, 0.0, 1.0)
            low_recon = torch.clamp(low_recon, 0.0, 1.0)
            gt1 = torch.clamp(gt1, 0.0, 1.0)
            gt1_raw = torch.clamp(gt1_raw, 0.0, 1.0)
            HVlow = torch.clamp(HVlow, -1.0, 1.0)
            HV = torch.clamp(HV, -1.0, 1.0)
            gt1_hv = torch.clamp(gt1_hv, -1.0, 1.0)
            noise = torch.clamp(input_img - X, 0.0, 1.0)

            save_tensor_image(I, os.path.join(output_dirs["I"], name))
            outputs = {
                "L": L,
                "Len": Len,
                "X": X,
                "low_recon": low_recon,
                "gt1": gt1,
                "gt1_raw": gt1_raw,
                "noise": noise,
                "HVlow": HVlow,
                "HV": HV,
                "gt1_hv": gt1_hv,
            }
            save_core_intermediates(outputs, name, output_dirs)
            if opt.save_input:
                save_tensor_image(input_img, os.path.join(output_dirs["input"], name))

            if opt.save_intermediates:
                save_extra_intermediates(outputs, name, output_dirs)

            metric_msg = ""
            ref_info = resolve_reference_path(name, opt.label_dir)
            if ref_info is not None:
                ref_name, ref_path = ref_info
                with Image.open(ref_path) as ref_img:
                    ref_img = to_tensor(ref_img.convert("RGB")).unsqueeze(0).to(device, non_blocking=True)

                if I.shape[-2:] != ref_img.shape[-2:]:
                    I_metric = F.interpolate(I, size=ref_img.shape[-2:], mode="bilinear", align_corners=False)
                else:
                    I_metric = I

                score_psnr = calculate_psnr_torch(I_metric, ref_img).item()
                score_ssim = calculate_ssim_torch(I_metric, ref_img).item()

                psnr_values.append(score_psnr)
                ssim_values.append(score_ssim)
                metrics_rows.append(
                    {
                        "name": name,
                        "reference_name": ref_name,
                        "psnr": f"{score_psnr:.6f}",
                        "ssim": f"{score_ssim:.6f}",
                    }
                )
                metric_msg = f" | PSNR {score_psnr:.4f} dB | SSIM {score_ssim:.4f}"
            elif opt.label_dir:
                missing_refs.append(name)
                metric_msg = " | reference missing, metrics skipped"

            print(f"[{batch_idx}/{len(testing_data_loader)}] {name}{metric_msg}")
            print(
                "    "
                + " | ".join(
                    [
                        tensor_stats_str("L", L),
                        tensor_stats_str("Len", Len),
                        tensor_stats_str("gt1", gt1),
                        tensor_stats_str("gt1_raw", gt1_raw),
                        tensor_stats_str("noise", noise),
                        tensor_stats_str("HVlow_H", HVlow[:, 0:1, :, :]),
                        tensor_stats_str("HVlow_V", HVlow[:, 1:2, :, :]),
                        tensor_stats_str("HV_H", HV[:, 0:1, :, :]),
                        tensor_stats_str("HV_V", HV[:, 1:2, :, :]),
                    ]
                )
            )

    if metrics_rows:
        csv_path = os.path.join(opt.output_folder, "metrics.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["name", "reference_name", "psnr", "ssim"])
            writer.writeheader()
            writer.writerows(metrics_rows)

        summary_path = os.path.join(opt.output_folder, "metrics_summary.txt")
        avg_psnr = sum(psnr_values) / len(psnr_values)
        avg_ssim = sum(ssim_values) / len(ssim_values)
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(f"num_images: {len(metrics_rows)}\n")
            f.write(f"avg_psnr: {avg_psnr:.6f}\n")
            f.write(f"avg_ssim: {avg_ssim:.6f}\n")

        print(f"===> Avg.PSNR: {avg_psnr:.4f} dB")
        print(f"===> Avg.SSIM: {avg_ssim:.4f}")
        print(f"===> Saved metrics: {csv_path}")

    if missing_refs:
        print(f"===> Missing references for {len(missing_refs)} images; metrics skipped for those samples.")

    print(f"===> Saved results to: {opt.output_folder}")


if __name__ == "__main__":
    main()
