import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from dct_util import dct_2d, idct_2d  # noqa: E402


def high_pass_device_safe(dct: torch.Tensor, threshold: int) -> torch.Tensor:
    h, w = dct.shape[-2], dct.shape[-1]
    threshold = int(max(0, min(int(threshold), h + w - 2)))

    vertical = torch.arange(0, h, device=dct.device)[..., None].repeat(1, w)
    horizontal = torch.arange(0, w, device=dct.device)[None, ...].repeat(h, 1)
    mask = vertical + horizontal
    while mask.ndim != dct.ndim:
        mask = mask.unsqueeze(0)

    return torch.where(mask < threshold, torch.zeros_like(dct), dct)


def load_rgb_tensor(image_path: Path, device: torch.device) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB")
    tensor = torch.from_numpy(np.array(image)).float() / 255.0
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device)


def normalize_for_view(x: torch.Tensor) -> torch.Tensor:
    x = x.detach().float()
    min_v = x.amin(dim=(-3, -2, -1), keepdim=True)
    max_v = x.amax(dim=(-3, -2, -1), keepdim=True)
    return (x - min_v) / (max_v - min_v + 1e-8)


def save_rgb_tensor(x: torch.Tensor, save_path: Path) -> None:
    x = x.squeeze(0).detach().cpu().clamp(0.0, 1.0)
    x = (x.permute(1, 2, 0).numpy() * 255.0).round().astype("uint8")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(x).save(save_path)


def save_gray_tensor(x: torch.Tensor, save_path: Path) -> None:
    x = x.mean(dim=1, keepdim=True)
    x = normalize_for_view(x).squeeze(0).squeeze(0).detach().cpu()
    x = (x.numpy() * 255.0).round().astype("uint8")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(x, mode="L").save(save_path)


def extract_highfreq_components(img: torch.Tensor, start_k: int, end_k: int):
    _, _, h, w = img.shape
    depth = max(1, min(h, w) // 10)
    f0 = dct_2d(img, norm="ortho")

    outputs = {}
    for k in range(start_k, end_k + 1):
        threshold = k * depth
        high_freq = idct_2d(high_pass_device_safe(f0, threshold), norm="ortho")
        outputs[k] = (threshold, high_freq)

    return depth, outputs


def main():
    parser = argparse.ArgumentParser(
        description="Sweep high-pass DCT thresholds high_pass(f0, k*depth) and save high-frequency components."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="/data_share/zhh/ULEN/data/test/low/0801.jpg",
        help="Input image path.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/data_share/zhh/ULEN/frequency_highpass/0801",
        help="Directory to save high-frequency visualizations.",
    )
    parser.add_argument("--start_k", type=int, default=4)
    parser.add_argument("--end_k", type=int, default=9)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    if args.device == "auto" and not torch.cuda.is_available():
        device = torch.device("cpu")

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    img = load_rgb_tensor(input_path, device)
    depth, outputs = extract_highfreq_components(img, args.start_k, args.end_k)

    save_rgb_tensor(img, output_dir / "input.png")
    lines = [
        f"input: {input_path}",
        f"shape: {tuple(img.shape)}",
        f"depth: {depth}",
        f"k_range: {args.start_k}-{args.end_k}",
    ]

    for k, (threshold, high_freq) in outputs.items():
        signed_view = normalize_for_view(high_freq)
        abs_view = normalize_for_view(high_freq.abs())

        save_rgb_tensor(signed_view, output_dir / f"highpass_k{k}_signed_minmax.png")
        save_rgb_tensor(abs_view, output_dir / f"highpass_k{k}_abs_minmax.png")
        save_gray_tensor(high_freq.abs(), output_dir / f"highpass_k{k}_abs_gray.png")

        torch.save(high_freq.detach().cpu(), output_dir / f"highpass_k{k}.pt")
        lines.append(
            "k={}: threshold={}, min={:.8f}, max={:.8f}, abs_mean={:.8f}".format(
                k,
                threshold,
                float(high_freq.min()),
                float(high_freq.max()),
                float(high_freq.abs().mean()),
            )
        )

    (output_dir / "stats.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved high-frequency sweep to:", output_dir)
    for line in lines:
        print(line)


if __name__ == "__main__":
    main()
