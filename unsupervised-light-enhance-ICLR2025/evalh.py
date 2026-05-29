import argparse
import os

import torch
from PIL import Image
from torch.utils.data import DataLoader

from data import get_eval_set
from net.lformer2_1h import net


parser = argparse.ArgumentParser(description="PairLIE HVI eval")
parser.add_argument("--testBatchSize", type=int, default=1, help="testing batch size")
parser.add_argument("--gpu_mode", type=bool, default=True)
parser.add_argument("--threads", type=int, default=0, help="number of threads for data loader to use")
parser.add_argument("--rgb_range", type=int, default=1, help="maximum value of RGB")
parser.add_argument("--data_test", type=str, default="../dataset/LIE/MEF")
parser.add_argument("--model", default="weights/PairLIE.pth", help="pretrained model")
parser.add_argument("--output_folder", type=str, default="results/MEF_h/")
opt = parser.parse_args()

if opt.testBatchSize != 1:
    print("===> testBatchSize must be 1 for image saving, force set to 1.")
    opt.testBatchSize = 1


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_checkpoint(model, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict)


def ensure_dirs(root):
    names = [
        "L",
        "R",
        "I",
        "D",
        "X",
        "el",
        "HVraw_H",
        "HVraw_V",
        "HV_H",
        "HV_V",
        "HVdelta_H",
        "HVdelta_V",
        "sat_weight_mask",
    ]
    for name in names:
        os.makedirs(os.path.join(root, name), exist_ok=True)
    return {name: os.path.join(root, name) for name in names}


def tensor_to_pil(x, mode="clamp"):
    x = x.detach().cpu()
    if x.dim() == 4:
        x = x[0]
    if mode == "signed":
        x = (x + 1.0) * 0.5
    x = torch.clamp(x.float(), 0.0, 1.0)
    if x.shape[0] == 1:
        arr = (x[0].numpy() * 255.0).round().clip(0, 255).astype("uint8")
        return Image.fromarray(arr)
    arr = (x.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype("uint8")
    return Image.fromarray(arr)


def save_tensor(x, path, mode="clamp"):
    tensor_to_pil(x, mode=mode).save(path)


def main():
    if opt.gpu_mode and not torch.cuda.is_available():
        raise RuntimeError("No GPU found, please run without --gpu_mode or check CUDA.")

    device = "cuda" if torch.cuda.is_available() and opt.gpu_mode else "cpu"

    print("===> Loading datasets")
    test_set = get_eval_set(opt.data_test)
    testing_data_loader = DataLoader(
        dataset=test_set,
        num_workers=opt.threads,
        batch_size=opt.testBatchSize,
        shuffle=False,
    )

    print("===> Building model")
    model = net().to(device)
    load_checkpoint(model, opt.model)
    model.eval()
    print("===> Trainable params:", count_parameters(model))
    print("===> Loaded model:", opt.model)

    output_dirs = ensure_dirs(opt.output_folder)
    print("===> Saved results to:", opt.output_folder)

    with torch.inference_mode():
        for batch in testing_data_loader:
            input_img, name = batch[0].to(device), batch[1]
            name = name[0]
            print(name)

            L, el, R, X, I, HVraw, HV, sat_weight_mask = model(input_img)
            D = input_img - X
            HVdelta = HV - HVraw

            save_tensor(L, os.path.join(output_dirs["L"], name))
            save_tensor(el, os.path.join(output_dirs["el"], name))
            save_tensor(R, os.path.join(output_dirs["R"], name))
            save_tensor(I, os.path.join(output_dirs["I"], name))
            save_tensor(D, os.path.join(output_dirs["D"], name))
            save_tensor(X, os.path.join(output_dirs["X"], name))

            save_tensor(HVraw[:, 0:1], os.path.join(output_dirs["HVraw_H"], name), mode="signed")
            save_tensor(HVraw[:, 1:2], os.path.join(output_dirs["HVraw_V"], name), mode="signed")
            save_tensor(HV[:, 0:1], os.path.join(output_dirs["HV_H"], name), mode="signed")
            save_tensor(HV[:, 1:2], os.path.join(output_dirs["HV_V"], name), mode="signed")
            save_tensor(HVdelta[:, 0:1], os.path.join(output_dirs["HVdelta_H"], name), mode="signed")
            save_tensor(HVdelta[:, 1:2], os.path.join(output_dirs["HVdelta_V"], name), mode="signed")
            save_tensor(sat_weight_mask, os.path.join(output_dirs["sat_weight_mask"], name))


if __name__ == "__main__":
    main()
