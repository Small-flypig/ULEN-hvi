# import os
# os.environ['CUDA_VISIBLE_DEVICES'] = "0"
# import torch
# import glob
# import cv2
# import lpips
# import numpy as np
# from PIL import Image

# def ssim(prediction, target):
#     C1 = (0.01 * 255)**2
#     C2 = (0.03 * 255)**2
#     img1 = prediction.astype(np.float64)
#     img2 = target.astype(np.float64)
#     kernel = cv2.getGaussianKernel(11, 1.5)
#     window = np.outer(kernel, kernel.transpose())
#     mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5] 
#     mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
#     mu1_sq = mu1**2
#     mu2_sq = mu2**2
#     mu1_mu2 = mu1 * mu2
#     sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
#     sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
#     sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
#     ssim_map = ((2 * mu1_mu2 + C1) *
#                 (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
#                                        (sigma1_sq + sigma2_sq + C2))
#     return ssim_map.mean()

# def calculate_ssim(target, ref):
#     '''
#     calculate SSIM
#     the same outputs as MATLAB's
#     img1, img2: [0, 255]
#     '''
#     img1 = np.array(target, dtype=np.float64)
#     img2 = np.array(ref, dtype=np.float64)
#     if not img1.shape == img2.shape:
#         raise ValueError('Input images must have the same dimensions.')
#     if img1.ndim == 2:
#         return ssim(img1, img2)
#     elif img1.ndim == 3:
#         if img1.shape[2] == 3:
#             ssims = []
#             for i in range(3):
#                 ssims.append(ssim(img1[:, :, i], img2[:, :, i]))
#             return np.array(ssims).mean()
#         elif img1.shape[2] == 1:
#             return ssim(np.squeeze(img1), np.squeeze(img2))
#     else:
#         raise ValueError('Wrong input image dimensions.')

# def calculate_psnr(target, ref):
#     img1 = np.array(target, dtype=np.float32)
#     img2 = np.array(ref, dtype=np.float32)
#     diff = img1 - img2
#     psnr = 10.0 * np.log10(255.0 * 255.0 / np.mean(np.square(diff)))
#     return psnr

# def metrics(im_dir, label_dir):
#     avg_psnr = 0
#     avg_ssim = 0
#     avg_lpips = 0
#     n = 0
#     loss_fn = lpips.LPIPS(net='alex')
#     loss_fn.cuda()

#     for item in sorted(glob.glob(im_dir)):
#         n += 1
#         im1 = Image.open(item).convert('RGB') 

#         name = item.split('/')[-1]
#         #name = name.split('_')[0] + '.png'
#         #name = name.split('_')[0] + '.JPG'              # for SICE

#         im2 = Image.open(label_dir + name).convert('RGB')
#         (h, w) = im2.size
#         im1 = im1.resize((h, w))  
#         im1 = np.array(im1)
#         im2 = np.array(im2)
#         #print(im1.shape)
#         score_psnr = calculate_psnr(im1, im2)
#         score_ssim = calculate_ssim(im1, im2)

#         ex_p0 = lpips.im2tensor(cv2.resize(lpips.load_image(item), (h, w)))
#         ex_ref = lpips.im2tensor(lpips.load_image(label_dir + name))
#         ex_p0 = ex_p0.cuda()
#         ex_ref = ex_ref.cuda()
#         #print(ex_p0.shape)
#         score_lpips = loss_fn.forward(ex_ref, ex_p0)
#         print(name)
#         print(score_psnr,score_ssim,score_lpips)
    
#         avg_psnr += score_psnr
#         avg_ssim += score_ssim
#         avg_lpips += score_lpips

#     avg_psnr = avg_psnr / n
#     avg_ssim = avg_ssim / n
#     avg_lpips = avg_lpips / n
#     return avg_psnr, avg_ssim, avg_lpips


# if __name__ == '__main__':

#     """ im_dir = '/data2/lhq/results/sice/sci_difficult/*.png'
#     label_dir = '/data2/lhq/dataset/pair_lie_dataset/PairLIE-testing-dataset/SICE-test/label/' """
#     im_dir = '/data_share/zhh/ULEN/result/unet/I/*.jpg'
#     label_dir = '/data2/lhq/dataset/LSRW/Eval/Huawei/high/'

#     # im_dir = 'results/SICE/I/*.JPG'
#     # label_dir = '../dataset/LIE/SICE-test/label/'

#     avg_psnr, avg_ssim, avg_lpips = metrics(im_dir, label_dir)
#     print("===> Avg.PSNR: {:.4f} dB ".format(avg_psnr))
#     print("===> Avg.SSIM: {:.4f} ".format(avg_ssim))
#     print("===> Avg.LPIPS: {:.4f} ".format(avg_lpips.item()))

import os
#os.environ['CUDA_VISIBLE_DEVICES'] = "6"
import torch
import glob
import cv2
import lpips
import numpy as np
from PIL import Image
from torchvision import transforms
import pyiqa

def ssim(prediction, target):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2
    img1 = prediction.astype(np.float64)
    img2 = target.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5] 
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) *
                (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                       (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

def calculate_ssim(target, ref):
    '''
    calculate SSIM
    the same outputs as MATLAB's
    img1, img2: [0, 255]
    '''
    img1 = np.array(target, dtype=np.float64)
    img2 = np.array(ref, dtype=np.float64)
    if not img1.shape == img2.shape:
        raise ValueError('Input images must have the same dimensions.')
    if img1.ndim == 2:
        return ssim(img1, img2)
    elif img1.ndim == 3:
        if img1.shape[2] == 3:
            ssims = []
            for i in range(3):
                ssims.append(ssim(img1[:, :, i], img2[:, :, i]))
            return np.array(ssims).mean()
        elif img1.shape[2] == 1:
            return ssim(np.squeeze(img1), np.squeeze(img2))
    else:
        raise ValueError('Wrong input image dimensions.')

def calculate_psnr(target, ref):
    img1 = np.array(target, dtype=np.float32)
    img2 = np.array(ref, dtype=np.float32)
    diff = img1 - img2
    psnr = 10.0 * np.log10(255.0 * 255.0 / np.mean(np.square(diff)))
    return psnr

# 计算 BRISQUE、NIQE 和 CLIP-IQA 的函数
# 计算 BRISQUE、NIQE 和 CLIP-IQA 的函数
def calculate_noref_metrics(im_dir, device):
    # 使用 glob 来匹配 *.jpg 文件
    image_paths = glob.glob(os.path.join(im_dir, '*.jpg'))  # 这里使用 glob 来匹配 *.jpg 文件
    
    # 初始化 pyiqa 度量模型
    brisque_metric = pyiqa.create_metric('brisque', device=device)
    niqe_metric = pyiqa.create_metric('niqe', device=device)
    clipiqa_metric = pyiqa.create_metric('clipiqa', device=device)

    # 图像转换为 tensor
    transform = transforms.ToTensor()

    brisque_total = 0
    niqe_total = 0
    clipiqa_total = 0
    count = 0

    # 遍历所有图片并计算度量
    for image_path in image_paths:
        # 使用 PIL 打开图像
        im = Image.open(image_path)
        
        # 将图像转换为 tensor
        im_tensor = transform(im).unsqueeze(0).to(device)

        # 计算度量分数
        brisque_score = brisque_metric(im_tensor).item()
        niqe_score = niqe_metric(im_tensor).item()
        clipiqa_score = clipiqa_metric(im_tensor).item()

        brisque_total += brisque_score
        niqe_total += niqe_score
        clipiqa_total += clipiqa_score
        count += 1

    # 计算平均分
    avg_brisque = brisque_total / count if count > 0 else 0
    avg_niqe = niqe_total / count if count > 0 else 0
    avg_clip_iqa = clipiqa_total / count if count > 0 else 0

    return avg_brisque, avg_niqe, avg_clip_iqa

def metrics(im_dir, label_dir):
    avg_psnr = 0
    avg_ssim = 0
    avg_lpips = 0
    n = 0
    loss_fn = lpips.LPIPS(net='alex')
    loss_fn.cuda()

    for item in sorted(glob.glob(im_dir)):
        n += 1
        im1 = Image.open(item).convert('RGB') 

        name = item.split('/')[-1]
        #name = name.split('_')[0] + '.png'
        #name = name.split('_')[0] + '.JPG'              # for SICE

        #im2 = Image.open(label_dir + name).convert('RGB')#这里由于数据集命名方式不一样，所以要修改
        reference_image_name = name.replace("low", "normal")  # 将 "low" 替换为 "normal"
        reference_image_name = name.replace("U3Drgbnoisy", "low_stest")  # 将 "low" 替换为 "normal"
        im2 = Image.open(label_dir + reference_image_name).convert('RGB')

        (h, w) = im2.size
        im1 = im1.resize((h, w))  
        im1 = np.array(im1)
        im2 = np.array(im2)
        #print(im1.shape)
        score_psnr = calculate_psnr(im1, im2)
        score_ssim = calculate_ssim(im1, im2)

        ex_p0 = lpips.im2tensor(cv2.resize(lpips.load_image(item), (h, w)))
        #ex_ref = lpips.im2tensor(lpips.load_image(label_dir + name))
        ex_ref = lpips.im2tensor(lpips.load_image(label_dir + reference_image_name))
        ex_p0 = ex_p0.cuda()
        ex_ref = ex_ref.cuda()
        #print(ex_p0.shape)
        score_lpips = loss_fn.forward(ex_ref, ex_p0)
        print(name)
        print(score_psnr,score_ssim,score_lpips)
    
        avg_psnr += score_psnr
        avg_ssim += score_ssim
        avg_lpips += score_lpips

    avg_psnr = avg_psnr / n
    avg_ssim = avg_ssim / n
    avg_lpips = avg_lpips / n
    return avg_psnr, avg_ssim, avg_lpips


if __name__ == '__main__':

    """ im_dir = '/data2/lhq/results/sice/sci_difficult/*.png'
    label_dir = '/data2/lhq/dataset/pair_lie_dataset/PairLIE-testing-dataset/SICE-test/label/' """
    im_dir = '/data_share/zhh/ULEN/myresult/gate/I/*.jpg'
    label_dir = '/data_share/zhh/ULEN/data/test/high/'

    # im_dir = 'results/SICE/I/*.JPG'
    # label_dir = '../dataset/LIE/SICE-test/label/'
    


    avg_psnr, avg_ssim, avg_lpips = metrics(im_dir, label_dir)
    print("===> Avg.PSNR: {:.4f} dB ".format(avg_psnr))
    print("===> Avg.SSIM: {:.4f} ".format(avg_ssim))
    print("===> Avg.LPIPS: {:.4f} ".format(avg_lpips.item()))



    # im_dir = '/data_nvme/zhh/data/UAVDark135/DCE++2/'
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # # 2. 计算 BRISQUE、NIQE 和 CLIP-IQA（无参考指标）
    # avg_brisque, avg_niqe, avg_clip_iqa = calculate_noref_metrics(im_dir,device)
    # print("===> Avg.BRISQUE: {:.4f} ".format(avg_brisque))
    # print("===> Avg.NIQE: {:.4f} ".format(avg_niqe))
    # print("===> Avg.CLIP-IQA: {:.4f} ".format(avg_clip_iqa))
