# import os
# #os.environ['CUDA_VISIBLE_DEVICES'] = '5'
# import torch
# import torch.nn.functional as F
# from torchvision.transforms import Resize
# from torchvision import transforms
# import argparse
# import random
# import shutil
# #import clip
# import torch.optim as optim
# import torch.backends.cudnn as cudnn
# import torch.optim.lr_scheduler as lrs
# from torch.utils.data import DataLoader
# from net.lformer5prior3n2n import net
# from data import get_training_set, get_eval_set
# from utils import *
# from noise_augment import ZeroMeanPoissonGaussianNoise
# from torch.utils.tensorboard import SummaryWriter
# import gc
# import numpy as np
# import re#断续点继续训练
# from PIL import Image
# # # #用来dubug的代码 加到你的程序前面        
# # import debugpy
# # debugpy.listen(5683)
# # print('wait debugger')
# # debugpy.wait_for_client()
# # print("Debugger Attached")
# #python main.py --data_train /data2/lhq/dataset/pair_lie_dataset/PairLIE-training-dataset/ --save_folder weights/prior0.4
# # Training settings
# parser = argparse.ArgumentParser(description='PairLIE')
# parser.add_argument('--batchSize', type=int, default=1, help='training batch size')
# parser.add_argument('--nEpochs', type=int, default=500, help='number of epochs to train for')
# parser.add_argument('--snapshots', type=int, default=1, help='Snapshots')
# parser.add_argument('--start_iter', type=int, default=1, help='Starting Epoch')
# #parser.add_argument('--lr', type=float, default=1e-5, help='Learning Rate. Default=1e-4')
# parser.add_argument('--lr', type=float, default=5e-6, help='Learning Rate. Default=1e-4')
# parser.add_argument('--gpu_mode', type=bool, default=True)
# parser.add_argument('--threads', type=int, default=0, help='number of threads for data loader to use')
# parser.add_argument('--decay', type=int, default='100', help='learning rate decay type')
# parser.add_argument('--gamma', type=float, default=0.5, help='learning rate decay factor for step decay')
# #parser.add_argument('--seed', type=int, default=32, help='random seed to use. Default=32')
# parser.add_argument('--seed', type=int, default=123, help='random seed to use. Default=32')
# #parser.add_argument('--data_train', type=str, default='../dataset/PairLIE-training-dataset/')
# parser.add_argument('--data_train', type=str, default='/data_nvme/zhh/data/lol-v2/LOL-v2/Real_captured/Train/Low/')
# parser.add_argument('--data_val', type=str, default='/data_nvme/zhh/data/lol-v2/LOL-v2/Real_captured/Test/Low/')
# parser.add_argument('--label_dir', type=str, default='/data_nvme/zhh/data/lol-v2/LOL-v2/Real_captured/Test/Normal/')
# parser.add_argument('--rgb_range', type=int, default=1, help='maximum value of RGB')
# parser.add_argument('--light_patch',type=int, default=64, help='Lexp_patch')
# parser.add_argument('--save_folder', default='weights/full_loss/', help='Location to save checkpoint models')
# parser.add_argument('--logroot', default='logs/tiaocan_loss0.1', help='Location to save logs')
# parser.add_argument('--output_folder', default='results/', help='Location to save checkpoint models')
# parser.add_argument('--resume', action='store_true', help='resume training from epoch_{k}_full.pth')
# parser.add_argument('--resume_path', type=str, default='', help='path to .../epoch_{k}_full.pth')
# parser.add_argument('--poisson_min', '--poisson-min', type=float, default=0.006, help='lower bound for poisson noise strength')
# parser.add_argument('--poisson_max', '--poisson-max', type=float, default=0.02, help='upper bound for poisson noise strength')
# parser.add_argument('--gaussian_min', '--gaussian-min', type=float, default=0.003, help='lower bound for gaussian noise strength')
# parser.add_argument('--gaussian_max', '--gaussian-max', type=float, default=0.012, help='upper bound for gaussian noise strength')
# parser.add_argument('--chroma_scale', '--chroma-scale', type=float, default=0.02, help='relative scale of chroma gaussian noise')
# parser.add_argument('--noise_scale', '--noise-scale', type=float, default=0.05, help='global noise scale')

# opt = parser.parse_args()

# if opt.batchSize != 1:
#     print("===> batchSize must be 1 for this script, force set to 1.")
#     opt.batchSize = 1

# def seed_torch(seed=opt.seed):
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)
#     os.environ['PYTHONHASHSEED'] = str(seed)
# seed_torch(123) #我看github推荐写123
# cudnn.benchmark = True

# # 全局步数，用于 TensorBoard 的 loss 曲线
# global_step = 0

# def parse_epoch_from_fullckpt_name(ckpt_path: str) -> int:
#     """
#     从文件名中解析 k：.../epoch_{k}_full.pth
#     返回 k（int）
#     """
#     fname = os.path.basename(ckpt_path)
#     m = re.search(r"epoch_(\d+)_full\.pth$", fname)
#     if m is None:
#         raise ValueError(f"resume_path filename must match 'epoch_{{k}}_full.pth', got: {fname}")
#     return int(m.group(1))


# def resume_from_full_checkpoint(ckpt_path: str, model, optimizer, scheduler, device="cuda"):
#     """
#     恢复 model/optimizer/scheduler
#     起始 epoch 只从文件名解析，不读取 ckpt['epoch'] / ckpt['global_step']
#     """
#     ckpt = torch.load(ckpt_path, map_location=device)

#     model.load_state_dict(ckpt["model"])
#     optimizer.load_state_dict(ckpt["optimizer"])
#     scheduler.load_state_dict(ckpt["scheduler"])

#     # 确保 optimizer state 里的 tensor 都在 GPU 上（你原代码里也有这段）
#     for state in optimizer.state.values():
#         for k, v in state.items():
#             if torch.is_tensor(v):
#                 state[k] = v.to(device)

#     last_epoch = parse_epoch_from_fullckpt_name(ckpt_path)  # 文件名里的 k
#     start_epoch = last_epoch + 1
#     return start_epoch


# def mse_loss(x, y):
#     return torch.nn.MSELoss()(x, y)


# def hvi_consistency_loss(hv1, hv2):
#     return mse_loss(hv1, hv2)


# def hvi_decomposition_restore_loss(L, low_recon, im, X, hv_enh, gt1_hv, I, gt1):
#     max_rgb = torch.max(im, dim=1, keepdim=True)[0]
#     loss_recon = mse_loss(low_recon, X)
#     loss_light = mse_loss(L, max_rgb) + tv_loss(L)
#     loss_hv = mse_loss(hv_enh, gt1_hv)#这个感觉会没有什么效果，会不会
#     loss_rgb = 5*mse_loss(I, gt1)#消融掉这个损失会掉3db
#     return  loss_recon +loss_light + loss_hv + loss_rgb #

# def train():
#     global global_step
#     model.train()
#     loss_print = 0
#     """ CLIP, preprocess = clip.load("RN50", device=device)
#     torch_resize = Resize([224,224])

#     text1 = clip.tokenize(["low light image", "high light image"]).to(device)
#     text2 = clip.tokenize(["noisy", "noiseless"]).to(device) """
#     #text3 = clip.tokenize(["noisy", "noiseless"]).to(device)
#     """ I_clip_pool = ImagePool(50)
#     real_B=np.array([[0., 1.]])
#     real_B=torch.Tensor(real_B).to(device) """


#     l_e = L_exp(opt.light_patch,0.50)
#     l_color = L_color()
#     l_spa = L_spa()
#     l_tv = L_TV()
#     noise_adder = ZeroMeanPoissonGaussianNoise(
#         poisson_min=opt.poisson_min,
#         poisson_max=opt.poisson_max,
#         gaussian_min=opt.gaussian_min,
#         gaussian_max=opt.gaussian_max,
#         chroma_scale=opt.chroma_scale,
#         noise_scale=opt.noise_scale,
#     )
#     #criterionCycle = torch.nn.L1Loss()
#     for iteration, batch in enumerate(training_data_loader, 1):

#         input, file1 = batch[0], batch[1]
#         input = input.cuda()
#         mask1, mask2 = generate_mask_pair(input)#生成分解成两个下采样图片的mask
#         im1 = generate_subimages(input, mask1)
#         im2 = generate_subimages(input, mask2)
        
#         #im2 = gamma_correction(im2)#这里是用gamma调整亮度，试试如果不进行亮度调整效果如何。
#         #print(im1)
#         im1 = im1.cuda()
#         im2 = im2.cuda()
#         #im2 = noise_adder(im2)#这里是在 im2 上加入 0 均值的 Poisson-Gaussian 噪声，生成一个不同噪声分布的子图
#         L1, Len1, HVlow1, HV1, X1, low_recon1, gt11, gt1_hv1, I1 = model(im1)#光照，增强后光照，hv_low, hv_enh，去噪后input,low_recon, gt1, gt1_hv,最后结果
#         L2, Len2, HVlow2, HV2, X2, low_recon2, gt12, gt1_hv2, I2 = model(im2)
#         _, _, _, HV3, X3, _, _, _, _ = model(input)
#         sub_hv1 = torch.clamp(generate_subimages(HV3,mask1), -1, 1)#这两个是整图推理，然后再下采样的一组
#         sub_hv2 = torch.clamp(generate_subimages(HV3,mask2), -1, 1)
#         sub_x1 = torch.clamp(generate_subimages(X3, mask1), 0, 1)
#         sub_x2 = torch.clamp(generate_subimages(X3, mask2), 0, 1)

#         I1 = torch.clamp(I1, 0, 1)
#         Len1 = torch.clamp(Len1, 0, 1)
#         L1 = torch.clamp(L1, 0, 1)
#         X1 = torch.clamp(X1, 0, 1)
#         X2 = torch.clamp(X2, 0, 1)
#         low_recon1 = torch.clamp(low_recon1, 0, 1)
#         gt11 = torch.clamp(gt11, 0, 1)
#         HV1 = torch.clamp(HV1, -1, 1)
#         HV2 = torch.clamp(HV2, -1, 1)
#         gt1_hv1 = torch.clamp(gt1_hv1, -1, 1)
#         #DI1 = torch.clamp(DI1, 0, 1)
        
#         """ I_CLIP = torch_resize(I_clip_pool.query(I1))
#         logits_per_image, logits_per_text = CLIP(I_CLIP, text2)
#         probs = logits_per_image.softmax(dim=-1)
#         loss_I_CLIP = criterionCycle(probs, real_B) """
#         #print(loss_I_CLIP)
#         loss1 = hvi_consistency_loss(HV1, HV2) + hvi_consistency_loss(HV1-HV2, sub_hv1-sub_hv2) * 0.5  #reg
#         #loss1_rgb = hvi_consistency_loss(X1, X2) + hvi_consistency_loss(X1-X2, sub_x1-sub_x2) * 0.5
#         loss2 = hvi_decomposition_restore_loss(L1, low_recon1, im1, X1, HV1, gt1_hv1, I1, gt11) 
#         loss3_res = 0.5 * (mse_loss(X1, im2) + mse_loss(X2, im1))
#         loss3_cons = 0.5 * (mse_loss(X1, sub_x1) + mse_loss(X2, sub_x2))
#         loss3 = 50*(loss3_res + loss3_cons)
#         #loss3 = P_loss(im1, X1)+P_loss(im2, X2)#+P_loss(X1, X2)
#         #loss4 = l_e(I1) + 0.1*torch.mean(l_spa(X1, I1)) + 0.25*loss_I_CLIP
#         #e_loss = enhancement_loss(X1, el1)
#         #print("eloss:",e_loss)
#         loss4 = 1*(l_e(I1) + 0.1*torch.mean(l_spa(X1, I1)) + 0.1*l_tv(I1) + 0.5*torch.mean(l_color(I1)))   #尝试过增大颜色一致性损失的超参数，但是没什么效果
#         #print("loss4:+",loss4)
#         loss =  loss1  + loss2  + loss3 + loss4 #+loss1_rgb 
#         #print(loss4)

#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()

#         # === 新增：训练 loss 写入 TensorBoard ===
#         global_step += 1
#         writer.add_scalar('train/total_loss', loss.item(), global_step)
#         writer.add_scalar('train/loss1_hv', loss1.item(), global_step)
#         writer.add_scalar('train/loss2_hvi', loss2.item(), global_step)
#         writer.add_scalar('train/loss3_n2n', (loss3 ).item(), global_step)
#         writer.add_scalar('train/loss4_reg', loss4.item(), global_step)
              
#         loss_print = loss_print + loss.item()
#         if iteration % 100 == 0:
#             print("===> Epoch[{}]({}/{}): Loss: {:.4f} || Learning rate: lr={}.".format(epoch,
#                 iteration, len(training_data_loader), loss_print, optimizer.param_groups[0]['lr']))
#             loss_print = 0

# def checkpoint(epoch):
#     model_out_path = opt.save_folder+"epoch_{}.pth".format(epoch)
#     torch.save(model.state_dict(), model_out_path)
#     print("Checkpoint saved to {}".format(model_out_path))
#     return model_out_path

# def calculate_psnr_cpu_like_original(pred, target):
#     pred = pred.squeeze(0).permute(1, 2, 0).detach().cpu()
#     pred = (np.array(pred) * 255.).astype(np.uint8)
#     target = target.squeeze(0).permute(1, 2, 0).detach().cpu()
#     target = (np.array(target) * 255.).astype(np.uint8)
#     diff = pred.astype(np.float32) - target.astype(np.float32)
#     psnr = 10.0 * np.log10(255.0 * 255.0 / np.mean(np.square(diff)))
#     return psnr

# def calculate_psnr_torch(pred, target):
#     """
#     pred, target: torch.Tensor
#     shape: (N, C, H, W)
#     range: [0, 1]
#     """
#     mse = torch.mean((pred - target) ** 2)
#     if mse == 0:
#         return torch.tensor(float('inf')).to(pred.device)
#     psnr = 10 * torch.log10(1.0 / mse)
#     return psnr

# def create_gaussian_window(window_size=11, sigma=1.5, channel=3, device='cuda'):
#     coords = torch.arange(window_size, device=device).float() - window_size // 2
#     g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
#     g = g / g.sum()
#     window_1d = g.unsqueeze(1)
#     window_2d = window_1d @ window_1d.t()
#     window = window_2d.expand(channel, 1, window_size, window_size).contiguous()
#     return window.to(device)

# def calculate_ssim_torch(img1, img2, window_size=11, sigma=1.5):
#     """
#     img1, img2: (N, C, H, W), range [0,1]
#     """
#     C1 = (0.01)**2
#     C2 = (0.03)**2

#     _, channel, _, _ = img1.size()
#     window = create_gaussian_window(window_size, sigma, channel, img1.device)

#     mu1 = F.conv2d(img1, window, padding=window_size//2, groups=channel)
#     mu2 = F.conv2d(img2, window, padding=window_size//2, groups=channel)

#     mu1_sq = mu1 ** 2
#     mu2_sq = mu2 ** 2
#     mu1_mu2 = mu1 * mu2

#     sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size//2, groups=channel) - mu1_sq
#     sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size//2, groups=channel) - mu2_sq
#     sigma12 = F.conv2d(img1 * img2, window, padding=window_size//2, groups=channel) - mu1_mu2

#     ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
#                ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

#     return ssim_map.mean()

# to_tensor = transforms.ToTensor()

# def should_run_eval(epoch):
#     if epoch <= 26:
#         return epoch % 2 == 0
#     return epoch % opt.snapshots == 0

# cuda = opt.gpu_mode
# if cuda and not torch.cuda.is_available():
#     raise Exception("No GPU found, please run without --cuda")
# device = "cuda" if torch.cuda.is_available() else "cpu"

# print('===> Loading datasets')
# train_set = get_training_set(opt.data_train)
# training_data_loader = DataLoader(dataset=train_set, num_workers=opt.threads, batch_size=opt.batchSize, shuffle=True)
# test_set = get_eval_set(opt.data_val)
# testing_data_loader = DataLoader(dataset=test_set, num_workers=opt.threads, batch_size=1, shuffle=False)

# print('===> Building model ')
# model= net().cuda()
# optimizer = optim.Adam(model.parameters(), lr=opt.lr, betas=(0.9, 0.999), eps=1e-8)

# writer = SummaryWriter(opt.logroot)
# milestones = []
# for i in range(1, opt.nEpochs+1):
#     if i % opt.decay == 0:
#         milestones.append(i)

# scheduler = lrs.MultiStepLR(optimizer, milestones, opt.gamma)
# #label_dir = '/data2/lhq/dataset/pair_lie_dataset/PairLIE-testing-dataset/LOL-test/reference/' #这里还有lable dir 这里是装test的配对gt?  这里我做个修改直接传参数传进去
# label_dir=opt.label_dir
# score_best = 0
# # shutil.rmtree(opt.save_folder)
# # os.mkdir(opt.save_folder)
# os.makedirs(opt.save_folder, exist_ok=True)

# #===========断点继续训练
# # ===== Resume training (optional): epoch is parsed from filename epoch_{k}_full.pth =====
# if opt.resume:
#     if not opt.resume_path:
#         raise ValueError("You set --resume but did not provide --resume_path (must be .../epoch_{k}_full.pth).")
#     if not os.path.isfile(opt.resume_path):
#         raise FileNotFoundError(f"Checkpoint not found: {opt.resume_path}")

#     opt.start_iter = resume_from_full_checkpoint(
#         opt.resume_path, model, optimizer, scheduler, device="cuda"
#     )

#     print(f"===> Resumed from: {opt.resume_path}")
#     print(f"===> Parsed last epoch from filename, continue at epoch: {opt.start_iter}")
# # ==============================================================================

# for epoch in range(opt.start_iter, opt.nEpochs + 1):
#     train()
#     scheduler.step()
#     if epoch % opt.snapshots == 0:
#     #if epoch == 0:
#         # checkpoint(epoch)
#         # avg_psnr = 0
#         # avg_ssim = 0
#         # avg_lpips = 0
#         # n = 0
#         # loss_fn = lpips.LPIPS(net='alex')
#         # loss_fn.cuda()

#         # for batch in testing_data_loader:
#         #     n += 1
#         #     with torch.no_grad():
#         #         input, name = batch[0], batch[1]
#         #     input = input.cuda()
#         #     print(name)

#         #     with torch.no_grad():
#         #         L, el, R, X ,I= model(input)
#         #         D = input- X
#         #         I = torch.clamp(I, 0, 1)

#         #         #EN_I = torch.clamp(EN_I, 0, 1)
#         #         #print(EN_I.shape)

#         #     #im2 = Image.open(label_dir + name[0]).convert('RGB')#这里不应该加载正常光线图像吗
#         #     print(name[0])
#         #     reference_image_name = name[0].replace("testA", "low_stest")  # 将 "low" 替换为 "normal"
#         #     im2 = Image.open(label_dir + reference_image_name).convert('RGB')

#         #     (h, w) = im2.size
#         #     im1 = I.squeeze(0)
#         #     im1 = im1.permute(1,2,0).cpu() 

#         #     im1 = np.array(im1)*255.
#         #     im1 = im1.astype(np.uint8)
#         #     im2 = np.array(im2)
#         #     score_psnr = calculate_psnr(im1, im2)
#         #     score_ssim = calculate_ssim(im1, im2)

#         #     ex_p0 = I
#         #     #ex_ref = lpips.im2tensor(lpips.load_image(label_dir + name[0]))#这里也要改成正常的
#         #     ex_ref = lpips.im2tensor(lpips.load_image(label_dir + reference_image_name))
#         #     ex_p0 = ex_p0.cuda()
#         #     ex_ref = ex_ref.cuda()
#         #     score_lpips = loss_fn.forward(ex_ref, ex_p0)
        
#         #     avg_psnr += score_psnr
#         #     avg_ssim += score_ssim
#         #     avg_lpips += score_lpips
        
#         # avg_psnr = avg_psnr / n
#         # avg_ssim = avg_ssim / n
#         # avg_lpips = avg_lpips / n
#         # writer.add_scalar('psnr', avg_psnr, epoch)
#         # writer.add_scalar('ssim', avg_ssim, epoch)
#         # writer.add_scalar('lpips', avg_lpips, epoch)

#         # print("===> Avg.PSNR: {:.4f} dB ".format(avg_psnr))
#         # print("===> Avg.SSIM: {:.4f} ".format(avg_ssim))
#         # print("===> Avg.LPIPS: {:.4f} ".format(avg_lpips.item()))
#         model_out_path=checkpoint(epoch)  # 仍然保存 epoch_x.pth（state_dict） 这个保存函数我添加了一个保存路径的返回值
#         fortrain_dir = os.path.join(opt.save_folder, "fortrain")
#         os.makedirs(fortrain_dir, exist_ok=True)

        
#         full_ckpt_path = os.path.join(fortrain_dir, "epoch_{}_full.pth".format(epoch))
#         torch.save({
#             "epoch": epoch,
#             "model": model.state_dict(),
#             "optimizer": optimizer.state_dict(),
#             "scheduler": scheduler.state_dict(),
#         }, full_ckpt_path)

#         # if not should_run_eval(epoch):#加了一个在26轮之前每隔2个epoch才推理一次指标
#         #     print("===> Skip metric evaluation at epoch {} by schedule.".format(epoch))
#         #     continue

#         # 2) 释放训练阶段占用的显存（删掉训练用的model/optimizer/scheduler）
#         del model
#         del optimizer
#         del scheduler
#         gc.collect()
#         torch.cuda.empty_cache()
#         torch.cuda.ipc_collect()

#         # 3) 测试：重新构建一个模型，加载当前epoch权重进行验证
#         model = net().cuda()
#         model.load_state_dict(torch.load(model_out_path, map_location="cuda"))
#         model.eval()

#         avg_psnr = torch.zeros(1, device=device)
#         avg_psnr_cpu = 0.0
#         avg_ssim = torch.zeros(1, device=device)
#         n = 0

#         with torch.inference_mode():
#             for batch in testing_data_loader:
#                 n += 1
#                 input, name = batch[0], batch[1]
#                 input = input.cuda(non_blocking=True)
#                 print(name)

#                 L, Len, HVlow, HV, X, low_recon, gt1, gt1_hv, I = model(input)
#                 D = input - X
#                 I = torch.clamp(I, 0, 1)

#                 print(name[0])
#                 reference_image_name = name[0].replace("testA", "low_stest")
#                 reference_image_path = os.path.join(label_dir, reference_image_name)
#                 with Image.open(reference_image_path) as im2:
#                     im2 = to_tensor(im2.convert('RGB')).unsqueeze(0).to(device, non_blocking=True)

#                 if I.shape[-2:] != im2.shape[-2:]:
#                     I_metric = F.interpolate(I, size=im2.shape[-2:], mode='bilinear', align_corners=False)
#                 else:
#                     I_metric = I

#                 score_psnr = calculate_psnr_torch(I_metric, im2)
#                 #score_psnr_cpu = calculate_psnr_cpu_like_original(I_metric, im2)
#                 score_ssim = calculate_ssim_torch(I_metric, im2)

#                 avg_psnr += score_psnr
#                 #avg_psnr_cpu += score_psnr_cpu
#                 avg_ssim += score_ssim

#                 print("PSNR GPU: {:.4f} dB ".format(score_psnr.item()))

#                 # 尽量及时清理本batch的临时tensor
#                 del input, name, L, Len, HVlow, HV, X, low_recon, gt1, gt1_hv, I, D, im2, I_metric, score_psnr, score_ssim

#         avg_psnr = avg_psnr / n
#         #avg_psnr_cpu = avg_psnr_cpu / n
#         avg_ssim = avg_ssim / n

#         writer.add_scalar('psnr', avg_psnr.item(), epoch)
#         #writer.add_scalar('psnr_cpu', avg_psnr_cpu, epoch)
#         #writer.add_scalar('psnr_gap', abs(avg_psnr.item() - avg_psnr_cpu), epoch)
#         writer.add_scalar('ssim', avg_ssim.item(), epoch)

#         print("===> Avg.PSNR: {:.4f} dB ".format(avg_psnr.item()))
#         #print("===> Avg.PSNR_CPU: {:.4f} dB ".format(avg_psnr_cpu))
#         #print("===> Avg.PSNR_GAP: {:.6f} dB ".format(abs(avg_psnr.item() - avg_psnr_cpu)))
#         print("===> Avg.SSIM: {:.4f} ".format(avg_ssim.item()))

#         # 4) 测试结束：清理测试模型，释放显存
#         del model
#         gc.collect()
#         torch.cuda.empty_cache()
#         torch.cuda.ipc_collect()

#         # 5) 下一个epoch训练前：重新构建训练所需的model/optimizer/scheduler，并恢复训练状态
#         #    （这样不会丢失Adam动量、学习率调度器状态）
#         if epoch <= opt.nEpochs:
#             model = net().cuda()
#             optimizer = optim.Adam(model.parameters(), lr=opt.lr, betas=(0.9, 0.999), eps=1e-8)
#             scheduler = lrs.MultiStepLR(optimizer, milestones, opt.gamma)

#             ckpt = torch.load(full_ckpt_path, map_location="cuda")
#             model.load_state_dict(ckpt["model"])
#             optimizer.load_state_dict(ckpt["optimizer"])
#             scheduler.load_state_dict(ckpt["scheduler"])

#             # 确保optimizer state里的tensor都在cuda上（有时load后可能在CPU）
#             for state in optimizer.state.values():
#                 for k, v in state.items():
#                     if torch.is_tensor(v):
#                         state[k] = v.cuda()

import os
#os.environ['CUDA_VISIBLE_DEVICES'] = '5'
import torch
import torch.nn.functional as F
from torchvision.transforms import Resize
from torchvision import transforms
import argparse
import random
import shutil
#import clip
import torch.optim as optim
import torch.backends.cudnn as cudnn
import torch.optim.lr_scheduler as lrs
from torch.utils.data import DataLoader
from net.lformer5prior3S import net
from data import get_training_set, get_eval_set
from utils import *
from noise_augment import ZeroMeanPoissonGaussianNoise
from torch.utils.tensorboard import SummaryWriter
import gc
import numpy as np
import re#断续点继续训练
from PIL import Image
# # #用来dubug的代码 加到你的程序前面        
# import debugpy
# debugpy.listen(5683)
# print('wait debugger')
# debugpy.wait_for_client()
# print("Debugger Attached")
#python main.py --data_train /data2/lhq/dataset/pair_lie_dataset/PairLIE-training-dataset/ --save_folder weights/prior0.4
# Training settings
parser = argparse.ArgumentParser(description='PairLIE')
parser.add_argument('--batchSize', type=int, default=1, help='training batch size')
parser.add_argument('--nEpochs', type=int, default=500, help='number of epochs to train for')
parser.add_argument('--snapshots', type=int, default=1, help='Snapshots')
parser.add_argument('--start_iter', type=int, default=1, help='Starting Epoch')
#parser.add_argument('--lr', type=float, default=1e-5, help='Learning Rate. Default=1e-4')
parser.add_argument('--lr', type=float, default=5e-6, help='Learning Rate. Default=1e-4')
parser.add_argument('--gpu_mode', type=bool, default=True)
parser.add_argument('--threads', type=int, default=0, help='number of threads for data loader to use')
parser.add_argument('--decay', type=int, default='100', help='learning rate decay type')
parser.add_argument('--gamma', type=float, default=0.5, help='learning rate decay factor for step decay')
#parser.add_argument('--seed', type=int, default=32, help='random seed to use. Default=32')
parser.add_argument('--seed', type=int, default=123, help='random seed to use. Default=32')
#parser.add_argument('--data_train', type=str, default='../dataset/PairLIE-training-dataset/')
parser.add_argument('--data_train', type=str, default='/data_nvme/zhh/data/lol-v2/LOL-v2/Real_captured/Train/Low/')
parser.add_argument('--data_val', type=str, default='/data_nvme/zhh/data/lol-v2/LOL-v2/Real_captured/Test/Low/')
parser.add_argument('--label_dir', type=str, default='/data_nvme/zhh/data/lol-v2/LOL-v2/Real_captured/Test/Normal/')
parser.add_argument('--rgb_range', type=int, default=1, help='maximum value of RGB')
parser.add_argument('--light_patch',type=int, default=64, help='Lexp_patch')
parser.add_argument('--save_folder', default='weights/full_loss/', help='Location to save checkpoint models')
parser.add_argument('--logroot', default='logs/tiaocan_loss0.1', help='Location to save logs')
parser.add_argument('--output_folder', default='results/', help='Location to save checkpoint models')
parser.add_argument('--resume', action='store_true', help='resume training from epoch_{k}_full.pth')
parser.add_argument('--resume_path', type=str, default='', help='path to .../epoch_{k}_full.pth')
parser.add_argument('--poisson_min', '--poisson-min', type=float, default=0.006, help='lower bound for poisson noise strength')
parser.add_argument('--poisson_max', '--poisson-max', type=float, default=0.02, help='upper bound for poisson noise strength')
parser.add_argument('--gaussian_min', '--gaussian-min', type=float, default=0.003, help='lower bound for gaussian noise strength')
parser.add_argument('--gaussian_max', '--gaussian-max', type=float, default=0.012, help='upper bound for gaussian noise strength')
parser.add_argument('--chroma_scale', '--chroma-scale', type=float, default=0.02, help='relative scale of chroma gaussian noise')
parser.add_argument('--noise_scale', '--noise-scale', type=float, default=0.05, help='global noise scale')
parser.add_argument('--loss_change_epoch', type=int, default=100, help='switch epoch for loss_rgb weight')
parser.add_argument('--loss_rgb_weight_before', type=float, default=1.0, help='loss_rgb weight before switch epoch')
parser.add_argument('--loss_rgb_weight_after', type=float, default=5.0, help='loss_rgb weight from switch epoch onward')



opt = parser.parse_args()

if opt.batchSize != 1:
    print("===> batchSize must be 1 for this script, force set to 1.")
    opt.batchSize = 1

def seed_torch(seed=opt.seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
seed_torch(123) #我看github推荐写123
cudnn.benchmark = True

# 全局步数，用于 TensorBoard 的 loss 曲线
global_step = 0

def parse_epoch_from_fullckpt_name(ckpt_path: str) -> int:
    """
    从文件名中解析 k：.../epoch_{k}_full.pth
    返回 k（int）
    """
    fname = os.path.basename(ckpt_path)
    m = re.search(r"epoch_(\d+)_full\.pth$", fname)
    if m is None:
        raise ValueError(f"resume_path filename must match 'epoch_{{k}}_full.pth', got: {fname}")
    return int(m.group(1))


def resume_from_full_checkpoint(ckpt_path: str, model, optimizer, scheduler, device="cuda"):
    """
    恢复 model/optimizer/scheduler
    起始 epoch 只从文件名解析，不读取 ckpt['epoch'] / ckpt['global_step']
    """
    ckpt = torch.load(ckpt_path, map_location=device)

    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])

    # 确保 optimizer state 里的 tensor 都在 GPU 上（你原代码里也有这段）
    for state in optimizer.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                state[k] = v.to(device)

    last_epoch = parse_epoch_from_fullckpt_name(ckpt_path)  # 文件名里的 k
    start_epoch = last_epoch + 1
    return start_epoch


def mse_loss(x, y):
    return torch.nn.MSELoss()(x, y)


def hvi_consistency_loss(hv1, hv2):
    return mse_loss(hv1, hv2)


# def hvi_decomposition_restore_loss(L, low_recon, im, X, hv_enh, gt1_hv, I, gt1):
#     max_rgb = torch.max(im, dim=1, keepdim=True)[0]
#     loss_recon = mse_loss(low_recon, X)
#     loss_light = mse_loss(L, max_rgb) + tv_loss(L)
#     loss_hv = mse_loss(hv_enh, gt1_hv)#这个感觉会没有什么效果，会不会
#     loss_rgb = 5*mse_loss(I, gt1)#消融掉这个损失会掉3db
#     return  loss_recon +loss_light + loss_hv + loss_rgb #

def get_loss_rgb_weight(epoch):
    if epoch < opt.loss_change_epoch:
        return opt.loss_rgb_weight_before
    return opt.loss_rgb_weight_after


def hvi_decomposition_restore_loss(L, low_recon, im, X, hv_enh, gt1_hv, I, gt1, loss_rgb_weight):
    max_rgb = torch.max(im, dim=1, keepdim=True)[0]
    loss_recon = mse_loss(low_recon, X)
    loss_light = mse_loss(L, max_rgb) + tv_loss(L)
    loss_hv = mse_loss(hv_enh, gt1_hv)#这个感觉会没有什么效果，会不会
    loss_rgb = loss_rgb_weight * mse_loss(I, gt1)#消融掉这个损失会掉3db
    return  loss_recon +loss_light + loss_hv + loss_rgb #


def train():
    global global_step
    model.train()
    loss_print = 0
    """ CLIP, preprocess = clip.load("RN50", device=device)
    torch_resize = Resize([224,224])

    text1 = clip.tokenize(["low light image", "high light image"]).to(device)
    text2 = clip.tokenize(["noisy", "noiseless"]).to(device) """
    #text3 = clip.tokenize(["noisy", "noiseless"]).to(device)
    """ I_clip_pool = ImagePool(50)
    real_B=np.array([[0., 1.]])
    real_B=torch.Tensor(real_B).to(device) """


    l_e = L_exp(opt.light_patch,0.50)
    l_color = L_color()
    l_spa = L_spa()
    l_tv = L_TV()
    noise_adder = ZeroMeanPoissonGaussianNoise(
        poisson_min=opt.poisson_min,
        poisson_max=opt.poisson_max,
        gaussian_min=opt.gaussian_min,
        gaussian_max=opt.gaussian_max,
        chroma_scale=opt.chroma_scale,
        noise_scale=opt.noise_scale,
    )
    #criterionCycle = torch.nn.L1Loss()
    current_loss_rgb_weight = get_loss_rgb_weight(epoch)
    for iteration, batch in enumerate(training_data_loader, 1):

        input, file1 = batch[0], batch[1]
        input = input.cuda()
        mask1, mask2 = generate_mask_pair(input)#生成分解成两个下采样图片的mask
        im1 = generate_subimages(input, mask1)
        im2 = generate_subimages(input, mask2)
        
        im2 = gamma_correction(im2)#这里是用gamma调整亮度，试试如果不进行亮度调整效果如何。
        #print(im1)
        im1 = im1.cuda()
        im2 = im2.cuda()
        #im2 = noise_adder(im2)#这里是在 im2 上加入 0 均值的 Poisson-Gaussian 噪声，生成一个不同噪声分布的子图
        L1, Len1, HVlow1, HV1, X1, low_recon1, gt11, gt1_hv1, I1 = model(im1)#光照，增强后光照，hv_low, hv_enh，去噪后input,low_recon, gt1, gt1_hv,最后结果
        L2, Len2, HVlow2, HV2, X2, low_recon2, gt12, gt1_hv2, I2 = model(im2)
        _, _, _, HV3, X3, _, _, _, _ = model(input)
        sub_hv1 = torch.clamp(generate_subimages(HV3,mask1), -1, 1)#这两个是整图推理，然后再下采样的一组
        sub_hv2 = torch.clamp(generate_subimages(HV3,mask2), -1, 1)
        sub_x1 = torch.clamp(generate_subimages(X3, mask1), 0, 1)
        sub_x2 = torch.clamp(generate_subimages(X3, mask2), 0, 1)

        I1 = torch.clamp(I1, 0, 1)
        Len1 = torch.clamp(Len1, 0, 1)
        L1 = torch.clamp(L1, 0, 1)
        X1 = torch.clamp(X1, 0, 1)
        X2 = torch.clamp(X2, 0, 1)
        low_recon1 = torch.clamp(low_recon1, 0, 1)
        gt11 = torch.clamp(gt11, 0, 1)
        HV1 = torch.clamp(HV1, -1, 1)
        HV2 = torch.clamp(HV2, -1, 1)
        gt1_hv1 = torch.clamp(gt1_hv1, -1, 1)
        #DI1 = torch.clamp(DI1, 0, 1)
        
        """ I_CLIP = torch_resize(I_clip_pool.query(I1))
        logits_per_image, logits_per_text = CLIP(I_CLIP, text2)
        probs = logits_per_image.softmax(dim=-1)
        loss_I_CLIP = criterionCycle(probs, real_B) """
        #print(loss_I_CLIP)
        loss1 = hvi_consistency_loss(HV1, HV2) + hvi_consistency_loss(HV1-HV2, sub_hv1-sub_hv2) * 0.5  #reg
        #loss1_rgb = hvi_consistency_loss(X1, X2) + hvi_consistency_loss(X1-X2, sub_x1-sub_x2) * 0.5
        #loss2 = hvi_decomposition_restore_loss(L1, low_recon1, im1, X1, HV1, gt1_hv1, I1, gt11) 
        loss2 = hvi_decomposition_restore_loss(L1, low_recon1, im1, X1, HV1, gt1_hv1, I1, gt11, current_loss_rgb_weight)
        loss2 = loss2 + hvi_decomposition_restore_loss(L2, low_recon2, im2, X2, HV2, gt1_hv2, I2, gt12, current_loss_rgb_weight)
        loss3_res = 0.5 * (mse_loss(X1, im2) + mse_loss(X2, im1))
        loss3_cons = 0.5 * (mse_loss(X1, sub_x1) + mse_loss(X2, sub_x2))
        loss3 = 50*(loss3_res + loss3_cons)
        #loss3 = P_loss(im1, X1)+P_loss(im2, X2)#+P_loss(X1, X2)
        #loss4 = l_e(I1) + 0.1*torch.mean(l_spa(X1, I1)) + 0.25*loss_I_CLIP
        #e_loss = enhancement_loss(X1, el1)
        #print("eloss:",e_loss)
        loss4 = 1*(l_e(I1) + 0.1*torch.mean(l_spa(X1, I1)) + 0.1*l_tv(I1) + 0.5*torch.mean(l_color(I1)))   #尝试过增大颜色一致性损失的超参数，但是没什么效果
        #print("loss4:+",loss4)
        loss =  loss1  + loss2  + loss3 + loss4 #+loss1_rgb 
        #print(loss4)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # === 新增：训练 loss 写入 TensorBoard ===
        global_step += 1
        writer.add_scalar('train/total_loss', loss.item(), global_step)
        writer.add_scalar('train/loss1_hv', loss1.item(), global_step)
        writer.add_scalar('train/loss2_hvi', loss2.item(), global_step)
        writer.add_scalar('train/loss3_n2n50', (loss3 ).item(), global_step)
        writer.add_scalar('train/loss4_reg', loss4.item(), global_step)
              
        loss_print = loss_print + loss.item()
        if iteration % 100 == 0:
            print("===> Epoch[{}]({}/{}): Loss: {:.4f} || Learning rate: lr={}.".format(epoch,
                iteration, len(training_data_loader), loss_print, optimizer.param_groups[0]['lr']))
            loss_print = 0

def checkpoint(epoch):
    model_out_path = opt.save_folder+"epoch_{}.pth".format(epoch)
    torch.save(model.state_dict(), model_out_path)
    print("Checkpoint saved to {}".format(model_out_path))
    return model_out_path

def calculate_psnr_cpu_like_original(pred, target):
    pred = pred.squeeze(0).permute(1, 2, 0).detach().cpu()
    pred = (np.array(pred) * 255.).astype(np.uint8)
    target = target.squeeze(0).permute(1, 2, 0).detach().cpu()
    target = (np.array(target) * 255.).astype(np.uint8)
    diff = pred.astype(np.float32) - target.astype(np.float32)
    psnr = 10.0 * np.log10(255.0 * 255.0 / np.mean(np.square(diff)))
    return psnr

def calculate_psnr_torch(pred, target):
    """
    pred, target: torch.Tensor
    shape: (N, C, H, W)
    range: [0, 1]
    """
    mse = torch.mean((pred - target) ** 2)
    if mse == 0:
        return torch.tensor(float('inf')).to(pred.device)
    psnr = 10 * torch.log10(1.0 / mse)
    return psnr

def create_gaussian_window(window_size=11, sigma=1.5, channel=3, device='cuda'):
    coords = torch.arange(window_size, device=device).float() - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_1d = g.unsqueeze(1)
    window_2d = window_1d @ window_1d.t()
    window = window_2d.expand(channel, 1, window_size, window_size).contiguous()
    return window.to(device)

def calculate_ssim_torch(img1, img2, window_size=11, sigma=1.5):
    """
    img1, img2: (N, C, H, W), range [0,1]
    """
    C1 = (0.01)**2
    C2 = (0.03)**2

    _, channel, _, _ = img1.size()
    window = create_gaussian_window(window_size, sigma, channel, img1.device)

    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size//2, groups=channel)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size//2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size//2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size//2, groups=channel) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    return ssim_map.mean()

to_tensor = transforms.ToTensor()

def should_run_eval(epoch):
    if epoch <= 26:
        return epoch % 2 == 0
    return epoch % opt.snapshots == 0

cuda = opt.gpu_mode
if cuda and not torch.cuda.is_available():
    raise Exception("No GPU found, please run without --cuda")
device = "cuda" if torch.cuda.is_available() else "cpu"

print('===> Loading datasets')
train_set = get_training_set(opt.data_train)
training_data_loader = DataLoader(dataset=train_set, num_workers=opt.threads, batch_size=opt.batchSize, shuffle=True)
test_set = get_eval_set(opt.data_val)
testing_data_loader = DataLoader(dataset=test_set, num_workers=opt.threads, batch_size=1, shuffle=False)

print('===> Building model ')
model= net().cuda()
optimizer = optim.Adam(model.parameters(), lr=opt.lr, betas=(0.9, 0.999), eps=1e-8)

writer = SummaryWriter(opt.logroot)
milestones = []
for i in range(1, opt.nEpochs+1):
    if i % opt.decay == 0:
        milestones.append(i)

scheduler = lrs.MultiStepLR(optimizer, milestones, opt.gamma)
#label_dir = '/data2/lhq/dataset/pair_lie_dataset/PairLIE-testing-dataset/LOL-test/reference/' #这里还有lable dir 这里是装test的配对gt?  这里我做个修改直接传参数传进去
label_dir=opt.label_dir
score_best = 0
# shutil.rmtree(opt.save_folder)
# os.mkdir(opt.save_folder)
os.makedirs(opt.save_folder, exist_ok=True)

#===========断点继续训练
# ===== Resume training (optional): epoch is parsed from filename epoch_{k}_full.pth =====
if opt.resume:
    if not opt.resume_path:
        raise ValueError("You set --resume but did not provide --resume_path (must be .../epoch_{k}_full.pth).")
    if not os.path.isfile(opt.resume_path):
        raise FileNotFoundError(f"Checkpoint not found: {opt.resume_path}")

    opt.start_iter = resume_from_full_checkpoint(
        opt.resume_path, model, optimizer, scheduler, device="cuda"
    )

    print(f"===> Resumed from: {opt.resume_path}")
    print(f"===> Parsed last epoch from filename, continue at epoch: {opt.start_iter}")
# ==============================================================================

for epoch in range(opt.start_iter, opt.nEpochs + 1):
    train()
    scheduler.step()
    if epoch % opt.snapshots == 0:
    #if epoch == 0:
        # checkpoint(epoch)
        # avg_psnr = 0
        # avg_ssim = 0
        # avg_lpips = 0
        # n = 0
        # loss_fn = lpips.LPIPS(net='alex')
        # loss_fn.cuda()

        # for batch in testing_data_loader:
        #     n += 1
        #     with torch.no_grad():
        #         input, name = batch[0], batch[1]
        #     input = input.cuda()
        #     print(name)

        #     with torch.no_grad():
        #         L, el, R, X ,I= model(input)
        #         D = input- X
        #         I = torch.clamp(I, 0, 1)

        #         #EN_I = torch.clamp(EN_I, 0, 1)
        #         #print(EN_I.shape)

        #     #im2 = Image.open(label_dir + name[0]).convert('RGB')#这里不应该加载正常光线图像吗
        #     print(name[0])
        #     reference_image_name = name[0].replace("testA", "low_stest")  # 将 "low" 替换为 "normal"
        #     im2 = Image.open(label_dir + reference_image_name).convert('RGB')

        #     (h, w) = im2.size
        #     im1 = I.squeeze(0)
        #     im1 = im1.permute(1,2,0).cpu() 

        #     im1 = np.array(im1)*255.
        #     im1 = im1.astype(np.uint8)
        #     im2 = np.array(im2)
        #     score_psnr = calculate_psnr(im1, im2)
        #     score_ssim = calculate_ssim(im1, im2)

        #     ex_p0 = I
        #     #ex_ref = lpips.im2tensor(lpips.load_image(label_dir + name[0]))#这里也要改成正常的
        #     ex_ref = lpips.im2tensor(lpips.load_image(label_dir + reference_image_name))
        #     ex_p0 = ex_p0.cuda()
        #     ex_ref = ex_ref.cuda()
        #     score_lpips = loss_fn.forward(ex_ref, ex_p0)
        
        #     avg_psnr += score_psnr
        #     avg_ssim += score_ssim
        #     avg_lpips += score_lpips
        
        # avg_psnr = avg_psnr / n
        # avg_ssim = avg_ssim / n
        # avg_lpips = avg_lpips / n
        # writer.add_scalar('psnr', avg_psnr, epoch)
        # writer.add_scalar('ssim', avg_ssim, epoch)
        # writer.add_scalar('lpips', avg_lpips, epoch)

        # print("===> Avg.PSNR: {:.4f} dB ".format(avg_psnr))
        # print("===> Avg.SSIM: {:.4f} ".format(avg_ssim))
        # print("===> Avg.LPIPS: {:.4f} ".format(avg_lpips.item()))
        model_out_path=checkpoint(epoch)  # 仍然保存 epoch_x.pth（state_dict） 这个保存函数我添加了一个保存路径的返回值
        fortrain_dir = os.path.join(opt.save_folder, "fortrain")
        os.makedirs(fortrain_dir, exist_ok=True)

        
        full_ckpt_path = os.path.join(fortrain_dir, "epoch_{}_full.pth".format(epoch))
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        }, full_ckpt_path)

        # if not should_run_eval(epoch):#加了一个在26轮之前每隔2个epoch才推理一次指标
        #     print("===> Skip metric evaluation at epoch {} by schedule.".format(epoch))
        #     continue

        # 2) 释放训练阶段占用的显存（删掉训练用的model/optimizer/scheduler）
        del model
        del optimizer
        del scheduler
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

        # 3) 测试：重新构建一个模型，加载当前epoch权重进行验证
        model = net().cuda()
        model.load_state_dict(torch.load(model_out_path, map_location="cuda"))
        model.eval()

        avg_psnr = torch.zeros(1, device=device)
        avg_psnr_cpu = 0.0
        avg_ssim = torch.zeros(1, device=device)
        n = 0

        with torch.inference_mode():
            for batch in testing_data_loader:
                n += 1
                input, name = batch[0], batch[1]
                input = input.cuda(non_blocking=True)
                print(name)

                L, Len, HVlow, HV, X, low_recon, gt1, gt1_hv, I = model(input)
                D = input - X
                I = torch.clamp(I, 0, 1)

                print(name[0])
                reference_image_name = name[0].replace("testA", "low_stest")
                reference_image_path = os.path.join(label_dir, reference_image_name)
                with Image.open(reference_image_path) as im2:
                    im2 = to_tensor(im2.convert('RGB')).unsqueeze(0).to(device, non_blocking=True)

                if I.shape[-2:] != im2.shape[-2:]:
                    I_metric = F.interpolate(I, size=im2.shape[-2:], mode='bilinear', align_corners=False)
                else:
                    I_metric = I

                score_psnr = calculate_psnr_torch(I_metric, im2)
                #score_psnr_cpu = calculate_psnr_cpu_like_original(I_metric, im2)
                score_ssim = calculate_ssim_torch(I_metric, im2)

                avg_psnr += score_psnr
                #avg_psnr_cpu += score_psnr_cpu
                avg_ssim += score_ssim

                print("PSNR GPU: {:.4f} dB ".format(score_psnr.item()))

                # 尽量及时清理本batch的临时tensor
                del input, name, L, Len, HVlow, HV, X, low_recon, gt1, gt1_hv, I, D, im2, I_metric, score_psnr, score_ssim

        avg_psnr = avg_psnr / n
        #avg_psnr_cpu = avg_psnr_cpu / n
        avg_ssim = avg_ssim / n

        writer.add_scalar('psnr', avg_psnr.item(), epoch)
        #writer.add_scalar('psnr_cpu', avg_psnr_cpu, epoch)
        #writer.add_scalar('psnr_gap', abs(avg_psnr.item() - avg_psnr_cpu), epoch)
        writer.add_scalar('ssim', avg_ssim.item(), epoch)

        print("===> Avg.PSNR: {:.4f} dB ".format(avg_psnr.item()))
        #print("===> Avg.PSNR_CPU: {:.4f} dB ".format(avg_psnr_cpu))
        #print("===> Avg.PSNR_GAP: {:.6f} dB ".format(abs(avg_psnr.item() - avg_psnr_cpu)))
        print("===> Avg.SSIM: {:.4f} ".format(avg_ssim.item()))

        # 4) 测试结束：清理测试模型，释放显存
        del model
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

        # 5) 下一个epoch训练前：重新构建训练所需的model/optimizer/scheduler，并恢复训练状态
        #    （这样不会丢失Adam动量、学习率调度器状态）
        if epoch <= opt.nEpochs:
            model = net().cuda()
            optimizer = optim.Adam(model.parameters(), lr=opt.lr, betas=(0.9, 0.999), eps=1e-8)
            scheduler = lrs.MultiStepLR(optimizer, milestones, opt.gamma)

            ckpt = torch.load(full_ckpt_path, map_location="cuda")
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])

            # 确保optimizer state里的tensor都在cuda上（有时load后可能在CPU）
            for state in optimizer.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.cuda()
