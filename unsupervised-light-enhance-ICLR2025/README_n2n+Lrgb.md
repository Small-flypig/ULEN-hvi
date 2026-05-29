# README_n2n+Lrgb

这份说明对应当前实验版本：

- 网络：`net/Iformer5_2.py`
- 训练入口：`mymain4.py`

目标是记录目前这版基于 HVI 的训练设置，尤其是：

- `N_net` 改为预测噪声残差
- 去噪监督改为 `Lres + Lcons`
- 在 RGB 域额外加入与 HVI 域同风格的一致性约束
- 其他主体流程尽量保持原框架不变

## 1. 当前版本的核心改动

### 1.1 N_net 改为预测噪声残差

在 `net/Iformer5_2.py` 中，`N_net` 不再直接输出去噪结果，而是输出噪声残差：

```python
noise_residual = self.N_net(input)
x = torch.clamp(input - noise_residual, 0.0, 1.0)
```

其中：

- `input`：输入低光图
- `noise_residual`：网络预测的噪声/干扰残差
- `x`：去噪后的图像

也就是说，这一版的 `N_net` 更接近残差学习的思路。

### 1.2 HVI 主体流程保持不变

去噪后仍然走原来的 HVI 路线：

```python
L = self.L_net(x)
hvi_low = self.hvi.HVITWithIllum(x, L)
hv_low = hvi_low[:, :2, :, :]
hv_enh, Len = self.hvi_enhance_net(hvi_low)
low_recon = self.hvi.PHVIT(hvi_low)
I = self.hvi.PHVIT(torch.cat([hv_enh, Len], dim=1))
```

因此这一版不是完全替换原框架，而是在保留 HVI 分解和增强主线的前提下，只改了去噪分支的定义和监督方式。

### 1.3 保留原来的下采样方式

这一版没有改动原工程里的子图生成方式，训练仍然使用：

```python
mask1, mask2 = generate_mask_pair(input)
im1 = generate_subimages(input, mask1)
im2 = generate_subimages(input, mask2)
```

也就是说：

- 没有引入新的 pair-downsampling 算法
- 没有改 `generate_mask_pair`
- 没有改 `generate_subimages`

当前做法是：只借鉴 Zero-shot Noise2Noise 的监督思想，把它适配到现有代码结构里。

## 2. 网络输出

`Iformer5_2.py` 的 `forward()` 输出仍保持为 9 项：

```python
L, Len, hv_low, hv_enh, x, low_recon, gt1, gt1_hv, I
```

分别表示：

- `L`：初始光照层
- `Len`：增强后的光照层
- `hv_low`：低光图对应的 HV
- `hv_enh`：增强后的 HV
- `x`：去噪后的 RGB 图
- `low_recon`：`(x, L)` 经 HVI 正反变换得到的重建结果
- `gt1`：由 `x / (L + 1e-4)` 构造的监督目标
- `gt1_hv`：`gt1` 在 `Len` 下对应的 HV 监督
- `I`：最终增强输出

## 3. 当前训练损失

当前总损失定义在 `mymain4.py` 中：

$$
\mathcal{L}_{total}
= \mathcal{L}_{hv}
+ \mathcal{L}_{rgb}
+ \mathcal{L}_{hvi}
+ 500 \cdot \mathcal{L}_{n2n}
+ \mathcal{L}_{enh}
$$

代码对应：

```python
loss = loss1 + loss1_rgb + loss2 + loss3 * 500 + loss4
```

下面分别说明。

### 3.1 HVI 域一致性损失 `loss1`

训练时，对同一张输入图 `Y` 通过 mask 生成两张子图 `Y_1` 和 `Y_2`，网络分别输出：

$$
HV_1 = \mathcal{F}_{hv}(Y_1), \quad HV_2 = \mathcal{F}_{hv}(Y_2), \quad HV_3 = \mathcal{F}_{hv}(Y)
$$

再对整图输出 `HV_3` 使用同样的采样操作得到：

$$
\tilde{HV}_1 = D_1(HV_3), \quad \tilde{HV}_2 = D_2(HV_3)
$$

则当前 HVI 域一致性损失为：

$$
\mathcal{L}_{hv}
= \operatorname{MSE}(HV_1, HV_2)
+ 0.5 \cdot \operatorname{MSE}(HV_1 - HV_2,\ \tilde{HV}_1 - \tilde{HV}_2)
$$

代码对应：

```python
loss1 = hvi_consistency_loss(HV1, HV2) \
      + hvi_consistency_loss(HV1 - HV2, sub_hv1 - sub_hv2) * 0.5
```

这里：

- `HV1`, `HV2`：对子图 `im1`, `im2` 推理得到的增强 HV
- `HV3`：对整图 `input` 推理得到的增强 HV
- `sub_hv1`, `sub_hv2`：对 `HV3` 再按 `mask1`, `mask2` 取子图

这个损失用于约束不同子图分支在 HVI 颜色空间中的结果保持一致。

### 3.2 RGB 域一致性损失 `loss1_rgb`

这一版额外在 RGB 去噪结果上加入了与 HVI 域同结构的约束。记：

$$
X_1 = \mathcal{F}_{rgb}(Y_1), \quad X_2 = \mathcal{F}_{rgb}(Y_2), \quad X_3 = \mathcal{F}_{rgb}(Y)
$$

并令：

$$
\tilde{X}_1 = D_1(X_3), \quad \tilde{X}_2 = D_2(X_3)
$$

则 RGB 域一致性损失定义为：

$$
\mathcal{L}_{rgb}
= \operatorname{MSE}(X_1, X_2)
+ 0.5 \cdot \operatorname{MSE}(X_1 - X_2,\ \tilde{X}_1 - \tilde{X}_2)
$$

代码对应：

```python
loss1_rgb = hvi_consistency_loss(X1, X2) \
          + hvi_consistency_loss(X1 - X2, sub_x1 - sub_x2) * 0.5
```

这里：

- `X1`, `X2`：`im1`, `im2` 经过 `N_net` 去噪后的结果
- `X3`：整图 `input` 经过 `N_net` 去噪后的结果
- `sub_x1`, `sub_x2`：对 `X3` 按 `mask1`, `mask2` 再采样得到的子图

这一项的作用是让 RGB 域中的去噪结果也满足跨子图一致性。

### 3.3 HVI 分解与恢复损失 `loss2`

当前 HVI 分解与恢复损失写成：

$$
\mathcal{L}_{hvi}
= \mathcal{L}_{recon}
+ \mathcal{L}_{light}
+ \mathcal{L}_{hv\_prior}
+ \mathcal{L}_{rgb\_prior}
$$

代码入口为：

```python
loss2 = hvi_decomposition_restore_loss(L1, low_recon1, im1, X1, HV1, gt1_hv1, I1, gt11)
```

各部分具体为：

$$
\mathcal{L}_{recon}
= \operatorname{MSE}(PHVI(HV_{low},L), X)
$$

其中 `X_rec = PHVI(HV_{low}, L)`，代码里对应 `low_recon`。

$$
\mathcal{L}_{light}
= \operatorname{MSE}(L,\ \max\nolimits_c(Y))
+ \operatorname{TV}(L)
$$

$$
\mathcal{L}_{hv\_prior}
= \operatorname{MSE}(HV_{en}, HV_G)
$$

$$
\mathcal{L}_{rgb\_prior}
= \operatorname{MSE}(I,\ G)
$$

其中：

- `X`：去噪后的中间图，代码里对应 `X1`
- `L`：预测的光照层
- `HV_en`：增强后的 HV，代码里对应 `HV1`
- `G`：由 Retinex 形式构造的 RGB 先验，代码里对应 `gt11`
- `HV_G`：`G` 在增强光照下分解得到的 HV 先验，代码里对应 `gt1_hv1`

代码内部对应：

```python
loss_recon = mse_loss(low_recon, X)
loss_light = mse_loss(L, max_rgb) + tv_loss(L)
loss_hv = mse_loss(hv_enh, gt1_hv)
loss_rgb = mse_loss(I, gt1)
```

注意，这部分监督在当前版本中保持不变，没有被删除。

### 3.4 去噪监督 `loss3 = Lres + Lcons`

这一版将去噪监督改成 Zero-shot Noise2Noise 风格的两部分约束：

$$
\mathcal{L}_{n2n}
= \mathcal{L}_{res}
+ \mathcal{L}_{cons}
$$

其中第一项为交叉残差监督：

$$
\mathcal{L}_{res}
= \frac{1}{2}
\left(
\|X_1 - Y_2\|_2^2
+ \|X_2 - Y_1\|_2^2
\right)
$$

第二项为整图-子图一致性监督：

$$
\mathcal{L}_{cons}
= \frac{1}{2}
\left(
\|X_1 - \tilde{X}_1\|_2^2
+ \|X_2 - \tilde{X}_2\|_2^2
\right)
$$

因此：

$$
\mathcal{L}_{n2n}
= \frac{1}{2}
\left(
\|X_1 - Y_2\|_2^2
+ \|X_2 - Y_1\|_2^2
\right)
+ \frac{1}{2}
\left(
\|X_1 - \tilde{X}_1\|_2^2
+ \|X_2 - \tilde{X}_2\|_2^2
\right)
$$

代码对应：

```python
loss3_res = 0.5 * (mse_loss(X1, im2) + mse_loss(X2, im1))
loss3_cons = 0.5 * (mse_loss(X1, sub_x1) + mse_loss(X2, sub_x2))
loss3 = loss3_res + loss3_cons
```

其中：

- `Y1`, `Y2` 在代码中对应 `im1`, `im2`
- `X1`, `X2` 是对子图推理得到的去噪结果
- `\tilde{X}_1`, `\tilde{X}_2` 在代码中对应 `sub_x1`, `sub_x2`

注意，这里虽然借鉴了论文中的 `Lres + Lcons` 思想，但 `D_1, D_2` 仍然是本工程原有的 mask 子图采样方式。

### 3.5 增强正则损失 `loss4`

增强正则部分保持原来的设计：

$$
\mathcal{L}_{enh}
= \mathcal{L}_{exp}
+ 0.1 \cdot \mathcal{L}_{spa}
+ 0.1 \cdot \mathcal{L}_{tv}
+ 0.5 \cdot \mathcal{L}_{color}
$$

代码对应：

```python
loss4 = l_e(I1) \
      + 0.1 * torch.mean(l_spa(X1, I1)) \
      + 0.1 * l_tv(I1) \
      + 0.5 * torch.mean(l_color(I1))
```

其中：

- `\mathcal{L}_{exp}`：曝光控制
- `\mathcal{L}_{spa}`：空间结构保持
- `\mathcal{L}_{tv}`：总变分平滑
- `\mathcal{L}_{color}`：颜色一致性

## 4. 当前训练流程

训练时，单次迭代主要流程如下：

1. 对输入 `input` 生成两张子图 `im1` 和 `im2`
2. 分别前向得到：
   - `model(im1)`
   - `model(im2)`
   - `model(input)`
3. 从整图输出中再取出：
   - `sub_hv1`, `sub_hv2`
   - `sub_x1`, `sub_x2`
4. 分别计算：
   - HVI 域一致性损失 `loss1`
   - RGB 域一致性损失 `loss1_rgb`
   - HVI 分解恢复损失 `loss2`
   - 去噪损失 `loss3`
   - 增强正则 `loss4`
5. 最后按
   - `loss = loss1 + loss1_rgb + loss2 + loss3 * 500 + loss4`
   进行反向传播

## 5. 当前默认训练参数

`mymain4.py` 中当前默认参数如下：

```python
batchSize = 1
nEpochs = 400
snapshots = 1
start_iter = 1
lr = 5e-6
seed = 123
threads = 0
gamma = 0.5
light_patch = 64
```

默认路径设置：

```python
data_train = /data_nvme/zhh/data/lol-v2/LOL-v2/Real_captured/Train/Low/
data_val   = /data_nvme/zhh/data/lol-v2/LOL-v2/Real_captured/Test/Low/
label_dir  = /data_nvme/zhh/data/lol-v2/LOL-v2/Real_captured/Test/Normal/
save_folder = weights/full_loss/
logroot = logs/tiaocan_loss0.1
output_folder = results/
```

另外，代码里会强制：

```python
if opt.batchSize != 1:
    opt.batchSize = 1
```

因此当前这版默认就是单张训练。

## 6. TensorBoard 记录项

当前 `mymain4.py` 会记录以下训练标量：

- `train/total_loss`
- `train/loss1_hv`
- `train/loss1_rgb`
- `train/loss2_hvi`
- `train/loss3_Px500`
- `train/loss3_res`
- `train/loss3_cons`
- `train/loss4_reg`

因此如果后续要做消融，建议重点观察：

- `loss1_hv` 与 `loss1_rgb`
- `loss3_res` 与 `loss3_cons`
- 总体的 `train/total_loss`

## 7. 运行方式

当前训练入口为：

```bash
python mymain4.py
```

如果需要自定义路径，可以直接在命令行覆盖，例如：

```bash
python mymain4.py \
  --data_train /your/train/Low \
  --data_val /your/val/Low \
  --label_dir /your/val/Normal \
  --save_folder weights/your_exp/ \
  --logroot logs/your_exp
```

继续训练时可以使用：

```bash
python mymain4.py \
  --resume \
  --resume_path /path/to/epoch_k_full.pth
```

## 8. 当前版本的定位

这版可以概括为：

- HVI 主体增强框架保持不变
- `N_net` 改为噪声残差预测
- 去噪监督替换为 `Lres + Lcons`
- 在 RGB 域补充一项与 HVI 域同风格的一致性约束

注意，这一版不是对 Zero-shot Noise2Noise 论文的完整复现，而是把其监督思想嵌入到了当前低光增强框架中。

如果后续继续做实验，建议把下面几项分别单独消融：

- 去掉 `loss1_rgb`
- 去掉 `loss3_cons`
- 调整 `loss3 * 500` 的权重
- 对比 `x = input - residual` 与直接预测 `x` 的差异
