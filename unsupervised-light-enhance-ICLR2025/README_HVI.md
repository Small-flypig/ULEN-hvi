# HVI Version: lformer3 + mymain3

本文档说明当前 HVI 版本网络的整体框架、前向流程和训练损失。对应代码主要在：

- `net/lformer3.py`: 网络结构、HVI 正反变换、光照增强和 HV 增强。
- `mymain3.py`: 训练流程、采样策略、损失组合和优化器。

## 1. 整体思想

原始 Retinex 版本主要学习光照层 `L` 和反射层 `R`，再用 `I = L_enhanced * R` 得到增强结果。当前 HVI 版本把颜色恢复部分从 RGB/Retinex 的反射层空间换到 HVI 空间中做：

1. 输入低光图像 `Y`。
2. 先经过 `N_net` 得到低光去噪/校正后的中间图 `X`。
3. 使用 `L_net` 从 `X` 预测光照图 `L`。
4. 不再直接使用 RGB 图像自身的 `V=max(R,G,B)` 作为 HVI 的亮度通道，而是把预测出来的 `L` 作为 HVI 的 `I` 通道，得到：

   $$
   (H_{low}, V_{low}, L) = \operatorname{HVI}(X, L)
   $$

5. `REF_net` 输入完整 HVI 信息 `(H_{low}, V_{low}, L)`，预测校正后的 HV 信息：

   $$
   (H_{en}, V_{en}) = \operatorname{REFNet}(H_{low}, V_{low}, L)
   $$

6. `L_enhance_net` 使用 TinyUNet 对光照图 `L` 做逐像素增强，得到增强光照 `L_{en}`。
7. 将增强后的 HV 和增强后的光照 `L_{en}` 拼成增强 HVI：

   $$
   \operatorname{HVI}_{en} = (H_{en}, V_{en}, L_{en})
   $$

8. 通过 HVI 反变换得到最终增强图像：

   $$
   I = \operatorname{PHVI}(H_{en}, V_{en}, L_{en})
   $$

整体上，`L_net` 负责预测光照，`L_enhance_net` 负责增强光照，`REF_net` 负责在 HVI 空间中校正颜色偏差。

## 2. 网络前向输出

`net/lformer3.py` 中 `forward()` 当前返回：

```python
return L, Len, hv_low, hv_enh, x, low_recon, gt1, gt1_hv, I
```

各符号含义：

- `L`: `L_net` 预测的低光光照图。
- `Len`: `L_enhance_net` 增强后的光照图，即 `L_{en}`。
- `hv_low`: 使用预测光照 `L` 分解得到的原始低光 HV 信息，即 `(H_{low}, V_{low})`。
- `hv_enh`: `REF_net` 输出的增强 HV 信息，即 `(H_{en}, V_{en})`。
- `x`: `N_net` 输出的中间图，记作 `X`。
- `low_recon`: 使用 `(hv_low, L)` 反变换重建出来的低光图。
- `gt1`: 根据 Retinex 先验构造的理想光照条件下 RGB 先验。
- `gt1_hv`: `gt1` 在增强光照 `Len` 条件下分解出的 HV 先验。
- `I`: 最终增强图像。

`low_recon` 对应 HVI 分解后的低光重建结果，用于约束预测光照 `L` 和分解得到的 `hv_low` 能够还原中间图 `X`。完整框架中保留这个重建监督；做消融实验时可以单独关闭该项。

## 3. HVI 分解与还原

给定 RGB 图像 `X`，先计算 hue 和 saturation：

$$
h = \operatorname{Hue}(X), \quad s = \operatorname{Sat}(X)
$$

当前版本使用网络预测的光照图 `L` 作为 HVI 的亮度通道，而不是直接使用 RGB 的最大通道值。定义可学习参数：

$$
k = \texttt{density\_k}
$$

颜色敏感函数为：

$$
C(L) = \left(\sin\left(\frac{\pi L}{2}\right) + \epsilon\right)^k
$$

HVI 分解为：

$$
H = C(L) \cdot s \cdot \cos(2\pi h)
$$

$$
V = C(L) \cdot s \cdot \sin(2\pi h)
$$

$$
\operatorname{HVI}(X, L) = (H, V, L)
$$

其中：

- `h`: 色相，范围约为 `[0, 1]`。
- `s`: 饱和度，范围约为 `[0, 1]`。
- `L`: 网络预测的光照图。
- `H, V`: HVI 空间中的颜色信息。
- `k`: HVI 变换中的可学习密度参数。
- `epsilon`: 防止除零和数值不稳定的小常数。

反变换 `PHVI` 根据 `(H, V, I)` 恢复 hue、saturation 和 value，再转换回 RGB。当前最终增强图像为：

$$
I = \operatorname{PHVI}(H_{en}, V_{en}, L_{en})
$$

## 4. 光照增强

`L_enhance_net` 使用 TinyUNet 从光照图 `L` 预测逐像素增强参数：

$$
\{r_0, r_1, \ldots, r_F\} = \operatorname{TinyUNet}(L)
$$

当前代码中 `F = 5`，所以一共预测 `6` 个参数图。增强公式为：

$$
x \leftarrow x + r_j \cdot (x^2 - x)
$$

该过程执行 5 轮，每轮依次使用 `j = 0, 1, ..., F`：

$$
L_{en} = \operatorname{Enhance}(L)
$$

其中：

- `x`: 当前光照图，初始值为 `L`。
- `r_j`: TinyUNet 预测的第 `j` 个逐像素增强参数图。
- `L_en`: 最终增强后的光照图。

TinyUNet 的卷积权重初始化为：

$$
W \sim \mathcal{N}(0, 0.04^2)
$$

代码中对应：

```python
m.weight.data.normal_(0.0, 0.04)
```

## 5. Retinex 先验 gt1

根据 Retinex 原理，理想光照条件下的反射/颜色先验可以由：

$$
R = \frac{I_{low}}{L}
$$

得到。当前代码中使用 `N_net` 输出的中间图 `X` 和预测光照 `L` 构造：

$$
G = \operatorname{stopgrad}\left(
\operatorname{clip}\left(\frac{X}{L + \epsilon}, 0, 1\right)
\right)
$$

代码里 `G` 对应 `gt1`。然后把 `gt1` 和增强光照 `L_en` 再分解到 HVI 空间，得到 HV 先验：

$$
(H_G, V_G, L_{en}) =
\operatorname{stopgrad}\left(\operatorname{HVI}(G, L_{en})\right)
$$

代码里 `(H_G, V_G)` 对应 `gt1_hv`。

这里使用 `stopgrad` 是为了让 `gt1 = X/L` 以及由它得到的 `gt1_hv` 只作为伪标签，不通过伪标签分支向 `X`、`L`、`L_en` 或 HVI 变换参数反传梯度，只用来监督最终输出和 HV 恢复结果。

## 6. 训练损失

完整 HVI 框架的训练总损失为：

$$
\mathcal{L}_{total}
= \mathcal{L}_{hv}
+ \mathcal{L}_{hvi}
+ 500 \cdot \mathcal{L}_{p}
+ \mathcal{L}_{enh}
$$

### 6.1 HV 一致性损失

训练时从同一张低光图生成两个子图 `Y_1` 和 `Y_2`。其中 `Y_2` 会经过随机 gamma 校正。模型分别得到：

$$
HV_1 = \operatorname{REFNet}(\operatorname{HVI}(X_1, L_1))
$$

$$
HV_2 = \operatorname{REFNet}(\operatorname{HVI}(X_2, L_2))
$$

同时，对完整输入 `Y` 得到 `HV_3`，再按同样 mask 下采样得到 `S_1(HV_3)` 和 `S_2(HV_3)`。当前损失为：

$$
\mathcal{L}_{hv}
= \operatorname{MSE}(HV_1, HV_2)
+ 0.5 \cdot \operatorname{MSE}(HV_1 -D_1(HV_3) ,\  HV_2- D_2(HV_3))
$$

其中：

- `HV_1`, `HV_2`: 两个子图对应的增强 HV 输出。
- `HV_3`: 完整输入对应的增强 HV 输出。
- `S_1`, `S_2`: 使用训练 mask 生成子图的下采样操作。
- `MSE(a,b)`: 均方误差。

这个损失用于约束不同子图和不同亮度扰动下的 HV 表达保持一致。

### 6.2 HVI 分解/还原监督损失

HVI 分解/还原监督为：

$$
\mathcal{L}_{hvi}
= \mathcal{L}_{recon}
+ \mathcal{L}_{light}
+ \mathcal{L}_{hv\_prior}
+ \mathcal{L}_{rgb\_prior}
$$

低光 HVI 重建监督：

$$
\mathcal{L}_{recon}
= \operatorname{MSE}(\operatorname{PHVI}(HV_{low}, L), X)
$$

光照监督：

$$
\mathcal{L}_{light}
= \operatorname{MSE}(L_1, \max_c(Y_1))
+ \operatorname{TV}(L_1)
$$

HV 先验监督：

$$
\mathcal{L}_{hv\_prior}
= \operatorname{MSE}(HV_1, HV_G)
$$

RGB 先验监督：

$$
\mathcal{L}_{rgb\_prior}
= \operatorname{MSE}(I_1, G)
$$

其中：

- `Y_1`: 第一个子图输入。
- `L_1`: `Y_1` 对应的预测光照图。
- `max_c(Y_1)`: `Y_1` 在 RGB 通道上的最大值图。
- `HV_1`: `Y_1` 对应的增强 HV 输出。
- `G`: `gt1`，即 `stopgrad(clip(X_1/(L_1+epsilon), 0, 1))`。
- `HV_G`: `gt1_hv`，即 `G` 在 `L_en` 条件下得到的 HV 先验。
- `I_1`: 最终增强 RGB 输出。
- `TV(L_1)`: 光照平滑正则。
- `HV_low`: 使用 `X` 和预测光照 `L` 分解得到的低光 HV 信息。

消融实验中可以将 `L_recon` 关闭，用来验证低光 HVI 重建监督对结果的影响。

### 6.3 中间图保持损失

`N_net` 输出的中间图 `X_1` 被约束接近输入子图 `Y_1`：

$$
\mathcal{L}_{p}
= \operatorname{MSE}(Y_1, X_1)
$$

总损失中该项权重为 `500`：

$$
500 \cdot \mathcal{L}_{p}
$$

### 6.4 增强图像正则损失

最终增强图像 `I_1` 还使用 Zero-DCE 风格的增强约束：

$$
\mathcal{L}_{enh}
= \mathcal{L}_{exp}(I_1)
+ 0.1 \cdot \mathcal{L}_{spa}(X_1, I_1)
+ 0.1 \cdot \mathcal{L}_{tv}(I_1)
+ 0.5 \cdot \mathcal{L}_{color}(I_1)
$$

曝光损失：

$$
\mathcal{L}_{exp}(I)
= \frac{1}{N_p}\sum_p
\left(\operatorname{AvgPool}_p(\operatorname{mean}_c(I)) - E\right)^2
$$

当前 `E = 0.50`，patch size 由 `--light_patch` 指定，当前训练命令中为 `64`。

空间一致性损失：

$$
\mathcal{L}_{spa}(X, I)
= \frac{1}{|\Omega|}\sum_{q \in \Omega}\sum_{d \in \{l,r,u,d\}}
\left(D_d(X)_q - D_d(I)_q\right)^2
$$

其中 `D_d` 表示左右上下四个方向的局部梯度算子。

TV 损失：

$$
\mathcal{L}_{tv}(I)
= \frac{2}{B}
\left(
\frac{\sum (I_{i+1,j} - I_{i,j})^2}{N_h}
+
\frac{\sum (I_{i,j+1} - I_{i,j})^2}{N_w}
\right)
$$

颜色一致性损失：

$$
\mathcal{L}_{color}(I)
= \sqrt{
(\mu_r-\mu_g)^4
+(\mu_r-\mu_b)^4
+(\mu_b-\mu_g)^4
}
$$

其中：

- `I`: 最终增强图像。
- `X`: `N_net` 输出的中间图。
- `E`: 目标曝光均值。
- `B`: batch size。
- `N_h`, `N_w`: 高度和宽度方向上的归一化像素数量。
- `mu_r`, `mu_g`, `mu_b`: 图像三个颜色通道的空间均值。

## 7. 优化器参数范围

当前优化器写法为：

```python
optimizer = optim.Adam(model.parameters(), lr=opt.lr, betas=(0.9, 0.999), eps=1e-8)
```

因此 `model` 中注册到 `self` 上的所有可学习参数都会进入优化器，包括：

- `L_net`
- `N_net`
- `illp`
- `REF_net`
- `L_enhance_net`
- `hvi.density_k`

也就是说，HVI 变换中的可学习参数 `density_k` 当前会被训练。

## 8. 当前训练命令

当前 HVI 版本训练命令为：

```bash
conda activate RR
CUDA_VISIBLE_DEVICES=3 python mymain3.py \
  --save_folder weights/myU3D_noise_hvi/ \
  --logroot logs/myU3D_dark_noise_hvi \
  --data_train /data_share/zhh/ULEN/data/train/low/ \
  --data_val /data_share/zhh/ULEN/data/test/low/ \
  --label_dir /data_share/zhh/ULEN/data/test/high/ \
  --light_patch 64 \
  --lr 5e-6
```
