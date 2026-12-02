# RDNet 原版基线本地复现训练结果 (Baseline Reproduction)

> **对应论文**：*Reversible Decoupling Network for Single Image Reflection Removal* (CVPR 2025)  
> **配套优化改进训练仓库 (RDNetPro)**：[https://github.com/LSY2004cxks/RDNetPro-Optimized-Results](https://github.com/LSY2004cxks/RDNetPro-Optimized-Results)

---

## 一、实验复现环境与训练方法

- **实验硬件**：单卡 NVIDIA GeForce RTX 4090 (24 GB)
- **训练轮数**：`40 Epochs`（每轮 3,966 步，共计 **162,606 步**）
- **数据集配置**：`FusionDataset` 动态概率采样（共 7,932 对）：
  - `Real` (89 对)：采样比例 `0.2`
  - `Nature` (200 对)：采样比例 `0.2`
  - `VOC2012 合成集` (7,643 对)：采样比例 `0.6`
- **单卡显存适配方法**（见 [`autodl_patch_rdnet.py`](./autodl_patch_rdnet.py)）：
  - 为 `FocalNet-L` 主干启用激活梯度检查点（`use_checkpoint=True`），结合 4 列可逆子网 `ReverseFunction` 反向重计算，在数学等价零精度损失下将 3.10 亿参数模型压入 24GB 显存。
- **原版默认训练策略**（见 [`configs/train_rdnet_4090.yml`](./configs/train_rdnet_4090.yml)）：
  - 精度：`16-mixed`（无梯度裁剪 `gradient_clip_val: null`）
  - 优化器：`AdamW`（主干 `baseball_lr=1e-4`，其余参数 `other_lr=2e-4`，`weight_decay=0`）
  - 调度器：`MultiStepLR(milestones=[150, 300, 450], gamma=0.5)`
  - 损失函数：`MSELoss (1.0)` + `VGG19 PerceptualLoss (1.0)` + `GradientLoss (1.0)`

![原版复现训练流程](./assets/baseline_training_pipeline.png)

---

## 二、原版 40 轮本地复现结果与原论文对比

> **统计口径**：论文 Table 1 标准加权平均基于 `Real20 (20)`、`SIR2-Objects (200)`、`SIR2-PostCard (199)`、`SIR2-Wild (55)` 共 **474 张测试图像**加权计算。

| 测试集 (张数) | 原论文 Table 1 (多卡长训) | **本地原版复现 (40 Epochs)** | 差距与问题诊断 |
| :--- | :---: | :---: | :--- |
| **Real20** (20) | — | **22.6637 / 0.7897** | 强反光残留明显 |
| **SIR2-Objects** (200) | — | **26.1822 / 0.9066** | 表现中等稳定 |
| **SIR2-PostCard** (199) | — | **24.9170 / 0.8895** | 细密文字边缘发糊 |
| **SIR2-Wild** (55) | — | **26.6838 / 0.8980** | 室外场景较好 |
| **论文 Table 1 加权平均 (474)** | **26.65 / 0.917** | **25.56 / 0.894** | **较原论文低 1.09 dB / 0.023** |
| **Nature** (20，单列) | — | **22.2473 / 0.7964** | 透射与反射双流严重串扰 |
| **五测试集总平均** | — | **25.4266 / 0.8896** | 最优权重停留在 Epoch 2 (`25.4147 dB`) |

> 注：本地保存的最优检查点为 `best-epoch2-step12889-psnr25.4147.ckpt`（约 3.22 GB，因超出 GitHub 单文件体积限制未直接纳入 Git 树，完整训练与验证指标日志已归档于 [`logs/`](./logs/)）。

---

## 三、复现训练暴露的两大核心症结

![双流串扰实测诊断](./assets/baseline_crosstalk_diagnosis.png)

1. **Epoch 2 后连续 38 轮训练停滞**：`16-mixed` 无梯度裁剪引发半精度梯度溢出；且 `MultiStepLR [150, 300, 450]` 在 40 轮预算内学习率恒定不衰减。
2. **背景与反射双流严重串扰**：解码器两分支独立上采样零交互，导致深色背景残留低频白雾，而前景玩偶轮廓错误泄漏进反射流。

针对上述问题，我们在改进仓库 **[RDNetPro-Optimized-Results](https://github.com/LSY2004cxks/RDNetPro-Optimized-Results)** 中提出了结构、损失与训练调度的全方位优化，在相同 40 轮内达到 **26.84 dB / 0.922**，成功反超原论文！

---

## 四、仓库目录结构

- `configs/train_rdnet_4090.yml`：单卡 RTX 4090 原版 40 轮复现配置文件
- `autodl_patch_rdnet.py`：梯度检查点显存优化与新版 `timm`/`torchvision` 兼容补丁
- `logs/train_clean.log` & `logs/validation_highlights.log`：完整训练与五测试集验证日志记录
- `visualization_samples/`：五个标准测试集上的去反光与反射分离可视化样本
