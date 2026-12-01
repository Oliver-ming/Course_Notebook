# 第9周：目标检测与图像分割 (Object Detection and Image Segmentation)

- **课程**：HKUST(GZ) AIAA 3201: Introduction to Computer Vision
- **对应教材/讲义**：`PDF/AIAA3201-week9.pdf`（共 149 页，Instructor: Hao Wang）
- **前置衔接**：第 8 周序列建模与注意力机制（RNN Image Captioning、Soft/Hard Attention、Self-Attention $Q/K/V$、Positional Encoding、Transformer Encoder/Decoder）——本讲将 Transformer 进一步引入目标检测（DETR）与通用分割大模型（SAM）。
- **本章核心脉络**：
  1. **视觉任务全景分类**：从无空间范围的图像分类（Image Classification），走向像素级密集预测的语义分割（Semantic Segmentation）、定位多目标的目标检测（Object Detection），以及兼顾个体区分与像素掩码的实例分割（Instance Segmentation）。
  2. **语义分割（Semantic Segmentation）**：滑动窗口瓶颈 $\to$ 全卷积网络（FCN）$\to$ 池化/反池化（Unpooling / Max Unpooling）与可学习上采样（转置卷积 Transposed Convolution）$\to$ U-Net 对称编解码与跳跃连接（Skip Connection）$\to$ 评估指标（IoU / mIoU / Dice）。
  3. **目标检测（Object Detection）**：单目标回归与多任务损失 $\to$ 两阶段范式演进（R-CNN $\to$ Fast R-CNN + RoI Pooling $\to$ Faster R-CNN + RPN + Anchors）$\to$ 单阶段范式（YOLO / SSD / RetinaNet）$\to$ Transformer 端到端集合预测（DETR + 匈牙利匹配）$\to$ 后处理（NMS）与评估（AP / mAP）。
  4. **实例分割（Instance Segmentation）**：Mask R-CNN（并行掩码分支 + 类别解耦）与 **RoI Align**（双线性插值消除量化对齐误差）。
  5. **可视化与可解释性（Visualization & Understanding）**：首层卷积核可视化 $\to$ 反向传播显著图（Saliency Maps）$\to$ 类激活映射（CAM）与梯度加权类激活映射（Grad-CAM）$\to$ ViT 特征可视化。
  6. **基础模型与可提示分割（Foundation Models & Promptable Segmentation）**：SAM（Segment Anything Model）三组件架构（MAE 预训练 ViT 图像编码器 + 轻量级 Prompt Encoder + 歧义感知 Mask Decoder）与 Model-in-the-Loop 数据引擎（SA-1B）。
- **考纲与考点地图（AIAA 3201 Final Exam 映射）**：
  - **真题直击（Final Exam Part I Q6）**：直接考察 **Semantic Segmentation vs. Instance Segmentation** 的核心区别（是否区分同类别的不同个体实例、输出数据结构与典型架构）。
  - **高频计算题点**：转置卷积 / U-Net 特征图尺寸与裁剪量推导；IoU、NMS 筛选过程与 AP / mAP 精确计算；RoI Pooling 与 RoI Align 双线性插值数值计算；CAM 与 Grad-CAM 通道权重推导。
  - **高频概念与设计题点**：R-CNN 系列演进瓶颈消除逻辑（2k 次前向 $\to$ 共享卷积特征 $\to$ RPN 取代 Selective Search）；单阶段 vs. 两阶段检测器权衡；DETR 为什么不需要 Anchor 和 NMS；SAM 如何处理提示歧义（3 个掩码输出 + 最小损失回传）。

---

## 核心知识精讲

### 1. 计算机视觉核心任务全景 (Computer Vision Tasks Taxonomy)

#### 直觉与动机 (Why)
计算机视觉任务可以根据**预测粒度（Granularity）**与**是否区分个体（Instance Awareness）**进行系统划分。理解这些任务的本质差异，是选择网络架构、损失函数与评估指标的前提（**直接对应期末真题 Part I Q6**）。

#### 数学定义与对比
设输入图像为 $I \in \mathbb{R}^{3 \times H \times W}$，预设语义类别集合为 $\mathcal{C} = \{1, 2, \dots, C\}$：

| 任务类型 | 输出形式 | 是否提供空间位置 | 是否区分同类不同个体 | 典型代表模型 |
| :--- | :--- | :---: | :---: | :--- |
| **图像分类 (Image Classification)** | 单个类别标签 $y \in \mathcal{C}$ 或概率分布 $p \in \Delta^{C-1}$ | 否（无空间范围） | 否 | AlexNet, VGG, ResNet, ViT |
| **语义分割 (Semantic Segmentation)** | 逐像素类别标签图 $Y \in \mathcal{C}^{H \times W}$ | 是（像素级） | **否**（同类像素合并，如两只狗共享同一掩码标签） | FCN, U-Net, DeepLab |
| **目标检测 (Object Detection)** | 变长集合 $\{(c_i, b_i)\}_{i=1}^{M}$，其中 $b_i = (x_i, y_i, w_i, h_i)$ | 是（边界框 Bounding Box） | **是**（每个实例输出独立 BBox） | Faster R-CNN, YOLO, SSD, DETR |
| **实例分割 (Instance Segmentation)** | 变长集合 $\{(c_i, b_i, M_i)\}_{i=1}^{M}$，其中 $M_i \in \{0,1\}^{H \times W}$ | 是（像素级掩码） | **是**（为每个前景实例生成独立像素掩码，不覆盖背景 stuff） | Mask R-CNN |
| **全景分割 (Panoptic Segmentation)** | 每个像素分配 $(\text{class } c, \text{instance ID } id)$ | 是（像素级全覆盖） | **是**（"things" 区分实例，"stuff" 仅标类别） | Panoptic FPN, Mask2Former |

> [!IMPORTANT]
> **真题/考点链接（Final Exam Part I Q6）**：
> - **Semantic Segmentation** 只关心“每个像素属于什么类别”（*No objects, just pixels*），图中两只紧挨着的狗在语义分割输出中会连成一片相同的 `DOG` 区域，无法数出有几只狗。
> - **Instance Segmentation** 既需要像素级掩码，又需要区分同类别的不同实体（*Multiple objects + pixel masks*），能够分别标出 `DOG #1` 和 `DOG #2`。

---

### 2. 语义分割 (Semantic Segmentation)

#### 2.1 从滑动窗口到全卷积网络 (Sliding Window $\to$ FCN)

- **直觉与动机 (Why)**：
  - **早期滑动窗口（Sliding Window, Farabet et al. 2013）**：围绕每个像素裁剪固定大小的图像块（Patch），送入 CNN 预测中心像素类别。**致命缺陷**：(1) 相邻像素的 Patch 高度重叠，却无法复用卷积特征，计算量高达 $O(HW \cdot \text{Cost}_{\text{CNN}})$；(2) Patch 过小时缺乏全局上下文（Context），难以判断局部纹理属于什么物体。
  - **无下采样的全卷积（Pure Conv without Downsampling）**：直接对整图做等分辨率卷积至输出 $C \times H \times W$，再逐像素 $\arg\max$。**缺陷**：高分辨率特征图贯穿全网导致显存与 FLOPs 爆炸，且有效感受野（Receptive Field）增长缓慢。
  - **全卷积网络（FCN, Long et al. CVPR 2015；DeconvNet, Noh et al. ICCV 2015）**：采用**编码器-解码器（Downsampling + Upsampling）**结构——先通过池化或步长卷积降低空间分辨率以扩大感受野、提取高层语义，再在网络内部通过上采样恢复至原始分辨率 $H \times W$。

#### 2.2 网络内上采样 (In-Network Upsampling)

讲义第 25–37 页详细对比了非参数化反池化与可学习转置卷积：

1. **非参数化反池化 (Unpooling)**：
   - **Nearest Neighbor (NN)**：将 $1 \times 1$ 元素复制填充到 $2 \times 2$ 区域（块状平滑，易产生锯齿）。
   - **Bed of Nails（钉床法）**：将输入值放入输出区域的左上角（或固定位置），其余位置填 $0$。
   - **Max Unpooling（最大反池化）**：与编码器中对应的 **Max Pooling** 成对使用，池化时记录最大值所在的精确位置索引（Argmax Indices），上采样时将特征值放回原最大值位置，其余填 $0$。保留了高频空间边缘信息，且无需额外参数。

2. **可学习上采样：转置卷积 (Transposed Convolution)**（常被误称为“反卷积 Deconvolution”）：
   - **直觉与动机 (Why)**：普通步长卷积（如 $3 \times 3, s=2, p=1$）将 $4 \times 4$ 降采样为 $2 \times 2$（输入移动 2 像素对应输出移动 1 像素）；**转置卷积**恰好相反，将 $2 \times 2$ 上采样为 $4 \times 4$——输入中的**每个标量作为卷积核的权重**，将加权后的 $k \times k$ 卷积核铺在输出特征图上，**步长 $s$ 决定输出中相邻核的移动距离**，重叠区域**直接相加（Sum）**。
   - **数学定义与尺寸推导 (LaTeX)**：
     设输入尺寸为 $H_{\text{in}}$，卷积核大小为 $k$，步长为 $s$，填充为 $p$，输出填充为 $p_{\text{out}} \in [0, s-1]$（用于消除整除歧义），则转置卷积输出尺寸为：
     $$H_{\text{out}} = (H_{\text{in}} - 1) \cdot s - 2p + k + p_{\text{out}}$$
     *矩阵视角*：若将普通卷积写成稀疏Toeplitz矩阵乘法 $y = C x$（其中 $C \in \mathbb{R}^{N_{\text{out}} \times N_{\text{in}}}$），则转置卷积的前向传播等价于乘以转置矩阵 $C^\top$（权重独立学习，不共享 $C$ 的数值）：$\hat{x} = C^\top y$。这也是“Transposed Convolution”名称的由来。
   - **1D 示例（讲义第 37 页）**：输入 $[a, b]$（$I=2$），滤波器 $[x, y, z]$（$K=3$），步长 $s=2, p=0$：
     - $a$ 乘以滤波器置于位置 $[0, 1, 2]$：$[ax, ay, az]$；
     - $b$ 乘以滤波器右移 $s=2$ 置于位置 $[2, 3, 4]$：$[bx, by, bz]$；
     - 重叠位置（索引 2）相加，输出长度为 $(2-1)\times 2 + 3 = 5$：$[ax,\; ay,\; az+bx,\; by,\; bz]$。
   - **边界情况与缺陷 (Edge Cases & Pitfalls)**：
     - **棋盘格伪影 (Checkerboard Artifacts)**：当卷积核大小 $k$ 不能被步长 $s$ 整除时（例如 $k=3, s=2$），输出像素被滤波器覆盖的次数不均匀（有的位置叠加 2 次，有的仅 1 次），导致周期性网格伪影。**工程缓解方案**：改用“双线性插值/最近邻上采样 + 普通 $3 \times 3, s=1$ 卷积”，或保证 $k$ 可被 $s$ 整除（如 U-Net 中使用 `up-conv 2x2`，$s=2$）。

#### 2.3 U-Net 架构与跳跃连接 (Ronneberger et al., 2015)

- **直觉与动机 (Why)**：编码器经过多次下采样后，虽然富含语义信息（“是什么”），但丢失了精细的空间边界（“在哪里”）。U-Net 通过**对称 U 型编码器-解码器**与**跳跃连接（Skip Connections）**，将编码器浅层高分辨率特征直接拼接到解码器对应层，实现语义与细节的融合。
- **架构细节（讲义第 39 页原图参数）**：
  - **收缩路径（Contracting Path）**：每级包含两次 $3 \times 3$ **Valid 卷积（无填充 $p=0$）+ ReLU**，接 $2 \times 2$ Max Pooling（$s=2$），通道数翻倍（$1 \to 64 \to 128 \to 256 \to 512 \to 1024$）。空间尺寸变化：$572^2 \to 570^2 \to 568^2 \xrightarrow{\text{pool}} 284^2 \to \dots \to 28^2$。
  - **扩张路径（Expansive Path）**：每级先做 $2 \times 2$ **Up-conv（转置卷积，$s=2$）**使特征图尺寸翻倍、通道数减半，再与编码器对应层特征图在通道维度拼接（Concatenation），随后接两次 $3 \times 3$ Valid 卷积 + ReLU。最终用 $1 \times 1$ 卷积将通道数映射为类别数 $C$（如 $388^2 \times 2$）。
  - **为什么需要“Copy and Crop”？**：由于使用 Valid 卷积（$p=0$），每次 $3 \times 3$ 卷积边长减少 2，导致编码器特征图比解码器上采样后的特征图**更大**（例如最顶层编码器输出为 $568 \times 568$，而解码器上采样后为 $392 \times 392$），因此必须对编码器特征图进行**中心裁剪（Center Crop）**后再拼接；输出尺寸 $388 \times 388$ 也小于输入 $572 \times 572$。

#### 2.4 语义分割评估指标 (Evaluation Metrics)

设第 $c$ 类的预测像素集合为 $P_c$，真实标注（Ground Truth）像素集合为 $G_c$，对应混淆矩阵中 $TP_c = |P_c \cap G_c|$，$FP_c = |P_c \setminus G_c|$，$FN_c = |G_c \setminus P_c|$：

1. **Pixel Accuracy (PA)**：所有分类正确像素占总像素的比例 $\frac{\sum_c TP_c}{\sum_c (TP_c + FP_c)}$。**陷阱**：当背景占比极大（如 95% 背景 + 5% 前景）时，全预测为背景也能获得 95% PA，极易产生误导。
2. **Intersection over Union (IoU / Jaccard Index)** 与 **mIoU**：
   $$\text{IoU}_c = \frac{|P_c \cap G_c|}{|P_c \cup G_c|} = \frac{TP_c}{TP_c + FP_c + FN_c}, \qquad \text{mIoU} = \frac{1}{C} \sum_{c=1}^{C} \text{IoU}_c$$
   **性质**：对类别不平衡鲁棒，同时惩罚假阳性（FP）和假阴性（FN），是语义分割最核心的标准指标。
3. **Dice Coefficient (F1 Score)**：医学图像分割（如 U-Net）中最常用，常直接作为 Dice Loss（$1 - \text{Dice}$）训练：
   $$\text{Dice}_c = \frac{2 |P_c \cap G_c|}{|P_c| + |G_c|} = \frac{2 TP_c}{2 TP_c + FP_c + FN_c} = \frac{2 \cdot \text{IoU}_c}{1 + \text{IoU}_c}$$

---

### 3. 目标检测 (Object Detection)

#### 3.1 问题本质与早期瓶颈
- **单目标定位（Classification + Localization）**：将定位视为回归问题。在 Backbone 提取的 4096 维特征后接双分支头——分类头（FC $\to C$ 维 + Softmax Loss）与回归头（FC $\to 4$ 维 $(x, y, w, h)$ + $L_2$ Loss），通过**多任务损失（Multitask Loss）**联合优化。
- **多目标检测的难点**：每张图像包含的目标数量 $M$ 不固定，输出维度可变。若用传统滑动窗口遍历所有位置、尺度与长宽比，需要运行数十万次 CNN 前向传播，计算代价不可接受。
- **区域建议（Region Proposals, Selective Search, Uijlings et al. 2013）**：基于底层颜色/纹理/边缘聚类的启发式算法，在 CPU 上数秒内生成约 **2000 个**可能包含物体的“团块（Blobby）”候选框（RoI）。

#### 3.2 两阶段检测器演进：R-CNN $\to$ Fast R-CNN $\to$ Faster R-CNN

1. **R-CNN（"Slow" R-CNN, Girshick et al. CVPR 2014）**：
   - **流程**：输入图像 $\xrightarrow{\text{Selective Search}}$ 提取 ~2000 个 RoI $\to$ 将每个 RoI **Warp（缩放变形）**至 $224 \times 224$ $\to$ **独立运行 ~2000 次** ImageNet 预训练 CNN 提取特征 $\to$ 对每个类别训练线性 **SVM** 分类 + 边界框回归器（预测偏移量 $(dx, dy, dw, dh)$）。
   - **瓶颈**：~2000 个高度重叠的 RoI 独立前向传播，没有任何特征共享，单图推理需数十秒；且多阶段训练（CNN、SVM、BBox Regressor 分开训练）非端到端，占用巨大磁盘缓存。

2. **Fast R-CNN（Girshick ICCV 2015）**：
   - **核心改进**：**“先卷积，再裁剪”（Share Backbone Computation）**。整张图像仅通过一次 Backbone CNN（AlexNet / VGG / ResNet）得到 `conv5` 特征图；将 Selective Search 得到的 RoI 投影到特征图上，通过 **RoI Pooling** 裁剪并调整为固定空间尺寸（如 $7 \times 7$），再送入共享的轻量级 Per-Region Network（FC 层），并行输出 Softmax 分类概率与边界框偏移量。
   - **遗留瓶颈**：训练与推理速度大幅提升，但候选框生成仍依赖运行在 CPU 上的外部算法 **Selective Search**（成为整个系统的主要耗时瓶颈，约 2s/图）。

3. **Faster R-CNN（Ren et al. NeurIPS 2015）**：
   - **核心创新**：引入 **区域建议网络（Region Proposal Network, RPN）**，与 Fast R-CNN 检测头**共享同一套 Backbone 卷积特征**，彻底取代 Selective Search，将候选框生成耗时降至 ~10ms。
   - **RPN 工作机制（讲义第 73–79 页）**：
     - 设输入图像为 $3 \times 640 \times 480$，Backbone 输出特征图为 $512 \times 20 \times 15$（总步长 $S=32$）。
     - 在特征图的每个空间位置 $(i, j)$ 预先定义 $K$ 个不同尺度（Scale）与长宽比（Aspect Ratio）的基准框，称为 **Anchor Boxes（锚框）**（原论文常用 3 尺度 $\times$ 3 比例 $\implies K=9$）。
     - RPN 使用滑动卷积核对每个位置输出两路预测：
       1. **Objectness 分类分支**：预测 $K \times 20 \times 15$（或使用 2 类 Softmax 时为 $2K \times 20 \times 15$）个分数，判断对应 Anchor 是否包含前景物体（类别无关 Class-agnostic）。
       2. **Box Transforms 回归分支**：预测 $4K \times 20 \times 15$ 个偏移量 $(d_x, d_y, d_w, d_h)$，将 Anchor 精修为更贴合真实目标的 Proposal。
     - **边界框参数化（Bounding Box Parameterization）**：设 Anchor 为 $(p_x, p_y, p_w, p_h)$，预测变换为 $(d_x, d_y, d_w, d_h)$，则变换后的预测框 $(\hat{g}_x, \hat{g}_y, \hat{g}_w, \hat{g}_h)$ 为：
       $$\hat{g}_x = p_x + p_w d_x, \quad \hat{g}_y = p_y + p_h d_y, \quad \hat{g}_w = p_w \exp(d_w), \quad \hat{g}_h = p_h \exp(d_h)$$
       *(注：采用指数 $\exp$ 保证预测宽高恒为正数，且对尺度具有对数不变性。)*
     - **筛选与送入二阶段**：将所有 $K \times 20 \times 15$ 个候选框按 Objectness 分数排序，经 NMS 去重后取 Top ~300 个（或训练期 2000 个）作为 Proposals，送入 RoI Pooling + 分类/回归头。

#### 3.3 单阶段检测器 (Single-Stage Detectors: YOLO / SSD / RetinaNet)

- **直觉与动机 (Why)**：取消两阶段中的 RPN 候选框提取与 RoI Pooling 步骤，直接在特征图网格上**一步到位（One-Shot）**完成类别特定（Category-specific）的分类与边界框回归，换取极高的推理速度（实时检测）。
- **YOLO 原理与输出张量（讲义第 80–87 页）**：
  - 将输入图像划分为 $S \times S$ 网格（如 $7 \times 7$）。物体中心落入哪个网格单元（Grid Cell），就由该单元负责预测该物体。
  - 每个网格单元预设 $B$ 个基准框（Base Boxes），每个框预测 5 个数值：$(d_x, d_y, d_w, d_h, \text{confidence})$，其中 $\text{confidence} = P(\text{Object}) \times \text{IoU}_{\text{pred}}^{\text{truth}}$；同时每个网格单元预测 $C$ 个类别的条件概率 $P(\text{Class}_c \mid \text{Object})$（讲义第 80 页写法为共 $S \times S \times (5B + C)$，若类条件与框解耦则是 $5B + C$，而在 Anchor-based 变体中每个 Anchor 预测 $5+C$）。
  - **两阶段 vs. 单阶段核心权衡**：
    - **两阶段（Faster R-CNN）**：RPN 先过滤掉大量背景（Negative Proposals），二阶段面对的正负样本相对均衡，对**小目标**与**精确定位**通常精度更高，但推理延迟较高。
    - **单阶段（YOLO / SSD）**：直接在全图密集网格上同时预测数千至数万个框，速度极快（实时），但面临严重的**正负样本极度不平衡**（绝大多数网格为背景，易淹没前景梯度）与小目标漏检问题（RetinaNet 通过 **Focal Loss** $\text{FL}(p_t) = -(1-p_t)^\gamma \log(p_t)$ 降低易分背景样本权重来解决该问题）。

#### 3.4 非极大值抑制 (NMS) 与检测评估 (AP / mAP)

1. **非极大值抑制 (Non-Maximum Suppression, NMS)**：
   - **动机**：检测器常在同一目标周围产生多个高度重叠的冗余预测框，需保留置信度最高者并抑制其余冗余框。
   - **算法步骤（按类别独立执行 Class-wise）**：
     1. 过滤掉置信度低于设定阈值（如 $0.05$）的预测框；
     2. 将剩余候选框按置信度**降序排列**，初始化保留集合 $\mathcal{K} = \emptyset$；
     3. 取出当前置信度最高的框 $b^*$ 加入 $\mathcal{K}$；
     4. 计算 $b^*$ 与剩余所有框 $b_i$ 的 $\text{IoU}(b^*, b_i)$，**删除所有 $\text{IoU}(b^*, b_i) \ge \tau_{\text{NMS}}$**（常用 $\tau_{\text{NMS}} = 0.5$ 或 $0.7$）的框；
     5. 重复步骤 3–4 直至候选列表为空。
   - **边界缺陷 (Edge Case)**：当两个同类真实目标**高度遮挡/紧密重叠**（真实框 IoU 本身就 $> \tau_{\text{NMS}}$）时，标准 NMS 会错误地将置信度较低的那个真实目标抑制掉（导致召回率下降）。改进方法如 Soft-NMS（衰减分数而非硬删除）。

2. **Precision-Recall 曲线与 AP / mAP**：
   - 将某一类别的所有预测框按置信度降序排列，依次与 Ground Truth（GT）做贪心匹配（$\text{IoU} \ge \tau_{\text{eval}}$，如 PASCAL VOC 取 $0.5$）：
     - 若某 GT 尚未被匹配且 $\text{IoU} \ge \tau_{\text{eval}}$，记为 **TP** 并标记该 GT 已被匹配；
     - **关键陷阱**：若同一个 GT 被第二个高分框再次匹配（重复检测），该预测框必须记为 **FP**（每个 GT 最多匹配 1 个预测框）！
   - 累积计算每一步的查准率 $P = \frac{TP}{TP + FP}$ 与查全率 $R = \frac{TP}{N_{\text{GT}}}$。
   - **插值 Precision-Recall 曲线**：为消除锯齿抖动，定义单调包络 $P_{\text{interp}}(R) = \max_{\tilde{R} \ge R} P(\tilde{R})$。
   - **AP 计算**：
     - **VOC 2007 11-point AP**：$\text{AP}_{11} = \frac{1}{11} \sum_{R \in \{0, 0.1, \dots, 1.0\}} P_{\text{interp}}(R)$。
     - **All-point AP (VOC 2010+ / COCO 单阈值)**：精确计算包络曲线下面积 $\text{AP} = \sum_{n} (R_n - R_{n-1}) P_{\text{interp}}(R_n)$。
   - **mAP (mean Average Precision)**：对所有 $C$ 个类别的 AP 取算术平均：$\text{mAP} = \frac{1}{C} \sum_{c=1}^{C} \text{AP}_c$。（COCO 评估标准进一步在 $\tau \in [0.50:0.05:0.95]$ 共 10 个 IoU 阈值上取平均，记作 $\text{mAP}_{@[0.5:0.95]}$。）

#### 3.5 基于 Transformer 的目标检测：DETR (Carion et al., ECCV 2020)

- **直觉与动机 (Why)**：传统检测器依赖大量手工设计的先验组件（Anchor 尺寸/比例、正负样本 IoU 阈值、NMS 后处理），且 CNN 局部感受野限制了全局上下文推理。**DETR（DEtection TRansformer）** 将目标检测重新建模为**直接集合预测（Direct Set Prediction）**问题，实现真正的端到端训练，**无需 Anchor，也无需 NMS**。
- **核心架构（讲义第 88–94 页）**：
  1. **CNN Backbone**：提取空间特征图，展平为序列并加上 **2D Positional Encoding**（位置编码）。
  2. **Transformer Encoder**：通过全局自注意力（Self-Attention）建模全图各区域之间的长距离关系。
  3. **Transformer Decoder**：输入 $N$ 个可学习的 **Object Queries**（例如 $N=100$，固定上限），通过 Cross-Attention 从 Encoder 特征中聚合目标信息，并通过 Queries 间的 Self-Attention 互相沟通以**避免重复预测同一个物体**（这是无需 NMS 的关键原因！）。
  4. **FFN 预测头**：并行输出 $N$ 个预测 $(c_i, b_i)$，其中类别包含特殊的 `no object (∅)` 背景类。
- **二分图匹配（Hungarian Matching）**：训练时，利用**匈牙利算法**在 $N$ 个预测与 $M$ 个 GT（补 $\varnothing$ 至 $N$ 个）之间寻找代价最小的一一双射匹配 $\hat{\sigma} = \arg\min_{\sigma \in \mathfrak{S}_N} \sum_{i=1}^N \mathcal{L}_{\text{match}}(y_i, \hat{y}_{\sigma(i)})$，随后仅在匹配对上计算分类损失与边界框损失（$L_1$ + Generalized IoU Loss）。

---

### 4. 实例分割：Mask R-CNN 与 RoI Align (He et al., ICCV 2017)

#### 4.1 架构设计：并行掩码分支与类别解耦
- **直觉与动机 (Why)**：在 Faster R-CNN 基础上，除了输出类别分数（$C$ 维）和边界框回归（$4C$ 维），只需在每个 RoI 上**并行**增加一个全卷积掩码预测分支（FCN），预测一个 **$C \times 28 \times 28$** 的二值掩码张量。
- **关键设计——类别解耦 (Decoupled Mask & Class Prediction)**：
  - 传统的 FCN 语义分割在每个像素上做 $C$ 类 Softmax（类别间互斥竞争）；
  - Mask R-CNN 则对**每个类别独立预测一个 $28 \times 28$ 的二值掩码**（使用逐像素 Sigmoid + Binary Cross-Entropy Loss），最终仅根据分类头预测出的类别 $c^*$ 取出第 $c^*$ 个通道的掩码。这种解耦消除了类别间的竞争，显著提升了实例分割精度。
- **扩展性**：同一框架只需替换分支头即可用于**人体姿态估计（Keypoint Detection）**（讲义第 106 页）。

#### 4.2 核心技术：RoI Align vs. RoI Pooling

- **RoI Pooling 的痛点（两次量化误差）**：
  1. **第一次量化**：将浮点坐标的 RoI（如 $[x_1, y_1, x_2, y_2]$）映射到步长为 $S$ 的特征图时，直接取整 `[x / S]`；
  2. **第二次量化**：将取整后的特征区域划分为 $k \times k$（如 $7 \times 7$）个 bin 时，bin 的边界再次取整。
  - **后果**：在目标检测中，几个像素的平移误差对分类影响不大；但在**像素级实例分割**中，特征图上的 1 像素偏移对应原图 16–32 像素的错位（Misalignment），严重破坏掩码边界精度！
- **RoI Align 的解决方案（零量化 + 双线性插值）**：
  1. **取消所有取整操作**：保留 RoI 边界与每个 bin 边界的精确浮点坐标；
  2. 在每个 bin 内均匀选取固定数量的**浮点采样点**（Mask R-CNN 默认 $2 \times 2 = 4$ 个采样点）；
  3. 对每个采样点 $(x, y)$，利用其周围最近的 4 个整数网格特征点 $(x_0, y_0), (x_1, y_0), (x_0, y_1), (x_1, y_1)$（其中 $x_0 = \lfloor x \rfloor, x_1 = x_0 + 1, y_0 = \lfloor y \rfloor, y_1 = y_0 + 1$）做**双线性插值 (Bilinear Interpolation)**：
     $$f(x, y) = (1-\Delta x)(1-\Delta y) F_{y_0, x_0} + \Delta x (1-\Delta y) F_{y_0, x_1} + (1-\Delta x) \Delta y F_{y_1, x_0} + \Delta x \Delta y F_{y_1, x_1}$$
     其中 $\Delta x = x - x_0,\; \Delta y = y - y_0$；
  4. 对同一 bin 内的所有采样点做 Average Pooling（或 Max Pooling），得到该 bin 的输出特征值。

---

### 5. 模型可视化与可解释性 (Visualization & Understanding)

讲义第 108–131 页系统介绍了如何理解深度神经网络“看到了什么”：

1. **首层卷积核可视化 (First Layer Filters)**：直接将第一层卷积权重（如 AlexNet $64 \times 3 \times 11 \times 11$，ResNet/DenseNet $64 \times 3 \times 7 \times 7$）归一化后可视化，呈现类似 Gabor 滤波器的定向边缘与颜色对比检测器。
2. **基于反向传播的显著图 (Saliency Maps, Simonyan et al. ICLR Workshop 2014)**：
   - **做法**：前向传播计算**未归一化类别分数（Unnormalized Class Score / Logits）** $S_c$（注意：不用 Softmax 后概率，避免其他类别抑制效应），计算 $S_c$ 对输入图像像素 $I \in \mathbb{R}^{3 \times H \times W}$ 的梯度 $\frac{\partial S_c}{\partial I}$，取绝对值并在 RGB 通道上取最大值：
     $$\text{Saliency}_{h,w} = \max_{r \in \{R,G,B\}} \left| \frac{\partial S_c}{\partial I_{r,h,w}} \right|$$
   - **意义**：反映“扰动哪个像素对类别 $c$ 的得分影响最大”，可用于弱监督目标定位，但结果往往较嘈杂（Noisy）。
3. **类激活映射 (CAM, Zhou et al. CVPR 2016)**：
   - **前提要求**：网络最后一层卷积特征 $f \in \mathbb{R}^{H \times W \times K}$ 必须直接接**全局平均池化（GAP）**得到 $F \in \mathbb{R}^K$，再接**单层线性全连接层** $w \in \mathbb{R}^{K \times C}$ 输出类别分数 $S \in \mathbb{R}^C$。
   - **数学推导（讲义第 123 页）**：
     $$F_k = \frac{1}{HW} \sum_{h,w} f_{h,w,k}, \qquad S_c = \sum_k w_{k,c} F_k = \frac{1}{HW} \sum_{h,w} \sum_k w_{k,c} f_{h,w,k}$$
     因此，空间位置 $(h, w)$ 对类别 $c$ 得分的贡献即为 **CAM**：
     $$M_{c,h,w} = \sum_k w_{k,c} f_{h,w,k}$$
   - **局限性**：(1) **必须使用 GAP + 单层 FC 的特定结构**（若原网络如 VGG 含多层 FC，则需修改结构并重新训练）；(2) **只能应用于最后一个卷积层**，空间分辨率较低。
4. **梯度加权类激活映射 (Grad-CAM, Selvaraju et al. CVPR 2017)**：
   - **核心突破**：用梯度平均替代 CAM 中的 FC 权重 $w_{k,c}$，从而**无需修改网络结构、无需重训练，可应用于任意 CNN 架构的任意卷积层**！
   - **4 步算法流程（讲义第 126–129 页）**：
     1. 选取任意层的激活特征图 $A \in \mathbb{R}^{H \times W \times K}$；
     2. 计算目标类别未归一化得分 $S_c$ 对 $A$ 的梯度 $\frac{\partial S_c}{\partial A} \in \mathbb{R}^{H \times W \times K}$；
     3. 对梯度做全局平均池化（GAP），得到第 $k$ 个通道的重要性权重 $\alpha_k^c$：
        $$\alpha_k^c = \frac{1}{HW} \sum_{h,w} \frac{\partial S_c}{\partial A_{h,w,k}}$$
     4. 对特征图按 $\alpha_k^c$ 加权求和并施加 **ReLU**（只保留对类别 $c$ 有**正向贡献**的区域，抑制负向特征）：
        $$M_{h,w}^c = \text{ReLU}\left( \sum_k \alpha_k^c A_{h,w,k} \right)$$

---

### 6. 基础视觉模型与可提示分割：SAM (Segment Anything Model)

讲义第 132–149 页阐述了如何将 NLP 大模型的“Prompting + Zero-Shot Transfer”范式迁移到图像分割：

#### 6.1 核心任务：Promptable Segmentation（可提示分割）
- **动机**：NLP 拥有海量互联网文本，而高质量像素级分割掩码存在严重的**数据稀缺（Data Paucity）**。SAM 定义了“给定任意提示（点、框、文本、粗掩码），即使提示存在歧义，也必须返回一个有效分割掩码”的任务。
- **三大设计支柱**：Task（可交互与自动零样本迁移）、Model（支持灵活提示、实时交互、歧义感知）、Data Engine（Model-in-the-Loop 数据飞轮）。

#### 6.2 SAM 三大组件架构（讲义第 140–144 页）
1. **Heavy Image Encoder（重型图像编码器）**：
   - 采用 **MAE（Masked Autoencoder）预训练的 ViT**。MAE 在预训练时随机遮蔽 **75%** 的图像块（Patches），编码器仅处理剩余 25% 可见块，轻量级解码器根据编码特征与 Mask Tokens 重建像素（像素重建比文本词预测语义层级更低，因此视觉需要更强的解码器但仍轻于编码器）。
   - *工程优势*：每张图只需过一次重型编码器生成 Image Embedding；之后用户每次点击/画框交互只需运行轻量级 Prompt Encoder 与 Mask Decoder（毫秒级实时响应）。
2. **Lightweight Prompt Encoder（轻量级提示编码器）**：
   - **Point（点）**：位置坐标的位置编码 + 可学习的前景/背景（fg/bg）类型嵌入；
   - **Box（框）**：左上角与右下角坐标的位置编码 + 可学习的角点类型嵌入；
   - **Text（文本）**：使用预训练的 **CLIP Text Encoder** 编码；
   - **Mask（掩码）**：通过卷积下采样并与图像嵌入做逐元素相加（Element-wise Sum）。
3. **Lightweight Mask Decoder（轻量级掩码解码器）**：
   - 包含 **2 层改进的 Transformer Decoder**：Prompt 自注意力 $\to$ Prompt 对 Image 的交叉注意力 $\to$ 逐点 MLP $\to$ Image 对 Prompt 的交叉注意力；最后通过转置卷积上采样输出掩码。
   - **歧义感知机制（Ambiguity-Aware，高频考点）**：当用户仅在衬衫上点一个点时，可能指“衬衫口袋”、“整件衬衫”或“整个人”。SAM 同时预测 **3 个掩码**（对应 Whole / Part / Sub-part 三个层级）及各自对应的 **IoU 置信度预测 Token**；训练时**仅对与 GT 损失最小的那个掩码反向传播梯度**（Minimum Loss Backpropagation），从而避免模型输出模糊的“平均掩码”。

#### 6.3 Model-in-the-Loop 数据引擎与零样本迁移
- **SA-1B 数据集构建三阶段（11M 图像，11 亿掩码）**：
  1. **Assisted Manual（辅助标注）**：人类标注员利用 SAM 交互点击标注并修正，迭代重训 SAM（120k 图，4.3M 掩码）；
  2. **Semi-Automatic（半自动）**：SAM 自动生成高置信度掩码，人工补全遗漏物体以提升多样性（180k 图，5.9M 掩码）；
  3. **Fully Automatic（全自动）**：在图像上铺设 $32 \times 32$ 均匀网格点作为提示，利用歧义感知模型预测掩码，经预测 IoU 过滤与 NMS 去重得到最终数据集（11M 图，1.1B 掩码）。
- **Zero-Shot Transfer**：无需微调即可通过 Prompt 工程完成边缘检测（$16 \times 16$ 网格 + Sobel 滤波 + NMS）、目标建议（Object Proposals）及实例分割（外部检测器输出框作为 SAM 的 Box Prompt）。

---

## 本章公式与复杂度速查表

| 概念 / 算法 | 核心数学公式 / 输出维度 | 计算瓶颈 / 复杂度 / 关键性质 |
| :--- | :--- | :--- |
| **转置卷积输出尺寸** | $H_{\text{out}} = (H_{\text{in}} - 1)s - 2p + k + p_{\text{out}}$ | $k \nmid s$ 时易产生棋盘格伪影（Checkerboard Artifacts） |
| **IoU & mIoU** | $\text{IoU}_c = \frac{TP_c}{TP_c + FP_c + FN_c},\quad \text{mIoU} = \frac{1}{C}\sum_{c=1}^C \text{IoU}_c$ | 对类别不平衡鲁棒；同时惩罚 FP 与 FN |
| **Dice 系数** | $\text{Dice}_c = \frac{2|P_c \cap G_c|}{|P_c| + |G_c|} = \frac{2\text{IoU}_c}{1+\text{IoU}_c}$ | 医学图像分割常用（Dice Loss = $1 - \text{Dice}$） |
| **RPN 输出维度** | 分类：$K \times H_f \times W_f$（或 $2K$）；回归：$4K \times H_f \times W_f$ | 每个特征点预设 $K$ 个 Anchors；共享 Backbone 后约 10ms |
| **BBox 回归变换** | $\hat{g}_x = p_x + p_w d_x,\; \hat{g}_w = p_w e^{d_w}$（$y, h$ 同理） | 指数形式保证预测宽高恒正且尺度不变 |
| **YOLO 输出张量** | $S \times S \times (5B + C)$ | 单次前向传播实时推理；受限于密集背景负样本与小目标 |
| **NMS 时间复杂度** | 单类 $N$ 个框最坏比较 $O(N^2)$ | 类别独立执行；同类高度重叠目标易被误抑制 |
| **RoI Align 双线性插值** | $f(x,y) = \sum_{i,j \in \{0,1\}} (1-\|x-x_i\|)(1-\|y-y_j\|) F_{y_j, x_i}$ | 零量化取整，消除掩码空间错位（Mask R-CNN 核心） |
| **CAM** | $M_{c,h,w} = \sum_k w_{k,c} f_{h,w,k}$ | 需 GAP + 单层 FC 架构；仅限最后一层卷积 |
| **Grad-CAM** | $\alpha_k^c = \frac{1}{HW}\sum_{h,w} \frac{\partial S_c}{\partial A_{h,w,k}},\quad M^c = \text{ReLU}\left(\sum_k \alpha_k^c A_{\cdot,\cdot,k}\right)$ | 任意架构、任意层可用；ReLU 过滤负贡献 |
| **DETR** | 编码器 $O((HW)^2 D)$，解码器 $N$ 个 Object Queries | 匈牙利二分图匹配训练；无 Anchor、无 NMS |
| **SAM** | 重型 MAE-ViT 编码器 + 轻量 Prompt/Mask 解码器 | 输出 3 个层级掩码 + IoU 分数；训练仅回传最小损失 |

---

## 高难度综合性练习题

> 题型与难度对标 HKUST(GZ) AIAA 3201 Final Exam。建议先独立限时完成，再核对参考答案与深度解析。

### Part I. 单项选择题

**Q1.** 在设计用于语义分割的全卷积网络（FCN）时，若某上采样层采用步长 $s=2$、卷积核大小 $k=3 \times 3$、填充 $p=1$、输出填充 $p_{\text{out}}=1$ 的转置卷积（Transposed Convolution），以下关于该层行为与潜在问题的描述中，**最准确**的是：
- A. 它能将 $H \times W$ 的特征图上采样为 $(2H+1) \times (2W+1)$，且参数量与双线性插值相同
- B. 当输入特征图尺寸为 $16 \times 16$ 时，输出尺寸为 $32 \times 32$，但由于 $k=3$ 不能被 $s=2$ 整除，输出特征图容易出现棋盘格伪影（Checkerboard Artifacts）
- C. 它是对应前向步长卷积的精确数学逆运算（Exact Inverse），可以无损恢复下采样丢失的高频信息
- D. 与 Max Unpooling 相比，转置卷积无需任何可学习参数，仅依赖编码器记录的 Argmax 索引

**Q2.** 某研究团队分别训练了 Faster R-CNN 与 DETR 来检测街景中的行人。若画面中出现两名**高度重叠且并排行走**的行人（两者真实边界框的 $\text{IoU} = 0.65$），在推理阶段（Test Time）最可能观察到的现象是：
- A. Faster R-CNN（标准 $\tau_{\text{NMS}} = 0.5$）可能只保留其中一个行人框而抑制掉另一个；DETR 则因为没有 NMS 且 Object Queries 间存在自注意力，理论上仍可同时输出两个框
- B. DETR 会因为匈牙利匹配算法在推理阶段强制去重，导致只能保留一个框
- C. Faster R-CNN 的 RPN 无法为重叠目标生成两个不同的 Anchor，因此绝不可能检测到两个行人
- D. 两者在推理阶段都会执行硬性 NMS（$\tau=0.5$），因此都会漏检其中一人

**Q3.** 关于模型可解释性方法 **Saliency Maps**、**CAM** 与 **Grad-CAM** 的比较，以下说法**正确**的是：
- A. 在计算 Saliency Maps 时，通常对 Softmax 归一化后的概率 $P_c$ 求梯度，而非未归一化的类别得分 $S_c$
- B. CAM 可以直接应用于保留了 3 层全连接层（FC）的原始 VGG-16 模型，且无需任何结构修改或重训练
- C. Grad-CAM 在对通道加权求和后施加 $\text{ReLU}(\cdot)$，目的是保留对目标类别 $c$ 具有正向激活贡献的区域，抑制可能属于其他类别或背景的负向像素
- D. Grad-CAM 只能作用于网络的最后一个卷积层，无法可视化浅层或中间卷积层的类激活图

---

### Part II. 多项选择题（不定项，1–4 个正确选项）

**Q4.** 关于 **语义分割（Semantic Segmentation）** 与 **实例分割（Instance Segmentation）** 的区别与代表模型，以下说法**正确**的有：
- A. 若图像中有 3 只相互接触的猫，语义分割输出为一张像素图，3 只猫的像素均被赋予相同的 `cat` 标签，无法直接区分个体数量
- B. Mask R-CNN 通过在 Faster R-CNN 上并行添加掩码分支实现实例分割，其掩码分支对每个 RoI 输出 $C \times 28 \times 28$ 的张量，并使用逐像素 Sigmoid 替代逐像素 Softmax 以实现类别与掩码的解耦
- C. U-Net 的跳跃连接（Skip Connection）之所以需要“Copy and Crop”，是因为其编码器使用了无填充（Valid, $p=0$）的 $3 \times 3$ 卷积，导致同层级编码器特征图的空间尺寸大于解码器上采样后的特征图
- D. 在语义分割任务中，Pixel Accuracy (PA) 永远比 mIoU 更能真实反映少数类（前景小目标）的分割质量

**Q5.** 关于目标检测中 **R-CNN $\to$ Fast R-CNN $\to$ Faster R-CNN** 的演进，以下说法**正确**的有：
- A. R-CNN 的主要计算瓶颈在于需要对每张图的 ~2000 个候选区域分别独立进行一次 CNN 前向传播，未能共享卷积特征
- B. Fast R-CNN 通过引入 RoI Pooling，实现了整张图像仅通过一次 Backbone CNN，但在推理时仍受限于 CPU 上运行的外部区域建议算法（如 Selective Search）
- C. Faster R-CNN 的 RPN 在特征图每个位置放置 $K$ 个不同尺度与长宽比的 Anchor，其输出是类别特定（Category-specific）的 $C$ 类概率分布
- D. 在 Mask R-CNN 中用 RoI Align 替换 RoI Pooling，核心原因在于 RoI Pooling 的两次取整量化会引入空间错位（Misalignment），对像素级掩码预测造成显著精度损失

**Q6.** 关于 **SAM (Segment Anything Model)** 的架构与训练机制，以下说法**正确**的有：
- A. SAM 的图像编码器采用基于 MAE（Masked Autoencoder）预训练的 ViT；在 MAE 预训练阶段，编码器仅处理约 25% 未被遮蔽的图像块（75% 被遮蔽）
- B. 当用户仅输入一个前景点击（Point Prompt）时，由于无法确定用户想要分割的是局部组件还是整体目标，SAM 的 Mask Decoder 会同时预测 3 个不同层级的掩码及对应的 IoU 置信度分数
- C. 在 SAM 训练过程中，为了同时监督 3 个预测掩码，反向传播时会将 3 个掩码与单一 Ground Truth 之间的损失全部求和回传
- D. 由于 Image Encoder 与 Prompt/Mask Decoder 解耦，同一张图像只需运行一次重型 Image Encoder，后续多次交互提示只需运行轻量级解码器

**Q7.** 关于单阶段检测器（如 YOLO）与边界框回归/评估指标，以下说法**正确**的有：
- A. 在目标检测评估中，若同一个 Ground Truth 框被两个置信度不同的预测框先后匹配（均满足 $\text{IoU} \ge 0.5$），则置信度较高的框记为 TP，置信度较低的框必须记为 FP
- B. 在 Faster R-CNN / RPN 的边界框回归参数化中，宽高修正量采用 $\hat{g}_w = p_w \exp(d_w)$ 而非直接线性相加，主要是为了保证预测宽高恒为正数并具备尺度不变性
- C. 对同一个分割预测结果，若某类别的 $\text{IoU}_c = 0.6$，则其对应的 Dice 系数 $\text{Dice}_c = 0.75$
- D. YOLO 将图像划分为 $S \times S$ 网格后，若每个网格预测 $B$ 个框及 $C$ 个类别条件概率，则每个网格共输出 $5B + C$ 个值，因此天然无需执行 NMS 后处理

---

### Part III. 计算与推导题

**Q8.（目标检测综合计算：IoU + NMS + AP / mAP）**
某目标检测器在一张测试图像上对 `dog` 和 `cat` 两个类别进行了检测。已知图像中的真实标注（Ground Truth, GT）为：
- `dog` 类共有 2 个 GT 框：$G_1 = (0, 0, 10, 10)$，$G_2 = (20, 20, 30, 30)$（坐标格式均为 $(x_{\min}, y_{\min}, x_{\max}, y_{\max})$）。
- `cat` 类共有 1 个 GT 框：$G_3 = (50, 50, 60, 60)$。

检测器输出的原始预测框如下：
- `dog` 类预测（按置信度降序）：
  - $D_1$: 置信度 $0.95$，坐标 $(1, 0, 11, 10)$
  - $D_2$: 置信度 $0.85$，坐标 $(0, 2, 10, 12)$
  - $D_3$: 置信度 $0.70$，坐标 $(22, 22, 32, 32)$
  - $D_4$: 置信度 $0.60$，坐标 $(20, 20, 30, 28)$
  - $D_5$: 置信度 $0.40$，坐标 $(20, 21, 30, 30)$
- `cat` 类预测（按置信度降序）：
  - $C_1$: 置信度 $0.90$，坐标 $(50, 50, 60, 60)$
  - $C_2$: 置信度 $0.50$，坐标 $(70, 70, 80, 80)$

请完成以下计算（保留 4 位小数或用最简分数表示）：
1. 对 `dog` 类执行**非极大值抑制（NMS）**，设抑制阈值为 $\tau_{\text{NMS}} = 0.5$（即 $\text{IoU} \ge 0.5$ 时抑制），写出每一步的 IoU 计算过程，并给出 NMS 后保留的 `dog` 预测框集合。
2. 设评估匹配阈值为 $\tau_{\text{eval}} = 0.5$（即 $\text{IoU} \ge 0.5$ 视为匹配成功），计算 NMS 后保留的 `dog` 框与 $G_1, G_2$ 的 IoU，判断每个保留框是 TP 还是 FP，并写出 `dog` 类的 Precision-Recall 序列。
3. 分别计算 `dog` 类的 **All-point 插值 AP**（即 PR 包络曲线下面积）与 **VOC 2007 11-point 插值 AP**。
4. 结合 `cat` 类的 AP，计算该图像上基于 All-point 插值 AP 的 **$\text{mAP}@0.5$**。

---

**Q9.（分割网络尺寸推导 + RoI Align 双线性插值计算）**
1. **U-Net 编码-解码尺寸与裁剪量推导**：
   设某两级简化 U-Net 的输入灰度图像尺寸为 $256 \times 256 \times 1$：
   - **编码器 Stage 1**：两次 $3 \times 3$ Valid 卷积（$s=1, p=0$），随后接一次 $2 \times 2$ Max Pooling（$s=2$）。
   - **瓶颈层（Bottleneck）**：两次 $3 \times 3$ Valid 卷积（$s=1, p=0$）。
   - **解码器 Stage 1**：一次 $2 \times 2$ 转置卷积（$s=2, p=0, p_{\text{out}}=0$）。
   请依次写出每一步输出特征图的空间尺寸 $H \times W$，并计算编码器 Stage 1 池化前的特征图在通过跳跃连接（Copy and Crop）拼接到解码器 Stage 1 时，需要在四条边各裁剪掉多少像素？
2. **RoI Align 双线性插值计算**：
   设某 $4 \times 4$ 单通道特征图 $F$（行索引 $y \in \{0,1,2,3\}$，列索引 $x \in \{0,1,2,3\}$）的数值矩阵为：
   $$F = \begin{bmatrix} 1 & 2 & 3 & 4 \\ 5 & 6 & 7 & 8 \\ 9 & 10 & 11 & 12 \\ 13 & 14 & 15 & 16 \end{bmatrix}$$
   现有一个浮点坐标的 RoI：$[x_1, y_1, x_2, y_2] = [0.5, 0.5, 3.5, 3.5]$。使用 **RoI Align** 将其划分为 $2 \times 2$ 个 bin，且每个 bin 仅取**中心点**作为唯一采样点（共 4 个采样点）。请写出 4 个 bin 采样点的精确坐标 $(x, y)$，并利用双线性插值公式计算最终输出的 $2 \times 2$ 特征矩阵。

---

### Part IV. 综合简答与设计题

**Q10.（架构演进与失效模式分析）**
在医疗影像（如细胞核实例分割：图像中存在大量密集、粘连、半透明且尺寸微小的细胞核）场景下：
1. 为什么直接使用 **Semantic Segmentation（如标准 U-Net）** 无法满足细胞核计数与单个细胞形态测量需求？
2. 若改用 **Mask R-CNN** 进行细胞核实例分割，请分析以下两个关键组件在此场景下可能出现的**失效模式（Failure Mode）**及原因：
   - (a) 当使用标准 **RoI Pooling** 替代 **RoI Align** 时对微小细胞核掩码的影响；
   - (b) 当两个细胞核紧密粘连重叠导致其边界框 $\text{IoU} > 0.5$ 时，标准 **NMS** 会产生什么问题？应如何改进？

**Q11.（方法对比与系统设计）**
某自动驾驶感知团队需要在车载计算平台上部署目标检测与可解释性监控模块：
1. 请从**是否依赖先验锚框（Anchor）**、**是否需要 NMS 后处理**、**全局上下文建模能力**以及**小目标/正负样本不平衡处理**四个维度，系统对比 **Faster R-CNN**、**YOLO** 与 **DETR**。
2. 若团队希望在不修改已训练好的分类模型结构、也不重新训练的前提下，可视化中间某个卷积层对 `"pedestrian"` 类别的关注区域，应该选择 **CAM** 还是 **Grad-CAM**？请简述选择理由及该方法的完整计算步骤。

---

## 参考答案与深度解析

### Part I. 单项选择题解析

**Q1. 答案：B**
- **A 错误**：代入转置卷积公式 $H_{\text{out}} = (H_{\text{in}}-1)s - 2p + k + p_{\text{out}} = 2H_{\text{in}} - 2 - 2 + 3 + 1 = 2H_{\text{in}}$，并非 $2H_{\text{in}}+1$；且转置卷积具有可学习卷积核参数，双线性插值无参数。
- **B 正确**：$H_{\text{in}} = 16 \implies H_{\text{out}} = 32$；由于 $k=3$ 不能被 $s=2$ 整除，输出像素被卷积核叠加的次数不均（奇偶位置分别叠加 1 次与 2 次），极易产生棋盘格伪影。
- **C 错误**：转置卷积仅在形状（维度）上是步长卷积的逆，并非数值上的精确逆运算，无法无损恢复下采样丢失的高频信息。
- **D 错误**：需要可学习参数的正是转置卷积，无需参数的是 Max Unpooling。

**Q2. 答案：A**
- **A 正确**：Faster R-CNN 推理阶段默认执行类内 NMS（若 $\tau_{\text{NMS}} = 0.5 < 0.65$），高分行人框会直接抑制掉低分行人框导致漏检；DETR 无需 NMS，且 Decoder 中 Object Queries 间的 Self-Attention 学会了分工预测不同实例，理论上可同时输出两个框。
- **B 错误**：匈牙利匹配仅用于**训练阶段**计算集合损失，推理阶段不使用匈牙利匹配。
- **C 错误**：RPN 可以在不同位置或同一位置的不同 Anchor 上生成多个高分 Proposal，问题出在后处理 NMS 而非 RPN 能力。
- **D 错误**：DETR 不执行 NMS。

**Q3. 答案：C**
- **A 错误**：Saliency Maps 对**未归一化类别得分 $S_c$** 求梯度。若对 Softmax 后概率 $P_c$ 求梯度，由于 Softmax 分母包含所有类别，增大 $P_c$ 可以通过降低其他类得分来实现，导致梯度信号混杂。
- **B 错误**：CAM 要求最后卷积层后必须接 **GAP + 单层 FC**，原始 VGG-16 含 3 层 FC 且无 GAP，必须修改架构并重新训练才能使用 CAM。
- **C 正确**：$\text{ReLU}\left(\sum_k \alpha_k^c A_{h,w,k}\right)$ 只保留对目标类别 $c$ 得分有正向贡献的特征区域。
- **D 错误**：只能用于最后一层卷积的是 CAM；Grad-CAM 可应用于**任意卷积层**。

---

### Part II. 多项选择题解析

**Q4. 答案：A, B, C**
- **A 正确**：语义分割不区分个体实例，同类相邻像素合并为同一标签区域。
- **B 正确**：Mask R-CNN 对每个 RoI 预测 $C \times 28 \times 28$ 个二值掩码，用逐像素 Sigmoid 消除类间竞争，这是其核心设计。
- **C 正确**：Valid 卷积每次缩减边长 2 像素，导致编码器同层特征图比解码器上采样后的特征图更大，必须中心裁剪后才能按通道拼接。
- **D 错误**：当背景占主导时，Pixel Accuracy 会严重高估模型表现，无法反映少数类前景的分割质量，应使用 mIoU 或 Dice。

**Q5. 答案：A, B, D**
- **A 正确**：R-CNN 对 ~2k 个 RoI 独立跑 2k 次 CNN 前向，是“Slow”的根源。
- **B 正确**：Fast R-CNN 共享了 Backbone 卷积，但仍依赖 CPU 上的 Selective Search。
- **C 错误**：RPN 预测的是**类别无关（Class-agnostic）**的二分类 Objectness 分数（“是物体 vs. 是背景”），而非 $C$ 类概率分布（$C$ 类分类由二阶段检测头完成）。
- **D 正确**：RoI Pooling 的两次取整量化会导致数像素（对应原图数十像素）的空间错位，严重损害像素级掩码精度；RoI Align 通过双线性插值彻底消除量化误差。

**Q6. 答案：A, B, D**
- **A 正确**：SAM 使用 MAE 预训练的 ViT，MAE 仅将 25% 可见块送入编码器（75% 遮蔽）。
- **B 正确**：讲义第 144 页明确指出，SAM 预测 3 个掩码（Whole / Part / Sub-part）及各自 IoU 预测 Token 以应对提示歧义。
- **C 错误**：训练时**仅对损失最小的那个掩码反向传播梯度（Backpropagate only minimum loss over masks）**，而非全部求和回传。
- **D 正确**：图像编码器与轻量级提示/掩码解码器分离，支持毫秒级多轮交互。

**Q7. 答案：A, B, C**
- **A 正确**：每个 GT 至多匹配 1 个预测框；重复预测该 GT 的低分框必须计为 FP（惩罚重复检测）。
- **B 正确**：$\exp(d_w) > 0$ 保证宽高非负，且 $\log(\hat{g}_w / p_w) = d_w$ 具备尺度不变性。
- **C 正确**：$\text{Dice} = \frac{2 \times 0.6}{1 + 0.6} = \frac{1.2}{1.6} = 0.75$。
- **D 错误**：YOLO 邻近网格仍可能对同一大目标产生多个冗余框，因此**依然需要执行 NMS 后处理**。

---

### Part III. 计算与推导题解析

**Q8. 解答：**

1. **`dog` 类 NMS 过程（$\tau_{\text{NMS}} = 0.5$）**：
   - 初始按置信度降序列表：$[D_1(0.95), D_2(0.85), D_3(0.70), D_4(0.60), D_5(0.40)]$。所有预测框面积：$\text{Area}(D_1)=100,\; \text{Area}(D_2)=100,\; \text{Area}(D_3)=100,\; \text{Area}(D_4)=80,\; \text{Area}(D_5)=90$。
   - **第 1 步**：保留最高分 $D_1 = (1,0,11,10)$，计算其与剩余框的 IoU：
     - 与 $D_2 = (0,2,10,12)$：交集为 $[1,10] \times [2,10]$，面积 $9 \times 8 = 72$；并集 $100 + 100 - 72 = 128$。$\text{IoU}(D_1, D_2) = \frac{72}{128} = \frac{9}{16} = 0.5625 \ge 0.5 \implies$ **抑制 $D_2$**！
     - 与 $D_3, D_4, D_5$：无交集，$\text{IoU} = 0 < 0.5 \implies$ 保留。
   - **第 2 步**：剩余框中最高分为 $D_3 = (22,22,32,32)$，保留 $D_3$，计算其与剩余框的 IoU：
     - 与 $D_4 = (20,20,30,28)$：交集为 $[22,30] \times [22,28]$，面积 $8 \times 6 = 48$；并集 $100 + 80 - 48 = 132$。$\text{IoU}(D_3, D_4) = \frac{48}{132} = \frac{4}{11} \approx 0.3636 < 0.5 \implies$ 保留 $D_4$。
     - 与 $D_5 = (20,21,30,30)$：交集为 $[22,30] \times [22,30]$，面积 $8 \times 8 = 64$；并集 $100 + 90 - 64 = 126$。$\text{IoU}(D_3, D_5) = \frac{64}{126} = \frac{32}{63} \approx 0.5079 \ge 0.5 \implies$ **抑制 $D_5$**！（注：即使 $D_5$ 未被 $D_3$ 抑制，下一步也会被 $D_4$ 以 $\text{IoU}=0.70$ 抑制。）
   - **第 3 步**：剩余仅 $D_4$，保留 $D_4$。
   - **NMS 后保留集合**：$\{D_1, D_3, D_4\}$。

2. **TP/FP 判定与 Precision-Recall 序列（$\tau_{\text{eval}} = 0.5$，$N_{\text{GT}} = 2$）**：
   - $D_1 (0.95)$ vs. $G_1(0,0,10,10)$：交集 $[1,10]\times[0,10]$ 面积 $90$，并集 $100+100-90=110$，$\text{IoU} = \frac{90}{110} = \frac{9}{11} \approx 0.8182 \ge 0.5 \implies$ **TP**（匹配 $G_1$）。累积 $TP=1, FP=0 \implies (R, P) = (0.5,\; 1.0)$。
   - $D_3 (0.70)$ vs. $G_2(20,20,30,30)$：交集 $[22,30]\times[22,30]$ 面积 $64$，并集 $100+100-64=136$，$\text{IoU} = \frac{64}{136} = \frac{8}{17} \approx 0.4706 < 0.5 \implies$ **FP**。累积 $TP=1, FP=1 \implies (R, P) = (0.5,\; 0.5)$。
   - $D_4 (0.60)$ vs. $G_2(20,20,30,30)$：交集 $[20,30]\times[20,28]$ 面积 $80$，并集 $100+80-80=100$，$\text{IoU} = \frac{80}{100} = 0.80 \ge 0.5 \implies$ **TP**（匹配 $G_2$）。累积 $TP=2, FP=1 \implies (R, P) = (1.0,\; \frac{2}{3})$。

3. **`dog` 类 AP 计算**：
   - 包络曲线 $P_{\text{interp}}(R) = \max_{\tilde{R} \ge R} P(\tilde{R})$：
     - $R \in [0,\; 0.5]$ 时，$P_{\text{interp}}(R) = \max(1.0,\; 0.5,\; 2/3) = 1.0$；
     - $R \in (0.5,\; 1.0]$ 时，$P_{\text{interp}}(R) = 2/3$。
   - **All-point 插值 AP**：
     $$\text{AP}_{\text{dog}} = (0.5 - 0) \times 1.0 + (1.0 - 0.5) \times \frac{2}{3} = \frac{1}{2} + \frac{1}{3} = \frac{5}{6} \approx 0.8333$$
   - **11-point 插值 AP**：$R \in \{0.0, 0.1, 0.2, 0.3, 0.4, 0.5\}$ 共 6 个点取 $1.0$；$R \in \{0.6, 0.7, 0.8, 0.9, 1.0\}$ 共 5 个点取 $2/3$：
     $$\text{AP}_{11,\text{dog}} = \frac{6 \times 1.0 + 5 \times \frac{2}{3}}{11} = \frac{28}{33} \approx 0.8485$$

4. **`cat` 类 AP 与 $\text{mAP}@0.5$**：
   - `cat` 类：$C_1(0.90)$ 与 $G_3$ 完全重合（$\text{IoU}=1.0$，TP），$C_2(0.50)$ 与 $G_3$ 无交集（FP）。$\text{AP}_{\text{cat}} = (1.0 - 0) \times 1.0 = 1.0$。
   - **$\text{mAP}@0.5$**：
     $$\text{mAP}@0.5 = \frac{\text{AP}_{\text{dog}} + \text{AP}_{\text{cat}}}{2} = \frac{\frac{5}{6} + 1}{2} = \frac{11}{12} \approx 0.9167$$

---

**Q9. 解答：**

1. **U-Net 尺寸与裁剪量推导**：
   - **编码器 Stage 1**：
     - 输入：$256 \times 256$
     - 第 1 次 $3 \times 3$ Valid 卷积（$p=0, s=1$）：$256 - 3 + 1 = 254 \times 254$
     - 第 2 次 $3 \times 3$ Valid 卷积：$254 - 3 + 1 = 252 \times 252$（**此为跳跃连接源特征图**）
     - $2 \times 2$ Max Pooling（$s=2$）：$252 / 2 = 126 \times 126$
   - **瓶颈层**：
     - 第 1 次 $3 \times 3$ Valid 卷积：$126 - 3 + 1 = 124 \times 124$
     - 第 2 次 $3 \times 3$ Valid 卷积：$124 - 3 + 1 = 122 \times 122$
   - **解码器 Stage 1**：
     - $2 \times 2$ 转置卷积（$s=2, p=0, p_{\text{out}}=0$）：
       $$H_{\text{out}} = (122 - 1) \times 2 - 0 + 2 + 0 = 244 \times 244$$
   - **跳跃连接裁剪量**：编码器源特征图尺寸为 $252 \times 252$，解码器目标尺寸为 $244 \times 244$，总差值为 $252 - 244 = 8$ 像素，对称中心裁剪则**上下左右四条边各裁剪掉 $8 / 2 = 4$ 个像素**。

2. **RoI Align 双线性插值计算**：
   - RoI $[0.5, 0.5, 3.5, 3.5]$ 的宽 $W = 3.5 - 0.5 = 3.0$，高 $H = 3.5 - 0.5 = 3.0$。划分为 $2 \times 2$ 个 bin，每个 bin 尺寸为 $1.5 \times 1.5$。
   - 4 个 bin 的中心采样点坐标 $(x, y)$ 分别为：
     - $\text{Bin}(0,0)$：$x = 0.5 + 0.75 = 1.25,\; y = 0.5 + 0.75 = 1.25$
     - $\text{Bin}(0,1)$：$x = 2.0 + 0.75 = 2.75,\; y = 1.25$
     - $\text{Bin}(1,0)$：$x = 1.25,\; y = 2.0 + 0.75 = 2.75$
     - $\text{Bin}(1,1)$：$x = 2.75,\; y = 2.75$
   - 逐点双线性插值（注意特征图 $F[y, x]$ 中第一维为行 $y$，第二维为列 $x$）：
     - **$\text{Bin}(0,0)$ at $(1.25, 1.25)$**：$x_0=1, y_0=1, \Delta x = 0.25, \Delta y = 0.25$。周围 4 点：$F[1,1]=6, F[1,2]=7, F[2,1]=10, F[2,2]=11$。
       $$v_{0,0} = 0.75\times 0.75\times 6 + 0.25\times 0.75\times 7 + 0.75\times 0.25\times 10 + 0.25\times 0.25\times 11 = \frac{54 + 21 + 30 + 11}{16} = \frac{116}{16} = 7.25$$
     - **$\text{Bin}(0,1)$ at $(2.75, 1.25)$**：$x_0=2, y_0=1, \Delta x = 0.75, \Delta y = 0.25$。周围 4 点：$F[1,2]=7, F[1,3]=8, F[2,2]=11, F[2,3]=12$。
       $$v_{0,1} = 0.25\times 0.75\times 7 + 0.75\times 0.75\times 8 + 0.25\times 0.25\times 11 + 0.75\times 0.25\times 12 = 8.75$$
     - **$\text{Bin}(1,0)$ at $(1.25, 2.75)$**：$x_0=1, y_0=2, \Delta x = 0.25, \Delta y = 0.75$。周围 4 点：$F[2,1]=10, F[2,2]=11, F[3,1]=14, F[3,2]=15$。
       $$v_{1,0} = 0.75\times 0.25\times 10 + 0.25\times 0.25\times 11 + 0.75\times 0.75\times 14 + 0.25\times 0.75\times 15 = 13.25$$
     - **$\text{Bin}(1,1)$ at $(2.75, 2.75)$**：$x_0=2, y_0=2, \Delta x = 0.75, \Delta y = 0.75$。周围 4 点：$F[2,2]=11, F[2,3]=12, F[3,2]=15, F[3,3]=16$。
       $$v_{1,1} = 0.25\times 0.25\times 11 + 0.75\times 0.25\times 12 + 0.25\times 0.75\times 15 + 0.75\times 0.75\times 16 = 14.75$$
   - 最终输出 $2 \times 2$ 特征矩阵为 $\begin{bmatrix} 7.25 & 8.75 \\ 13.25 & 14.75 \end{bmatrix}$。

---

### Part IV. 综合简答与设计题解析

**Q10. 参考答案要点：**
1. **标准 U-Net 的局限**：标准语义分割仅输出逐像素类别标签，**不区分同类不同实例**。密集粘连的细胞核会被合并为同一片连通前景掩码，无法分离单个细胞核，从而导致细胞计数偏低且单细胞面积/周长测量失效。
2. **Mask R-CNN 失效模式分析**：
   - **(a) RoI Pooling 替代 RoI Align 的影响**：细胞核尺寸微小，在降采样特征图（如步长 16）上可能仅占 $1 \sim 2$ 个像素。RoI Pooling 的两次取整量化会引入最高近 1 个特征像素（对应原图 16 像素）的偏移，导致裁剪出的特征完全偏离细胞核中心或边界严重错位，生成的掩码出现明显锯齿或漂移。
   - **(b) 标准 NMS 的问题与改进**：标准 NMS 在 $\text{IoU} > 0.5$ 时直接将低分框硬删除，导致紧密粘连的两个真实细胞核被漏检其一。**改进方案**：(1) 提高 NMS 阈值（如 $\tau=0.7$）；(2) 采用 **Soft-NMS**（对重叠框按 IoU 衰减其置信度而非直接删除）；(3) 改用无 NMS 的集合预测架构（如 Mask2Former / DETR 系列）。

**Q11. 参考答案要点：**
1. **三大检测范式系统对比**：
   - **先验 Anchor 依赖**：Faster R-CNN（RPN 依赖密集预设 Anchor）与经典 YOLO（依赖网格基准框/Anchor）均需手工设计尺度与长宽比；**DETR 完全无 Anchor**，直接回归归一化坐标。
   - **NMS 后处理**：Faster R-CNN 与 YOLO 均需 NMS 去除冗余框；**DETR 无需 NMS**，依靠集合预测与解码器自注意力在训练时即抑制重复预测。
   - **全局上下文建模**：Faster R-CNN 与 YOLO 主要依赖 CNN 局部卷积感受野；**DETR 通过 Transformer Encoder 的全局自注意力**天然建模全图长距离关系。
   - **正负样本不平衡与小目标**：YOLO 在密集网格上存在严重背景负样本不平衡（需 Focal Loss 等缓解）且小目标易受网格分辨率限制；Faster R-CNN 通过 RPN 过滤及多尺度采样相对均衡，对小目标更稳健；DETR 在无多尺度特征（原始版）时对小目标及收敛速度较弱（需 Deformable DETR 改进）。
2. **可解释性方法选择与步骤**：
   - **选择：Grad-CAM**。理由：CAM 要求最后卷积层后接 GAP + 单层 FC 且只能作用于最后一层卷积；而题目要求**不修改已训练模型、不重训练、且可视化中间任意卷积层**，唯有 Grad-CAM 满足所有条件。
   - **计算步骤**：
     1. 前向传播获取目标中间卷积层的激活特征图 $A \in \mathbb{R}^{H \times W \times K}$ 与 `"pedestrian"` 类的未归一化得分 $S_{\text{pedestrian}}$；
     2. 反向传播计算梯度 $\frac{\partial S_{\text{pedestrian}}}{\partial A} \in \mathbb{R}^{H \times W \times K}$；
     3. 对梯度做空间全局平均池化得到通道权重 $\alpha_k = \frac{1}{HW} \sum_{h,w} \frac{\partial S_{\text{pedestrian}}}{\partial A_{h,w,k}}$；
     4. 加权求和并施加 ReLU：$M^{\text{pedestrian}}_{h,w} = \text{ReLU}\left(\sum_{k=1}^K \alpha_k A_{h,w,k}\right)$，最后双线性插值上采样至原图尺寸叠加显示。
