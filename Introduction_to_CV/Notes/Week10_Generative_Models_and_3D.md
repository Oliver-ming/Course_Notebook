# 第10周：生成模型与三维视觉及前沿 (Generative Models, 3D Reconstruction, and Frontiers)

- **课程**：HKUST(GZ) AIAA 3201 — Introduction to Computer Vision
- **对应教材**：`PDF/AIAA3201-week10.pdf`（共 140 页）
- **核心脉络**：本周课程横跨计算机视觉从**判别式理解 (Discriminative Understanding)** 走向**生成式建模 (Generative Modeling)** 与**三维空间重建 (3D Reconstruction)** 的两大核心前沿：
  1. **前情回顾 (Recap)**：从像素级语义分割 (FCN) 到目标检测 (R-CNN 系列、YOLO/SSD、DETR) 与实例分割 (Mask R-CNN)。
  2. **深度生成模型三部曲**：
     - **自编码器与变分自编码器 (AE & VAE)**：从确定性重建走向连续隐空间概率建模（ELBO、KL 散度闭式解、重参数化技巧及图像模糊成因）。
     - **生成对抗网络 (GANs)**：极小极大博弈 (Minimax Game)、最优判别器与 JS 散度、CycleGAN 循环一致性损失、训练不稳定性与模式坍塌 (Mode Collapse)。
     - **扩散模型 (Diffusion Models) 与可控生成前沿**：DDPM 前向加噪与反向去噪、潜空间扩散 (Latent Diffusion Models / Stable Diffusion)、ControlNet（零卷积 Zero Convolution 与梯度保护）、SDEdit 与视频生成 (WAN)。
  3. **三维重建与新视角合成 (3D Reconstruction & Novel View Synthesis)**：
     - **神经辐射场 (NeRF)**：隐式 MLP 场景表示与体渲染 (Volume Rendering) 积分方程。
     - **3D 高斯泼溅 (3D Gaussian Splatting, 3DGS)**：SfM/COLMAP 初始化（SIFT、对极几何+RANSAC、PnP、三角化、Bundle Adjustment）、3D 高斯几何与球谐函数 (Spherical Harmonics)、协方差矩阵分解 ($\Sigma = RSS^TR^T$) 与四元数优化、自适应密度控制 (Clone/Split/Prune) 与基于 Tile 的可微光栅化 (Alpha Blending)。
  4. **生成与 3D 的融合及世界模型前沿**：DreamFusion (Score Distillation Sampling, SDS)、TripoSR 单图转 3D、世界模型 (World Models)。

> [!IMPORTANT]
> **考纲与考点地图 (HKUST(GZ) AIAA 3201 Final Exam Mapping)**
> - **高频必考推导/计算**：VAE 重参数化技巧 ($z = \mu + \sigma \odot \varepsilon$) 与对角高斯 KL 散度闭式计算；GAN 极小极大目标函数与最优判别器 $D^*(x)$；3DGS 协方差正半定分解 $\Sigma = RSS^TR^T$ 与 Alpha Blending 像素颜色累积计算；NeRF 体渲染方程中透射率 $T(t)$ 的物理意义。
> - **核心概念辨析（单选/多选陷阱）**：AE 为何不能直接做生成模型；VAE 生成模糊的两大原因；GAN 判别器过强时的梯度消失与 Mode Collapse；ControlNet 中 Zero Convolution“权重为 0 但梯度非 0”的机制；NeRF 与 3DGS 在隐式/显式表示、渲染速度及拓扑灵活性上的对比；SfM 流水线各模块（RANSAC、PnP、BA）的作用。
> - **注记**：教材第 67–69 页明确标注 DDPM 反向去噪公式的完整变分推导为 *“OUT OF THE SCOPE OF THIS CLASS”*，期末不要求手推反向条件方差系数，但必须掌握前向加噪闭式 $\bar{\alpha}_t$ 关系、噪声预测器 $\epsilon_\theta(x_t, t)$ 的直觉以及 LDM/ControlNet 的系统架构。

---

## 核心知识精讲

### 0. 前情回顾：判别式视觉任务脉络 (Pages 2–9)

在进入生成模型之前，教材回顾了第 9 周的核心判别式任务（从图像级到像素级）：
1. **语义分割 (Semantic Segmentation)**：仅区分像素类别，不区分同类别的不同个体（如两只狗均标为 `DOG`）。**FCN (Long et al., CVPR 2015)** 采用全卷积网络结构，通过池化/步长卷积进行下采样 (Downsampling) 提取语义，再通过上采样 (Upsampling / Deconvolution) 恢复至 $C \times H \times W$ 的像素级预测。
2. **目标检测 (Object Detection)**：
   - **两阶段检测器**：**R-CNN** 先提取约 2000 个候选区域 (RoIs)，各自缩放到 $224 \times 224$ 后独立通过 ConvNet（极慢）；**Fast R-CNN** 将整张图像输入骨干网络 (Backbone) 得到 `conv5` 特征图后再裁剪并缩放 RoI 特征，大幅提速。
   - **单阶段检测器**：**YOLO / SSD / RetinaNet** 将图像划分为 $7 \times 7$ 网格，每个网格预测 $B$ 个基础框的偏移与置信度 $(dx, dy, dh, dw, \text{conf})$ 及 $C$ 个类别分数，输出张量维度为 $7 \times 7 \times (5B + C)$。
   - **Transformer 检测器**：**DETR (ECCV 2020)** 实现端到端集合预测，无需手工设计锚框与 NMS。
3. **实例分割 (Instance Segmentation)**：**Mask R-CNN (ICCV 2017)** 在 Fast R-CNN 基础上为每个 RoI 增加一个小型的 $28 \times 28$ 二值掩码预测分支。

---

### 1. 自编码器与变分自编码器 (Autoencoders & Variational Autoencoders, VAE) (Pages 10–37)

#### 1.1 传统自编码器 (Autoencoder, AE) 与其生成局限
- **直觉与动机 (Why)**：无监督表征学习——在没有类别标签的情况下，通过编码器 (Encoder) 将高维输入 $x$ 压缩为低维潜在特征 (Latent Feature) $z$，再通过解码器 (Decoder) 重建原图 $\hat{x}$。
- **数学定义**：
  $$\hat{x} = \text{Decoder}(\text{Encoder}(x)), \quad \mathcal{L}_{\text{AE}} = \|x - \hat{x}\|_2^2$$
- **典型应用**：降维 (Dimensionality Reduction)、特征学习 (Feature Learning)、辅助预训练（训练后丢弃 Decoder，保留 Encoder 用于初始化下游有监督模型）。
- **边界与缺陷（为什么 AE 不能作为生成模型？）**：
  - 传统 AE 的隐空间 (Latent Space) 仅优化重建误差，编码向量往往呈离散簇状分布，**簇间存在大量空白区域 (Discontinuities / Gaps)**。
  - 若随机从隐空间采样或在两个样本编码间插值，解码器面对未见过的隐空间“空洞”会输出极不真实的伪影图像。

#### 1.2 变分自编码器 (VAE) 数学定义与 ELBO 推导
- **直觉与动机 (Why)**：为使隐空间连续且可采样，VAE 将确定性的点编码改造为**概率分布编码**——对每个输入样本 $x$，编码器 $q_\phi(z|x)$ 不直接输出 $z$，而是输出高斯分布的均值向量 $\mu_{z|x}$ 和对角协方差（方差向量 $\sigma^2$ 或标准差 $\Sigma_{z|x}$），并强制所有样本的后验分布向标准正态先验 $p(z) = \mathcal{N}(0, I)$ 对齐。
- **数学推导 (ELBO 与损失函数)**：
  生成模型的目标是最大化观测数据的对数似然 $\log p_\theta(x)$。引入变分后验 $q_\phi(z|x)$：
  $$\begin{aligned}
  \log p_\theta(x) &= \mathbb{E}_{q_\phi(z|x)}\left[\log \frac{p_\theta(x, z)}{q_\phi(z|x)}\right] + D_{KL}\big(q_\phi(z|x) \,\|\, p_\theta(z|x)\big) \\
  &\ge \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)] - D_{KL}\big(q_\phi(z|x) \,\|\, p(z)\big) \triangleq \text{ELBO}(\theta, \phi; x)
  \end{aligned}$$
  由于 $D_{KL}(q_\phi(z|x) \| p_\theta(z|x)) \ge 0$，最大化对数似然下界 (ELBO) 等价于最小化如下 VAE 总损失（教材第 29–32 页）：
  $$\mathcal{L}_{\text{VAE}} = \underbrace{\|x - \hat{x}\|^2}_{\text{重建损失 (Reconstruction Loss)}} + \underbrace{D_{KL}\big(q_\phi(z|x) \,\|\, p(z)\big)}_{\text{先验正则项 (Regularization)}}$$
- **对角高斯 KL 散度闭式解 (Page 31)**：
  设隐变量维度为 $n$，$q_\phi(z|x) = \mathcal{N}(\mu, \text{diag}(\Sigma_1^2, \dots, \Sigma_n^2))$（教材中以 $\Sigma_i$ 表示第 $i$ 维标准差 $\sigma_i$），先验 $p(z) = \mathcal{N}(0, I_n)$，则 KL 散度有解析闭式解：
  $$D_{KL}\big(q(z|x) \,\|\, p(z)\big) = \frac{1}{2} \sum_{i=1}^{n} \left( \Sigma_i^2 + \mu_i^2 - 1 - \log \Sigma_i^2 \right)$$

#### 1.3 重参数化技巧 (Reparameterization Trick, Page 30)
- **边界情况与痛点**：若直接从 $\mathcal{N}(\mu, \Sigma^2)$ 中随机采样 $z$，采样操作本身是不可微的 (Non-differentiable)，反向传播的梯度无法穿过随机节点回传至编码器参数 $\phi$。
- **解法**：将随机性剥离到外部独立噪声 $\varepsilon \sim \mathcal{N}(0, I)$，把 $z$ 写成关于 $\mu$ 和 $\sigma$ 的确定性可微函数：
  $$z = \mu + \sigma \odot \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, I)$$
  此时 $\frac{\partial z}{\partial \mu} = I$，$\frac{\partial z}{\partial \sigma} = \text{diag}(\varepsilon)$，梯度可顺畅反向传播。

#### 1.4 生成阶段、隐空间扰动与“图像模糊”之谜 (Pages 26–37)
- **生成流程**：丢弃编码器，直接从标准高斯先验采样 $z \sim \mathcal{N}(0, I)$，送入解码器生成新图像 $\hat{x} = \text{Decoder}(z)$。
- **隐空间扰动 (Latent Perturbation)**：由于 KL 正则化使隐空间平滑连续，沿 $z$ 的不同维度微调可产生语义连续渐变（解耦表征）。
- **为什么 VAE 生成的图像偏模糊？(Page 37)**：
  1. **单峰先验的平均效应 (Averaging Effect)**：真实数据通常具有多模态分布（如 MNIST 的 0–9 十个数字），VAE 强迫隐空间服从单峰高斯分布，导致不同模态在隐空间边缘被迫混合，采样落在模态过渡区时会生成“均值化”的模糊样本。
  2. **逐像素重建损失 ($L_2$ Loss)**：在存在不确定性时，$L_2$ 损失的最优解是条件期望（像素平均），天然抹平高频纹理细节。

- **真题/考点链接**：
  - 常考给定 $\mu$ 和 $\sigma^2$ 手算 $D_{KL}(q(z|x)\|p(z))$；
  - 常考重参数化技巧的梯度计算；
  - 概念题常辨析“为何 AE 不能生成而 VAE 可以”以及“VAE 模糊的两大原因”。

---

### 2. 生成对抗网络 (Generative Adversarial Networks, GANs) (Pages 38–58)

#### 2.1 直觉与动机 (Why)
- **动机**：VAE 受限于显式似然下界与逐像素重建损失，生成图像细节模糊且多样性受限。在无监督生成任务中，我们并不知道随机噪声 $z \sim p(z)$ 应当对应哪张具体训练图像，因此**无法用重建损失训练生成器 $G$**。
- **核心思想 (Ian Goodfellow et al., NIPS 2014)**：引入一个**判别器 (Discriminator, $D$)** 作为可学习的损失函数，判断输入图像来自真实数据分布还是生成器 $G(z)$，通过 $G$ 与 $D$ 的二人零和博弈逼近真实分布。

#### 2.2 极小极大目标函数与理论最优解 (Pages 46–51)
- **数学定义 (Minimax Objective)**：
  $$\min_{\theta_g} \max_{\theta_d} V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}(x)}\left[\log D_{\theta_d}(x)\right] + \mathbb{E}_{z \sim p(z)}\left[\log\big(1 - D_{\theta_d}(G_{\theta_g}(z))\big)\right]$$
  其中 $D(x) \in (0, 1)$ 输出样本为真实图像的概率。
- **交替训练算法 (Alternating Optimization)**：
  每个 Batch 分为两步：
  1. **固定 $G$，更新 $D$（梯度上升）**：最大化 $\log D(x) + \log(1 - D(G(z)))$，使真样本输出趋近 1、假样本输出趋近 0。
  2. **固定 $D$，更新 $G$（梯度下降）**：最小化 $\log(1 - D(G(z)))$。
- **核心推导：最优判别器与 JS 散度**：
  固定生成器 $G$（对应生成分布 $p_g$），对 $V(D, G) = \int_x [p_{\text{data}}(x)\log D(x) + p_g(x)\log(1 - D(x))]dx$ 关于 $D(x)$ 逐点求导并令其为 0：
  $$\frac{p_{\text{data}}(x)}{D(x)} - \frac{p_g(x)}{1 - D(x)} = 0 \implies D^*_G(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)}$$
  将 $D^*_G(x)$ 代回原目标函数，可得：
  $$V(D^*_G, G) = -\log 4 + 2 \cdot \text{JSD}(p_{\text{data}} \,\|\, p_g)$$
  当且仅当 $p_g = p_{\text{data}}$ 时，Jensen-Shannon 散度 $\text{JSD} = 0$，达到全局最优值 $-\log 4$（此时 $D^*(x) \equiv \frac{1}{2}$）。

#### 2.3 边界情况与训练缺陷 (Edge Cases & Pitfalls, Page 58)
1. **判别器过强导致的梯度消失**：训练初期 $G(z)$ 质量很差，$D(G(z)) \approx 0$。此时 $\log(1 - D(G(z)))$ 在 $D \to 0$ 处斜率极小，导致 $G$ 梯度消失。实践中常改为**非饱和损失 (Non-saturating loss)**：让 $G$ 最大化 $\log D(G(z))$（或使用 LSGAN 的均方误差损失）。
2. **模式坍塌 (Mode Collapse)**：生成器找到少数几个能骗过判别器的“安全样本”，便反复生成这些样本而忽略数据分布的其他模态（生成多样性丧失）。
3. **收敛困难 (Bad Convergence)**：两人博弈的鞍点优化（非凸极小极大问题）极易震荡发散。

#### 2.4 CycleGAN 与无配对图像翻译 (Pages 54–55)
- **动机**：在真实照片 $\leftrightarrow$ 梵高画作等图像翻译任务中，往往没有成对 (Paired) 的 $(x, y)$ 训练数据。
- **网络结构**：两个生成器 $G: X \to Y$、$F: Y \to X$，以及两个判别器 $D_Y$（鉴别真/假 $Y$ 域图像）、$D_X$（鉴别真/假 $X$ 域图像）。
- **核心损失函数 (Page 55)**：
  1. **循环一致性损失 (Cycle Consistency Loss)**：防止 $G$ 将所有输入映射到同一张输出而丢失原图内容结构，要求转换后能还原：
     $$\mathcal{L}_{\text{cyc}}(G, F) = \mathbb{E}_{x \sim p_{\text{data}}(x)}\left[\|F(G(x)) - x\|_1\right] + \mathbb{E}_{y \sim p_{\text{data}}(y)}\left[\|G(F(y)) - y\|_1\right]$$
  2. **对抗损失 (Adversarial Loss，教材采用 LSGAN 形式)**：
     - 对生成器 $G$：最小化 $\mathbb{E}_{x \sim p_{\text{data}}(x)}\left[(D_Y(G(x)) - 1)^2\right]$
     - 对判别器 $D_Y$：最小化 $\mathbb{E}_{y \sim p_{\text{data}}(y)}\left[(D_Y(y) - 1)^2\right] + \mathbb{E}_{x \sim p_{\text{data}}(x)}\left[D_Y(G(x))^2\right]$

- **真题/考点链接**：
  - 必考 GAN 极小极大公式、最优判别器 $D^*(x)$ 推导及全局最优点 $D^*(x)=0.5$；
  - CycleGAN 中若去掉 $\mathcal{L}_{\text{cyc}}$ 会发生什么（发生 Mode Collapse，丢失输入内容结构）。

---

### 3. 扩散模型与可控生成前沿 (Diffusion Models & Frontiers) (Pages 59–83)

#### 3.1 扩散模型核心思想与 DDPM (Pages 59–69)
- **直觉与动机 (Why)**：直接从纯噪声一步映射到复杂高维图像极其困难；扩散模型将复杂的生成映射拆解为 $T$ 个微小、可控的马尔可夫步：**前向过程**逐步加噪破坏结构，**反向过程**逐步去噪重建数据。
- **前向扩散过程 (Forward Process, Page 63)**：
  从真实数据 $x_0$ 出发，每步按预设方差调度 $\beta_t \in (0, 1)$ 添加高斯噪声（在 DDPM 中 $\sigma_t = \sqrt{\beta_t}$）：
  $$x_t = \sqrt{1 - \beta_t} x_{t-1} + \sqrt{\beta_t} \epsilon_{t-1}, \quad \epsilon_{t-1} \sim \mathcal{N}(0, I)$$
  利用高斯分布的可加性，记 $\alpha_t = 1 - \beta_t$，累积乘积 $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$，可在任意时刻 $t$ **一步直接采样**得到 $x_t$：
  $$x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$
  当 $T$ 足够大时，$\bar{\alpha}_T \to 0$，$x_T$ 近似服从标准正态分布 $\mathcal{N}(0, I)$。
- **反向去噪过程 (Reverse Process, Pages 64–68)**：
  训练神经网络 $\epsilon_\theta(x_t, t)$ 预测 $x_t$ 中包含的噪声，从 $x_T \sim \mathcal{N}(0, I)$ 开始迭代去噪：
  $$x_{t-1} = \frac{1}{\sqrt{1 - \beta_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \epsilon_\theta(x_t, t) \right) + \sigma_t \epsilon$$
  其中第一项减去神经网络估计的噪声，第二项 $\sigma_t \epsilon$ 引入随机性以保证生成多样性（最后一步 $t=1 \to 0$ 通常不加随机噪声）。
  *(注：教材明确标注该反向系数推导超出本课考核范围，重点掌握前向/反向逻辑及 $\bar{\alpha}_t$ 物理含义。)*
- **SDEdit 涂鸦转图像 (Pages 70–71)**：利用预训练扩散模型，先通过前向 SDE 对简笔画/色块图加噪使之与真实图像分布重叠，再通过反向 SDE 去噪生成逼真图像。

#### 3.2 潜空间扩散模型 (Latent Diffusion Models, LDM / Stable Diffusion) (Pages 74–75)
- **痛点 (Why)**：直接在像素空间（如 $512 \times 512 \times 3$）进行数百步 U-Net 迭代去噪，计算量与显存开销极其庞大。
- **三大核心组件**：
  1. **自编码器 (VAE)**：将高维像素图像压缩至低维潜空间 (Latent Space)，所有扩散与去噪过程均在潜张量上完成，最后再解码回像素空间。
  2. **去噪 U-Net (Denoising U-Net)**：在潜空间中迭代预测并去除噪声。
  3. **交叉注意力条件控制 (Cross-Attention Conditioning)**：文本提示词（经 CLIP 等领域编码器编码）通过 Cross-Attention 注入 U-Net 各层，使去噪过程实时“参考”文本语义。

#### 3.3 ControlNet：精准空间条件控制 (Pages 76–78)
- **动机 (Why)**：纯文本提示难以精确描述人物骨骼姿态、边缘轮廓或房间透视深度。
- **架构与零卷积 (Zero Convolution)**：
  1. **锁死 (Lock)** 预训练扩散模型的原始参数，保护其海量先验知识。
  2. 复制一份**可训练的编码器副本 (Trainable Copy)** 接收空间条件输入（如 OpenPose 骨架、Canny 边缘、Depth 深度图）。
  3. 通过 **Zero Convolution**（权重 $W$ 和偏置 $b$ 均初始化为 $0$ 的 $1 \times 1$ 卷积层）将副本特征叠加回主干网络：
     $$y_c = y + \text{ZeroConv}(\text{ControlNet}(x))$$
- **为什么 Zero Convolution 有效且不会梯度消失？(Page 78 高频考点)**：
  - **训练第 0 步**：由于 $W=0, b=0$，输出严格为 $0$，即 $y_c = y$，不会向预训练主干注入任何破坏性的随机噪声。
  - **梯度非零**：对于线性变换 $z = Wx + b$，虽然 $W=0$ 导致前向输出为 0 且 $\frac{\partial z}{\partial x} = W = 0$，但损失对权重本身的梯度 $\frac{\partial \mathcal{L}}{\partial W} = \frac{\partial \mathcal{L}}{\partial z} \cdot x^T \neq 0$（只要输入 $x \neq 0$ 且上游梯度非零）！因此第一步反向传播后 $W$ 即变为非零，网络顺利开始学习。

#### 3.4 三大生成模型对比与权衡
| 模型家族 | 似然估计 | 生成质量 | 生成多样性 | 采样速度 | 核心训练难点 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **VAE** | 显式下界 (ELBO) | 偏模糊 | 较强（覆盖全模态） | 极快（单次前向） | 后验坍塌、模糊问题 |
| **GAN** | 无显式似然 | 锐利高保真 | 易受限（Mode Collapse） | 极快（单次前向） | 极小极大博弈不稳定 |
| **Diffusion (DDPM/LDM)** | 隐式/变分下界 | 极高保真 | 极高（无模式坍塌） | 慢（需多步迭代去噪） | 推理采样延迟高 |

---

### 4. 三维重建与新视角合成 (3D Reconstruction: NeRF & 3DGS) (Pages 84–133)

#### 4.1 神经辐射场 (NeRF, ECCV 2020) (Pages 85–97)
- **直觉与动机 (Why)**：给定一组已知相机位姿的多视角 2D 图像，合成任意新视角 (Novel View Synthesis)。NeRF 用一个连续的**隐式多层感知机 (MLP)** 来表达整个三维场景：
  $$F_\Theta : (x, y, z, \theta, \phi) \longrightarrow (r, g, b, \sigma)$$
  其中 $(x, y, z)$ 为 3D 空间坐标，$(\theta, \phi)$ 为视角方向，输出体密度 (Volume Density) $\sigma$ 与视角相关颜色 $\mathbf{c} = (r, g, b)$。
- **体渲染方程 (Volume Rendering, Page 97)**：
  沿相机像素发射的光线 $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$（从近平面 $t_n$ 到远平面 $t_f$）积分累积颜色：
  $$C(\mathbf{r}) = \int_{t_n}^{t_f} T(t) \sigma(\mathbf{r}(t)) \mathbf{c}(\mathbf{r}(t), \mathbf{d}) \, dt, \quad \text{其中 } T(t) = \exp\left(-\int_{t_n}^{t} \sigma(\mathbf{r}(s)) \, ds\right)$$
  - **$T(t) \in [0, 1]$**：累积透射率 (Transmittance)，表示光线从 $t_n$ 传播到 $t$ 期间**未撞击任何粒子**的概率。
  - **训练损失**：对每条光线的渲染颜色 $C(\mathbf{r})$ 与真实像素颜色 $C_{\text{gt}}(\mathbf{r})$ 计算光度 $L_2$ 损失。
- **局限性**：每渲染一个像素都需沿光线密集采样数十至上百个点并逐一查询 MLP，导致训练和渲染速度极慢（远低于实时）。

#### 4.2 3D 高斯泼溅 (3D Gaussian Splatting, 3DGS) (Pages 98–133)
- **为什么选择 3DGS？(Pages 99–100)**：
  - 点云/体素：离散且稀疏（点云）或显存爆炸（体素）。
  - 网格 (Mesh)：拓扑固定，难以用梯度下降优化复杂拓扑变化。
  - 符号距离场 (SDF)：拓扑灵活，但难以捕捉高频纹理细节。
  - NeRF：画质高但推理慢。
  - **3DGS**：**100+ FPS 实时高保真渲染**、**显式场景表示**（易于编辑）、**全流程可微优化**。

##### (1) 初始化：运动恢复结构 (Structure-from-Motion, SfM / COLMAP, Pages 101–109)
3DGS 训练前需用 SfM 从 2D 图像集估计相机内外参 $(K, R, t)$ 与稀疏点云作为初始“骨架”：
1. **特征提取与匹配 (Feature Matching)**：提取 SIFT 等关键点并匹配，但会产生大量误匹配 (Outliers)。
2. **几何验证 (Geometric Verification)**：利用**对极几何 (Epipolar Geometry)** 约束结合 **RANSAC** 迭代剔除外点，保留内点 (Inliers)。
3. **图像注册 (Image Registration)**：选取优质双视图初始化 3D 地图，随后使用 **PnP (Perspective-n-Point)** 算法根据已知 3D 点与 2D 像素对应关系求解新相机的位姿。
4. **三角化 (Triangulation)**：从多个已知相机中心发射视线相交求解匹配点的 3D 坐标（受噪声影响光线通常不相交，需最小二乘近似）。
5. **光束法平差 (Bundle Adjustment, BA)**：联合优化**所有相机位姿与所有 3D 点坐标**，最小化**重投影误差 (Reprojection Error)**，最终输出相机位姿 + 稀疏点云。

##### (2) 3D 高斯原语属性与球谐函数 (Pages 111–117)
场景由数百万个 3D 高斯椭球组成，每个高斯包含：
- **几何形状**：3D 均值位置 $\mu \in \mathbb{R}^3$ 与 $3 \times 3$ 协方差矩阵 $\Sigma$：
  $$G(x) = \exp\left(-\frac{1}{2}(x - \mu)^T \Sigma^{-1} (x - \mu)\right)$$
- **不透明度 (Opacity)**：$\alpha \in [0, 1]$。
- **视角相关颜色：球谐函数 (Spherical Harmonics, SH)**：
  若只存固定 RGB，高光和反光无法随视角变化。3DGS 用一组正交球面基函数的加权和近似视角相关颜色。通常使用最高 **3 阶 (Degree 3)** 球谐函数，每个颜色通道需要 $(3+1)^2 = 16$ 个系数，RGB 三通道共 $16 \times 3 = 48$ 个可学习参数。

##### (3) 协方差矩阵优化陷阱与分解方案 (Pages 118–122)
- **数学陷阱**：合法的协方差矩阵 $\Sigma$ 必须是**对称正半定 (Positive Semi-Definite, PSD)** 矩阵。若直接对 $\Sigma$ 做梯度下降（$\Sigma_{\text{new}} = \Sigma_{\text{old}} - \eta \nabla \Sigma$），极易破坏正半定性导致求逆崩溃。
- **优雅解法**：将协方差矩阵分解为缩放矩阵 $S$（对角阵，控制三轴长度）与旋转矩阵 $R$：
  $$\Sigma = R S S^T R^T$$
  对任意 $S$ 和正交阵 $R$，$v^T \Sigma v = \|S^T R^T v\|_2^2 \ge 0$，数学上**严格保证正半定**。工程上为避免旋转矩阵的万向节死锁 (Gimbal Lock) 与正交约束，使用**四元数 (Quaternions)** 参数化并优化旋转 $R$。

##### (4) 自适应密度控制 (Adaptive Control: Densification & Pruning, Pages 123–127)
- **触发指标**：具有**高位置梯度 (High Positional Gradients)** 的高斯点（说明该区域几何尚未重建好，优化器正在剧烈拉扯）。
- **三种操作**：
  1. **克隆 (Clone)**：针对**欠重建 (Under-reconstruction)** 区域（高斯体积小、缺乏几何特征），直接复制一份并沿梯度方向移动。
  2. **分裂 (Split)**：针对**过重建 (Over-reconstruction)** 区域（单个大高斯覆盖了过宽区域），将其分裂为两个较小的高斯。
  3. **剔除 (Remove / Prune)**：移除不透明度 $\alpha$ 低于阈值的近透明高斯，以及过大的冗余高斯。

##### (5) 快速前向渲染：基于 Tile 的光栅化 (Tile-based Rasterization, Pages 128–133)
1. **泼溅 (Splatting, 3D $\to$ 2D)**：将 3D 高斯椭球投影到 2D 像平面，形成 2D 椭圆及其包围盒。
2. **分块 (Tiling)**：将屏幕划分为互不重叠的图像块（如 $16 \times 16$ 像素的 Tile）。
3. **复制与深度排序 (Replication & Sorting)**：对跨越多个 Tile 的高斯进行复制，并在每个 Tile 内按深度**从前到后 (Front-to-back)** 排序。
4. **并行 Alpha Blending**：逐像素按深度顺序混合颜色：
   $$C = \sum_{i \in \mathcal{N}} c_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j)$$
   物理含义：当前高斯颜色 $\times$ 其不透明度 $\times$ 前方所有高斯遮挡后剩余的透射率。

---

### 5. 生成与三维重建的融合及世界模型前沿 (Pages 134–139)

1. **DreamFusion（文本生成 3D, Pages 135–137）**：
   - 无需任何 3D 标注数据，将 NeRF（随机采样相机视角渲染 2D 图像，加噪得到 $z_t$）与冻结的预训练 2D 文生图扩散模型（如 Imagen）结合。
   - 通过 **Score Distillation Sampling (SDS)** 将噪声预测残差 $\hat{\epsilon}_\phi(z_t | y; t) - \epsilon$ 直接反向传播到 NeRF 参数 $\theta$ 上，实现“用 2D 扩散先验雕刻 3D 场景”。
2. **TripoSR (Page 137)**：实现单张输入图像到高质量 3D 资产的极速前馈重建。
3. **世界模型 (World Models, Page 139)**：视频生成模型作为物理世界模拟器（如 Sora、GameNGen、NVIDIA Cosmos、DreamZero），结合生成建模与时空三维一致性预测未来交互状态。

---

## 本章公式与复杂度速查表

| 模块 / 算法 | 核心数学公式 | 关键参数 / 维度 | 时间/空间特性与核心优势 |
| :--- | :--- | :--- | :--- |
| **VAE 损失与 KL 闭式解** | $\mathcal{L} = \|x - \hat{x}\|^2 + \frac{1}{2}\sum_{i=1}^n (\Sigma_i^2 + \mu_i^2 - 1 - \log\Sigma_i^2)$ | 隐变量 $z \in \mathbb{R}^n$ | 单次前向采样 $O(1)$；连续隐空间但易模糊 |
| **VAE 重参数化** | $z = \mu + \sigma \odot \varepsilon,\quad \varepsilon \sim \mathcal{N}(0, I)$ | $\mu, \sigma, \varepsilon \in \mathbb{R}^n$ | 使随机采样节点对 $\mu, \sigma$ 可微 |
| **GAN Minimax 目标** | $\min_G \max_D \mathbb{E}_x[\log D(x)] + \mathbb{E}_z[\log(1 - D(G(z)))]$ | $D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x)+p_g(x)}$ | 单次前向生成锐利图像；存在 Mode Collapse 风险 |
| **CycleGAN 循环损失** | $\mathcal{L}_{\text{cyc}} = \mathbb{E}_x[\|F(G(x))-x\|_1] + \mathbb{E}_y[\|G(F(y))-y\|_1]$ | 双向生成器 $G, F$ | 无需成对数据即可保留原图几何结构 |
| **DDPM 前向闭式采样** | $x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t}\epsilon,\quad \bar{\alpha}_t = \prod_{s=1}^t (1-\beta_s)$ | 步数 $T$（通常数百至上千） | 训练可 $O(1)$ 随机采任意 $t$；推理需 $O(T)$ 步去噪 |
| **ControlNet 零卷积** | $y_c = y + \text{ZeroConv}(\text{ControlNet}(x)),\ W_0=0, b_0=0$ | $1 \times 1$ 卷积 | 第 0 步保护主干输出 $y_c=y$，但 $\nabla_W \neq 0$ |
| **NeRF 体渲染方程** | $C(\mathbf{r}) = \int_{t_n}^{t_f} T(t)\sigma(\mathbf{r}(t))\mathbf{c}(\mathbf{r}(t),\mathbf{d})dt,\ T(t)=e^{-\int_{t_n}^t \sigma ds}$ | 每条光线采样 $N$ 点 | 每像素需 $N$ 次 MLP 查询，渲染极慢 |
| **3DGS 协方差分解** | $\Sigma = R S S^T R^T$（$R$ 由四元数参数化） | 每个高斯 59 维（含 48 个 3 阶 SH） | 严格保证 $\Sigma \succeq 0$ 且避免万向节死锁 |
| **3DGS Alpha Blending** | $C = \sum_{i \in \mathcal{N}} c_i \alpha_i \prod_{j=1}^{i-1}(1 - \alpha_j)$ | $16 \times 16$ Tile 深度排序 | 基于光栅化并行渲染，速度达 100+ FPS |

---

## 高难度综合性练习题

### Part I. 单项选择题

**1.** 在变分自编码器 (VAE) 与传统确定性自编码器 (AE) 的对比及生成特性中，下列说法**正确**的是：
- **A.** 若将 VAE 损失函数中的 $D_{KL}(q_\phi(z|x) \| p(z))$ 项权重设为 0，VAE 仍能通过重参数化技巧保证隐空间无“空洞”，从而稳定生成逼真新图像。
- **B.** VAE 生成图像偏模糊的唯一原因在于使用了逐像素的 $L_2$ 重建损失，与先验分布 $p(z)$ 的形式无关。
- **C.** 采用重参数化技巧 $z = \mu + \sigma \odot \varepsilon$ ($\varepsilon \sim \mathcal{N}(0, I)$) 后，采样结果的随机性来源于与编码器参数 $\phi$ 无关的 $\varepsilon$，从而允许重建损失对 $\mu$ 和 $\sigma$ 求解无偏路径导数。
- **D.** 在测试生成阶段，VAE 需要将随机图像送入编码器获取 $\mu$ 和 $\sigma$，再采样 $z$ 送入解码器以生成新图像。

**2.** 关于 ControlNet 中引入的“零卷积 (Zero Convolution)”机制，以下分析**最准确**的是：
- **A.** 因为 $1 \times 1$ 卷积的权重 $W$ 和偏置 $b$ 均初始化为 0，在反向传播的第一步，损失对 $W$ 的梯度 $\frac{\partial \mathcal{L}}{\partial W}$ 也必然为 0，因此必须依赖偏置 $b$ 的非零梯度先更新 $b$ 才能激活 $W$。
- **B.** 零卷积在训练第 0 步时满足 $y_c = y + 0 = y$，从而完全保护预训练扩散主干模型的已有知识不被随机初始化的特征噪声破坏；同时只要其输入特征 $x \neq 0$ 且上游回传梯度非零，$\frac{\partial \mathcal{L}}{\partial W}$ 就不为 0，权重可立即更新。
- **C.** 零卷积会将预训练扩散主干的 U-Net 参数一起解冻并在第 0 步归零，从而从头联合微调整个 Stable Diffusion 模型。
- **D.** 零卷积只能用于处理 Canny 边缘图，无法用于 OpenPose 姿态或深度图等其他空间条件。

**3.** 在 3D Gaussian Splatting (3DGS) 的训练与渲染管线中，关于优化策略与几何表示的说法，**错误**的是：
- **A.** 直接对 $3 \times 3$ 协方差矩阵 $\Sigma$ 进行无约束梯度下降可能会破坏其正半定性 (PSD)，因此 3DGS 将其分解为 $\Sigma = RSS^TR^T$，并用四元数表示旋转 $R$ 以规避万向节死锁。
- **B.** 3DGS 使用 SfM（如 COLMAP）产生的稀疏点云作为初始化骨架，随后在训练中根据位置梯度大小对欠重建区域执行 Clone（克隆）、对过重建区域执行 Split（分裂），并剔除低不透明度高斯。
- **C.** 与 NeRF 必须沿每条光线密集采样并查询 MLP 不同，3DGS 将 3D 高斯投影至 2D 像平面，在 $16 \times 16$ Tile 内按深度排序后并行执行 Alpha Blending，从而实现 100+ FPS 实时渲染。
- **D.** 为使同一 3D 点在不同观察视角下呈现高光与反射变化，3DGS 为每个高斯存储固定不变的 3 维 $(R, G, B)$ 颜色向量，并通过修改不透明度 $\alpha$ 来模拟高光效果。

---

### Part II. 多项选择题（不定项，1–4 个正确选项）

**4.** 下列关于生成对抗网络 (GANs) 与 CycleGAN 的性质及训练现象的描述中，**正确**的有：
- **A.** 在原始 Minimax GAN 中，当固定生成器 $G$ 且判别器 $D$ 达到理论最优 $D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x)+p_g(x)}$ 时，若生成分布完全匹配真实分布 ($p_g = p_{\text{data}}$)，则 $D^*(x) \equiv 0.5$ 且目标函数 $V(D^*, G) = -\log 4$。
- **B.** 训练初期若判别器 $D$ 过于强大导致对假样本输出 $D(G(z)) \approx 0$，则生成器最小化 $\log(1 - D(G(z)))$ 时会面临严重的梯度消失问题。
- **C.** 在 CycleGAN 中，若移除循环一致性损失 $\mathcal{L}_{\text{cyc}}(G, F)$ 而仅保留对抗损失，生成器仍能保证输出图像与输入图像在空间结构上一一对应。
- **D.** 教材中展示的 CycleGAN 对抗损失采用最小二乘形式（LSGAN），即生成器最小化 $\mathbb{E}_{x}[(D(G(x)) - 1)^2]$，判别器最小化 $\mathbb{E}_{y}[(D(y) - 1)^2] + \mathbb{E}_{x}[D(G(x))^2]$。

**5.** 关于扩散模型 (Diffusion Models) 与 Latent Diffusion Model (LDM / Stable Diffusion) 的机制，下列叙述**正确**的有：
- **A.** 在 DDPM 前向过程中，若定义 $\alpha_t = 1 - \beta_t$ 且 $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$，则不需要从 $x_0$ 逐步迭代到 $x_t$，可直接由 $x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon$ 一步采样得到任意时刻的加噪样本。
- **B.** 在 DDPM 反向去噪公式 $x_{t-1} = \frac{1}{\sqrt{1-\beta_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\epsilon_\theta(x_t, t)\right) + \sigma_t \epsilon$ 中，$\sigma_t \epsilon$ 项的作用是引入随机性以提升生成结果的多样性。
- **C.** LDM (Stable Diffusion) 先用预训练的自编码器将图像压缩到低维潜空间，再在潜空间中运行去噪 U-Net，从而大幅降低了计算与显存开销。
- **D.** 在 LDM 中，文本提示词通过 Cross-Attention 机制注入 U-Net 各层，使去噪网络在每一步都能关注文本条件。

**6.** 关于 3DGS 前置阶段 Structure-from-Motion (SfM / COLMAP) 流程的各个步骤，下列对应关系**正确**的有：
- **A.** 特征匹配 (Feature Matching) 提取 SIFT 等关键点并按视觉相似性配对，但不可避免地会引入大量误匹配 (Outliers)。
- **B.** 几何验证 (Geometric Verification) 利用对极几何 (Epipolar Geometry) 约束与 RANSAC 算法过滤误匹配，保留内点 (Inliers)。
- **C.** 图像注册 (Image Registration) 使用 PnP (Perspective-n-Point) 算法，根据已知 3D 点及其 2D 像素坐标求解新加入相机的位姿。
- **D.** 光束法平差 (Bundle Adjustment) 固定所有相机位姿不变，仅单独优化 3D 稀疏点云坐标以最小化重投影误差。

**7.** 下列关于三维表示方法与前沿融合模型的对比中，**正确**的有：
- **A.** NeRF 体渲染方程 $C(\mathbf{r}) = \int_{t_n}^{t_f} T(t)\sigma(\mathbf{r}(t))\mathbf{c}(\mathbf{r}(t), \mathbf{d})dt$ 中的透射率 $T(t) = \exp(-\int_{t_n}^t \sigma(\mathbf{r}(s))ds)$ 随 $t$ 增大而单调非增，代表光线从 $t_n$ 传播到 $t$ 未撞击任何粒子的概率。
- **B.** 与 Mesh（拓扑固定、梯度优化难）和 SDF（难捕捉高频纹理）相比，3DGS 兼具显式表示的易编辑性与全流程可微优化能力。
- **C.** 在 DreamFusion 中，为了从文本生成 3D 资产，需要预先收集大量“文本—3D 网格”配对数据集来直接监督训练 NeRF。
- **D.** 在 DreamFusion 的训练中，3D 模型渲染出的图像加上随机噪声后输入冻结的 2D 扩散模型，利用噪声残差梯度 $\hat{\epsilon}_\phi(z_t|y;t) - \epsilon$ 反向传播更新 NeRF 权重。

---

### Part III. 计算与推导题

**8. (VAE 闭式 KL 散度、重参数化梯度与 DDPM 前向采样计算)**
- **(a)** 设某 VAE 的隐空间维度 $n = 2$，先验分布为标准正态分布 $p(z) = \mathcal{N}(0, I_2)$。对某输入样本 $x$，编码器输出的均值向量为 $\mu = [1, -2]^T$，对角方差向量为 $\sigma^2 = [1, 4]^T$（即 $\Sigma_1^2 = 1, \Sigma_2^2 = 4$）。请写出并计算此时先验正则项 $D_{KL}(q_\phi(z|x) \| p(z))$ 的精确值（保留 $\ln$ 形式及近似小数）。
- **(b)** 采得外部标准正态噪声 $\varepsilon = [0.5, -1.0]^T$。请利用重参数化技巧计算隐变量 $z$；若某简化解码器在当前样本上的重建损失关于 $z$ 的形式为 $\mathcal{L}_{\text{rec}}(z) = \frac{1}{2}\|z\|_2^2$，请计算梯度 $\frac{\partial \mathcal{L}_{\text{rec}}}{\partial \mu}$ 与 $\frac{\partial \mathcal{L}_{\text{rec}}}{\partial \sigma}$。
- **(c)** 现有一 3 步前向扩散过程 (DDPM)，方差调度为 $\beta_1 = 0.1, \beta_2 = 0.2, \beta_3 = 0.5$。请计算 $\alpha_1, \alpha_2, \alpha_3$ 以及累积乘积 $\bar{\alpha}_3$，并写出第 3 步状态 $x_3$ 关于原始图像 $x_0$ 与标准正态噪声 $\epsilon \sim \mathcal{N}(0, I)$ 的闭式表达式。

**9. (GAN 最优判别器推导与 3DGS Alpha Blending 数值计算)**
- **(a)** 给定真实数据分布 $p_{\text{data}}(x)$ 与固定生成器 $G$ 诱导的生成分布 $p_g(x)$，GAN 的目标函数可写为：
  $$V(D, G) = \int_x \left[ p_{\text{data}}(x)\log D(x) + p_g(x)\log\big(1 - D(x)\big) \right] dx$$
  请推导最大化 $V(D, G)$ 的理论最优判别器 $D^*_G(x)$，并证明当 $D = D^*_G$ 时，$V(D^*_G, G) = -\log 4 + 2 \cdot \text{JSD}(p_{\text{data}} \| p_g)$。（提示：$\text{JSD}(P \| Q) = \frac{1}{2}D_{KL}\big(P \,\|\, \frac{P+Q}{2}\big) + \frac{1}{2}D_{KL}\big(Q \,\|\, \frac{P+Q}{2}\big)$）。
- **(b)** 在 3D Gaussian Splatting 的光栅化阶段，某像素对应的射线从前到后依次穿过 3 个已排序的 2D 高斯（编号 $i = 1, 2, 3$），它们在该像素处的不透明度分别为 $\alpha_1 = 0.5, \alpha_2 = 0.4, \alpha_3 = 0.8$，视角相关 RGB 颜色分别为 $c_1 = [1, 0, 0]^T$（红）、$c_2 = [0, 1, 0]^T$（绿）、$c_3 = [0, 0, 1]^T$（蓝）。请利用 Alpha Blending 公式计算该像素最终合成的颜色向量 $C$，以及穿过这 3 个高斯后剩余的背景透射率 $T_4$。

---

### Part IV. 综合简答与设计题

**10.** 请系统对比 **VAE、GAN、Diffusion Model (含 LDM)** 三大生成模型家族：
1. 为什么在相同数据集上训练时，VAE 容易生成“模糊”的样本，而 GAN 容易出现“模式坍塌 (Mode Collapse)”？请分别从**优化目标**与**分布匹配机制**的角度解释。
2. 为什么说 Latent Diffusion Model (Stable Diffusion) 实质上是 **VAE 与 Diffusion Model 的优势互补结合**？若要在此基础上实现“严格按输入人物骨架姿势生成图像”，应如何设计架构并解释核心连接层（Zero Convolution）如何避免破坏预训练模型？

**11.** 某团队计划构建一个面向移动端的室外大场景三维重建与实时漫游系统（要求推理帧率 $\ge 60$ FPS，且能真实还原建筑玻璃幕墙随视角变化的反光高光）：
1. 在 **NeRF** 与 **3D Gaussian Splatting (3DGS)** 之间，应选择哪种技术路线？请从渲染机制与实时性瓶颈角度说明理由。
2. 请完整梳理该方案从原始多视角手机照片到最终可实时渲染场景的端到端流水线（涵盖 SfM 初始化、3D 高斯视角相关颜色建模、正半定协方差参数化、自适应密度控制策略）。
3. 若训练过程中发现某面纯色白墙出现了“单个巨大椭球覆盖大面积区域导致边缘锯齿”，以及某些树叶细节缺失，3DGS 的自适应密度控制 (Densification) 分别会采取什么操作来修正这两种现象？

---

## 参考答案与深度解析

### Part I. 单项选择题解析

**1. 答案：C**
- **A 错误**：若去掉 $D_{KL}$ 项，VAE 退化为带有随机噪声的普通自编码器，编码器会把不同样本的 $\mu$ 推向无穷远且令 $\sigma \to 0$ 以最小化重建误差，隐空间依然存在大量空白“空洞”，无法从 $\mathcal{N}(0, I)$ 稳定采样生成。
- **B 错误**：VAE 模糊有两个主要原因（教材第 37 页）：① 单峰高斯先验对多模态数据的平均效应；② 逐像素 $L_2$ 重建损失带来的平滑效应。并非“唯一原因”。
- **C 正确**：重参数化技巧 $z = \mu + \sigma \odot \varepsilon$ 将随机性转移到外部独立变量 $\varepsilon$，使采样结果成为 $\mu, \sigma$ 的确定性可微函数，梯度得以反向传播。
- **D 错误**：测试生成阶段**不需要编码器**，直接从先验 $z \sim \mathcal{N}(0, I)$ 采样并送入解码器即可。

**2. 答案：B**
- **A 错误**：对于 $y_{\text{zero}} = Wx + b$，即使初始化 $W=0, b=0$，只要输入 $x \neq 0$ 且上游梯度 $\frac{\partial \mathcal{L}}{\partial y_{\text{zero}}} \neq 0$，就有 $\frac{\partial \mathcal{L}}{\partial W} = \frac{\partial \mathcal{L}}{\partial y_{\text{zero}}} x^T \neq 0$，权重 $W$ 在第 1 步即可获得非零梯度并更新。
- **B 正确**：完全符合零卷积“第 0 步输出严格为 0 以保护预训练主干、同时权重梯度非零以允许学习”的设计原理（教材第 78 页）。
- **C 错误**：ControlNet **锁死 (Lock)** 预训练扩散主干参数，只训练复制出来的编码层副本与零卷积，不会把主干归零。
- **D 错误**：ControlNet 可适配 OpenPose、Canny 边缘、Depth 深度图等多种空间条件（教材第 76 页）。

**3. 答案：D**
- **A 正确**：$\Sigma = R S S^T R^T$ 保证正半定，四元数避免万向节死锁。
- **B 正确**：SfM 稀疏点云初始化 + 基于位置梯度的 Clone / Split + 低不透明度 Prune。
- **C 正确**：Tile-based 光栅化与 Alpha Blending 是 3DGS 实现 100+ FPS 的核心。
- **D 错误**：固定 RGB 无法随视角变化呈现高光反射；3DGS 为每个高斯存储的是**球谐函数 (Spherical Harmonics, SH) 系数**（通常 3 阶共 48 个数），从而根据观察方向计算视角相关颜色（教材第 115–117 页）。

---

### Part II. 多项选择题解析

**4. 答案：A, B, D**
- **A 正确**：代入 $p_g = p_{\text{data}}$ 得 $D^*(x) = \frac{p}{p+p} = 0.5$，$V = \mathbb{E}[\log 0.5] + \mathbb{E}[\log 0.5] = -2\log 2 = -\log 4$。
- **B 正确**：当 $D(G(z)) \to 0$ 时，$\log(1 - D(G(z)))$ 梯度趋近于 0（饱和），因此实践常改用最大化 $\log D(G(z))$ 或 LSGAN。
- **C 错误**：若移除 $\mathcal{L}_{\text{cyc}}$，仅靠对抗损失无法约束映射的双射结构，生成器 $G$ 可忽略输入 $x$ 的空间结构而只输出少数能骗过 $D_Y$ 的样本（严重 Mode Collapse）。
- **D 正确**：与教材第 55 页 CycleGAN 的 LSGAN 对抗损失公式完全一致。

**5. 答案：A, B, C, D**
- **A 正确**：DDPM 前向过程的高斯马尔可夫链具有闭式边缘分布 $q(x_t|x_0) = \mathcal{N}(\sqrt{\bar{\alpha}_t}x_0, (1-\bar{\alpha}_t)I)$。
- **B 正确**：见教材第 67 页标注：“A randomness term that introduces more diversity”。
- **C 正确**：LDM 利用 VAE 将像素压缩至潜空间，极大降低 U-Net 计算成本（教材第 75 页）。
- **D 正确**：Cross-Attention 将文本编码器的特征注入 U-Net 各层（教材第 75 页）。

**6. 答案：A, B, C**
- **A 正确**：基于局部视觉相似性的特征匹配必然包含误匹配（Outliers）。
- **B 正确**：对极几何提供物理约束，RANSAC 迭代剔除外点。
- **C 正确**：PnP 利用已知 3D-2D 对应点求解新相机的旋转与平移位姿。
- **D 错误**：Bundle Adjustment (BA) 是**联合优化所有相机位姿和所有 3D 点坐标**，而非固定相机位姿（教材第 107 页）。

**7. 答案：A, B, D**
- **A 正确**：因为 $\sigma \ge 0$，积分 $\int_{t_n}^t \sigma ds$ 单调非减，故 $T(t) = \exp(-\int_{t_n}^t \sigma ds) \in [0, 1]$ 单调非增。
- **B 正确**：见教材第 99–100 页各 3D 表示方法对比。
- **C 错误**：DreamFusion 的核心突破正是**无需 3D 配对训练数据**，而是借助预训练 2D 文生图扩散模型的先验来优化 3D NeRF。
- **D 正确**：见教材第 137 页流程图，Render $\to$ 加噪 $\to$ 冻结的 Imagen U-Net $\to$ 残差 $\hat{\epsilon}_\phi(z_t|y;t)-\epsilon$ 反向传播至 NeRF 权重。

---

### Part III. 计算与推导题解析

**8. 解析：**
- **(a) KL 散度计算**：
  由对角高斯 KL 散度公式：
  $$D_{KL}(q_\phi(z|x) \| p(z)) = \frac{1}{2}\sum_{i=1}^2 \left(\Sigma_i^2 + \mu_i^2 - 1 - \ln \Sigma_i^2\right)$$
  - 当 $i=1$：$\Sigma_1^2 = 1, \mu_1 = 1 \implies 1 + 1^2 - 1 - \ln 1 = 1$。
  - 当 $i=2$：$\Sigma_2^2 = 4, \mu_2 = -2 \implies 4 + (-2)^2 - 1 - \ln 4 = 7 - 2\ln 2$。
  - 总和：
    $$D_{KL} = \frac{1}{2}\big(1 + 7 - 2\ln 2\big) = 4 - \ln 2 \approx 4 - 0.6931 = 3.3069$$
- **(b) 重参数化与梯度计算**：
  由 $\sigma^2 = [1, 4]^T$ 得标准差 $\sigma = [1, 2]^T$。
  $$z = \mu + \sigma \odot \varepsilon = \begin{bmatrix} 1 \\ -2 \end{bmatrix} + \begin{bmatrix} 1 \\ 2 \end{bmatrix} \odot \begin{bmatrix} 0.5 \\ -1.0 \end{bmatrix} = \begin{bmatrix} 1.5 \\ -4.0 \end{bmatrix}$$
  重建损失 $\mathcal{L}_{\text{rec}}(z) = \frac{1}{2}(z_1^2 + z_2^2)$，故 $\frac{\partial \mathcal{L}_{\text{rec}}}{\partial z} = z = [1.5, -4.0]^T$。
  由链式法则：
  $$\frac{\partial \mathcal{L}_{\text{rec}}}{\partial \mu} = \frac{\partial \mathcal{L}_{\text{rec}}}{\partial z} \odot \frac{\partial z}{\partial \mu} = \begin{bmatrix} 1.5 \\ -4.0 \end{bmatrix} \odot \begin{bmatrix} 1 \\ 1 \end{bmatrix} = \begin{bmatrix} 1.5 \\ -4.0 \end{bmatrix}$$
  $$\frac{\partial \mathcal{L}_{\text{rec}}}{\partial \sigma} = \frac{\partial \mathcal{L}_{\text{rec}}}{\partial z} \odot \varepsilon = \begin{bmatrix} 1.5 \\ -4.0 \end{bmatrix} \odot \begin{bmatrix} 0.5 \\ -1.0 \end{bmatrix} = \begin{bmatrix} 0.75 \\ 4.0 \end{bmatrix}$$
- **(c) DDPM 前向采样闭式计算**：
  $$\alpha_1 = 1 - 0.1 = 0.9,\quad \alpha_2 = 1 - 0.2 = 0.8,\quad \alpha_3 = 1 - 0.5 = 0.5$$
  $$\bar{\alpha}_3 = \alpha_1 \alpha_2 \alpha_3 = 0.9 \times 0.8 \times 0.5 = 0.36$$
  于是 $\sqrt{\bar{\alpha}_3} = \sqrt{0.36} = 0.6$，$\sqrt{1 - \bar{\alpha}_3} = \sqrt{1 - 0.36} = \sqrt{0.64} = 0.8$。
  因此 $x_3$ 的闭式表达式为：
  $$x_3 = 0.6 x_0 + 0.8 \epsilon,\quad \epsilon \sim \mathcal{N}(0, I)$$

**9. 解析：**
- **(a) GAN 最优判别器与 JS 散度证明**：
  对任意固定 $x$，最大化被积函数 $f(y) = a \ln y + b \ln(1 - y)$，其中 $a = p_{\text{data}}(x) \ge 0, b = p_g(x) \ge 0, y = D(x) \in (0, 1)$。
  令一阶导数为 0：
  $$f'(y) = \frac{a}{y} - \frac{b}{1 - y} = 0 \implies a(1 - y) = by \implies y^* = \frac{a}{a + b}$$
  二阶导数 $f''(y) = -\frac{a}{y^2} - \frac{b}{(1-y)^2} < 0$，确为极大值。故最优判别器为：
  $$D^*_G(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)}$$
  将其代回 $V(D^*_G, G)$，并记混合分布 $M(x) = \frac{p_{\text{data}}(x) + p_g(x)}{2}$：
  $$\begin{aligned}
  V(D^*_G, G) &= \int_x p_{\text{data}}(x) \log\frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)} dx + \int_x p_g(x) \log\frac{p_g(x)}{p_{\text{data}}(x) + p_g(x)} dx \\
  &= \int_x p_{\text{data}}(x) \log\frac{p_{\text{data}}(x)}{2 M(x)} dx + \int_x p_g(x) \log\frac{p_g(x)}{2 M(x)} dx \\
  &= -\log 2 \int_x p_{\text{data}}(x)dx - \log 2 \int_x p_g(x)dx + D_{KL}(p_{\text{data}} \| M) + D_{KL}(p_g \| M) \\
  &= -\log 4 + 2 \cdot \text{JSD}(p_{\text{data}} \| p_g)
  \end{aligned}$$
  证毕。
- **(b) 3DGS Alpha Blending 数值计算**：
  利用公式 $C = \sum_{i=1}^3 c_i \alpha_i T_i$，其中 $T_i = \prod_{j=1}^{i-1}(1 - \alpha_j)$：
  - $i = 1$：$T_1 = 1$，有效权重 $w_1 = \alpha_1 T_1 = 0.5 \times 1 = 0.5$，颜色贡献 $0.5 \times [1, 0, 0]^T = [0.5, 0, 0]^T$。
  - $i = 2$：$T_2 = 1 - \alpha_1 = 1 - 0.5 = 0.5$，有效权重 $w_2 = \alpha_2 T_2 = 0.4 \times 0.5 = 0.2$，颜色贡献 $0.2 \times [0, 1, 0]^T = [0, 0.2, 0]^T$。
  - $i = 3$：$T_3 = T_2(1 - \alpha_2) = 0.5 \times (1 - 0.4) = 0.3$，有效权重 $w_3 = \alpha_3 T_3 = 0.8 \times 0.3 = 0.24$，颜色贡献 $0.24 \times [0, 0, 1]^T = [0, 0, 0.24]^T$。
  - 最终合成像素颜色：
    $$C = [0.5,\ 0.2,\ 0.24]^T$$
  - 剩余背景透射率：
    $$T_4 = T_3(1 - \alpha_3) = 0.3 \times (1 - 0.8) = 0.06$$
    （校验：$w_1 + w_2 + w_3 + T_4 = 0.5 + 0.2 + 0.24 + 0.06 = 1.00$，能量守恒）。

---

### Part IV. 综合简答与设计题解析

**10. 参考答案要点：**
1. **VAE 模糊 vs. GAN 模式坍塌的机理差异**：
   - **VAE 模糊**：① KL 正则项强迫多模态真实数据映射到单峰标准高斯先验中，不同模态在隐空间边缘被迫重叠；② 逐像素 $L_2$ 重建损失在面对不确定性时倾向于输出所有可能结果的**条件均值**，从而抹平高频纹理；等价于“宁可覆盖所有模态（Mode-covering）也要避免似然惩罚”。
   - **GAN 模式坍塌**：GAN 本质是极小极大博弈，生成器 $G$ 只需生成能骗过判别器 $D$ 的样本即可获得低损失，而没有显式机制强制覆盖全部真实数据模态（Mode-seeking）；若 $G$ 发现某几个特定样本能欺骗当前 $D$，就会塌缩到这几个模态上反复输出。
2. **LDM 与 ControlNet 架构设计**：
   - **LDM 互补性**：先利用 **VAE** 编码器将高维图像无损/低损压缩到紧凑的潜空间，克服了像素空间扩散计算量爆炸的缺陷；再在潜空间中运行 **Diffusion U-Net**（辅以 Cross-Attention 注入文本条件），避免了 VAE 直接生成像素导致的模糊问题。
   - **骨骼姿态控制设计**：采用 **ControlNet**，锁死预训练 LDM 的 U-Net 参数，复制一份可训练的 U-Net 编码器副本接收 OpenPose 提取的骨骼图，并通过 **Zero Convolution**（$W=0, b=0$ 的 $1\times 1$ 卷积）连接回主干跳跃连接。
   - **保护机制**：第 0 步时零卷积输出严格为 0，主干特征 $y_c = y + 0 = y$ 完全不受随机初始化影响；同时因输入特征非零，损失对 $W$ 的梯度 $\frac{\partial \mathcal{L}}{\partial W} \neq 0$，可立即开始端到端微调学习姿态控制。

**11. 参考答案要点：**
1. **技术路线选择**：应选择 **3D Gaussian Splatting (3DGS)**。原因：NeRF 虽画质高，但每个像素都需沿光线密集采样并逐点查询 MLP，算力消耗极大，难以在移动端达到 $\ge 60$ FPS；3DGS 采用显式高斯原语 + 基于 $16\times 16$ Tile 的可微光栅化（Alpha Blending），推理无需神经网络前向查询，可达 100+ FPS。
2. **端到端流水线**：
   - **SfM 初始化 (COLMAP)**：提取 SIFT 特征并匹配 $\to$ 对极几何 + RANSAC 过滤外点 $\to$ PnP 注册新相机 $\to$ 三角化得 3D 点 $\to$ Bundle Adjustment (BA) 联合优化相机位姿与稀疏点云作为高斯初始骨架。
   - **视角相关高光建模**：为每个 3D 高斯配置 3 阶球谐函数 (SH) 系数（每通道 16 个、共 48 个参数），根据相机观察方向动态计算 RGB 颜色以还原玻璃幕墙反光。
   - **协方差正半定参数化**：分解 $\Sigma = RSS^TR^T$，用对角缩放 $S$ 与**四元数**（表示旋转 $R$，防万向节死锁）进行无约束梯度下降，确保 $\Sigma$ 恒正半定。
   - **渲染**：3D 高斯投影至 2D 椭圆 $\to$ 划分 $16\times 16$ Tile 并按深度从前到后排序 $\to$ 并行 Alpha Blending 合成像素。
3. **自适应密度控制对两种异常的修正**：
   - **大椭球覆盖白墙（过重建, Over-reconstruction）**：该区域位置梯度较高且高斯尺度大，触发 **Split（分裂）** 操作，将大高斯分裂为多个小高斯以精细贴合边缘。
   - **树叶细节缺失（欠重建, Under-reconstruction）**：该区域位置梯度较高但高斯尺度小，触发 **Clone（克隆）** 操作，复制高斯并沿梯度方向移动以填补缺失的几何细节。（此外对低不透明度 $\alpha$ 的冗余浮点执行 **Remove/Prune** 剔除）。
