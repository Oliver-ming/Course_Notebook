# AIAA 3201 Introduction to Computer Vision：第 8 课 循环神经网络与 Transformer（Recurrent Neural Networks & Transformers）

> **对应课件**：`PDF/transformer-v2 .pdf`（共 164 页）  
> **配套实验**：`Lab/lab_week08_student.zip`（Vanilla RNN Cell, Scaled Dot-Product Attention, Positional Encoding 与热力图可视化）  
> **配套练习**：`../Practice/第8课_循环神经网络与Transformer_练习.ipynb`  
> **考纲权重 & 难度提示**：**极高权重（2025 期末直接占 ≥ 18 分）**。直接覆盖 2025 期末单选题 `I.4`（ViT 分块机制）、`I.5`（自注意力复杂度 $O(N^2)$）、`I.9`（置换等变性与位置编码）、多选题 `II.9`（$QK^\top$ 计算与 $O(N^2)$ 显存瓶颈）、计算题 `III.3`（$2\times 2$ 缩放点积注意力精确符号手算）以及简答题 `IV.2`（CNN vs. ViT 归纳偏置、数据量与计算规模对比）。

---

## 一、 本章知识框架与核心脉络

![第8课知识脉络图](images/ch08_roadmap.svg)

本章共 164 页，沿“**为何需要序列架构 $\to$ RNN 及其瓶颈 $\to$ 注意力机制如何打破瓶颈 $\to$ 现代 Transformer 架构 $\to$ 视觉 Transformer（ViT）与自监督 DINO**”五级递进展开：

| 模块 | 课件页码 | 核心内容与承上启下关系 | 对应考点 / Lab |
| :--- | :--- | :--- | :--- |
| **1. 课前回顾：残差与优化** | p.2–18 | ResNet 残差连接；SGD 三大痛点 $\to$ Momentum / AdaGrad / RMSProp / Adam；Dropout 集成观与迁移学习矩阵 | Quiz 1 (p.17–18)；2025 I.7, II.2, II.8 |
| **2. RNN 与序列瓶颈** | p.19–71 | 变长序列任务；Elman RNN 隐状态递推；4 种计算图；图像描述（Captioning）中的固定向量**信息瓶颈** | Lab 8 Task 1；2025 预备背景 |
| **3. 视觉/NLP 注意力到通用层** | p.72–119 | Show, Attend & Tell；Bahdanau 对齐；通用注意力四步演进（空间拉平 $\to$ 点积 $\to$ $1/\sqrt{d_k}$ 缩放 $\to$ Q/K/V 投影） | Lab 8 Task 2；2025 III.3 符号计算 |
| **4. Self-Attention 与 Transformer** | p.120–148 | **置换等变性**；正弦位置编码；Causal Mask（$-\infty$ 掩蔽）；Multi-Head；Encoder/Decoder 与 LayerNorm vs BatchNorm | Lab 8 Task 3；2025 I.5, I.9, II.9 |
| **5. ViT 与自监督 DINO** | p.149–164 | 逐像素复杂度爆炸 $\to$ Patchify 分块；`[CLS]` + 位置编码；CNN vs ViT 归纳偏置拐点；DINO 动量师生自蒸馏 | 2025 I.4, IV.2（10 分大题） |

---

## 二、 核心概念与底层原理精讲

### 2.1 课前回顾：残差学习、优化器演进与泛化（p.2–18）

1. **ResNet 残差动机（p.3；Exam 2025 I.7）**：
   深度网络堆叠后并非因过拟合、而是因**优化退化**导致训练误差反而上升。残差块令输出为 $H(x) = F(x) + x$，一方面学习恒等映射附近的微扰 $F(x) \to 0$ 比直接拟合 $H(x)=x$ 更容易；另一方面反向传播时梯度包含恒等通路 $\frac{\partial H}{\partial x} = \frac{\partial F}{\partial x} + I$，形成不衰减的“梯度高速公路”。
2. **SGD 的三大病症与自适应优化器演进（p.4–12）**：
   - **病症 1（高条件数病态曲率，p.5）**：损失面在某方向极陡、另一方向极缓（Hessian 最大与最小奇异值比值极大），导致 SGD 在陡峭方向剧烈震荡、沿平坦谷底龟速前行。
   - **病症 2（局部极小与鞍点，p.6）**：高维空间中绝大多数零梯度点不是局部极小而是**鞍点（Saddle Point）**，梯度为零会直接卡死原始 SGD。
   - **病症 3（Minibatch 采样噪声，p.7）**：随机抽样梯度方向抖动剧烈。
   - **演进药方（p.8–12）**：
     - **SGD + Momentum（p.8）**：引入速度 $v_{t+1} = \rho v_t + \nabla f(x_t)$，$x_{t+1} = x_t - \alpha v_{t+1}$（$\rho \in \{0.9, 0.99\}$），惯性冲过鞍点并抵消震荡分量。注意：**Momentum 并不给不同参数分配独立的自适应学习率**（Quiz 1, p.17–18）。
     - **AdaGrad（p.9）**：逐元素累加梯度平方 $G_t = G_{t-1} + g_t \odot g_t$，步长除以 $\sqrt{G_t} + \epsilon$。**致命缺陷**：分母单调递增永不衰减，训练后期学习率趋近于 $0$（Quiz 1 正确选项 B）。
     - **RMSProp（p.10）**：将累加改为指数滑动平均 $G_t = \rho G_{t-1} + (1-\rho) g_t \odot g_t$，只记住近期梯度尺度，修复过早停滞。
     - **Adam（p.11–12）**：融合 Momentum（一阶矩 $m_t$）与 RMSProp（二阶矩 $v_t$），并加入**零初始化偏差修正（Bias Correction）**：
       $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad \theta_{t+1} = \theta_t - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$
       （常用起点：$\beta_1=0.9, \beta_2=0.999, \alpha \in \{10^{-3}, 5\times 10^{-4}\}$）。
3. **正则化与迁移学习（p.13–16）**：
   - **Early Stopping（p.13）**：按验证集精度峰值保存快照。
   - **Dropout（p.14）**：每轮以概率 $p$ 随机掩蔽神经元，等价于对 $2^D$ 个共享参数的稀疏子网络做**隐式集成（Implicit Ensemble）**（Exam 2025 II.8）。
   - **Data Augmentation（p.15）** 与 **迁移学习 2×2 决策矩阵（p.16）**：数据少且域相似 $\to$ 仅训顶层线性分类器；数据少且域差异大 $\to$ 从不同浅/中层抽取特征；数据多且相似 $\to$ 微调少数高层；数据多且差异大 $\to$ 微调更多层或全网微调。

---

### 2.2 循环神经网络（RNN）与序列信息瓶颈（p.19–71）

1. **为什么 CNN 不够用？（p.20–25）**：标准前馈网络与 CNN 预设固定输入/输出尺寸，而图像描述（Image $\to$ 变长词序列）、动作识别（变长视频帧 $\to$ 类别）、视频描述（变长帧 $\to$ 变长句子）均要求**变长输入/输出映射**。
2. **Vanilla / Elman RNN 核心递推（p.26–36）**：
   维护内部隐状态 $h_t$，在所有时间步**共享同一组权重参数** $(W_{hh}, W_{xh}, W_{hy})$：
   $$h_t = f_W(h_{t-1}, x_t) = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b_h), \qquad y_t = W_{hy} h_t + b_y$$
   展开为计算图后，反向传播沿时间步逆向累积梯度（BPTT, Backpropagation Through Time）。由于每步都要乘以 $W_{hh}^\top \text{diag}(1 - h_t^2)$，极易发生**梯度爆炸或梯度消失**（引出 LSTM/GRU 的门控加法通路，p.130）。
3. **四种计算图范式（p.37–44）**：
   - **Many-to-Many（同步，p.37–39）**：逐帧视频分类，每步计算损失 $L_t$ 并求和。
   - **Many-to-One（p.40–41）**：视频动作分类，仅用最终状态 $h_T$ 预测类别。
   - **One-to-Many（p.42）**：图像描述生成，输入一张图产出词序列。
   - **Seq2Seq = Many-to-One + One-to-Many（p.43–44）**：编码器把输入序列压缩进单一向量 $h_T$，解码器再由 $h_T$ 展开生成输出序列。
4. **语言模型采样与图像描述（p.45–71）**：
   - 字符级语言模型（p.45–51）：训练时用交叉熵监督下一步字符；测试时按 Softmax 概率分布自回归采样并喂回下一步输入。
   - CNN+RNN 图像描述（p.56–67）：将 CNN 提取的图像特征通过 $W_{ih} v$ 注入初始或每步隐状态（p.60：`h = tanh(Wxh * x + Whh * h + Wih * v)`），以 `<START>` 启动、`<END>` 终止。
   - **信息瓶颈（p.53–55, 68–71, 81）**：当把整幅图像或长视频压缩为单个全局特征向量 $c$ 时，空间细节（“哪里有什么”）全部丢失，生成长描述时早期信息严重遗忘。

---

### 2.3 从时空注意力到通用注意力层（p.72–119）

![第8课核心机制图](images/ch08_attention_vit.svg)

1. **视觉与 NLP 中的软/硬注意力（p.74–101）**：
   - **Show, Attend and Tell（p.75–93）**：保留 CNN 倒数第二层的空间网格特征 $z \in \mathbb{R}^{H \times W \times D}$。在解码第 $t$ 步，用前一步隐状态 $h_{t-1}$ 对每个网格位置 $(i, j)$ 计算对齐分数 $e_{t,i,j} = f_{\text{att}}(h_{t-1}, z_{i,j})$，经 Softmax 归一化为权重 $a_{t,i,j}$（满足 $a_{t,i,j}>0$ 且 $\sum_{i,j} a_{t,i,j} = 1$），加权求和得到**随时间动态变化的上下文向量**：
     $$c_t = \sum_{i,j} a_{t,i,j} z_{i,j}$$
   - **Soft Attention vs. Hard Attention（p.92）**：Soft Attention 对所有网格求期望，全过程**可微**、无需任何人工注意力标注即可端到端训练；Hard Attention 每次只采样单个离散位置，不可微，必须借助**强化学习（REINFORCE）**估计梯度。
   - **Bahdanau Attention（p.94–101）**：在法语 $\to$ 英语等机器翻译中，无需对齐标注即可自动学会跨语序的词级对齐矩阵。
2. **通用注意力层（General Attention Layer）的四步抽象（p.102–119）**：
   - **Step 1（空间拉平，p.108）**：把 $H \times W$ 网格拉平为长度为 $N = H \cdot W$ 的向量集合 $X \in \mathbb{R}^{N \times D}$。注意：**单一查询加权求和层对输入集合 $X$ 的顺序是置换不变的（Permutation Invariant）**。
   - **Step 2（点积替代 MLP + 尺度缩放，p.109–110, 117–119）**：用高效点积 $e_i = (q \cdot k_i)/\sqrt{d_k}$ 替代昂贵的双层 MLP。
   - **Step 3（多查询并行化，p.111）**：同时传入 $M$ 个查询向量 $Q \in \mathbb{R}^{M \times d_k}$，一次矩阵乘算出 $M \times N$ 的全部对齐分数。
   - **Step 4（K/V 线性投影解耦，p.112–116）**：输入 $X$ 既要参与相似度匹配（被查询），又要提供加权内容。通过两个独立全连接层分别生成 Key 与 Value：$K = X W_k$，$V = X W_v$，从而允许输出维度 $d_v$ 与键维度 $d_k$ 解耦。

> **【第一性原理重讲】为什么必须除以 $\sqrt{d_k}$？（p.117–119；Lab 8 思考题）**  
> 假设查询向量 $q \in \mathbb{R}^{d_k}$ 与键向量 $k \in \mathbb{R}^{d_k}$ 的各分量彼此独立，均值为 $0$、方差为 $1$。则点积 $s = \sum_{r=1}^{d_k} q_r k_r$ 的期望为 $0$，而方差为：
> $$\text{Var}(s) = \sum_{r=1}^{d_k} \text{Var}(q_r k_r) = \sum_{r=1}^{d_k} \mathbb{E}[q_r^2]\mathbb{E}[k_r^2] = d_k$$
> 当 $d_k$ 很大（如 $d_k = 64$ 或 $512$）时，点积标准差高达 $\sqrt{d_k}$，部分元素落入极大正值或极小负值区间。经过 $\text{softmax}$ 后，最大分量概率迅速逼近 $1$、其余趋近 $0$，形成尖锐的 One-hot 分布；此时 $\text{softmax}$ 的雅可比矩阵 $\text{diag}(a) - a a^\top \to \mathbf{0}$，导致反向传播**梯度几乎完全消失**！除以 $\sqrt{d_k}$ 将对齐分数的方差精准拉回 $\text{Var}(s/\sqrt{d_k}) = d_k / d_k = 1$，使 Softmax 处于梯度丰沛的线性敏感区。

---

### 2.4 Self-Attention、位置编码与 Transformer 架构（p.120–148）

1. **Self-Attention（p.120）**：
   令 Query 也由同一组输入 $X \in \mathbb{R}^{N \times D}$ 经线性投影产生：$Q = X W_q$，则：
   $$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

> **【第一性原理重讲】Permutation Invariance vs. Permutation Equivariance（p.108, p.121；Exam 2025 I.9）**  
> **务必严格区分两个概念**：  
> - **置换不变性（Permutation Invariance）**：$f(PX) = f(X)$，输出完全不随输入行顺序改变（例如仅含单个固定 Query 的 Pooling Attention 或无位置编码的全局均值池化）。  
> - **置换等变性（Permutation Equivariance）**：$f(PX) = P f(X)$，对 $N$ 个输入 Token 做行置换 $P$，对应输出矩阵 $Y$ 的 $N$ 行也随之做**完全相同的置换 $P$**。  
> **Self-Attention 是严格的置换等变函数**！若不加位置编码，两幅图拥有完全相同的一组 Patch 只是空间排布完全打乱（例如把狗头和狗尾对调），Self-Attention 在每一层输出的特征向量集合与原图仅差一个对应置换，后续全局池化或 `[CLS]` 聚合后将**完全无法分辨空间布局差异**！这就是 2025 期末 I.9 选择题 (A) 的底层数学原理。

2. **位置编码（Positional Encoding, p.122–126；Lab 8 Task 3）**：
   - 四大设计准则（p.122）：(1) 唯一性（每个位置编码唯一）；(2) 任意两步间距离在不同序列长度下保持一致；(3) 数值有界且能自然外推到比训练集更长的序列；(4) 确定性。
   - 两种实现选项（p.123–126）：
     1. **可学习查找表（Learnable Lookup Table）**：参数量 $T_{\max} \times d$，无法直接外推超过 $T_{\max}$ 的长度（ViT 常用）。
     2. **正弦/余弦固定位置编码（Vaswani et al., 2017）**：对位置 $t \in [0, T)$ 和维度Pair索引 $k \in \{0, 1, \dots, d/2 - 1\}$：
        $$\text{PE}(t, 2k) = \sin(\omega_k t), \qquad \text{PE}(t, 2k+1) = \cos(\omega_k t), \qquad \omega_k = \frac{1}{10000^{2k / d_{\text{model}}}}$$
   - **【真知拓展】为何 $\sin/\cos$ 能表示相对位置？** 利用和差化积公式，位置 $t + \Delta t$ 的编码可表示为位置 $t$ 编码的**纯线性旋转变换**：
     $$\begin{bmatrix} \sin(\omega_k (t+\Delta t)) \\ \cos(\omega_k (t+\Delta t)) \end{bmatrix} = \begin{bmatrix} \cos(\omega_k \Delta t) & \sin(\omega_k \Delta t) \\ -\sin(\omega_k \Delta t) & \cos(\omega_k \Delta t) \end{bmatrix} \begin{bmatrix} \sin(\omega_k t) \\ \cos(\omega_k t) \end{bmatrix}$$
     该旋转矩阵仅依赖相对偏移 $\Delta t$ 而与绝对位置 $t$ 无关，使得点积关注相对距离成为可能。直观上（p.125 二进制类比），低维 $k$ 高频震荡类似二进制最低位（每步翻转），高维 $k$ 低频缓变类似最高位（跨越大尺度距离）。

3. **Masked Self-Attention（p.127）**：
   自回归解码器训练时能一次看见整句目标序列，为防止第 $i$ 个位置偷看未来位置 $j > i$，在 Softmax **之前**将对齐矩阵严格上三角置为 $-\infty$（使 $\exp(-\infty) = 0$）。**切忌置为 $0$**（因 $\exp(0)=1 > 0$，仍会给未来 Token 分配非零权重！）。
4. **Multi-Head Self-Attention（p.128）**：
   将 $d_{\text{model}}$ 拆分为 $H$ 个独立头（每头维度 $d_k = d_v = d_{\text{model}}/H$），并行计算各自注意力后再拼接（Concat）并乘以输出投影 $W_O$。总参数量与计算量和单头同总维度保持同一量级，却能同时在多个语义子空间捕捉不同依赖（例如头 1 关注局部相邻物体，头 2 关注全局语义指代）。
5. **RNN vs. Transformer（p.129–130）**：
   RNN 必须按 $t=1 \to T$ 串行递推，无法跨时间步并行；Transformer 所有 Token 的 $Q, K, V$ 投影与对齐分数可一次性矩阵化高度并行，且任意两个位置路径长度恒为 $O(1)$（天然适合长距离依赖），代价是需要计算和存储 $N \times N$ 注意力矩阵，显存占用为 $O(N^2)$。
6. **Transformer Encoder & Decoder 完整块（p.131–148）**：
   - **Encoder Block（p.135–143）**：`Positional Encoding` $\to$ (`Multi-Head Self-Attention` + 残差 + `LayerNorm`) $\to$ (`MLP` + 残差 + `LayerNorm`)。注意：Self-Attention 是层内**唯一**发生跨 Token 信息交换的操作，LayerNorm 与 MLP 均**逐 Token 独立运行**。
   - **LayerNorm vs. BatchNorm（p.140）**：BatchNorm 沿 Batch 维度对同一特征通道跨样本归一化，受限于变长序列与小 Batch 抖动；LayerNorm 沿**单个样本的特征维度**归一化，完全独立于 Batch Size 与其他样本，推理时无需维护滑动统计量。
   - **Decoder Block（p.144–148）**：在 Encoder 基础上增加 Masked Multi-Head Self-Attention，并将 Cross-Attention（非自注意力！）的 $Q$ 来自解码器上一层隐状态，$K, V$ 来自编码器最终输出记忆 $C$，从而将视觉特征注入语言生成过程。

> **【真知拓展】Pre-LN vs. Post-LN（Beyond the Slides）**  
> 原始 Transformer（p.142）采用 Post-LN：`LayerNorm(x + Sublayer(x))`，残差主干上存在归一化缩放，深层训练常需学习率 Warmup 才能收敛；现代 ViT 与大语言模型普遍改用 **Pre-LN**：`x + Sublayer(LayerNorm(x))`，使恒等残差路径从输入直通输出，大幅提升深层网络训练稳定性。

---

### 2.5 Vision Transformer (ViT) 与自监督 DINO（p.149–164）

1. **为什么不能把像素直接当 Token？（p.149–150）**：
   若将 $512 \times 512$ 图像的每个像素视作一个 Token，则 $N = 512^2 = 262,144$。单层 16 头注意力矩阵元素数高达 $16 \times N^2 \approx 1.1 \times 10^{12}$ 个浮点数（按 FP32 计算仅单层注意力权重就要占用 **4.4 TB** 显存，48 层将超过 200 TB！），完全不可计算。
2. **ViT 核心设计（p.151–157；Exam 2025 I.4）**：
   - **Patchify + Linear Projection**：将 $H \times W \times C$ 图像切分为 $N = HW/P^2$ 个非重叠的 $P \times P$ 块（如 $224 \times 224 \times 3$、$P=16 \implies N=196$，每块展平为 $16 \times 16 \times 3 = 768$ 维），经线性投影矩阵 $E \in \mathbb{R}^{(P^2 C) \times D}$ 映射为 $D$ 维 Patch Embeddings（工程上等价于卷积核大小 $P$、步长 $P$ 的 `Conv2d`）。
   - **`[CLS]` Token 与位置编码**：在序列首部拼接可学习的类别 Token $x_{\text{cls}} \in \mathbb{R}^D$，并与可学习 1D 位置编码 $E_{\text{pos}} \in \mathbb{R}^{(N+1) \times D}$ **逐元素相加**，送入 $L$ 层纯 Transformer Encoder，最终取第 $0$ 号输出经 MLP Head 分类。
3. **CNN vs. ViT 深度对比（p.158–160；Exam 2025 IV.2）**：
   - **归纳偏置（Inductive Bias）**：CNN 内置强局部性（Local Receptive Field）与**平移等变性（Translation Equivariance）**；ViT 几乎无二维空间局部偏置（除 Patch 切分与 MLP 共享外，自注意力是全局且置换等变的），仅在训练中从数据自行学会空间结构。
   - **数据需求拐点（p.159–160）**：在小数据集（如 ImageNet-1K, 1.3M）上从头训练时，CNN 凭借强归纳偏置显著领先；但在超大规模预训练（ImageNet-21K, JFT-300M）下，弱偏置反而解除了模型表达上限，ViT 全面反超 ResNet（同时需极大算力：ViT-H/14 需 2.5k TPU-days，p.160）。
4. **DINO 自监督视觉 Transformer（p.161–162）**：
   无需任何人工标签，构建学生网络 $\theta_s$ 与教师网络 $\theta_t$：教师接收完整全局裁剪视角（Global Views），学生接收局部与全局视角（Local + Global Views），最小化交叉熵 $-p_t \log p_s$（带 Centering + Sharpening 防坍塌），教师参数不经反向传播而是通过**指数移动平均（EMA）动量更新**：$\theta_t \leftarrow \lambda \theta_t + (1 - \lambda) \theta_s$。惊人发现：**ViT 自监督学到的最后一层 `[CLS]` 注意力图自动涌现出精准的目标语义分割轮廓**！

---

## 三、 核心算法：教材伪代码 vs. 工程实现与复杂度推导

### 3.1 核心组件对照（Lab 8 约定）

1. **教材矩阵公式 vs. 0-indexed PyTorch 工程实现**：
   - **Vanilla RNN Cell（Lab 8 Task 1）**：使用两个 `bias=False` 的 `nn.Linear` 层，$h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t)$。
   - **Scaled Dot-Product Attention（Lab 8 Task 2）**：输入张量形状 `(B, N, d_k)` 或 `(B, H, N, d_k)`，注意转置最后两个维度 `k.transpose(-2, -1)`，在 `dim=-1` 上做 `F.softmax`。
   - **Positional Encoding（Lab 8 Task 3）**：对数空间稳定计算 $\omega_k = \exp\bigl(-\frac{2k}{d_{\text{model}}} \ln 10000\bigr)$，避免直接幂运算溢出。

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class VanillaRNNCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.W_xh = nn.Linear(input_size, hidden_size, bias=False)
        self.W_hh = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x_t, h_prev):
        # x_t: (B, input_size), h_prev: (B, hidden_size)
        return torch.tanh(self.W_hh(h_prev) + self.W_xh(x_t))


def scaled_dot_product_attention(q, k, v, mask=None):
    """
    q: (..., N, d_k), k: (..., M, d_k), v: (..., M, d_v)
    mask: 可选布尔掩码，True 表示需要被屏蔽（填 -inf）的位置
    """
    d_k = q.size(-1)
    # 1. 计算缩放对齐分数: (..., N, M)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    # 2. 若存在掩码（如 Causal Mask），将屏蔽位设为负无穷
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    # 3. 沿最后一维（Key 维度）归一化
    attn_weights = F.softmax(scores, dim=-1)
    # 4. 加权聚合 Value: (..., N, d_v)
    output = torch.matmul(attn_weights, v)
    return output, attn_weights


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        # 稳定计算 omega_k = 1 / 10000^(2k / d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        # x: (B, seq_len, d_model)
        return x + self.pe[:, :x.size(1), :]
```

### 3.2 复杂度逐行推导（Exam 2025 I.5, II.9, III.3c）

设序列长度为 $N$，隐藏/特征维度为 $d$（$d_k = d_v = d$，头数为 $H$ 且每头维度 $d_h = d/H$）：

| 计算步骤 | 运算维度 | 时间复杂度 (FLOPs 量级) | 额外显存空间 | 瓶颈分析 |
| :--- | :--- | :--- | :--- | :--- |
| **线性投影 $Q, K, V$** | $(N, d) \times (d, d) \times 3$ | $O(N d^2)$ | $O(N d)$ | 当 $d \gg N$ 时占主导 |
| **相似度矩阵 $Q K^\top / \sqrt{d_k}$** | $H$ 个 $(N, d_h) \times (d_h, N)$ | $O(N^2 d)$ | **$O(H N^2)$** | **长序列计算与显存核心瓶颈** |
| **逐行 Softmax** | $(H, N, N)$ | $O(H N^2)$ | $O(H N^2)$ | 开销远小于矩阵乘法（Exam II.9 D 错） |
| **上下文加权 $A V$** | $H$ 个 $(N, N) \times (N, d_h)$ | $O(N^2 d)$ | $O(N d)$ | 与 $QK^\top$ 同阶 |
| **单层总计** | — | **$O(N^2 d + N d^2)$** | **$O(H N^2 + N d)$** | $N \to 2N$ 时注意力开销与矩阵大小均变为 **4 倍** |

> **【真知拓展】FlashAttention 如何突破 $O(N^2)$ 显存瓶颈？**  
> 标准实现必须把完整的 $N \times N$ 矩阵 $E$ 与 $A$ 写回 GPU 高带宽显存（HBM），产生 $O(N^2)$ 读写与内存占用；**FlashAttention**（Dao et al., 2022）利用**分块（Tiling）+ 在线 Softmax（Online Softmax）**，在高速片上 SRAM 内增量维护当前最大值 $m_i$ 与归一化分母 $l_i$，从而无需实例化完整的 $N \times N$ 矩阵，将显存降至 $O(N)$（但时间复杂度仍为 $O(N^2 d)$）。

---

## 四、 高频考点、深度辨析与考场陷阱（Pitfalls）

### 4.1 原课件勘误与不严谨之处剖析

1. **【课件勘误 1】Slide p.121 将 Self-Attention 误称为“Permutation Invariant（置换不变）”**：
   - **原课件问题**：p.108（单 Query 汇聚输出单个 $c$）确实是 Permutation Invariant；但 p.121 标题却沿用了“Permutation invariant”来描述 Self-Attention，尽管下方配图画的明明是输入 $(x_0, x_1, x_2) \to (y_0, y_1, y_2)$、重排 $(x_1, x_0, x_2) \to (y_1, y_0, y_2)$。
   - **严格纠正**：输出 $N$ 个 Token 的 Self-Attention 是 **Permutation Equivariant（置换等变）**，2025 期末 `I.9` 标准答案正是 `Permutation equivariant`！
2. **【课件勘误 2】Slide p.124–126 正弦位置编码下标与融合方式混淆**：
   - **原课件问题**：配方写 $\omega_k = \frac{1}{10000^{2k/d}}$，但向量括号内却从 $\omega_1$ 写到 $\omega_{d/2}$（1-indexed）；若 $k$ 从 $1$ 起算，则第一维频率不是 $1$ 而是 $10000^{-2/d}$。此外左图文字写的是 **Concatenate（拼接）** $p_j$ 到 $x_j$，而工程与 Lab 8 标准实现是 **Add（相加）** `x + pe`（注：若对拼接向量 $[x; p]$ 乘以线性矩阵 $[W_x; W_p]$，数学上等价于投影后相加 $W_x x + W_p p$）。
3. **【课件勘误 3】Slide p.158 将 CNN 归纳偏置简写为 “Translational invariance”**：
   - **严格纠正**：标准卷积层本身满足**平移等变性（Translation Equivariance）**——图像物体右移 2 格，特征图响应也右移 2 格；只有叠加上全局平均池化（GAP）后才近似获得**平移不变性（Translation Invariance）**。

### 4.2 考场必杀陷阱清单

- **陷阱 1（Exam 2025 II.9 B & D）**：问“$N$ 翻倍（$d$ 固定）时，注意力总计算量是否也翻倍？”——**错！** $O(N^2 d)$ 随 $N$ **平方增长**，$N \to 2N$ 时分数矩阵元素数和矩阵乘计算量均变为 **4 倍**；且主要计算代价在矩阵乘 $QK^\top$ 与 $AV$，不在 Softmax。
- **陷阱 2（Exam 2025 I.4）**：问“ViT 如何初步处理 2D 图像？”——**切分为非重叠 2D Patches，展平并做线性投影**（不是直接逐像素送入，也不是必须先过深层 CNN）。
- **陷阱 3（Lab 8 Task 2 & Masked Attention）**：因果掩码必须填 **`-inf`（或极大负数 `-1e9`）而非 `0`**；如果误填 `0`，`softmax` 后对应未来位置的权重为 $e^0 / \sum e^{s} > 0$，依然造成标签泄露！
- **陷阱 4（Exam 2025 IV.2 简答题答题模板）**：对比 CNN 与 ViT 必须紧扣 4 个硬核术语：(a) **Inductive Bias**（局部性 + 平移等变性 vs. 全局感受野 + 置换等变性）；(b) **Data Regime**（小数据集 CNN 胜，超大规模/自监督预训练 ViT 胜）；(c) **Scaling with $N$**（CNN 对像素数 $O(HW)$ 线性，ViT 对 Patch 数 $O(N^2 d)$ 二次方）；(d) **Use Cases**（边缘端/小样本医疗图像选 CNN；跨模态图文大模型/超大规模图像预训练选 ViT）。

---

## 五、 教材经典例题完整推演（Step-by-Step Trace）

### 例题 1：2025 期末真题 III.3 完整符号手推（10 分）

**题目**：给定序列长度 $N=2$，特征维度 $d=2$，矩阵如下：
$$Q = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}, \quad K = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}, \quad V = \begin{bmatrix} 2 & 0 \\ 0 & 4 \end{bmatrix}$$
求 $\text{Attention}(Q, K, V) = \text{softmax}\bigl(QK^\top / \sqrt{d}\bigr) V$，保留符号解（可含 $e, \sqrt{2}$）。

**Step 1：计算点积与缩放分数矩阵 $E = QK^\top / \sqrt{2}$**
$$Q K^\top = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix} \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}^\top = \begin{bmatrix} 1\cdot 1 + 0\cdot 0 & 1\cdot 0 + 0\cdot 1 \\ 1\cdot 1 + 1\cdot 0 & 1\cdot 0 + 1\cdot 1 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}$$
除以 $\sqrt{d} = \sqrt{2}$：
$$E = \frac{QK^\top}{\sqrt{2}} = \begin{bmatrix} 1/\sqrt{2} & 0 \\ 1/\sqrt{2} & 1/\sqrt{2} \end{bmatrix}$$

**Step 2：逐行应用 Softmax 得注意力权重矩阵 $A$**
- **第 1 行** $[1/\sqrt{2},\; 0]$：
  $$A_{1,1} = \frac{e^{1/\sqrt{2}}}{e^{1/\sqrt{2}} + e^0} = \frac{e^{1/\sqrt{2}}}{e^{1/\sqrt{2}} + 1}, \qquad A_{1,2} = \frac{1}{e^{1/\sqrt{2}} + 1}$$
- **第 2 行** $[1/\sqrt{2},\; 1/\sqrt{2}]$（两项完全相等，无需硬算指数！）：
  $$A_{2,1} = \frac{e^{1/\sqrt{2}}}{e^{1/\sqrt{2}} + e^{1/\sqrt{2}}} = \frac{1}{2}, \qquad A_{2,2} = \frac{1}{2}$$

**Step 3：乘以 $V$ 得到最终输出矩阵 $Y = A V$**
$$Y = \begin{bmatrix} \frac{e^{1/\sqrt{2}}}{e^{1/\sqrt{2}}+1} & \frac{1}{e^{1/\sqrt{2}}+1} \\ \frac{1}{2} & \frac{1}{2} \end{bmatrix} \begin{bmatrix} 2 & 0 \\ 0 & 4 \end{bmatrix} = \begin{bmatrix} \dfrac{2 e^{1/\sqrt{2}}}{e^{1/\sqrt{2}} + 1} & \dfrac{4}{e^{1/\sqrt{2}} + 1} \\[10pt] 1 & 2 \end{bmatrix}$$
（数值核对：$\frac{e^{1/\sqrt{2}}}{e^{1/\sqrt{2}}+1} \approx \frac{2.028}{3.028} \approx 0.6698$，正好与 **Lab 8 Test 2** 断言 `0.6698` 完全一致！）

### 例题 2：ViT Patch 数量、参数量与分辨率缩放影响分析

**题目**：设输入图像为 $224 \times 224 \times 3$，ViT-Base 采用 Patch 大小 $P = 16$，嵌入维度 $D = 768$。
1. Patch Token 数量 $N = (224/16)^2 = 14 \times 14 = 196$，加上 `[CLS]` 后序列总长 $L = 197$。
2. Patch Embedding 层参数量（含偏置）：输入维 $P^2 C = 16 \times 16 \times 3 = 768$，投影到 $D = 768$，故权重 $768 \times 768$ + 偏置 $768$ $= 590,592$；可学习位置编码矩阵 $E_{\text{pos}}$ 占 $197 \times 768 = 151,296$ 参数。
3. **关键追问**：若将图像分辨率翻倍到 $448 \times 448$（$P=16$ 不变），$N$ 变为 $28^2 = 784$（原来的 **4 倍**），则单层 Self-Attention 的 $QK^\top$ 矩阵大小与计算量将暴涨为原来的 $4^2 = \mathbf{16}$ **倍**！

---

## 六、 考前自检清单

- [ ] 我能徒手写出 SGD+Momentum、RMSProp、Adam（含偏差修正 $\frac{1}{1-\beta^t}$）的更新式，并解释 AdaGrad 为何后期停滞。
- [ ] 我能解释 RNN 共享权重、BPTT 梯度消失原因，以及 Seq2Seq 中的固定向量信息瓶颈。
- [ ] 我能从方差角度严格推导为何缩放点积注意力要除以 $\sqrt{d_k}$（$\text{Var}(q^\top k) = d_k$）。
- [ ] 我能精确区分 Permutation Invariance 与 Permutation Equivariance，并解释 ViT 必须加位置编码的原因。
- [ ] 我能手算 $2\times 2$ 或 $3\times 3$ 矩阵的 Scaled Dot-Product Attention（含因果掩码 $-\infty$），并精确推导 $O(N^2 d + Nd^2)$ 时间与 $O(N^2)$ 空间复杂度。
- [ ] 我能分四点用学术术语对比 CNN 与 ViT（归纳偏置、数据量拐点、Token 复杂度、适用场景），并说清 DINO 动量自蒸馏的核心直觉。
