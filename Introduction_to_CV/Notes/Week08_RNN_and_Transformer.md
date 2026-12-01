# 第8周：循环神经网络与 Transformer / ViT (RNNs, Attention, and Vision Transformers)

> **课程**：HKUST(GZ) AIAA 3201 — Introduction to Computer Vision  
> **对应教材**：`PDF/transformer-v2 .pdf`（164 页扩展版，涵盖 `PDF/AIAA3201-week8.pdf` 全部内容及 ViT / CNN vs ViT / DINO 扩展专题）  
> **本章核心脉络**：变长序列建模与 RNN $\rightarrow$ 信息瓶颈与注意力机制 (Attention) $\rightarrow$ 缩放点积自注意力 (Scaled Dot-Product Self-Attention) 与位置编码 $\rightarrow$ 多头注意力与 Transformer 编解码器 $\rightarrow$ 视觉 Transformer (ViT) 与自监督 DINO  
> **考纲与考点地图 (Final Exam Mapping)**：
> - **Part I Q4**：ViT 图像分块与线性投影 (Patchify & Linear Projection) 等价于步长等于卷积核大小的卷积操作，Token 数量 $N = HW/P^2$（含 `[CLS]` 则为 $N+1$）。
> - **Part I Q5 & Part II Q9**：自注意力 $QK^T$ 的时间复杂度 $O(N^2 d)$ 与注意力矩阵显存复杂度 $O(N^2)$（对像素级 Token 则是灾难性的 $O(R^4)$）。
> - **Part I Q9**：无位置编码时自注意力的排列等变性 (Permutation Equivariance) 与位置编码的作用（绝对/正弦/可学习编码）。
> - **Part III Q3**：缩放点积注意力 $\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$ 的逐矩阵手算（含 Masked Attention 置 $-\infty$ 技巧）。
> - **Part IV Q2**：CNNs 与 ViTs 在归纳偏置 (Inductive Bias)、数据需求量、Scaling Law（ImageNet vs JFT-300M）与典型适用场景上的深度对比。

---

## 核心知识精讲

### 1. 序列建模与循环神经网络 (Recurrent Neural Networks, RNNs)

#### 1.1 直觉与动机 (Why)
传统卷积神经网络 (CNNs) 和前馈网络 (Vanilla Neural Networks) 假定输入与输出具有**固定维度**。但在诸多视觉与多模态任务中，输入或输出是**变长序列 (Variable-length Sequences)**：
- **一对多 (One-to-Many)**：图像字幕生成 (Image Captioning)，输入单张图像，输出变长单词序列。
- **多对一 (Many-to-One)**：视频动作识别 (Action Prediction)，输入变长视频帧序列，输出单一动作类别。
- **多对多 (Many-to-Many)**：视频逐帧分类（同步输入输出）或视频字幕生成 / 机器翻译（先编码再解码，即 Sequence-to-Sequence, Seq2Seq）。

为了处理变长序列并在不同时间步之间共享知识，**循环神经网络 (RNN)** 引入了跨时间步传递的**隐藏状态 (Hidden State)** $h_t$，并在所有时间步**复用同一套权重参数**。

#### 1.2 数学定义与推导 (Math & Derivation)
在 **Vanilla RNN（又称 Elman RNN）** 中，第 $t$ 个时间步的隐藏状态更新与输出生成定义为：
$$h_t = f_W(h_{t-1}, x_t) = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b_h)$$
$$y_t = f_{W_{hy}}(h_t) = W_{hy} h_t + b_y$$
其中 $x_t \in \mathbb{R}^{d_x}$ 为当前输入，$h_t \in \mathbb{R}^{d_h}$ 为当前隐藏状态，$W_{hh} \in \mathbb{R}^{d_h \times d_h}$、$W_{xh} \in \mathbb{R}^{d_h \times d_x}$、$W_{hy} \in \mathbb{R}^{d_y \times d_h}$ 在所有时间步 $t = 1, \dots, T$ 共享。

**随时间反向传播 (Backpropagation Through Time, BPTT) 与梯度消失/爆炸**：
设总损失为 $L = \sum_{t=1}^T L_t$。考虑损失 $L_T$ 对早期隐藏状态 $h_k$ ($k < T$) 的梯度：
$$\frac{\partial L_T}{\partial h_k} = \frac{\partial L_T}{\partial h_T} \prod_{t=k+1}^{T} \frac{\partial h_t}{\partial h_{t-1}} = \frac{\partial L_T}{\partial h_T} \prod_{t=k+1}^{T} \operatorname{diag}\!\left(1 - \tanh^2(z_t)\right) W_{hh}$$
其中 $z_t = W_{hh} h_{t-1} + W_{xh} x_t + b_h$。
- **梯度消失 (Vanishing Gradient)**：由于 $\tanh'(z_t) \in (0, 1]$，若 $W_{hh}$ 的最大奇异值 $\sigma_{\max}(W_{hh}) < 1$，连乘项随时间跨度 $T - k$ 呈**指数级衰减**，导致网络无法学习长程依赖 (Long-range Dependencies)。
- **梯度爆炸 (Exploding Gradient)**：若 $\sigma_{\max}(W_{hh}) > 1$ 且未受 $\tanh'$ 抑制，梯度呈指数级增长（工程上常用**梯度裁剪 Gradient Clipping** 缓解，但无法解决梯度消失）。

**门控机制的引入（LSTM / GRU）**：
为了解决 Vanilla RNN 的长程梯度消失问题，**LSTM (Long Short-Term Memory)** 引入细胞状态 (Cell State) $c_t$ 与门控机制（遗忘门 $f_t$、输入门 $i_t$、输出门 $o_t$）：
$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$
通过**加法路径**（而非单纯的矩阵连乘）传递记忆，当 $f_t \approx 1$ 时梯度可无损回传至早期时间步；**GRU (Gated Recurrent Unit)** 则将其简化为更新门与重置门。

#### 1.3 算法步骤与边界情况 (Algorithm & Edge Cases)
以图像字幕生成 (Image Captioning) 为例：
1. **特征注入**：用预训练 CNN 提取图像全局特征向量 $v$，在初始步注入：$h_t = \tanh(W_{xh} x_t + W_{hh} h_{t-1} + W_{ih} v)$，起始输入 $x_0 = \text{<START>}$。
2. **自回归采样 (Autoregressive Sampling)**：测试时每步经 Softmax 得到词表概率分布，采样（或贪心/Beam Search）生成 $y_t$，并将其作为下一步输入 $x_{t+1}$ 喂回模型。
3. **边界情况**：当生成 `<END>` Token 或达到预设最大步长 $T_{\max}$ 时停止循环；若模型从未生成 `<END>`，必须依赖 $T_{\max}$ 截断以防死循环。

#### 1.4 对比与权衡 (Trade-offs & Pitfalls)
- **顺序计算瓶颈**：$h_t$ 严格依赖 $h_{t-1}$，**无法跨时间步并行训练**，长序列训练极慢。
- **信息瓶颈 (Information Bottleneck)**：在经典 Seq2Seq（Many-to-One + One-to-Many）中，整个输入序列（或整张图像）被压缩为单一固定长度向量 $h_T$（或全局 CNN 向量），长序列早期信息极易丢失，且单向量只描述了 **"what"（有什么）** 而丢失了 **"where"（在哪里）**。

#### 1.5 真题/考点链接
- 课件第 53–55、68–71 页 Quiz 核心：单向量编码导致**信息瓶颈**与空间位置信息丢失，是引入空间特征图 ($H \times W \times D$) 与 Attention 机制的直接动机。

---

### 2. Seq2Seq 与注意力机制的诞生 (Attention with RNNs)

#### 2.1 直觉与动机 (Why)
在 *Show, Attend and Tell* (Xu et al., ICML 2015) 与 *Bahdanau Attention* (ICLR 2015) 中，核心思想是：**不再强迫编码器把所有信息塞进一个静态向量 $c$，而是保留编码器的全部空间特征网格 $z \in \mathbb{R}^{H \times W \times D}$（或 NLP 中全部隐藏状态 $z_1, \dots, z_N$），让解码器在每个时间步 $t$ 动态生成不同的上下文向量 $c_t$，聚焦于最相关的局部区域**。例如生成 `"person wearing hat"` 时，模型依次把注意力从人物身体移动到帽子区域。

#### 2.2 数学定义与推导 (Math & Derivation)
设编码器输出特征集合为 $\{z_1, \dots, z_N\}$（图像中 $N = H \times W$ 个空间位置向量 $z_{i,j} \in \mathbb{R}^D$），解码器上一时刻隐藏状态为 $h_{t-1} \in \mathbb{R}^{d_h}$：
1. **计算对齐分数 (Alignment Scores)**：使用小型 MLP $f_{\text{att}}$ 评估第 $t$ 步查询 $h_{t-1}$ 与第 $i$ 个特征 $z_i$ 的相关性（加性注意力）：
   $$e_{t,i} = f_{\text{att}}(h_{t-1}, z_i) \in \mathbb{R}$$
2. **Softmax 归一化得到注意力权重 (Attention Weights)**：
   $$\alpha_{t,i} = \frac{\exp(e_{t,i})}{\sum_{m=1}^{N} \exp(e_{t,m})}, \quad \text{满足 } 0 < \alpha_{t,i} < 1, \; \sum_{i=1}^N \alpha_{t,i} = 1$$
3. **加权求和生成动态上下文向量 (Context Vector)**：
   $$c_t = \sum_{i=1}^{N} \alpha_{t,i} z_i \in \mathbb{R}^D$$
4. **解码器更新**：$y_t = g_V(y_{t-1}, h_{t-1}, c_t)$。

#### 2.3 算法步骤与边界情况 (Algorithm & Edge Cases)
- **Soft Attention vs. Hard Attention**（课件第 92 页）：
  - **Soft Attention**：权重 $\alpha_{t,i} \in (0, 1)$ 对所有区域做期望加权，**全程可微 (Differentiable)**，无需任何注意力监督标签，直接通过反向传播端到端训练。
  - **Hard Attention**：以概率 $\alpha_{t,i}$ 离散采样单一区域（One-hot），**不可微**，必须使用强化学习 (Reinforcement Learning, 如 REINFORCE) 估计梯度，方差大、训练困难。

#### 2.4 对比与权衡
- 相比无 Attention 的 Seq2Seq，时间/空间开销从 $O(T)$ 增至 $O(T \cdot N)$，但彻底消除了单向量信息瓶颈，且在机器翻译中无需人工对齐监督即可自动学习跨语言词序重排。

---

### 3. 通用注意力层与缩放点积注意力 (General Attention & Scaled Dot-Product Attention)

#### 3.1 直觉与动机 (Why)
将图像空间网格展平为集合 $X \in \mathbb{R}^{N \times D}$ 后，Attention 可以抽象为一个**通用的神经网络层 (General Attention Layer)**：
1. **用点积取代 MLP**：用向量点积 $q \cdot k$ 替代耗时的 $f_{\text{att}}$ MLP，可高度并行地化为矩阵乘法 $QK^T$。
2. **引入 Key 和 Value 线性投影的必要性**：若直接用输入 $x_i$ 既当 Key（算相似度）又当 Value（加权求和），则输入自身必须同时承担"被检索的索引"和"传递的内容"两种角色，表达能力受限。分别乘以可学习矩阵 $W_K, W_V$（以及 Query 的 $W_Q$）将二者解耦。
3. **为何必须除以 $\sqrt{d_k}$？**（高频核心考点！）

#### 3.2 数学定义与推导 (Math & Derivation)
**1) 缩放因子 $\frac{1}{\sqrt{d_k}}$ 的方差推导**：
假设 Query 向量 $q \in \mathbb{R}^{d_k}$ 与 Key 向量 $k \in \mathbb{R}^{d_k}$ 的各分量彼此独立，且均值为 $0$、方差为 $1$（即 $\mathbb{E}[q_i] = \mathbb{E}[k_i] = 0$，$\text{Var}(q_i) = \text{Var}(k_i) = 1$）。则点积 $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ 的均值与方差为：
$$\mathbb{E}[q \cdot k] = \sum_{i=1}^{d_k} \mathbb{E}[q_i]\mathbb{E}[k_i] = 0$$
$$\text{Var}(q \cdot k) = \sum_{i=1}^{d_k} \text{Var}(q_i k_i) = \sum_{i=1}^{d_k} \left(\mathbb{E}[q_i^2]\mathbb{E}[k_i^2] - (\mathbb{E}[q_i]\mathbb{E}[k_i])^2\right) = \sum_{i=1}^{d_k} 1 = d_k$$
标准差为 $\sqrt{d_k}$。当 $d_k$ 较大（如 $64$ 或 $512$）时，点积绝对值变得很大，导致 Softmax 进入**极端饱和区**（分布退化为近似 One-hot，最大项接近 $1$，其余接近 $0$），而 Softmax 在饱和区的雅可比矩阵 $\text{diag}(a) - aa^T \approx 0$，从而引发**梯度消失**、训练极不稳定。除以 $\sqrt{d_k}$ 后：
$$\text{Var}\!\left(\frac{q \cdot k}{\sqrt{d_k}}\right) = \frac{1}{d_k} \text{Var}(q \cdot k) = 1$$
将点积方差重新拉回 $1$，保持 Softmax 梯度健康。

**2) 矩阵形式与维度追踪**：
给定输入 $X \in \mathbb{R}^{N \times D}$（或通用情形下 Query 序列长度 $M$，Key/Value 序列长度 $N$）：
$$Q = X_q W_Q \in \mathbb{R}^{M \times d_k}, \quad K = X_{kv} W_K \in \mathbb{R}^{N \times d_k}, \quad V = X_{kv} W_V \in \mathbb{R}^{N \times d_v}$$
$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^T}{\sqrt{d_k}}\right) V \in \mathbb{R}^{M \times d_v}$$
其中 $\text{softmax}(\cdot)$ 沿最后一维（即**对每个 Query 的所有 Key 维度**，行方向）独立归一化。

#### 3.3 算法步骤与边界情况 (Algorithm & Edge Cases)
- **自注意力计算复杂度与显存（设 $M = N$ 且 $d_k = d_v = d$）**：
  - 计算 $S = QK^T \in \mathbb{R}^{N \times N}$：需要 $N \times N \times d$ 次乘加，时间复杂度 **$O(N^2 d)$**。
  - 计算 $\text{softmax}(S)$：时间复杂度 $O(N^2)$。
  - 计算 $AV \in \mathbb{R}^{N \times d}$：时间复杂度 **$O(N^2 d)$**。
  - 线性投影 $W_Q, W_K, W_V$：时间复杂度 $O(N d^2)$。
  - **显存瓶颈**：必须存储完整的 $N \times N$ 注意力分数与权重矩阵用于反向传播，空间复杂度为 **$O(N^2)$**（对 $h$ 个头则为 $O(h N^2)$）。当 $N \gg d$（如长文本或高分辨率像素图像）时，$O(N^2)$ 成为绝对瓶颈。

#### 3.4 真题/考点链接
- **Final Exam Part I Q5 & Part II Q9**：明确考查 $QK^T$ 的计算复杂度 $O(N^2 d)$ 与注意力矩阵的内存占用 $O(N^2)$。
- **Final Exam Part III Q3**：直接手算给定 $Q, K, V$ 矩阵的 Scaled Dot-Product Attention 输出（务必注意先除 $\sqrt{d_k}$ 再做 Softmax，且 Softmax 沿行归一化！）。

---

### 4. 自注意力、排列等变性与位置编码 (Self-Attention, Permutation Equivariance & Positional Encoding)

#### 4.1 直觉与动机 (Why)
在 **Self-Attention（自注意力）** 中，Query、Key、Value 全部来自同一组输入向量 $X \in \mathbb{R}^{N \times D}$。因此自注意力本质上是**在输入集合上做两两全局交互**，但它**天生不包含任何序列顺序或空间位置信息**。

#### 4.2 数学定义与推导 (Math & Derivation)
**1) 排列等变性 (Permutation Equivariance) 的严格区分**：
设 $P \in \{0, 1\}^{N \times N}$ 为任意置换矩阵（$P^T = P^{-1}$）。若输入序列按 $P$ 重排为 $X' = PX$，则无位置编码时：
$$Q' = P Q, \quad K' = P K, \quad V' = P V$$
$$S' = \frac{Q' (K')^T}{\sqrt{d_k}} = \frac{P Q K^T P^T}{\sqrt{d_k}} = P S P^T$$
由于 Softmax 按行独立作用且与行置换可交换：
$$A' = \text{softmax}(P S P^T) = P A P^T$$
$$Y' = A' V' = (P A P^T)(P V) = P (A V) = P Y$$
- **结论**：不加位置编码的 Self-Attention 严格满足**排列等变性 (Permutation Equivariance)**——输入向量打乱顺序，输出向量也以完全相同的顺序被打乱（每个 Token 对应的输出特征值不变，只是位置跟着移动）。
- *易混概念辨析*：课件第 108 页针对**单个外部 Query**（Pooling 式 General Attention）指出其输出对输入 $X$ 的排列**不变 (Permutation Invariant)**，即 $c' = \sum_i \alpha_{\pi(i)} v_{\pi(i)} = c$；而课件第 121 页展示 Self-Attention 输入置换后输出同步置换（$y_2, y_1, y_0$），数学上称为**排列等变 (Permutation Equivariant)**！考试中若问“Self-Attention without positional encoding 对输入 Token 置换的性质”，标准术语为 **Permutation Equivariant**（若随后接全局池化或只取 `[CLS]`，整体分类输出才变为 Permutation Invariant）。

**2) 位置编码 (Positional Encoding, PE) 的四大设计准则 (Desiderata)**（课件第 122 页）：
1. 每个时间步/位置有**唯一**编码；
2. 不同长度序列中，任意两个位置的**相对距离一致**；
3. 能无痛**外推泛化到比训练时更长的序列**，且数值**有界**；
4. 编码是**确定性的 (Deterministic)**（若采用固定函数）。

**3) 两种主流方案**：
- **可学习查找表 (Learned Lookup Table)**：为每个位置 $t \in [0, T_{\max})$ 学习一个向量 $p_t \in \mathbb{R}^d$（共 $T_{\max} \times d$ 个参数）。优点是灵活（ViT 采用此方案）；缺点是**无法外推**到超过 $T_{\max}$ 的序列长度。
- **正弦余弦位置编码 (Sinusoidal PE, Vaswani et al., 2017)**：
  $$p(t) = \begin{bmatrix} \sin(\omega_1 t) \\ \cos(\omega_1 t) \\ \vdots \\ \sin(\omega_{d/2} t) \\ \cos(\omega_{d/2} t) \end{bmatrix} \in \mathbb{R}^d, \quad \omega_k = \frac{1}{10000^{2k/d}}$$
  - **二进制计数器直觉**：低维对应高频快速震荡（类似二进制最低位），高维对应低频缓慢变化（类似二进制最高位）。
  - **线性相对位置性质**：由三角恒等式 $\sin(\omega_k(t + \Delta t)) = \sin(\omega_k t)\cos(\omega_k \Delta t) + \cos(\omega_k t)\sin(\omega_k \Delta t)$，任意偏移 $\Delta t$ 后的编码 $p(t+\Delta t)$ 都可以表示为 $p(t)$ 的**固定线性变换（二维旋转矩阵）**，从而使模型容易学习相对位置关系。

#### 4.3 对比与权衡（拼接 vs. 相加）
- 课件第 122 页示意了将 $p_j$ **拼接 (Concatenate)** 到 $x_j$ 尾部，而 Vaswani et al. (2017) 与 ViT（课件第 137、157 页）均采用**逐元素相加 (Element-wise Addition)**：$x_j \leftarrow x_j + p_j$。相加不增加特征维度 $d$，且等价于在高维空间中将语义子空间与位置子空间正交叠加。

#### 4.4 真题/考点链接
- **Final Exam Part I Q9**：直接考查“为何 Transformer 需要 Positional Encoding”以及“无 PE 时 Self-Attention 的排列等变性”。

---

### 5. 掩码自注意力与多头注意力 (Masked Self-Attention & Multi-Head Attention)

#### 5.1 掩码自注意力 (Masked Self-Attention)
- **动机**：在自回归解码器 (Decoder) 训练时，整个目标序列 $y_1, \dots, y_T$ 是并行输入网络的，但生成第 $t$ 个词时**绝不能偷看未来词 $y_{>t}$**（否则训练与推理不一致，发生信息泄露）。
- **数学实现**：在 Softmax **之前**，将注意力分数矩阵 $S = \frac{QK^T}{\sqrt{d_k}}$ 的上三角部分（$j > i$，即 Query $i$ 试图关注未来 Key $j$）加上掩码矩阵 $M$：
  $$\tilde{S}_{i,j} = S_{i,j} + M_{i,j}, \quad M_{i,j} = \begin{cases} 0, & j \le i \\ -\infty, & j > i \end{cases}$$
  由于 $\exp(-\infty) = 0$，经 Softmax 后未来位置的注意力权重严格为 $0$，且已观测位置的权重重新归一化为和为 $1$。
- **常见陷阱**：**必须在 Softmax 之前置 $-\infty$，绝不能在 Softmax 之后乘以 $0$**（后者会破坏概率和为 $1$ 的性质）！

#### 5.2 多头注意力 (Multi-Head Attention, MHA)
- **动机**：单头注意力只能在一组线性投影下关注一种相关性模式（例如只关注空间邻近性，或只关注语义相似性）。多头注意力允许模型同时在不同的表示子空间 (Representation Subspaces) 中并行关注来自不同位置的信息。
- **数学定义**：设共有 $h$ 个头，通常取 $d_k = d_v = d_{\text{model}} / h$（保证总计算量与单头全维注意力基本持平）：
  $$\text{head}_i = \text{Attention}(X W_Q^{(i)}, X W_K^{(i)}, X W_V^{(i)}), \quad W_Q^{(i)}, W_K^{(i)} \in \mathbb{R}^{d_{\text{model}} \times d_k}, \; W_V^{(i)} \in \mathbb{R}^{d_{\text{model}} \times d_v}$$
  $$\text{MultiHead}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W_O, \quad W_O \in \mathbb{R}^{h d_v \times d_{\text{model}}}$$

---

### 6. Transformer 架构与图像字幕应用 (Transformer Encoder & Decoder)

#### 6.1 编码器块 (Transformer Encoder Block)
由 $N$ 个相同的 Block 堆叠而成（Vaswani et al. 中 $N=6, d_{\text{model}}=512$），每个 Block 包含两个子层：
1. **Multi-Head Self-Attention** + **Residual Connection** + **Layer Normalization**；
2. **Position-wise MLP (FFN)**（对每个 Token 独立作用相同的两层全连接网络）+ **Residual Connection** + **Layer Normalization**。

- **关键特性**：在 Encoder Block 中，**Self-Attention 是唯一在 Token 之间发生交互的组件**；LayerNorm 和 MLP 均对每个向量独立并行计算。
- **LayerNorm vs. BatchNorm**（课件第 140 页）：
  - **BatchNorm**：跨 Batch 维度对同一特征通道归一化，依赖 Batch Size，且难以处理变长序列的 Padding。
  - **LayerNorm**：在**单个样本的单个 Token 内部**跨特征维度 $D$ 归一化，完全独立于 Batch Size 和序列长度，是 Transformer 的标配。
- **Post-LN vs. Pre-LN**：原始 Transformer（课件第 140–143 页）采用 Post-LN（`LayerNorm(x + Sublayer(x))`），而 ViT（课件第 154 页）广泛采用 **Pre-LN**（`x + Sublayer(LayerNorm(x))`），后者残差主干无归一化阻断，深层训练梯度更稳定、无需复杂的 Warmup 即可收敛。

#### 6.2 解码器块 (Transformer Decoder Block)
在标准 Seq2Seq / 图像字幕任务中，Decoder Block 包含**三个**子层：
1. **Masked Multi-Head Self-Attention**：确保当前生成词只关注已生成的历史词；
2. **Cross-Attention（交叉注意力，注意不是 Self-Attention！）**：**Query ($Q$) 来自 Decoder 上一层输出，Key ($K$) 和 Value ($V$) 来自 Encoder 输出的图像/源序列上下文特征 $c$**。这是将视觉特征注入语言解码器的桥梁；
3. **Position-wise MLP (FFN)**。

#### 6.3 RNN vs. Transformer 全面对比（课件第 130 页）
| 维度 | RNN / LSTM | Transformer |
| :--- | :--- | :--- |
| **计算并行性** | 差（必须按时间步 $t=1 \dots T$ 顺序计算） | **极强**（所有时间步的 $Q, K, V$ 与注意力可一次性并行计算） |
| **长程依赖路径长度** | $O(N)$（信息需经 $N$ 步传递，易遗忘） | **$O(1)$**（任意两 Token 直接相连，全局感受野） |
| **位置敏感性** | 天然依赖输入顺序 | 天然排列等变，必须显式加入位置编码 |
| **显存占用** | $O(N d)$（仅需保存隐藏状态） | **$O(h N^2)$**（需存储 $N \times N$ 注意力矩阵，长序列显存压力大） |

---

### 7. 视觉 Transformer (Vision Transformer, ViT)

#### 7.1 直觉与动机 (Why)：为何不能直接用像素作为 Token？
如果将一张 $R \times R$ 图像的所有像素直接展平为序列输入 Transformer（课件第 150 页 Idea 1）：
- 序列长度 $N = R^2$，注意力矩阵大小为 $N \times N = R^4$！
- **具体算例（课件第 150 页）**：对于 $512 \times 512$ 图像，$N = 512^2 = 262,144$。若采用 $h=16$ 个头、$L=48$ 层、FP32（4 字节），仅存储注意力矩阵就需要：
  $$48 \times 16 \times (262{,}144)^2 \times 4\text{ bytes} \approx 2.11 \times 10^{14}\text{ bytes} \approx \mathbf{192\text{ TiB}\;(211\text{ TB})}$$
  这在任何现有硬件上都是完全不可行的。

因此，Dosovitskiy et al. (ICLR 2021) 提出 **ViT ("An Image is Worth 16x16 Words")**：**将图像切分为固定大小的不重叠图块 (Patches)，将每个图块线性投影为 $D$ 维向量，像处理句子中的单词一样处理图像块**。

#### 7.2 数学定义与架构流程 (Math & Derivation)
给定输入图像 $I \in \mathbb{R}^{H \times W \times C}$ 与图块大小 $P \times P$（假设 $H, W$ 均能被 $P$ 整除）：
1. **Patchify（切块与展平）**：将图像切分为 $N_{\text{patch}} = \frac{HW}{P^2}$ 个图块，每个图块展平为向量 $x_p^i \in \mathbb{R}^{P^2 C}$。
2. **线性投影 (Linear Projection)**：通过共享的可学习投影矩阵 $E \in \mathbb{R}^{(P^2 C) \times D}$ 将每个图块映射为 $D$ 维 Patch Embedding（等价于一个 `kernel_size = P, stride = P, out_channels = D` 的二维卷积层！）。
3. **拼接 `[CLS]` Token 与加位置编码**：在序列最前端拼接一个可学习的分类 Token $x_{\text{cls}} \in \mathbb{R}^{1 \times D}$，使总序列长度变为 $N = N_{\text{patch}} + 1$，并逐元素加上 **1D 可学习位置编码** $E_{\text{pos}} \in \mathbb{R}^{(N_{\text{patch}}+1) \times D}$：
   $$z_0 = [x_{\text{cls}};\; x_p^1 E;\; x_p^2 E;\; \dots;\; x_p^{N_{\text{patch}}} E] + E_{\text{pos}}$$
4. **Pre-LN Transformer Encoder**：经过 $L$ 层 `LayerNorm -> MHA -> Residual -> LayerNorm -> MLP -> Residual` 编码，得到 $z_L$。
5. **分类头 (MLP Head)**：仅取出 `[CLS]` Token 对应的最终输出 $z_L^0$，经 LayerNorm 与 MLP Head 预测类别概率。
- **Hybrid ViT（课件第 151 页）**：也可以先用 CNN 提取空间特征图，再将特征图上的每个位置（或切块）作为输入 Token 送入 Transformer Encoder。

#### 7.3 真题/考点链接
- **Final Exam Part I Q4**：考查 ViT Patch Projection 的等价性（`Conv2d(in_channels=C, out_channels=D, kernel_size=P, stride=P)`）以及输出 Token 数量与维度计算。

---

### 8. CNN vs. ViT 深度对比与自监督视觉 Transformer (DINO)

#### 8.1 CNN vs. ViT：归纳偏置、数据规模与 Scaling Law（课件第 155–160 页）
1. **归纳偏置 (Inductive Bias)**：
   - **CNN**：具有极强的图像专属归纳偏置——**局部性 (Locality)**（3x3 卷积核只看邻域）、**权重共享与平移等变性 (Translation Equivariance)**（配合池化实现近似平移不变性）、**多尺度层级结构 (Hierarchical Scales)**。这使得 CNN 在**小规模数据集**上极易收敛且泛化良好，但也限制了其早期层的全局建模能力。
   - **ViT**：几乎**没有**空间二维局部性或平移等变性的先验假设（除了 Patch 切块本身与微弱的 1D 位置编码初始化）；从第 1 层起就拥有**全局自注意力感受野**。这种自由度使其在大数据下上限更高、且易于**多模态数据融合**（图像 Patch 与文本 Token 可无缝拼接进同一 Transformer），但在小数据上极易过拟合。
2. **数据需求与 Scaling Law（课件第 158 页实验曲线）**：
   - **中等数据集 (ImageNet-1k, 1.3M)**：从头训练时，ResNet (BiT) **显著优于** ViT。
   - **较大数据集 (ImageNet-21k, 14M)**：ViT 追平 ResNet。
   - **超大规模数据集 (JFT-300M, 300M)**：ViT-H/14 **全面超越**最大规模的 BiT (ResNet152x4)，且训练算力效率远高于 CNN（ViT-H/14 仅需 **2.5k TPU days**，而 Largest BiT 需 **9.9k TPU-v3 days**）。
3. **适用场景权衡**：
   - 选 **CNN**：小/中等数据集从头训练、边缘端低延迟/低显存部署、强局部几何/纹理先验任务。
   - 选 **ViT**：拥有海量预训练数据（或使用大型预训练 ViT 微调）、需要全局长程上下文理解（如复杂场景关系、课件中区分“装满食物的冰箱”与“空冰箱”的全局语义组合）、多模态统一架构（VLM）。

#### 8.2 自监督视觉 Transformer (DINO, Caron et al., ICCV 2021)（课件第 161–162 页）
- **核心思想**：“ViT 告诉我们如何构建视觉 Transformer，DINO 告诉我们如何在**没有任何人工标注**的情况下从头训练它。”
- **自蒸馏 (Self-Distillation) 架构**：
  - **Student ViT ($\theta_s$)** 接收图像的**局部裁剪视图 (Local Views)**（也包含 Global Views）；
  - **Teacher ViT ($\theta_t$)** 仅接收同一图像的**全局视图 (Global Views)**；
  - 两者均输出 $K$ 维概率分布 $p_s, p_t$，通过最小化交叉熵损失 $-p_t \log p_s$ 使 Student 匹配 Teacher 的全局表征。
- **防坍塌 (Collapse Prevention) 两大关键技术**：
  1. **动量编码器 (Momentum Encoder / EMA)**：Teacher 不通过反向传播更新，而是由 Student 权重的指数移动平均更新：$\theta_t \leftarrow \lambda \theta_t + (1 - \lambda)\theta_s$（Stop-gradient）。
  2. **Centering + Sharpening**：Teacher 输出经中心化（减去滑动平均中心）与低温 Softmax 锐化，防止模型输出常数向量或单一维度主导。
- **涌现特性 (Emergent Property)**（课件第 162 页）：无任何分割标注训练出的 DINO ViT，其最后一层 `[CLS]` Token 对各 Patch 的自注意力图**自动学会了精准的前景物体语义分割轮廓**（这是有监督 ViT 和 CNN 都未曾自发涌现的特性）。

#### 8.3 真题/考点链接
- **Final Exam Part IV Q2**：直接要求从归纳偏置、数据需求、Scaling Law 与适用场景四个维度系统对比 CNN 与 ViT。

---

## 本章公式与复杂度速查表

| 模块/概念 | 核心公式 / 参数量 | 时间复杂度 | 空间/显存复杂度 | 关键考点与陷阱 |
| :--- | :--- | :--- | :--- | :--- |
| **Vanilla RNN** | $h_t = \tanh(W_{hh}h_{t-1} + W_{xh}x_t + b_h)$ | $O(T d_h^2 + T d_x d_h)$ | $O(T d_h)$ | 无法并行；BPTT 连乘 $W_{hh}$ 导致梯度消失 |
| **Scaled Dot-Product Attention** | $\text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V$ | $O(N^2 d)$ | $O(N^2)$（每头） | 除以 $\sqrt{d_k}$ 使点积方差为 $1$；Mask 在 Softmax **前**置 $-\infty$ |
| **Multi-Head Attention** | $\text{Concat}(\text{head}_1,\dots,\text{head}_h)W_O$ | $O(N^2 d + N d^2)$ | $O(h N^2)$ | $d_k = d_v = d_{\text{model}}/h$，参数量与单头相当 |
| **Sinusoidal PE** | $\sin(\omega_k t), \cos(\omega_k t), \; \omega_k = 10000^{-2k/d}$ | $O(N d)$ | $0$（固定函数） | 满足相对位置线性变换，可外推至任意长度 |
| **ViT Patchify** | $N_{\text{patch}} = \frac{HW}{P^2}, \; N = N_{\text{patch}} + 1$ | 投影 $O(HWC D)$ | 序列减为 $HW/P^2$ | 等价于 `kernel=P, stride=P` 卷积；含 `[CLS]` |
| **像素级 Attention** | $N = R^2$（$R \times R$ 图像） | $O(R^4 d)$ | $O(h L R^4)$ | $512\times 512$ 图像单注意力显存达 ~192 TiB，不可行 |
| **DINO EMA 更新** | $\theta_t \leftarrow \lambda \theta_t + (1 - \lambda)\theta_s$ | 约 $2\times$ 前向 | 需存 Teacher 权重 | Teacher 无梯度回传；Centering 防表征坍塌 |

---

## 高难度综合性练习题

### Part I. 单项选择题

**Q1.** 在一个标准的 Transformer Encoder 层中（采用纯 Self-Attention，输入序列长度为 $N$，特征维度为 $d$），如果我们**移除所有位置编码 (Positional Encoding)**，然后将输入 Token 序列 $[x_1, x_2, x_3]$ 置换为 $[x_3, x_1, x_2]$ 送入网络，下列关于输出序列 $[y'_1, y'_2, y'_3]$ 的描述中**最准确**的是？  
A. 输出序列保持不变，即 $[y'_1, y'_2, y'_3] = [y_1, y_2, y_3]$（排列不变性）  
B. 输出序列发生对应的同步置换，即 $[y'_1, y'_2, y'_3] = [y_3, y_1, y_2]$（排列等变性）  
C. 由于 LayerNorm 跨特征归一化，输出序列的值会彻底改变且与原输出无置换关系  
D. 只有当使用 Masked Self-Attention 时输出才满足排列等变性，双向 Self-Attention 不满足  

**Q2.** 在 Vision Transformer (ViT-Base/16) 中，输入图像尺寸为 $224 \times 224 \times 3$，Patch 大小为 $16 \times 16$，隐藏层维度 $D = 768$。下列关于 ViT 线性投影层 (Linear Projection of Flattened Patches) 与位置编码的说法中，**错误**的是？  
A. 将展平后的每个 $16 \times 16 \times 3$ 图块通过共享全连接层映射到 $768$ 维，在数学上完全等价于使用 `kernel_size=16, stride=16, out_channels=768` 的二维卷积  
B. 拼接 `[CLS]` Token 后，送入 Transformer Encoder 的 Token 序列总长度为 $197$  
C. 标准 ViT 通常使用 1D 可学习位置编码，因此若在推理时直接输入更高分辨率（如 $384 \times 384$）的图像，无需对位置编码做任何插值即可直接运行  
D. 若改用 Hybrid ViT（先用 ResNet 提取 $14 \times 14 \times C$ 的空间特征图），则可以直接将 $14 \times 14$ 个空间特征向量（等价于 $1\times 1$ Patch）投影后作为 Token 序列  

**Q3.** 在自回归 Transformer Decoder 中，为了防止训练时当前位置 $i$ 看到未来位置 $j > i$ 的信息，需要引入 Causal Mask。关于掩码操作的实现位置与数值，下列哪项是**唯一正确**的？  
A. 在计算 $QK^T/\sqrt{d_k}$ **之后**、Softmax **之前**，将 $j > i$ 的位置加上 $-\infty$（实际实现为极小负数如 $-10^9$）  
B. 在 Softmax **之后**、乘以 $V$ **之前**，将 $j > i$ 的注意力权重直接乘以 $0$  
C. 在计算 $QK^T/\sqrt{d_k}$ **之前**，将未来位置的 Key 向量全部置为全零向量 $\mathbf{0}$  
D. 在乘以 $V$ **之后**，将未来位置对应的输出特征置为全零向量 $\mathbf{0}$  

---

### Part II. 多项选择题（不定项，1–4 个正确选项）

**Q4.** 关于 Scaled Dot-Product Attention 中为何要除以 $\sqrt{d_k}$，以及 $Q, K, V$ 线性投影矩阵的作用，下列说法**正确**的有？  
A. 若 $q, k \in \mathbb{R}^{d_k}$ 的各分量独立同分布，均值为 $0$、方差为 $1$，则未缩放点积 $q \cdot k$ 的方差为 $d_k$  
B. 若不除以 $\sqrt{d_k}$，当 $d_k$ 很大时，点积数值过大易使 Softmax 进入饱和区，导致梯度趋近于 $0$  
C. 除以 $\sqrt{d_k}$ 可以减少注意力层的可学习参数量，从而降低过拟合风险  
D. 即使在单序列自注意力中（$Q, K, V$ 均源自同一输入 $X$），引入独立的 $W_K$ 和 $W_V$ 投影仍能将“用于匹配检索的键”与“用于聚合传递的值”解耦，提升表达能力  

**Q5.** 下列关于 CNNs 与 ViTs 对比（基于教材及 Dosovitskiy et al. 2020 实验结论）的陈述中，**正确**的有？  
A. CNNs 天然具有局部性 (Locality) 与平移等变性等强归纳偏置，因此在中等规模数据集（如 ImageNet-1k）从头训练时通常优于 ViTs  
B. ViTs 从第一层开始即可通过自注意力建立全局像素/图块间依赖，而 CNNs 需要堆叠多层才能逐步扩大感受野  
C. 在超大规模数据集（如 JFT-300M）上预训练时，ViT-H/14 不仅精度超越了大规模 ResNet (BiT)，且所需的训练算力（TPU days）显著更少  
D. 因为 ViT 使用了二维图块切分，所以它比 CNN 更擅长利用空间平移不变性，所需训练数据量通常远少于 CNN  

**Q6.** 关于 Transformer 中的 Layer Normalization (LayerNorm) 与 Batch Normalization (BatchNorm)，以及 Pre-LN vs. Post-LN 的说法，**正确**的有？  
A. BatchNorm 沿着 Batch 维度对同一特征通道进行归一化，而 LayerNorm 在单个样本的单个 Token 内部沿着特征维度 $D$ 进行归一化  
B. LayerNorm 的计算完全不依赖 Batch Size，因此在小 Batch 或变长序列场景下比 BatchNorm 更稳定  
C. 课件第 154 页展示的 ViT Encoder 采用的是 Pre-LN 结构（Norm 位于 MHA 和 MLP 之前，残差连接旁路无 Norm），有助于深层网络的梯度传播稳定性  
D. 在 Transformer Encoder Block 中，LayerNorm 和位置逐点 MLP (Position-wise FFN) 是仅次于 Self-Attention 的另外两个跨 Token 信息交互模块  

**Q7.** 关于自监督视觉 Transformer (DINO) 的机制与特性，下列描述**正确**的有？  
A. DINO 的 Teacher 网络与 Student 网络结构相同，均从随机初始化开始训练，无需任何人工标注  
B. Student 网络仅接收全局视图 (Global Views)，而 Teacher 网络接收局部裁剪视图 (Local Views)  
C. Teacher 网络的参数 $\theta_t$ 不通过梯度下降更新，而是采用 Student 参数 $\theta_s$ 的指数移动平均 (EMA) 更新：$\theta_t \leftarrow \lambda \theta_t + (1 - \lambda)\theta_s$  
D. DINO 训练出的 ViT 具有显著的涌现特性 (Emergent Property)：其最后一层 `[CLS]` Token 的自注意力图能够自动实现无监督的前景物体分割  

---

### Part III. 计算与推导题

**Q8. Scaled Dot-Product Attention 与 Causal Mask 手算**  
给定序列长度 $N = 3$，Query 和 Key 的维度 $d_k = 4$，Value 的维度 $d_v = 2$。设经过线性投影后的矩阵 $Q, K \in \mathbb{R}^{3 \times 4}$ 与 $V \in \mathbb{R}^{3 \times 2}$ 分别为：
$$Q = \begin{bmatrix} 2 & 0 & 2 & 0 \\ 0 & 2 & 0 & 2 \\ 1 & 1 & 1 & 1 \end{bmatrix}, \quad K = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 1 & 1 & 0 & 0 \end{bmatrix}, \quad V = \begin{bmatrix} 2 & 0 \\ 0 & 4 \\ 2 & 2 \end{bmatrix}$$
请完成以下计算（保留精确分数或 $e^{\dots}$ 符号形式）：
1. 计算缩放后的注意力打分矩阵 $S = \frac{QK^T}{\sqrt{d_k}}$；
2. 对 $S$ 施加因果掩码 (Causal Mask，即当 Key 索引 $j >$ Query 索引 $i$ 时置为 $-\infty$，行列索引均从 $0$ 开始)，写出掩码后的打分矩阵 $\tilde{S}$；
3. 对 $\tilde{S}$ 逐行应用 Softmax，求注意力权重矩阵 $A = \text{softmax}(\tilde{S})$；
4. 计算最终输出矩阵 $Y = AV$。

**Q9. ViT 参数量与 Attention 显存复杂度分析（对比像素级 Token）**  
考虑标准 **ViT-Base/16** 模型处理一张 $224 \times 224 \times 3$ 的 RGB 图像：Patch 大小 $P = 16$，嵌入维度 $D = 768$，多头注意力头数 $h = 12$，Encoder 层数 $L = 12$。
1. 计算图块数量 $N_{\text{patch}}$ 以及拼接 `[CLS]` Token 后的总序列长度 $N$；
2. 计算 ViT 输入嵌入层（包含：带 Bias 的 Patch Linear Projection、可学习 1D 位置编码 `E_pos`、可学习 `[CLS]` Token）的总参数量；
3. 在 Batch Size $B = 1$、FP32 精度（每个浮点数占 $4$ 字节）下，计算全部 $L = 12$ 层 Encoder 仅存储注意力权重矩阵 $A \in \mathbb{R}^{h \times N \times N}$ 所需的总浮点数个数与总显存大小（单位：MB，按 $1\text{ MB} = 1024^2\text{ bytes}$ 计算）；
4. 结合课件第 150 页讨论：若放弃 Patchify，直接以像素作为 Token 处理一张 $512 \times 512$ 图像（设 $h = 16, L = 48$，FP32），仅存储注意力权重矩阵需要多少 TiB（$1\text{ TiB} = 1024^4\text{ bytes}$）显存？由此定量说明 Patchify 的必要性。

---

### Part IV. 综合简答与设计题

**Q10. CNNs vs. ViTs 系统性对比与工程选型设计**  
假设你作为视觉算法负责人，面临以下两个截然不同的工业落地场景：
- **场景 A**：医疗影像罕见病分类，仅有 $3{,}000$ 张带标注的 X 光片，部署在算力受限的医院本地边缘设备上，要求推理延迟极低。
- **场景 B**：大型互联网多模态内容理解平台，拥有 $5$ 亿张图文对预训练数据与大规模 GPU 集群，需要模型同时理解图像中多个物体的全局空间关系并与文本 Token 联合推理。

请回答：
1. 从**归纳偏置 (Inductive Bias)**、**数据需求与 Scaling Law**、**感受野演化机制**三个维度系统对比 CNNs 与 ViTs；
2. 分别为场景 A 和场景 B 选择更合适的骨干网络（CNN 或 ViT），并结合上述理论维度与实际工程约束给出充分理由（若场景 A 一定要用 ViT，可采取什么补救策略？）。

**Q11. Transformer 替换 RNN 的本质优势、瓶颈与位置编码失效分析**  
1. 从**并行计算能力**与**长程依赖梯度路径长度**两个角度，解释为何 Transformer 能够取代 RNN/LSTM 成为序列与视觉建模的主流？
2. 若在构建一个“图像到文本描述 (Image Captioning)”的 Transformer 解码器时，工程师犯了两个错误：(a) 忘记给输入的图像 Patch 序列加位置编码；(b) 在 Decoder 的 Cross-Attention 中错误地将 Query 设为 Encoder 输出、将 Key/Value 设为 Decoder 历史文本状态。请分别分析这两个错误会导致什么具体后果或失效模式？

---

## 参考答案与深度解析

### Part I. 单项选择题解析

- **Q1. 答案：B**
  - **解析**：不加位置编码时，Self-Attention 中的 $QK^T$ 仅依赖向量内容内积，不感知顺序；输入按置换矩阵 $P$ 重排为 $PX$ 后，注意力权重变为 $P A P^T$，输出变为 $P A P^T (PV) = P(AV) = PY$。LayerNorm 和 FFN 均逐 Token 独立作用，同样保持等变性，故整体满足**排列等变性 (Permutation Equivariance)**。
  - **陷阱排除**：A 是单个查询池化（或全局平均池化后）的排列不变性；C 错因 LayerNorm 不跨 Token；D 错因 Causal Mask 会引入下三角位置依赖，反而**破坏**排列等变性！

- **Q2. 答案：C**
  - **解析**：1D 可学习位置编码是一个固定长度为 $N_{\text{patch}}+1 = 197$ 的查找表 ($197 \times 768$)。当输入变为 $384 \times 384$ 时，Patch 数量变为 $(384/16)^2 = 576$，总长度变为 $577 \neq 197$，查找表维度不匹配，**无法直接运行**，必须对 $14\times 14$ 网格上的位置编码进行 2D 双线性/双三次插值（Dosovitskiy et al. 2020 原文微调做法）。
  - **选项核对**：A、B、D 均完全符合 ViT 与 Hybrid ViT 设计。

- **Q3. 答案：A**
  - **解析**：Causal Mask 必须在 Softmax **之前**对未来位置加 $-\infty$，使得 $\exp(-\infty) = 0$，同时剩余可见位置（$j \le i$）的注意力权重依然严格归一化且和为 $1$。
  - **陷阱排除**：B 在 Softmax 后乘 $0$ 会导致行和小于 $1$；C 将未来 Key 置 $\mathbf{0}$ 会使点积为 $0$，而 $\exp(0) = 1 \neq 0$，未来位置仍会分走注意力权重，导致严重信息泄露！D 在乘 $V$ 之后置 $\mathbf{0}$ 只能遮蔽未来位置自己的输出，但过去位置在聚合时已经偷看了未来位置的 $V$！

---

### Part II. 多项选择题解析

- **Q4. 答案：A, B, D**
  - **解析**：
    - A 正确：独立同分布均值 $0$ 方差 $1$ 的 $d_k$ 维向量点积方差严格为 $d_k$。
    - B 正确：点积方差大导致 Softmax 输出接近 One-hot，进入饱和区使梯度消失。
    - C 错误：除以 $\sqrt{d_k}$ 是固定常数缩放，**不改变任何可学习参数量**。
    - D 正确：课件第 112–113 页明确指出，引入 $W_K, W_V$ 将同一输入 $X$ 分别映射为 Key（匹配）与 Value（内容），显著增强表达能力。

- **Q5. 答案：A, B, C**
  - **解析**：
    - A、B、C 均直接对应课件第 158、160 页结论（ImageNet-1k 上 BiT 胜，JFT-300M 上 ViT-H/14 胜且仅需 2.5k vs 9.9k TPU days）。
    - D 错误：ViT 缺乏平移不变性/局部性归纳偏置，**所需训练数据量远多于 CNN**（而非更少）。

- **Q6. 答案：A, B, C**
  - **解析**：
    - A、B 正确：见课件第 140 页对比。
    - C 正确：见课件第 154 页 ViT 右侧结构图（`Norm -> MHA -> +`, `Norm -> MLP -> +`）。
    - D 错误：课件第 143 页明确强调“**Self-attention is the only interaction between vectors**”，LayerNorm 和 MLP 均逐 Token 独立作用，**不发生跨 Token 交互**。

- **Q7. 答案：A, C, D**
  - **解析**：
    - A、C、D 均直接对应课件第 161–162 页 DINO 架构图与结论。
    - B 错误：恰恰相反！**Teacher 接收 Global Views**（以提供全局稳定语义指导），**Student 接收 Local Views**（以及 Global Views，迫使 Student 从局部预测全局）。

---

### Part III. 计算与推导题解析

#### Q8. 解答步骤
1. **计算缩放打分矩阵 $S = \frac{QK^T}{\sqrt{d_k}}$**：
   已知 $d_k = 4 \implies \sqrt{d_k} = 2$。先计算 $QK^T$：
   $$QK^T = \begin{bmatrix} 2 & 0 & 2 & 0 \\ 0 & 2 & 0 & 2 \\ 1 & 1 & 1 & 1 \end{bmatrix} \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 1 & 0 & 0 \\ 0 & 1 & 0 \end{bmatrix} = \begin{bmatrix} 4 & 0 & 2 \\ 0 & 4 & 2 \\ 2 & 2 & 2 \end{bmatrix}$$
   除以 $\sqrt{d_k} = 2$ 得：
   $$S = \begin{bmatrix} 2 & 0 & 1 \\ 0 & 2 & 1 \\ 1 & 1 & 1 \end{bmatrix}$$

2. **施加因果掩码 ($\tilde{S}_{i,j} = -\infty$ for $j > i$)**：
   $$\tilde{S} = \begin{bmatrix} 2 & -\infty & -\infty \\ 0 & 2 & -\infty \\ 1 & 1 & 1 \end{bmatrix}$$

3. **逐行 Softmax 求注意力权重矩阵 $A$**：
   - 第 $0$ 行：$[\frac{e^2}{e^2 + 0 + 0}, 0, 0] = [1,\; 0,\; 0]$
   - 第 $1$ 行：$[\frac{e^0}{e^0 + e^2 + 0}, \frac{e^2}{e^0 + e^2 + 0}, 0] = \left[\frac{1}{1+e^2},\; \frac{e^2}{1+e^2},\; 0\right] \approx [0.1192,\; 0.8808,\; 0]$
   - 第 $2$ 行：$[\frac{e^1}{3e^1}, \frac{e^1}{3e^1}, \frac{e^1}{3e^1}] = \left[\frac{1}{3},\; \frac{1}{3},\; \frac{1}{3}\right]$
   故：
   $$A = \begin{bmatrix} 1 & 0 & 0 \\ \frac{1}{1+e^2} & \frac{e^2}{1+e^2} & 0 \\ \frac{1}{3} & \frac{1}{3} & \frac{1}{3} \end{bmatrix}$$

4. **计算输出矩阵 $Y = AV$**：
   $$Y = \begin{bmatrix} 1 & 0 & 0 \\ \frac{1}{1+e^2} & \frac{e^2}{1+e^2} & 0 \\ \frac{1}{3} & \frac{1}{3} & \frac{1}{3} \end{bmatrix} \begin{bmatrix} 2 & 0 \\ 0 & 4 \\ 2 & 2 \end{bmatrix} = \begin{bmatrix} 2 & 0 \\ \frac{2}{1+e^2} & \frac{4e^2}{1+e^2} \\ \frac{4}{3} & 2 \end{bmatrix} \approx \begin{bmatrix} 2.0000 & 0.0000 \\ 0.2384 & 3.5232 \\ 1.3333 & 2.0000 \end{bmatrix}$$

---

#### Q9. 解答步骤
1. **图块数量与总序列长度**：
   $$N_{\text{patch}} = \frac{224}{16} \times \frac{224}{16} = 14 \times 14 = 196$$
   拼接 `[CLS]` Token 后，总序列长度：
   $$N = N_{\text{patch}} + 1 = \mathbf{197}$$

2. **输入嵌入层总参数量**：
   - 每个展平图块维度：$P^2 C = 16 \times 16 \times 3 = 768$。
   - **Patch Linear Projection（含 Bias）**：$768 \times 768 + 768 = 589{,}824 + 768 = \mathbf{590{,}592}$。
   - **1D 可学习位置编码 `E_pos`**：$N \times D = 197 \times 768 = \mathbf{151{,}296}$。
   - **可学习 `[CLS]` Token**：$1 \times D = \mathbf{768}$。
   - **总参数量**：$590{,}592 + 151{,}296 + 768 = \mathbf{742{,}656}$。

3. **ViT 注意力权重矩阵显存大小 ($B=1$, FP32)**：
   - 单层注意力元素数：$h \times N^2 = 12 \times 197^2 = 12 \times 38{,}809 = 465{,}708$。
   - 全部 $L=12$ 层总元素数：$12 \times 465{,}708 = \mathbf{5{,}588{,}496}$ 个浮点数。
   - FP32 总显存：
     $$\frac{5{,}588{,}496 \times 4\text{ bytes}}{1024^2} = \frac{22{,}353{,}984}{1{,}048{,}576} \approx \mathbf{21.32\text{ MB}}$$

4. **对比 $512 \times 512$ 像素级 Token（$h=16, L=48$, FP32）**：
   - 序列长度 $N_{\text{pix}} = 512 \times 512 = 262{,}144 = 2^{18}$。
   - 总元素数：$L \times h \times N_{\text{pix}}^2 = 48 \times 16 \times (2^{18})^2 = 768 \times 2^{36} \approx 5.2777 \times 10^{13}$ 个浮点数。
   - FP32 总显存：
     $$\frac{768 \times 2^{36} \times 4\text{ bytes}}{2^{40}\text{ bytes/TiB}} = \frac{3072 \times 2^{36}}{2^{40}} = \frac{3072}{16} = \mathbf{192\text{ TiB}}\quad(\text{若按 } 10^{12}\text{ 换算约 } 211.11\text{ TB})$$
   - **结论**：像素级自注意力的 $O(R^4)$ 显存增长会瞬间击穿任何 GPU 显存，而 Patchify 以步长 $P$ 将序列长度压缩 $P^2$ 倍（即注意力矩阵大小压缩 $P^4$ 倍！例如 $P=16$ 时压缩 $16^4 = 65{,}536$ 倍），使高分辨率视觉 Transformer 训练成为可能。

---

### Part IV. 综合简答与设计题解析

#### Q10. 参考答案要点
1. **三维度对比**：
   - **归纳偏置 (Inductive Bias)**：CNN 具备局部性、权重共享与平移等变性（配合池化实现平移不变性）；ViT 几乎无二维空间局部先验（除 Patch 切分外），依赖从数据中自主学习空间关系。
   - **数据需求与 Scaling Law**：小/中数据集下 CNN 凭借强归纳偏置胜出；超大规模数据集（如 JFT-300M）下 ViT 突破归纳偏置限制，精度与算力效率 (TPU days) 全面反超 CNN。
   - **感受野演化**：CNN 浅层感受野小，需逐层堆叠扩大感受野；ViT 第 1 层即通过全局自注意力获得全图感受野。
2. **场景选型与理由**：
   - **场景 A 选 CNN（如轻量级 ResNet / MobileNet）**：仅有 $3{,}000$ 张图像，从头训练 ViT 会严重过拟合；且边缘设备算力/显存有限，CNN 无 $O(N^2)$ 注意力矩阵开销，低延迟优势明显。（*补救策略*：若必须用 ViT，应加载在大规模自然/医学图像上预训练的 ViT 权重进行**迁移学习/微调**，并配合强数据增强与正则化）。
   - **场景 B 选 ViT（或基于 ViT 的多模态 Transformer）**：拥有 $5$ 亿图文对数据与大规模 GPU 集群，完全处于 ViT Scaling Law 优势区间；且 ViT 的 Patch Token 可与文本 Token 直接拼接进同一注意力层，天然支持跨模态深度交互与全局空间关系推理。

#### Q11. 参考答案要点
1. **Transformer 取代 RNN 的两大本质优势**：
   - **并行计算能力**：RNN 必须按时间步顺序计算 $h_t = f_W(h_{t-1}, x_t)$，无法跨步并行；Transformer 对所有位置同时做矩阵乘法 $QK^T$，训练吞吐量与 GPU 利用率呈数量级提升。
   - **长程依赖路径长度**：RNN 中相距 $N$ 步的 Token 需经过 $O(N)$ 次非线性状态传递，梯度极易消失；Transformer 中任意两个 Token 通过 Self-Attention 直接相连，路径长度为 **$O(1)$**，极大缓解了长距离信息衰减。
2. **两个设计错误的失效模式分析**：
   - **(a) 图像 Patch 序列缺少位置编码**：由于 Self-Attention 具有排列等变性，去掉位置编码后，Encoder 将把图像块视为**无序的视觉词袋 (Bag of Patches)**。模型虽能识别“图像里有猫和沙发”，但完全无法区分“猫在沙发上”还是“猫在沙发下”，导致生成的字幕丢失所有空间方位与几何结构关系。
   - **(b) Cross-Attention 中 $Q$ 与 $K, V$ 角色颠倒**：Cross-Attention 的输出序列长度与维度由 **$Q$ 的长度决定**，内容则是 **$V$ 的加权和**。若把 $Q$ 设为图像编码特征（长度 $N_{\text{img}}$），把 $K, V$ 设为 Decoder 历史文本（长度 $t$），则：(1) 输出序列长度变为固定的 $N_{\text{img}}$，与当前自回归生成第 $t$ 个词所需的长度彻底错位，维度无法对齐；(2) 解码器无法用“当前想生成的词状态”去检索“图像中的对应区域”，反而变成了用图像区域去聚合文本历史，语义逻辑完全崩溃。
