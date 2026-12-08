# AIAA 3201 Introduction to Computer Vision：第 8 课 循环神经网络与 Transformer（Recurrent Neural Networks & Transformers）

> **课程模块**：AIAA 3201 第 8 课 · 循环神经网络与 Transformer  
> **配套实验**：`Lab/lab_week08_student.zip`（Vanilla RNN Cell, Scaled Dot-Product Attention, Positional Encoding 与热力图可视化）  
> **配套练习**：[../Practice/第8课_循环神经网络与Transformer_练习.ipynb](../Practice/第8课_循环神经网络与Transformer_练习.ipynb)  
> **考纲权重 & 难度提示**：**极高权重（2025 期末真题直接占 ≥ 18 分）**。直接覆盖单选题 `I.4`（ViT 切块投影机制）、`I.5`（自注意力复杂度 $O(N^2)$）、`I.9`（置换等变性与位置编码）、多选题 `II.9`（$QK^\top$ 计算与 $O(N^2)$ 显存瓶颈）、计算题 `III.3`（$2\times 2$ 缩放点积注意力精确符号手算）以及简答题 `IV.2`（CNN vs. ViT 归纳偏置、数据规模与计算复杂度全面对比）。

---

## 一、 本章知识框架与核心脉络

![第8课知识脉络图](images/ch08_roadmap.svg)

本章系统梳理了序列建模与视觉架构的范式演进。顺着下面这条**问题驱动的五阶段演进主线**，可以更清晰地把握各个模型之间的承接关系：

1. **为什么传统 CNN 不够用了？** 标准前馈网络与 CNN 只能接收固定尺寸的张量、输出固定维度的向量；一旦遇到**图像字幕生成（输出词数不定）**或**视频理解（输入帧数不定）**，固定拓扑便难以适用 $\implies$ 催生出**跨时间步共享权重的循环神经网络（RNN）**。
2. **为什么 Vanilla RNN 难以处理长序列？** 沿时间反向传播（BPTT）需要将同一个权重矩阵连乘几十上百次，容易引发**梯度爆炸**导致数值发散，或引发**梯度消失**导致遗忘早期信息 $\implies$ 催生出带**细胞状态加法通路的门控网络（LSTM）**。
3. **为什么连 Seq2Seq + LSTM 仍存在瓶颈？** 把整张高分辨率图像或整段长句压缩进**唯一一个固定长度向量 $c$**，空间位置信息（“哪里有什么”）损失严重 $\implies$ 催生出**每一步动态回看局部区域的注意力机制（Bahdanau / Spatial Attention）**。
4. **既然注意力机制有效，能否摆脱串行的 RNN？** 将注意力抽象为矩阵化的**缩放点积自注意力（Scaled Dot-Product Self-Attention）**，配合**位置编码、因果掩码与多头子空间**，彻底移除循环递推 $\implies$ 诞生**高度并行、任意两步路径长度恒为 $O(1)$ 的 Transformer**。
5. **如何将 Transformer 迁移回纯视觉图像？** 直接把每个像素当作 Token 会触发 $O(R^4)$ 级别的百 TB 显存瓶颈；将图像切分为 $16\times 16$ 的图块作为“视觉词元” $\implies$ 诞生 **Vision Transformer（ViT）** 与具备无标签语义分割涌现能力的**自监督 DINO**。

| 模块 | 阶段 | 核心内容与承上启下关系 | 对应考点 / Lab |
| :--- | :--- | :--- | :--- |
| **1. 课前回顾：残差与优化** | **基础复盘** | ResNet 残差梯度通路；SGD 三大病症 $\to$ Momentum / AdaGrad / RMSProp / Adam 偏差修正；Dropout 集成观与迁移学习决策 | 随堂辨析；2025 I.7, II.2, II.8 |
| **2. RNN、BPTT 与门控记忆** | **序列递推** | 4 种变长序列范式；Elman RNN 隐状态递推；BPTT 雅可比连乘与梯度裁剪；LSTM 四门控加法通路；Seq2Seq 单向量信息瓶颈 | Lab 8 Task 1；信息瓶颈专题 |
| **3. 时空注意力到通用层** | **注意力抽象** | Show, Attend & Tell 软/硬注意力；Bahdanau 对齐；通用注意力四步演进（拉平 $\to$ 点积 $\to$ 除以 $\sqrt{d_k}$ 方差证明 $\to$ Q/K/V 解耦） | Lab 8 Task 2；缩放方差专题；2025 III.3 |
| **4. Self-Attention 与 Transformer** | **核心架构** | 置换等变性严格证明；正弦/可学习位置编码；Causal Mask 填 $-\infty$；多头注意力；Encoder/Decoder、Pre-LN vs Post-LN 与 Cross-Attention | Lab 8 Task 3；2025 I.5, I.9, II.9 |
| **5. ViT、复杂度与自监督 DINO** | **视觉前沿** | 像素级百 TB 显存瓶颈 $\to$ Patchify 分块投影；`[CLS]` 与位置插值；CNN vs ViT 归纳偏置与数据拐点；DINO 动量师生 + Centering | 2025 I.4, IV.2（10 分简答大题） |

---

## 二、 核心概念与底层原理精讲

### 2.1 课前回顾：残差网络、自适应优化器演进与泛化

在正式踏入序列模型之前，我们先系统复盘训练现代深度网络（尤其是接下来的 Transformer！）不可或缺的三大基石：**残差连接、Adam 优化器与正则化迁移策略**。

#### 2.1.1 ResNet 残差连接与 SGD 的优化困难

- **ResNet 残差动机（Exam 2025 I.7）**：将网络加深的障碍不是过拟合，而是**优化退化（Degradation）**——56 层普通网络的**训练集误差**反而比 20 层更高。残差块令输出为 $H(x) = F(x) + x$：前向传播时，让权重趋近 $0$ 拟合残差微扰 $F(x) \to 0$ 远比让多层非线性层拟合恒等映射 $H(x)=x$ 容易；反向传播时，$\frac{\partial L}{\partial x} = \frac{\partial L}{\partial H}\left(I + \frac{\partial F}{\partial x}\right)$ 中的单位阵 $I$ 保证了梯度可以无衰减直达浅层——**后文讲到的 LSTM 细胞状态和 Transformer 残差连接，本质上都是这一加法梯度通路的延伸。**
- **原始 SGD 面临的三大优化困难**：
  1. **病态曲率与高条件数（High Condition Number）**：损失曲面的海森矩阵（Hessian）最大奇异值与最小奇异值之比 $\kappa = \sigma_{\max} / \sigma_{\min} \gg 1$，形成“横向极平缓、纵向极陡峭”的狭长峡谷。步长稍大就在陡峭崖壁间剧烈震荡（Jitter），步长调小又在平缓谷底进展缓慢。
  2. **鞍点围困（Saddle Points）**：在百万维参数空间中，梯度全为 $0$ 的驻点极少是真正的局部极小值，绝大多数都是“部分方向向上弯、部分方向向下弯”的马鞍面。原始 SGD 一旦落入梯度接近 $0$ 的鞍点平台就会停滞。
  3. **小批量梯度噪声（Minibatch Noise）**：每次仅抽样几十张图估算梯度，更新方向持续波动。
- **从 Momentum 到 RMSProp 的三步演进（含高频辨析）**：
  - **SGD + Momentum**：类比物理质点滚下山坡，维护速度变量 $v_{t} = \rho v_{t-1} + g_t$（摩擦系数 $\rho$ 常取 $0.9$ 或 $0.99$），再用 $\theta_{t} = \theta_{t-1} - \alpha v_{t}$ 更新。陡峭方向正负交替的梯度相互抵消，平缓方向同向梯度持续累积加速，还能凭惯性越过鞍点。**概念辨析**：Momentum 所有参数共用同一个学习率，**并没有**给每个参数分配独立的自适应步长。
  - **AdaGrad**：维护历史梯度平方累加和 $G_t = G_{t-1} + g_t \odot g_t$，更新时除以 $\sqrt{G_t} + \epsilon$。陡峭方向 $g_t$ 大，分母涨得快，自动减小步长；平缓方向 $g_t$ 小，分母小，相对放大步长。**核心缺陷**：因为 $g_t^2 \ge 0$，分母 $G_t$ 单调不减，训练中后期有效学习率 $\alpha / \sqrt{G_t} \to 0$，网络尚未收敛便可能提前停滞。
  - **RMSProp**：将累加器改为指数移动平均（EMA）：$G_t = \rho G_{t-1} + (1 - \rho)(g_t \odot g_t)$，仅统计近期曲率尺度，有效克服了 AdaGrad 后期步长归零的问题。

#### 2.1.2 Adam 优化器与零初始化偏差修正

##### 动机与直觉：为什么直接拼接 Momentum 与 RMSProp 会在初期失真？
自然地，我们希望将 Momentum 的一阶动量 $m_t$（平滑方向）与 RMSProp 的二阶动量 $v_t$（自适应步长）结合起来，构成未修正版本的“Adam (almost)”。但若将初值直接设为 $m_0 = \mathbf{0}, v_0 = \mathbf{0}$，会在初期引入显著偏差：在标准超参数 $\beta_1 = 0.9, \beta_2 = 0.999$ 下，第 $1$ 步算出的 $v_1 = 0.999 \times 0 + 0.001 g_1^2 = 0.001 g_1^2$，比真实的梯度平方缩小了 **$1000$ 倍**。开根号放入分母后，会导致前几步的更新步长严重偏大。因此必须引入**偏差修正（Bias Correction）**。

##### 数学定义与符号说明

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) (g_t \odot g_t)
$$

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad \theta_t = \theta_{t-1} - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

其中各符号的含义如下：
- $g_t = \nabla_\theta L(\theta_{t-1}) \in \mathbb{R}^P$：第 $t$ 步（$t \ge 1$）求出的参数梯度向量；$\odot$ 表示逐元素相乘。
- $m_t, v_t \in \mathbb{R}^P$：有偏的一阶矩（梯度均值）和二阶矩（梯度未中心化方差）滑动估计，初值 $m_0 = v_0 = \mathbf{0}$。
- $\beta_1, \beta_2 \in [0, 1)$：一阶与二阶衰减率（常用默认组合：$\beta_1 = 0.9, \beta_2 = 0.999$）；注意公式中 $\beta_1^t, \beta_2^t$ 的上标 $t$ 表示 **$t$ 次幂**。
- $\hat{m}_t, \hat{v}_t \in \mathbb{R}^P$：除以 $1 - \beta^t$ 还原后的**无偏估计**；当 $t \to \infty$ 时，$\beta^t \to 0$，修正系数自动趋近于 $1$。
- $\alpha$：全局学习率（Transformer / CNN 常用起点 $10^{-3}$ 或 $5 \times 10^{-4}$）；$\epsilon \approx 10^{-8}$ 防止除零。

##### 推导过程：偏差修正因子的等比数列证明
将二阶动量递推式 $v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$ 从第 $t$ 步一路展开回 $v_0 = 0$：

$$
\begin{aligned}
v_t &= \beta_2 \bigl(\beta_2 v_{t-2} + (1 - \beta_2) g_{t-1}^2\bigr) + (1 - \beta_2) g_t^2 \\
&= \beta_2^t v_0 + (1 - \beta_2) \sum_{k=1}^{t} \beta_2^{t-k} g_k^2 = (1 - \beta_2) \sum_{k=1}^{t} \beta_2^{t-k} g_k^2
\end{aligned}
$$

假设训练初期各步梯度的二阶矩平稳，即 $\mathbb{E}[g_k^2] = \sigma_g^2$。对两边取数学期望，并套用有限等比数列求和公式 $\sum_{j=0}^{t-1} \beta_2^j = \frac{1 - \beta_2^t}{1 - \beta_2}$：

$$
\mathbb{E}[v_t] = (1 - \beta_2) \sum_{k=1}^{t} \beta_2^{t-k} \mathbb{E}[g_k^2] = \sigma_g^2 (1 - \beta_2) \cdot \frac{1 - \beta_2^t}{1 - \beta_2} = (1 - \beta_2^t) \sigma_g^2
$$

由此可见，$v_t$ 的期望比真实二阶矩 $\sigma_g^2$ 少乘了一个系数 $(1 - \beta_2^t)$。两边同除以 $(1 - \beta_2^t)$，即得严格无偏估计 $\mathbb{E}[\hat{v}_t] = \sigma_g^2$（一阶矩 $\hat{m}_t$ 完全同理）。

##### 手算示例：第 $t=1$ 步的偏差修正对比
设单个标量参数在第 $1$ 步梯度为 $g_1 = 2.0$，取 $\beta_1 = 0.9, \beta_2 = 0.999, \alpha = 0.001, \epsilon = 10^{-8}$：
- 未修正动量：$m_1 = 0.1 \times 2.0 = 0.2$，$v_1 = 0.001 \times 2.0^2 = 0.004$。若**不加修正**直接更新，步长为 $0.001 \times 0.2 / \sqrt{0.004} \approx 0.003162$（是设定学习率 $\alpha$ 的 **$3.16$ 倍**，若 $\beta_2=0.9999$ 甚至会放大 $10$ 倍）。
- **加上偏差修正**：$\hat{m}_1 = \frac{0.2}{1 - 0.9^1} = 2.0$（精准还原 $g_1$），$\hat{v}_1 = \frac{0.004}{1 - 0.999^1} = 4.0$（精准还原 $g_1^2$）。最终第 $1$ 步更新量 $\Delta \theta_1 = 0.001 \times \frac{2.0}{\sqrt{4.0}} = 0.001$，恰好落在预设步长 $\alpha$ 上。

#### 2.1.3 常用正则化方法与迁移学习 $2 \times 2$ 决策矩阵

- **Early Stopping（早停）**：训练损失一路下降而验证集准确率开始掉头向下时立即停训（或全程保留验证集最高分 Checkpoint）。
- **Dropout（随机失活，Exam 2025 II.8）**：训练时每轮以概率 $p$ 随机把神经元输出置零（**注意不是永久删节点！**“训练中永久移除神经元”是考场典型错误选项）。一个含 $4096$ 个神经元的全连接层拥有 $2^{4096} \approx 10^{1233}$ 种二值掩码组合（全宇宙原子总数才约 $10^{82}$），相当于在训练一个**共享权重的超大规模子网络隐式集成（Implicit Ensemble）**。
- **数据增强与迁移学习决策表**：CNN 浅层提取通用边缘纹理（Generic），深层提取特定语义类别（Specific）。面对新任务时按“**数据量多少 $\times$ 域差异大小**”四象限决策：(1) 数据少 + 域相似 $\to$ 冻结主干，只训顶层线性分类器；(2) 数据多 + 域相似 $\to$ 微调顶层少数几层；(3) 数据多 + 域差异大 $\to$ 微调深层乃至全网；(4) 数据少 + 域差异大 $\to$ 最棘手，尝试从网络浅/中层特征图引出线性分类器并配合强数据增强。

---

### 2.2 循环神经网络（RNN）、序列范式与 BPTT 梯度困局

#### 2.2.1 Vanilla / Elman RNN 递推机制与四种序列计算图

##### 动机与直觉：为什么 CNN 与 MLP 难以处理变长序列？
在前面的课程中，无论是 MLP 还是 ResNet，都受限于同一结构假设：**输入张量尺寸固定，输出向量维度固定**。而现实视觉任务中存在大量**变长序列（Variable-length Sequences）**：同一张照片，有人用 5 个词概括 `"A dog on grass"`，有人用 20 个词细致描绘；一段监控视频可能是 3 秒（90 帧），也可能是 2 分钟（3600 帧）。若强行使用固定接收 100 个词的拼接 MLP，不仅参数量暴增且无法处理超过长度上限的序列，而且在不同位置学到的语义规律也无法共享。因此，我们需要一种**无论序列多长，都用同一组共享权重逐步读取输入，并在内部维护动态记忆状态**的架构——即 **Elman RNN（Vanilla RNN）**。

##### 数学定义与符号说明

$$
h_t = f_W(h_{t-1}, x_t) = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b_h), \qquad y_t = W_{hy} h_t + b_y
$$

（若为 **CNN+RNN 图像描述任务**，工程上通常将预训练 CNN 提取的图像特征向量 $v \in \mathbb{R}^{d_v}$ 通过视觉投影矩阵 $W_{ih} \in \mathbb{R}^{d_h \times d_v}$ 注入隐状态：$h_t = \tanh(W_{xh} x_t + W_{hh} h_{t-1} + W_{ih} v + b_h)$。）

其中各符号的含义如下：
- $t \in \{1, 2, \dots, T\}$：时间步索引（如句子中的第 $t$ 个单词，或视频中的第 $t$ 帧），序列总长 $T$ 可以因样本而异。
- $x_t \in \mathbb{R}^{d_x}$：第 $t$ 步的输入向量（例如单词的 One-hot / 词嵌入向量，或单帧 CNN 特征）。
- $h_{t-1}, h_t \in \mathbb{R}^{d_h}$：上一时间步的隐状态与更新后的新隐状态（Hidden State），初始步通常设 $h_0 = \mathbf{0}$。
- $W_{hh} \in \mathbb{R}^{d_h \times d_h}$：**状态转移矩阵**，决定如何将旧隐状态 $h_{t-1}$ 传递到下一步。
- $W_{xh} \in \mathbb{R}^{d_h \times d_x}$：**输入投影矩阵**，决定如何将当前输入 $x_t$ 写入隐状态。
- $W_{hy} \in \mathbb{R}^{d_y \times d_h}$：**输出读出矩阵**，从当前隐状态 $h_t$ 预测输出 Logits $y_t \in \mathbb{R}^{d_y}$（偏置分别为 $b_h \in \mathbb{R}^{d_h}, b_y \in \mathbb{R}^{d_y}$）。
- $\tanh(\cdot)$：双曲正切激活函数，将隐状态每一维压缩在 $(-1, 1)$ 有界区间内，防止前向数值无限发散。
- **核心特征**：**所有时间步 $t=1\dots T$ 完全共享同一组 $(W_{hh}, W_{xh}, W_{hy}, b_h, b_y)$**，因此参数量仅取决于特征维度 $(d_x, d_h, d_y)$，与序列长度 $T$ 无关。

##### 推导过程：参数共享下的总参数量与展开形式
将递推式从 $t=1$ 连续展开至 $t=3$：$h_1 = \tanh(W_{hh} h_0 + W_{xh} x_1 + b_h)$，$h_2 = \tanh\bigl(W_{hh}\tanh(W_{hh} h_0 + W_{xh} x_1 + b_h) + W_{xh} x_2 + b_h\bigr)$……无论展开多少步 $T$，网络需要存储的可学习标量参数总数恒为：

$$
P_{\text{RNN}} = \underbrace{d_h \times d_h}_{W_{hh}} + \underbrace{d_h \times d_x}_{W_{xh}} + \underbrace{d_h}_{b_h} + \underbrace{d_y \times d_h}_{W_{hy}} + \underbrace{d_y}_{b_y} = d_h(d_h + d_x + 1) + d_y(d_h + 1)
$$

对比将 $T$ 步直接拼接进非共享 MLP 所需的 $T \cdot d_x \cdot d_h$ 参数，RNN 实现了对任意长度 $T$ 的 **$O(1)$ 参数量泛化**。

##### 手算示例：`"hello"` 字符级语言模型追踪
设词表为 `[h, e, l, o]`（$d_x = d_y = 4$），用 One-hot 编码：`h=[1,0,0,0]^T, e=[0,1,0,0]^T, l=[0,0,1,0]^T, o=[0,0,0,1]^T`，设隐层维度 $d_h = 3$：
- 整座网络总参数量恒为 $3 \times (3 + 4 + 1) + 4 \times (3 + 1) = 24 + 16 = \mathbf{40}$ 个浮点数（即使处理万字长文本也只需这 40 个参数）。
- 训练序列 `"hello"` 时，输入序列为 `["h", "e", "l", "l"]`，监督目标为下一步字符 `["e", "l", "l", "o"]`（每步用 Softmax + 交叉熵损失监督）；测试采样时，第 1 步输入 `"h"`，假设 $y_1$ 经 Softmax 得概率 `[0.03, 0.84, 0.00, 0.13]`，采样出 `"e"` 后立即将 `"e"` 的 One-hot 作为第 2 步输入 $x_2$ 喂回同一组权重继续滚动生成。

依托这一基本单元，RNN 可以灵活构建**四种经典序列计算图范式**：
1. **One-to-Many（一对多）**：如**图像字幕生成（Image Captioning）**。输入 1 张图，第 0 步喂入特殊起始符 `<START>`，每步输出一个词并自回归喂给下一步（字符级语言模型 `"hello"` 采样同理），直到采样出终止符 `<END>` 停止。
2. **Many-to-One（多对一）**：如**视频动作识别**或情感分类。连续读入 $T$ 帧视频，仅在最后一步 $h_T$ 接分类器输出单一动作标签。
3. **同步 Many-to-Many（同步多对多）**：如**视频逐帧分类**。每读一帧 $x_t$ 立即输出一帧预测 $y_t$ 并算单步损失 $L_t$，总损失 $L = \sum_{t=1}^T L_t$。
4. **异步 Many-to-Many / Seq2Seq（编码器-解码器）**：如**机器翻译**或**视频生成字幕**。由“Many-to-One 编码器”把整段输入序列浓缩成**单一固定向量 $c = h_T$**，再由“One-to-Many 解码器”从 $c$ 展开生成变长目标句。
   - **核心局限——固定向量信息瓶颈（Information Bottleneck）**：无论一段视频有 1000 帧还是一张图包含丰富的局部细节，Seq2Seq 都强迫编码器将所有信息压缩进唯一一个定长向量 $c$ 中。这会导致：(a) 长序列早期帧的信息在反复覆盖中被遗忘；(b) 全局单向量只保留了粗略的 **“What（图里大概有什么）”**，丢失了 **“Where（红帽子、滑板、小狗分别在哪个位置）”**，容易引发把白色毛皮大衣误判为抱猫、把蜘蛛网误判为鼠标等语义幻觉。

#### 2.2.2 随时间反向传播（BPTT）、梯度爆炸/消失与梯度裁剪

##### 动机与直觉：为什么 Vanilla RNN 难以捕捉长距离依赖？
虽然 RNN 在结构上可以处理任意长度的序列，但在按时间展开执行训练——即**随时间反向传播（Backpropagation Through Time, BPTT）**——时，实践中很快暴露出一个严重问题：只要序列超过二三十步，模型要么 Loss 突然变为 `NaN`（**梯度爆炸**），要么无法学出句首主语与句尾动词之间的长距离依赖（**梯度消失**）。其根源在于反向链式法则中的矩阵连乘。

##### 数学定义与符号说明

$$
\frac{\partial L_T}{\partial h_k} = \left(\prod_{t=k+1}^{T} \frac{\partial h_t}{\partial h_{t-1}}\right) \frac{\partial L_T}{\partial h_T}, \qquad \text{其中 } \frac{\partial h_t}{\partial h_{t-1}} = W_{hh}^\top \operatorname{diag}\!\left(1 - h_t \odot h_t\right)
$$

（注：此处采用列向量梯度约定 $\frac{\partial L}{\partial h} \in \mathbb{R}^{d_h \times 1}$；若采用行向量雅可比约定，则写为 $\frac{\partial L_T}{\partial h_k} = \frac{\partial L_T}{\partial h_T} \prod_{t=T}^{k+1} \operatorname{diag}(1 - h_t^2) W_{hh}$，二者互为转置，谱范数性质完全相同。）

其中各符号的含义如下：
- $L_T \in \mathbb{R}$：第 $T$ 步终点的标量损失函数；$k < T$ 是早期某个时间步，时间跨度为 $T - k$ 步。
- $\operatorname{diag}(1 - h_t \odot h_t) \in \mathbb{R}^{d_h \times d_h}$：对角矩阵，对角线元素是 $\tanh$ 在第 $t$ 步的导数 $\tanh'(z_t) = 1 - \tanh^2(z_t) = 1 - h_{t,m}^2 \in (0, 1]$。
- $\prod_{t=k+1}^T (\cdot)$：跨越 $T - k$ 个时间步的**雅可比矩阵连乘积**。

##### 推导过程：BPTT 雅可比连乘与梯度裁剪
设第 $t$ 步激活前线性组合为 $z_t = W_{hh} h_{t-1} + W_{xh} x_t + b_h$，则 $h_t = \tanh(z_t)$。我们先求单步转换的雅可比传递关系：
1. 由 $\frac{d}{dz}\tanh(z) = \frac{d}{dz}\frac{e^z - e^{-z}}{e^z + e^{-z}} = 1 - \tanh^2(z)$，因为 $z_t$ 的第 $m$ 维只决定 $h_t$ 的第 $m$ 维，所以 $\frac{\partial h_t}{\partial z_t} = \operatorname{diag}(1 - h_t^2)$。
2. 对线性层 $z_t = W_{hh} h_{t-1} + \dots$ 求导，可得单步状态转移梯度算子为 $\frac{\partial h_t}{\partial h_{t-1}} = W_{hh}^\top \operatorname{diag}(1 - h_t^2)$。
3. 从第 $T$ 步逆推回第 $k$ 步，链式法则要求每倒退一步就左乘一次该算子，共连乘 $T - k$ 次。对梯度范数取上界（利用矩阵相乘范数不等式 $\|AB\| \le \|A\|\|B\|$，且对任意实数有 $0 < 1 - h_{t,m}^2 \le 1 \implies \|\operatorname{diag}(1 - h_t^2)\|_2 \le 1$）：

$$
\left\|\frac{\partial L_T}{\partial h_k}\right\|_2 \le \left(\prod_{t=k+1}^{T} \|W_{hh}^\top\|_2 \cdot \|\operatorname{diag}(1 - h_t^2)\|_2\right) \left\|\frac{\partial L_T}{\partial h_T}\right\|_2 \le \bigl(\sigma_{\max}(W_{hh})\bigr)^{T - k} \left\|\frac{\partial L_T}{\partial h_T}\right\|_2
$$

这里 $\sigma_{\max}(W_{hh})$ 是转移矩阵 $W_{hh}$ 的**最大奇异值**。这揭示了两种极端情况：
- **情况 A：梯度消失（Vanishing Gradient）**：若 $\sigma_{\max}(W_{hh}) < 1$（或者即使 $\sigma_{\max} \ge 1$，但神经元进入饱和区使 $1 - h_t^2 \to 0$），设每步有效收缩率为 $\gamma < 1$，则跨过 $T-k$ 步后梯度以 $\gamma^{T-k}$ **指数级衰减归零**。早期时间步对最终误差的贡献完全淹没在浮点舍入误差中，模型丧失长程记忆。
- **情况 B：梯度爆炸（Exploding Gradient）与梯度裁剪（Gradient Clipping）**：若 $\sigma_{\max}(W_{hh}) > 1$ 且激活未饱和，梯度范数会按 $\sigma_{\max}^{T-k}$ **指数级放大**，单步更新即可将参数推向发散。工程上常用的缓解手段是**按范数梯度裁剪**：当全局梯度范数 $\|g\|_2 > \tau$（阈值 $\tau$）时，保持方向不变、将模长截断为 $\tau$：

$$
\hat{g} = \begin{cases} g, & \text{若 } \|g\|_2 \le \tau \\ \dfrac{\tau}{\|g\|_2} g, & \text{若 } \|g\|_2 > \tau \end{cases}
$$

**核心辨析**：梯度裁剪只能限制过大的梯度（缓解梯度爆炸），却**无法把已经衰减至 $10^{-20}$ 且被数值噪声淹没的微小梯度恢复（解决不了梯度消失）**。要根治梯度消失，必须改进 RNN 的底层递推结构。

##### 手算示例：2 步前向计算与 20 步反向连乘对比
- **前向 2 步手算**：设 $d_x = d_h = 2$，$h_0 = [0, 0]^\top, b_h = [0, 0]^\top$，$W_{hh} = \begin{bmatrix} 0.5 & 0 \\ 0 & -0.5 \end{bmatrix}$，$W_{xh} = I_2$。输入 $x_1 = [1, 0]^\top, x_2 = [0, 1]^\top$：
  - $t=1$：$z_1 = W_{hh} h_0 + x_1 = [1, 0]^\top \implies h_1 = [\tanh(1), \tanh(0)]^\top \approx [0.7616, 0]^\top$。
  - $t=2$：$z_2 = W_{hh} h_1 + x_2 = [0.5 \times 0.7616, 0]^\top + [0, 1]^\top = [0.3808, 1]^\top \implies h_2 = [\tanh(0.3808), \tanh(1)]^\top \approx [0.3634, 0.7616]^\top$（可见第 1 步的信息 $0.7616$ 仅过一步就衰减到了 $0.3634$）。
- **20 步反向连乘对比**：在标量简化情形下（设未饱和 $\tanh' \approx 1$），若 $w_{hh} = 0.5$，仅跨越 $20$ 个词，梯度就萎缩为 $0.5^{20} \approx \mathbf{9.54 \times 10^{-7}}$（缩小约一百万倍）；反之若 $w_{hh} = 2.0$，跨越 $20$ 个词梯度则放大为 $2^{20} = \mathbf{1{,}048{,}576}$（放大约一百万倍）。

---

### 2.3 LSTM 门控机制与细胞状态加法通路

#### 动机与直觉：如何让梯度跨越多步稳定传播？
回顾 ResNet 缓解百层 CNN 梯度消失的思路：将纯乘法复合 $H(x)=F(x)$ 改为**加法恒等支路 $H(x) = x + F(x)$**。Vanilla RNN 之所以难以保留长期记忆，是因为每一步都强制通过 $h_t = \tanh(W_{hh} h_{t-1} + \dots)$ 对旧状态进行非线性重写。Hochreiter 与 Schmidhuber（1997）提出的**长短期记忆网络（LSTM, Long Short-Term Memory）**在隐状态 $h_t$ 之外单独开辟了一条贯穿时间步的**细胞状态通路（Cell State $c_t$）**，并利用**四个可学习的门控单元**动态调节遗忘、写入与输出。

#### 数学定义与符号说明

$$
\begin{aligned}
i_t &= \sigma(W_{xi} x_t + W_{hi} h_{t-1} + b_i) \quad &&\text{（输入门 Input Gate）} \\
f_t &= \sigma(W_{xf} x_t + W_{hf} h_{t-1} + b_f) \quad &&\text{（遗忘门 Forget Gate）} \\
o_t &= \sigma(W_{xo} x_t + W_{ho} h_{t-1} + b_o) \quad &&\text{（输出门 Output Gate）} \\
g_t &= \tanh(W_{xg} x_t + W_{hg} h_{t-1} + b_g) \quad &&\text{（候选记忆 Candidate / Cell Gate）}
\end{aligned}
$$

$$
c_t = f_t \odot c_{t-1} + i_t \odot g_t, \qquad h_t = o_t \odot \tanh(c_t)
$$

其中各符号的含义如下：
- $c_{t-1}, c_t \in \mathbb{R}^{d_h}$：**长期记忆通道（细胞状态）**；$h_{t-1}, h_t \in \mathbb{R}^{d_h}$：**短期工作记忆（对外暴露的隐状态）**。
- $i_t, f_t, o_t \in (0, 1)^{d_h}$：三个由 **Sigmoid 函数 $\sigma(z) = 1/(1+e^{-z}) \in (0,1)$** 激活的软开关向量。某维接近 $0$ 代表拦截，接近 $1$ 代表放行：
  - $f_t$（Forget Gate）决定保留 $c_{t-1}$ 的比例（例如遇到句号主语切换时置近 $0$ 以清空旧主语）；
  - $i_t$（Input Gate）决定将新候选内容 $g_t$ 写入细胞状态的比例；
  - $o_t$（Output Gate）决定当前步从 $\tanh(c_t)$ 中读取哪些维度作为输出隐状态。
- $g_t \in (-1, 1)^{d_h}$：由 **$\tanh$** 激活的**待写入候选内容**（取值有正有负，使细胞状态数值既可增加也可减少）。
- **参数打包技巧**：工程实现常将四组权重纵向拼成一个大矩阵 $W \in \mathbb{R}^{4d_h \times (d_x + d_h)}$，经一次矩阵乘法算出 $4d_h$ 维向量后再四等分切片，总参数量为 $4 d_h (d_x + d_h + 1)$（恰好是同隐层维度 Vanilla RNN 的 **4 倍**）。

#### 推导过程：细胞状态的梯度传播通路
考察长期记忆 $c_t = f_t \odot c_{t-1} + i_t \odot g_t$ 对上一步细胞状态 $c_{t-1}$ 的直接通路偏导数：

$$
\frac{\partial c_t}{\partial c_{t-1}} = \operatorname{diag}(f_t) \quad \text{（直接逐元素加法干路项）}
$$

于是从第 $T$ 步回传到早期第 $k$ 步时，主干梯度通路简化为逐元素乘积 $\prod_{t=k+1}^{T} f_t$：
1. **摆脱了权重矩阵 $W_{hh}$ 的反复连乘**，不再受 $W_{hh}$ 最大奇异值指数缩放的制约；
2. 只要网络判定某维早期信息重要，将沿途遗忘门调至 $f_t \approx 1$，即便跨越 $100$ 步，$1^{100} = 1$，**梯度依然能够几乎无衰减地传回早期时间步**（因此 LSTM 在长序列上表现明显优于 Vanilla RNN，但仍未解决 $t=1 \to T$ **顺序依赖、难以并行计算**的效率瓶颈）。

#### 手算示例：2 维记忆槽的门控更新
设 $d_h = 2$，旧细胞状态 $c_{t-1} = [10.0, -5.0]^\top$（第 1 维存着重要主语“单数”，第 2 维存着过时的定语）。当前步门控算得：遗忘门 $f_t = [0.9, 0.1]^\top$（高比例保留第 1 维，大幅擦除第 2 维），输入门 $i_t = [0.1, 0.8]^\top$，新候选内容 $g_t = [2.0, 5.0]^\top$，输出门 $o_t = [0.5, 1.0]^\top$。逐步手算：
1. 更新细胞状态：$c_t = [0.9 \times 10.0,\; 0.1 \times (-5.0)]^\top + [0.1 \times 2.0,\; 0.8 \times 5.0]^\top = [9.0, -0.5]^\top + [0.2, 4.0]^\top = [9.2, 3.5]^\top$（旧主语保留在 $9.2$，第 2 维已更新为 $3.5$）。
2. 生成对外隐状态：$\tanh(c_t) = [\tanh(9.2), \tanh(3.5)]^\top \approx [1.0000, 0.9982]^\top$，乘上输出门得 $h_t = [0.5 \times 1.0000,\; 1.0 \times 0.9982]^\top = [0.5000, 0.9982]^\top$。

---

### 2.4 打破单向量瓶颈：Bahdanau 注意力与视觉空间注意力

![第8课核心机制图](images/ch08_attention_vit.svg)

#### 动机与直觉：从固定上下文向量到动态局部聚焦
即便换用 LSTM，只要仍然沿用“编码器将整张图压缩为一个静态向量 $c$、解码器仅凭这一个 $c$ 生成整段描述”的架构，信息瓶颈就依然存在。类比人类描述照片时的视觉注视机制（*Attention Saccades*）：说出 `"person"` 时，视线聚焦在人物躯干；说出 `"wearing"` 时扫向衣领；说出 `"hat"` 时目光则移向头顶的草帽。**模型不应只依赖单一压缩向量，而应保留整张图像的空间特征网格，每生成一个词便动态检索最相关的局部区域。** 这正是机器翻译中的 **Bahdanau Attention（ICLR 2015）** 与视觉字幕经典工作 **Show, Attend and Tell（Xu et al., ICML 2015）** 的核心思想。

#### 数学定义与符号说明

设 CNN 提取出保留空间拓扑的特征网格 $z \in \mathbb{R}^{H \times W \times D}$（共 $N = H \times W$ 个局部区域特征向量 $z_{i,j} \in \mathbb{R}^D$；在 NLP 翻译中则是源语言全部词的编码隐状态 $\{z_1, \dots, z_N\}$）。在解码器即将生成第 $t$ 个词时，利用解码器上一时刻状态 $h_{t-1} \in \mathbb{R}^{d_h}$ 执行三步动态聚焦：

$$
e_{t,i,j} = f_{\text{att}}(h_{t-1}, z_{i,j}), \qquad \alpha_{t,i,j} = \frac{\exp(e_{t,i,j})}{\sum_{u=0}^{H-1}\sum_{v=0}^{W-1} \exp(e_{t,u,v})}, \qquad c_t = \sum_{i=0}^{H-1}\sum_{j=0}^{W-1} \alpha_{t,i,j} z_{i,j}
$$

其中各符号的含义如下：
- $e_{t,i,j} \in \mathbb{R}$：**未归一化对齐打分（Alignment Score）**，衡量“当前解码状态 $h_{t-1}$”与“图像网格 $(i,j)$ 处视觉特征 $z_{i,j}$”的匹配程度。在 Bahdanau 加性注意力中，$f_{\text{att}}(h_{t-1}, z_{i,j}) = v_a^\top \tanh(W_a h_{t-1} + U_a z_{i,j})$ 是一个小型双层 MLP。
- $\alpha_{t,i,j} \in (0, 1)$：**注意力权重（Attention Weights）**，将整张 $H \times W$ 打分图过一个全局 Softmax，满足概率分布性质 $\alpha_{t,i,j} > 0$ 且 $\sum_{i,j} \alpha_{t,i,j} = 1$（权重越高的位置代表模型此刻重点关注的区域）。
- $c_t \in \mathbb{R}^D$：**第 $t$ 步专属的动态上下文向量（Dynamic Context Vector）**。下标 $t$ 表明每一步输入解码器 $y_t = g_V(y_{t-1}, h_{t-1}, c_t)$ 的上下文都会随生成进度动态更新。

#### 推导过程：Soft Attention 与 Hard Attention 的可微性对比
一个值得深入理解的问题是：**训练数据并未提供“哪个词对应哪个像素区域”或“源语言词与目标语言词”的人工对齐标注，模型是如何自发学会对齐的？**
- **Soft Attention（软注意力，求数学期望）**：定义 $c_t = \mathbb{E}_{(i,j) \sim \alpha_t}[z_{i,j}] = \sum_{i,j} \alpha_{t,i,j} z_{i,j}$。用链式法则对任意网格 $(u,v)$ 的打分 $e_{t,u,v}$ 求偏导：

$$
\frac{\partial L}{\partial e_{t,u,v}} = \sum_{i,j} \left(\frac{\partial L}{\partial c_t}\right)^\top \frac{\partial c_t}{\partial \alpha_{t,i,j}} \frac{\partial \alpha_{t,i,j}}{\partial e_{t,u,v}} = \sum_{i,j} \bigl(g_{c_t}^\top z_{i,j}\bigr) \alpha_{t,i,j} (\delta_{(i,j),(u,v)} - \alpha_{t,u,v}) = \alpha_{t,u,v} \left(g_{c_t}^\top z_{u,v} - g_{c_t}^\top c_t\right)
$$

其中 $g_{c_t} = \frac{\partial L}{\partial c_t}$。括号中的含义十分清晰：如果网格 $(u,v)$ 的特征 $z_{u,v}$ 比当前平均上下文 $c_t$ 更有助于降低语言预测的交叉熵损失，梯度就会自动调高 $e_{t,u,v}$。**由于全链路光滑可微，仅靠最终单词的交叉熵监督，即可端到端学出准确的注意力热力图与跨语序对齐（例如英语 `European Economic Area` 自动对齐法语倒装词序 `zone économique européenne`）。**
- **Hard Attention（硬注意力，离散单点采样）**：如果要求模型每步按概率 $\alpha_t$ 离散采样**唯一一个网格** $s_t \sim \operatorname{Categorical}(\alpha_t)$ 并令 $c_t = z_{s_t}$，由于离散采样操作不可导，标准反向传播无法通过，必须借助高方差、难收敛的**强化学习策略梯度（REINFORCE）**。因此现代深度学习几乎普遍采用 **Soft Attention**。

#### 手算示例：$2 \times 2$ 图像网格聚焦“小狗”的空间注意力
设一张图像被 CNN 抽成 $2 \times 2$ 共 4 个区域的特征（维度 $D=2$）：左上天空 $z_{0,0}=[1, 0]^\top$，右上树枝 $z_{0,1}=[0, 1]^\top$，左下草地 $z_{1,0}=[1, 1]^\top$，右下小狗 $z_{1,1}=[0, 2]^\top$。当解码器准备生成单词 `"dog"` 时，$f_{\text{att}}$ 算出的对齐打分为 $e_t = [0,\; 0,\; 0,\; \ln 3]$：
1. 指数化：$\exp(e_t) = [e^0, e^0, e^0, e^{\ln 3}] = [1, 1, 1, 3]$，总和为 $1+1+1+3 = 6$。
2. 归一化权重：$\alpha_t = [1/6,\; 1/6,\; 1/6,\; 3/6] = [1/6,\; 1/6,\; 1/6,\; 0.5]$（右下角小狗区域获得了 $50\%$ 的主导关注权重）。
3. 加权汇总上下文：$c_t = \frac{1}{6}[1,0]^\top + \frac{1}{6}[0,1]^\top + \frac{1}{6}[1,1]^\top + \frac{3}{6}[0,2]^\top = \left[\frac{2}{6}, \frac{8}{6}\right]^\top = \left[\frac{1}{3}, \frac{4}{3}\right]^\top \approx [0.3333, 1.3333]^\top$，显著偏向小狗特征 $[0, 2]^\top$。

---

### 2.5 通用缩放点积注意力（Scaled Dot-Product Attention）（Exam 2025 III.3）

通过以下四步抽象，可将依附于 RNN 的注意力机制提炼为独立、通用的神经网络层（General Attention Layer）：
- **演进 1（空间拉平）**：无论输入原本是 $H \times W$ 网格还是句子，统一展平为 $N$ 个行向量组成的矩阵 $X \in \mathbb{R}^{N \times D}$。
- **演进 2（点积取代 MLP）**：对每对向量运行 MLP 开销过大，直接采用向量内积 $q \cdot k$ 度量相似度，从而转化为 GPU 高度擅长的矩阵乘法。
- **演进 3（多查询并行化）**：不再逐时间步查询，将 $M$ 个查询堆叠为矩阵 $Q$，一次性并行算出全部 $M \times N$ 个打分。
- **演进 4（$Q, K, V$ 角色解耦 + 除以 $\sqrt{d_k}$）**：引出 Transformer 的核心计算公式。

#### 动机与直觉：为何要拆分 Q/K/V，且为什么必须除以 $\sqrt{d_k}$？
- **问题 A：为什么不直接用原始输入 $X$ 计算 $X X^\top X$，而要引入三个投影矩阵 $W_Q, W_K, W_V$？**  
  类比图书馆检索：搜索意图对应 **Query（查询向量）**；书籍标签卡片对应 **Key（索引键）**；书中的实际内容对应 **Value（内容值）**。若不加投影而直接使用原始向量 $x_i$，同一向量既要充当“查询”又要充当“索引键”（导致相似度矩阵 $X X^\top$ 强行对称，难以刻画“动词找宾语”等非对称关系），还要兼任“传递的特征内容”，表达能力严重受限。通过三个独立线性投影 $W_Q, W_K, W_V$，索引匹配（$Q$ 对 $K$）与内容聚合（加权 $V$）得以解耦，且输出维度 $d_v$ 可独立于匹配维度 $d_k$ 设定。
- **问题 B（核心考点）：为什么点积结果必须除以 $\sqrt{d_k}$？**  
  如果不除以 $\sqrt{d_k}$，当特征维度 $d_k$ 增至 $64$ 或 $512$ 时，$d_k$ 个随机分量乘积求和会使内积数值大幅膨胀。将 `[30, 10, -20]` 这类大数值送入指数函数 $\text{softmax}$ 后，$e^{30} / (e^{30}+e^{10}+e^{-20}) \approx 0.999999998$，注意力权重会迅速坍缩为近似 one-hot 的 `[1, 0, 0]` 尖峰。此时 Softmax 进入极端饱和区，反向传播梯度几乎完全消失，网络难以继续学习。

#### 数学定义与张量形状说明

给定输入序列矩阵 $X \in \mathbb{R}^{N \times D}$（通用交叉情形下可设查询源 $X_q \in \mathbb{R}^{M \times D_q}$，键值源 $X_{kv} \in \mathbb{R}^{N \times D_{kv}}$；自注意力情形下 $M = N, X_q = X_{kv} = X$）：

$$
Q = X W_Q \in \mathbb{R}^{N \times d_k}, \qquad K = X W_K \in \mathbb{R}^{N \times d_k}, \qquad V = X W_V \in \mathbb{R}^{N \times d_v}
$$

$$
S = \frac{Q K^\top}{\sqrt{d_k}} \in \mathbb{R}^{N \times N}, \qquad A = \operatorname{softmax}_{\text{row}}(S) \in \mathbb{R}^{N \times N}, \qquad Y = \operatorname{Attention}(Q, K, V) = A V \in \mathbb{R}^{N \times d_v}
$$

各张量的形状与元素物理含义如下（手算时务必注意行列对应关系）：
- $X \in \mathbb{R}^{N \times D}$：输入包含 $N$ 个 Token（行），每个 Token 是 $D$ 维原始特征向量。
- $W_Q, W_K \in \mathbb{R}^{D \times d_k}$，$W_V \in \mathbb{R}^{D \times d_v}$：三个可学习投影权重矩阵（**注意 $Q$ 和 $K$ 的列数必须严格同为 $d_k$**，否则无法做内积；而 $V$ 的列数 $d_v$ 可以自由设定）。
- **$S = Q K^\top / \sqrt{d_k} \in \mathbb{R}^{N \times N}$（通用情形为 $M \times N$）**：**缩放对齐打分矩阵**。其**第 $i$ 行、第 $j$ 列元素 $S_{i,j} = \frac{q_i \cdot k_j}{\sqrt{d_k}}$** 表示：**第 $i$ 个 Token（持查询 $q_i$）对第 $j$ 个 Token（持键 $k_j$）的原始相关性打分**。
- **$A = \operatorname{softmax}_{\text{row}}(S) \in \mathbb{R}^{N \times N}$**：**注意力权重矩阵**。下标 `row`（对应 PyTorch 的 `dim=-1`）意味着**严格按每一行独立做归一化**：$A_{i,j} = \frac{\exp(S_{i,j})}{\sum_{r=1}^N \exp(S_{i,r})}$。因此**每一行的元素之和恒等于 $1$**（表示第 $i$ 个 Token 将注意力分配给全部 $N$ 个 Token 的权重分布；注意**列和不一定为 $1$**）。
- **$Y = A V \in \mathbb{R}^{N \times d_v}$**：融合上下文后的输出矩阵，第 $i$ 行 $y_i = \sum_{j=1}^N A_{i,j} v_j$ 即第 $i$ 个 Token 按权重 $A_{i,1\dots N}$ 对所有 Value 向量加权汇总的结果。

#### 推导过程：点积方差膨胀与 Softmax 梯度饱和证明
**第一部分（点积方差推导）**：设查询向量 $q = [q_1, \dots, q_{d_k}]^\top$ 与键向量 $k = [k_1, \dots, k_{d_k}]^\top$ 的所有 $2 d_k$ 个标量分量相互独立，且均满足零均值、单位方差：$\mathbb{E}[q_m] = \mathbb{E}[k_m] = 0$，$\operatorname{Var}(q_m) = \mathbb{E}[q_m^2] - (\mathbb{E}[q_m])^2 = 1 \implies \mathbb{E}[q_m^2] = 1$，同理 $\mathbb{E}[k_m^2] = 1$。考察未缩放点积随机变量 $u = q \cdot k = \sum_{m=1}^{d_k} q_m k_m$：
1. **求单分量乘积的期望**：因 $q_m$ 与 $k_m$ 相互独立，有 $\mathbb{E}[q_m k_m] = \mathbb{E}[q_m]\mathbb{E}[k_m] = 0 \times 0 = 0$。故总点积期望 $\mathbb{E}[u] = \sum_{m=1}^{d_k} \mathbb{E}[q_m k_m] = 0$。
2. **求单分量乘积的方差**：因 $q_m$ 与 $k_m$ 独立，$q_m^2$ 与 $k_m^2$ 亦独立，由方差定义式展开：

$$
\operatorname{Var}(q_m k_m) = \mathbb{E}\bigl[(q_m k_m)^2\bigr] - \bigl(\mathbb{E}[q_m k_m]\bigr)^2 = \mathbb{E}[q_m^2]\mathbb{E}[k_m^2] - 0^2 = 1 \times 1 = 1
$$

3. **求 $d_k$ 项独立和的总方差**：因不同维度下标 $m \neq r$ 之间彼此独立，协方差为 $0$，和的方差等于方差的和：

$$
\operatorname{Var}(q \cdot k) = \operatorname{Var}\!\left(\sum_{m=1}^{d_k} q_m k_m\right) = \sum_{m=1}^{d_k} \operatorname{Var}(q_m k_m) = \sum_{m=1}^{d_k} 1 = d_k
$$

即未缩放点积的标准差为 $\sqrt{d_k}$。当我们给点积乘上常数因子 $\frac{1}{\sqrt{d_k}}$，由方差齐次性 $\operatorname{Var}(c X) = c^2 \operatorname{Var}(X)$：

$$
\operatorname{Var}\!\left(\frac{q \cdot k}{\sqrt{d_k}}\right) = \left(\frac{1}{\sqrt{d_k}}\right)^2 \operatorname{Var}(q \cdot k) = \frac{1}{d_k} \cdot d_k = 1
$$

无论 $d_k$ 是 $16$、$64$ 还是 $1024$，缩放后打分的方差始终保持为 $1$。

**第二部分（为什么方差变大会导致梯度消失？）**：对单行 Softmax $a_j = \frac{e^{s_j}}{\sum_r e^{s_r}}$ 求雅可比矩阵元素 $\frac{\partial a_j}{\partial s_r} = a_j (\delta_{jr} - a_r)$：
- 对角元（自身导数）为 $a_j (1 - a_j)$；非对角元为 $-a_j a_r$。
- 若不除 $\sqrt{d_k}$（例如 $d_k = 64$，标准差放大 $8$ 倍），假设最大分量对应的权重趋近 $a_1 \approx 1$，其余分量 $a_{j>1} \approx 0$：则 $a_1(1-a_1) \approx 1 \times 0 = 0$，其余 $a_j(1-a_j) \approx 0 \times 1 = 0$，交叉项 $-a_1 a_j \approx 0$——**整个雅可比矩阵 $\operatorname{diag}(a) - a a^\top \to \mathbf{0}_{N \times N}$**，上游传回的梯度经此几乎归零。

#### 手算示例：2-Token、$d_k=2$ 的缩放点积注意力（对应 2025 期末真题 III.3）
设序列长 $N=2$，维度 $d_k = d_v = 2$，给定 $Q = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}$，$K = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$，$V = \begin{bmatrix} 2 & 0 \\ 0 & 4 \end{bmatrix}$：
1. **算 $Q K^\top$ 并除以 $\sqrt{2}$**：因 $K^\top = I_2$，故 $Q K^\top = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}$，缩放后 $S = \begin{bmatrix} 1/\sqrt{2} & 0 \\ 1/\sqrt{2} & 1/\sqrt{2} \end{bmatrix} \approx \begin{bmatrix} 0.7071 & 0 \\ 0.7071 & 0.7071 \end{bmatrix}$。
   - *物理含义解读*：$S_{1,1}=0.7071, S_{1,2}=0$ 说明 Token 1 更关注自身；$S_{2,1}=S_{2,2}=0.7071$ 说明 Token 2 对 Token 1 和自身给予同等关注。
2. **逐行算 Softmax 得权重 $A$**：
   - 第 1 行：$e^{1/\sqrt{2}} \approx 2.0281, e^0 = 1$，行和 $\approx 3.0281 \implies A_{1,:} = \left[\frac{e^{1/\sqrt{2}}}{e^{1/\sqrt{2}}+1},\; \frac{1}{e^{1/\sqrt{2}}+1}\right] \approx [0.6698,\; 0.3302]$。
   - 第 2 行：两个打分完全相等，直接得 $A_{2,:} = [0.5,\; 0.5]$。
3. **聚合内容 $Y = A V$**：
   - 第 1 行：$\frac{e^{1/\sqrt{2}}}{e^{1/\sqrt{2}}+1}[2, 0] + \frac{1}{e^{1/\sqrt{2}}+1}[0, 4] \approx 0.66976 \times [2, 0] + 0.33024 \times [0, 4] \approx [1.3395,\; 1.3210]$；
   - 第 2 行：$0.5 \times [2, 0] + 0.5 \times [0, 4] = [1.0000,\; 2.0000]$。
   - *缩放对比*：若维度放大到 $d_k = 64$（两个向量各重复 32 次使内积变为 $[32, 0]$）且**未除以 $\sqrt{64}=8$**，第 1 行变成 $\operatorname{softmax}([32, 0]) = [1 - 1.27\times 10^{-14},\; 1.27\times 10^{-14}]$，梯度 $a_1(1-a_1) \approx 10^{-14}$ 几乎归零；除以 $8$ 后变成 $\operatorname{softmax}([4, 0]) \approx [0.982, 0.018]$，梯度恢复到可有效传播的量级。

---

### 2.6 Self-Attention 的置换等变性证明与位置编码（Positional Encoding）（Exam 2025 I.9）

#### 动机与直觉：为什么无位置编码的自注意力对顺序不敏感？
在 RNN 中，由于按 $t=1, 2, 3$ 串行读取，“狗咬人”和“人咬狗”算出的隐状态截然不同。但在 **Self-Attention（自注意力，$Q,K,V$ 全由同一输入 $X$ 线性映射产生）** 中，每个 Token 用自身的 $q_i$ 与所有 $k_j$ 做内积，**内积与加法交换律本身并不包含行号信息**。如果将一张小狗照片切成 $3\times 3$ 九块拼图并任意打乱位置，不加位置编码的 Self-Attention 对狗头那一块算出的新特征与打乱前**完全相同**，只是输出矩阵中的行号随输入同步移动；若末端再接全局平均池化做分类，模型对原图和乱序拼图给出的预测概率将完全一致。为此，我们需要先在数学上明确这一对称性质，再为每个位置显式注入坐标信息——即**位置编码（Positional Encoding）**。

#### 数学定义与符号说明

1. **置换不变性（Permutation Invariance）vs. 置换等变性（Permutation Equivariance）**：设 $P \in \{0, 1\}^{N \times N}$ 为任意**行置换矩阵**（每行、每列恰好只有一个 $1$，其余全为 $0$；满足正交性质 $P^\top P = P P^\top = I_N$，左乘 $P X$ 表示把矩阵 $X$ 的 $N$ 行重新排列，右乘 $S P^\top$ 表示对矩阵 $S$ 的 $N$ 列做相同排列）：
   - **置换不变**：$f(P X) = f(X)$（输入重排，输出不变，如单外部 Query 池化或全局均值池化）。
   - **置换等变（Exam 2025 I.9 核心考点）**：$f(P X) = P f(X)$（输入如何重排，输出的 $N$ 行就同步做**完全相同的重排**，每个 Token 的输出值本身不变。**概念辨析**：不少初学者会将无位置编码的自注意力误称为“置换不变（Permutation Invariant）”，但若输入 $[x_0,x_1,x_2]$ 重排为 $[x_2,x_1,x_0]$，输出也会同步重排为 $[y_2,y_1,y_0]$，其严格数学定义应为 **Equivariant（置换等变）**）。
2. **正弦/余弦固定位置编码（Sinusoidal PE, Vaswani et al., 2017）**：对序列位置索引 $t \in \{0, 1, \dots, N-1\}$ 和维度对下标 $k \in \{0, 1, \dots, d_{\text{model}}/2 - 1\}$（0-indexed 标准工程约定）：

$$
\operatorname{PE}(t, 2k) = \sin(\omega_k t), \qquad \operatorname{PE}(t, 2k+1) = \cos(\omega_k t), \qquad \omega_k = \frac{1}{10000^{2k / d_{\text{model}}}}
$$

随后将位置向量逐元素加到输入嵌入上：$\tilde{X} = X + \operatorname{PE} \in \mathbb{R}^{N \times d_{\text{model}}}$（注：ViT 则常用**可学习查找表 Learned Lookup Table** $E_{\text{pos}} \in \mathbb{R}^{N \times d_{\text{model}}}$）。

其中角频率 $\omega_k$ 呈几何级数从最高频 $\omega_0 = 1$（波长 $2\pi$）指数递减到最低频 $\omega_{d/2-1} \approx 1/10000$（波长 $2\pi \times 10000$），类似于二进制计数器的低位（快速变化以分辨相邻位置）与高位（缓慢变化以编码长距离跨度）。

#### 推导过程：置换等变性与相对位置平移性质
**证明一：无位置编码的 Self-Attention 严格满足置换等变性 $\operatorname{Attn}(PX) = P \operatorname{Attn}(X)$**  
设原输入 $X \in \mathbb{R}^{N \times D}$ 对应的投影为 $Q = X W_Q, K = X W_K, V = X W_V$，打分 $S = \frac{QK^\top}{\sqrt{d_k}}$，权重 $A = \operatorname{softmax}_{\text{row}}(S)$，原输出 $Y = A V$。现在将输入行打乱为 $X' = P X$（设置换矩阵 $P$ 把第 $\pi(i)$ 行搬到了第 $i$ 行，即 $(PX)_{i,:} = X_{\pi(i),:}$）：
1. **追踪线性投影**：由矩阵乘法结合律，

$$
Q' = (PX) W_Q = P (X W_Q) = P Q, \qquad K' = P K, \qquad V' = P V
$$

2. **追踪打分矩阵**：利用转置法则 $(PK)^\top = K^\top P^\top$，

$$
S' = \frac{Q' (K')^\top}{\sqrt{d_k}} = \frac{(PQ)(K^\top P^\top)}{\sqrt{d_k}} = P \left(\frac{Q K^\top}{\sqrt{d_k}}\right) P^\top = P S P^\top
$$

3. **追踪逐行 Softmax（按元素展开验证）**：矩阵 $P S P^\top$ 的第 $(i, j)$ 个元素正是原打分矩阵的第 $(\pi(i), \pi(j))$ 个元素，即 $S'_{i,j} = S_{\pi(i), \pi(j)}$。对第 $i$ 行做 Softmax 时，分母是对所有列下标 $r=1\dots N$ 求和；因为 $\pi$ 是 $\{1,\dots,N\}$ 上的双射（仅改变求和次序，加法交换律保证总和不变）：

$$
A'_{i,j} = \frac{\exp(S_{\pi(i), \pi(j)})}{\sum_{r=1}^{N} \exp(S_{\pi(i), \pi(r)})} = \frac{\exp(S_{\pi(i), \pi(j)})}{\sum_{u=1}^{N} \exp(S_{\pi(i), u})} = A_{\pi(i), \pi(j)} = (P A P^\top)_{i,j}
$$

因此矩阵形式严格成立：$\operatorname{softmax}_{\text{row}}(P S P^\top) = P \operatorname{softmax}_{\text{row}}(S) P^\top = P A P^\top$。
4. **追踪最终加权输出（利用正交性 $P^\top P = I_N$）**：

$$
\operatorname{Attn}(PX) = A' V' = (P A P^\top)(P V) = P A (P^\top P) V = P A I_N V = P (A V) = P \operatorname{Attn}(X) \quad \blacksquare
$$

（此外，Transformer 中的 LayerNorm 与 MLP 均为逐行独立运算，同样满足 $g(PY) = P g(Y)$，故整座无位置编码的 Transformer Encoder 都具备置换等变性。）

**证明二：为什么正弦余弦位置编码能够以线性变换表达相对距离 $\Delta t$？**  
对任意固定步长偏移 $\Delta t$，利用三角和角公式展开第 $k$ 对维度在位置 $t + \Delta t$ 的编码：

$$
\begin{bmatrix} \sin\bigl(\omega_k (t + \Delta t)\bigr) \\ \cos\bigl(\omega_k (t + \Delta t)\bigr) \end{bmatrix} = \begin{bmatrix} \sin(\omega_k t)\cos(\omega_k \Delta t) + \cos(\omega_k t)\sin(\omega_k \Delta t) \\ \cos(\omega_k t)\cos(\omega_k \Delta t) - \sin(\omega_k t)\sin(\omega_k \Delta t) \end{bmatrix} = \underbrace{\begin{bmatrix} \cos(\omega_k \Delta t) & \sin(\omega_k \Delta t) \\ -\sin(\omega_k \Delta t) & \cos(\omega_k \Delta t) \end{bmatrix}}_{M_{\Delta t}^{(k)} \text{（仅依赖 }\Delta t\text{，与绝对位置 }t\text{ 无关）}} \begin{bmatrix} \sin(\omega_k t) \\ \cos(\omega_k t) \end{bmatrix}
$$

并且两个位置编码的内积为 $\sum_{k} \bigl(\sin(\omega_k t_1)\sin(\omega_k t_2) + \cos(\omega_k t_1)\cos(\omega_k t_2)\bigr) = \sum_k \cos\bigl(\omega_k(t_1 - t_2)\bigr)$，天然是**纯相对距离 $(t_1 - t_2)$ 的偶函数**。

#### 手算示例：$2\times 2$ 置换验证与 $d_{\text{model}}=4$ 正弦编码计算
- **置换验证**：沿用 2.5 节 $X = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}$，设 $W_Q = W_K = I_2, W_V = \begin{bmatrix} 2 & 0 \\ 0 & 4 \end{bmatrix}$。直接算 $\operatorname{Attn}(X)$ 得 $Y \approx \begin{bmatrix} 2.0000 & 2.0000 \\ 2.0000 & 2.6790 \end{bmatrix}$；若用交换矩阵 $P = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}$ 把输入上下两行对调成 $PX = \begin{bmatrix} 1 & 1 \\ 1 & 0 \end{bmatrix}$ 重算一遍，输出恰好变成 $Y' \approx \begin{bmatrix} 2.0000 & 2.6790 \\ 2.0000 & 2.0000 \end{bmatrix} = P Y$。一旦加上不同的位置向量 $p_0 \neq p_1$，因为 $P X + P_{\text{fixed}} \neq P(X + P_{\text{fixed}})$，置换对称性被打破，模型即可区分先后次序。
- **正弦编码手算**：设 $d_{\text{model}} = 4$，则有两对维度 $k=0, 1$，频率分别为 $\omega_0 = 10000^{0/4} = 1$，$\omega_1 = 10000^{-2/4} = 1/100 = 0.01$：
  - $t=0$：$\operatorname{PE}(0) = [\sin 0, \cos 0, \sin 0, \cos 0] = [0,\; 1,\; 0,\; 1]$；
  - $t=1$：$\operatorname{PE}(1) = [\sin 1, \cos 1, \sin 0.01, \cos 0.01] \approx [0.8415,\; 0.5403,\; 0.0100,\; 1.0000]$；
  - $t=2$：$\operatorname{PE}(2) = [\sin 2, \cos 2, \sin 0.02, \cos 0.02] \approx [0.9093,\; -0.4161,\; 0.0200,\; 0.9998]$（前两维变化迅速以区分相邻位置，后两维平缓递增以刻画全局位置）。

---

### 2.7 因果掩码注意力、多头注意力与 Transformer 编解码器

#### 2.7.1 因果掩码自注意力（Causal Masked Self-Attention）

##### 动机与直觉：并行训练解码器时如何防止未来信息泄露？
在训练图像字幕或语言生成的解码器时，为了避免像 RNN 那样逐词串行计算，通常将整句目标序列 `[<START>, person, wearing, hat]` 一次性并行输入并同时计算所有位置的损失（Teacher Forcing）。但若使用普通双向 Self-Attention，所有位置两两可见——第 0 步 `<START>` 在预测 `"person"` 时就能直接看到输入序列中的 `"person"`，导致训练阶段出现严重的信息泄露，而在测试推理（无未来词可用）时表现急剧恶化。因此必须引入**因果掩码（Causal Mask）**，强制第 $i$ 个位置只能关注 $j \le i$ 的历史与当前位置，严禁访问 $j > i$ 的未来位置。

##### 数学定义与掩码矩阵

$$
\tilde{S}_{i,j} = \frac{q_i \cdot k_j}{\sqrt{d_k}} + M_{i,j}, \qquad M_{i,j} = \begin{cases} 0, & \text{当 } j \le i \text{（历史与当前，允许查看）} \\ -\infty, & \text{当 } j > i \text{（未来位置，严格屏蔽）} \end{cases}, \qquad A = \operatorname{softmax}_{\text{row}}(\tilde{S})
$$

其中 $M \in \{0, -\infty\}^{N \times N}$ 为因果掩码矩阵：主对角线及下三角全为 $0$，**严格上三角全为 $-\infty$**（PyTorch 实现中使用 `masked_fill(mask, float('-inf'))` 或 `-1e9`）。

##### 推导过程：为什么必须在 Softmax 之前填入 $-\infty$？
对第 $i$ 行施加掩码后执行 Softmax，由极限 $\lim_{z \to -\infty} e^z = 0$：
- 当 $j > i$（未来）时：$A_{i,j} = \frac{\exp(S_{i,j} - \infty)}{\sum_{r \le i} \exp(S_{i,r}) + \sum_{r > i} \exp(-\infty)} = \frac{0}{\sum_{r \le i} \exp(S_{i,r}) + 0} = 0$，未来 Value $v_{j>i}$ 乘以 $0$，信息泄露被完全切断，且反向传播至未来位置的梯度也为 $0$。
- 当 $j \le i$（可见历史）时：$A_{i,j} = \frac{\exp(S_{i,j})}{\sum_{r=1}^{i} \exp(S_{i,r})}$，不仅全为正，而且**可见前缀的权重之和依然严格等于 $1$**。
- **两种常见错误做法分析**：
  1. **错误 A：把未来打分置为 `0` 而非 `-inf`**：因为 $e^0 = 1 \neq 0$，未来 Token 依然会分走 $\frac{1}{\sum e^{S_{i,r}}} > 0$ 的注意力权重，信息泄露并未消除。
  2. **错误 B：先做完普通 Softmax，再把上三角乘以 `0`**：这样会导致第 $i$ 行剩余权重的总和小于 $1$（例如第 0 行只剩 $0.2$，破坏特征幅值尺度），不再构成合法的概率凸组合。

##### 手算示例：施加因果掩码后的注意力输出
对 2.5 节的 $S = \begin{bmatrix} 1/\sqrt{2} & 0 \\ 1/\sqrt{2} & 1/\sqrt{2} \end{bmatrix}$ 施加因果掩码（仅屏蔽右上角 $i=1, j=2$）：
1. $\tilde{S} = \begin{bmatrix} 1/\sqrt{2} & -\infty \\ 1/\sqrt{2} & 1/\sqrt{2} \end{bmatrix}$；
2. 逐行 Softmax：第 1 行变为 $\left[\frac{e^{1/\sqrt{2}}}{e^{1/\sqrt{2}} + 0},\; \frac{0}{e^{1/\sqrt{2}}+0}\right] = [1,\; 0]$（第 1 个词只能关注自身）；第 2 行无未来词，仍为 $[0.5,\; 0.5]$；
3. 输出 $Y_{\text{masked}} = \begin{bmatrix} 1 & 0 \\ 0.5 & 0.5 \end{bmatrix} \begin{bmatrix} 2 & 0 \\ 0 & 4 \end{bmatrix} = \begin{bmatrix} 2 & 0 \\ 1 & 2 \end{bmatrix}$（对比无掩码第 1 行 $[1.3395, 1.3210]$，第二列来自未来 $v_2=[0,4]$ 的成分 $1.3210$ 已被完全清零）。

#### 2.7.2 多头注意力（Multi-Head Attention）与 Transformer 编解码器架构

##### 动机与直觉：为什么需要多头注意力？
在单头注意力中，每个 Token 对应的一行 Softmax 权重和为 $1$，一旦某个最相关的位置占据了主导权重，其他语义关系就难以同时体现。但在理解句子或图像时，同一个 Token 往往需要同时关注多种不同的关联：例如描述 `"The dog chasing a frisbee"` 时，`"chasing"` 既需要关注动作发出者 `"dog"`（主语），又需要关注动作对象 `"frisbee"`（宾语），还可能需要关注背景场景。将总维度 $d_{\text{model}}$ 切分为 $h$ 个独立的低维子空间（**$h$ 个注意力头**）并行计算注意力再拼接融合，就能在不增加总参数量与主计算量的前提下，让模型同时捕捉多种不同维度的语义关联。

##### 数学定义与符号说明

设模型总隐藏维度为 $d_{\text{model}}$，并行头数为 $h$（满足整除关系 $d_k = d_v = d_{\text{model}} / h$）：

$$
\operatorname{head}_r = \operatorname{Attention}\!\left(X W_Q^{(r)},\; X W_K^{(r)},\; X W_V^{(r)}\right) \in \mathbb{R}^{N \times d_v}, \qquad r = 1, 2, \dots, h
$$

$$
\operatorname{MultiHead}(X) = \operatorname{Concat}\!\left(\operatorname{head}_1, \operatorname{head}_2, \dots, \operatorname{head}_h\right) W_O \in \mathbb{R}^{N \times d_{\text{model}}}
$$

其中各符号的含义如下：
- $W_Q^{(r)}, W_K^{(r)} \in \mathbb{R}^{d_{\text{model}} \times d_k}$，$W_V^{(r)} \in \mathbb{R}^{d_{\text{model}} \times d_v}$：第 $r$ 个头专属的低维投影矩阵。
- $\operatorname{Concat}(\cdots) \in \mathbb{R}^{N \times (h \cdot d_v)} = \mathbb{R}^{N \times d_{\text{model}}}$：沿最后一维（特征列方向）将 $h$ 个形状为 $(N, d_v)$ 的头横向拼接回 $(N, d_{\text{model}})$。
- $W_O \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$：**多头融合输出矩阵**，用于整合来自 $h$ 个子空间的特征信息。

##### 推导过程：多头参数量与编解码器关键机制
1. **MHA 参数量精确核算（对比单头全维）**：
   - 每个头有 $W_Q^{(r)}, W_K^{(r)}, W_V^{(r)}$ 共 $3$ 个形状为 $d_{\text{model}} \times \frac{d_{\text{model}}}{h}$ 的矩阵，$h$ 个头合计权重数为：

$$
h \times 3 \times \left(d_{\text{model}} \times \frac{d_{\text{model}}}{h}\right) = 3 d_{\text{model}}^2
$$

   - 加上输出融合矩阵 $W_O \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$ 的 $d_{\text{model}}^2$ 个参数，**整个 MHA 层总权重参数量恒等于 $4 d_{\text{model}}^2$**（若计入偏置向量则为 $4 d_{\text{model}}^2 + 4 d_{\text{model}}$），与头数 $h$ 无关。（工程实现中通常不写 `for` 循环，而是构造大矩阵 $W_Q \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$，计算得到 `(B, N, d_model)` 后通过 `.view(B, N, h, d_k).transpose(1, 2)` 变为 `(B, h, N, d_k)` 批量并行矩阵乘。）

2. **Transformer Encoder Block 结构剖析**：
   - **跨 Token 交互特性（核心结论）**：Encoder 块由 `Multi-Head Self-Attention` 与逐位置两层全连接 `MLP / FFN`（通常中间层扩张 $4$ 倍，即 $d_{\text{model}} \to 4d_{\text{model}} \to d_{\text{model}}$）交替组成。**Self-Attention 是整个块里唯一发生不同 Token 之间信息交流的模块**；而 `LayerNorm` 和 `MLP` 均对每个 Token 向量各自独立作用。
   - **为什么 Transformer 采用 LayerNorm 而不是 BatchNorm？**：给定形状 `(B, N, D)` 的激活张量，**BatchNorm** 沿着 `(B, N)` 对同一通道跨样本求均值方差，当 Batch 较小或句子长短不一且含大量 `<PAD>` 填充符时，统计量会明显失真；而 **LayerNorm** 在**单条样本的单个 Token 内部**沿着特征维度 `D` 求均值 $\mu_{b,n} = \frac{1}{D}\sum_{c=1}^D x_{b,n,c}$ 与方差 $\sigma_{b,n}^2$，**独立于 Batch Size 与序列长度**，训练和测试行为完全一致。
   - **Post-LN（原始 Transformer）vs. Pre-LN（现代 ViT / LLM）**：
     - **Post-LN**：$x_{l+1} = \operatorname{LN}\bigl(x_l + F_l(x_l)\bigr)$。主干道每层都被 $\operatorname{LN}$ 的归一化操作截断，深层反向传播梯度在初始化阶段较不稳定，通常需要精细的 Learning Rate Warmup 才能顺利收敛。
     - **Pre-LN**：$x_{l+1} = x_l + F_l\bigl(\operatorname{LN}(x_l)\bigr)$（在标准 ViT 架构中，`LayerNorm` 位于 `Multi-Head Attention` 与 `MLP` 的输入前端，而 `+` 残差旁路全程没有任何归一化层阻隔）。递推展开得 $x_L = x_0 + \sum_{l=0}^{L-1} F_l(\operatorname{LN}(x_l))$，$\frac{\partial x_L}{\partial x_0} = I + \dots$，恒等梯度通路直通输入端，深层训练更加稳定。

3. **Transformer Decoder Block 与 Cross-Attention 的 Q/K/V 来源约定**：
   - 在图像字幕生成或机器翻译中，Decoder 每个块包含**三个**子层：(1) `Masked MHA`（关注已生成的词）；(2) **`Cross-Attention`（交叉注意力，注意其并非自注意力）**；(3) `MLP`。
   - **为什么 Cross-Attention 必须令 $Q$ 来自 Decoder（目标文本状态，长 $M$），而令 $K, V$ 来自 Encoder（源图像记忆特征 $C$，长 $N$）？**
     - **从输出形状看**：注意力公式 $\operatorname{softmax}(QK^\top / \sqrt{d_k})V$ 中，$Q \in \mathbb{R}^{M \times d_k}$，$K \in \mathbb{R}^{N \times d_k}$，$V \in \mathbb{R}^{N \times d_v}$，乘积形状为 $(M \times N)(N \times d_v) = \mathbf{M \times d_v}$。**输出序列长度永远等于 $Q$ 的行数**。Decoder 需要为当前 $M$ 个文本位置更新特征，输出长度必须为 $M$，因此 $Q$ 必须来自 Decoder。
     - **从物理语义看**：Decoder 拿着当前正在生成的文本状态（$Q$）去图像编码特征库（$K$）中检索匹配位置，再将对应的视觉内容（$V$）融合回文本表示中。若将 $Q$ 与 $K, V$ 对调，不仅输出长度变为图像块数 $N$ 导致残差相加维度不匹配，语义方向也会颠倒。

##### 手算示例：$d_{\text{model}}=4, h=2$ 的多头切分与参数核算
设输入 $N=3$ 个词，$d_{\text{model}}=4$，拆成 $h=2$ 个头，则每头维度 $d_k = d_v = 4 / 2 = 2$：
- 输入 $X$ 形状为 `(3, 4)`；头 1 算出 `head_1` 形状 `(3, 2)`，头 2 算出 `head_2` 形状 `(3, 2)`；
- 横向拼接 `Concat(head_1, head_2)` 恢复形状 `(3, 4)`，再乘 $W_O \in \mathbb{R}^{4 \times 4}$ 输出 `(3, 4)`。
- 无偏置权重数核对：$2 \text{ 头} \times 3 \times (4 \times 2) + (4 \times 4) = 48 + 16 = 64 = 4 \times 4^2$，与单头 $d_k=4$ 的 $3\times(4\times 4) + (4\times 4) = 64$ 完全一致。

---

### 2.8 Vision Transformer (ViT)、$O(N^2)$ 复杂度分析、CNN vs. ViT 与自监督 DINO

#### 2.8.1 从像素级瓶颈到 ViT 切块投影架构（Exam 2025 I.4, I.5, II.9, III.3c）

##### 动机与直觉：为什么不能直接将每个像素作为 Token？
Transformer 在 NLP 领域取得成功后，视觉领域最直接的设想（*Idea 1: Use pixels as input tokens*）是将 $R \times R$ 图像展平，把每个像素当作一个 Token 输入 Transformer。然而这一方案在显存与算力上完全不可行：
- 对一张 $R \times R$ 图像，像素 Token 总数为 $N = R^2$，**单头、单层**注意力矩阵 $A \in \mathbb{R}^{N \times N}$ 的元素个数即达 $N^2 = (R^2)^2 = \mathbf{R^4}$（随分辨率呈四次方增长）。
- **显存估算 1（$512 \times 512$ 图像：$h=16$ 头，$L=48$ 层，FP32 每数占 4 字节）**：
  像素数 $N = 512 \times 512 = 262{,}144 = 2^{18}$。单张图前向传播仅保存注意力权重矩阵就需要：

$$
\text{Memory}_{512} = 48 \times 16 \times (262{,}144)^2 \times 4\text{ bytes} = 768 \times 2^{36} \times 4\text{ bytes} = 3072 \times 2^{36}\text{ bytes} = \frac{3072}{2^4}\text{ TiB} = \mathbf{192\text{ TiB}} \;\;(\approx \mathbf{211.11\text{ TB}})
$$

  即便单卡 80GB H100 显存，也远远无法容纳（即便换成标准 $224\times 224$ 图，$N=50{,}176$，单层 12 头注意力矩阵仍需 $12 \times 50176^2 \times 4\text{ B} \approx \mathbf{112.55\text{ GiB}}$）。
- **显存估算 2（缩小至 $32 \times 32$ 图像）**：
  $N = 32^2 = 1024$，$48 \times 16 \times 1024^2 \times 4\text{ bytes} = \mathbf{3.00\text{ GiB}}$（当 Batch Size 为 32 时即需 96GB 显存）。
- **解决方案（Dosovitskiy et al., ICLR 2021, *"An Image is Worth 16x16 Words"*）**：将图像按 $P \times P$（如 $16 \times 16$）网格切分为互不重叠的小图块（**Patches**）。序列长度随之缩小 $P^2 = 256$ 倍，注意力矩阵显存则降低 $P^4 = 16^4 = \mathbf{65{,}536}$ **倍**。

##### 数学定义：ViT 完整前向方程与符号说明

给定输入 RGB 图像 $I \in \mathbb{R}^{H \times W \times C}$，设定图块边长 $P$（要求 $H, W$ 均能被 $P$ 整除）：

$$
N = \frac{H W}{P^2}, \qquad z_0 = \begin{bmatrix} x_{\text{cls}} \\ x_p^{(1)} E \\ x_p^{(2)} E \\ \vdots \\ x_p^{(N)} E \end{bmatrix} + E_{\text{pos}} \in \mathbb{R}^{(N + 1) \times D}
$$

$$
z'_l = \operatorname{MSA}\bigl(\operatorname{LN}(z_{l-1})\bigr) + z_{l-1}, \qquad z_l = \operatorname{MLP}\bigl(\operatorname{LN}(z'_l)\bigr) + z'_l \quad (l = 1, \dots, L), \qquad y = \operatorname{MLP\_Head}\bigl(\operatorname{LN}(z_L^{(0)})\bigr)
$$

其中各符号的含义如下：
- $N = H W / P^2$：切出的非重叠二维图块（Patch）总数。
- $x_p^{(i)} \in \mathbb{R}^{1 \times (P^2 C)}$：第 $i$ 个 $P \times P \times C$ 小图块拉平后的原始像素行向量。
- $E \in \mathbb{R}^{(P^2 C) \times D}$：**共享线性投影矩阵（Patch Embedding）**，把每个展平图块映射为 $D$ 维特征（**核心等价性 Exam I.4**：在二维图像上切互不重叠的 $P\times P$ 块并乘以共享线性层 $E$，在数学和工程实现上**完全等价于一层 `nn.Conv2d(in_channels=C, out_channels=D, kernel_size=P, stride=P)`**。此外，工程上还有 **Hybrid ViT** 混合变体：先用浅层 CNN 抽特征图，再把特征图网格作为 Patch 送入 Transformer）。
- $x_{\text{cls}} \in \mathbb{R}^{1 \times D}$：拼在序列第 $0$ 号位置的可学习 **`[CLS]`（Classification）汇聚令牌**，它不绑定任何局部图块，专门在 $L$ 层全局自注意力中无偏吸收全图所有图块的信息，最后仅取第 $L$ 层第 $0$ 号输出 $z_L^{(0)} \in \mathbb{R}^D$ 送入分类头预测类别（使整网序列总长变为 **$N + 1$**）。
- $E_{\text{pos}} \in \mathbb{R}^{(N + 1) \times D}$：**可学习的 1D 位置编码矩阵**（逐元素相加；ViT 实验发现，1D 可学习编码即可从数据中学出二维行列邻近性，效果与显式 2D 编码相当。当微调分辨率从 $224$ 提高到 $384$ 时，$N$ 变长，需将 $E_{\text{pos}}$ 还原成 $\sqrt{N}\times\sqrt{N}$ 网格做 **2D 双三次插值**后再展平使用）。

##### 推导过程：自注意力复杂度 $O(N^2 d + N d^2)$ 与缩放规律（Exam I.5, II.9, III.3c）
设序列总长为 $N$（含 `[CLS]` 时用 $N+1$ 代入），模型隐藏维度为 $d$（$h$ 个头，每头 $d_h = d / h$）。逐项清点单层 Multi-Head Self-Attention 的浮点乘加运算量（FLOPs）与中间激活显存：
1. **$Q, K, V$ 与输出 $W_O$ 四次线性投影**：每次是矩阵 $(N \times d)$ 乘以 $(d \times d)$，共 $4 N d^2$ 次乘加 $\implies$ **时间复杂度 $O(N d^2)$**，存储 $Q,K,V$ 占显存 $O(N d)$。
2. **$h$ 个头并行计算缩放点积 $S^{(r)} = Q^{(r)} (K^{(r)})^\top / \sqrt{d_h}$**：每个头是 $(N \times d_h)$ 乘以 $(d_h \times N)$，需 $N^2 d_h$ 次乘加；$h$ 个头加起来恰好是 $h \cdot N^2 (d / h) = N^2 d$ 次乘加 $\implies$ **时间复杂度 $O(N^2 d)$**。同时必须把 $h$ 个 $N \times N$ 矩阵存下来供反向传播使用 $\implies$ **空间复杂度 $O(h N^2)$**。
3. **逐行 Softmax**：对 $h \times N \times N$ 个元素求指数并归一，时间复杂度仅为 **$O(h N^2)$**（**考点辨析 Exam II.9 D**：因为通常每头维度 $d_h = 64 \gg 1$，矩阵乘法 $O(N^2 d)$ 的计算量远大于 Softmax 的 $O(h N^2)$，瓶颈在矩阵乘和显存带宽，而非 Softmax 本身）。
4. **$h$ 个头并行加权聚合 $A^{(r)} V^{(r)}$**：每个头是 $(N \times N)$ 乘以 $(N \times d_h)$，$h$ 个头合计又是 $h \cdot N^2 d_h = N^2 d$ 次乘加 $\implies$ **时间复杂度 $O(N^2 d)$**。
5. **汇总单层总复杂度与两条缩放规律**：

$$
\text{Time Complexity} = O(N^2 d + N d^2), \qquad \text{Memory Complexity} = O(h N^2 + N d)
$$

   - **规律 A（固定 $d$，序列长度翻倍 $N \to 2N$，Exam II.9）**：二次项 $(2N)^2 d = \mathbf{4} N^2 d$，注意力打分矩阵大小与注意力核心计算量均变为原来的 **$4$ 倍**（而非 $2$ 倍）。
   - **规律 B（固定图块尺寸 $P$，图像长宽分辨率各翻倍 $(H, W) \to (2H, 2W)$）**：图块数 $N' = \frac{(2H)(2W)}{P^2} = \mathbf{4} N$，再代入二次方复杂度 $(4N)^2 = \mathbf{16} N^2$——**图像边长放大 2 倍，ViT 自注意力计算量与注意力矩阵显存增至原来的 16 倍。**

##### 手算示例：ViT-Base/16 逐层张量形状与显存追踪
取标准的 **ViT-Base/16** 配置：单张输入图 $(B=1, C=3, H=224, W=224)$，图块 $P=16$，隐藏维 $D=768$，头数 $h=12$（每头 $d_k = 768/12 = 64$），层数 $L=12$，MLP 膨胀比 $4$（中间维 $3072$），1000 类分类：
1. **Patchify 与投影**：切块数 $N = (224/16) \times (224/16) = 14 \times 14 = 196$；每块展平维数 $P^2 C = 16 \times 16 \times 3 = 768$。经 `Conv2d(3, 768, kernel_size=16, stride=16)` 得 `(1, 768, 14, 14)`，展平转置为 `(1, 196, 768)`（投影层含偏置参数量：$768 \times 768 + 768 = \mathbf{590{,}592}$）。
2. **拼 `[CLS]` 与加位置编码**：首部拼 `x_cls` `(1, 1, 768)` 得 `(1, 197, 768)`，加上 `E_pos` `(1, 197, 768)`（参数量 $197 \times 768 = \mathbf{151{,}296}$，嵌入阶段总参数 $590{,}592 + 768 + 151{,}296 = \mathbf{742{,}656}$）。
3. **单层 Encoder 内部形状流转**：
   - `Q, K, V` 多头切分后均为 `(1, 12, 197, 64)`；
   - `QK^T / 8` 与 `A` 均为 **`(1, 12, 197, 197)`**（单层元素数 $12 \times 197^2 = 465{,}708$；全部 12 层 FP32 注意力矩阵仅占 $12 \times 465{,}708 \times 4 / 1024^2 \approx \mathbf{21.32\text{ MB}}$，对比像素级的 $112.55\text{ GiB}$ 缩小了五千多倍）；
   - `AV` 为 `(1, 12, 197, 64)` $\to$ `Concat` + `W_O` 还原 `(1, 197, 768)` $\to$ `MLP` `(1, 197, 768) -> (1, 197, 3072) -> (1, 197, 768)`。
4. **分类读出**：取第 12 层第 0 号切片 `z_12[:, 0, :]` 形状 `(1, 768)` $\to$ 线性头输出 `(1, 1000)`。

---

#### 2.8.2 CNN vs. ViT 四维深度对比（Exam 2025 IV.2 答题要点）

下面的直观示例与四维分析直接对应期末简答题的核心设问：在什么条件下 ViT 表现优于 CNN，又在什么条件下 CNN 更具优势？
- **“满冰箱 vs. 空冰箱”的语义表征直觉**：试想两张图像——$x_1$（塞满彩椒、胡萝卜、香肠、牛奶的满冰箱）与 $x_2$（只放了一颗红苹果的空冰箱）。在传统 CNN 中，局部卷积核扫过冰箱白色边框与玻璃隔板再做全局池化，两张图在高维特征空间中较为接近，都被笼统归为 `"fridge"`；而在 ViT 中，每个局部图块类似句子里的词元（`彩椒块` + `香肠块` + `牛奶块` vs. `空抽屉块` + `孤立苹果块`），从第 1 层起全局自注意力即可直接建模全图所有图块的共存关系，在特征空间中将 `"full fridge"` 与 `"empty fridge"` 清晰区分开来。

| 对比维度 | 卷积神经网络 (CNN，如 ResNet / BiT) | 视觉 Transformer (ViT) |
| :--- | :--- | :--- |
| **1. 归纳偏置 (Inductive Bias)** | **强二维图像先验**：内置二维局部邻域感受野（Locality）、滑动窗口权重共享与**平移等变性（Translation Equivariance）**、金字塔多尺度层级结构。 | **弱空间先验**：除最初切块外，自注意力层对空间位置无先验假设（置换等变），第 1 层即拥有**全图全局感受野**，二维拓扑关系需从海量数据中学习。 |
| **2. 数据需求与 Scaling Law** | **中小数据优势明显**：在中等数据集（ImageNet-1K, 130 万张）从头训练时，强先验帮模型快速收敛防过拟合，精度显著高于 ViT；但在数亿级数据上受限于局部先验，性能增长趋缓。 | **大规模数据下扩展性极佳**：小数据从头训练极易过拟合；在 ImageNet-21K (14M) 追平 CNN；在 **JFT-300M（3 亿张）** 上全面超越大型 ResNet (BiT)，且预训练算力效率更高（ViT-H/14 仅需 **2.5k TPU days** vs BiT **9.9k TPU-v3 days**）。 |
| **3. 随分辨率 $H\times W$ 计算扩展性** | 卷积计算量与像素总数呈**严格线性关系 $O(HW)$**，高分辨率密集预测友好。 | 自注意力对 Patch 数 $N = HW/P^2$ 呈**二次方增长 $O(N^2 d)$**（边长翻倍，注意力开销增至 16 倍）。 |
| **4. 典型工程选型场景** | 标注样本稀缺（如几千张医疗/工业缺陷图）且无外部预训练、移动端/嵌入式低延迟低显存部署、强局部几何边缘纹理任务。 | 拥有海量预训练数据（或直接微调开源预训练 ViT/CLIP/DINO 权重）、需全局场景关系理解，以及**图文音多模态大模型统一架构**（图像块与文本词可直接拼成一条序列交互）。 |

---

#### 2.8.3 自监督视觉 Transformer：DINO（Self-Distillation with No Labels）

##### 动机与直觉：无标签自蒸馏为何容易发生表征坍塌？
ViT 虽然在超大规模数据上表现优异，但像 JFT-300M 这样的标注数据集获取成本极高。如果直接利用海量无标注图像进行自监督训练，一个直观思路是让“学生网络”观察图像的局部裁剪（例如只截出山羊的一只角），去匹配“老师网络”观察整张图像全局视角所输出的特征。然而，若同时对老师和学生执行端到端梯度下降，很快就会出现**表征坍塌（Representation Collapse）**：两个网络只需对任意输入图像都输出同一个常数向量 $[1, 0, 0, \dots, 0]$，损失即可迅速降为 $0$，模型却未学到任何有效语义。**DINO（Caron et al., ICCV 2021）** 通过“**动量教师 + 中心化与锐化**”的组合机制有效封堵了各类平凡解。

##### 数学定义：多视角裁剪、中心化与温度锐化

老师网络 $g_{\theta_t}$ 与学生网络 $g_{\theta_s}$ 架构完全相同（均从随机初始化训练，无任何人工标签），但输入视角与更新方式截然不同：
- **多视角裁剪（Multi-crop）**：老师只看包含完整物体的**全局大图（Global Views $x^g$）**；学生同时看**局部小图（Local Views $x^l$，如不到原图 $50\%$ 面积的局部特写）**与全局图，迫使学生学会**局部到全局（Local-to-Global）的语义推理**。
- **带中心化（Centering）与温度锐化（Sharpening）的概率输出与交叉熵损失**：

$$
p_s^{(k)}(x) = \frac{\exp\bigl(g_{\theta_s}^{(k)}(x) / \tau_s\bigr)}{\sum_{r=1}^{K} \exp\bigl(g_{\theta_s}^{(r)}(x) / \tau_s\bigr)}, \qquad p_t^{(k)}(x) = \frac{\exp\bigl((g_{\theta_t}^{(k)}(x) - c^{(k)}) / \tau_t\bigr)}{\sum_{r=1}^{K} \exp\bigl((g_{\theta_t}^{(r)}(x) - c^{(r)}) / \tau_t\bigr)}
$$

$$
L_{\text{DINO}} = -\sum_{k=1}^{K} p_t^{(k)}(x^g) \ln p_s^{(k)}(x^l), \qquad \theta_t \leftarrow \lambda \theta_t + (1 - \lambda) \theta_s, \qquad c \leftarrow m c + (1 - m) \frac{1}{B}\sum_{b=1}^{B} g_{\theta_t}(x_b^g)
$$

其中各符号的含义如下：
- $\theta_s, \theta_t$：学生与老师的参数；**老师支路阻断梯度回传（Stop-gradient）**，仅靠学生参数的**指数移动平均（EMA，动量系数 $\lambda \in [0.996, 1)$）** 平滑更新，相当于历史模型集成在稳定指导学生。
- $\tau_s > \tau_t > 0$：Softmax 温度系数（如 $\tau_s = 0.1$，老师温度更低 $\tau_t = 0.04$），除以较小的正数 $\tau_t$ 会使老师输出的概率分布高度**锐化（Sharpening）**。
- $c \in \mathbb{R}^K$：老师历史输出均值的滑动**中心向量（Center）**，老师在进 Softmax 前先减去 $c$（**Centering**）。

##### 推导过程：Centering 与 Sharpening 如何协同防止坍塌？
无标签自蒸馏存在**两种典型的表征坍塌模式**：
1. **模式一：均匀坍塌（Uniform Collapse）**——老师对所有图像都输出均匀分布 $p_t = [1/K, 1/K, \dots, 1/K]$（熵最大）。**应对机制：低温锐化（$\tau_t \ll 1$）**。只要不同维度之间存在微弱差异 $\Delta z = 0.2$，除以 $\tau_t = 0.04$ 就会将差距放大 $25$ 倍（$0.2 / 0.04 = 5 \implies e^5 \approx 148.4$），促使老师对每张图给出高置信度的尖锐分布。
2. **模式二：单维独大坍塌（Dominating Dimension Collapse）**——在低温约束下，网络可能将某一固定维（如第 $0$ 维）的偏置推至 $+100$，使所有图像经低温锐化后统统输出同一个 One-hot 向量 $p_t = [1, 0, \dots, 0]$（熵为 $0$）。**应对机制：中心化（减去滑动均值 $c$）**。若老师试图对每张图都在第 $0$ 维输出常数偏置 $+100$，滑动中心 $c^{(0)}$ 也会迅速升至 $+100$；做减法 $g_{\theta_t}(x) - c$ 后，**所有样本共有的常数偏置被准确抵消**，只有某张图真正区别于数据集平均水平的独特响应才能保留下来。
- **显著的涌现特性（Emergent Property）**：使用 $8\times 8$ Patch 经过纯无监督 DINO 训练得到的 ViT，将其最后一层 `[CLS]` Token 对所有图块的自注意力权重可视化后，**模型在从未见过任何分割掩码或类别标签的前提下，能够自动将前景物体（如小鸟、牙刷、帆船、自行车、小狗）的轮廓清晰分离出来**，边界清晰度往往优于有监督训练的 ViT 与 CNN。

##### 手算示例：2 维输出下的 Centering 与 Sharpening 演示
设输出维度 $K=2$，老师网络出现向第 0 维坍塌的苗头：对图片 1（山羊）输出 $z_1 = [10.2, 0.0]$，对图片 2（帆船）输出 $z_2 = [9.8, 0.0]$，老师温度 $\tau_t = 0.1$：
- **若无 Centering**：图片 1 算 $\operatorname{softmax}([102, 0]) = [1.0000, 0.0000]$；图片 2 算 $\operatorname{softmax}([98, 0]) = [1.0000, 0.0000]$——**两张完全不同的图都坍缩成了第 0 类 $[1, 0]$，区分度归零。**
- **开启 Centering**：两张图的均值中心为 $c = \frac{1}{2}([10.2, 0] + [9.8, 0]) = [10.0, 0.0]$。减去中心后再除以 $\tau_t = 0.1$：
  - 图片 1（山羊）：$(z_1 - c)/\tau_t = [0.2, 0.0] / 0.1 = [2.0, 0.0] \implies p_t(x_1) = \left[\frac{e^2}{e^2+1}, \frac{1}{e^2+1}\right] \approx \mathbf{[0.8808,\; 0.1192]}$（归入特征簇 0）；
  - 图片 2（帆船）：$(z_2 - c)/\tau_t = [-0.2, 0.0] / 0.1 = [-2.0, 0.0] \implies p_t(x_2) = \left[\frac{e^{-2}}{e^{-2}+1}, \frac{1}{e^{-2}+1}\right] \approx \mathbf{[0.1192,\; 0.8808]}$（归入特征簇 1）。可见仅通过减均值与低温锐化，即可恢复样本间的有效区分度。

---

## 三、 核心算法：标准实现、工程代码与复杂度推导

### 3.1 从 Vanilla RNN、通用注意力到微型 ViT 的完整 PyTorch 工程实现（对齐 Lab 8）

下面的代码严格对齐 **Lab 8 三大核心任务**与本章 ViT 切块投影机制，所有张量维度变化均附带逐行注释，可直接拷贝运行自测：

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# 1. Vanilla / Elman RNN 单步单元（对应 Lab 8 Task 1）
class VanillaRNNCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.W_xh = nn.Linear(input_size, hidden_size, bias=False)
        self.W_hh = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x_t: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        # x_t: (B, d_x), h_prev: (B, d_h) -> h_t: (B, d_h)
        return torch.tanh(self.W_hh(h_prev) + self.W_xh(x_t))


# 2. 缩放点积注意力（支持多头广播与因果掩码，对应 Lab 8 Task 2 & Exam III.3）
def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor = None,
):
    """
    q: (..., M, d_k)  -- M 个查询向量
    k: (..., N, d_k)  -- N 个键向量
    v: (..., N, d_v)  -- N 个值向量
    mask: 可选布尔张量 (..., M, N)，True 表示需要被屏蔽（填 -inf）的位置（如 j > i）
    """
    d_k = q.size(-1)
    # Step 1: 矩阵乘转置后最后两维并缩放 -> scores: (..., M, N)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

    # Step 2: 必须在 Softmax 之前将屏蔽位设为 -inf（切忌填 0！）
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))

    # Step 3: 沿最后一维（即每个 Query 遍历所有 Key 的行方向）做 Softmax
    attn_weights = F.softmax(scores, dim=-1)

    # Step 4: 加权汇总 Value -> output: (..., M, d_v)
    output = torch.matmul(attn_weights, v)
    return output, attn_weights


# 3. 对数空间数值稳定的正弦余弦位置编码（对应 Lab 8 Task 3）
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)  # (max_len, 1)
        # 利用 exp(-2k / d_model * ln(10000)) 精确计算 omega_k，避免大数幂运算溢出
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数维 sin
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数维 cos
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model) 不参与梯度更新

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, seq_len, d_model) -> 逐元素相加注入位置信息
        return x + self.pe[:, : x.size(1), :]


# 4. ViT Patch Embedding + [CLS] + Pre-LN Multi-Head Attention 核心骨架（对应 Exam I.4）
class ViTPatchEmbedding(nn.Module):
    def __init__(self, img_size: int = 224, patch_size: int = 16, in_chans: int = 3, embed_dim: int = 768):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        # 核心等价性：步长为 P、核大小为 P 的卷积 === 非重叠切块展平 + 共享线性层 E
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        B = img.size(0)
        # (B, C, H, W) -> (B, D, H/P, W/P) -> (B, D, N) -> (B, N, D)
        x = self.proj(img).flatten(2).transpose(1, 2)
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, D)
        x = torch.cat([cls_tokens, x], dim=1)          # (B, N + 1, D)
        return x + self.pos_embed                      # (B, N + 1, D)
```

### 3.2 本章核心算子复杂度与显存对比总表（Exam 2025 I.5, II.9, III.3c）

设序列长度为 $N$，模型总维度为 $d$，注意力头数为 $h$（每头维度 $d_h = d / h$）：

| 模块 / 计算步骤 | 核心张量运算形状 | 时间复杂度 (FLOPs) | 激活显存复杂度 | 核心瓶颈与考场结论 |
| :--- | :--- | :--- | :--- | :--- |
| **Vanilla RNN（整句 $N$ 步）** | $N$ 次串行 $(d, d) \times (d, 1)$ | $O(N d^2)$ | $O(N d)$ | **串行步数 $O(N)$ 无法并行**；长距离路径长 $O(N)$ 易梯度消失 |
| **MHA 线性投影 ($Q,K,V,W_O$)** | $4$ 个 $(N, d) \times (d, d)$ | $O(N d^2)$ | $O(N d)$ | 短序列且隐藏维极大（$d \gg N$）时占主导；可跨位置完全并行 |
| **缩放点积打分 ($QK^\top / \sqrt{d_h}$)** | $h$ 个 $(N, d_h) \times (d_h, N)$ | $O(N^2 d)$ | **$O(h N^2)$** | **长序列与高分辨率图像绝对瓶颈**；$N \to 2N$ 时开销涨为 **4 倍** |
| **逐行 Softmax** | $(h, N, N)$ 指数与行归一 | $O(h N^2)$ | $O(h N^2)$ | FLOPs 远小于矩阵乘 $O(N^2 d)$（因 $d_h \gg 1$），但读写 $N^2$ 带宽大 |
| **上下文加权聚合 ($A V$)** | $h$ 个 $(N, N) \times (N, d_h)$ | $O(N^2 d)$ | $O(N d)$ | 与 $QK^\top$ 同为 $O(N^2 d)$；任意两位置交互路径长度恒为 **$O(1)$** |
| **ViT Patchify ($R \times R$, 块 $P$)** | $N = (R / P)^2$ 个图块 | 注意力 $O(R^4 d / P^4)$ | $O(h R^4 / P^4)$ | 相比像素级注意力（$P=1$），将注意力显存与计算量降低 **$P^4$ 倍** |

> **延伸思考：FlashAttention 如何将 $O(N^2)$ 显存降回 $O(N)$？**  
> 标准 PyTorch 实现必须把巨大的 $N \times N$ 矩阵 $S$ 和 $A$ 写回慢速 GPU 主显存（HBM），引发 $O(N^2)$ 显存占用与 IO 瓶颈。**FlashAttention**（Dao et al., NeurIPS 2022）利用 GPU 高速片上缓存（SRAM）做**分块计算（Tiling）+ 在线重缩放 Softmax（Online Softmax）**：边读取小块 $K_j, V_j$ 边动态更新局部最大值 $m_i$ 与指数累加和 $\ell_i$，全程**从不在主显存中实例化完整的 $N \times N$ 注意力矩阵**，在结果完全精确相等的前提下将显存复杂度降至 **$O(N)$**，速度还提升 2–4 倍（注意：总乘加计算次数 FLOPs 依然是 $O(N^2 d)$）。

---

## 四、 高频考点、深度辨析与考场陷阱（Pitfalls）

### 4.1 常见符号/公式书写陷阱与三处易混淆概念严格澄清

1. **【概念陷阱 1】误把无位置编码的 Self-Attention 称为 “Permutation invariant（置换不变）”**：
   - **辨析**：如果只有 **1 个外部固定 Query $h$** 对特征集合做通用汇聚，输出单个向量 $c = \sum_i \alpha_i x_i$，那确实满足**置换不变性（$f(PX) = f(X)$）**。但在标准 Self-Attention 中，输入是 $[x_0, x_1, x_2]$，重排为 $[x_2, x_1, x_0]$ 后，输出也会同步重排为 $[y_2, y_1, y_0]$！输出跟着输入一起换位置，在数学上严格叫做 **Permutation Equivariant（置换等变性，$f(PX) = P f(X)$）**。2025 期末真题单选题 `I.9` 的唯一标准答案正是 **Permutation equivariant**，考场上切勿被“不变”与“等变”的混用误导！
2. **【公式书写陷阱 2】位置编码的“Concatenate vs. Add”以及频率下标起始值（0-indexed vs. 1-indexed）**：
   - **辨析**：部分教学引入中会把位置编码 $p_j$ 直观描述为“拼接（Concatenate）到输入向量 $x_j$ 上”，但在标准 Transformer Encoder、ViT 以及 Lab 8 代码实现中，全部采用的是**逐元素相加 `x + pe`（Element-wise Addition）**！二者其实在数学上相通：若将拼接向量 $[x; p] \in \mathbb{R}^{2d}$ 乘以分块投影矩阵 $[W_x, W_p]$，展开就是 $W_x x + W_p p$，与先各自映射再相加完全等价，但直接相加省去了一半投影参数与通道开销。此外，部分公式在文字中写 $\omega_1 \dots \omega_{d/2}$ 而幂次公式写 $\omega_k = 1 / 10000^{2k/d}$，这是极易写错的下标陷阱：写代码时请严格按 **0-indexed $k \in \{0, 1, \dots, d/2 - 1\}$** 实现，保证第 0 对频率严格为 $\omega_0 = 1$。
3. **【术语混淆陷阱 3】将 CNN 归纳偏置笼统简写为 “Translational invariance（平移不变性）”**：
   - **辨析**：纯卷积层本身满足的是**平移等变性（Translation Equivariance）**——小狗往右挪 10 个像素，卷积特征图上的高响应区也忠实往右挪对应的格数；只有当卷积层末端接上**全局平均池化（Global Average Pooling）或大步幅池化**把空间维度抹平后，分类输出才表现出近似的**平移不变性（Translation Invariance）**。简答题把这两个词区分清楚会非常受阅卷老师青睐！

### 4.2 高频易错点汇总

- **易错点 1（序列翻倍 vs. 图像长宽翻倍）**：看清题干问的是“**Token 序列长度 $N$ 变为 $2N$**”（此时 $QK^\top$ 开销变 **$4$ 倍**），还是“**图像分辨率由 $H\times W$ 变为 $2H\times 2W$ 且 Patch 大小 $P$ 不变**”（此时 Token 数 $N$ 先变 $4$ 倍，再平方导致 $QK^\top$ 开销增至 **$16$ 倍**）。
- **易错点 2（除以 $\sqrt{d_k}$ 还是除以 $\sqrt{d_{\text{model}}}$？）**：在多头注意力（MHA）中，假设 $d_{\text{model}} = 768, h = 12$，每个头内部点积的向量长度是 **$d_k = d_{\text{model}} / h = 64$**，所以缩放分母是 **$\sqrt{d_k} = \sqrt{64} = 8$**，而不是 $\sqrt{768}$。同时除以 $\sqrt{d_k}$ **不减少任何模型参数量**（常见误区是误以为缩放是为了减少参数量）。
- **易错点 3（Softmax 归一化方向搞反）**：手算 $A = \operatorname{softmax}(S)$ 时，永远是**逐行归一化**（每一行的元素之和等于 $1$），不要按列归一化；算完应快速检查每行和是否为 $1$。
- **易错点 4（Causal Mask 的位置与填值）**：必须在算完 $QK^\top / \sqrt{d_k}$ **之后**、`softmax` **之前**，把上三角（$j > i$）填为 **`-inf`**。选“填 `0`”、“把未来 Key 置 `0`”或“在 `softmax` 之后乘 `0`”的选项均属于典型错误。
- **易错点 5（ViT 分辨率变化时可学习位置编码能否直接使用？）**：不能。ViT-Base/16 在 $224\times 224$ 下 `pos_embed` 形状固定为 `(1, 197, 768)`；若测试时输入 $384\times 384$ 图像，Patch 数变成 $24\times 24 = 576$（总长 $577 \neq 197$），相加时维度不匹配，必须先剥离 `[CLS]` 位置向量，把剩余 $196$ 个向量 reshape 成 $14\times 14$ 网格插值到 $24\times 24$ 后再拼回。
- **易错点 6（DINO 师生视角与更新方式）**：**Teacher 只看全局视图（Global Views）**以提供稳定完整的全局语义目标；**Student 看局部裁剪视图（Local Views）+ 全局视图**，且 Teacher 参数**没有梯度反传**，仅通过 EMA $\theta_t \leftarrow \lambda \theta_t + (1-\lambda)\theta_s$ 更新。

---

## 五、 经典例题完整推演（Step-by-Step Trace）

### 例题 1：2025 期末真题 III.3 缩放点积注意力精确符号手算

**【题目】** 设输入序列长度 $N = 2$，特征维度 $d_k = d_v = d = 2$，给定投影后的矩阵：

$$
Q = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}, \qquad K = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}, \qquad V = \begin{bmatrix} 2 & 0 \\ 0 & 4 \end{bmatrix}
$$

1. 求标准缩放点积注意力输出 $Y = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d}}\right) V$（保留含 $e, \sqrt{2}$ 的精确符号解，并给出四位小数近似值）；
2. **【真题延伸】** 若这是自回归 Decoder 中的 **Causal Masked Self-Attention**，重算输出矩阵 $Y_{\text{masked}}$。

**【详细解答】**

**第 (1) 问：无掩码标准注意力**
- **Step 1：转置 $K$ 并计算点积矩阵 $Q K^\top$**  
  由于 $K = I_2$ 是对称单位阵，$K^\top = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$。逐元素内积得：

$$
Q K^\top = \begin{bmatrix} 1\times 1 + 0\times 0 & 1\times 0 + 0\times 1 \\ 1\times 1 + 1\times 0 & 1\times 0 + 1\times 1 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}
$$

- **Step 2：除以 $\sqrt{d} = \sqrt{2}$ 得缩放打分矩阵 $S$**

$$
S = \frac{Q K^\top}{\sqrt{2}} = \begin{bmatrix} \frac{1}{\sqrt{2}} & 0 \\[4pt] \frac{1}{\sqrt{2}} & \frac{1}{\sqrt{2}} \end{bmatrix}
$$

- **Step 3：按行（Row-wise）独立计算 Softmax 得注意力权重矩阵 $A$**  
  - **第 1 行** $\left[\frac{1}{\sqrt{2}},\; 0\right]$：分母为 $e^{1/\sqrt{2}} + e^0 = e^{1/\sqrt{2}} + 1$，故：

$$
A_{1,1} = \frac{e^{1/\sqrt{2}}}{e^{1/\sqrt{2}} + 1} \approx 0.6698, \qquad A_{1,2} = \frac{1}{e^{1/\sqrt{2}} + 1} \approx 0.3302 \quad (\text{校验行和：} 0.6698 + 0.3302 = 1)
$$

  - **第 2 行** $\left[\frac{1}{\sqrt{2}},\; \frac{1}{\sqrt{2}}\right]$：两元素完全相等，分子分母直接约分消去指数项：

$$
A_{2,1} = \frac{e^{1/\sqrt{2}}}{e^{1/\sqrt{2}} + e^{1/\sqrt{2}}} = \frac{1}{2} = 0.5000, \qquad A_{2,2} = \frac{1}{2} = 0.5000 \quad (\text{校验行和：} 0.5 + 0.5 = 1)
$$

- **Step 4：右乘内容矩阵 $V$ 得最终输出 $Y = A V$**

$$
Y = \begin{bmatrix} \dfrac{e^{1/\sqrt{2}}}{e^{1/\sqrt{2}} + 1} & \dfrac{1}{e^{1/\sqrt{2}} + 1} \\[10pt] \dfrac{1}{2} & \dfrac{1}{2} \end{bmatrix} \begin{bmatrix} 2 & 0 \\ 0 & 4 \end{bmatrix} = \begin{bmatrix} \dfrac{2 e^{1/\sqrt{2}}}{e^{1/\sqrt{2}} + 1} & \dfrac{4}{e^{1/\sqrt{2}} + 1} \\[10pt] 1 & 2 \end{bmatrix} \approx \begin{bmatrix} 1.3395 & 1.3210 \\ 1.0000 & 2.0000 \end{bmatrix}
$$

（注：$A_{1,1} \approx 0.6698$ 与配套实验 **Lab 8 Test 2** 单元测试断言值完全一致。）

**第 (2) 问：加入因果掩码（屏蔽 $j > i$，即屏蔽第 1 行第 2 列 $S_{1,2}$）**
- 掩码打分矩阵 $\tilde{S} = \begin{bmatrix} 1/\sqrt{2} & -\infty \\ 1/\sqrt{2} & 1/\sqrt{2} \end{bmatrix}$；因 $e^{-\infty} = 0$，第 1 行权重变为 $[1, 0]$，第 2 行仍为 $[1/2, 1/2]$；
- 故 $Y_{\text{masked}} = \begin{bmatrix} 1 & 0 \\ 1/2 & 1/2 \end{bmatrix} \begin{bmatrix} 2 & 0 \\ 0 & 4 \end{bmatrix} = \begin{bmatrix} 2 & 0 \\ 1 & 2 \end{bmatrix}$。

---

### 例题 2：$3 \times 3$ 多维因果掩码注意力进阶综合手算

**【题目】** 给定序列长 $N = 3$，$d_k = 4, d_v = 2$，矩阵如下：

$$
Q = \begin{bmatrix} 2 & 0 & 2 & 0 \\ 0 & 2 & 0 & 2 \\ 1 & 1 & 1 & 1 \end{bmatrix}, \qquad K = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 1 & 1 & 0 & 0 \end{bmatrix}, \qquad V = \begin{bmatrix} 2 & 0 \\ 0 & 4 \\ 2 & 2 \end{bmatrix}
$$

求施加因果掩码（$j > i$ 置 $-\infty$）后的注意力权重矩阵 $A$ 与输出矩阵 $Y$。

**【详细解答】**
1. **计算缩放因子与缩放打分 $S = QK^\top / \sqrt{d_k}$**：注意这里 $d_k = 4$（不是序列长 $3$，也不是 $d_v=2$！），故分母为 $\sqrt{4} = 2$。先算 $QK^\top$ 再除以 $2$：

$$
Q K^\top = \begin{bmatrix} 4 & 0 & 2 \\ 0 & 4 & 2 \\ 2 & 2 & 2 \end{bmatrix} \implies S = \frac{Q K^\top}{2} = \begin{bmatrix} 2 & 0 & 1 \\ 0 & 2 & 1 \\ 1 & 1 & 1 \end{bmatrix}
$$

2. **将严格上三角置为 $-\infty$ 得 $\tilde{S}$**：

$$
\tilde{S} = \begin{bmatrix} 2 & -\infty & -\infty \\ 0 & 2 & -\infty \\ 1 & 1 & 1 \end{bmatrix}
$$

3. **逐行做 Softmax 得 $A$**：
   - 第 1 行：$[e^2 / e^2,\; 0,\; 0] = [1,\; 0,\; 0]$；
   - 第 2 行：$[e^0 / (1+e^2),\; e^2 / (1+e^2),\; 0] = \left[\frac{1}{1+e^2},\; \frac{e^2}{1+e^2},\; 0\right] \approx [0.1192,\; 0.8808,\; 0]$；
   - 第 3 行：三个 $1$ 全相等，直接得 $[1/3,\; 1/3,\; 1/3]$。
4. **计算 $Y = A V$**：

$$
Y = \begin{bmatrix} 1 & 0 & 0 \\[4pt] \dfrac{1}{1+e^2} & \dfrac{e^2}{1+e^2} & 0 \\[8pt] \dfrac{1}{3} & \dfrac{1}{3} & \dfrac{1}{3} \end{bmatrix} \begin{bmatrix} 2 & 0 \\ 0 & 4 \\ 2 & 2 \end{bmatrix} = \begin{bmatrix} 2 & 0 \\[4pt] \dfrac{2}{1+e^2} & \dfrac{4 e^2}{1+e^2} \\[8pt] \dfrac{4}{3} & 2 \end{bmatrix} \approx \begin{bmatrix} 2.0000 & 0.0000 \\ 0.2384 & 3.5232 \\ 1.3333 & 2.0000 \end{bmatrix}
$$

---

### 例题 3：ViT 参数量、显存账本与分辨率翻倍冲击推演

**【题目】** 针对 **ViT-Base/16**（输入 $224\times 224\times 3$，$P=16, D=768, h=12, L=12$，MLP 隐藏维 $3072$）：
1. 计算单层 Transformer Encoder Block（含 2 个带仿射参数的 LayerNorm、含偏置的 MHA、含偏置的双层 MLP）精确总参数量；
2. 若微调时将输入图像升级为高清尺寸 $448 \times 448 \times 3$（保持 $P=16$），问：(a) Patch 序列长度变为多少？(b) 线性投影矩阵 $E$ 的参数量变不变？可学习位置编码 $E_{\text{pos}}$ 呢？(c) 单层 $QK^\top$ 的计算量大约放大为原来的几倍？

**【详细解答】**
1. **单层 Encoder Block 参数精准盘点**：
   - 两个 `LayerNorm(768)`：每个含缩放 $\gamma \in \mathbb{R}^{768}$ 和偏移 $\beta \in \mathbb{R}^{768}$，合计 $2 \times (768 + 768) = \mathbf{3{,}072}$；
   - `MHA`（$4 D^2 + 4 D$）：$4 \times 768^2 + 4 \times 768 = 2{,}359{,}296 + 3{,}072 = \mathbf{2{,}362{,}368}$；
   - 双层 `MLP`（$768 \to 3072 \to 768$）：第 1 层 $768 \times 3072 + 3072 = 2{,}362{,}368$，第 2 层 $3072 \times 768 + 768 = 2{,}360{,}064$，合计 $\mathbf{4{,}722{,}432}$（约为 MHA 参数量的 **2 倍**！）；
   - **单块总计**：$3{,}072 + 2{,}362{,}368 + 4{,}722{,}432 = \mathbf{7{,}087{,}872}$ 个参数（12 层主干合计约 $85.05\text{M}$，加上嵌入层与分类头即经典的 **86M 参数 ViT-Base**！）。
2. **分辨率翻倍至 $448 \times 448$ 的连锁反应**：
   - **(a) 新序列长度**：$N_{\text{new}} = (448 / 16)^2 = 28 \times 28 = \mathbf{784}$ 个图块（原 $196$ 的 **4 倍**），拼上 `[CLS]` 后总长 $L_{\text{seq}} = \mathbf{785}$。
   - **(b) 参数变化**：线性投影矩阵 $E \in \mathbb{R}^{(16^2\times 3) \times 768}$ 只取决于单块尺寸 $P$ 和通道数，**参数量完全不变（仍为 $590{,}592$）**！而可学习位置编码 $E_{\text{pos}}$ 形状需经 2D 插值扩展为 $785 \times 768 = \mathbf{602{,}880}$（从 $151{,}296$ 增长约 4 倍）。
   - **(c) 注意力计算量增长倍数**：由于 $N$ 放大为约 $4$ 倍（$785 / 197 \approx 3.9848$），$QK^\top$ 的计算量与注意力矩阵大小放大为 $(785 / 197)^2 \approx \mathbf{15.88 \approx 16}$ **倍**。

---

## 六、 考前自检清单

完成本章复习后，请合上笔记逐条自测，确保能够独立完成推导与手算：

- [ ] **优化器演进**：我能默写 Momentum、RMSProp 与 **Adam（含一阶/二阶矩偏差修正 $\frac{1}{1-\beta^t}$）** 公式，推导为何零初值会导致起步偏差，并清晰说明 AdaGrad 步长衰减至零的缺陷。
- [ ] **RNN 与门控记忆**：我能画清 4 种序列计算图范式，写出 BPTT 雅可比连乘 $\prod W_{hh}^\top \operatorname{diag}(1-h_t^2)$ 解释梯度爆炸/消失，说明为何梯度裁剪无法解决梯度消失，并默写 **LSTM 四门控（$i_t, f_t, o_t, g_t$）与细胞状态加法通路 $c_t = f_t \odot c_{t-1} + i_t \odot g_t$**。
- [ ] **注意力起源与缩放方差证明**：我能讲清 Seq2Seq 单向量信息瓶颈（丢失“Where”），区分 Soft Attention（可微期望）与 Hard Attention（不可微采样 + REINFORCE），并**完整证明 $\operatorname{Var}(q \cdot k) = d_k$ 及不除 $\sqrt{d_k}$ 导致 Softmax 雅可比矩阵趋零的机理**。
- [ ] **置换等变性与位置编码**：我能用 $P P^\top = I$ 严格证明无位置编码时 $\operatorname{Attn}(PX) = P \operatorname{Attn}(X)$（**严格区分 Equivariant 与 Invariant**），并用三角和角旋转矩阵证明正弦位置编码的相对距离平移性质。
- [ ] **Transformer 核心模块与手算**：我能熟练手算任意 $2\times 2$ 或 $3\times 3$ 的缩放点积注意力与 **Causal Mask（Softmax 前填 $-\infty$）**，算出 MHA 总参数量 $4 d_{\text{model}}^2$，对比 LayerNorm vs. BatchNorm、Pre-LN vs. Post-LN，并说清 **Cross-Attention 中为何必须是 $Q$ 来自 Decoder、$K,V$ 来自 Encoder**。
- [ ] **ViT、$O(N^2)$ 复杂度与 DINO**：我能复现像素级 $512\times 512$ 注意力耗费 **192 TiB** 的显存计算，掌握 ViT 切块投影等价于 `Conv2d(kernel=P, stride=P)`、$O(N^2 d + N d^2)$ 时间与 $O(h N^2)$ 空间复杂度，能从**归纳偏置、数据拐点、分辨率扩展、应用场景**四个维度系统作答 CNN vs. ViT 对比题，并解释 DINO 的 EMA 教师 + Centering/Sharpening 防坍塌原理与无监督前景分割涌现特性。
