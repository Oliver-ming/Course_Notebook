# 第6周：多层感知机与卷积神经网络 (MLP and Convolutional Neural Networks)

- **课程**：HKUST(GZ) AIAA 3201: Introduction to Computer Vision
- **对应教材**：`PDF/AIAA3201-week6.pdf`（共 117 页）
- **核心脉络**：线性分类器的局限（XOR 问题） $\rightarrow$ 多层感知机 (Multi-Layer Perceptron, MLP) 与非线性激活函数 $\rightarrow$ 反向传播 (Backpropagation) 与梯度动力学（梯度消失 / 非零中心 / 神经元死亡） $\rightarrow$ 卷积神经网络 (Convolutional Neural Network, CNN) 的局部连接与权值共享 $\rightarrow$ 空间维度、步长 (Stride)、零填充 (Zero-Padding)、参数量与感受野 (Receptive Field) $\rightarrow$ 池化层 (Pooling Layer)
- **考纲与考点地图 (Exam Mapping)**：
  - **Final Exam Part I Q8**：3 层 $3\times 3$ 卷积神经网络的感受野计算（核心公式 $r_l = r_{l-1} + (k_l - 1)j_{l-1}$）。
  - **Final Exam Part II Q2**：Sigmoid 激活函数的梯度消失 (Vanishing Gradient) 机制与 ReLU 的改进原理。
  - **Final Exam Part II Q6**：XOR 线性不可分问题与隐藏层/特征升维 (Feature Augmentation / Hidden Layer) 的几何与代数本质。
  - **Final Exam Part III Q2**：CNN 输出特征图 (Feature Map) 空间尺寸、通道数及含偏置项 (Bias) 的总参数量精确计算。

---

## 核心知识精讲

### 1. 前情回顾：从 KNN 到参数化线性分类器

#### 1.1 直觉与动机 (Why)
在图像分类任务中，**K 近邻 (K-Nearest Neighbor, KNN)** 直接记忆全部训练数据与标签，在测试时检索最相似样本，预测成本随训练集线性增长且缺乏泛化抽象能力。更主流的范式是**参数化模型 (Parametric Model)**：
1. 定义评分函数（线性分类器）：$f_W(x) = Wx + b$；
2. 定义损失函数 (Loss Function) $L(f_W(x), y)$ 衡量预测与真实标签的差距；
3. 通过优化求解最优参数 $W^* = \arg\min_W L$，测试时仅保留 $W^*$ 进行前向推理。

#### 1.2 数学定义与核心组件
- **正则化 (Regularization)**：防止模型过度拟合训练噪声。
  - **$L_2$ 正则化**：$R(W) = \|W\|_2^2 = \sum_k W_k^2$。在支持向量机 (SVM) 中最小化 $\|W\|_2^2$ 等价于**最大化分类间隔 (Maximum Margin)**；同时惩罚大权重，防止输出对单一输入特征 $x_i$ 的微小扰动产生剧烈波动，使决策边界更平滑。
  - **$L_1$ 正则化**：$R(W) = \|W\|_1 = \sum_k |W_k|$，倾向于产生稀疏权重。
- **Softmax 与交叉熵损失 (Cross-Entropy Loss)**：将原始得分向量 $s = f(x_i, W)$ 指数归一化为概率分布，再与真实 one-hot 分布对比：
  $$p_k = \frac{e^{s_k}}{\sum_j e^{s_j}}, \qquad L = -\frac{1}{N} \sum_{i=1}^{N} \log \left( \frac{e^{s_{y_i}}}{\sum_j e^{s_j}} \right)$$
- **梯度下降 (Gradient Descent)**：沿损失下降最快的负梯度方向迭代更新参数：
  $$W \leftarrow W - \lambda \frac{\partial L}{\partial W}$$
  其中 $\lambda$（或 $\eta$）为学习率 / 步长 (Step Size / Learning Rate)。

---

### 2. 非线性模型与多层感知机 (MLP)

#### 2.1 直觉与动机：XOR 线性不可分问题 (Why)
考虑二维平面上的异或 (**XOR**) 问题：第 1、3 象限（或坐标 $(0,1),(1,0)$ 对应正类 $+$，$(0,0),(1,1)$ 对应负类 $-$；教材第 10–14 页以象限 1, 4 为 $+$，象限 2, 3 为 $-$）。无论如何在二维平面上画一条直线（线性分类器 $w^T x + b = 0$），都**无法将两类完全分开**。

**解决思路（隐藏层 / 特征变换）**：
1. 在原空间画出**两条直线**（即隐藏层的两个线性节点），分别判断点位于两条直线的哪一侧；
2. 将两个隐藏节点的输出通过非线性操作（如**阈值阶跃函数 (Step Function)** 或 **乘积运算 $h_1 \times h_2$**）组合起来，在新的隐藏表示空间中即可实现线性可分！
- **真题/考点链接**：对应 **Final Exam Part II Q6**。无论通过显式特征增广 $\phi(x) = [x_1, x_2, x_1 x_2]^T$，还是通过带非线性激活函数的隐藏层，本质都是将线性不可分的原始空间映射到高维或非线性变换后的线性可分空间。

#### 2.2 数学定义与网络结构 (Math & Derivation)
- **单隐藏层 MLP (Single Hidden Layer)**：
  设输入 $x \in \mathbb{R}^n$，隐藏层宽度（超参数）为 $m$，权重 $W_1 \in \mathbb{R}^{m \times n}$、偏置 $b_1 \in \mathbb{R}^m$，输出层 $w_2 \in \mathbb{R}^m$、$b_2 \in \mathbb{R}$：
  $$h = \sigma(W_1 x + b_1), \qquad o = w_2^T h + b_2$$
  其中 $\sigma(\cdot)$ 为逐元素 (element-wise) 非线性激活函数。
- **多分类 MLP (Multiclass Classification)**：
  输出类别数为 $d$（教材第 25–26 页记 $W_2 \in \mathbb{R}^{m \times d}, b_2 \in \mathbb{R}^d$），经 Softmax 输出概率：
  $$h = \sigma(W_1 x + b_1), \qquad o = W_2^T h + b_2, \qquad \hat{y} = \text{softmax}(o)$$
- **深层 MLP (Multiple Hidden Layers)**：
  $$h_1 = \sigma(W_1 x + b_1), \quad h_2 = \sigma(W_2 h_1 + b_2), \quad \dots, \quad o = W_L h_{L-1} + b_L$$
  超参数包括：**隐藏层数量（深度）**与**每层隐藏单元数（宽度）**。

#### 2.3 关键定理：为什么必须使用非线性激活函数？
若去掉非线性激活函数 $\sigma$（即令 $\sigma(z) = z$）：
$$h = W_1 x + b_1 \implies o = w_2^T (W_1 x + b_1) + b_2 = \underbrace{(w_2^T W_1)}_{W'} x + \underbrace{(w_2^T b_1 + b_2)}_{b'} = W' x + b'$$
**线性变换的线性变换仍然是线性变换！** 无论堆叠多少层无激活函数的全连接层，其表达能力严格退化为单层线性模型，无法解决 XOR 等非线性问题。

---

### 3. 反向传播与训练动力学 (Backpropagation)

#### 3.1 算法步骤与链式法则 (Chain Rule)
1. **前向传播 (Forward Pass)**：从输入 $x$ 逐层计算线性加权 $z_l = W_l h_{l-1} + b_l$ 与激活值 $h_l = \sigma(z_l)$，直至得到预测输出 $\hat{y}$ 与损失 $L$。
2. **反向传播 (Backward Pass)**：从损失 $L$ 出发，利用微积分链式法则将**上游梯度 (Upstream Gradient)** $\frac{\partial L}{\partial h_l}$ 乘以**局部梯度 (Local Gradient)**，逐层回传：
   $$\frac{\partial L}{\partial z_l} = \frac{\partial L}{\partial h_l} \odot \sigma'(z_l)$$
   $$\frac{\partial L}{\partial W_l} = \frac{\partial L}{\partial z_l} h_{l-1}^T, \qquad \frac{\partial L}{\partial b_l} = \frac{\partial L}{\partial z_l}, \qquad \frac{\partial L}{\partial h_{l-1}} = W_l^T \frac{\partial L}{\partial z_l}$$
3. **参数更新**：$W_l \leftarrow W_l - \eta \frac{\partial L}{\partial W_l}$。

---

### 4. 激活函数深度对比与常见陷阱 (Activation Functions)

在 TensorFlow Playground 等实验（教材第 44–48 页）中可以观察到：使用 Sigmoid 或 Tanh 构建 5 层以上深层网络极难收敛，而替换为 ReLU 后收敛迅速；且 Tanh 通常比 Sigmoid 收敛更快。下面从数学上剖析根本原因。

#### 4.1 Sigmoid 激活函数
- **定义与值域**：映射输入到 $(0, 1)$，可视作阶跃函数的平滑软化版本（神经元“激活频率”）：
  $$\sigma(x) = \frac{1}{1 + e^{-x}} \in (0, 1)$$
- **导数推导**：
  $$\sigma'(x) = \frac{e^{-x}}{(1+e^{-x})^2} = \sigma(x)(1 - \sigma(x))$$
  在 $x=0$ 处取得最大值 $\sigma'(0) = 0.5 \times 0.5 = 0.25$；当 $|x|$ 较大（如 $x = -10$ 或 $x = 10$）时，$\sigma(x) \to 0$ 或 $1$，导数 $\sigma'(x) \approx 0$。
- **两大致命缺陷**：
  1. **饱和神经元“杀死”梯度（梯度消失, Vanishing Gradient）**：当输入 $|x|$ 过大时，局部梯度 $\sigma'(x) \approx 0$，导致回传梯度 $\frac{\partial L}{\partial x} = \frac{\partial L}{\partial \sigma} \sigma'(x) \approx 0$，权重几乎停止更新。在 $L$ 层深层网络中，每层最多缩放 $0.25$ 倍，梯度呈指数级衰减（$\le 0.25^L \to 0$），浅层参数完全无法学习。
  2. **输出非零中心 (Not Zero-Centered)**：$\sigma(x) > 0$ 恒成立。考虑下一层神经元 $z = \sum_i w_i x_i + b$，若上一层通过 Sigmoid 输出的输入 $x_i$ 全部为正，则对单样本而言：
     $$\frac{\partial L}{\partial w_i} = \frac{\partial L}{\partial z} \cdot x_i$$
     由于所有 $x_i > 0$，**所有权重 $w_i$ 的梯度符号必须完全相同**（全部同正或全部同负，取决于上游标量梯度 $\frac{\partial L}{\partial z}$ 的符号）。若最优解需要 $w_1$ 增大而 $w_2$ 减小，优化路径只能呈低效的**“之”字形 (Zig-Zag Path)** 逼近最优解！（使用 Mini-batch 梯度平均可在一定程度上缓解，但无法根除。）
- **真题/考点链接**：对应 **Final Exam Part II Q2**（Sigmoid 梯度消失的原因及与 ReLU 的对比）。

#### 4.2 Tanh 激活函数
- **定义与导数**：
  $$\tanh(x) = \frac{1 - e^{-2x}}{1 + e^{-2x}} = 2\sigma(2x) - 1 \in (-1, 1), \qquad \tanh'(x) = 1 - \tanh^2(x)$$
  最大导数为 $\tanh'(0) = 1$。
- **对比与权衡**：输出**零中心 (Zero-Centered)**，消除了 Zig-Zag 更新问题，因此训练通常快于 Sigmoid；但当 $|x|$ 较大时依然会饱和（$\tanh'(x) \to 0$），**仍存在梯度消失问题**。

#### 4.3 ReLU (Rectified Linear Unit)
- **定义与导数**：
  $$\text{ReLU}(x) = \max(0, x), \qquad \text{ReLU}'(x) = \begin{cases} 1, & x > 0 \\ 0, & x < 0 \end{cases}$$
- **优势**：
  1. 在正半轴 ($x > 0$) **永不饱和**，梯度恒为 $1$，极大缓解深层网络梯度消失；
  2. **计算极高效**（仅需阈值比较 `max(0, x)`，无需昂贵的 `exp` 指数运算）；
  3. 实践中收敛速度远快于 Sigmoid/Tanh（如 AlexNet 中约快 **6 倍**）。
- **缺陷与边界情况 (Edge Cases)**：
  1. 输出**非零中心**（恒 $\ge 0$）；
  2. **神经元死亡 (Dead ReLU)**：若某个神经元因权重初始化不当或学习率过大导致参数剧烈更新，使得对训练集内**所有样本**均有 $w^T x + b < 0$，则其梯度永远为 $0$，权重从此不再更新，该神经元永久“死亡”。
  - *工程缓解*：控制较小的学习率；初始化 ReLU 神经元的偏置为略微正值（如 $b = 0.01$）。

#### 4.4 Leaky ReLU、PReLU 与 Maxout
- **Leaky ReLU**：$f(x) = \max(0.01x, x)$。保留正区不饱和与计算高效特性，负区赋予微小斜率 $0.01$，**不会死亡**。
- **Parametric ReLU (PReLU)**：$f(x) = \max(\alpha x, x)$，其中负半轴斜率 $\alpha$ 作为**可学习参数**通过反向传播更新。
- **Maxout 神经元**：$f(x) = \max(w_1^T x + b_1, w_2^T x + b_2)$。不再是传统的“点积 + 逐元素非线性”，它统一推广了 ReLU 与 Leaky ReLU，分段线性、不饱和、不死亡；**代价是每个神经元的参数量翻倍**。
- **实践指南（教材第 80 页）**：隐藏层首选 ReLU（注意调节学习率）；可尝试 Leaky ReLU / Maxout 榨取边际提升；**不要在隐藏层使用 Sigmoid 或 Tanh**，仅可在输出层用于约束输出范围（如二分类概率或 $[-1,1]$ 回归）。

---

### 5. 卷积神经网络 (Convolutional Neural Networks, CNN)

#### 5.1 直觉与动机：为什么图像不用纯 MLP？ (Why)
对于一张 $32 \times 32 \times 3$（CIFAR-10）的彩色图像，若直接展平为 $3072$ 维向量输入 MLP，仅第一层隐藏层（宽度 $n_1$）就需要 $3072 \times n_1$ 个参数；对于高分辨率图像（如 $224 \times 224 \times 3 = 150,528$），参数量会爆炸式增长，导致极易过拟合且彻底破坏了图像的**二维空间局部相关性**。

CNN 引入两大核心归纳偏置 (Inductive Bias)：
1. **局部连接 (Local Connectivity)**：每个神经元仅关注输入图像的局部区域（感受野）；
2. **权值共享 (Parameter Sharing)**：同一卷积核在整张图像上滑动，用同一组权重提取相同特征（平移等变性）。

#### 5.2 卷积层机制 (Convolution Layer Mechanics)
- 设输入体 (Input Volume) 尺寸为 $H_{\text{in}} \times W_{\text{in}} \times C_{\text{in}}$（高度 $\times$ 宽度 $\times$ 深度/通道数）。
- **卷积核 / 滤波器 (Filter)**：空间尺寸为 $F \times F$，**必须始终延伸至输入体的完整深度 $C_{\text{in}}$**，即每个卷积核是一个 $F \times F \times C_{\text{in}}$ 的三维张量。
- **计算过程**：卷积核在空间上滑动，在每个位置取输入体中大小相同的 $F \times F \times C_{\text{in}}$ 局部块做内积并加上 1 个标量偏置 $b$，输出 1 个标量：
  > **教材勘误提示**：`AIAA3201-week6.pdf` 第 84–85 页写有 `5 x 5 x 3 = 45` 的笔误，第 86 页已正确写为 `5*5*3 = 75-dimensional dot product + bias`。考试中 $5 \times 5 \times 3$ 卷积核含偏置的参数量应为 $75 + 1 = 76$！
- **多卷积核堆叠**：使用 $K$ 个不同的卷积核，分别滑动生成 $K$ 张二维**激活图 (Activation Map / Feature Map)**，沿深度维堆叠得到输出体，深度 $C_{\text{out}} = K$。
- **ConvNet 结构**：由一系列**卷积层与非线性激活函数（如 ReLU）交替堆叠**而成，并穿插池化层。

#### 5.3 空间维度、步长、零填充与参数量公式 (Math & Edge Cases)
设输入空间尺寸为 $H_{\text{in}} \times W_{\text{in}} \times C_{\text{in}}$，卷积核空间大小 $F$（或 $F_H \times F_W$），数量 $K$，步长 (Stride) $S$，零填充 (Zero-Padding) $P$：

1. **输出特征图尺寸公式**：
   $$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2P - F}{S} \right\rfloor + 1, \qquad W_{\text{out}} = \left\lfloor \frac{W_{\text{in}} + 2P - F}{S} \right\rfloor + 1, \qquad C_{\text{out}} = K$$
   - **边界情况 (Edge Case)**：在标准网格滑动中，若 $(N + 2P - F)$ 不能被 $S$ 整除（例如教材第 105–107 页：$N=7, F=3, S=3, P=0 \implies (7-3)/3 + 1 = 2.33$），则滤波器无法对齐边界，实际框架中需截断（即向下取整 $\lfloor \cdot \rfloor$）或调整填充。
2. **保持空间尺寸不变的填充 (Same Padding)**：
   当 $S = 1$ 时，令 $H_{\text{out}} = H_{\text{in}}$ 可解得：
   $$P = \frac{F - 1}{2}$$
   常见奇数核：$F=3 \Rightarrow P=1$；$F=5 \Rightarrow P=2$；$F=7 \Rightarrow P=3$。
   *为什么需要 Padding？* 若不填充，每次卷积特征图都会缩小（如 $32 \to 28 \to 24 \dots$），导致深层特征图过早萎缩且边缘像素信息利用不足。
3. **参数量 (Parameter Count)**：
   - 含偏置 (with bias)：$(F \times F \times C_{\text{in}} + 1) \times K$
   - 不含偏置 (without bias)：$(F \times F \times C_{\text{in}}) \times K$
4. **乘加运算量 (MACs)**：每个输出元素需要 $F \times F \times C_{\text{in}}$ 次乘加，总 MACs 为：
   $$\text{MACs} = H_{\text{out}} \times W_{\text{out}} \times K \times (F \times F \times C_{\text{in}})$$
- **教材例题（第 112–113 页）**：输入 $32 \times 32 \times 3$，$10$ 个 $5 \times 5$ 卷积核，$S=1, P=2$。
  - 输出尺寸：$(32 + 2\times 2 - 5)/1 + 1 = 32$，即 $32 \times 32 \times 10$；
  - 总参数量：$(5 \times 5 \times 3 + 1) \times 10 = 760$。
- **真题/考点链接**：对应 **Final Exam Part III Q2**，务必注意审题是否包含偏置项（默认含 bias）！

#### 5.4 感受野 (Receptive Field)
- **定义**：输出特征图上**单个神经元**的响应所对应的**原始输入图像区域大小**。
- **单层感受野**：$F \times F$ 卷积核对应的感受野即为 $F \times F$。
- **多层递归公式（核心必考）**：
  设第 $0$ 层（输入图像）的感受野 $r_0 = 1$，有效步长（跳跃距离 jump）$j_0 = 1$。经过第 $l$ 层（核大小 $k_l$，步长 $s_l$）后：
  $$r_l = r_{l-1} + (k_l - 1) \cdot j_{l-1}, \qquad j_l = j_{l-1} \cdot s_l$$
  - **典型结论（对应 Final Exam Part I Q8）**：连续堆叠 $L$ 层步长为 $1$ 的 $3 \times 3$ 卷积层，感受野依次为 $3 \to 5 \to 7 \to \dots \to (2L + 1)$。因此，**3 层 $3\times 3$ 卷积（$S=1$）的感受野为 $7 \times 7$**！

#### 5.5 池化层 (Pooling Layer)
- **动机 (Why)**：对特征图进行空间下采样，减小表征尺寸与后续计算量，控制过拟合，并赋予模型一定的局部平移不变性。
- **核心特性**：
  1. **逐通道独立操作 (Depth-wise Independent)**：池化层分别作用于每个二维激活切片，**不改变通道数**（$C_{\text{out}} = C_{\text{in}}$）；
  2. **无学习参数**：参数量为 **$0$**；
  3. **最大池化 (Max Pooling)**：在 $F \times F$ 窗口内取最大值。最常见配置为 $F=2, S=2, P=0$，将特征图宽、高精确减半（丢弃 $75\%$ 的激活值）。

---

## 本章公式与复杂度速查表

| 概念 / 层类型 | 核心数学公式 / 计算表达式 | 参数量 / 关键性质 | 典型陷阱 / 考试注意 |
| :--- | :--- | :--- | :--- |
| **单隐藏层 MLP** | $h = \sigma(W_1 x + b_1),\; o = W_2^T h + b_2$ | $(n+1)m + (m+1)d$ | 无 $\sigma$ 则退化为单层线性模型 |
| **Sigmoid** | $\sigma(x) = \frac{1}{1+e^{-x}},\; \sigma'(x) = \sigma(x)(1-\sigma(x))$ | 值域 $(0,1)$；$\max \sigma'(x) = 0.25$ | 饱和区梯度消失；非零中心导致 Zig-Zag |
| **Tanh** | $\tanh(x) = \frac{1-e^{-2x}}{1+e^{-2x}},\; \tanh'(x) = 1 - \tanh^2(x)$ | 值域 $(-1,1)$；$\max \tanh'(x) = 1$ | 零中心（快于 Sigmoid），但仍会饱和 |
| **ReLU** | $f(x) = \max(0, x),\; f'(x) = \mathbb{I}(x>0)$ | 值域 $[0, +\infty)$；无 `exp` 运算 | 正区不饱和；存在 **Dead ReLU** 风险 |
| **Leaky / PReLU** | $f(x) = \max(\alpha x, x)$ | Leaky: $\alpha=0.01$；PReLU: $\alpha$ 可学 | 负区梯度非零，不会死亡 |
| **Maxout** | $f(x) = \max(w_1^T x + b_1, w_2^T x + b_2)$ | 线性分段、不饱和、不死亡 | **每个神经元参数量翻倍** |
| **Conv2D 输出尺寸** | $N_{\text{out}} = \lfloor \frac{N_{\text{in}} + 2P - F}{S} \rfloor + 1$ | $C_{\text{out}} = K$（卷积核个数） | Same Padding ($S=1$): $P = (F-1)/2$ |
| **Conv2D 参数与 MACs** | $\text{Params} = (F^2 C_{\text{in}} + 1)K$ | $\text{MACs} = H_{\text{out}} W_{\text{out}} K F^2 C_{\text{in}}$ | 核深度必等于 $C_{\text{in}}$；留意是否含 bias |
| **感受野递推** | $r_l = r_{l-1} + (k_l - 1) j_{l-1},\; j_l = j_{l-1} s_l$ | 初始 $r_0 = 1, j_0 = 1$ | 池化层也算作一层，会增大 $r_l$ 与 $j_l$ |
| **MaxPool2D** | $N_{\text{out}} = \lfloor \frac{N_{\text{in}} - F}{S} \rfloor + 1$ | **参数量 = 0**，$C_{\text{out}} = C_{\text{in}}$ | 逐通道独立下采样，不混合通道信息 |

---

## 高难度综合性练习题

### Part I. 单项选择题

**1.** 某卷积神经网络的主干结构依次为：`Conv1`（$3\times 3$ 卷积，步长 $S=1$）$\rightarrow$ `MaxPool1`（$2\times 2$ 最大池化，步长 $S=2$）$\rightarrow$ `Conv2`（$3\times 3$ 卷积，步长 $S=1$）。假设所有层均采用适当的填充使得边界有效，请问 `Conv2` 输出特征图上单个神经元在原始输入图像上的感受野 (Receptive Field) 大小是（ ）。
- A. $6 \times 6$
- B. $7 \times 7$
- C. $8 \times 8$
- D. $10 \times 10$

**2.** 在使用 Sigmoid 作为隐藏层激活函数的全连接网络中，假设某一隐藏层神经元的输入向量 $x \in \mathbb{R}^d$ 全部来自上一层 Sigmoid 的输出（即 $x_i > 0, \forall i$），且当前正在进行**单样本 (SGD, batch size = 1)** 反向传播更新该层某输出神经元对应的权重向量 $w \in \mathbb{R}^d$。以下关于该次梯度更新的说法，**最准确**的是（ ）。
- A. 由于 Sigmoid 导数最大值为 $0.25$，权重 $w$ 的所有分量梯度必然全部接近于 $0$
- B. 权重向量 $w$ 所有分量的偏导数 $\frac{\partial L}{\partial w_i}$ 必然具有相同的正负号，导致优化轨迹呈低效的“之”字形 (Zig-Zag)
- C. 若最优权重方向需要 $w_1$ 增大且 $w_2$ 减小，单样本更新可以通过调整学习率一次性朝最优方向移动
- D. 将 Sigmoid 替换为 ReLU 可以使隐藏层输出变为零中心 (Zero-Centered)，从而彻底消除 Zig-Zag 现象

**3.** 现有一个尺寸为 $64 \times 64 \times 16$ 的输入特征图，经过一个包含 $32$ 个 $3 \times 3$ 卷积核（含偏置项）、步长 $S = 2$、零填充 $P = 1$ 的卷积层。请问该卷积层的输出特征图维度与总参数量分别为（ ）。
- A. $32 \times 32 \times 32$，参数量 $4,608$
- B. $32 \times 32 \times 32$，参数量 $4,640$
- C. $31 \times 31 \times 32$，参数量 $4,640$
- D. $32 \times 32 \times 16$，参数量 $2,336$

---

### Part II. 多项选择题（不定项，1–4 个正确选项）

**1.** 关于常见激活函数（Sigmoid、Tanh、ReLU、Leaky ReLU、Maxout）的数学性质与训练行为，下列说法正确的有（ ）。
- A. Tanh 的输出范围为 $(-1, 1)$ 且是零中心的，但在输入绝对值很大时仍会出现梯度饱和现象
- B. ReLU 在正半轴的导数恒为 $1$，既不会发生正区饱和，也无需计算指数函数，计算效率高于 Sigmoid
- C. 若初始化或学习率设置不当导致某 ReLU 神经元对所有训练样本均输出 $0$，则该神经元梯度恒为 $0$，权重将不再更新
- D. Maxout 神经元通过 $\max(w_1^T x + b_1, w_2^T x + b_2)$ 避免了神经元死亡问题，代价是每个神经元的参数量相比标准线性+ReLU 神经元翻倍

**2.** 关于多层感知机 (MLP) 与 XOR 线性不可分问题，下列说法正确的有（ ）。
- A. 单层线性分类器（如感知机或线性 SVM）无法在原始二维平面上将 XOR 问题的四个象限完全分离
- B. 若构建一个 10 层的 MLP，但所有隐藏层均不使用非线性激活函数（即恒等映射），其函数表达能力等价于单层线性模型
- C. 通过引入两个线性特征变换的乘积 $h_1(x) \cdot h_2(x)$，或引入带非线性激活函数的隐藏层，均可解决 XOR 问题
- D. 在 MLP 中，隐藏层宽度 $m$ 与隐藏层深度 $L$ 都是需要人为设定的超参数 (Hyperparameters)

**3.** 关于卷积层与池化层的机制与维度变换，下列说法正确的有（ ）。
- A. 在标准 2D 卷积层中，每个卷积核的深度必须与输入特征图的通道数 $C_{\text{in}}$ 完全一致
- B. 使用 $1 \times 1$ 卷积核（$S=1, P=0$）可以在不改变特征图空间宽高 $(H, W)$ 的前提下，灵活增加或减少通道数 $C_{\text{out}}$
- C. $2 \times 2$ 最大池化层（$S=2$）共有 $4 \times C_{\text{in}}$ 个可学习参数，并将特征图通道数减半
- D. 当步长 $S=1$ 且卷积核尺寸 $F$ 为奇数时，设置零填充 $P = (F-1)/2$ 可以使输出特征图的空间尺寸与输入严格相等

**4.** 在训练深度神经网络的优化与正则化过程中，下列说法正确的有（ ）。
- A. 使用 Mini-batch 梯度下降替代单样本 SGD，可以在一定程度上缓解非零中心激活函数带来的权重同向更新（Zig-Zag）问题
- B. 为降低 ReLU 神经元在训练初期“死亡”的风险，实践中常将 ReLU 层的偏置项初始化为略微正值（如 $0.01$）
- C. $L_2$ 正则化通过惩罚较大的权重分量，防止模型过度依赖单一特征或训练噪声，在 SVM 中等价于最大化分类间隔
- D. 若在隐藏层中使用 PReLU ($f(x) = \max(\alpha x, x)$)，则超参数 $\alpha$ 在整个训练过程中必须固定为 $0.01$，不可通过反向传播更新

---

### Part III. 计算与推导题

**1. 多层 CNN 维度、参数量、计算量与感受野综合分析**
给定一个小型卷积神经网络，输入图像尺寸为 $64 \times 64 \times 3$，网络各层配置如下（所有卷积层均包含偏置项 Bias）：
- **Layer 1 (`Conv1`)**：$32$ 个 $5 \times 5$ 卷积核，步长 $S = 1$，零填充 $P = 2$；
- **Layer 2 (`MaxPool1`)**：$2 \times 2$ 最大池化，步长 $S = 2$，零填充 $P = 0$；
- **Layer 3 (`Conv2`)**：$64$ 个 $3 \times 3$ 卷积核，步长 $S = 1$，零填充 $P = 1$；
- **Layer 4 (`Conv3`)**：$64$ 个 $3 \times 3$ 卷积核，步长 $S = 2$，零填充 $P = 1$。

请逐一计算并给出完整步骤：
1. 每一层输出特征图的维度 $(H \times W \times C)$；
2. 每一层的可学习参数量及整个网络（前 4 层）的**总参数量**；
3. `Conv1` 层的**乘加运算量 (MACs)**；
4. `Conv3` 输出特征图上单个神经元在原始 $64 \times 64 \times 3$ 输入图像上的**感受野 (Receptive Field)** 大小。

**2. 激活函数求导、反向传播数值计算与线性坍缩证明**
1. 设 Sigmoid 函数 $\sigma(z) = \frac{1}{1+e^{-z}}$，请严格推导其导数 $\sigma'(z) = \sigma(z)(1-\sigma(z))$，并证明 $\max_{z \in \mathbb{R}} \sigma'(z) = \frac{1}{4}$。
2. 考虑一个单神经元前向计算：$z = w_1 x_1 + w_2 x_2 + b$，$a = \sigma(z)$，采用均方误差损失 $L = \frac{1}{2}(a - y)^2$。给定输入 $x_1 = 2, x_2 = 1$，真实标签 $y = 1$，当前参数 $w_1 = 0, w_2 = 0, b = 0$。请计算前向输出 $a$、梯度 $\frac{\partial L}{\partial w_1}, \frac{\partial L}{\partial w_2}, \frac{\partial L}{\partial b}$，以及使用学习率 $\eta = 1.0$ 进行一次梯度下降后的新参数 $(w_1', w_2', b')$。
3. 设两层无激活函数的全连接网络：$h = W_1 x + b_1$（$W_1 \in \mathbb{R}^{m \times n}$），$o = W_2 h + b_2$（$W_2 \in \mathbb{R}^{d \times m}$）。请从代数上证明该网络等价于单层线性变换 $o = W' x + b'$，并写出 $W'$ 与 $b'$ 的显式表达式。

---

### Part IV. 综合简答与设计题

**1. 深层网络训练失效诊断：梯度消失 vs. 神经元死亡**
在训练一个 8 层的深度神经网络时，某同学分别观察到以下两种异常现象：
- **现象 A**：使用 Sigmoid 激活函数时，损失函数几乎不下降，浅层权重梯度长期接近 $0$；
- **现象 B**：将所有隐藏层替换为 ReLU 后，初期收敛极快，但调大学习率后，突然发现约 $40\%$ 的隐藏层神经元对任何输入都输出 $0$，且这些神经元的权重不再变化。

请分别解释现象 A 和现象 B 背后的数学机制，并各给出至少 **2 种** 工程或结构上的有效缓解方案。

**2. 卷积核架构权衡：为什么用两个 $3\times 3$ 卷积替代一个 $5\times 5$ 卷积？**
现代 CNN 架构（如 VGG 等）普遍倾向于堆叠两个步长为 $1$、填充为 $1$ 的 $3 \times 3$ 卷积层，而不是直接使用一个步长为 $1$、填充为 $2$ 的 $5 \times 5$ 卷积层。假设输入与输出特征图的通道数均为 $C$（空间尺寸均为 $H \times W$），请从以下三个维度进行定量与定性对比分析：
1. **感受野大小**；
2. **总参数量（不含偏置）与计算量 (MACs) 的节省比例**；
3. **非线性表达能力**。

---

## 参考答案与深度解析

### Part I. 单项选择题答案与解析

1. **答案：C ($8 \times 8$)**
   - **逐层递推**：初始 $r_0 = 1, j_0 = 1$。
     - 经 `Conv1` ($k_1 = 3, s_1 = 1$)：$r_1 = 1 + (3-1)\times 1 = 3$，$j_1 = 1 \times 1 = 1$。
     - 经 `MaxPool1` ($k_2 = 2, s_2 = 2$)：$r_2 = 3 + (2-1)\times 1 = 4$，$j_2 = 1 \times 2 = 2$。
     - 经 `Conv2` ($k_3 = 3, s_3 = 1$)：$r_3 = 4 + (3-1)\times 2 = 8$，$j_3 = 2 \times 1 = 2$。
   - **选项排查**：A ($6\times 6$) 漏算了池化层本身的核尺寸贡献；B ($7\times 7$) 误按无池化的三层 $3\times 3$ 计算；D ($10\times 10$) 误在 `Conv1` 前就乘了步长 2。

2. **答案：B**
   - **解析**：因 $x_i > 0$ 且 $\frac{\partial L}{\partial w_i} = \frac{\partial L}{\partial z} x_i$，所有权重分量的梯度符号完全由上游标量梯度 $\frac{\partial L}{\partial z}$ 决定（同正或同负），只能沿着第一或第三象限对角方向移动，形成 Zig-Zag 路径。
   - **选项排查**：A 错在仅当神经元饱和时梯度才接近 $0$，在 $z \approx 0$ 时 $\sigma'(0)=0.25$ 并不接近 $0$；C 错在调大学习率只能改变步长大小，无法改变单样本更新的方向限制；D 错在 ReLU 输出 $\ge 0$，同样**不是**零中心的。

3. **答案：B ($32 \times 32 \times 32$，参数量 $4,640$)**
   - **空间尺寸**：$H_{\text{out}} = W_{\text{out}} = \lfloor \frac{64 + 2(1) - 3}{2} \rfloor + 1 = \lfloor \frac{63}{2} \rfloor + 1 = 31 + 1 = 32$，通道数为卷积核个数 $32$。
   - **参数量**：每个卷积核有 $3 \times 3 \times 16 = 144$ 个权重 $+ 1$ 个偏置 $= 145$ 个参数；共 $32$ 个卷积核，总参数量为 $145 \times 32 = 4,640$。
   - **选项排查**：A ($4,608$) 漏算了偏置项；C 空间尺寸向下取整计算错误；D 误把输出通道数当作输入通道数 $16$。

---

### Part II. 多项选择题答案与解析

1. **答案：A, B, C, D**
   - **A 正确**：Tanh 零中心（值域 $(-1,1)$），但两端仍趋于平坦（$\tanh'(x) \to 0$）。
   - **B 正确**：ReLU 正半轴线性无饱和，仅做 `max(0, x)` 比较，计算极快。
   - **C 正确**：此即 **Dead ReLU** 现象，梯度为 $0$ 导致权重无法再被激活与更新。
   - **D 正确**：Maxout 对每个神经元需要两组权重 $(w_1, b_1)$ 和 $(w_2, b_2)$，参数量翻倍。

2. **答案：A, B, C, D**
   - **A 正确**：XOR 在二维平面上线性不可分。
   - **B 正确**：线性矩阵乘法的复合仍是线性变换，无论堆叠多少层都退化为单层线性模型。
   - **C 正确**：教材第 12–14 页明确展示了通过两条直线特征的乘积或非线性激活函数即可分离 XOR。
   - **D 正确**：网络深度与每层宽度均属模型超参数。

3. **答案：A, B, D**
   - **A 正确**：2D 卷积核在通道维度上始终跨越输入体的完整深度 $C_{\text{in}}$。
   - **B 正确**：$1\times 1$ 卷积做跨通道线性组合，保持 $(H, W)$ 不变而改变通道数 $K$。
   - **C 错误**：最大池化层**没有可学习参数**（参数量为 $0$），且逐通道独立操作，**保持通道数不变**（$C_{\text{out}} = C_{\text{in}}$）。
   - **D 正确**：代入 $(N + 2 \cdot \frac{F-1}{2} - F)/1 + 1 = N$。

4. **答案：A, B, C**
   - **A 正确**：Mini-batch 中不同样本的激活值与上游梯度不同，平均梯度方向可以打破单样本的同号限制，缓解 Zig-Zag。
   - **B 正确**：教材第 76 页明确指出正偏置初始化（如 $0.01$）有助于神经元在初期保持激活，降低死亡概率。
   - **C 正确**：教材第 6 页关于 $L_2$ 正则化的核心原理解析。
   - **D 错误**：PReLU 中的 $\alpha$ 正是**可学习参数 (Parametric)**，会通过反向传播更新（固定为 $0.01$ 的是 Leaky ReLU）。

---

### Part III. 计算与推导题答案与解析

#### 1. 多层 CNN 综合分析解答
1. **各层输出维度**：
   - **Conv1**：$\lfloor \frac{64 + 2(2) - 5}{1} \rfloor + 1 = 64 \implies \mathbf{64 \times 64 \times 32}$
   - **MaxPool1**：$\lfloor \frac{64 - 2}{2} \rfloor + 1 = 32 \implies \mathbf{32 \times 32 \times 32}$
   - **Conv2**：$\lfloor \frac{32 + 2(1) - 3}{1} \rfloor + 1 = 32 \implies \mathbf{32 \times 32 \times 64}$
   - **Conv3**：$\lfloor \frac{32 + 2(1) - 3}{2} \rfloor + 1 = \lfloor \frac{31}{2} \rfloor + 1 = 16 \implies \mathbf{16 \times 16 \times 64}$

2. **各层与总参数量（含 Bias）**：
   - **Conv1**：$(5 \times 5 \times 3 + 1) \times 32 = 76 \times 32 = \mathbf{2,432}$
   - **MaxPool1**：$\mathbf{0}$
   - **Conv2**：$(3 \times 3 \times 32 + 1) \times 64 = 289 \times 64 = \mathbf{18,496}$
   - **Conv3**：$(3 \times 3 \times 64 + 1) \times 64 = 577 \times 64 = \mathbf{36,928}$
   - **总参数量**：$2,432 + 0 + 18,496 + 36,928 = \mathbf{57,856}$

3. **Conv1 的 MACs**：
   $$\text{MACs}_{\text{Conv1}} = 64 \times 64 \times 32 \times (5 \times 5 \times 3) = 131,072 \times 75 = \mathbf{9,830,400}$$

4. **Conv3 在输入图像上的感受野**：
   - 初始：$r_0 = 1,\; j_0 = 1$
   - 经 `Conv1` ($k=5, s=1$)：$r_1 = 1 + (5-1)\times 1 = 5,\; j_1 = 1$
   - 经 `MaxPool1` ($k=2, s=2$)：$r_2 = 5 + (2-1)\times 1 = 6,\; j_2 = 2$
   - 经 `Conv2` ($k=3, s=1$)：$r_3 = 6 + (3-1)\times 2 = 10,\; j_3 = 2$
   - 经 `Conv3` ($k=3, s=2$)：$r_4 = 10 + (3-1)\times 2 = \mathbf{14},\; j_4 = 4$
   - 故感受野大小为 $\mathbf{14 \times 14}$。

#### 2. 激活函数求导、反向传播与线性坍缩解答
1. **Sigmoid 导数与最大值证明**：
   $$\sigma'(z) = \frac{d}{dz}(1 + e^{-z})^{-1} = -(1+e^{-z})^{-2}(-e^{-z}) = \frac{1}{1+e^{-z}} \cdot \frac{e^{-z}}{1+e^{-z}} = \sigma(z)(1 - \sigma(z))$$
   令 $u = \sigma(z) \in (0, 1)$，则 $\sigma'(z) = u(1-u) = -\left(u - \frac{1}{2}\right)^2 + \frac{1}{4}$。当且仅当 $u = \frac{1}{2}$（即 $z = 0$）时，取得最大值 $\mathbf{\frac{1}{4} = 0.25}$。

2. **反向传播数值计算**：
   - **前向传播**：$z = 0 \cdot 2 + 0 \cdot 1 + 0 = 0$；$a = \sigma(0) = \mathbf{0.5}$。
   - **梯度计算**：
     - $\frac{\partial L}{\partial a} = a - y = 0.5 - 1 = -0.5$
     - $\frac{\partial a}{\partial z} = \sigma'(0) = 0.5 \times (1 - 0.5) = 0.25$
     - $\frac{\partial L}{\partial z} = \frac{\partial L}{\partial a} \cdot \frac{\partial a}{\partial z} = (-0.5) \times 0.25 = -0.125$
     - $\frac{\partial L}{\partial w_1} = \frac{\partial L}{\partial z} x_1 = -0.125 \times 2 = \mathbf{-0.25}$
     - $\frac{\partial L}{\partial w_2} = \frac{\partial L}{\partial z} x_2 = -0.125 \times 1 = \mathbf{-0.125}$
     - $\frac{\partial L}{\partial b} = \frac{\partial L}{\partial z} = \mathbf{-0.125}$
   - **参数更新 ($\eta = 1.0$)**：
     - $w_1' = 0 - 1.0 \times (-0.25) = \mathbf{0.25}$
     - $w_2' = 0 - 1.0 \times (-0.125) = \mathbf{0.125}$
     - $b' = 0 - 1.0 \times (-0.125) = \mathbf{0.125}$

3. **线性坍缩证明**：
   将 $h = W_1 x + b_1$ 代入 $o = W_2 h + b_2$：
   $$o = W_2 (W_1 x + b_1) + b_2 = (W_2 W_1) x + (W_2 b_1 + b_2)$$
   令 $W' = W_2 W_1 \in \mathbb{R}^{d \times n}$，$b' = W_2 b_1 + b_2 \in \mathbb{R}^d$，则 $o = W' x + b'$。两层线性变换的复合仍为一个仿射/线性变换，故表达能力未超越单层线性模型。

---

### Part IV. 综合简答与设计题答案与评分要点

#### 1. 梯度消失 vs. 神经元死亡诊断与缓解
- **现象 A（Sigmoid 梯度消失）机制**：
  Sigmoid 导数 $\sigma'(z) \le 0.25$，且当 $|z|$ 较大时 $\sigma'(z) \to 0$。在 8 层网络中，反向传播经链式法则连乘各层局部导数，梯度以至多 $0.25^8 \approx 1.5 \times 10^{-5}$ 的指数级速度衰减，导致浅层梯度几乎为零，权重无法更新。
  - *缓解方案*：① 将隐藏层激活函数替换为正区不饱和的 ReLU / Leaky ReLU；② 使用合理权重初始化（如 Xavier/He 初始化）或批归一化 (BatchNorm) 使激活值落在非饱和区（或引入残差连接）。
- **现象 B（Dead ReLU 神经元死亡）机制**：
  ReLU 在 $z < 0$ 时输出与导数均恒为 $0$。过大的学习率导致某一步权重/偏置向负方向剧烈更新，使得某神经元对所有训练样本均满足 $w^T x + b < 0$，从而激活与梯度永久为 $0$，无法通过反向传播恢复。
  - *缓解方案*：① 降低学习率（或采用学习率预热 / 梯度裁剪）；② 将 ReLU 偏置初始化为略微正值（如 $0.01$）；③ 替换为负半轴具有非零斜率的 **Leaky ReLU / PReLU** 或 **Maxout**。

#### 2. 两个 $3\times 3$ 卷积替代一个 $5\times 5$ 卷积的对比分析
1. **感受野大小（完全等价）**：
   - 单个 $5\times 5$ 卷积感受野为 $5 \times 5$。
   - 两个步长为 $1$ 的 $3\times 3$ 卷积堆叠：$r_1 = 3$，$r_2 = 3 + (3-1)\times 1 = 5$，感受野同样为 $5 \times 5$。
2. **参数量与计算量（均节省 $28\%$）**：
   - 单个 $5\times 5$ 卷积：参数量为 $5 \times 5 \times C \times C = 25C^2$；计算量为 $25 H W C^2$。
   - 两个 $3\times 3$ 卷积：参数量为 $2 \times (3 \times 3 \times C \times C) = 18C^2$；计算量为 $18 H W C^2$。
   - 节省比例：$\frac{25 - 18}{25} = \frac{7}{25} = \mathbf{28\%}$。
3. **非线性表达能力（显著增强）**：
   - 单个 $5\times 5$ 卷积层仅包含 **1 次**非线性激活函数（如 ReLU）；
   - 两个 $3\times 3$ 卷积层中间可插入额外的非线性激活函数，共包含 **2 次**非线性变换，使特征判别函数更具表达力。
