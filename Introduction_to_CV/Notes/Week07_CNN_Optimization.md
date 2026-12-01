# 第 7 周：卷积神经网络的优化与现代架构 (Optimization & Training of CNNs)

> **课程**：HKUST(GZ) AIAA 3201 — Introduction to Computer Vision  
> **对应教材/讲义**：`PDF/AIAA3201-week7.pdf`（共 103 页）  
> **核心脉络**：激活函数饱和与梯度消失 $\rightarrow$ 批归一化 (Batch Normalization) $\rightarrow$ 现代 CNN 架构演化与残差网络 (ResNet) $\rightarrow$ 随机梯度下降的三大病症与优化器演进 (Momentum / AdaGrad / RMSProp / Adam) $\rightarrow$ 正则化体系 (Early Stopping / L1-L2 / Dropout / Data Augmentation) $\rightarrow$ 迁移学习 (Transfer Learning) 策略矩阵  
> **考纲与考点地图（直击 HKUST(GZ) AIAA 3201 Final Exam）**：
> - **Final Exam Part I Q7**：直接考查 **ResNet 残差块 ($H(x) = F(x) + x$)** 的设计动机（退化问题 Degradation Problem vs 过拟合）、恒等映射 (Identity Mapping) 与梯度直通特性。
> - **Final Exam Part II Q8**：直接考查 **Dropout** 的正则化机理（抑制特征共适应 Co-adaptation、隐式指数级模型集成）、训练期随机失活与测试期缩放 (Test-time Scaling / Inverted Dropout) 的期望一致性推导。
> - **Final Exam Part II Q10**：直接考查 **Batch Normalization (BN)** 的前向计算公式、可学习参数 $\gamma, \beta$ 的作用（恢复恒等变换能力）、训练/测试阶段统计量差异（Running Mean/Var）以及测试期算子融合 (Operator Fusion) 特性。
> - **高频关联考点**：优化器对比（AdaGrad 学习率单调衰减至零 vs RMSProp/Adam 偏差修正）、VGG $3\times 3$ 堆叠感受野与参数量计算、迁移学习四象限微调策略。

---

## 核心知识精讲

### 1. 激活函数饱和问题与批归一化 (Activation Saturation & Batch Normalization)

#### 1.1 直觉与动机 (Why)
在深度神经网络中，单隐层前向传播为 $h = \sigma(W_1 x + b_1),\ o = w_2^T h + b_2$。早期常用的 Sigmoid 激活函数 $\sigma(x) = \frac{1}{1+e^{-x}}$ 存在两个致命缺陷：
1. **梯度饱和杀死梯度 (Saturated Neurons "Kill" Gradients)**：当输入 $|x|$ 很大时（如 $x = -10$ 或 $x = 10$），Sigmoid 导数 $\sigma'(x) = \sigma(x)(1-\sigma(x)) \approx 0$。反向传播时上游梯度乘以接近 $0$ 的局部梯度，导致浅层权重几乎无法更新（梯度消失）。仅在 $x \approx 0$ 附近梯度才较大（$\sigma'(0) = 0.25$）。
2. **输出非零中心 (Not Zero-Centered)**：Sigmoid 输出恒为正 $(0, 1)$。对于全连接层 $y = \sum w_i x_i + b$，若输入 $x_i$ 全为正，则损失对权重 $w_i$ 的梯度 $\frac{\partial L}{\partial w_i} = \frac{\partial L}{\partial y} x_i$ 的符号将完全由 $\frac{\partial L}{\partial y}$ 决定——所有 $w_i$ 只能同向增大或同向减小，导致优化路径呈低效的 **“之”字形 (Zig-Zag)** 震荡。

**解决思路**：除了在上一讲中引入非饱和激活函数（如 ReLU $\max(0, x)$、Leaky ReLU $\max(0.1x, x)$、ELU、Maxout $\max(w_1^T x + b_1, w_2^T x + b_2)$、$\tanh(x)$），另一种根本手段是在进入非线性激活前，通过**归一化 (Normalization)** 强制将特征分布拉回均值 $0$、方差 $1$ 的非饱和区间——这就是 **Batch Normalization (BN)** [Ioffe & Szegedy, 2015]。

#### 1.2 数学定义与推导 (Math & Derivation)
设输入 mini-batch 张量为 $X \in \mathbb{R}^{N \times D}$（$N$ 为 batch size，$D$ 为特征维度/通道数）。BN 沿 Batch 维度对每个通道 $j \in \{1, \dots, D\}$ 独立执行如下四步：

1. **计算批均值 (Per-channel Mean)**：
   $$\mu_j = \frac{1}{N} \sum_{i=1}^{N} x_{i,j}, \quad \mu \in \mathbb{R}^D$$
2. **计算批方差 (Per-channel Variance)**：
   $$\sigma_j^2 = \frac{1}{N} \sum_{i=1}^{N} (x_{i,j} - \mu_j)^2, \quad \sigma^2 \in \mathbb{R}^D$$
3. **标准化 (Normalize)**（加入 $\varepsilon > 0$ 防止除零，通常 $\varepsilon = 10^{-5}$）：
   $$\hat{x}_{i,j} = \frac{x_{i,j} - \mu_j}{\sqrt{\sigma_j^2 + \varepsilon}}, \quad \hat{X} \in \mathbb{R}^{N \times D}$$
4. **可学习仿射变换 (Scale and Shift)**：
   $$y_{i,j} = \gamma_j \hat{x}_{i,j} + \beta_j, \quad \gamma, \beta \in \mathbb{R}^D$$

> **为什么需要可学习参数 $\gamma, \beta$？**  
> 强制零均值、单位方差可能约束过强（例如对于 $\tanh$ 或 Sigmoid，有时需要将数据推向非线性区域以发挥表达能力）。引入 $\gamma, \beta$ 后，若网络学到 $\gamma_j = \sqrt{\sigma_j^2 + \varepsilon},\ \beta_j = \mu_j$，即可**精确恢复恒等变换 (Identity Function)** $y_{i,j} = x_{i,j}$，从而在不损失网络表达能力的前提下赋予优化器自适应调节分布的自由度。

#### 1.3 算法步骤、位置与边界情况 (Algorithm & Edge Cases)
- **插入位置**：通常插入在**全连接层 (FC) 或卷积层 (Conv) 之后、非线性激活函数 (ReLU / tanh) 之前**。
- **卷积层中的 BN（Spatial BN）**：对于形状为 $N \times C \times H \times W$ 的特征图，参数共享不仅跨样本（$N$），还跨空间位置（$H \times W$）。即每个通道 $c$ 只有一对 $(\gamma_c, \beta_c)$，均值和方差在 $N \times H \times W$ 个元素上求取，共有 $2C$ 个可学习参数。
- **测试阶段 (Test-Time BN) 与算子融合**：
  - 测试时样本可能逐个输入（$N=1$），且预测结果不应依赖同批其他样本。因此测试期**不再计算当前 batch 的 $\mu, \sigma^2$**，而是使用训练期间通过指数移动平均 (Running Average) 累积的全局均值 $\mu_{\text{run}}$ 与方差 $\sigma_{\text{run}}^2$。
  - **重要推论**：测试期 $\mu_{\text{run}}, \sigma_{\text{run}}^2, \gamma, \beta$ 全部为固定常数，因此 BN 退化为一个纯粹的**逐通道线性算子 (Linear Operator)**：
    $$y_{i,j} = \frac{\gamma_j}{\sqrt{\sigma_{\text{run}, j}^2 + \varepsilon}} x_{i,j} + \left(\beta_j - \frac{\gamma_j \mu_{\text{run}, j}}{\sqrt{\sigma_{\text{run}, j}^2 + \varepsilon}}\right)$$
    在推理部署时，可直接将此线性变换**融合 (Fuse) 进前一层 Conv 或 FC 的权重 $W$ 和偏置 $b$ 中**，实现**零额外推理延迟**！

#### 1.4 对比与权衡 (Trade-offs & Pitfalls)
- **BN vs Layer Normalization (LN)（拓展考点对比）**：
  - **BN** 沿 Batch 维（$N$ 或 $N \times H \times W$）归一化，依赖较大的 Batch Size；若 $N$ 过小（如目标检测中 $N=2$），批统计量噪声极大，性能急剧恶化。
  - **LN** 对单个样本的所有特征/通道维（$D$ 或 $C \times H \times W$）归一化，完全不依赖 Batch Size，是 Transformer、RNN 及小 Batch 视觉任务的标配。
- **BN 与权重初始化 (Xavier / He Init)**：在没有 BN 的年代，网络极度依赖精确的方差保持初始化（如 Xavier 初始化 $\text{Var}(W) = \frac{1}{n_{\text{in}}}$ 适配 tanh，He 初始化 $\text{Var}(W) = \frac{2}{n_{\text{in}}}$ 适配 ReLU）；加入 BN 后，网络对权重初始化尺度具有尺度不变性（$\text{BN}(aW x) = \text{BN}(Wx)$），训练稳定性大幅提升。
- **正则化副作用**：训练时每次使用随机 mini-batch 的统计量引入了随机噪声，因此 BN 本身兼具轻微的正则化效果。

#### 1.5 真题/考点链接
- **Final Exam Part II Q10**：常考 BN 在训练 vs 测试阶段的行为差异、参数量计算（$2D$ 或 $2C$ 个可学习参数 + $2D$ 或 $2C$ 个 running stats buffer）、为何能恢复恒等映射，以及为何测试期可与前层 Conv/FC 融合。

---

### 2. 现代 CNN 架构演化与残差网络 (Modern CNNs & ResNet)

#### 2.1 ILSVRC 架构演化与 VGG 小卷积核原理
从 2012 年起，ImageNet (ILSVRC) 冠军网络经历了明显的**“深度革命 (Revolution of Depth)”**：
- **AlexNet (2012, 8 层)**：首个基于 CNN 的冠军，结构为 `CONV1 -> MAXPOOL1 -> NORM1 -> CONV2 -> MAXPOOL2 -> NORM2 -> CONV3 -> CONV4 -> CONV5 -> MAXPOOL3 -> FC6 -> FC7 -> FC8`。首层使用较大的 $11\times 11$ 卷积核。
- **ZFNet (2013, 8 层)**：在 AlexNet 基础上微调超参数（如减小首层卷积核与步长）。
- **VGGNet (2014, VGG16 / VGG19)** [Simonyan & Zisserman, 2014]：全部采用 $3\times 3$（stride 1, pad 1）小卷积核与 $2\times 2$（stride 2）Max Pooling 规整堆叠。
- **GoogLeNet (2014, 22 层)**：引入多尺度并行 Inception 模块与 $1\times 1$ 降维卷积。
- **ResNet (2015, 152 层)** [He et al., 2015]：残差连接，横扫 ILSVRC & COCO 2015 所有第一名。
- **SENet (2017, 152 层)**：引入通道注意力 Squeeze-and-Excitation。

> **核心推导：为什么 VGG 要用堆叠的 $3\times 3$ 卷积替代单个大卷积核（如 $7\times 7$）？**  
> 假设输入与输出通道数均为 $C$，步长 stride $= 1$：
> 1. **等效感受野 (Effective Receptive Field)**：第一层 $3\times 3$ 每个像素看输入 $3\times 3$；第二层 $3\times 3$ 看第一层 $3\times 3$，对应输入 $(3 + 2) \times (3 + 2) = 5\times 5$；第三层 $3\times 3$ 对应输入 $(5 + 2) \times (5 + 2) = 7\times 7$。即 **3 层 $3\times 3$ 卷积与 1 层 $7\times 7$ 卷积具有完全相同的有效感受野**（一般地，$L$ 层 $k\times k$ 步长 $1$ 卷积的感受野为 $1 + L(k-1)$）。
> 2. **更多非线性**：3 层卷积夹带 3 次 ReLU 非线性激活，特征判别力更强；1 层 $7\times 7$ 只有 1 次 ReLU。
> 3. **更少参数量与计算量**：3 层 $3\times 3$ 的权重参数量为 $3 \times (3 \times 3 \times C \times C) = 27 C^2$；而 1 层 $7\times 7$ 为 $7 \times 7 \times C \times C = 49 C^2$（参数减少约 $45\%$）。

#### 2.2 退化问题 (Degradation Problem) 与 ResNet 动机
- **反直觉现象**：当在普通“平铺”卷积网络 (Plain Net) 上继续堆叠更深的层数时（例如 56 层对比 20 层），不仅**测试误差 (Test Error)** 变高，连**训练误差 (Training Error)** 也显著高于 20 层网络！
- **关键诊断**：**这不是过拟合 (Overfitting) 导致的！** 若是过拟合，深层网络的训练误差应当更低（甚至接近 0），仅测试误差升高。训练误差升高说明深层网络**极难优化 (Optimization Difficulty)**——连简单的恒等映射都很难通过多层非线性权重学出来。

#### 2.3 ResNet 残差块数学定义与梯度流分析
**核心思想**：既然让堆叠层直接拟合目标映射 $H(x)$ 很困难，不如引入跳跃连接 (Skip Connection / Shortcut)，让卷积层去拟合**残差映射 (Residual Mapping)** $F(x) := H(x) - x$，于是原始目标映射表示为：
$$H(x) = F(x) + x$$
- **恒等映射的易学性**：如果某几层是冗余的，优化器只需将 $F(x)$ 的权重推向 $0$（$F(x) \to 0$），即可轻松实现恒等映射 $H(x) = x$，这比让多层非线性网络直接拟合 $H(x) = x$ 容易得多。
- **梯度直通高速公路 (Gradient Highway)**：设第 $l$ 个残差块满足 $x_{l+1} = x_l + F(x_l, W_l)$（以预激活或忽略外部 ReLU 近似分析）。从深层 $L$ 反向传播到浅层 $l$ 的梯度为：
  $$\frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_L} \frac{\partial x_L}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_L} \left(1 + \frac{\partial}{\partial x_l} \sum_{i=l}^{L-1} F(x_i, W_i)\right)$$
  括号中的恒定项 **$1$** 确保了梯度 $\frac{\partial \mathcal{L}}{\partial x_L}$ 可以**无衰减地直接回传**到任意浅层 $x_l$，即使中间层 $\frac{\partial F}{\partial x_i}$ 很小，总梯度也不会轻易消失！

#### 2.4 ResNet 完整架构规范
1. **残差块结构**：标准 ResNet-18/34 中每个残差块包含两个 $3\times 3$ 卷积层（`Conv 3x3 -> BN -> ReLU -> Conv 3x3 -> BN -> (+ x) -> ReLU`）。
2. **周期性降采样**：每隔若干残差块，将空间分辨率减半（使用 `stride = 2` 的卷积，即 `/2`），同时将通道数（滤波器数量）翻倍（如 $64 \to 128 \to 256 \to 512$），保持每层计算量大致均衡。
   > **边界情况**：当通道数翻倍且空间尺寸减半时，$F(x)$ 与 $x$ 的张量形状不匹配，此时跳跃连接上需加入 $1\times 1$ 卷积（stride 2）或零填充以对齐维度。
3. **Stem 入口层**：起始使用一个大步长卷积层（$7\times 7$ conv, 64, stride 2）接 Pooling 快速降采样。
4. **无重型全连接层**：最后一层卷积之后直接接 **全局平均池化 (Global Average Pooling, GAP)**，仅保留最后一个 `FC-1000` 用于输出分类 logits。理论上可以接受任意空间分辨率的输入图像。

#### 2.5 真题/考点链接
- **Final Exam Part I Q7**：直接考查 $H(x) = F(x) + x$ 的含义、为何能解决退化问题（而非过拟合）、梯度反向传播的“$1+$”直通项。

---

### 3. 优化算法演进 (Optimization Algorithms)

#### 3.1 普通 SGD 的三大病症
1. **病症 #1：高条件数 (Poor Conditioning / High Condition Number)**：损失函数 Hessian 矩阵的最大奇异值与最小奇异值之比极大（等高线呈狭长椭圆）。SGD 沿着陡峭方向剧烈震荡 (Jitter)，沿着平缓方向进展极其缓慢。
2. **病症 #2：局部极小值与鞍点 (Local Minima & Saddle Points)**：在梯度 $\nabla f(x) = 0$ 处，SGD 彻底停滞。**在高维非凸优化中，鞍点（某些方向是极小、某些方向是极大）远比局部极小值常见得多** [Dauphin et al., NIPS 2014]——因为 $D$ 维空间中所有特征值同号（真正的局部极小）的概率呈指数级下降。
3. **病症 #3：Minibatch 梯度噪声**：随机采样的小批量梯度存在方差，导致更新方向摇摆。

#### 3.2 优化器家族数学定义与代码对照

| 优化器 | 核心更新公式 | 物理/几何直觉 |
| :--- | :--- | :--- |
| **SGD** | $x_{t+1} = x_t - \alpha \nabla f(x_t)$ | 仅看当前步梯度，无记忆 |
| **SGD + Momentum**<br>[Sutskever et al., 2013] | $v_{t+1} = \rho v_t + \nabla f(x_t)$<br>$x_{t+1} = x_t - \alpha v_{t+1}$<br>（等价形式：$v_{t+1} = \rho v_t - \alpha \nabla f(x_t),\ x_{t+1} = x_t + v_{t+1}$） | 累积“速度 (velocity)”，$\rho \in \{0.9, 0.99\}$ 为摩擦系数。陡峭震荡方向正负抵消，平缓一致方向加速，且能靠惯性冲过鞍点/平坦区 |
| **AdaGrad**<br>[Duchi et al., 2011] | $G_t = G_{t-1} + g_t \odot g_t$<br>$x_{t+1} = x_t - \frac{\alpha}{\sqrt{G_t} + \varepsilon} \odot g_t$ | 逐参数自适应学习率（$\varepsilon = 10^{-7}$）。陡峭维 $G_t$ 大 $\Rightarrow$ 步长被抑制；平缓维 $G_t$ 小 $\Rightarrow$ 步长相对放大 |
| **RMSProp**<br>[Tieleman & Hinton, 2012] | $s_t = \beta s_{t-1} + (1 - \beta) g_t \odot g_t$<br>$x_{t+1} = x_t - \frac{\alpha}{\sqrt{s_t} + \varepsilon} \odot g_t$ | 用**指数移动平均**替代 AdaGrad 的无限累加，只记住近期梯度平方，解决步长衰减至零的缺陷 |
| **Adam**<br>[Kingma & Ba, 2015] | $m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$<br>$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t \odot g_t$<br>$\hat{m}_t = \frac{m_t}{1 - \beta_1^t},\quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$<br>$x_{t+1} = x_t - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}$ | **Momentum（一阶矩 $m_t$）+ RMSProp（二阶矩 $v_t$）+ 偏差修正 (Bias Correction)**。常用默认超参：$\beta_1 = 0.9,\ \beta_2 = 0.999,\ \alpha = 10^{-3}$ 或 $5\times 10^{-4},\ \varepsilon = 10^{-7}$ |

#### 3.3 关键陷阱与边界分析 (Edge Cases & Pitfalls)
- **AdaGrad 的致命缺陷**：由于 $g_t \odot g_t \ge 0$ 单调非减，随着训练迭代 $t \to \infty$，分母 $\sqrt{G_t}$ 不断增大，**有效步长在非凸深度神经网络中过早衰减至零**，导致训练停滞。
- **Adam 为什么必须做偏差修正 (Bias Correction)？**  
  初始时刻 $m_0 = 0, v_0 = 0$。若不做修正，在 $t=1$ 时（设 $\beta_2 = 0.999$），$v_1 = 0.001 \cdot g_1^2$ 极小！导致分母 $\sqrt{v_1} + \varepsilon$ 极小，第一步会迈出**灾难性的超大步长 (Very Large Step)** 甚至直接发散。通过除以 $(1 - \beta_1^t)$ 和 $(1 - \beta_2^t)$，使得 $\mathbb{E}[\hat{m}_t] \approx \mathbb{E}[g_t],\ \mathbb{E}[\hat{v}_t] \approx \mathbb{E}[g_t^2]$；当 $t$ 很大时 $\beta^t \to 0$，修正因子自动趋近 $1$。

---

### 4. 正则化体系与泛化能力提升 (Regularization & Generalization)

优化器解决的是**训练误差 (Training Error)**，而我们真正关心的是**测试/泛化误差 (Test Error)**（缩小 Train-Test Gap）。

#### 4.1 经典正则化手段
1. **早停 (Early Stopping)**：监控验证集 (Validation Set) 准确率，当验证集性能开始下降时停止训练，或持续训练并始终保存验证集表现最好的模型快照 (Snapshot)。
2. **模型集成 (Model Ensembles)**：独立训练多个模型，测试时对各模型输出的**预测概率分布取平均**，再取 $\arg\max$。通常稳定提升 $1\% \sim 2\%$ 准确率，但推理成本成倍增加。
3. **损失函数正则项 (Weight Penalty)**：$L = L_{\text{data}} + \lambda R(W)$：
   - **L2 正则化（Weight Decay）**：$R(W) = \sum_k \sum_l W_{k,l}^2$，惩罚大权重，倾向于分散权重（平滑）。
   - **L1 正则化**：$R(W) = \sum_k \sum_l |W_{k,l}|$，产生稀疏权重（特征选择）。
   - **Elastic Net**：$R(W) = \sum_k \sum_l \left(\beta W_{k,l}^2 + |W_{k,l}|\right)$。

#### 4.2 Dropout [Srivastava et al., JMLR 2014]
- **直觉与动机 (Why)**：
  1. **防止特征共适应 (Prevents Co-adaptation)**：迫使网络学习冗余表达（不能过度依赖某一个特定特征，如判断“猫”时即使遮住“有耳朵”或“有爪子”，仍能靠“有尾巴”、“毛茸茸”识别）。
  2. **指数级隐式集成 (Implicit Ensemble)**：每次随机丢弃掩码 (Binary Mask) 相当于采样一个共享参数的子网络。一个 $4096$ 维的全连接层共有 $2^{4096} \approx 10^{1233}$ 种掩码（宇宙原子总数仅约 $10^{82}$）。
- **数学推导：训练与测试的期望一致性 (Test-Time Scaling)**：
  考虑讲义中的单神经元例子：输入 $x, y$，权重 $w_1, w_2$，输出激活前值为 $a = w_1 x + w_2 y$。
  - 设每个输入神经元以概率 $p$ 保留（在讲义例子中 $p = \frac{1}{2}$）：
    - **测试阶段**（所有神经元均激活，无丢弃）：输出期望为 $\mathbb{E}_{\text{test}}[a] = w_1 x + w_2 y$。
    - **训练阶段**（4 种掩码等概率 $\frac{1}{4}$ 出现）：
      $$\mathbb{E}_{\text{train}}[a] = \frac{1}{4}(w_1 x + w_2 y) + \frac{1}{4}(w_1 x + 0) + \frac{1}{4}(0 + w_2 y) + \frac{1}{4}(0 + 0) = \frac{1}{2}(w_1 x + w_2 y)$$
  - **结论（标准 Dropout）**：为保证**测试时输出等于训练时输出期望**（$\mathbb{E}_{\text{test}}[a] = \mathbb{E}_{\text{train}}[a]$），测试时必须将神经元输出（或权重）**乘以保留概率 $p_{\text{keep}}$**（讲义中称为 "multiply by dropout probability"，对应 $p = 0.5$）。
- **工程实现：Inverted Dropout（拓展高频考点）**：
  现代框架（PyTorch / TensorFlow）为避免测试阶段做额外乘法，采用 **Inverted Dropout**：在**训练阶段**保留后直接除以 $p_{\text{keep}}$（即乘以 $\frac{1}{p_{\text{keep}}}$），从而**测试阶段无需任何缩放操作**，保持前向代码极简与高效。
- **正则化的统一模式 (Common Pattern)**：
  - **训练期**：注入某种随机性（Dropout 随机掩码、BN 随机 mini-batch 统计量）。
  - **测试期**：通过期望/统计平均消除随机性（Dropout 缩放、BN 使用 Running Mean/Var）。

#### 4.3 数据增强 (Data Augmentation)
核心原则：对输入图像做**保持标签语义不变 (Label-Preserving)** 的随机变换。
- **水平翻转 (Horizontal Flips)**：最常见；注意部分任务（如文字识别、左右方向分类）不可随意翻转。
- **随机裁剪与缩放 (Random Crops and Scales)**：
  - 以 ResNet 为例：**训练期**从 $[256, 480]$ 随机采样短边长度 $L$，等比缩放图像后随机裁剪 $224 \times 224$ 块；**测试期**采用 5 种尺度 $\{224, 256, 384, 480, 640\}$，每种尺度取 10 个裁剪（四角 + 中心 + 各自水平翻转），共 50 个裁剪取平均。
- **颜色抖动 (Color Jitter)**：随机调整亮度、对比度等。
- **几何与光学变换**：平移、旋转、拉伸、剪切 (Shearing)、镜头畸变 (Lens Distortions)。
- **自动数据增强**：如 **AutoAugment** [Cubuk et al., CVPR 2019]，利用强化学习自动搜索最优增强策略组合。

---

### 5. 迁移学习 (Transfer Learning)

#### 5.1 核心思想
训练深度 CNN 需要海量标注数据（如 ImageNet 百万级图像），而实际业务数据集往往较小。由于 CNN 浅层学习通用特征（边缘、纹理、颜色块），深层学习特定语义特征，因此可以先在 ImageNet 上预训练，再迁移到目标任务（$C$ 个类别）：替换最后的 `FC-1000` 为随机初始化的 `FC-C`。

#### 5.2 迁移学习四象限决策矩阵（必背）

| 目标数据集规模 \ 与预训练域相似度 | **非常相似 (Very Similar)** | **非常不同 (Very Different)** |
| :--- | :--- | :--- |
| **数据量极少 (Very Little Data)** | **冻结整个骨干网络**，仅在顶层特征上训练一个**线性分类器** (`FC-C`) | **困境 ("You're in trouble")**：高层特征过于特化于原任务，建议**尝试从网络不同中间阶段 (Different Stages) 提取特征**训练线性分类器 |
| **数据量较多 (Quite a Lot of Data)** | **微调 (Finetune) 少数顶层**，其余浅层冻结 | **微调 (Finetune) 更多层甚至全网** |

- **微调超参数经验法则**：微调预训练权重时，应使用**更小的学习率**（通常为从头训练学习率的 **$1/10$** 是一个极佳起点），以免破坏已学好的通用表征。
- **广泛应用**：目标检测（Fast R-CNN 使用 ImageNet 预训练 CNN）、图像描述（预训练 CNN + word2vec）、视觉-语言联合预训练（VLP，结合目标检测特征与 BERT）。

---

## 本章公式与复杂度速查表

| 概念/模块 | 核心公式 | 关键参数 / 超参 | 适用场景与核心陷阱 |
| :--- | :--- | :--- | :--- |
| **Batch Normalization (训练)** | $\mu_j = \frac{1}{N}\sum x_{i,j},\ \sigma_j^2 = \frac{1}{N}\sum (x_{i,j}-\mu_j)^2$<br>$\hat{x}_{i,j} = \frac{x_{i,j}-\mu_j}{\sqrt{\sigma_j^2+\varepsilon}},\ y_{i,j} = \gamma_j \hat{x}_{i,j} + \beta_j$ | 可学习参数：$2D$（或 $2C$）<br>Running stats：$2D$（或 $2C$） | 插入在 Conv/FC 后、非线性前；Batch Size 极小时统计量不准 |
| **Batch Normalization (测试)** | 使用 $\mu_{\text{run}}, \sigma_{\text{run}}^2$；退化为线性算子 | 无训练参数更新 | 可与前一层 Conv/FC **权重融合**，零推理开销 |
| **VGG $3\times 3$ 堆叠** | $L$ 层 $k\times k$ ($s=1$) 感受野：$1 + L(k-1)$<br>参数对比：$3\times (3^2 C^2) = 27C^2 < 49C^2$ | $3\times 3,\ s=1,\ p=1$ | 相同感受野下参数更少、非线性更强 |
| **ResNet 残差块** | $H(x) = F(x) + x$<br>梯度：$\frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_L}\left(1 + \frac{\partial \sum F}{\partial x_l}\right)$ | 恒等映射（维度不同时用 $1\times 1$ conv 对齐） | 解决**退化问题**（非过拟合），保证百层以上深网可训练 |
| **SGD + Momentum** | $v_{t+1} = \rho v_t + g_t,\ x_{t+1} = x_t - \alpha v_{t+1}$ | $\rho \in \{0.9, 0.99\}$ | 缓解高条件数震荡、冲过鞍点 |
| **AdaGrad** | $G_t = G_{t-1} + g_t^2,\ x_{t+1} = x_t - \frac{\alpha}{\sqrt{G_t}+\varepsilon}g_t$ | $\varepsilon = 10^{-7}$ | 非凸深网中有效步长**单调衰减至零** |
| **RMSProp** | $s_t = \beta s_{t-1} + (1-\beta)g_t^2,\ x_{t+1} = x_t - \frac{\alpha}{\sqrt{s_t}+\varepsilon}g_t$ | $\beta \approx 0.9$ 或 $0.99$ | 指数滑动平均解决 AdaGrad 步长归零问题 |
| **Adam** | $\hat{m}_t = \frac{m_t}{1-\beta_1^t},\ \hat{v}_t = \frac{v_t}{1-\beta_2^t}$<br>$x_{t+1} = x_t - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\varepsilon}$ | $\beta_1=0.9,\ \beta_2=0.999$<br>$\alpha = 10^{-3}$ or $5\times 10^{-4}$ | 必须做偏差修正，否则 $t=1$ 时分母过小导致步长爆炸 |
| **Dropout** | 标准：测试时乘保留概率 $p_{\text{keep}}$<br>Inverted：训练时除以 $p_{\text{keep}}$，测试不缩放 | 常见丢弃率 $0.5$ | 抑制共适应、隐式 $2^N$ 集成；训练/测试期望一致 |

---

## 高难度综合性练习题

### Part I. 单项选择题

**1. 某研究者在 CIFAR-10 数据集上分别训练了一个 20 层的普通卷积网络（Plain-20）和一个 56 层的普通卷积网络（Plain-56），二者均未使用残差连接。实验观察到 Plain-56 的测试集错误率明显高于 Plain-20，同时 Plain-56 的训练集错误率也持续高于 Plain-20。以下关于该现象的诊断与对策，最准确的是：**
A. 这是典型的过拟合现象，应当增大 L2 正则化系数 $\lambda$ 并加入更高比例的 Dropout  
B. 这是典型的梯度爆炸现象，应当将学习率调高 10 倍以跳出局部极小值  
C. 这是深度网络中的退化问题（Degradation Problem），源于深层恒等映射的优化困难，可通过引入残差连接 $H(x) = F(x) + x$ 解决  
D. 这是由于 Plain-56 的感受野过大导致丢失了局部空间信息，应当将 $3\times 3$ 卷积替换为 $1\times 1$ 卷积  

**2. 在使用 Adam 优化器训练卷积神经网络时，若某工程师在代码中**遗漏了偏差修正步骤**（即直接使用未修正的 $m_t$ 和 $v_t$ 代替 $\hat{m}_t$ 和 $\hat{v}_t$），使用默认超参数 $\beta_1 = 0.9, \beta_2 = 0.999, \alpha = 10^{-3}, \varepsilon = 10^{-7}$，且初始化 $m_0 = 0, v_0 = 0$。在训练第 $t = 1$ 步时，最可能发生什么现象？**
A. 由于 $m_1$ 和 $v_1$ 均乘以了 $(1-\beta)$，分子分母相互抵消，第 1 步更新量与有偏差修正时完全相同  
B. 由于 $v_1 = (1-\beta_2)g_1^2 = 0.001 g_1^2$ 远小于真实梯度平方，而 $m_1 = 0.1 g_1$，第 1 步实际步长相对于 $\alpha$ 被放大了约 $\frac{0.1}{\sqrt{0.001}} \approx 3.16$ 倍，极易引发初期震荡甚至发散  
C. 由于 $m_1 = 0.1 g_1$ 过小，第 1 步参数几乎不更新，导致训练陷入初始鞍点  
D. 由于 $\varepsilon = 10^{-7}$ 过大，第 1 步梯度会被 $\varepsilon$ 完全淹没  

**3. 将一个形状为 $N \times C \times H \times W = 32 \times 64 \times 14 \times 14$ 的卷积层输出特征图送入二维批归一化层（BatchNorm2d）。假设所有参数均为 FP32 浮点数，以下关于该 BatchNorm2d 层的可学习参数总量（Learnable Parameters）以及测试阶段算子行为的说法，正确的是：**
A. 可学习参数总量为 $64 \times 14 \times 14 \times 2 = 25088$ 个；测试阶段仍需计算每个输入样本在 $H\times W$ 上的均值与方差  
B. 可学习参数总量为 $64 \times 2 = 128$ 个；测试阶段使用训练期累积的 Running Mean 和 Running Variance，此时 BN 变为逐通道线性算子，可融合进前一层卷积的权重与偏置中  
C. 可学习参数总量为 $32 \times 64 \times 2 = 4096$ 个；测试阶段通过乘以 Batch Size $32$ 来保持期望一致  
D. 可学习参数总量为 $64 \times 2 = 128$ 个；测试阶段必须保留独立的 BN 层，因为其包含非线性归一化操作 $\sqrt{\sigma^2+\varepsilon}$，无法与卷积层融合  

---

### Part II. 多项选择题（不定项，每题 1–4 个正确选项）

**4. 关于 Sigmoid 激活函数与 Batch Normalization (BN) 的关系，下列说法正确的有：**
A. Sigmoid 函数在输入 $|x|$ 较大时导数趋近于 $0$，会导致反向传播时出现梯度饱和并“杀死”梯度  
B. Sigmoid 的输出恒为正值（非零中心），这会导致全连接层中同一输出神经元相连的所有输入权重在单次更新中梯度同号，引发低效的“之”字形优化路径  
C. BN 层将特征归一化到均值 $0$、方差 $1$ 后，能把输入拉回激活函数的非饱和区，同时通过可学习参数 $\gamma, \beta$ 保留了恢复恒等映射的能力  
D. 在网络设计中，BN 层必须严格放置在非线性激活函数（如 ReLU）**之后**，否则无法起到归一化作用  

**5. 关于优化器 SGD+Momentum、AdaGrad、RMSProp 和 Adam，下列说法正确的有：**
A. 在高维非凸损失曲面上，梯度为零的驻点中，鞍点（Saddle Points）出现的概率远高于真正的局部极小值（Local Minima）  
B. SGD+Momentum 的两种常见写法（$v_{t+1} = \rho v_t + g_t,\ x_{t+1} = x_t - \alpha v_{t+1}$ 与 $v_{t+1} = \rho v_t - \alpha g_t,\ x_{t+1} = x_t + v_{t+1}$）在相同初始化 $v_0 = 0$ 下会产生完全相同的参数更新序列 $\{x_t\}$  
C. AdaGrad 在非凸深度网络训练后期容易停滞，是因为其分母中累加了历史所有梯度的平方和，导致有效学习率单调衰减至零  
D. RMSProp 通过引入动量项（一阶矩估计）来加速平缓方向的收敛，从而解决了 AdaGrad 步长衰减的问题  

**6. 关于 Dropout 正则化机制，下列说法正确的有：**
A. Dropout 在训练期间随机将部分神经元置零，可以迫使网络学习冗余的特征表达，防止神经元之间产生过度依赖（Co-adaptation）  
B. 从模型集成视角来看，一个包含 $n$ 个可丢弃神经元的全连接层，Dropout 相当于在指数级数量（$2^n$ 个）权重共享的子网络上进行采样训练  
C. 在标准 Dropout 实现中，若训练时每个神经元以概率 $p_{\text{drop}} = 0.2$ 被丢弃（即保留概率为 $0.8$），则在测试阶段所有神经元均激活时，应将神经元输出乘以 $0.2$ 以保证测试输出等于训练期望  
D. 在现代框架常用的 Inverted Dropout 中，训练阶段对保留的神经元输出除以保留概率 $p_{\text{keep}}$，使得测试阶段无需进行任何缩放操作  

**7. 关于迁移学习（Transfer Learning）与数据增强（Data Augmentation），下列说法正确的有：**
A. 当目标数据集**规模很小**且与 ImageNet **非常相似**时，最佳实践是冻结预训练骨干网络，仅将最后的分类头替换为目标类别数并训练该线性分类器  
B. 当目标数据集**规模很大**且与 ImageNet **差异很大**时，应微调网络中较多的层（甚至全部层），且微调时通常建议使用比从头训练更小的学习率（如 $1/10$）  
C. 当目标数据集**规模很小**且与 ImageNet **差异很大**时，直接微调全网通常最有效；若不微调，则顶层特征已足够通用，无需考虑中间层特征  
D. 在图像分类的数据增强中，水平翻转（Horizontal Flip）对所有视觉任务都是安全有效的（包括手写数字识别如 "6" 与 "9"、左右方向判断以及街景文字识别）  

---

### Part III. 计算与推导题

**8. 【Batch Normalization 前向计算、参数量与推理融合推导】**  
考虑一个 2 维输入特征的 mini-batch（$N = 4, D = 2$），输入矩阵 $X \in \mathbb{R}^{4 \times 2}$ 为：
$$X = \begin{bmatrix} 1 & 10 \\ 3 & 10 \\ 5 & 14 \\ 7 & 14 \end{bmatrix}$$
设 BN 层参数为 $\gamma = [2,\ 0.5]^T$，$\beta = [1,\ -1]^T$，数值稳定项 $\varepsilon = 0$（本题为简化手算设 $\varepsilon=0$）。  
请完成以下计算与推导：  
(1) 分别计算训练阶段第 $1$ 通道和第 $2$ 通道的批均值 $\mu_1, \mu_2$ 与批方差 $\sigma_1^2, \sigma_2^2$；  
(2) 计算经过标准化和仿射变换后的最终输出矩阵 $Y \in \mathbb{R}^{4 \times 2}$；  
(3) 假设某全连接层输出 $z = Wx + b$ 紧接上述 BN 层，且测试阶段累积的全局统计量为 $\mu_{\text{run}} = [4, 12]^T$，$\sigma_{\text{run}}^2 = [5, 4]^T$（仍设 $\varepsilon=0$）。请推导出将 BN 层融合（Fuse）进全连接层后的等效权重 $W_{\text{fused}}$ 与等效偏置 $b_{\text{fused}}$ 的通用表达式（用 $\gamma, \beta, \mu_{\text{run}}, \sigma_{\text{run}}^2, W, b$ 表示）。

**9. 【VGG 感受野/参数量对比与 ResNet 梯度流推导】**  
(1) 在 VGGNet 中，假设输入和输出特征图通道数均为 $C = 256$，所有卷积层步长均为 $1$，且使用保持空间分辨率的 Padding。  
- 请计算：**3 层串联的 $3\times 3$ 卷积**与 **1 层 $7\times 7$ 卷积**相比，两者的等效感受野分别是多少？忽略偏置项，两者的权重参数量分别是多少（用 $C$ 表示并给出具体数值）？参数量减少了百分之多少？  
(2) 考虑一个深度为 $L$ 的简化残差网络（忽略外层 ReLU 激活），第 $i$ 个残差块定义为 $x_{i+1} = x_i + F(x_i, W_i)$。  
- 请利用链式法则推导出损失函数 $\mathcal{L}$ 对任意第 $l$ 层特征 $x_l$（$l < L$）的梯度 $\frac{\partial \mathcal{L}}{\partial x_l}$ 表达式；  
- 对比普通深层网络 $x_{i+1} = F(x_i, W_i)$，解释为什么残差结构能够从根本上缓解深层网络的梯度消失与退化问题。

---

### Part IV. 综合简答与设计题

**10. 【测试阶段行为差异与工程陷阱分析】**  
在训练一个包含卷积层、BatchNorm2d 和 Dropout 的图像分类 CNN 时，某同学在验证/测试脚本中**忘记调用 `model.eval()`**（即模型仍处于 `model.train()` 模式），并且测试集是以 `batch_size = 1` 逐张送入网络的。  
请从 **BatchNorm2d** 和 **Dropout** 两个模块的数学机理出发，详细分析这种错误会导致哪些具体灾难性后果？

**11. 【多场景优化器与正则化系统设计】**  
你正在为一个医疗影像（肺部 CT 结节良恶性二分类）项目设计训练方案，目前只有 $800$ 张带标注的 CT 切片图像（数据量极小，且与 ImageNet 自然图像域差异显著）。  
请结合第 7 周所学内容，回答以下问题：  
(1) **迁移学习策略**：根据迁移学习四象限矩阵，直接微调 ImageNet 预训练 ResNet-50 的全部层有什么风险？你应该如何设计特征提取或微调方案？  
(2) **优化器与超参选择**：若选择微调部分层，你会选择 Adam 还是 SGD+Momentum？学习率相比从头训练应如何调整？  
(3) **数据增强约束**：列举 2 种适用于 CT 影像的数据增强方式，并指出 1 种**绝对不能盲目使用**的数据增强方式（说明原因）。

---

## 参考答案与深度解析

### Part I. 单项选择题解析

**1. 答案：C**  
- **逐项解析**：
  - **A 错**：过拟合的特征是“训练误差极低、测试误差高”（Train-Test Gap 大）。本题中 56 层网络的**训练误差本身就高于 20 层**，说明模型根本没有拟合好训练数据，不是过拟合。增大正则化只会让训练误差更高。
  - **B 错**：题干现象是典型的退化问题，且盲目调高学习率 10 倍通常会导致梯度发散而非解决退化。
  - **C 对**：正如 ResNet [He et al., 2015] 所揭示，普通深层网络难以优化恒等映射（训练误差随深度增加而升高），称为**退化问题 (Degradation Problem)**，通过残差连接 $H(x) = F(x) + x$ 可解决。
  - **D 错**：$1\times 1$ 卷积无法提供空间上下文信息，且感受野大并非训练误差升高的原因。

**2. 答案：B**  
- **逐项解析**：
  - 在 $t=1$ 时，$m_1 = (1-\beta_1) g_1 = 0.1 g_1$，$v_1 = (1-\beta_2) g_1^2 = 0.001 g_1^2$。
  - 若不做偏差修正，忽略极小的 $\varepsilon = 10^{-7}$，更新步长为：
    $$\Delta x_1 = -\alpha \frac{m_1}{\sqrt{v_1}} = -\alpha \frac{0.1 g_1}{\sqrt{0.001} |g_1|} = -\alpha \cdot \frac{0.1}{0.03162} \cdot \text{sign}(g_1) \approx -3.16 \alpha \cdot \text{sign}(g_1)$$
  - 而有偏差修正时，$\hat{m}_1 = g_1,\ \hat{v}_1 = g_1^2$，步长恰好为 $-\alpha \cdot \text{sign}(g_1)$。因此遗漏偏差修正会导致初期步长被放大约 $3.16$ 倍（且当 $\beta_2 = 0.9999$ 时放大更多），引发初期剧烈震荡。故 **B 正确**，A、C、D 均错。

**3. 答案：B**  
- **逐项解析**：
  - BatchNorm2d 针对每个通道 $c \in \{1, \dots, C\}$ 学习一对缩放和平移参数 $(\gamma_c, \beta_c)$，与批大小 $N$ 及空间尺寸 $H \times W$ 无关。因此可学习参数总量为 $64 \times 2 = 128$ 个（另有 $128$ 个非可学习的 running mean / running var 统计量）。
  - 测试阶段使用固定的 running mean 和 running var，BN 退化为逐通道线性变换，可与前层 Conv 融合。因此 **B 正确**，A、C、D 均错。

---

### Part II. 多项选择题解析

**4. 答案：A, B, C**  
- **逐项解析**：
  - **A 对**：Sigmoid 在 $|x|$ 较大时处于平坦饱和区，$\sigma'(x) \approx 0$，导致梯度消失。
  - **B 对**：Sigmoid 输出恒 $>0$，导致 $\frac{\partial L}{\partial w_i} = \frac{\partial L}{\partial y} x_i$ 对所有 $i$ 符号相同，权重只能同增或同减，产生 Zig-Zag 路径。
  - **C 对**：这正是 BN 的核心动机与 $\gamma, \beta$ 的数学意义（当 $\gamma = \sigma, \beta = \mu$ 时恢复 $y = x$）。
  - **D 错**：讲义第 13 页明确指出，BN **通常插入在 Conv/FC 之后、非线性激活函数之前**（虽然部分后续实践也会尝试放在 ReLU 后，但“必须放在之后”的说法完全错误）。

**5. 答案：A, B, C**  
- **逐项解析**：
  - **A 对**：Dauphin et al. (NIPS 2014) 指出高维非凸空间中鞍点远比局部极小值常见。
  - **B 对**：讲义第 47 页明确证明，两种写法仅相差一个常数因子 $\alpha$ 对 $v_t$ 的尺度定义，当 $v_0=0$ 时生成的 $\{x_t\}$ 序列完全等价。
  - **C 对**：AdaGrad 中 $G_t$ 单调累加非负项 $g_t^2$，长期训练后有效学习率趋近于 $0$。
  - **D 错**：RMSProp 解决 AdaGrad 步长归零靠的是**对梯度平方（二阶矩）做指数移动平均**，而不是引入一阶动量项（引入一阶动量项的是 Adam）。

**6. 答案：A, B, D**  
- **逐项解析**：
  - **A 对**、**B 对**：正是 Dropout 的两大理论解释（抑制特征共适应 + 隐式 $2^n$ 集成）。
  - **C 错**：**经典高频陷阱！** 当丢弃概率 $p_{\text{drop}} = 0.2$ 时，神经元在训练中以 **保留概率 $p_{\text{keep}} = 1 - 0.2 = 0.8$** 存活，因此训练期望为 $0.8 \cdot w^T x$。测试时为保证期望一致，应乘以**保留概率 $0.8$**，而非丢弃概率 $0.2$！
  - **D 对**：Inverted Dropout 将 $\frac{1}{p_{\text{keep}}}$ 的缩放提前到训练阶段，测试阶段直接前向传播即可。

**7. 答案：A, B**  
- **逐项解析**：
  - **A 对**、**B 对**：完全符合迁移学习四象限策略及 $1/10$ 学习率经验法则。
  - **C 错**：数据量极小且域差异极大时，微调全网极易严重过拟合；且顶层特征高度特化于 ImageNet 类别，应尝试从**网络不同中间阶段**提取更通用的特征来训练线性分类器。
  - **D 错**：水平翻转会破坏字符语义（如文字识别、手写数字）以及左右方向敏感任务的标签一致性。

---

### Part III. 计算与推导题解析

**8. 解答：**
**(1) 计算批均值与批方差（$N = 4$）**：
- 第 $1$ 通道数据为 $[1, 3, 5, 7]$：
  $$\mu_1 = \frac{1 + 3 + 5 + 7}{4} = 4$$
  $$\sigma_1^2 = \frac{(1-4)^2 + (3-4)^2 + (5-4)^2 + (7-4)^2}{4} = \frac{9 + 1 + 1 + 9}{4} = 5$$
- 第 $2$ 通道数据为 $[10, 10, 14, 14]$：
  $$\mu_2 = \frac{10 + 10 + 14 + 14}{4} = 12$$
  $$\sigma_2^2 = \frac{(10-12)^2 + (10-12)^2 + (14-12)^2 + (14-12)^2}{4} = \frac{4 + 4 + 4 + 4}{4} = 4$$

**(2) 计算输出矩阵 $Y$**：
- 第 $1$ 通道（$\sigma_1 = \sqrt{5}, \gamma_1 = 2, \beta_1 = 1$）：
  $$\hat{x}_{\cdot, 1} = \left[\frac{-3}{\sqrt{5}},\ \frac{-1}{\sqrt{5}},\ \frac{1}{\sqrt{5}},\ \frac{3}{\sqrt{5}}\right]^T$$
  $$y_{\cdot, 1} = 2 \hat{x}_{\cdot, 1} + 1 = \left[1 - \frac{6}{\sqrt{5}},\ 1 - \frac{2}{\sqrt{5}},\ 1 + \frac{2}{\sqrt{5}},\ 1 + \frac{6}{\sqrt{5}}\right]^T$$
  （数值近似：$[-1.683,\ 0.106,\ 1.894,\ 3.683]^T$）
- 第 $2$ 通道（$\sigma_2 = \sqrt{4} = 2, \gamma_2 = 0.5, \beta_2 = -1$）：
  $$\hat{x}_{\cdot, 2} = \left[\frac{-2}{2},\ \frac{-2}{2},\ \frac{2}{2},\ \frac{2}{2}\right]^T = [-1,\ -1,\ 1,\ 1]^T$$
  $$y_{\cdot, 2} = 0.5 \hat{x}_{\cdot, 2} - 1 = [-1.5,\ -1.5,\ -0.5,\ -0.5]^T$$
- 综上，输出矩阵为：
  $$Y = \begin{bmatrix} 1 - \frac{6}{\sqrt{5}} & -1.5 \\ 1 - \frac{2}{\sqrt{5}} & -1.5 \\ 1 + \frac{2}{\sqrt{5}} & -0.5 \\ 1 + \frac{6}{\sqrt{5}} & -0.5 \end{bmatrix}$$

**(3) 测试阶段 BN 与全连接层融合推导**：
设全连接层输出 $z = Wx + b$（其中 $W \in \mathbb{R}^{D \times D_{\text{in}}},\ b \in \mathbb{R}^D$）。测试阶段对第 $j$ 维特征执行 BN（写成逐元素向量形式，令 $s_j = \frac{\gamma_j}{\sqrt{\sigma_{\text{run}, j}^2 + \varepsilon}}$）：
$$y_j = \gamma_j \frac{z_j - \mu_{\text{run}, j}}{\sqrt{\sigma_{\text{run}, j}^2 + \varepsilon}} + \beta_j = s_j (W_{j, :} x + b_j - \mu_{\text{run}, j}) + \beta_j = (s_j W_{j, :}) x + \left[ s_j (b_j - \mu_{\text{run}, j}) + \beta_j \right]$$
因此，令缩放向量 $s = \frac{\gamma}{\sqrt{\sigma_{\text{run}}^2 + \varepsilon}}$（逐元素除法），融合后的等效参数为：
$$W_{\text{fused}} = \text{diag}(s) \cdot W, \qquad b_{\text{fused}} = s \odot (b - \mu_{\text{run}}) + \beta$$

---

**9. 解答：**
**(1) VGG 感受野与参数量对比**：
- **等效感受野**：对于步长为 $1$ 的卷积层，堆叠 $L$ 层 $k\times k$ 卷积的等效感受野为 $1 + L(k - 1)$。因此 $3$ 层 $3\times 3$ 卷积的感受野为 $1 + 3 \times (3 - 1) = 7$，即 **$7\times 7$**，与单层 $7\times 7$ 卷积完全相同。
- **参数量计算（$C = 256$）**：
  - 3 层 $3\times 3$ 卷积：$P_{3\times 3} = 3 \times (3 \times 3 \times C \times C) = 27 C^2 = 27 \times 256^2 = 27 \times 65536 = 1,769,472$。
  - 1 层 $7\times 7$ 卷积：$P_{7\times 7} = 7 \times 7 \times C \times C = 49 C^2 = 49 \times 256^2 = 49 \times 65536 = 3,211,264$。
- **参数量减少比例**：
  $$\frac{49 C^2 - 27 C^2}{49 C^2} = \frac{22}{49} \approx 44.90\%$$

**(2) ResNet 梯度流推导与原理解析**：
- 由前向递推式 $x_{i+1} = x_i + F(x_i, W_i)$，从 $i = l$ 累加到 $L-1$ 可得：
  $$x_L = x_l + \sum_{i=l}^{L-1} F(x_i, W_i)$$
- 根据链式法则，损失函数 $\mathcal{L}$ 对 $x_l$ 的梯度为：
  $$\frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_L} \frac{\partial x_L}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_L} \left( I + \frac{\partial}{\partial x_l} \sum_{i=l}^{L-1} F(x_i, W_i) \right)$$
  （标量形式或逐元素简记为 $\frac{\partial \mathcal{L}}{\partial x_L} \left(1 + \frac{\partial}{\partial x_l}\sum_{i=l}^{L-1} F(x_i, W_i)\right)$）。
- **对比普通网络**：在普通网络 $x_{i+1} = F(x_i, W_i)$ 中，反向传播梯度为连乘形式 $\frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_L} \prod_{i=l}^{L-1} \frac{\partial F(x_i, W_i)}{\partial x_i}$，一旦每层雅可比矩阵奇异值小于 $1$，连乘后梯度呈指数级衰减至零。而在 ResNet 中，由于恒等项 $I$（即 $1$）的存在，梯度 $\frac{\partial \mathcal{L}}{\partial x_L}$ 可以**直接无损地加性回传**到任意浅层 $x_l$，且通常 $\frac{\partial}{\partial x_l}\sum F$ 不会恰好等于 $-1$ 而完全抵消，从而从根本上缓解了梯度消失与深层退化问题。

---

### Part IV. 综合简答与设计题解析

**10. 参考答案（评分要点）：**
忘记调用 `model.eval()` 意味着模型在测试时仍处于训练模式，且当前 `batch_size = 1`：
1. **BatchNorm2d 灾难性失效**：
   - 在训练模式下，BN 不使用全局 Running Mean / Running Variance，而是强行计算当前测试样本的批统计量。
   - 当 `batch_size = 1` 时，对每个通道（若为 FC 层特征，即 $1 \times D$），单个样本的均值等于其自身 $\mu = x$，**批方差 $\sigma^2 = 0$**！导致 $\hat{x} = \frac{x - x}{\sqrt{0 + \varepsilon}} = 0$，所有输入信息被完全抹除，输出恒为常数 $\beta$（若是 Conv 特征图，虽会在 $H\times W$ 上求均值方差，但单张图的空间统计量与训练集全局统计量仍存在剧烈偏移且噪声极大）。
   - 同时，测试样本还会污染 BN 内部累积的 `running_mean` 和 `running_var`（如果未禁用梯度/状态更新）。
2. **Dropout 灾难性失效**：
   - 在训练模式下，Dropout 仍会随机将部分神经元置零（如丢弃 50%），导致每次对同一张测试图片运行推理都会得到**不同的随机预测结果（结果不可复现）**，且单次推理丢失了大量有效特征，模型准确率大幅下降。
   - （若采用标准 Dropout，还会缺少测试期的激活值缩放；若采用 Inverted Dropout，虽然训练期做了放大，但测试期随机丢弃仍会导致输出方差剧增与精度暴跌。）

**11. 参考答案（评分要点）：**
**(1) 迁移学习策略**：
- **全网微调的风险**：$800$ 张图像对于拥有约 $2500$ 万参数的 ResNet-50 来说极其微小，直接微调全部层会导致**严重的过拟合**，同时可能破坏底层已经学好的通用边缘/纹理滤波器。
- **改进方案**：这属于迁移学习四象限中的**“数据量极少 + 域差异很大”**象限。应**冻结骨干网络大部分权重**，由于 ResNet 顶层特征（Stage 4）高度特化于 ImageNet 自然物体，建议从**网络的不同中间阶段（如 Stage 2 / Stage 3）提取特征**（配合全局平均池化）训练线性分类器（如 Logistic Regression / SVM / 单层 FC），或仅解冻极少数高层并配合强正则化进行对比实验。

**(2) 优化器与超参选择**：
- 若进行微调，可使用 **Adam**（如 $\beta_1=0.9, \beta_2=0.999$，对小数据集收敛快、调参稳健）或 **SGD+Momentum**（$\rho=0.9$，配合余弦/阶梯衰减通常泛化略好）。
- **学习率调整**：微调预训练层时，学习率必须显著减小，通常设为从头训练学习率的 **$1/10$**（例如从 $10^{-3}$ 降为 $10^{-4}$ 或 $5\times 10^{-5}$），而新初始化的分类头可使用相对较大的学习率。

**(3) 数据增强约束**：
- **适用增强方式**：
  1. **小角度随机旋转（如 $\pm 15^\circ$）与轻微平移/缩放**：肺结节在 CT 中的方向和位置具有一定旋转不变性，有助于提升泛化。
  2. **轻微亮度/对比度扰动（Color/Intensity Jitter）**：模拟不同 CT 扫描仪或窗宽窗位下的灰度差异（需在合理医学物理范围内）。
- **绝对不能盲目使用的增强方式**：
  - **强颜色抖动（如 Hue 色相随机变换）或大幅度随机裁剪（Random Aggressive Crop）**：CT 为单通道灰度密度图像（Hounsfield Unit），随机色相变换没有物理意义；而大幅度随机裁剪极可能直接把直径仅数毫米的**肺部微小结节裁剪出视野之外**，导致图像变为“健康肺组织”却仍保留“恶性结节”标签，造成致命的**标签噪声 (Label Corruption)**。
