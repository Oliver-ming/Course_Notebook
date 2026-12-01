# 第5周：机器学习基础 (Machine Learning Basis)

- **课程**：HKUST(GZ) AIAA 3201 — Introduction to Computer Vision
- **对应教材**：`PDF/AIAA3201-week5_.pdf`（142页扩展版；第2–35页为第2–4周前置知识回顾，第36–142页为本周核心内容）
- **核心脉络**：从**线性代数运算与矩阵范数**出发 $\rightarrow$ 引入图像分类任务与**非参数化方法（K 近邻, KNN）**及其在原始像素空间上的失败原因 $\rightarrow$ 转向**参数化线性分类器 (Linear Classifier)** $\rightarrow$ 建立两大经典损失函数：**多类支持向量机合页损失 (Multiclass SVM / Hinge Loss)** 与 **Softmax 交叉熵损失 (Cross-Entropy Loss)**，并引入**正则化 (Regularization)** 解决权重不唯一与过拟合问题 $\rightarrow$ 最终通过**梯度下降 (GD / Mini-batch SGD)** 与**计算图反向传播 (Computation Graph & Reverse-Mode Autodiff)** 完成端到端优化。
- **考纲与考点地图 (Exam Mapping)**：
  - **客观题高频考点**：数据集划分（Train / Val / Test 严格隔离与测试集泄露陷阱）、KNN 复杂度与 $L_1/L_2$ 距离性质、SVM 权重缩放与正则化（Occam's Razor / 最大间隔等价性）、Softmax 初始化校验（$\ln C$）、学习率诊断曲线（过大震荡 vs 过小缓慢）。
  - **计算与推导题核心**：给定得分向量手算 Multiclass SVM Loss 与 Softmax Cross-Entropy Loss；交叉熵对 logits 的梯度公式 $\frac{\partial L}{\partial s} = p - y_{\text{one-hot}}$ 及对 $W, b$ 的链式法则；**计算图前向传播与反向传播（含分叉节点梯度累加）**。
  - **期末压轴关联（直击 Final Exam Part II Q7）**：**Cross-Entropy Loss 与 Accuracy 的分离现象（Loss vs. Accuracy）**——为什么训练/验证过程中交叉熵损失上升或波动时，分类准确率可能保持不变甚至上升？本周“损失函数与优化”是理解该真题的直接理论根基。

> [!NOTE]
> **前置知识快速回顾（教材第 2–35 页）**：扩展版讲义前 35 页简要串联了第 2–4 周的传统视觉流水线，作为从手工特征迈向机器学习的桥梁：图像滤波（Box / Gaussian / Sobel / LoG 与 Hybrid Images）$\rightarrow$ Canny 边缘检测（高斯平滑 $\rightarrow$ 梯度 $\rightarrow$ 非极大值抑制 NMS $\rightarrow$ 双阈值 $\rightarrow$ 滞后边缘跟踪）$\rightarrow$ Harris 角点（结构张量特征值与响应 $R = \det(M) - k\,\text{tr}(M)^2$）$\rightarrow$ SIFT（DoG 尺度空间极值、主方向对齐、128 维梯度直方图描述子）$\rightarrow$ 特征匹配（Lowe's Ratio Test $d_1/d_2$ + RANSAC + 8 自由度单应性矩阵 Homography）。

---

## 核心知识精讲

### 1. 线性代数基础 (Linear Algebra Review)

#### 1.1 直觉与动机 (Why)
在计算机视觉中，图像本质上是三维张量（如 $800 \times 600 \times 3$ 的 `[0, 255]` 整数矩阵），特征向量是高维列向量，而线性分类器与神经网络的本质则是张量之间的线性映射（矩阵乘法）与范数约束。掌握向量内积、矩阵乘法维度匹配及矩阵范数，是推导损失函数梯度与反向传播维度对齐的前提。

#### 1.2 数学定义与推导 (Math & Derivation)
1. **向量运算与范数 (Vector Operations & Norms)**：
   - 逐元素运算 (Element-wise)：$\mathbf{c} = \mathbf{a} + \mathbf{b} \iff c_i = a_i + b_i$；Hadamard 积 $\mathbf{c} = \mathbf{a} \odot \mathbf{b} \iff c_i = a_i b_i$。
   - 向量 $L_2$ 范数（欧氏长度）：
     $$\|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^D x_i^2}$$
     满足三角不等式 $\|\mathbf{a} + \mathbf{b}\| \le \|\mathbf{a}\| + \|\mathbf{b}\|$ 与正齐次性 $\|\alpha \mathbf{b}\| = |\alpha| \cdot \|\mathbf{b}\|$。
   - **点积 (Dot Product) 与正交性**：
     $$\mathbf{a} \cdot \mathbf{b} = \mathbf{a}^T \mathbf{b} = \sum_{i=1}^D a_i b_i = \|\mathbf{a}\|_2 \|\mathbf{b}\|_2 \cos\theta$$
     当且仅当 $\mathbf{a}^T \mathbf{b} = 0$ 时（非零向量），两向量**正交 (Orthogonal)**。点积是线性分类器计算“输入特征与类别模板相似度”的核心算子。

2. **矩阵乘法与维度广播 (Matrix Multiplication & Shapes)**：
   - 矩阵-向量乘：$A \in \mathbb{R}^{M \times D}, \mathbf{x} \in \mathbb{R}^{D \times 1} \implies A\mathbf{x} \in \mathbb{R}^{M \times 1}$。
   - 矩阵-矩阵乘：$(A \times B) \text{ matmul } (B \times C) \to (A \times C)$；高维批量矩阵乘：$(A \times B \times C) \text{ matmul } (C \times D) \to (A \times B \times D)$。

3. **矩阵范数 (Matrix Norms)**：
   - **Frobenius 范数**：将矩阵视为展平后的向量求 $L_2$ 范数，是线性模型中 $L_2$ 权重正则化的标准形式：
     $$\|A\|_{\text{Frob}} = \left(\sum_{i,j} A_{ij}^2\right)^{1/2} = \sqrt{\text{tr}(A^T A)}$$
     同样满足 $\|A + B\|_{\text{Frob}} \le \|A\|_{\text{Frob}} + \|B\|_{\text{Frob}}$ 与 $\|aA\|_{\text{Frob}} = |a| \cdot \|A\|_{\text{Frob}}$。
   - 其他常见矩阵范数：诱导 $p$-范数、核范数 (Nuclear Norm，奇异值之和，用于低秩约束)、谱范数 (Spectral Norm，最大奇异值)。

#### 1.3 对比与坑点 (Pitfalls)
- **点积 vs 逐元素乘**：讲义中 $\mathbf{c} = \mathbf{a} \cdot \mathbf{b}$ 在逐元素运算语境下指 $c_i = a_i b_i$（即 `a * b`），而在几何语境下 $\langle \mathbf{a}, \mathbf{b} \rangle = \mathbf{a}^T \mathbf{b}$ 为标量内积（即 `np.dot(a, b)`），做题与写代码时需根据输出维度严格区分。

---

### 2. 图像分类挑战与 K 近邻分类器 (KNN & Data Splitting)

#### 2.1 直觉与动机 (Why)
计算机看到的图像只是像素强度矩阵，直接编写硬编码规则（如“判断是否有猫耳朵”）几乎不可能，原因在于视觉世界的五大核心挑战：
1. **视角变化 (Viewpoint Variation)**：相机轻微移动会导致**所有像素值同时改变**。
2. **背景杂波 (Background Clutter)**：目标与背景纹理/颜色混淆。
3. **光照变化 (Illumination)**：全局亮度或阴影剧烈改变像素分布。
4. **遮挡 (Occlusion)**：目标仅局部可见。
5. **形变 (Deformation)** 与 **类内差异 (Intraclass Variation)**：非刚体姿态变化、同属“猫”但外观迥异。

因此需要**数据驱动 (Data-Driven)** 方法：收集标注数据集 $\rightarrow$ 提取判别特征 $\rightarrow$ 训练分类器 $\rightarrow$ 评估泛化能力。最直观的基线便是**非参数化 (Non-parametric)** 的近邻方法：直接记住所有训练样本，测试时寻找最相似的训练图并复制其标签。

#### 2.2 数学定义与推导 (Math & Derivation)
1. **距离度量 (Distance Metrics)**：设两幅展平后的图像向量为 $I_1, I_2 \in \mathbb{R}^D$：
   - **$L_1$ 距离（曼哈顿距离, Manhattan Distance）**：
     $$d_1(I_1, I_2) = \sum_{p=1}^D |I_1^p - I_2^p|$$
   - **$L_2$ 距离（欧氏距离, Euclidean Distance）**：
     $$d_2(I_1, I_2) = \sqrt{\sum_{p=1}^D (I_1^p - I_2^p)^2}$$
   - **几何性质差异**：$L_1$ 距离依赖于坐标轴方向（旋转坐标系会改变 $d_1$ 值，决策边界呈菱形/折线）；$L_2$ 距离具有**旋转不变性 (Rotation Invariant)**（决策边界在等距意义下呈圆形/分段超平面）。若特征各维度物理意义不同且存在异常值，$L_1$ 更鲁棒；若特征空间各向同性，$L_2$ 更自然。

2. **K 近邻决策规则 (K-Nearest Neighbors)**：
   给定测试样本 $\mathbf{x}_{\text{test}}$，在训练集 $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$ 中找出距离最近的 $K$ 个样本集合 $\mathcal{N}_K(\mathbf{x}_{\text{test}})$，进行多数表决 (Majority Vote)：
   $$\hat{y} = \arg\max_{c \in \{1,\dots,C\}} \sum_{i \in \mathcal{N}_K(\mathbf{x}_{\text{test}})} \mathbb{I}(y_i = c)$$

3. **维数灾难 (Curse of Dimensionality)**：
   若想在 $D$ 维单位超立方体中均匀覆盖样本，每维划分 $m$ 格则需要 $m^D$ 个训练样本（随 $D$ 指数爆炸）。在图像等高维空间（如 CIFAR-10 中 $D = 32 \times 32 \times 3 = 3072$）中：
   - 样本极度稀疏，最近邻与最远邻的距离比趋近于 $1$（距离集中效应），导致距离度量失去判别力。

#### 2.3 算法步骤、超参数与边界情况 (Algorithm & Edge Cases)
- **超参数 (Hyperparameters)**：$K$ 的大小与距离度量（$L_1 / L_2$ / 余弦等）无法从训练数据直接学得，必须人为设定。
  - $K=1$ 时决策边界极度锯齿状，对噪声点过拟合（**在训练集上永远达到 100% 准确率**，除非存在特征完全相同但标签不同的样本）。
  - $K$ 增大可平滑决策边界、抑制噪声，但并非越大越好：当 $K=N$ 时，模型退化为永远预测训练集占比最高的多数类（严重欠拟合）。
  - **边界情况**：多分类下 $K$ 取偶数或类别数 $\ge 3$ 时可能出现**平票 (Tie)**，需定义打破平票的规则（如按距离加权 $1/d$ 或缩小 $K$）。
- **数据集划分黄金法则 (Train / Val / Test Split)**：
  - **错误做法 1**：用训练集选超参数 $\implies$ 永远选出 $K=1$，泛化极差。
  - **错误做法 2**：用测试集选超参数（如讲义第 69 页案例：学生尝试 $k=1,3,\dots,99$、10 种距离、20 种预处理并在测试集上挑出 92% 准确率）$\implies$ **测试集泄露 (Test Set Leakage)**，测试集实质上变成了验证集，92% 不可信！**测试集在整个流程结束前只能触碰一次 (Touch the test set only once!)**。
  - **正确做法**：划分为 `Train / Validation / Test`；当数据集较小时，采用 **$k$-折交叉验证 ($k$-fold Cross-Validation)**（如 5-fold：轮流将 1 折作为验证集、其余作为训练集，取平均验证指标，**Test 集始终独立隔离**）。交叉验证在深度学习中较少使用，因为训练单次模型成本过高。

#### 2.4 对比与权衡 (Trade-offs)：为什么原始像素 KNN 在视觉中几乎不用？
1. **语义相似度 $\neq$ 像素相似度**：讲义第 75 页经典反例——将原图遮挡 (Occluded)、整体平移 1 像素 (Shuffled 1 pixel)、或整体变色 (Recolored)，人类眼中语义完全不变，但像素级 $L_2$ 距离可能完全相等甚至巨大！因此必须先做**特征提取**（如 HoG, LBP, SIFT 或深度特征）。
2. **极度不对称的复杂度**：
   - 训练阶段：只需存储数据，$O(1)$。
   - 测试（推理）阶段：需与全部 $N$ 个 $D$ 维训练样本计算距离，单样本推理复杂度高达 $O(ND)$，内存占用 $O(ND)$。这与实际部署需求（训练慢可接受，**推理必须极快**）完全背道而驰。

---

### 3. 线性分类器与参数化方法 (Linear Classifier)

#### 3.1 直觉与动机 (Why)
与 KNN“死记硬背所有样本”不同，参数化方法 (Parametric Approach) 通过优化目标函数，将整个训练集的信息“压缩提炼”到一组固定大小的参数 $W, \mathbf{b}$ 中。训练完成后即可**丢弃训练图像**，推理时仅需一次矩阵乘法，时间复杂度降至 $O(CD)$，与训练集规模 $N$ 无关。

#### 3.2 数学定义与推导 (Math & Derivation)
1. **模型定义**：给定展平图像向量 $\mathbf{x}_i \in \mathbb{R}^{D \times 1}$（如 CIFAR-10 中 $32\times 32\times 3 = 3072$ 维），定义线性得分函数：
   $$f(\mathbf{x}_i; W, \mathbf{b}) = W\mathbf{x}_i + \mathbf{b}$$
   其中权重矩阵 $W \in \mathbb{R}^{C \times D}$，偏置向量 $\mathbf{b} \in \mathbb{R}^{C \times 1}$，输出 $\mathbf{s} \in \mathbb{R}^{C \times 1}$ 为 $C$ 个类别的未归一化得分 (Logits)。预测类别为 $\hat{y}_i = \arg\max_j s_j$。
2. **偏置技巧 (Bias Trick / Feature Augmentation)**：
   通过在输入向量末尾追加常数 $1$，并将偏置 $\mathbf{b}$ 作为最后一列拼入 $W$：
   $$\tilde{\mathbf{x}}_i = \begin{bmatrix} \mathbf{x}_i \\ 1 \end{bmatrix} \in \mathbb{R}^{(D+1)\times 1}, \quad \tilde{W} = \begin{bmatrix} W & \mathbf{b} \end{bmatrix} \in \mathbb{R}^{C \times (D+1)}$$
   则模型统一写为无偏置形式：$f(\tilde{\mathbf{x}}_i; \tilde{W}) = \tilde{W}\tilde{\mathbf{x}}_i$。
3. **两种几何/视觉解释**：
   - **代数/模板匹配视角**：$W$ 的第 $j$ 行 $\mathbf{w}_j^T$ 可重塑为图像尺寸，代表第 $j$ 类的“视觉模板 (Template)”。得分 $s_j = \mathbf{w}_j^T \mathbf{x} + b_j$ 度量输入与模板的内积相似度。**局限性**：每个类别只能学出一个线性模板（例如无法同时用单一模板匹配朝左和朝右的马）。
   - **几何超平面视角**：每个类别的得分函数对应高维空间中的一个线性超平面，权重 $\mathbf{w}_j$ 是法向量（决定超平面朝向与得分增长方向），$b_j$ 控制截距偏移。线性分类器无法解决**非线性可分**问题（如 XOR 问题、同心圆分布、像素奇偶校验等）。

#### 3.3 坑点 (Pitfalls)
- **Bias Trick 与正则化的隐含耦合**：使用 Bias Trick 后，若直接对 $\tilde{W}$ 整体施加 $L_2$ 正则化，会连带惩罚偏置 $\mathbf{b}$（使模型偏好输出零均值偏移）。在工程实践中，通常**只对权重 $W$ 做正则化，不对 $\mathbf{b}$ 做正则化**。

---

### 4. 多类支持向量机损失与正则化 (Multiclass SVM Loss & Regularization)

#### 4.1 直觉与动机 (Why)
仅预测正确（即 $s_{y_i} > s_j$）是不够的。如讲义第 89 页所示，得分 `[5.0, 5.0, 4.9]` 与 `[1.5, 1.0, 1.0]`（假设正确类为第 1 类）虽然都“勉强或刚好”把正确类排在前列，但前者几乎没有安全间隔，输入微扰就会导致误分类。Multiclass SVM Loss 要求正确类别的得分不仅要高于错误类别，还要**至少高出一个安全间隔 (Margin) $\Delta$**（通常取 $\Delta = 1$）。

#### 4.2 数学定义与推导 (Math & Derivation)
1. **单样本合页损失 (Hinge Loss)**：
   设样本 $\mathbf{x}_i$ 的真实标签为 $y_i$，模型输出得分为 $\mathbf{s} = f(\mathbf{x}_i; W) \in \mathbb{R}^C$，则 Multiclass SVM Loss 定义为：
   $$L_i = \sum_{j \neq y_i} \max(0, s_j - s_{y_i} + \Delta)$$
   讲义中取 $\Delta = 1$：
   - 若 $s_{y_i} \ge s_j + 1$（即正确类领先错误类至少 1 个单位），该项损失为 $0$；
   - 否则产生线性惩罚 $s_j - s_{y_i} + 1 > 0$。
   全数据集平均数据损失为 $L_{\text{data}} = \frac{1}{N}\sum_{i=1}^N L_i$。

2. **权重不唯一性与放大陷阱 (Non-uniqueness of $W$)**：
   假设存在权重 $W$ 使得所有样本损失 $L_i = 0$（即对所有 $j \neq y_i$ 均有 $\mathbf{w}_{y_i}^T \mathbf{x}_i - \mathbf{w}_j^T \mathbf{x}_i \ge 1$）。此时将 $W$ 整体放大 $n > 1$ 倍（$W' = nW$），则：
   $$\max(0, n\mathbf{w}_j^T \mathbf{x}_i - n\mathbf{w}_{y_i}^T \mathbf{x}_i + 1) = n \max\left(0, \mathbf{w}_j^T \mathbf{x}_i - \mathbf{w}_{y_i}^T \mathbf{x}_i + \frac{1}{n}\right) = 0$$
   因此 $nW$ 同样使数据损失为 $0$！最优解不唯一，且当 $n$ 增大时，等效于对原始尺度下的 margin 要求缩水为 $1/n$（或者权重过大导致对单个特征噪声极度敏感，易过拟合）。

3. **正则化 (Regularization)**：
   为打破权重缩放的不唯一性并贯彻**奥卡姆剃刀原理 (Occam's Razor)**（在同样能解释数据的模型中选择最简单的），在目标函数中加入正则化项：
   $$L(W) = \underbrace{\frac{1}{N} \sum_{i=1}^N L_i(f(\mathbf{x}_i; W), y_i)}_{\text{Data Loss（拟合训练数据）}} + \underbrace{\lambda R(W)}_{\text{Regularization（模型复杂度偏好）}}$$
   - **$L_2$ 正则化（权重衰减, Weight Decay）**：$R(W) = \|W\|_{\text{Frob}}^2 = \sum_k \sum_l W_{k,l}^2$。
     - **最大间隔等价性**：由于几何间隔 $\propto \frac{1}{\|W\|_2}$，最小化 $\|W\|_2^2$ 在数学上等价于**最大化分类间隔 (Maximum Margin)**。
     - **权重分散效应**：$L_2$ 惩罚大权重，倾向于将权重均匀分散到多个输入特征上（例如向量 $[0.25, 0.25, 0.25, 0.25]$ 的 $L_2$ 平方和为 $0.25$，远小于 $[1, 0, 0, 0]$ 的 $1.0$），避免过度依赖单一噪声像素。
   - **$L_1$ 正则化**：$R(W) = \sum_k \sum_l |W_{k,l}|$，倾向于产生**稀疏权重矩阵 (Sparse Weights)**（大量权重精确为 $0$，起到特征选择作用）。
   - 其他现代正则化技术（讲义第 111 页）：Dropout、Batch Normalization、Mixup。

#### 4.3 边界情况与计算细节 (Edge Cases)
- **初始化校验**：当 $W \approx 0$ 时，所有类别得分 $s_j \approx 0$，则每项 $\max(0, 0 - 0 + 1) = 1$，故单样本 SVM 初始损失约为 **$C - 1$**（例如 10 分类任务初始 Loss $\approx 9$）。
- **代码实现坑点**：向量化计算 `margins = np.maximum(0, scores - scores[y] + 1)` 时，**必须显式将 `margins[y] = 0`**，否则会把 $j = y_i$ 的那一项（值为 $1$）误计入总损失！
- **单样本损失范围**：$L_i \in [0, +\infty)$。一旦所有错误类都被压制到 $s_{y_i} - 1$ 以下，损失直接饱和为 $0$，模型**不再有动力**继续拉开差距。

---

### 5. Softmax 分类器与交叉熵损失 (Softmax & Cross-Entropy Loss)

#### 5.1 直觉与动机 (Why)
Multiclass SVM 输出的得分仅具有相对排序意义，**缺乏概率可解释性**（无法直接回答“模型有 87% 的把握认为这是一辆车”）。Softmax 分类器（即多类逻辑回归, Multinomial Logistic Regression）通过指数归一化将任意实数得分映射为合法的概率分布，并用信息论中的交叉熵衡量预测分布与真实分布的差异。

#### 5.2 数学定义与推导 (Math & Derivation)
1. **Softmax 函数**：将得分向量 $\mathbf{s} \in \mathbb{R}^C$ 映射为概率分布 $\mathbf{p} \in (0, 1)^C$：
   $$p_k = P(Y = k \mid X = \mathbf{x}_i) = \frac{e^{s_k}}{\sum_{j=1}^C e^{s_j}}$$
   - 指数 $\exp(\cdot)$ 保证非负性（$>0$）；归一化分母保证 $\sum_{k=1}^C p_k = 1$。
2. **交叉熵损失 (Cross-Entropy Loss)**：
   真实标签分布 $\mathbf{q}$ 为 One-hot 向量（仅在真实类 $y_i$ 处 $q_{y_i} = 1$，其余为 $0$），则单样本交叉熵损失（等价于负对数似然, NLL）为：
   $$L_i = -\sum_{k=1}^C q_k \log p_k = -\log p_{y_i} = -\log\left(\frac{e^{s_{y_i}}}{\sum_{j=1}^C e^{s_j}}\right) = -s_{y_i} + \log \sum_{j=1}^C e^{s_j}$$
   > [!IMPORTANT]
   > **对数底数提醒**：讲义第 117 页对比图中使用了常用对数 $\log_{10}$（$-\log_{10}(0.353) \approx 0.452$）；而现代深度学习框架（PyTorch `nn.CrossEntropyLoss`、TensorFlow）与标准求导公式一律使用**自然对数 $\ln$**（$-\ln(0.353) \approx 1.041$）。考试计算时若无特别说明，**默认使用自然对数 $\ln$**（因为 $(\ln x)' = 1/x$ 无额外常数因子 $\ln 10$）。

3. **交叉熵对得分 $\mathbf{s}$ 的梯度推导（必背核心结论！）**：
   对第 $k$ 个类别的得分 $s_k$ 求偏导：
   $$\frac{\partial L_i}{\partial s_k} = -\mathbb{I}(k = y_i) + \frac{e^{s_k}}{\sum_{j=1}^C e^{s_j}} = p_k - q_k$$
   写成向量形式极其优雅：
   $$\frac{\partial L_i}{\partial \mathbf{s}} = \mathbf{p} - \mathbf{y}_{\text{one-hot}}$$
   结合线性层 $\mathbf{s} = W\mathbf{x}_i + \mathbf{b}$，立即得到（若含 $L_2$ 正则 $\lambda \|W\|_F^2$）：
   $$\frac{\partial L_i}{\partial W} = (\mathbf{p} - \mathbf{y}_{\text{one-hot}})\mathbf{x}_i^T + 2\lambda W, \qquad \frac{\partial L_i}{\partial \mathbf{b}} = \mathbf{p} - \mathbf{y}_{\text{one-hot}}$$

4. **极值与初始化调试校验 (Sanity Check)**：
   - **理论下界与上界**：$L_i \in (0, +\infty)$。当 $s_{y_i} \to +\infty$（且其余得分有限）时，$p_{y_i} \to 1 \implies L_i \to 0$（注意：**在有限权重下永远无法精确达到 $0$**）；当 $p_{y_i} \to 0$ 时，$L_i \to +\infty$。
   - **初始化校验 ($W \approx 0$)**：所有类别得分 $s_j \approx 0$，预测概率呈均匀分布 $p_k = \frac{1}{C}$，则初始损失为：
     $$L_{\text{init}} = -\ln\left(\frac{1}{C}\right) = \ln C$$
     当 $C=10$ 时，使用自然对数 $L_{\text{init}} = \ln 10 \approx 2.3026$（若用 $\log_{10}$ 则为 $1.0$，讲义第 116 页写了 `log 10 ≈ 2.3` 即自然对数 $\ln 10$）。训练前若初始损失远偏离 $\ln C$，说明初始化或标签编码有 Bug！

#### 5.3 对比与权衡：Multiclass SVM vs. Softmax

| 维度 | Multiclass SVM (Hinge Loss) | Softmax (Cross-Entropy Loss) |
| :--- | :--- | :--- |
| **输出解释** | 仅表示类别间相对得分高低 | 归一化概率分布 $p_k \in (0,1), \sum p_k = 1$ |
| **优化行为（饱和性）** | 一旦 $s_{y_i} \ge s_j + 1$，梯度**精确为 0**，不再优化该样本（关注 Margin 内样本） | 永远试图将 $p_{y_i}$ 推向 $1$（$s_{y_i} \to +\infty, s_{j\neq y_i} \to -\infty$），**永不饱和** |
| **对得分微扰的敏感度** | 对已满足 Margin 的样本微扰不敏感 | 任何得分变化都会改变概率分布与损失值 |
| **初始损失 ($W \approx 0$)** | $C - 1$ | $\ln C$ |
| **数值稳定性隐患** | 无指数运算，数值极稳定 | 直接算 $e^{s_k}$ 易上溢 (`inf`)，需用 **Log-Sum-Exp 技巧**：减去 $\max_j s_j$ |

#### 5.4 真题/考点链接（直击 Final Exam Part II Q7：Loss vs. Accuracy）
> [!IMPORTANT]
> **核心考点：为什么 Cross-Entropy Loss 与 Classification Accuracy 并不总是同步变化？**
> 1. **离散阶跃 vs. 连续敏感**：Accuracy 只关心 $\arg\max_j s_j$ 是否等于 $y_i$（0/1 阶跃函数），只要正确类得分排第一，置信度是 $0.35$（如三分类 $[0.35, 0.33, 0.32]$）还是 $0.99$，Accuracy 完全相同；而 Cross-Entropy Loss $= -\ln p_{y_i}$ 对概率置信度连续且呈**对数爆炸式敏感**。
> 2. **典型背离场景**：
>    - **场景 A（Loss 下降但 Accuracy 不变）**：模型对原本已经预测正确的样本进一步提高置信度（如 $p_{y_i}$ 从 $0.51 \to 0.90$），或错误样本的错误程度减轻但尚未翻盘，此时 Loss 显著下降，Accuracy 不变。
>    - **场景 B（Accuracy 上升或不变，但验证集 Loss 上升——过拟合早期信号）**：在过拟合初期，模型在多数样本上仍能维持正确分类（甚至略微多对几个边界样本，使 Accuracy 持平或微升），但对**少数极度自信的错分样本**给出了极低的真实类概率（如 $p_{y_i} = 10^{-5} \implies -\ln p_{y_i} \approx 11.51$），少数样本的巨大惩罚拉高了整个数据集的平均 Cross-Entropy Loss！

---

### 6. 优化、梯度下降与随机梯度下降 (Optimization, GD & SGD)

#### 6.1 直觉与动机 (Why)
随机搜索 (Random Search) 在 CIFAR-10 线性分类器上仅能达到约 15.5% 的准确率（盲人摸象）。我们需要利用损失函数的局部几何信息——**梯度 (Gradient)**，沿着函数下降最快的方向（负梯度方向）迭代更新参数。

#### 6.2 数学定义与推导 (Math & Derivation)
1. **梯度定义**：在多元函数 $L(\mathbf{w})$ 中，梯度 $\nabla_{\mathbf{w}} L = \left[\frac{\partial L}{\partial w_1}, \dots, \frac{\partial L}{\partial w_P}\right]^T$ 指向**函数值增长最快**的方向，其模长 $\|\nabla_{\mathbf{w}} L\|_2$ 为该方向上的最大斜率。
2. **数值梯度 vs. 解析梯度**：
   - **数值梯度 (Numerical Gradient)**：利用有限差分近似：
     $$\frac{\partial f(x)}{\partial x} \approx \frac{f(x + h) - f(x)}{h} \quad (\text{前向差分}) \qquad \text{或} \qquad \frac{f(x + h) - f(x - h)}{2h} \quad (\text{中心差分，精度更高 } O(h^2))$$
     **缺点**：(1) 极慢——每求一个参数的偏导都需要至少 1 次（中心差分 2 次）完整前向传播，若参数量为 $P$，总复杂度为 $O(P)$ 次前向传播；(2) 只是近似值，且对超参数 $h$ 敏感（$h$ 过大截断误差大，$h$ 过小浮点数舍入误差大）。**用途**：仅用于验证解析梯度实现是否正确的**梯度检验 (Gradient Check)**。
   - **解析梯度 (Analytic Gradient)**：利用微积分链式法则直接推导精确表达式，通过一次反向传播即可同时算出所有 $P$ 个参数的梯度，速度快且精确。

3. **梯度下降更新规则与手推案例**：
   - 通用更新公式（$\eta$ 或 $\lambda$ 为学习率 / Step Size）：
     $$W \leftarrow W - \eta \nabla_W L(W)$$
   - **SVM Hinge Loss 梯度（讲义第 123 页）**：
     对于单样本 $L_i = \sum_{j \neq y_i} \max(0, \mathbf{w}_j^T \mathbf{x}_i - \mathbf{w}_{y_i}^T \mathbf{x}_i + 1)$：
     - 当 $\mathbf{w}_j^T \mathbf{x}_i - \mathbf{w}_{y_i}^T \mathbf{x}_i + 1 \le 0$ 时，该项损失与梯度均为 $0$；
     - 当 $\mathbf{w}_j^T \mathbf{x}_i - \mathbf{w}_{y_i}^T \mathbf{x}_i + 1 > 0$ 时，对错误类权重梯度 $\frac{\partial L_i}{\partial \mathbf{w}_j} = \mathbf{x}_i$，对正确类权重则累加 $-\mathbf{x}_i$：
       $$\frac{\partial L_i}{\partial \mathbf{w}_{y_i}} = -\left(\sum_{j \neq y_i} \mathbb{I}(\mathbf{w}_j^T \mathbf{x}_i - \mathbf{w}_{y_i}^T \mathbf{x}_i + 1 > 0)\right) \mathbf{x}_i$$
   - **线性回归 MSE 损失（讲义第 124–130 页）**：$L = \frac{1}{n}\sum_{i=1}^n (y_i - (mx_i + c))^2$，则 $\frac{\partial L}{\partial c} = \frac{-2}{n}\sum_{i=1}^n (y_i - \bar{y}_i)$，$\frac{\partial L}{\partial m} = \frac{-2}{n}\sum_{i=1}^n x_i(y_i - \bar{y}_i)$。

4. **随机梯度下降 (Mini-batch SGD)**：
   当训练集规模 $N$ 极大（如 ImageNet $N \approx 1.2 \times 10^6$）时，计算全量梯度 $\frac{1}{N}\sum_{i=1}^N \nabla_W L_i$ 成本过高。Mini-batch SGD 每次随机采样一小批样本 $B$（如 $B = 32, 64, 128, 256$）来近似真实梯度：
   $$W \leftarrow W - \eta \frac{1}{B} \sum_{i \in \mathcal{B}} \nabla_W L_i(W)$$
   - **无偏估计**：$\mathbb{E}_{\mathcal{B}}[\hat{g}] = \nabla_W L(W)$，估计方差与 $\frac{1}{B}$ 成正比。
   - **Batch Size $B$ 的权衡**：$B$ 太小导致梯度噪声大、GPU 并行利用率低；$B$ 太大则单步内存占用高、泛化性可能下降（容易落入尖锐极小值）。

#### 6.3 训练曲线诊断 (Diagnosing Training, 讲义第 132 页)
- **学习率过小 ($\eta$ too small)**：损失曲线几乎呈线性缓慢下降，收敛极慢。
- **学习率过大 ($\eta$ too large)**：损失剧烈震荡甚至发散（`NaN`），因为步子迈得太大反复跨过谷底。
- **学习率合理**：损失初期快速下降，随后平滑趋于稳定收敛。

---

### 7. 计算图与反向传播 (Computation Graph & Backpropagation)

#### 7.1 直觉与动机 (Why)
对于深度神经网络（成百上千层复合函数），手工推导解析梯度不仅极易出错，而且不具备模块化复用性。将任意复杂函数拆解为基本运算（Primitive Operations）构成的**有向无环图 (DAG)**，即可通过**自动微分 (Autodiff)** 自动计算梯度。

#### 7.2 数学定义与推导 (Math & Derivation)
1. **链式法则与反向模式自动微分 (Reverse-Mode Autodiff / Reverse Accumulation)**：
   设标量损失 $z$ 通过中间变量由参数 $\mathbf{w}$ 计算得到。正向传播 (Forward Pass) 按拓扑序计算各节点值并**缓存中间结果**；反向传播 (Backward Pass) 从输出节点 $\frac{\partial z}{\partial z} = 1$ 出发，沿相反拓扑序逐节点传递梯度：
   $$\underbrace{\frac{\partial z}{\partial u}}_{\text{传递到输入端的梯度}} = \underbrace{\frac{\partial z}{\partial v}}_{\text{上游梯度 (Upstream Gradient)}} \cdot \underbrace{\frac{\partial v}{\partial u}}_{\text{局部梯度 (Local Gradient)}}$$

2. **讲义案例精析与勘误（讲义第 134–139 页）**：
   考虑二次损失计算图：$z = (\langle \mathbf{x}, \mathbf{w} \rangle - y)^2$，拆解为：
   - $a = \langle \mathbf{x}, \mathbf{w} \rangle = \mathbf{x}^T \mathbf{w}$
   - $b = a - y$
   - $z = b^2$
   **正向传播**：依次计算并存储 $a, b, z$。
   **反向传播**：
   - $\frac{\partial z}{\partial b} = 2b$（直接读取前向缓存的 $b$）
   - $\frac{\partial z}{\partial a} = \frac{\partial z}{\partial b} \frac{\partial b}{\partial a} = 2b \cdot 1 = 2b$
   - 对参数 $\mathbf{w}$ 与输入 $\mathbf{x}$ 的梯度（假设 $\mathbf{x}, \mathbf{w}$ 为列向量，梯度与原变量同形）：
     $$\frac{\partial z}{\partial \mathbf{w}} = \frac{\partial z}{\partial a} \frac{\partial a}{\partial \mathbf{w}} = 2b\,\mathbf{x}, \qquad \frac{\partial z}{\partial \mathbf{x}} = \frac{\partial z}{\partial a} \frac{\partial a}{\partial \mathbf{x}} = 2b\,\mathbf{w}$$
   > [!WARNING]
   > **讲义第 139 页原图笔误勘误**：原讲义第 139 页底部将 $\frac{\partial z}{\partial \mathbf{w}}$ 误写成了 $\frac{\partial z}{\partial a}\frac{\partial a}{\partial \mathbf{x}} = \frac{\partial z}{\partial a}\mathbf{w}^T$（混用了对 $\mathbf{w}$ 和对 $\mathbf{x}$ 求导的符号）。**正确结果**：对 $\mathbf{w}$ 求导得 $\frac{\partial z}{\partial a}\mathbf{x}$（或行向量形式 $\frac{\partial z}{\partial a}\mathbf{x}^T$），对 $\mathbf{x}$ 求导才得 $\frac{\partial z}{\partial a}\mathbf{w}$（或 $\frac{\partial z}{\partial a}\mathbf{w}^T$）。考试时可通过**维度/对称性自检**：$a = \mathbf{x}^T\mathbf{w}$ 对 $\mathbf{w}$ 求导必定只含 $\mathbf{x}$！

3. **多分支节点的梯度累加规则 (Multivariable Chain Rule for Fan-out)**：
   若节点 $u$ 在计算图中同时流向多个下游分支 $v_1, v_2, \dots, v_m$，则反向传播时 $u$ 收到的总梯度为各分支传回梯度的**代数和**：
   $$\frac{\partial z}{\partial u} = \sum_{k=1}^m \frac{\partial z}{\partial v_k} \frac{\partial v_k}{\partial u}$$

#### 7.3 对比与权衡：为什么深度学习用 Reverse-Mode 而非 Forward-Mode？
- **Forward-Mode（前向模式）**：从某个输入变量出发，一次计算求出**所有输出**对该单一输入变量的导数。若输入参数有 $P$ 个、输出有 $M$ 个，需运行 $P$ 次前向传播。
- **Reverse-Mode（反向模式）**：从某个输出标量出发，一次反向传播求出**该输出对所有 $P$ 个输入参数**的导数，仅需运行 $M$ 次反向传播。
- **结论**：视觉与深度学习中，损失函数是**单一标量**（$M=1$），而模型参数 $P$ 动辄数百万甚至上百亿（$1 \ll P$），因此 Reverse-Mode 具有压倒性的计算效率优势！代价是必须用显存**缓存前向传播的所有中间激活值**（以空间换时间）。

---

## 本章公式与复杂度速查表

| 概念 / 算法 | 核心数学公式 | 关键性质 / 复杂度 / 初始值 |
| :--- | :--- | :--- |
| **Frobenius 范数** | $\|A\|_{\text{Frob}} = \sqrt{\sum_{i,j} A_{ij}^2}$ | 对应矩阵元素级 $L_2$ 范数；常用于 $L_2$ 权重衰减 |
| **$L_1$ / $L_2$ 距离** | $d_1 = \sum_p \|I_1^p - I_2^p\|,\quad d_2 = \sqrt{\sum_p (I_1^p - I_2^p)^2}$ | $L_2$ 具有旋转不变性；$L_1$ 依赖坐标轴方向 |
| **KNN 复杂度** | $\hat{y} = \arg\max_c \sum_{i \in \mathcal{N}_K} \mathbb{I}(y_i = c)$ | 训练 $O(1)$；单样本测试 **$O(ND)$**；内存 $O(ND)$ |
| **线性分类器 & Bias Trick** | $\mathbf{s} = W\mathbf{x} + \mathbf{b} = \tilde{W}\tilde{\mathbf{x}},\ \tilde{\mathbf{x}}=[\mathbf{x};1]$ | 单样本推理 **$O(CD)$**（与样本数 $N$ 无关） |
| **Multiclass SVM Loss** | $L_i = \sum_{j \neq y_i} \max(0, s_j - s_{y_i} + 1)$ | $W\approx 0$ 时初始值 **$C-1$**；满足 Margin 后梯度为 $0$ |
| **Softmax Cross-Entropy** | $L_i = -\ln\left(\frac{e^{s_{y_i}}}{\sum_j e^{s_j}}\right) = -s_{y_i} + \ln\sum_j e^{s_j}$ | $W\approx 0$ 时初始值 **$\ln C$**（$C=10$ 时 $\approx 2.30$）；永不饱和 |
| **Softmax 解析梯度** | $\frac{\partial L_i}{\partial \mathbf{s}} = \mathbf{p} - \mathbf{y}_{\text{one-hot}},\ \frac{\partial L_i}{\partial W} = (\mathbf{p} - \mathbf{y}_{\text{oh}})\mathbf{x}_i^T$ | 若含 $\lambda \|W\|_F^2$ 正则，需加 $+2\lambda W$ |
| **Mini-batch SGD** | $W \leftarrow W - \frac{\eta}{B}\sum_{i\in \mathcal{B}} \nabla_W L_i(W)$ | 梯度估计方差 $\propto 1/B$；单步复杂度独立于总样本数 $N$ |
| **数值 vs. 反向传播** | $\frac{\partial f}{\partial x_k} \approx \frac{f(\mathbf{x}+h\mathbf{e}_k)-f(\mathbf{x}-h\mathbf{e}_k)}{2h}$ | 数值梯度需 $O(P)$ 次前向传播；Reverse-mode 仅需 $1$ 次反向传播 |

---

## 高难度综合性练习题

### Part I. 单项选择题

**Q1.** 在一次 CIFAR-10 图像分类实验中，某同学在原始像素空间上测试 K 近邻 (KNN) 分类器。他将官方提供的 50,000 张训练图像全部作为训练集，直接在 10,000 张测试图像上依次尝试了 $K \in \{1, 3, 5, \dots, 99\}$、$L_1$ 与 $L_2$ 两种距离度量以及 5 种像素归一化预处理（共计 500 组配置），最终挑选出在测试集上准确率最高的配置（41.2%）并写入实验报告。关于该实验流程与 KNN 特性的说法，**最准确**的是：
A. 若改用 5 折交叉验证在 50,000 张训练图像上搜索这 500 组配置，则最终在测试集上测得的准确率同样会低于 41.2%，因此交叉验证不如直接在测试集上搜索有效。
B. 该实验报告中的 41.2% 准确率存在**测试集泄露 (Test Set Leakage)**，测试集实质上被当成了验证集，导致模型对未知新数据的泛化性能被乐观高估。
C. 如果将 $K=1$ 应用于训练集自身进行评估，准确率必定严格小于 100%，因为原始像素空间存在维数灾难。
D. 为加快推理速度，可将 50,000 张训练图像替换为一个线性分类器 $W \in \mathbb{R}^{10 \times 3072}$，这相当于在保持训练时间 $O(1)$ 的同时将测试时间降至 $O(CD)$。

**Q2.** 设线性分类器 $f(\mathbf{x}; W) = W\mathbf{x}$（无偏置项）在二分类或多分类数据集上已经找到一组权重 $W_0$，使得**不含正则化项**的 Multiclass SVM 数据损失 $L_{\text{data}}(W_0) = 0$。现将权重整体放大为 $W_1 = 3W_0$。下列说法**正确**的是：
A. 对于 Multiclass SVM，$L_{\text{data}}(W_1) > 0$，因为权重放大破坏了原有分类边界。
B. 对于 Multiclass SVM，$L_{\text{data}}(W_1)$ 仍然等于 $0$；但若换成 Softmax Cross-Entropy Loss，随着放大倍数 $n \to +\infty$，其数据损失 $L_{\text{CE}}(nW_0)$ 将严格等于 $0$。
C. 对于 Multiclass SVM，$L_{\text{data}}(W_1) = 0$ 依然成立；但若在目标函数中加入 $L_2$ 正则化项 $\lambda \|W\|_F^2$（$\lambda > 0$），则 $W_1$ 的总损失严格大于 $W_0$ 的总损失，从而打破解的不唯一性。
D. 在无正则化项的 Softmax 分类器中，若所有训练样本线性可分，则存在唯一的有限权重矩阵 $W^*$ 使交叉熵数据损失达到最小值 $0$。

**Q3.** （关联 Final Exam Part II Q7）在训练一个 10 分类的 Softmax 线性/深度分类器时，观察到第 15 至第 30 个 Epoch 期间，**验证集准确率 (Validation Accuracy) 从 78.2% 缓慢上升至 79.0%，但验证集交叉熵损失 (Validation Cross-Entropy Loss) 却从 0.65 持续上升至 0.92**。下列对这一现象的解释，**最合理**的是：
A. 这是不可能出现的现象，因为交叉熵损失是准确率的严格单调递减函数，损失上升必然导致准确率下降。
B. 交叉熵损失对正确类别的预测概率呈对数敏感：模型可能已经开始对训练集过拟合，虽然在多数临界样本上勉强翻盘使准确率微升，但对少数预测错误的样本给出了极高的错误置信度（即 $p_{y_i} \to 0$），导致 $-\ln p_{y_i}$ 急剧增大并拉高平均损失。
C. 验证集在计算交叉熵损失时使用了 $L_2$ 正则化项而准确率没有，权重衰减导致损失上升。
D. 此时一定发生了梯度爆炸，需要立即将学习率调大 10 倍以跳出局部极小值。

---

### Part II. 多项选择题（不定项，1–4 个正确选项）

**Q4.** 关于图像分类中的 K 近邻 (KNN) 与距离度量，下列哪些说法是**正确**的？
A. 在二维及高维特征空间中，$L_2$ 欧氏距离具有旋转不变性，而 $L_1$ 曼哈顿距离的数值会随坐标轴的旋转而改变。
B. 当图像维度 $D$ 极高时，由于维数灾难，均匀分布在高维空间中的样本点之间的最近距离与最远距离之比趋近于 $1$，距离度量的区分能力急剧退化。
C. 若将一幅猫的图像整体向右平移 2 个像素（边缘补零），人类视觉认为类别完全不变，但像素级 $L_1$ 和 $L_2$ 距离均可能发生剧烈跳变。
D. 随着超参数 $K$ 从 $1$ 增大到训练集样本总数 $N$，KNN 分类器的决策边界会变得越来越平滑，且其在验证集上的准确率必定单调递增。

**Q5.** 关于线性分类器、Bias Trick 与正则化，下列哪些说法是**正确**的？
A. 线性分类器为每个类别学习一个权重向量（模板），因此单层线性分类器无法在原始空间中完美解决诸如“同一类别包含两种截然不同视角/颜色（多模态分布）”或 XOR 类型的非线性可分问题。
B. 使用 Bias Trick 将 $\mathbf{x} \in \mathbb{R}^D$ 增广为 $[\mathbf{x}; 1] \in \mathbb{R}^{D+1}$ 并把 $\mathbf{b}$ 并入 $\tilde{W}$ 后，若直接对 $\tilde{W}$ 施加 $L_2$ 正则化，会额外对偏置项 $\mathbf{b}$ 进行惩罚。
C. 在权重矩阵 $W$ 接近全零初始化时，对于 $C$ 分类问题，Multiclass SVM 的初始数据损失约为 $C - 1$，而 Softmax Cross-Entropy 的初始数据损失约为 $\ln C$（自然对数）。
D. 与 $L_2$ 正则化相比，$L_1$ 正则化更倾向于产生各分量大小均匀、非零元素稠密的权重向量。

**Q6.** 关于梯度计算与随机梯度下降 (Mini-batch SGD)，下列哪些说法是**正确**的？
A. 假设模型有 $P = 10^7$ 个参数，使用中心有限差分法计算一次完整梯度向量需要约 $2 \times 10^7$ 次前向传播，因此数值梯度仅用于梯度检验 (Gradient Check)，不用于实际训练。
B. 在数值梯度公式 $\frac{f(x+h)-f(x)}{h}$ 中，步长 $h$ 越小精度一定越高，理论上取 $h = 10^{-30}$ 可以彻底消除所有误差。
C. Mini-batch SGD 每次随机抽取 $B$ 个样本计算梯度均值，它是全数据集真实梯度的无偏估计，且批次大小 $B$ 越大，单步梯度估计的方差越小。
D. 若训练过程中 Loss 曲线不仅没有稳定下降，反而在高位剧烈震荡甚至发散，最常见的原因之一是学习率 $\eta$ 设置过大。

**Q7.** 关于计算图 (Computation Graph) 与自动微分 (Autodiff)，下列哪些说法是**正确**的？
A. 反向模式自动微分 (Reverse-Mode Autodiff) 只需要一次前向传播和一次反向传播，即可求出标量损失 $L$ 对模型中所有 $P$ 个参数的偏导数，其时间复杂度与前向传播同阶，远优于前向模式在 $P \gg 1$ 时的 $O(P)$ 倍开销。
B. 在反向传播过程中，如果计算图中的某个中间节点 $u$ 将其输出同时分叉传递给两个下游操作 $v_1$ 和 $v_2$（即 fan-out = 2），则在反向传播到达节点 $u$ 时，需要将来自 $v_1$ 和 $v_2$ 的梯度**相乘**。
C. 反向模式自动微分需要在前向传播时将各中间节点的激活值保存在内存中，因此相比仅做推理 (Inference)，训练阶段通常需要消耗显著更多的显存。
D. 对于线性点积节点 $a = \mathbf{x}^T \mathbf{w}$（$\mathbf{x}, \mathbf{w} \in \mathbb{R}^D$）及上游梯度 $\frac{\partial z}{\partial a} \in \mathbb{R}$，其反向传播传回给 $\mathbf{w}$ 的梯度为 $\frac{\partial z}{\partial a}\mathbf{x}$，传回给 $\mathbf{x}$ 的梯度为 $\frac{\partial z}{\partial a}\mathbf{w}$。

---

### Part III. 计算与推导题

**Q8. （Multiclass SVM、Softmax 损失与解析梯度计算）**
考虑一个 3 分类线性分类器 $f(\mathbf{x}; W, \mathbf{b}) = W\mathbf{x} + \mathbf{b}$，当前参数与单个训练样本 $(\mathbf{x}, y)$ 如下（类别下标从 $0$ 开始，$y = 1$ 代表第 2 类）：
$$W = \begin{bmatrix} 1.0 & -1.0 \\ 0.5 & 1.5 \\ -0.5 & 0.5 \end{bmatrix}, \quad \mathbf{b} = \begin{bmatrix} 1.0 \\ -0.5 \\ -0.5 \end{bmatrix}, \quad \mathbf{x} = \begin{bmatrix} 2.0 \\ 1.0 \end{bmatrix}, \quad y = 1$$
目标函数采用**仅对权重 $W$ 施加 $L_2$ 正则化**的形式：$L = L_{\text{data}} + \lambda \sum_{j,k} W_{jk}^2$，其中正则化系数 $\lambda = 0.5$。请完成以下计算与推导（对数一律使用**自然对数 $\ln$**，中间数值保留 4 位小数）：
1. 计算该样本的类别得分向量 $\mathbf{s} = [s_0, s_1, s_2]^T$ 与正则化惩罚项 $\lambda \|W\|_F^2$；
2. 计算含正则化项的 **Multiclass SVM 总损失** $L_{\text{SVM}}$（Margin $\Delta = 1$）；
3. 计算含正则化项的 **Softmax Cross-Entropy 总损失** $L_{\text{CE}}$（已知 $e^2 \approx 7.3891,\ e^{-1} \approx 0.3679$）；
4. 推导出 $L_{\text{CE}}$ 对得分向量 $\mathbf{s}$、权重矩阵 $W$ 以及偏置 $\mathbf{b}$ 的解析梯度表达式，并代入上述数值求出 $\frac{\partial L_{\text{CE}}}{\partial \mathbf{s}}$、$\frac{\partial L_{\text{CE}}}{\partial W}$ 和 $\frac{\partial L_{\text{CE}}}{\partial \mathbf{b}}$。

**Q9. （含分叉节点与 Sigmoid 的计算图前向与反向传播）**
考虑标量输出函数：
$$f(x, w_1, w_2) = \left( w_1 x + \sigma(w_2 x) \right)^2$$
其中 $\sigma(u) = \frac{1}{1 + e^{-u}}$ 为 Sigmoid 激活函数，已知其导数性质 $\sigma'(u) = \sigma(u)(1 - \sigma(u))$。令输入与参数为：$x = 1.0,\ w_1 = 2.0,\ w_2 = 0.0$。
1. 将该函数拆解为基本运算节点（如 $u_1 = w_1 x,\ u_2 = w_2 x,\ s = \sigma(u_2),\ v = u_1 + s,\ f = v^2$），写出完整的**前向传播**各节点数值；
2. 写出**反向传播**过程中每一步的局部梯度与上游梯度乘积，并**特别标明分叉节点 $x$ 处的梯度累加公式**，最终求出 $\frac{\partial f}{\partial w_1}$、$\frac{\partial f}{\partial w_2}$ 和 $\frac{\partial f}{\partial x}$；
3. 若保持 $x = 1.0$ 不变而将 $w_2$ 设为一个极大的正数（如 $w_2 = 20$），$\frac{\partial f}{\partial w_2}$ 会发生什么现象？请从计算图局部梯度的角度解释原因。

---

### Part IV. 综合简答与设计题

**Q10. （训练诊断与 Loss vs. Accuracy 分析 — 对接期末压轴考点）**
在训练图像分类模型时，课程讲义强调“准确率不是优化的直接目标，交叉熵损失才是”，但在实践中经常遇到**交叉熵损失与准确率变化趋势不一致**的情况。请回答：
1. 为什么不能直接将分类准确率 (Accuracy) 作为损失函数进行梯度下降优化？
2. 结合交叉熵公式 $L_i = -\ln p_{y_i}$，从数学上解释：为何在验证集上可能出现“Accuracy 保持不变甚至微升，但 Cross-Entropy Loss 却持续上升”的现象？
3. 当你在验证集监控曲线中观察到上述现象时，应如何诊断模型状态，并列举至少 **3 种** 具体的工程/算法改进措施。

**Q11. （边缘端实时视觉分类器系统设计与权衡）**
假设你需要为校园智慧门禁系统设计一个“实时行人属性分类器”，后端已由预训练模型提取出固定长度的特征向量 $\mathbf{x} \in \mathbb{R}^{512}$。已知训练集规模 $N = 1{,}000{,}000$，类别数 $C = 50$，部署在算力与内存受限的边缘设备上，要求**单张图像分类推理延迟 $< 5\text{ ms}$**，且系统后续需要输出**“预测置信度概率”**以便对低置信度结果触发人工复核。
1. 请从**推理时间复杂度、内存/存储开销、概率输出能力**三个维度，定量或定性地对比 **KNN ($K=5$)**、**线性分类器 (Multiclass SVM)** 与 **线性分类器 (Softmax)**；
2. 给出你的最终选型方案，并说明若该系统部署后发现部分困难样本误判，如何利用正则化与优化策略（如 Mini-batch SGD）进行高效微调。

---

## 参考答案与深度解析

### Part I. 单项选择题解析

**Q1. 答案：B**
- **A 错**：交叉验证是在**训练集内部**划分折叠来挑选超参数，目的是避免污染测试集，而非为了“让准确率更高”；在测试集上挑出的 41.2% 是过拟合测试集的结果，不能代表真实泛化能力。
- **B 对**：讲义第 69 页明确指出，在测试集上反复尝试超参数并挑选最佳结果，会使测试集退化为验证集，造成测试集泄露，报告的准确率不可信（You can only touch the test set once!）。
- **C 错**：$K=1$ 在训练集上评估时，每个训练样本的最近邻就是它自身（距离为 0），只要训练集中不存在“特征完全相同但标签不同”的样本，训练集准确率必定是 **100%**（与维数灾难无关）。
- **D 错**：线性分类器的测试推理时间确实是 $O(CD)$，但线性分类器**需要经过多轮迭代训练**来优化 $W$，训练时间不再是 $O(1)$。

**Q2. 答案：C**
- **A 错**：若 $W_0$ 使 $L_{\text{data}}(W_0)=0$，则对所有 $j\neq y_i$ 有 $s_{y_i} - s_j \ge 1$；放大 $3$ 倍后 $3s_{y_i} - 3s_j \ge 3 \ge 1$，故 $L_{\text{data}}(3W_0)$ 仍为 $0$。
- **B 错**：对于 Softmax 损失 $-\ln\frac{e^{n s_{y_i}}}{\sum_j e^{n s_j}}$，当 $n \to +\infty$ 时其极限趋近于 $0$（因为 $s_{y_i} > s_j$），但对于**任何有限的 $n$**，分母中 $\sum_{j \neq y_i} e^{n s_j} > 0$，故 $p_{y_i} < 1$，交叉熵损失**永远严格大于 $0$**，无法在有限权重下精确等于 $0$。
- **C 对**：$L_{\text{data}}(3W_0) = 0$，但 $L_2$ 正则项变为 $\lambda \|3W_0\|_F^2 = 9\lambda \|W_0\|_F^2 > \lambda \|W_0\|_F^2$（因 $W_0 \neq 0$），总损失严格增大，从而唯一偏好范数更小的最大间隔解。
- **D 错**：如 B 所述，Softmax 损失在有限权重下只能无限趋近 $0$ 而无法达到 $0$，因此不存在使数据损失精确等于 $0$ 的有限权重 $W^*$（无正则时 $\|W\| \to \infty$）。

**Q3. 答案：B**
- **A 错**：交叉熵对概率连续敏感，准确率是离散 $\arg\max$ 计数，两者并非严格单调对应。
- **B 对**：当模型开始过拟合时，它在多数样本上的判别边界微调可能使准确率持平甚至微升，但对少数“错分且过度自信”的样本（如 $p_{y_i} = 10^{-4}$），$-\ln(10^{-4}) \approx 9.21$ 的巨大惩罚会显著拉高验证集平均交叉熵损失。
- **C 错**：评估验证集指标时通常只计算数据损失（即便包含正则项，在过拟合阶段权重范数变化也不足以解释核心机制，且正则项与训练集共享）。
- **D 错**：准确率还在上升说明模型仍在学习特征，并非梯度爆炸（梯度爆炸会导致 Loss 暴增至 NaN 且准确率崩塌至随机猜测 10%）；调大学习率只会加剧震荡或过拟合。

---

### Part II. 多项选择题解析

**Q4. 答案：A, B, C**
- **A 对**：欧氏距离是旋转正交变换下的不变量；$L_1$ 距离随坐标轴旋转而改变。
- **B 对**：高维空间体积集中在超球壳表面，样本稀疏且任意两点间距离趋同（距离集中效应），导致 KNN 失效。
- **C 对**：原始像素位置未对齐时，平移 2 像素会导致对应位置像素值发生大面积错位相减，使得 $L_1/L_2$ 距离激增。
- **D 错**：$K$ 增大确实使决策边界更平滑，但验证集准确率通常呈“先升后降”的倒 U 型（$K$ 过大时发生严重欠拟合，最终退化为全盘预测多数类），不会单调递增。

**Q5. 答案：A, B, C**
- **A 对**：线性分类器为每个类仅学一个超平面/模板，无法拟合多模态类内分布或非线性可分边界（如 XOR）。
- **B 对**：将 $\mathbf{b}$ 拼入 $\tilde{W}$ 后，若直接计算 $\|\tilde{W}\|_F^2 = \|W\|_F^2 + \|\mathbf{b}\|_2^2$，会连带对偏置 $\mathbf{b}$ 施加衰减惩罚。
- **C 对**：$W \approx 0 \implies s_j \approx 0$。SVM 每个错误项 $\max(0, 0-0+1)=1$，共 $C-1$ 项故为 $C-1$；Softmax $p_{y_i}=1/C \implies -\ln(1/C) = \ln C$。
- **D 错**：说反了！$L_1$ 正则化产生**稀疏权重**（大量零元素），而 **$L_2$ 正则化**才倾向于产生各分量大小均匀、分散的稠密权重。

**Q6. 答案：A, C, D**
- **A 对**：中心差分对每个参数需计算 $f(x+h)$ 与 $f(x-h)$ 两次前向传播，共 $2P$ 次，计算代价无法承受，仅用于小批量梯度检验。
- **B 错**：当 $h$ 过小（如 $10^{-30}$）时，在 32 位或 64 位浮点数表示下，$x + h$ 会发生**大数吃小数（精度下溢丢失）**，导致 $f(x+h) - f(x) = 0$，数值梯度直接归零出错！通常 $h$ 取 $10^{-4} \sim 10^{-6}$。
- **C 对**：随机抽样均值 $\mathbb{E}[\frac{1}{B}\sum_{i\in \mathcal{B}} \nabla L_i] = \nabla L$（无偏），且独立同分布采样下样本均值方差为 $\sigma^2/B$，$B$ 越大方差越小。
- **D 对**：讲义第 132 页诊断图明确指出：学习率过大会导致步长跨过极小值并在谷壁间来回震荡甚至发散。

**Q7. 答案：A, C, D**
- **A 对**：Reverse-mode 从标量输出 $L$ 出发，一次反向遍历即可得到对所有 $P$ 个参数的偏导。
- **B 错**：多分支汇聚（fan-out）节点在反向传播时遵循多元链式法则，梯度应当**相加（累加）**，而不是相乘！
- **C 对**：反向传播计算局部梯度（如 $2b$、$x$）需要读取前向传播的中间激活值，因此必须缓存中间结果，占用大量显存。
- **D 对**：$a = \mathbf{x}^T \mathbf{w}$ 分别对 $\mathbf{w}$ 和 $\mathbf{x}$ 求偏导得 $\mathbf{x}$ 和 $\mathbf{w}$，乘以标量上游梯度 $\frac{\partial z}{\partial a}$ 后即得 $\frac{\partial z}{\partial a}\mathbf{x}$ 和 $\frac{\partial z}{\partial a}\mathbf{w}$。

---

### Part III. 计算与推导题解析

**Q8. 解答：**

**(1) 计算得分向量 $\mathbf{s}$ 与正则化项：**
$$\mathbf{s} = W\mathbf{x} + \mathbf{b} = \begin{bmatrix} 1.0 & -1.0 \\ 0.5 & 1.5 \\ -0.5 & 0.5 \end{bmatrix} \begin{bmatrix} 2.0 \\ 1.0 \end{bmatrix} + \begin{bmatrix} 1.0 \\ -0.5 \\ -0.5 \end{bmatrix} = \begin{bmatrix} 1.0 \\ 2.5 \\ -0.5 \end{bmatrix} + \begin{bmatrix} 1.0 \\ -0.5 \\ -0.5 \end{bmatrix} = \begin{bmatrix} 2.0 \\ 2.0 \\ -1.0 \end{bmatrix}$$
正则化项：
$$\|W\|_F^2 = 1.0^2 + (-1.0)^2 + 0.5^2 + 1.5^2 + (-0.5)^2 + 0.5^2 = 1 + 1 + 0.25 + 2.25 + 0.25 + 0.25 = 5.0$$
$$\lambda \|W\|_F^2 = 0.5 \times 5.0 = 2.5$$

**(2) 计算 Multiclass SVM 总损失 $L_{\text{SVM}}$：**
真实类别为 $y = 1$（得分 $s_1 = 2.0$），对 $j \neq 1$ 求合页损失（$\Delta = 1$）：
$$L_{\text{SVM, data}} = \max(0, s_0 - s_1 + 1) + \max(0, s_2 - s_1 + 1) = \max(0, 2.0 - 2.0 + 1) + \max(0, -1.0 - 2.0 + 1) = 1.0 + 0 = 1.0$$
加上正则化项：
$$L_{\text{SVM}} = 1.0 + 2.5 = 3.5$$

**(3) 计算 Softmax Cross-Entropy 总损失 $L_{\text{CE}}$：**
先对得分取指数：
$$e^{\mathbf{s}} = \begin{bmatrix} e^{2.0} \\ e^{2.0} \\ e^{-1.0} \end{bmatrix} \approx \begin{bmatrix} 7.3891 \\ 7.3891 \\ 0.3679 \end{bmatrix}, \qquad \sum_{j=0}^2 e^{s_j} \approx 7.3891 + 7.3891 + 0.3679 = 15.1461$$
归一化概率分布：
$$\mathbf{p} = \frac{e^{\mathbf{s}}}{15.1461} \approx \begin{bmatrix} 0.4879 \\ 0.4879 \\ 0.0243 \end{bmatrix}$$
数据损失与总损失：
$$L_{\text{CE, data}} = -\ln(p_1) \approx -\ln(0.4879) \approx 0.7177$$
$$L_{\text{CE}} = 0.7177 + 2.5 = 3.2177$$

**(4) 解析梯度推导与数值计算：**
由于 $L_{\text{CE}} = -s_y + \ln\left(\sum_{j=0}^2 e^{s_j}\right) + \lambda \sum_{j,k} W_{jk}^2$：
- 对 $\mathbf{s}$ 求导：$\frac{\partial L_{\text{CE}}}{\partial s_k} = -\mathbb{I}(k=y) + \frac{e^{s_k}}{\sum_j e^{s_j}} = p_k - y_k$，即：
  $$\frac{\partial L_{\text{CE}}}{\partial \mathbf{s}} = \mathbf{p} - \mathbf{y}_{\text{one-hot}} = \begin{bmatrix} 0.4879 \\ 0.4879 \\ 0.0243 \end{bmatrix} - \begin{bmatrix} 0 \\ 1 \\ 0 \end{bmatrix} = \begin{bmatrix} 0.4879 \\ -0.5121 \\ 0.0243 \end{bmatrix}$$
- 由链式法则（$\mathbf{s} = W\mathbf{x} + \mathbf{b}$），对 $\mathbf{b}$ 的梯度：
  $$\frac{\partial L_{\text{CE}}}{\partial \mathbf{b}} = \frac{\partial L_{\text{CE}}}{\partial \mathbf{s}} \approx \begin{bmatrix} 0.4879 \\ -0.5121 \\ 0.0243 \end{bmatrix}$$
- 对 $W$ 的梯度（数据项外积 + 正则项导数 $2\lambda W$）：
  $$\frac{\partial L_{\text{CE}}}{\partial W} = \frac{\partial L_{\text{CE}}}{\partial \mathbf{s}} \mathbf{x}^T + 2\lambda W = \begin{bmatrix} 0.4879 \\ -0.5121 \\ 0.0243 \end{bmatrix} \begin{bmatrix} 2.0 & 1.0 \end{bmatrix} + 2(0.5) \begin{bmatrix} 1.0 & -1.0 \\ 0.5 & 1.5 \\ -0.5 & 0.5 \end{bmatrix}$$
  $$= \begin{bmatrix} 0.9757 & 0.4879 \\ -1.0243 & -0.5121 \\ 0.0486 & 0.0243 \end{bmatrix} + \begin{bmatrix} 1.0 & -1.0 \\ 0.5 & 1.5 \\ -0.5 & 0.5 \end{bmatrix} \approx \begin{bmatrix} 1.9757 & -0.5121 \\ -0.5243 & 0.9879 \\ -0.4514 & 0.5243 \end{bmatrix}$$

---

**Q9. 解答：**

**(1) 前向传播计算：**
代入 $x = 1.0,\ w_1 = 2.0,\ w_2 = 0.0$：
1. $u_1 = w_1 \cdot x = 2.0 \times 1.0 = 2.0$
2. $u_2 = w_2 \cdot x = 0.0 \times 1.0 = 0.0$
3. $s = \sigma(u_2) = \frac{1}{1 + e^0} = 0.5$
4. $v = u_1 + s = 2.0 + 0.5 = 2.5$
5. $f = v^2 = 2.5^2 = 6.25$

**(2) 反向传播计算：**
从输出端 $\frac{\partial f}{\partial f} = 1$ 反向递推：
1. $\frac{\partial f}{\partial v} = 2v = 2 \times 2.5 = 5.0$
2. 加法门 $v = u_1 + s$（局部梯度均为 $1$，直接分发上游梯度）：
   $$\frac{\partial f}{\partial u_1} = \frac{\partial f}{\partial v} \cdot 1 = 5.0, \qquad \frac{\partial f}{\partial s} = \frac{\partial f}{\partial v} \cdot 1 = 5.0$$
3. Sigmoid 门 $s = \sigma(u_2)$：
   $$\frac{\partial f}{\partial u_2} = \frac{\partial f}{\partial s} \cdot s(1 - s) = 5.0 \times 0.5 \times (1 - 0.5) = 1.25$$
4. 乘法门 $u_1 = w_1 x$ 与 $u_2 = w_2 x$：
   $$\frac{\partial f}{\partial w_1} = \frac{\partial f}{\partial u_1} \cdot x = 5.0 \times 1.0 = 5.0$$
   $$\frac{\partial f}{\partial w_2} = \frac{\partial f}{\partial u_2} \cdot x = 1.25 \times 1.0 = 1.25$$
5. **分叉节点 $x$ 处的梯度累加**（$x$ 同时流向 $u_1$ 和 $u_2$ 两条分支）：
   $$\frac{\partial f}{\partial x} = \frac{\partial f}{\partial u_1}\frac{\partial u_1}{\partial x} + \frac{\partial f}{\partial u_2}\frac{\partial u_2}{\partial x} = \frac{\partial f}{\partial u_1} w_1 + \frac{\partial f}{\partial u_2} w_2 = 5.0 \times 2.0 + 1.25 \times 0.0 = 10.0$$

**(3) 极端参数下的梯度消失现象：**
当 $x = 1.0, w_2 = 20$ 时，$u_2 = 20$，导致 $s = \sigma(20) \approx 1 - 2.06 \times 10^{-9}$。此时 Sigmoid 门的局部梯度：
$$\frac{\partial s}{\partial u_2} = s(1 - s) \approx 2.06 \times 10^{-9} \approx 0$$
根据链式法则 $\frac{\partial f}{\partial w_2} = \frac{\partial f}{\partial s} \cdot \underbrace{s(1-s)}_{\approx 0} \cdot x \approx 0$，上游梯度在经过 Sigmoid 门时被“杀死”（**梯度消失, Vanishing Gradient**），导致参数 $w_2$ 几乎无法获得更新。

---

### Part IV. 综合简答与设计题解析

**Q10. 解答要点（满分采分点）：**
1. **为何不能直接优化 Accuracy**：
   - Accuracy 本质上是计数函数 $\frac{1}{N}\sum_{i=1}^N \mathbb{I}(\arg\max_j s_j = y_i)$，它在参数空间上是**分段常数（阶跃）函数**，几乎处处导数为 $0$（在分类边界处不可导），无法提供有效的梯度方向来指导梯度下降。
   - 因此需要可微的连续替代损失（Surrogate Loss），如 Hinge Loss 或 Cross-Entropy Loss。
2. **为何出现“Accuracy 不变/微升，但 Cross-Entropy Loss 上升”**：
   - Accuracy 只关心得分排名第一的类别是否正确，对正确类概率 $p_{y_i}$ 的绝对大小不敏感（例如 $p_{y_i}=0.51$ 与 $p_{y_i}=0.99$ 在二分类下准确率贡献完全相同）。
   - Cross-Entropy Loss $L_i = -\ln p_{y_i}$ 对概率置信度呈对数敏感。在过拟合阶段，模型可能对验证集多数简单样本依然保持正确排序（甚至微调翻盘几个临界样本使准确率微升），但对**少数误分类样本给出极度自信的错误预测**（即 $p_{y_i} \to 0$），使得这些少数样本的 $-\ln p_{y_i}$ 急剧暴增，从而拉高全局平均交叉熵损失。
3. **诊断与改进措施（任答 3 条及以上）**：
   - **诊断**：该现象是模型**开始过拟合（且预测置信度校准恶化 / 过度自信）**的典型早期信号。
   - **改进措施**：
     1. **早停 (Early Stopping)**：在验证集 Cross-Entropy Loss 最低点（而非仅仅看 Accuracy）保存最佳模型权重；
     2. **增强正则化**：增大 $L_2$ 权重衰减系数 $\lambda$，或引入 Dropout、Mixup（讲义第 111 页）抑制模型过度自信；
     3. **数据增强 / 扩充数据集**：增加训练样本多样性，降低过拟合风险；
     4. **标签平滑 (Label Smoothing)**（拓展加分项）：将硬标签 $1$ 软化为 $1-\epsilon$，防止模型将 logits 推向无穷大导致过分自信。

**Q11. 解答要点（满分采分点）：**
1. **三类方案多维度对比**：
   - **KNN ($K=5$)**：
     - 推理复杂度：$O(ND) = O(10^6 \times 512) \approx 5.12 \times 10^8$ 次运算/图，在边缘设备上**无法满足 $<5\text{ ms}$ 延迟要求**；
     - 内存开销：需常驻存储 $10^6 \times 512$ 浮点特征矩阵（约 $2\text{ GB}$ 内存），边缘端极易爆内存；
     - 概率输出：仅能给出粗糙的 $K$ 邻域投票比例（如 $0, 0.2, 0.4, \dots$），缺乏平滑校准的概率意义。
   - **线性分类器 (Multiclass SVM)**：
     - 推理复杂度：$O(CD) = O(50 \times 512) = 25{,}600$ 次乘加，边缘端微秒级完成，**轻松满足 $<5\text{ ms}$**；
     - 内存开销：仅需存储 $W \in \mathbb{R}^{50 \times 512}$ 与 $\mathbf{b} \in \mathbb{R}^{50}$（约 $100\text{ KB}$）；
     - 概率输出：**不支持原生概率输出**，得分大小仅反映 Margin 相对关系，无法直接设定概率阈值触发人工复核。
   - **线性分类器 (Softmax)**：
     - 推理复杂度与内存开销：与线性 SVM 完全相同（$O(CD)$、约 $100\text{ KB}$），同样轻松满足 $<5\text{ ms}$；
     - 概率输出：**原生输出归一化概率分布 $\mathbf{p} \in (0,1)^{50}$**，可直接根据 $\max_k p_k < \tau$ 设定置信度阈值触发人工复核。
2. **最终选型与微调策略**：
   - **选型**：选择**线性分类器 (Softmax + Cross-Entropy Loss + $L_2$ 正则化)**。
   - **高效微调**：收集线上困难样本与原训练集混合，采用 **Mini-batch SGD**（如 $B=128$）进行增量微调；通过**验证集**网格搜索调节学习率 $\eta$ 与 $L_2$ 正则系数 $\lambda$（注意绝对不能在测试集上调参），并监控验证集 Loss 曲线诊断 $\eta$ 是否合适及是否过拟合。
