# 第4周：特征提取与匹配 (Features & Matching)

- **课程**：HKUST(GZ) AIAA 3201 — Introduction to Computer Vision
- **对应教材**：`PDF/lecture-week04.pdf`（共 92 页）
- **本章核心脉络**：从上讲边缘检测（Sobel → Canny → 轮廓提取）的局限出发，引出跨视角图像匹配的核心需求——寻找具备**可重复性（Repeatability）**与**可区分性（Distinctiveness）**的不变量（Invariants）；随后依次深入 **Harris 角点检测**（结构张量 $M$、特征值分类与响应函数 $R$）、**SIFT 局部特征**（DoG 尺度空间、Lowe 关键点筛选、主方向对齐与 128 维梯度方向直方图描述子）、**特征匹配与几何一致性过滤**（暴力匹配、KNN + Lowe's Ratio Test、单应性矩阵 Homography 与 RANSAC 随机采样一致性），最后延伸至典型失效场景、ORB 轻量替代方案以及大规模视觉检索中的**词袋模型（Bag of Visual Words, BoW）**。
- **考纲与考点地图（HKUST(GZ) AIAA 3201 Final Exam 映射）**：
  - **Part I Q2**：SIFT 128 维描述子的构建细节（$4\times 4$ 子区域 × 8 个方向 bin、L2 归一化、截断与重归一化）。
  - **Part I Q3**：Lowe's Ratio Test（$d_1 / d_2 < 0.75$）的原理、适用场景与重复纹理过滤机制。
  - **Part II Q4**：Harris 角点检测中结构张量 $M$ 的特征值 $\lambda_1, \lambda_2$ 与响应函数 $R = \det(M) - k \cdot \mathrm{trace}(M)^2$ 对平坦区/边缘/角点的判别逻辑。
  - **Part II Q5**：RANSAC 估计单应性矩阵（Homography，$8$ 个自由度、至少 $4$ 对非共线点、迭代次数公式 $N = \frac{\log(1-P)}{\log(1-w^n)}$）。
  - **Part IV Q3**：手工特征管线（Hand-crafted Feature Pipelines，如 Harris/SIFT + Ratio Test + RANSAC）与深度学习表征（Learned Representations）在不变性、可解释性、数据需求与泛化能力上的系统对比。

---

## 核心知识精讲

### 1. 前情回顾：边缘检测与轮廓提取（Sobel → Canny → Contour）

#### 1.1 直觉与动机（Why）
以“自动数硬币”为引例：人眼可以轻松分辨上万枚硬币，计算机则需要通过图像梯度定位物体边界。然而，单纯使用一阶差分算子（如 **Sobel 算子**）仅能得到水平方向 $G_x$（检测垂直边缘）和垂直方向 $G_y$（检测水平边缘）的梯度响应及梯度幅值 $\sqrt{G_x^2 + G_y^2}$，存在三大缺陷：
1. **边缘过粗（Thick edges）**：响应往往跨越多个像素，缺乏单像素定位精度；
2. **噪声敏感（Noise-sensitive）**：虽优于简单差分，但仍易受高频噪声干扰；
3. **缺乏阈值决策（No thresholding）**：未明确划分哪些像素真正属于边缘。

因此需要一套完整管线将梯度转化为干净、单像素宽且连续的边缘——即 **Canny 边缘检测**，再进一步通过“盲人摸墙”式的边界追踪完成**轮廓提取（Contour Extraction）**。

#### 1.2 数学定义与算法步骤（Canny 五步管线 & 轮廓追踪）
Canny 边缘检测的五步流程：`Image → Smooth → Gradient → NMS → Threshold → Track → Edges`：
1. **高斯平滑（Gaussian Smoothing）**：抑制高频噪声（Week 2 内容）。
2. **梯度计算（Gradient Computation）**：使用 Sobel 算子计算 $G_x, G_y$，进而求得梯度幅值 $M(x,y) = \sqrt{G_x^2 + G_y^2}$ 与梯度方向 $\theta(x,y) = \mathrm{atan2}(G_y, G_x)$。
3. **非极大值抑制（Non-Maximum Suppression, NMS）**：
   - **目标**：将 5–10 像素宽的粗边缘细化为单像素宽的“山脊线（ridge）”。
   - **方向量化**：将连续梯度方向 $\theta$ 量化为 4 个离散方向（见下表），沿梯度方向比较当前像素 $P$ 与其两侧邻居：
     | 角度范围 | 量化方向 | 比较邻居位置 |
     | :--- | :--- | :--- |
     | $-22.5^\circ \sim 22.5^\circ$ | $0^\circ$ | 左（Left）与 右（Right） |
     | $22.5^\circ \sim 67.5^\circ$ | $45^\circ$ | 左上（↖）与 右下（↘） |
     | $67.5^\circ \sim 112.5^\circ$ | $90^\circ$ | 上（Top）与 下（Bottom） |
     | $112.5^\circ \sim 157.5^\circ$ | $135^\circ$ | 右上（↗）与 左下（↙） |
   - **保留规则**：若当前像素梯度幅值 $\ge$ 两个邻居，则保留；否则抑制为 $0$。
4. **双阈值分类（Dual Threshold）**：单阈值存在“阈值过高导致边缘断裂、阈值过低导致大量假边缘噪声”的不可调和矛盾。使用高低双阈值 $T_{high}, T_{low}$ 将像素分为三类：
   - **强边缘（Strong）**：$\ge T_{high}$ → 必定保留，作为种子锚点（anchor）；
   - **弱边缘（Weak）**：$\in [T_{low}, T_{high})$ → 仅当与强边缘连通时保留；
   - **非边缘（Non-edge）**：$< T_{low}$ → 必定丢弃。
5. **滞后边界追踪（Edge Tracking by Hysteresis）**：
   - 从每个强边缘像素（种子）出发，搜索其 **8-邻域（8-connected neighbors）**；
   - 将与强边缘连通的弱边缘提升（promote）为强边缘；
   - 丢弃所有孤立的弱边缘（视为噪声）。

**轮廓提取（Contour Extraction）**：在二值图（前景白、背景黑）中，寻找边界起点并逐像素沿边界追踪直至回到起点（形成一条完整闭合轮廓），对所有边界重复该过程。

#### 1.3 真题/考点链接
- 教材第 19 页随堂测验（Opening Quiz Q1）：滞后追踪（Hysteresis）的核心作用是在保证边缘连续性的同时剔除孤立噪声，而非平滑图像、单像素细化（那是 NMS 的作用）或实现旋转/尺度不变性。

---

### 2. 图像匹配的挑战与局部特征的本质（Matching & Good Features）

#### 2.1 直觉与动机（Why）
给定同一场景在不同视角、不同光照下拍摄的两幅图像，计算机视觉的核心任务之一是**寻找对应点（Finding Correspondences）**。由于像素亮度/颜色会随光照变化，几何位置会随透视变换（Perspective）变化，我们需要寻找在变化下依然保持稳定的**不变量（Invariants）**作为锚点。

#### 2.2 为什么不能用“边缘点”做匹配？——孔径问题（Aperture Problem）
- **平坦区域（Flat region）**：$0$ 个方向有梯度变化，局部化能力（Localisability）极差。
- **边缘（Edge）**：仅在垂直于边缘的 $1$ 个方向上存在明显灰度变化；沿着边缘方向滑动小窗口时，灰度几乎不变，导致**边缘点无法与相邻的边缘点区分开**（即局部窗口下的孔径问题），无法沿边缘精确定位。
- **角点（Corner）**：两条或多条边缘交汇之处，在 **2 个正交方向**上均有剧烈灰度变化，提供了完整的二维位置约束，既能精确定位又能相互区分。

#### 2.3 好特征的两大硬性标准
1. **可重复性（Repeatability）**：在不同视角、光照条件下，同一个物理点都能被稳定地重新检测到。
2. **可区分性（Distinctiveness）**：该特征不会与周围其他点混淆（局部表征具有独特性）。

---

### 3. Harris 角点检测器（Harris Corner Detector）

#### 3.1 直觉与动机（Why）
如何用数学语言精确刻画“角点在任意方向移动窗口都会引起显著灰度变化”？
设在像素 $(x, y)$ 周围取局部窗口 $W$，将窗口微小平移 $(u, v)$，定义灰度变化能量函数 $E(u, v)$：
$$E(u, v) = \sum_{(i, j) \in W} \big[I(i + u, j + v) - I(i, j)\big]^2$$
- 若任意方向 $(u, v)$ 上 $E(u,v)$ 都很小 → 平坦区域；
- 若仅某个方向 $E(u,v)$ 大，而正交方向很小 → 边缘；
- 若所有方向上 $E(u,v)$ 都很大 → 角点。

#### 3.2 数学定义与推导（LaTeX）
**第一步：一阶泰勒展开（First-Order Taylor Expansion）**
对于微小位移 $(u, v)$，将 $I(i+u, j+v)$ 在 $(i, j)$ 处作一阶泰勒近似：
$$I(i+u, j+v) \approx I(i, j) + I_x u + I_y v$$
其中 $I_x = \frac{\partial I}{\partial x}, \; I_y = \frac{\partial I}{\partial y}$ 为图像梯度（通常由 Sobel 算子计算）。代入 $E(u,v)$：
$$E(u, v) \approx \sum_{(i,j)\in W} (I_x u + I_y v)^2 = \sum_{(i,j)\in W} \left(I_x^2 u^2 + 2 I_x I_y u v + I_y^2 v^2\right)$$
整理为二次型矩阵形式：
$$E(u, v) \approx \begin{bmatrix} u & v \end{bmatrix} \underbrace{\left(\sum_{W} \begin{bmatrix} I_x^2 & I_x I_y \\ I_x I_y & I_y^2 \end{bmatrix}\right)}_{M} \begin{bmatrix} u \\ v \end{bmatrix}$$
其中 $M$ 称为**结构张量（Structure Tensor）**（或二阶矩矩阵），捕获了窗口内的梯度能量与方向相关性。

**第二步：正交对角化与特征值意义**
由于 $M$ 是 $2\times 2$ 实对称半正定矩阵，可正交对角化为 $M = Q \Lambda Q^\top$，其中 $\Lambda = \mathrm{diag}(\lambda_1, \lambda_2)$，$Q$ 的列向量为两个正交特征方向。令特征坐标系下的位移 $\begin{bmatrix} u' \\ v' \end{bmatrix} = Q^\top \begin{bmatrix} u \\ v \end{bmatrix}$，则：
$$E(u, v) = \begin{bmatrix} u & v \end{bmatrix} Q \Lambda Q^\top \begin{bmatrix} u \\ v \end{bmatrix} = \lambda_1 (u')^2 + \lambda_2 (v')^2$$
由此可见，**$\lambda_1, \lambda_2$ 直接度量了沿两个主轴方向的灰度变化强度**：
- **平坦区域（Flat）**：$\lambda_1, \lambda_2$ 均很小（$M \approx 0$）；
- **边缘（Edge）**：一个大、一个小（$\lambda_1 \gg \lambda_2 \approx 0$）；
- **角点（Corner）**：$\lambda_1, \lambda_2$ 均很大。

**第三步：避免显式求解特征值——Harris 响应函数 $R$ 与 Vieta 定理证明**
逐像素求解特征方程计算开销过高。令 $M = \begin{bmatrix} a & b \\ b & c \end{bmatrix}$，其中 $a = \sum_W I_x^2, \; b = \sum_W I_x I_y, \; c = \sum_W I_y^2$。特征方程为：
$$\det(M - \lambda I) = (a - \lambda)(c - \lambda) - b^2 = \lambda^2 - (a + c)\lambda + (ac - b^2) = 0$$
同时，以 $\lambda_1, \lambda_2$ 为根的一元二次方程为 $\lambda^2 - (\lambda_1 + \lambda_2)\lambda + \lambda_1 \lambda_2 = 0$。由 **Vieta 定理（韦达定理）** 对比系数：
$$\mathrm{trace}(M) = a + c = \lambda_1 + \lambda_2, \qquad \det(M) = ac - b^2 = \lambda_1 \lambda_2$$
据此定义 **Harris 响应函数（Harris Response Function）**：
$$R = \det(M) - k \cdot \mathrm{trace}(M)^2 = \lambda_1 \lambda_2 - k(\lambda_1 + \lambda_2)^2$$
其中经验常数通常取 $k \in [0.04, 0.06]$。分类判据：
- **角点**：$\lambda_1, \lambda_2$ 均大 → $R \gg 0$；
- **平坦区**：$\lambda_1, \lambda_2$ 均小 → $R \approx 0$；
- **边缘**：$\lambda_1$ 大而 $\lambda_2 \approx 0$ → $R \approx -k \lambda_1^2 < 0$。

#### 3.3 算法步骤、工程后处理与边界情况（Edge Cases）
完整 Harris 管线：
$$\text{Image} \xrightarrow{\text{Sobel}} I_x, I_y \xrightarrow{\text{window sum}} M \xrightarrow{\text{det, trace}} R\text{ map} \xrightarrow{\text{NMS}} \text{local maxima} \xrightarrow{\text{threshold}} \text{candidates} \xrightarrow{\text{minDist}} \text{final corners}$$
工程后处理三大步骤：
1. **非极大值抑制（NMS）**：在局部邻域（如 $3\times 3$ 窗口）内仅保留 $R$ 值最大的像素，消除角点周围的响应扩散，确保每个真实角点仅由单个像素表示。
2. **阈值过滤（Thresholding / Top-K）**：仅保留满足 $R > R_{\max} \times \text{qualityLevel}$ 的候选点（`qualityLevel` 越大，保留角点越少）。
3. **最小距离约束（`minDistance`）保证空间均匀性**：将候选角点按 $R$ 从大到小排序，贪心选取最大者并将其半径 `minDistance` 内的邻近候选全部置 $0$，防止角点在高纹理区扎堆。
- **OpenCV API**：`cv2.cornerHarris(gray, blockSize, ksize, k)` 返回原始响应图 $R$；工程中更推荐 `cv2.goodFeaturesToTrack(gray, maxCorners, qualityLevel, minDistance)`（默认 `qualityLevel=0.01`, `minDistance=8~15`），直接完成阈值与空间均匀性筛选。

#### 3.4 对比与权衡（不变性分析 & Harris 的三大致命缺陷）
- **不变性**：
  - **平移不变性**：梯度与窗口求和均随图像平移而平移 → 具备；
  - **旋转不变性**：图像旋转使 $M$ 发生正交相似变换 $Q^\top M Q$，而 $\det(M), \mathrm{trace}(M)$ 及特征值 $\lambda_1, \lambda_2$ 在旋转下保持不变 → 具备；
  - **尺度不变性**：**不具备！** 固定大小窗口 $W$ 在远景中可能包含整栋建筑（被判为角点），而在近景中只看到一条砖缝（被判为边缘）；
  - **线性光照变化**：对全局加性亮度偏移 $I \to I + c$ 不变（梯度抵消）；对乘性对比度缩放 $I \to \alpha I$，$R$ 会缩放 $\alpha^4$ 倍，若用相对阈值 $R_{\max} \times \text{qualityLevel}$ 则仍可适应，若用固定绝对阈值则会受影响。
- **Harris 的三大致命缺陷（Three Fatal Gaps）**：
  1. 无尺度信息（No scale）；
  2. 无主方向信息（No orientation）；
  3. 无描述子（No descriptor）——仅知道“点在哪里”，无法描述“周围长什么样”，不能直接用于跨图匹配。

#### 3.5 真题/考点链接
- **Final Exam Part II Q4**：直接考查结构张量 $M$ 的特征值计算、$\det(M)/\mathrm{trace}(M)$ 与 $R$ 值符号对平坦区/边缘/角点的判断，以及 $k$ 的取值范围。

---

### 4. 关键点 vs. 描述子 & SIFT（Scale-Invariant Feature Transform）

#### 4.1 核心区分：Where vs. What
- **关键点（Keypoint）**：记录特征“**在哪里**”（位置 $(x, y)$ + 尺度 $\sigma$ + 主方向 $\theta$ + 响应强度），相当于“家庭住址”。
- **描述子（Descriptor）**：用一个向量描述关键点周围图像块的局部外观（“**长什么样**”），相当于“指纹”。

SIFT 针对 Harris 的三大缺陷提出了三大系统性解决方案：
1. **DoG 尺度空间** → 解决**尺度不变性**；
2. **主方向对齐** → 解决**旋转不变性**；
3. **梯度方向直方图 + 128 维归一化描述子** → 解决**光照不变性与特征描述**。

#### 4.2 问题一：尺度不变性 —— DoG 尺度空间与 Lowe 关键点筛选
1. **高斯金字塔与 DoG 构建**：在不同尺度 $\sigma, k\sigma, k^2\sigma, \dots$ 下对图像做高斯模糊得到 $G(x, y, \sigma)$，再将相邻尺度层相减得到**高斯差分（Difference of Gaussians, DoG）**：
   $$D(x, y, \sigma) = G(x, y, k\sigma) - G(x, y, \sigma)$$
2. **3D 尺度空间极值检测（26 邻域检查）**：在 $(x, y, \sigma)$ 三维体积中寻找局部极大值或极小值。一个候选点必须比其**全部 26 个邻居**都大（或都小）：
   - 同一尺度层：$8$ 个空间邻域；
   - 上一尺度层：$9$ 个邻域；
   - 下一尺度层：$9$ 个邻域。
   - **物理意义**：当某斑点（Blob）的尺寸恰好与该尺度 $\sigma$ 的滤波器核匹配时，DoG 响应达到极值。相比 Harris 的角点，DoG 斑点在跨尺度下更稳健。每个关键点记录其自然尺度 $\sigma$，后续描述子采样窗口大小即正比于 $\sigma$。
3. **Lowe 关键点筛子（Lowe's Keypoint Sieve）**：初始检测约 90% 为噪声或不稳定边缘点，需两步过滤：
   - **低对比度过滤**：对于归一化到 $[0, 1]$ 的 8-bit 图像，若极值点响应 $|D(\hat{x})| < 0.03$，视为过弱噪声点直接丢弃。
   - **边缘响应过滤（Hessian 矩阵滤波）**：边缘点虽能成为 DoG 极值，但受孔径问题影响定位极不稳定。计算该点处 DoG 函数的 $2\times 2$ Hessian 矩阵 $H = \begin{bmatrix} D_{xx} & D_{xy} \\ D_{xy} & D_{yy} \end{bmatrix}$，利用主曲率比值进行筛选：
     $$\frac{\mathrm{tr}(H)^2}{\det(H)} < \frac{(r + 1)^2}{r}$$
     通常取 $r = 10$（即 $\frac{(10+1)^2}{10} = 12.1$）。若不等式不成立，说明一个主曲率远大于另一个（属于边缘），予以剔除。**本质上与 Harris 的 $R$ 判据完全一致，只是写成了无量纲比值的形式**（设两曲率为 $\alpha, \beta$ 且 $\alpha = r\beta$，则 $\frac{(\alpha+\beta)^2}{\alpha\beta} = \frac{(r+1)^2}{r}$）。

#### 4.3 问题二：旋转不变性 —— 主方向对齐（Dominant Orientation）
1. 在关键点尺度对应的较大圆形邻域内，统计所有像素的梯度方向直方图：**36 个 bin（每 $10^\circ$ 一个 bin）**，以梯度幅值加权（实际工程中常叠加高斯权重）。
2. 取直方图峰值对应的方向作为该关键点的**主方向（Dominant Orientation）**。
3. 在提取描述子之前，将局部坐标轴旋转以与该主方向对齐——使特征的“上方”始终相对于其自身结构定义，从而彻底消除相机平面旋转的影响。

#### 4.4 问题三：光照不变性 —— 128 维 SIFT 描述子
- **为何不用原始像素或像素差分？** 原始像素值在光照变化下会整体剧变；像素差分虽能消除部分加性偏移，但仍对亮度缩放敏感。**梯度方向**在光照单调变化下保持高度稳定。
- **128 维描述子构建步骤**：
  1. 在已完成尺度归一化与主方向对齐的 **$16 \times 16$** 邻域窗口内，计算每个像素的梯度方向 $\theta = \mathrm{atan2}(I_y, I_x)$ 与梯度幅值 $m = \sqrt{I_x^2 + I_y^2}$。
  2. 将 $16\times 16$ 窗口划分为 **$4 \times 4 = 16$ 个子区域（cells）**，每个 cell 为 $4\times 4$ 像素。
  3. 在每个 cell 内统计 **8 个 bin（每 $45^\circ$ 一个 bin）** 的梯度方向直方图（累加梯度幅值 $m$）。
  4. 将 16 个 cell 的直方图串联，得到 **$16 \times 8 = 128$ 维特征向量**。
  5. **三步归一化（光照鲁棒性核心）**：
     - **L2 归一化**：消除线性对比度变化（乘性增益 $I \to \alpha I$）；
     - **截断（Clip at $0.2$）**：将向量中大于 $0.2$ 的分量截断为 $0.2$，抑制高光饱和或非线性光照变化带来的个别超大梯度主导效应；
     - **再次 L2 归一化**：恢复单位模长，得到最终 128-D SIFT 描述子。

#### 4.5 真题/考点链接
- **Final Exam Part I Q2**：直接考查 SIFT 描述子的维度分解（$4\times 4$ 网格 × 8 方向 = 128 维）及 L2 归一化→截断 $0.2$→再归一化的作用；以及 36-bin 主方向直方图与 26 邻域 3D 极值检测。

---

### 5. 特征匹配、RANSAC 与几何验证

#### 5.1 暴力匹配（Brute-Force Matching）与可扩展性瓶颈
- 将图像 $A$ 中的每个描述子（共 $N$ 个）与图像 $B$ 中的所有描述子（共 $M$ 个）计算距离（如欧氏距离），取最近邻。
- **时间复杂度**：$O(NM)$（若每图 1k 个点，单次匹配需 $10^6$ 次比较）。
- **可扩展性墙（Scalability Wall）**：在图像检索中，若有 $100$ 次查询面对 $10\text{k}$ 张图库图像，比较次数高达 $10^9$ 量级；移动端 AR（30 FPS）无法承受线性扫描，必须依赖亚线性检索结构（如 KD-Tree 或后文的 BoW 倒排索引）。
- **局限**：单纯取最近邻（1-NN）会产生大量误匹配，因为没有对应点的特征也会强行找一个“最像的”邻居。

#### 5.2 KNN + Lowe's Ratio Test（比率测试）
- **做法**：对查询描述子 $q$ 在另一幅图中寻找 **$k=2$ 个最近邻**，设其距离分别为 $d_1$（最近）和 $d_2$（次近），仅当满足以下条件时保留匹配：
  $$\frac{d_1}{d_2} < 0.75 \quad (\text{注：Lowe 原论文统计图中亦常用 } 0.7)$$
- **三种情况分析**：
  1. **正确匹配（Good match）**：$d_1 \ll d_2$，比值接近 $0$ → **保留**；
  2. **重复纹理（Repetitive texture）**：如砖墙、百叶窗，多个相似特征距离相近，$d_1 \approx d_2$，比值接近 $1$ → **丢弃**；
  3. **无真实对应点（No correspondence）**：$d_1, d_2$ 都很大且接近，比值接近 $1$ → **丢弃**。
- **OpenCV 代码**：
  ```python
  bf = cv2.BFMatcher()
  knn_matches = bf.knnMatch(des1, des2, k=2)
  good = [m for m, n in knn_matches if m.distance < 0.75 * n.distance]
  ```
- **真题/考点链接（Final Exam Part I Q3）**：Ratio Test 检验的是“**最优匹配是否显著优于次优匹配**”，它仅在描述子空间逐点独立判断，**不检查任何全局几何一致性**！

#### 5.3 单应性矩阵（Homography）与 RANSAC
由于 Ratio Test 无法排除“局部外观相似但空间位置完全错乱”的离群点（Outliers，如对称建筑的左右窗），必须引入**全局几何约束**：所有正确匹配（Inliers）必须满足同一个全局几何变换。

1. **单应性矩阵（Homography Matrix, $H$）**：
   - 描述**平面场景（planar scene）**或**纯相机旋转（pure camera rotation）**下两幅图像之间的射影变换（Projective Transform）：
     $$\begin{bmatrix} x' \\ y' \\ 1 \end{bmatrix} \sim H \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}, \quad H \in \mathbb{R}^{3\times 3}$$
   - **自由度（DoF）**：$3\times 3$ 矩阵共 $9$ 个元素，由于齐次坐标存在**尺度模糊性（scale ambiguity）**（$H$ 与 $cH$ 表示同一变换），减去 $1$ 个尺度自由度，故 **$H$ 共有 8 个自由度**。
   - **最小采样数**：每对匹配点 $(x, y) \leftrightarrow (x', y')$ 提供 $2$ 个独立线性方程（$x'$ 和 $y'$ 各一个），因此求解 $H$ 至少需要 **$n = 4$ 对非共线（non-collinear）匹配点**（若三点共线则方程退化，无法唯一求解）。

2. **RANSAC 算法流程（Random Sample Consensus）**：
   - **循环 $N$ 次**：
     1. 随机采样 $4$ 对非共线匹配点；
     2. 求解候选单应性矩阵 $H$（最小样本唯一解）；
     3. 计算所有匹配点在 $H$ 下的重投影误差（Reprojection Error），误差小于阈值 $\varepsilon$（如 $5\text{ px}$）的记为内点（Inlier）；
     4. 记录当前 $H$ 的内点数。
   - **循环结束后**：
     5. 选出内点数最多的最佳模型；
     6. **使用全部内点重新拟合（Refinement）** 最终的单应性矩阵 $H$（提高估计精度）。

3. **RANSAC 迭代次数公式推导**：
   设总匹配中内点比例（inlier ratio）为 $w$，每次采样 $n$ 对点（对 Homography 而言 $n=4$）：
   - 单次采样全部 $n$ 个点都是内点的概率为 $w^n$；
   - 单次采样至少包含一个外点（失败）的概率为 $1 - w^n$；
   - 连续 $N$ 次独立采样均失败的概率为 $(1 - w^n)^N$；
   - 至少有一次采样全为内点的置信度 $P$ 为：
     $$P = 1 - (1 - w^n)^N \implies (1 - w^n)^N = 1 - P$$
   两边取对数解出最小迭代次数 $N$：
   $$N = \left\lceil \frac{\log(1 - P)}{\log(1 - w^n)} \right\rceil$$
   - 教材示例（$n=4$，实用值约 98%–99% 置信度）：$w=50\%$ 时约需 $72$ 次；$w=30\%$ 时约需 $468$ 次；$w=20\%$ 时约需 $2498$ 次（毫秒级即可完成，即使 80% 都是错匹配也能稳健恢复 $H$）。

4. **OpenCV 实现与视觉验证**：
   - 估计：`H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)`
   - 验证（Warp + Overlay）：用 `cv2.warpPerspective(img1, H, (w, h))` 将图像 A 变换到图像 B 坐标系，再用 `cv2.addWeighted` 叠加融合，观察对齐效果。

#### 5.4 典型失效场景（Failure Cases）与轻量替代方案（ORB）
- **五大典型失效场景**：
  1. **无纹理区域（Textureless regions）**：如白墙、天空 → 无法检测到角点；
  2. **大面积重复纹理（Repetitive texture）**：如网格窗户、砖墙 → 描述子缺乏区分度；
  3. **大形变/非刚性形变（Large deformation）**：如衣物褶皱、面部表情 → 平面单应性假设失效；
  4. **严重遮挡（Heavy occlusion）**：仅剩极小区域可见 → 内点数量不足；
  5. **极端光照（Extreme lighting）**：过曝高光或死黑阴影 → 梯度信息丢失。
- **ORB（Oriented FAST + Rotated BRIEF, 2011）**：SIFT 的开源免费替代方案，基于 FAST 角点与二进制 BRIEF 描述子，速度比 SIFT 快约 **100 倍**且无专利限制，适合实时移动端应用。

---

### 6. 视觉应用与大规模图像检索（Bag of Visual Words, BoW）

- **典型应用**：全景图拼接（Stitch Panorama）、视觉定位（Localization）。
- **大规模视觉检索——词袋模型（Bag of Visual Words, BoW）三步法**：
  1. **构建词典（Vocabulary Building）**：从海量图像中提取数百万个 SIFT 描述子，运行 **K-Means 聚类**得到 $K$ 个聚类中心（如 $K = 10\text{k}$）。每个中心称为一个**视觉单词（Visual Word）**，全体中心构成**码本（Codebook）**。
  2. **图像编码（Encoding）**：
     - **量化（Quantization）**：将图像中的每个 128-D SIFT 描述子映射到距离最近的视觉单词 ID；
     - **直方图（Histogram）**：统计每个视觉单词出现的频次，将每张图像表示为固定长度的 **$K$ 维向量**，便于快速比较。
  3. **高效检索（Retrieval）**：利用**倒排索引（Inverted Index）**（记录每个视觉单词出现在哪些图像中），在查询时跳过无关图像，避免全库暴力扫描。

---

## 本章公式与复杂度速查表

| 概念 / 算法 | 核心公式 / 判据 | 关键参数 / 维度 | 时间复杂度 / 备注 |
| :--- | :--- | :--- | :--- |
| **Canny NMS** | 沿量化梯度方向比较当前像素与两侧邻居 | $4$ 方向：$0^\circ, 45^\circ, 90^\circ, 135^\circ$ | 单像素细化 |
| **Canny 双阈值** | $\ge T_{high}$ 强边缘；$[T_{low}, T_{high})$ 弱边缘；$< T_{low}$ 丢弃 | 8-邻域滞后追踪 | 兼顾连续性与抗噪 |
| **Harris 能量函数** | $E(u,v) \approx \begin{bmatrix} u & v \end{bmatrix} M \begin{bmatrix} u \\ v \end{bmatrix} = \lambda_1(u')^2 + \lambda_2(v')^2$ | $M = \sum_W \begin{bmatrix} I_x^2 & I_x I_y \\ I_x I_y & I_y^2 \end{bmatrix}$ | 一阶泰勒展开近似 |
| **Harris 响应函数** | $R = \det(M) - k \cdot \mathrm{trace}(M)^2 = \lambda_1\lambda_2 - k(\lambda_1+\lambda_2)^2$ | $k \in [0.04, 0.06]$；$R\gg 0$ 角点，$R<0$ 边缘 | $O(HW)$，无需显式求特征值 |
| **Harris 阈值筛选** | $R > R_{\max} \times \text{qualityLevel}$ | `minDistance` 贪心空间均匀化 | 平移/旋转不变，**尺度不不变** |
| **DoG 尺度空间** | $D(x,y,\sigma) = G(x,y,k\sigma) - G(x,y,\sigma)$ | **26 邻域** 3D 极值（同层 8 + 上 9 + 下 9） | 斑点（Blob）检测 |
| **Lowe 关键点筛选** | 低对比度：$\lvert D(\hat{x})\rvert < 0.03$；边缘：$\frac{\mathrm{tr}(H)^2}{\det(H)} < \frac{(r+1)^2}{r}$ | $r = 10 \implies \text{阈值 } 12.1$ | 过滤约 90% 噪声与边缘 |
| **SIFT 主方向与描述子** | 主方向：36-bin（$10^\circ$/bin）；描述子：$4\times 4$ cells $\times$ 8 bins | **128 维**；L2 归一化→截断 $0.2$→再归一化 | 具尺度、旋转与光照鲁棒性 |
| **暴力匹配** | 遍历 $A$ 中 $N$ 点与 $B$ 中 $M$ 点的特征距离 | — | $O(NM)$（检索存在 $10^9$ 瓶颈） |
| **Lowe's Ratio Test** | $d_1 / d_2 < 0.75$（$k=2$ 最近邻） | 过滤重复纹理与无匹配点 | 逐点独立，无全局几何约束 |
| **2D 单应性矩阵 $H$** | $\begin{bmatrix} x' \\ y' \\ 1 \end{bmatrix} \sim H \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}$ | **$8$ DoF**（$9-1$）；最少 **$4$ 对非共线点** | 适用于平面场景或纯旋转 |
| **RANSAC 迭代次数** | $N = \left\lceil \frac{\log(1-P)}{\log(1-w^n)} \right\rceil$ | $w$：内点率；$n=4$（Homography）；$P$：置信度 | 完成后需用**全部内点**重拟合 |
| **BoW 视觉词袋** | K-Means 聚类（$K$ 个词）→ 量化直方图 → 倒排索引 | 典型词典大小 $K = 10\text{k}$ | 亚线性大规模图像检索 |

---

## 高难度综合性练习题

> 题型与难度严格对标 **HKUST(GZ) AIAA 3201 Final Exam**。

### Part I. 单项选择题（每题只有一个最准确选项）

**1.** 关于 Harris 角点检测与 SIFT 特征检测在不变性与数学性质上的比较，下列说法**完全正确**的是：
A. Harris 角点检测器通过结构张量 $M$ 的特征值判别角点，因此同时具备平移不变性、旋转不变性和尺度不变性。
B. 在 SIFT 的关键点筛选阶段，利用 Hessian 矩阵 $H$ 计算的边缘响应过滤条件 $\frac{\mathrm{tr}(H)^2}{\det(H)} < \frac{(r+1)^2}{r}$ 在数学本质上与 Harris 响应 $R$ 截然不同，因为前者依赖一阶导数而后者依赖二阶导数。
C. 在构建 128 维 SIFT 描述子时，L2 归一化能够抑制线性对比度变化，而随后将分量截断于 $0.2$ 并再次 L2 归一化的操作主要用于增强对非线性光照变化（如高光饱和）的鲁棒性。
D. 若将图像整体乘以常数增益 $\alpha = 2$（即 $I'(x,y) = 2 I(x,y)$），Harris 响应值 $R$ 将变为原来的 $4$ 倍。

**2.** 在使用 SIFT 描述子进行两幅图像的特征匹配时，我们对每个查询描述子执行 `knnMatch(k=2)` 并应用 Lowe's Ratio Test（$\frac{d_1}{d_2} < 0.75$）。下列哪项描述**最准确地**指出了 Ratio Test 的局限性？
A. 当两幅图像之间存在大量重复纹理（如同一栋大楼的百叶窗）时，Ratio Test 会保留过多错误的重复匹配。
B. Ratio Test 能够有效剔除无对应点的孤立特征，但它仅在描述子空间逐点独立评估置信度，无法保证保留下来的匹配对在图像空间满足一致的全局几何变换。
C. 若将阈值从 $0.75$ 提高到 $0.95$，会导致召回率（Recall）下降而精确率（Precision）上升。
D. Ratio Test 必须以已知的单应性矩阵 $H$ 作为先验输入，才能计算第一近邻与第二近邻的距离比值。

**3.** 在基于单应性矩阵（Homography）的 RANSAC 配准管线中，若我们希望在内点比例 $w$ 较低时仍能保持高成功率，下列做法或结论**错误**的是：
A. 每次随机采样的 4 对匹配点必须满足任意 3 点不共线，否则无法唯一确定单应性矩阵 $H$。
B. RANSAC 主循环结束后，应直接输出内点数量最多的那次采样所求得的 $H$ 作为最终结果，不应再用全部内点重新拟合，以免引入噪声。
C. 单应性矩阵 $H$ 虽然有 $9$ 个元素，但由于齐次坐标的尺度等价性，实际只有 $8$ 个自由度。
D. 当场景中存在明显的前景大物体视差（非平面场景且相机发生平移）时，即使匹配点全部正确，单一单应性矩阵 $H$ 也无法完美对齐整幅图像。

---

### Part II. 多项选择题（不定项选择，每题有 1–4 个正确选项，多选、少选、错选均不得分）

**4.** 关于 Canny 边缘检测算法各个阶段的设计动机与边界情况，下列说法正确的有：
A. 在非极大值抑制（NMS）阶段，若某像素的梯度方向 $\theta = 30^\circ$，则应将其梯度幅值与左上角和右下角两个邻居比较（按本讲义量化规则）。
B. 双阈值分类中，若将 $T_{low}$ 设为 $0$ 且 $T_{high}$ 保持不变，则滞后追踪（Hysteresis）会将所有非零弱边缘全部保留，从而使噪声抑制失效。
C. 滞后边界追踪使用 8-邻域搜索从强边缘种子向外生长，这意味着一条断裂的边缘只要中间存在连续的弱边缘像素（幅值 $\in [T_{low}, T_{high})$）就能被重新连接。
D. 即使输入图像存在严重的局部旋转，Canny 边缘检测的 NMS 4 方向量化仍能保证输出完全旋转不变的单像素边缘图。

**5.** 关于 Harris 角点检测的工程实现与数学性质，下列陈述正确的有：
A. 若某像素处的结构张量 $M$ 满足 $\lambda_1 = 500, \lambda_2 = 0.1$，且取 $k = 0.05$，则该点处的 Harris 响应 $R < 0$，应判定为边缘而非角点。
B. 在 `cv2.goodFeaturesToTrack` 中，参数 `minDistance` 通过按 $R$ 从大到小贪心遍历并抑制半径内邻域的方式，确保检测到的角点在空间上分布更均匀。
C. 仅通过将 $k$ 从 $0.04$ 增大到 $0.25$，可以让检测器对“边缘”和“角点”都变得更加宽容，从而大幅增加最终检测到的角点数量。
D. 结构张量 $M$ 本质上是窗口内图像梯度外积 $\nabla I \nabla I^\top$ 的求和，因此对图像做 $180^\circ$ 旋转不会改变该物理点对应的 $R$ 值。

**6.** 关于 SIFT 特征提取的细节，下列说法正确的有：
A. 在 DoG 尺度空间中检测 3D 极值点时，每个候选像素需要与同尺度层 $8$ 个邻居以及相邻上下两层各 $9$ 个邻居（共 $26$ 个邻居）比较。
B. SIFT 在计算关键点主方向时使用的是 $36$ 个 bin（每个 $10^\circ$）的梯度方向直方图，而在构建 128 维描述子时每个子区域使用的是 $8$ 个 bin（每个 $45^\circ$）。
C. 若某候选极值点的 $2\times 2$ Hessian 矩阵 $H$ 满足 $\mathrm{tr}(H) = 12, \det(H) = 10$，在 Lowe 默认阈值 $r = 10$ 下，该点将被判定为边缘响应并被剔除。
D. DoG 尺度空间检测到的极值点本质上是局部角点（Corner），其对尺度的敏感度高于 Harris 角点检测器。

**7.** 关于大规模视觉检索中的词袋模型（Bag of Visual Words, BoW）与特征匹配，下列说法正确的有：
A. 在 BoW 编码阶段，一张包含 $500$ 个 SIFT 特征的图像在拥有 $K = 10,000$ 个视觉单词的码本下，最终会被表示为一个 $10,000$ 维的直方图向量（而非 $500 \times 128$ 维）。
B. 倒排索引（Inverted Index）使得查询图像只需访问包含相同视觉单词的数据库图像，从而突破 $O(NM)$ 暴力扫描的瓶颈。
C. 若直接用未归一化的原始 RGB 像素块替代 SIFT 描述子进行 K-Means 聚类构建 BoW，系统对光照和旋转变化的鲁棒性将显著下降。
D. 在两视图几何匹配中，如果两幅图像之间是纯相机旋转（无平移），即使场景不是平面，它们之间的像素对应关系仍可用单应性矩阵 $H$ 精确描述。

---

### Part III. 计算与推导题（需写出完整推导与计算步骤）

**8.** **（Harris 结构张量与 SIFT Hessian 滤波的统一分析）**
在某图像中提取两个局部窗口（Patch A 与 Patch B），计算得到它们的结构张量 $M = \begin{bmatrix} a & b \\ b & c \end{bmatrix}$ 元素如下：
- **Patch A**：$a = 10, \; b = 4, \; c = 10$
- **Patch B**：$a = 100, \; b = 0, \; c = 1$

请完成以下计算与推导：
1. 利用 $\mathrm{trace}(M)$ 与 $\det(M)$ 分别求出 Patch A 和 Patch B 的两个特征值 $\lambda_1, \lambda_2$（$\lambda_1 \ge \lambda_2$）。
2. 取 Harris 经验常数 $k = 0.04$，分别计算 Patch A 和 Patch B 的 Harris 响应值 $R_A$ 与 $R_B$，并判断它们各自属于平坦区、边缘还是角点。
3. 若将上述矩阵形式类比于 SIFT Lowe 关键点筛子中的 Hessian 矩阵 $H$（即计算 $\frac{\mathrm{tr}(H)^2}{\det(H)}$），在默认比值阈值 $r = 10$ 下，分别判断 Patch A 和 Patch B 能否通过边缘响应过滤，并简要说明两者数学逻辑的一致性。

**9.** **（单应性自由度与 RANSAC 采样复杂度计算）**
在基于 SIFT + Ratio Test 的平面目标匹配实验中，经过 Ratio Test 筛选后得到 $M = 200$ 对候选匹配点，但其中仅有 $w = 0.25$（25%）为真实内点（Inliers），其余 $75\%$ 为外点（Outliers）。现采用 RANSAC 估计 2D 单应性矩阵 $H$：
1. 请从矩阵参数个数、齐次坐标尺度模糊性以及每对匹配点提供的约束方程数出发，严格解释为什么 $H$ 具有 $8$ 个自由度，以及为什么每次最小采样至少需要 $n = 4$ 对非共线点。
2. 推导并计算：为保证至少有一次采样全部为内点的概率不低于 $P = 0.99$（99% 置信度），理论上至少需要执行多少次 RANSAC 迭代 $N$？（计算结果向上取整，提示：$\ln(0.01) \approx -4.60517$，$\ln(1 - 0.25^4) \approx -0.003914$）。
3. 若场景存在大量重复纹理导致内点比例进一步恶化至 $w' = 0.15$（15%），在保持 $P = 0.99$ 不变的情况下，所需最小迭代次数 $N'$ 变为多少？相比 $w=0.25$ 时增长了多少倍？（提示：$\ln(1 - 0.15^4) \approx -0.0005064$）。

---

### Part IV. 综合简答与设计题

**10.** **（失效模式分析与工程管线设计）**
假设你正在为校园导航机器人设计一套基于单目相机的“教学楼玻璃幕墙走廊”视觉定位与全景拼接系统。如果你直接套用标准的 `SIFT + Brute-Force + Lowe's Ratio Test (0.75) + RANSAC Homography` 管线，请分析：
1. 该场景会触发教材中提到的哪 **3 种以上** 典型失效模式（Failure Cases）？请结合具体物理现象解释原因。
2. 针对上述痛点（特别是实时性要求与误匹配问题），你会如何改进或替换现有管线中的检测/描述子、匹配策略或几何验证环节？

**11.** **（方法论对比：手工特征管线 vs. 深度学习表征）**
在现代计算机视觉中，以 `Harris/SIFT + Ratio Test + RANSAC` 为代表的手工特征管线（Hand-crafted Feature Pipelines）与基于卷积神经网络/Transformer 的深度学习表征（Learned Representations）各有千秋。请从以下四个维度进行系统对比分析：
1. **不变性的来源与上限**（手工显式建模 vs. 数据驱动学习）；
2. **数据依赖性与泛化能力**（零样本/跨领域迁移 vs. 域偏移 Domain Shift）；
3. **可解释性与调试难度**（数学可追溯性 vs. 黑盒特征）；
4. **计算资源与适用场景**（嵌入式/经典 SLAM 几何任务 vs. 语义理解/极端形变匹配）。

---

## 参考答案与深度解析

### Part I. 单项选择题解析

**1. 答案：C**
- **A 错误**：Harris 角点检测器具备平移和旋转不变性，但**不具备尺度不变性**（固定窗口在不同尺度下会看到不同内容，如整栋楼 vs. 一块砖）。
- **B 错误**：教材第 66 页明确指出，SIFT 的 Hessian 主曲率比值过滤 $\frac{\mathrm{tr}(H)^2}{\det(H)} < \frac{(r+1)^2}{r}$ 与 Harris 响应 $R = \det(M) - k\,\mathrm{tr}(M)^2$ **在数学逻辑上完全一致**，只是分别写成比值形式与线性差值形式（且两者本质都比较特征值之积与和的平方）。
- **C 正确**：L2 归一化消除线性对比度缩放，截断于 $0.2$ 抑制高光等非线性光照导致的个别梯度异常增大，再归一化恢复单位长度。
- **D 错误**：图像乘以 $\alpha = 2$，梯度 $I_x, I_y$ 变为 $2$ 倍，结构张量 $M$ 中元素（$I_x^2, I_x I_y, I_y^2$）变为 $2^2 = 4$ 倍，从而 $\det(M)$ 与 $\mathrm{trace}(M)^2$ 均变为 $4^2 = 16$ 倍，因此 $R$ 变为原来的 **$16$ 倍**（$\alpha^4$ 倍），而非 $4$ 倍。

**2. 答案：B**
- **A 错误**：重复纹理下，最近邻与次近邻距离都很接近（$d_1 \approx d_2$），$d_1/d_2 \approx 1 > 0.75$，Ratio Test 恰恰能**大量剔除**这类模糊的重复纹理匹配，而不是保留过多。
- **B 正确**：Ratio Test 仅逐点独立考察描述子空间中“第一近邻是否显著优于第二近邻”，完全不涉及空间坐标与全局几何变换（因此后续仍需 RANSAC）。
- **C 错误**：阈值从 $0.75$ 放宽到 $0.95$，更多匹配会通过筛选，因此**召回率上升、精确率下降**。
- **D 错误**：Ratio Test 在估计单应性矩阵 $H$ **之前**执行，不依赖 $H$。

**3. 答案：B**
- **A 正确**：4 对共线或三点共线的点无法提供 8 个线性无关方程，导致 $H$ 退化。
- **B 错误**：RANSAC 主循环结束后，必须**使用所有识别出的内点重新拟合（Re-fit / Refinement）** $H$，以充分利用全部内点信息降低最小采样（仅 4 点）带来的随机噪声误差。
- **C 正确**：$3\times 3$ 齐次矩阵共 9 个参数，减去 1 个全局尺度自由度，共 8 DoF。
- **D 正确**：单应性矩阵仅对**平面场景**或**纯相机旋转**严格成立；存在视差的非平面 3D 场景无法用单个 $H$ 精确对齐。

---

### Part II. 多项选择题解析

**4. 答案：ABC**
- **A 正确**：根据教材第 12 页表，$\theta = 30^\circ \in [22.5^\circ, 67.5^\circ)$，量化为 $45^\circ$ 方向，比较左上（↖）与右下（↘）两个邻居。
- **B 正确**：若 $T_{low} = 0$，所有像素都至少是弱边缘，任何与强边缘连通的背景噪声都会被提升保留。
- **C 正确**：滞后追踪正是通过 8-邻域传播将与强边缘连通的弱边缘提升为强边缘，从而修补断裂。
- **D 错误**：4 方向离散量化本身会引入角度量化误差，离散像素网格下的梯度计算并非严格连续旋转不变。

**5. 答案：ABD**
- **A 正确**：$\det(M) = 500 \times 0.1 = 50$，$\mathrm{tr}(M) = 500.1$，$R = 50 - 0.05 \times (500.1)^2 \approx 50 - 12505 = -12455 < 0$，判定为边缘。
- **B 正确**：教材第 46–49 页明确展示 `minDistance` 的贪心抑制流程，保证角点空间均匀分布。
- **C 错误**：由 $R = \det(M) - k\,\mathrm{tr}(M)^2$ 可知，**增大 $k$ 会增大惩罚项**，使 $R$ 整体变小，从而导致更少点通过阈值（更严格而非更宽容）。
- **D 正确**：结构张量 $M$ 在旋转下做正交相似变换，特征值、迹与行列式均保持不变，故 $R$ 不变。

**6. 答案：ABC**
- **A 正确**：$8 + 9 + 9 = 26$ 邻域检查。
- **B 正确**：主方向直方图 36-bin（$10^\circ$/bin）；描述子 $4\times 4$ cells 每 cell 8-bin（$45^\circ$/bin），共 128 维。
- **C 正确**：$\frac{\mathrm{tr}(H)^2}{\det(H)} = \frac{12^2}{10} = 14.4 > \frac{(10+1)^2}{10} = 12.1$，超过阈值上限，判定为边缘并剔除。
- **D 错误**：DoG 极值点检测的是**斑点（Blob）**而非角点，且其通过尺度空间设计天然具备**尺度不变性**，对尺度变化更鲁棒。

**7. 答案：ABCD**
- **A 正确**：BoW 将变长局部特征集合量化为固定长度 $K$ 维视觉词频直方图。
- **B 正确**：倒排索引是 BoW 实现大规模亚线性检索的核心数据结构。
- **C 正确**：原始 RGB 像素块不具备光照与旋转不变性，会导致同一物理结构落入完全不同的聚类中心。
- **D 正确**：教材第 81 页明确指出，单应性矩阵适用于**平面场景（planar scene）或纯相机旋转（pure camera rotation）**。

---

### Part III. 计算与推导题解析

**8. 解析：**
1. **求特征值 $\lambda_1, \lambda_2$**：
   由特征方程 $\lambda^2 - \mathrm{trace}(M)\lambda + \det(M) = 0$：
   - **Patch A**：
     $$\mathrm{trace}(M_A) = a + c = 10 + 10 = 20, \qquad \det(M_A) = ac - b^2 = 10\times 10 - 4^2 = 84$$
     特征方程 $\lambda^2 - 20\lambda + 84 = 0 \implies (\lambda - 14)(\lambda - 6) = 0$，故 **$\lambda_1 = 14, \; \lambda_2 = 6$**。
   - **Patch B**：
     $$\mathrm{trace}(M_B) = 100 + 1 = 101, \qquad \det(M_B) = 100\times 1 - 0^2 = 100$$
     特征方程 $\lambda^2 - 101\lambda + 100 = 0 \implies (\lambda - 100)(\lambda - 1) = 0$，故 **$\lambda_1 = 100, \; \lambda_2 = 1$**。

2. **计算 Harris 响应 $R$（$k = 0.04$）并分类**：
   - **Patch A**：
     $$R_A = \det(M_A) - k \cdot \mathrm{trace}(M_A)^2 = 84 - 0.04 \times 20^2 = 84 - 16 = \mathbf{68 > 0}$$
     两特征值均较大且 $R_A \gg 0$ → 判定为**角点（Corner）**。
   - **Patch B**：
     $$R_B = \det(M_B) - k \cdot \mathrm{trace}(M_B)^2 = 100 - 0.04 \times 101^2 = 100 - 0.04 \times 10201 = 100 - 408.04 = \mathbf{-308.04 < 0}$$
     一特征值远大于另一特征值且 $R_B < 0$ → 判定为**边缘（Edge）**。

3. **SIFT Hessian 边缘响应比值检验（$r = 10$）**：
   阈值上限为 $\frac{(r+1)^2}{r} = \frac{11^2}{10} = 12.1$：
   - **Patch A**：$\frac{\mathrm{tr}^2}{\det} = \frac{20^2}{84} = \frac{400}{84} \approx \mathbf{4.76 < 12.1}$ → **通过过滤**（非边缘）。
   - **Patch B**：$\frac{\mathrm{tr}^2}{\det} = \frac{101^2}{100} = \mathbf{102.01 > 12.1}$ → **未通过过滤**（被判定为边缘并剔除）。
   - **一致性说明**：两者均利用 $2\times 2$ 对称矩阵的 $\det$ 与 $\mathrm{trace}^2$ 之比来衡量两主方向曲率/梯度能量的失衡程度——当 $\det$ 与 $\mathrm{trace}^2$ 处于同一量级时为角点/斑点，当 $\mathrm{trace}^2 \gg \det$ 时为边缘。

---

**9. 解析：**
1. **单应性自由度与最小采样数**：
   - 2D 单应性矩阵 $H$ 为 $3\times 3$ 矩阵，共有 $9$ 个矩阵元素；
   - 在齐次坐标投影关系 $\mathbf{x}' \sim H \mathbf{x}$ 中，矩阵整体乘以任意非零常数 $c$ 表示完全相同的投影映射（尺度模糊性），消去 $1$ 个自由度，因此 $H$ 仅有 **$9 - 1 = 8$ 个自由度**；
   - 每对匹配点 $(x, y) \leftrightarrow (x', y')$ 经齐次除法消去比例因子后，提供 $2$ 个独立约束方程（分别对应 $x'$ 与 $y'$ 坐标）。因此最少需要 $8 / 2 = \mathbf{4}$ **对点**；且任意三点不能共线，否则约束方程线性相关、矩阵秩不足，无法唯一求解 $H$。

2. **$w = 0.25, P = 0.99$ 时的最小迭代次数 $N$**：
   单次采样 $n=4$ 对点全为内点的概率为 $w^4 = 0.25^4 = \frac{1}{256} = 0.00390625$。由公式：
   $$N = \left\lceil \frac{\ln(1 - P)}{\ln(1 - w^4)} \right\rceil = \left\lceil \frac{\ln(0.01)}{\ln(1 - 0.25^4)} \right\rceil \approx \left\lceil \frac{-4.60517}{-0.003914} \right\rceil = \lceil 1176.62 \rceil = \mathbf{1177\text{ 次}}$$

3. **内点率降至 $w' = 0.15$ 时的迭代次数 $N'$ 与增长倍数**：
   此时 $w'^4 = 0.15^4 = 0.00050625$：
   $$N' = \left\lceil \frac{\ln(0.01)}{\ln(1 - 0.15^4)} \right\rceil \approx \left\lceil \frac{-4.60517}{-0.0005064} \right\rceil = \lceil 9094.33 \rceil = \mathbf{9095\text{ 次}}$$
   增长倍数为：
   $$\frac{N'}{N} = \frac{9095}{1177} \approx \mathbf{7.73\text{ 倍}}$$
   （可见由于 $w^4$ 的四次方效应，内点率仅下降 10 个百分点，所需 RANSAC 迭代次数却呈指数级激增近 8 倍）。

---

### Part IV. 综合简答与设计题参考要点

**10. 参考要点：**
1. **触发的典型失效模式（至少 3 种）**：
   - **大面积重复纹理（Repetitive texture）**：玻璃幕墙的金属框与窗格高度相似，导致 SIFT 描述子缺乏区分度，大量匹配被 Ratio Test 丢弃或残存周期性错位匹配；
   - **无纹理区域（Textureless regions）**：大块玻璃表面与光滑天花板缺乏梯度变化，无法检测到足够关键点；
   - **极端光照与镜面反射（Extreme lighting / Reflections）**：玻璃幕墙上的强反光与高光过曝会产生虚假角点，且反射出的倒影随相机移动发生违背静态背景几何的运动，形成大量几何外点；
   - **非平面 3D 视差（Non-planar parallax）**：走廊存在纵深结构（近处立柱与远处尽头），若相机发生平移，单一单应性矩阵 $H$ 假设会失效。
2. **管线改进建议**：
   - **检测与描述子**：若需移动端/机器人实时定位（30 FPS），可用 **ORB** 替代 SIFT（快约 100 倍且无专利限制）；
   - **匹配加速与过滤**：使用 **BoW + 倒排索引** 或 FLANN 近似最近邻替代 $O(NM)$ 暴力匹配；在 Ratio Test 之外增加**双向一致性检查（Cross-check / Mutual Nearest Neighbor）**；
   - **几何验证**：若相机存在平移，应改用适应 3D 场景的本质矩阵/基础矩阵（Essential / Fundamental Matrix）配合 RANSAC，而非平面 Homography；针对低内点率可引入局部结构约束或增大 RANSAC 迭代上限。

**11. 参考要点（对应 Final Exam Part IV Q3）：**
1. **不变性来源与上限**：
   - **手工管线**：通过显式数学设计获得特定不变性（如 DoG 尺度空间→尺度不变、36-bin 主方向对齐→旋转不变、梯度直方图+L2 截断归一化→光照鲁棒性），但对未建模的复杂变化（如大视角 3D 仿射、非刚性形变）上限有限。
   - **深度学习表征**：通过大规模数据增强与端到端训练隐式学习对视角、光照甚至局部形变的不变性，上限更高但缺乏严格的数学保证。
2. **数据依赖性与泛化能力**：
   - **手工管线**：**无需训练数据**（零样本），物理与几何假设清晰，跨领域泛化极其稳定；
   - **深度学习表征**：高度依赖海量标注/自监督训练数据，面对域偏移（Domain Shift，如昼夜切换、未见过的传感器成像风格）可能性能骤降。
3. **可解释性与调试难度**：
   - **手工管线**：每一步（梯度、特征值、直方图、重投影误差）均可可视化且数学意义明确，失效原因易定位；
   - **深度学习表征**：黑盒特征，难以针对特定几何错误做精确局部修正。
4. **计算资源与适用场景**：
   - **手工管线**（尤其 ORB/Harris）：CPU 即可轻量运行，非常适合资源受限的嵌入式设备、经典视觉 SLAM 与高精度几何配准；
   - **深度学习表征**：通常需要 GPU/NPU 加速，在极端纹理缺失、大幅度视角/季节变化以及高层语义理解任务中显著占优。
