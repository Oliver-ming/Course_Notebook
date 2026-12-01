# 第3周：边缘与轮廓 (Edges and Contours)

- **课程**：HKUST(GZ) AIAA 3201: Introduction to Computer Vision
- **对应教材**：`PDF/lecture-week03.pdf`（共 118 页）
- **核心主题**：从“像素级模糊边缘感”到“单像素精确边缘定位”，再到“几何级连通轮廓与形状描述子”的完整经典计算机视觉流水线。

---

## 本章核心脉络与考纲地图

### 1. 本章知识主线
本周内容承接第 2 周的**线性卷积滤波 (Linear Convolution Filtering)**，以**硬币计数挑战 (The Coin Counting Challenge)** 为贯穿案例，揭示为何简单的“原图减去高斯模糊”（高频细节图）无法直接用于目标计数，进而引出：
1. **边缘的数学本质**：1D/2D 图像导数与梯度向量 $\nabla I = (G_x, G_y)$、梯度幅值与方向、梯度正交于边缘 ($\nabla I \perp \text{Edge}$)。
2. **经典梯度与二阶导数算子**：Prewitt、Sobel（可分离的平滑+差分设计、`CV_64F` 精度陷阱）、Laplacian（各向同性、零交叉、噪声敏感）与 LoG / DoG。
3. **Canny 边缘检测器（黄金标准）**：三大设计目标与五步流水线——高斯平滑 $\to$ 梯度计算 $\to$ **非极大值抑制 (Non-Maximum Suppression, NMS)** $\to$ **双阈值 (Dual Threshold)** $\to$ **滞后边缘追踪 (Edge Tracking by Hysteresis)**。
4. **形态学桥接与轮廓提取**：从离散像素集合（Edge）到有序几何曲线（Contour），形态学操作（腐蚀/膨胀/开/闭）对断裂边缘的修补作用，OpenCV `cv2.findContours` 的检索模式 (`RETR_EXTERNAL` / `RETR_LIST` / `RETR_TREE`) 与压缩近似 (`CHAIN_APPROX_SIMPLE` / `CHAIN_APPROX_NONE`)。
5. **轮廓属性与形状描述子**：图像矩 (Moments) 与质心、面积、周长、圆度 (Circularity)、纵横比 (Aspect Ratio)、矩形度/占空比 (Extent)，以及真实场景中的失效边界（第 13 枚罗马银币纹理断裂案例）。

### 2. HKUST(GZ) AIAA 3201 期末考纲与考点映射
| 期末真题对应位置 | 核心考察内容 | 本章对应小节 |
| :--- | :--- | :--- |
| **Final Exam Part I Q10** | **NMS 平顶/平局 (Tie / Flat Peak) 失效模式**：相邻像素梯度幅值相等时，`>=` 与 `>` 判定准则分别导致的“双像素宽边缘”与“边缘断裂”问题 | §2.4.3 非极大值抑制与边界失效 |
| **Final Exam Part II Q3** | **Sobel 算子**：卷积核权重、可分离分解（平滑 $\times$ 差分）、`Sobel_X` 检测垂直边缘的原因、`CV_8U` 负值截断陷阱 | §2.2 Sobel 算子与方向导数 |
| **Final Exam Part IV Q1** | **经典视觉流水线设计与诊断**：Gaussian Blur $\to$ Canny $\to$ Morphology（闭/开运算）$\to$ Contours $\to$ Area Filtering $\to$ Shape Descriptors 端到端设计及失效分析 | §2.5–§2.7 形态学、轮廓与综合流水线 |

---

## 核心知识精讲

### 2.1 前置回顾与动机：为什么高频图不能直接做边缘？

#### 1. 第 2 周回顾要点（Slides 2–22）
- **非线性滤波——中值滤波 (Median Filtering)**：在窗口内取像素灰度中位数（`scipy.ndimage.median_filter`）。它**不是线性滤波**，但对**椒盐噪声 (Salt-and-Pepper Noise)** 和离群点 (Outliers) 具有极强鲁棒性，且比高斯滤波更能保留锐利边缘。
- **模板匹配 (Template Matching)**：度量图像块与模板的相似度时，直接相关 ($\sum f \cdot im$) 受图像局部亮度主导；零均值相关 ($\sum (f - \bar{f}) \cdot im$) 和平方差和 ($\text{SSD} = \sum (f - im)^2$) 仍对整体亮度偏移或对比度变化敏感；**归一化互相关 (Normalized Cross-Correlation, NCC, `cv2.TM_CCOEFF_NORMED`)** 通过同时减去均值并除以标准差乘积，实现了对线性亮度/对比度变化的不变性：
  $$h[m,n] = \frac{\sum_{k,l}(f[k,l]-\bar{f})(im[m+k,n+l]-\overline{im}_{m,n})}{\sqrt{\sum_{k,l}(f[k,l]-\bar{f})^2 \sum_{k,l}(im[m+k,n+l]-\overline{im}_{m,n})^2}}$$

#### 2. 动机：高频图 + 轮廓提取的失败（Slides 23–30）
在硬币计数任务中，若直接用第 2 周的“非锐化/高频提取”思想：
$$\text{high\_freq} = I - \text{GaussianBlur}(I)$$
随后直接提取轮廓，原本 12 枚硬币会误检出 **200+ 个轮廓**（Slides 28–29）。其三大根本缺陷如下：
1. **不连续 (Disconnected)**：边缘在多处断裂，无法形成闭合曲线。
2. **噪声过多 (Too much noise)**：随机灰度起伏被高频滤波器放大，产生大量伪边缘。
3. **过宽过粗 (Too thick)**：响应跨越 5–10 个像素宽，只能给人“看起来像边缘”的模糊感，无法精确定位到**单像素**。

---

### 2.2 边缘的数学本质：图像导数与梯度

#### 1. 直觉与动机 (Why)
物理世界中，**边缘 (Edge)** 对应图像亮度发生剧烈跳变的位置，通常源于物体与背景的边界、光照与阴影的交界、或表面纹理/颜色的突变（Slide 32）。教材将边缘分为三类典型剖面（Slide 33）：
- **阶跃边缘 (Step Edge)**：如物体轮廓，亮度瞬间跳变，一阶导数呈尖锐单峰。
- **斜坡边缘 (Ramp Edge)**：如阴影边界，亮度渐变过渡，一阶导数呈**平顶矩形平台 (Plateau)**（这是理解后文 NMS 平顶失效的关键！）。
- **屋顶边缘 (Roof Edge)**：如细线/电线，亮度先升后降，一阶导数先正后负过零点。

#### 2. 数学定义与推导 (Math & Derivation)
在连续 1D 信号中，导数定义为 $f'(x) = \lim_{h \to 0} \frac{f(x+h)-f(x)}{h}$。由于数字图像是定义在整数网格上的离散函数，最小步长 $h=1$，因此用**有限差分 (Finite Difference)** 近似导数（Slide 35）：
- 前向差分：$f'(x) \approx f(x+1) - f(x)$，对应 1D 卷积核 $[-1, 1]$（注意中心对齐偏移半像素）。
- 中心差分：$f'(x) \approx \frac{f(x+1) - f(x-1)}{2}$，对应 1D 核 $\frac{1}{2}[-1, 0, 1]$，对称且无半像素偏移。

推广到 2D 图像 $I(x, y)$（注意图像坐标系中 $x$ 向右增大，$y$ **向下**增大），我们需要**梯度向量 (Gradient Vector)**（Slides 36–38）：
$$\nabla I(x, y) = \begin{bmatrix} G_x \\ G_y \end{bmatrix} = \begin{bmatrix} \frac{\partial I}{\partial x} \\ \frac{\partial I}{\partial y} \end{bmatrix}$$
由此定义两个核心标量：
- **梯度幅值 (Gradient Magnitude)**——衡量边缘强度：
  $$|\nabla I| = \sqrt{G_x^2 + G_y^2} \quad (\text{工程常用 } L_1 \text{ 近似: } |G_x| + |G_y|)$$
- **梯度方向 (Gradient Direction)**——指向亮度**增加最快**的方向：
  $$\theta = \arctan\left(\frac{G_y}{G_x}\right) \quad (\text{实际编程使用 } \operatorname{atan2}(G_y, G_x) \in (-\pi, \pi])$$

> [!IMPORTANT]
> **核心几何性质 ($\nabla I \perp \text{Edge}$)**：梯度方向 $\theta$ 始终指向亮度增长最陡峭的方向，而边缘本身沿着等亮度边界延伸，因此**梯度方向垂直于边缘方向**。

---

### 2.3 经典微分算子：Prewitt、Sobel 与 Laplacian / LoG

#### 1. Sobel 算子 (Slides 39–52)
**为什么需要 Sobel？** 单纯的 2 像素差分 $[-1, 0, 1]$ 对高频噪声极度敏感。Sobel 的设计精髓在于**将“平滑”与“微分”融合进单个 $3 \times 3$ 卷积核**，并且该核具有**可分离性 (Separability)**（Slide 48）：

$$\text{Sobel}_X = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix} = \begin{bmatrix} 1 \\ 2 \\ 1 \end{bmatrix} * \begin{bmatrix} -1 & 0 & 1 \end{bmatrix}$$

$$\text{Sobel}_Y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix} = \begin{bmatrix} -1 \\ 0 \\ 1 \end{bmatrix} * \begin{bmatrix} 1 & 2 & 1 \end{bmatrix}$$

- **计算复杂度优势**：直接 $3 \times 3$ 卷积每像素需 $9$ 次乘加 (MACs)；利用可分离性拆分为两个 $1 \times 3$ / $3 \times 1$ 卷积，每像素仅需 $3 + 3 = 6$ 次乘加。推广到 $k \times k$ 核，复杂度从 $O(k^2 HW)$ 降至 $O(2k HW)$。
- **方向命名陷阱（Slide 46）**：$\text{Sobel}_X$ 计算的是水平方向（$x$ 轴）的变化率 $G_x$，因此它检测的是**垂直边缘**（亮度左右突变）；同理，$\text{Sobel}_Y$ 计算 $G_y$，检测的是**水平边缘**（亮度上下突变）。
- **数值验证（Slides 43–45）**：
  - 对左侧为 $10$、右侧为 $100$ 的垂直边缘块，$G_x = (-1)(10) + 1(100) + (-2)(10) + 2(100) + (-1)(10) + 1(100) = 360$。
  - 对全为 $100$ 的平坦区域，由于卷积核元素之和为 $0$，$G_x = 0$。

> [!WARNING]
> **OpenCV `CV_64F` vs `CV_8U` 截断陷阱（Slide 49）**：
> 在执行 `cv2.Sobel(img, ddepth, 1, 0, ksize=3)` 时，**必须**将输出深度设为 `cv2.CV_64F`（或 `CV_32F`），之后再取绝对值或计算 $\sqrt{G_x^2 + G_y^2}$。如果错误地使用 `cv2.CV_8U`，所有负梯度（例如从亮到暗的过渡，即白底黑字物体的左边界或右边界）都会被直接截断为 `0`，导致**丢失一半的边缘**！

#### 2. Prewitt 算子 (Slide 54)
Prewitt 是 Sobel 的简化版，将垂直/水平方向上的平滑权重从 $[1, 2, 1]$ 改为均匀权重 $[1, 1, 1]$（即盒子平滑 + 中心差分）：
$$\text{Prewitt}_X = \begin{bmatrix} -1 & 0 & 1 \\ -1 & 0 & 1 \\ -1 & 0 & 1 \end{bmatrix}, \quad \text{Prewitt}_Y = \begin{bmatrix} -1 & -1 & -1 \\ 0 & 0 & 0 \\ 1 & 1 & 1 \end{bmatrix}$$
由于没有中心加权，Prewitt 的抗噪性略弱于 Sobel，各向同性也略差。

#### 3. Laplacian（拉普拉斯算子）与 LoG / DoG (Slides 55–58)
- **二阶导数思想**：一阶导数（Sobel）在阶跃边缘处取**极值（峰值）**；二阶导数在阶跃边缘处穿过**零交叉点 (Zero-crossing)**，即从正值跳变为负值（或反之）。
- **数学定义**：
  $$\nabla^2 I = \frac{\partial^2 I}{\partial x^2} + \frac{\partial^2 I}{\partial y^2}$$
  利用 1D 二阶有限差分 $f''(x) \approx [f(x+1)-f(x)] - [f(x)-f(x-1)] = f(x+1) - 2f(x) + f(x-1)$，在 $x, y$ 方向相加即可得到离散 Laplacian 核（或取反符号，仅影响过零方向）：
  $$L_4 = \begin{bmatrix} 0 & -1 & 0 \\ -1 & 4 & -1 \\ 0 & -1 & 0 \end{bmatrix} \quad (\text{4-邻域}), \qquad L_8 = \begin{bmatrix} -1 & -1 & -1 \\ -1 & 8 & -1 \\ -1 & -1 & -1 \end{bmatrix} \quad (\text{8-邻域，含对角})$$
- **1 阶导数 vs 2 阶导数对比（Slide 57）**：
  - **方向性**：Sobel 具有方向信息 ($G_x, G_y$)，属于方向算子；Laplacian 是**各向同性 (Isotropic)** 的（旋转不变），对所有方向的边缘一视同仁。
  - **噪声敏感度**：二阶导数对高频噪声极其敏感（在频域中，一阶导数放大频率 $\propto \omega$，二阶导数放大频率 $\propto \omega^2$）。因此**直接应用 Laplacian 会被噪声淹没**（Slide 58）。
- **高斯拉普拉斯 (Laplacian of Gaussian, LoG) 与高斯导数 (Derivative of Gaussian)**：
  根据卷积的微分结合律 $\nabla^2 (G_\sigma * I) = (\nabla^2 G_\sigma) * I$（以及一阶形式 $\nabla (G_\sigma * I) = (\nabla G_\sigma) * I$），先用高斯核 $G_\sigma$ 平滑抑制噪声，再求二阶导数（LoG，形似“墨西哥草帽”），即可获得干净的零交叉边缘。工程上还常用**高斯差分 (Difference of Gaussians, DoG)** $G_{k\sigma} - G_\sigma \approx (k-1)\sigma^2 \nabla^2 G_\sigma$ 高效近似 LoG。

---

### 2.4 Canny 边缘检测器（The Gold Standard）

John Canny (MIT, 1986) 提出了边缘检测的**三大最优设计准则**（Slide 61）：
1. **低错误率 (Low error rate)**：尽可能检测出所有真实边缘，同时不将噪声误判为边缘 $\to$ 通过**高斯平滑 + 双阈值**实现。
2. **精确定位 (Precise localization)**：检测到的边缘像素应尽可能接近真实边缘中心 $\to$ 通过 **NMS** 实现。
3. **单响应 (Single response)**：每条真实边缘只产生**单像素宽**的唯一响应 $\to$ 通过 **NMS** 实现。

#### 五步流水线详解（Slides 62–76）

##### Step 1: 高斯平滑 (Gaussian Smoothing)
用 $G_\sigma$ 与原图卷积以滤除随机像素抖动。注意：OpenCV 的 `cv2.Canny` 内置固定的 $5 \times 5$ 高斯/Sobel 处理，若图像噪声较重，需在调用 `cv2.Canny` 前显式执行 `cv2.GaussianBlur(gray, (5, 5), sigma)`（Slide 74）。

##### Step 2: 梯度计算 (Gradient Computation)
使用 Sobel 核计算 $G_x, G_y$，进而得到梯度幅值 $M(x,y)$ 与方向 $\theta(x,y)$。
- OpenCV 参数 `L2gradient=True` 时使用精确 $L_2$ 范数 $\sqrt{G_x^2 + G_y^2}$；默认 `False` 时使用 $L_1$ 范数 $|G_x| + |G_y|$（计算更快，但各向同性略差）。
- 此时的梯度幅值图边缘依然是 **5+ 像素宽的粗带**（Slide 64）。

##### Step 3: 非极大值抑制 (Non-Maximum Suppression, NMS) —— 核心创新
**算法步骤**：
1. **方向量化（Slide 67）**：将连续梯度方向 $\theta$ 归并到 $0^\circ, 45^\circ, 90^\circ, 135^\circ$ 四个方向之一（在图像坐标系中，$x$ 向右，$y$ **向下**，因此角度模 $180^\circ$ 对称）：
   - **$-22.5^\circ \sim 22.5^\circ$（及 $157.5^\circ \sim 180^\circ, -180^\circ \sim -157.5^\circ$）$\to 0^\circ$**：比较**左、右**两个邻居 $(x-1, y)$ 与 $(x+1, y)$。
   - **$22.5^\circ \sim 67.5^\circ$（及 $-157.5^\circ \sim -112.5^\circ$）$\to 45^\circ$**：比较**左上 ($\nwarrow$) 与右下 ($\searrow$)** 两个邻居 $(x-1, y-1)$ 与 $(x+1, y+1)$。
   - **$67.5^\circ \sim 112.5^\circ$（及 $-112.5^\circ \sim -67.5^\circ$）$\to 90^\circ$**：比较**上、下**两个邻居 $(x, y-1)$ 与 $(x, y+1)$。
   - **$112.5^\circ \sim 157.5^\circ$（及 $-67.5^\circ \sim -22.5^\circ$）$\to 135^\circ$**：比较**右上 ($\nearrow$) 与左下 ($\swarrow$)** 两个邻居 $(x+1, y-1)$ 与 $(x-1, y+1)$。
2. **局部极大值保留**：沿着**梯度方向**（即垂直于边缘的方向！），若当前像素幅值 $M(x,y)$ 是三个像素中的局部最大值，则保留；否则置为 $0$（抑制）。

> [!CAUTION]
> **高频考点：NMS 平顶/平局 (Tie / Flat Peak) 边界条件失效模式（对应 Final Exam Part I Q10）**
> 教材 Slide 67 给出的判定规则是：`Current >= both neighbors -> keep; else -> suppress`。
> 当真实边缘是一条**斜坡边缘 (Ramp Edge)** 或受量化影响出现**平顶峰值 (Flat Peak / Tie)**——即沿梯度方向相邻的两个像素恰好拥有相同的最大幅值 $M_p = M_{q} > M_{\text{other}}$ 时：
> - 若使用 **非严格不等号 (`>=`)**：两个平局像素都会满足 `Current >= both neighbors`，从而**同时被保留**，导致局部出现 **2 像素宽（甚至更宽）的粗边缘**，违背了 Canny 的“单响应 / 单像素宽”设计目标。
> - 若为了消除双像素而简单改为 **严格不等号 (`>`)**：两个平局像素都不满足 `Current > neighbor`，从而**同时被抑制为 0**，导致边缘在该处**完全断裂 (Break / Gap)**！
> - **工程修正思路**：采用非对称平局打破规则（例如仅当 $M(x,y) > M_{\text{prev}}$ 且 $M(x,y) \ge M_{\text{next}}$ 时保留），或使用亚像素抛物线插值。

##### Step 4: 双阈值分类 (Dual Thresholding)
单阈值存在不可调和的矛盾：阈值过高会导致真实弱边缘断裂，阈值过低会引入大量噪声伪边缘（Slides 69–70）。Canny 引入高低两个阈值 $T_{\text{low}}, T_{\text{high}}$（通常 $T_{\text{high}} : T_{\text{low}} \approx 2:1$ 或 $3:1$），将 NMS 后的像素分为三类（Slide 71）：
- **强边缘 (Strong Edge)**：$M \ge T_{\text{high}}$ $\to$ **无条件保留**（作为种子锚点）。
- **弱边缘 (Weak Edge)**：$T_{\text{low}} \le M < T_{\text{high}}$ $\to$ **待定**（仅当与强边缘连通时才保留）。
- **非边缘 (Non-edge)**：$M < T_{\text{low}}$ $\to$ **无条件丢弃**。

##### Step 5: 滞后边缘追踪 (Edge Tracking by Hysteresis)
以所有**强边缘像素**作为种子 (Seeds)，在 **8-邻域**内进行 BFS/DFS 连通域搜索（Slide 72）：
- 凡是直接或间接（通过其他弱边缘）**8-连通**到强边缘的弱边缘像素，全部**晋升为强边缘**并保留；
- 所有孤立的弱边缘连通分量（不与任何强边缘相连），判定为噪声并**彻底丢弃**。

#### 消融实验总结（Slide 76）
- 跳过 Step 1（高斯平滑）：噪声产生大量伪边缘。
- 跳过 Step 3（NMS）：边缘呈宽带状，无法精确定位。
- 改用单阈值 / 跳过 Step 5（滞后追踪）：属于真实边缘的弱过渡段被丢弃，边缘出现严重断裂。

---

### 2.5 形态学操作 (Morphological Operations) —— 边缘到轮廓的桥梁

> [!NOTE]
> `lecture-week03.pdf` 在硬币计数流水线中直接将 Canny 输出送入 `cv2.findContours`（Slides 109–110），但在真实工业视觉与期末综合题（**Final Exam Part IV Q1**）中，二值边缘图常存在微小断裂或孤立噪点，需要在轮廓提取前插入**形态学滤波**。

设二值图像为前景集合 $A$，结构元素 (Structuring Element, SE) 为 $B$（如 $3 \times 3$ 矩形或椭圆核）：
1. **腐蚀 (Erosion, $A \ominus B$)**：$B$ 的所有元素必须完全包含在 $A$ 内时，中心像素才保留为前景。
   - **作用**：缩小前景边界、消除孤立小白点噪声、断开粘连的细小桥梁。
2. **膨胀 (Dilation, $A \oplus B$)**：只要 $B$ 与 $A$ 有至少一个像素重叠，中心像素即置为前景。
   - **作用**：扩大前景边界、**修补/桥接 Canny 边缘上的微小断裂 (Gaps)**、填充小黑孔。
3. **开运算 (Opening, $A \circ B = (A \ominus B) \oplus B$)**：**先腐蚀，后膨胀**。
   - **作用**：去除尺寸小于 $B$ 的孤立亮噪点与毛刺，同时基本保持大目标的面积与外部轮廓不变。
4. **闭运算 (Closing, $A \bullet B = (A \oplus B) \ominus B$)**：**先膨胀，后腐蚀**。
   - **作用**：**弥合边缘断口、连接邻近碎片、填充目标内部小孔洞**，同时基本保持目标外围尺寸不变。**在 Canny 边缘图后接 `cv2.findContours` 前，闭运算是最常用的闭合修复手段**。

---

### 2.6 轮廓提取 (Contour Extraction)

#### 1. Edge vs Contour 的本质区别（Slides 79–82）
| 对比维度 | 边缘 (Edge) | 轮廓 (Contour) |
| :--- | :--- | :--- |
| **本质** | 像素级二值标签（是/否边缘） | 几何/拓扑级连通曲线 |
| **数据结构** | $H \times W$ 二维二值图像矩阵 | 有序点列 $[(x_1, y_1), (x_2, y_2), \dots]$ |
| **连续性** | 不保证连续，常断裂 | 保证连续，通常为闭合曲线 |
| **能否计数/测形状** | 不能（只是散落像素） | 可以（每个轮廓对应一个边界，可算面积/周长） |

#### 2. `cv2.findContours` 核心 API 与参数（Slides 86–89）
```python
contours, hierarchy = cv2.findContours(
    binary_img,               # 二值图像（黑底白前景）
    cv2.RETR_EXTERNAL,        # 检索模式 (Retrieval Mode)
    cv2.CHAIN_APPROX_SIMPLE   # 链码近似方法 (Approximation Method)
)
```
- **检索模式 (Retrieval Modes)**：
  - `cv2.RETR_EXTERNAL`：仅提取**最外层**轮廓，忽略内部孔洞（适合硬币/细胞计数）。
  - `cv2.RETR_LIST`：提取所有轮廓，但不建立父子层级关系。
  - `cv2.RETR_TREE`：提取所有轮廓并重建完整的嵌套层级树，`hierarchy` 每个元素格式为 `[Next, Previous, First_Child, Parent]`（例如甜甜圈外圆是 Parent，内孔是 Child）。
- **近似方法 (Approximation Methods)**：
  - `cv2.CHAIN_APPROX_NONE`：存储边界上的每一个像素点（一个矩形需存约 400 个点）。
  - `cv2.CHAIN_APPROX_SIMPLE`：压缩水平、垂直和对角线段，仅保留端点（一个矩形**仅存 4 个顶点**），精度不变且大幅节省内存。

---

### 2.7 轮廓属性、形状描述子与实战失效分析

#### 1. 轮廓基础属性与图像矩（Slides 90–91）
- **面积**：`area = cv2.contourArea(c)`（等价于零阶矩 $m_{00}$）。
- **周长**：`perim = cv2.arcLength(c, closed=True)`。
- **外接正矩形**：`x, y, w, h = cv2.boundingRect(c)`。
- **最小外接圆**：`cv2.minEnclosingCircle(c)`。
- **图像矩与质心 (Centroid)**：
  $$m_{pq} = \sum_x \sum_y x^p y^q I(x, y), \qquad c_x = \frac{m_{10}}{m_{00}}, \quad c_y = \frac{m_{01}}{m_{00}}$$
  注意：调用前需检查 $m_{00} \neq 0$，防止零面积轮廓导致除零异常。

#### 2. 形状描述子 (Shape Descriptors)（Slides 96–102）
1. **圆度 (Circularity)**：
   $$\text{Circularity} = \frac{4\pi \times \text{Area}}{\text{Perimeter}^2}$$
   - 由等周不等式 $P^2 \ge 4\pi A$ 可知，**完美圆的圆度 $= 1.0$**，且圆度具有**尺度不变性与旋转不变性**（在连续几何中）。
   - 典型值：圆形 $\approx 1.0$，正方形 $= \frac{4\pi a^2}{(4a)^2} = \frac{\pi}{4} \approx 0.785$，$2:1$ 矩形 $= \frac{4\pi (2a^2)}{(6a)^2} = \frac{2\pi}{9} \approx 0.698 \approx 0.70$，星形 $\approx 0.3$，不规则碎片 $< 0.5$。
2. **纵横比 (Aspect Ratio)**：
   $$\text{Aspect Ratio} = \frac{w}{h}$$
   - 圆形/正方形 $\approx 1.0$；细长物体 $\gg 1$ 或 $\ll 1$。注意：由于 `boundingRect` 是轴对齐的，**纵横比不具有旋转不变性**。
3. **矩形度 / 占空比 (Extent)**：
   $$\text{Extent} = \frac{\text{Contour Area}}{\text{Bounding Box Area}} = \frac{\text{Area}}{w \cdot h}$$
   - 正对齐正方形 $= 1.0$，正对齐矩形 $= 1.0$，圆形 $= \frac{\pi r^2}{(2r)^2} = \frac{\pi}{4} \approx 0.785$，星形 $\approx 0.4$。
   - **重要陷阱**：`Extent` 同样依赖轴对齐外接框，因此**不具有旋转不变性**（例如正方形旋转 $45^\circ$ 后，外接框面积翻倍，Extent 从 $1.0$ 降至 $0.5$）。

#### 3. 完整硬币计数流水线与真实世界失效案例（Slides 108–116）
- **标准流水线**：`BGR2GRAY` $\to$ `GaussianBlur(5x5, 1.5)` $\to$ `Canny(50, 150)` $\to$ `findContours(RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)` $\to$ 面积过滤 (`500 < area < 50000`) + 圆度过滤 (`circ > 0.7`) $\to$ 计数得 12 枚（对比：高频图无过滤 237 个，Canny 无过滤约 23 个）。
- **第 13 枚罗马银币漏检之谜（Slides 115–116）**：图像上方中央其实还有第 13 枚小型古罗马银币被完全漏检。原因在于该银币表面**纹理极其复杂**、边缘对比度不均，导致 Canny 检测到了大量内部纹理边缘，但**外轮廓断裂成多段开放碎片 (Open fragments)**。`RETR_EXTERNAL` 无法将开放碎片聚合成一个完整闭合的外轮廓，导致面积/圆度过滤时被直接丢弃。这深刻说明：**即使流水线逻辑正确，面对真实世界的复杂纹理与断裂边界仍可能失效，必须结合形态学闭运算或局部自适应阈值等手段并人工验证结果**。
- **后续应用预告（Slides 103–107）**：车道线检测（ROI 梯形掩膜 $\to$ Canny $\to$ **霍夫变换 Hough Transform** 直线检测 [第 4 周] $\to$ 直线拟合）、医学细胞计数与肿瘤分割、手机文档扫描。

---

## 本章公式与复杂度速查表

| 算子 / 概念 | 核心数学公式 / 卷积核 | 单像素计算复杂度（$H \times W$ 图像） | 关键特性与考试易错点 |
| :--- | :--- | :--- | :--- |
| **图像梯度** | $\nabla I = (G_x, G_y),\; |\nabla I| = \sqrt{G_x^2 + G_y^2},\; \theta = \operatorname{atan2}(G_y, G_x)$ | 取决于差分核 | $\nabla I \perp \text{Edge}$；$L_1 = \|G_x\|+\|G_y\|$ 更快但非严格旋转不变 |
| **Sobel 算子** | $\text{Sobel}_X = [1,2,1]^T * [-1,0,1]$，$\text{Sobel}_Y = [-1,0,1]^T * [1,2,1]$ | 直接 $9$ MACs；可分离 $6$ MACs | $\text{Sobel}_X$ 测**垂直**边缘；OpenCV 必须用 `CV_64F` 防负值截断 |
| **Prewitt 算子** | $\text{Prewitt}_X = [1,1,1]^T * [-1,0,1]$ | 直接 $9$ MACs；可分离 $6$ MACs | 均匀平滑，抗噪略逊于 Sobel |
| **Laplacian** | $\nabla^2 I = \frac{\partial^2 I}{\partial x^2} + \frac{\partial^2 I}{\partial y^2}$；4-邻域中心 $4$ 周围 $-1$；8-邻域中心 $8$ 周围 $-1$ | $5$ 或 $9$ 次加减 | **各向同性**，零交叉定位边缘；极度敏感噪声，不可直接用于含噪图 |
| **LoG / DoG** | $\nabla^2(G_\sigma * I) = (\nabla^2 G_\sigma) * I$；DoG $\approx G_{k\sigma} - G_\sigma$ | $O(k^2 HW)$（DoG 可分离 $O(4k HW)$） | 先平滑后二阶导；1D LoG 零交叉位于 $x = \pm\sigma$ |
| **Canny 5 步** | 高斯 $\to$ Sobel $\to$ NMS (4 方向量化) $\to$ 双阈值 $[T_{\text{low}}, T_{\text{high}}]$ $\to$ 8-连通滞后追踪 | $O(k^2 HW)$（线性时间，BFS 每像素至多入队 1 次） | NMS `>=` 平顶留双像素，`>` 平顶断裂；`RETR_EXTERNAL` 前常需闭运算 |
| **形状描述子** | $\text{Circ} = \frac{4\pi A}{P^2}$；$\text{AR} = \frac{w}{h}$；$\text{Extent} = \frac{A}{w\cdot h}$ | $O(N)$（$N$ 为轮廓点数） | Circ 尺度/旋转不变；AR 和 Extent 依赖轴对齐框，**不具旋转不变性** |
| **图像矩与质心** | $c_x = \frac{m_{10}}{m_{00}},\; c_y = \frac{m_{01}}{m_{00}}$ | $O(N)$ 或 $O(A)$ | 需防 $m_{00} = 0$ 除零错误 |

---

## 高难度综合性练习题

### Part I. 单项选择题（每题只有一个最符合题意的选项）

**1. 【NMS 边界条件失效模式】** 在 Canny 边缘检测的非极大值抑制（NMS）阶段，假设某条垂直斜坡边缘（Ramp Edge）经过 Sobel 计算后，沿水平梯度方向（量化为 $0^\circ$）连续 4 个像素的梯度幅值分别为 $[20,\; 150,\; 150,\; 20]$（其中两个中间像素恰好构成平顶平局 Flat Peak / Tie）。关于 NMS 比较规则对该处边缘的影响，下列说法**最准确**的是：
- A. 若采用教材规则 `Current >= both neighbors` 保留像素，则两个 $150$ 均被抑制，边缘在此处断裂
- B. 若采用教材规则 `Current >= both neighbors` 保留像素，则两个 $150$ 均被保留，形成 2 像素宽的边缘，违背 Canny 单响应目标
- C. 若改用严格不等号 `Current > both neighbors` 保留像素，则恰好只保留左侧的 $150$，完美实现单像素定位
- D. 无论使用 `>=` 还是 `>`，后续的滞后边缘追踪（Hysteresis）都会自动将 2 像素宽的平顶合并为单像素

**2. 【Sobel 数据类型截断陷阱】** 某同学编写如下 OpenCV 代码检测图像中的垂直边缘：
```python
sobel_x = cv2.Sobel(img, cv2.CV_8U, 1, 0, ksize=3)
```
已知输入灰度图 `img` 中包含一个白色背景（像素值 $220$）上的黑色矩形块（像素值 $20$）。运行上述代码后，关于矩形块左右两条垂直边界在 `sobel_x` 中的表现，下列描述正确的是：
- A. 左右两条垂直边界都能被清晰检测到，且像素值均为正
- B. 左边界（从 $220$ 跳变到 $20$）像素值变为 $0$ 而完全消失，右边界（从 $20$ 跳变到 $220$）被保留
- C. 右边界（从 $20$ 跳变到 $220$）像素值变为 $0$ 而完全消失，左边界（从 $220$ 跳变到 $20$）被保留
- D. 左右两条垂直边界都会变成 $255$（白色），因为 `CV_8U` 会自动取绝对值

**3. 【一阶导数 vs 二阶导数特征】** 对比一阶导数算子（Sobel）与二阶导数算子（Laplacian / LoG），下列关于二者在阶跃边缘（Step Edge）与斜坡边缘（Ramp Edge）上响应特性的说法中，**错误**的是：
- A. 对于理想阶跃边缘，一阶导数在边缘处达到峰值，而二阶导数在边缘处穿过零点（Zero-crossing）
- B. 对于较宽的斜坡边缘，一阶导数在整个斜坡区间内均非零（产生较粗的响应平台），而二阶导数在斜坡的起始端与结束端各产生一个符号相反的峰值
- C. 直接对含高斯白噪声的图像使用 $3 \times 3$ Laplacian 核往往比直接使用 $3 \times 3$ Sobel 核产生更严重的噪声伪响应
- D. Laplacian 算子不仅能够精确定位零交叉，还能直接通过卷积输出值同时给出边缘的梯度方向角 $\theta$

---

### Part II. 多项选择题（不定项，每题有 1–4 个正确选项，多选、少选、错选均不得分）

**4. 【Sobel 算子的数学性质与可分离性】** 关于 $3 \times 3$ Sobel 算子，下列陈述正确的有：
- A. $\text{Sobel}_X$ 可以分解为垂直方向平滑核 $[1, 2, 1]^T$ 与水平方向差分核 $[-1, 0, 1]$ 的卷积，从而将每像素乘加次数从 $9$ 次降至 $6$ 次
- B. 对任意灰度值恒为常数 $C$ 的平坦图像区域，$\text{Sobel}_X$ 和 $\text{Sobel}_Y$ 的输出恒为 $0$
- C. Sobel 算子是严格各向同性（Isotropic）的，因此旋转图像任意角度后，单个 $\text{Sobel}_X$ 核的输出幅值保持不变
- D. $\text{Sobel}_X$ 检测的是亮度沿水平方向变化的区域，即图像中的垂直边缘

**5. 【Canny 流水线与消融分析】** 关于 Canny 边缘检测器的五个步骤及 OpenCV 实现，下列陈述正确的有：
- A. 在 `cv2.Canny(img, T_low, T_high, L2gradient=False)` 中，默认使用 $L_1$ 范数 $|G_x| + |G_y|$ 近似梯度幅值，计算速度比精确 $L_2$ 范数更快
- B. 在 NMS 步骤中，方向量化后的局部最大值比较是沿着**边缘切线方向**（即与梯度向量 $\nabla I$ 垂直的方向）进行的
- C. 若跳过 Step 5（滞后边缘追踪），仅保留强边缘（$\ge T_{\text{high}}$）而丢弃所有弱边缘，则真实边缘上梯度略低于 $T_{\text{high}}$ 的段落会发生断裂
- D. 当梯度方向 $\theta = 45^\circ$（在图像坐标系 $x$ 向右、$y$ 向下中，$G_x > 0, G_y > 0$）时，NMS 应将当前像素 $(x, y)$ 与左上 $(x-1, y-1)$ 和右下 $(x+1, y+1)$ 两个邻居进行比较

**6. 【轮廓提取与层级结构】** 在使用 `cv2.findContours(binary_img, mode, method)` 进行轮廓提取时，下列陈述正确的有：
- A. 对一个实心圆环（甜甜圈形状），使用 `cv2.RETR_EXTERNAL` 只能提取到外圆轮廓，无法提取到内部孔洞轮廓
- B. 使用 `cv2.RETR_TREE` 时，返回的 `hierarchy` 数组中每个轮廓对应一个四元组 `[Next, Previous, First_Child, Parent]`，可完整表达嵌套包含关系
- C. 对一个与坐标轴对齐的矩形使用 `cv2.CHAIN_APPROX_SIMPLE`，存储的轮廓点数量会从数百个边界像素压缩为 $4$ 个角点
- D. 将 `cv2.Canny` 输出的二值边缘图直接传入 `cv2.findContours` 时，即使物体表面纹理复杂导致外边界断裂成开放弧段，`RETR_EXTERNAL` 也一定能自动将其闭合为一个完整外轮廓

**7. 【形态学操作与形状描述子】** 关于二值形态学操作与轮廓形状描述子，下列陈述正确的有：
- A. 形态学闭运算（Closing，先膨胀后腐蚀）常用于 Canny 边缘检测之后，以弥合边缘上的微小断裂并连接邻近碎片
- B. 形态学开运算（Opening，先腐蚀后膨胀）可以有效去除比结构元素更小的孤立白色噪点，同时大致保留较大目标的面积
- C. 圆度 $\text{Circularity} = \frac{4\pi \cdot \text{Area}}{\text{Perimeter}^2}$ 在连续几何意义下同时具有尺度不变性和旋转不变性，且正方形的圆度理论值约为 $0.785$
- D. 基于外接正矩形的占空比 $\text{Extent} = \frac{\text{Area}}{w \cdot h}$ 具有旋转不变性，同一正方形无论如何旋转，其 Extent 始终为 $1.0$

---

### Part III. 计算与推导题

**8. 【端到端手算：Sobel 梯度、NMS 与双阈值滞后追踪】**
**(a)** 给定如下 $5 \times 5$ 灰度图像块 $I$（行索引 $r=0\dots 4$，列索引 $c=0\dots 4$）：
$$I = \begin{bmatrix} 10 & 10 & 50 & 90 & 90 \\ 10 & 10 & 50 & 90 & 90 \\ 10 & 10 & 50 & 90 & 90 \\ 10 & 10 & 10 & 50 & 90 \\ 10 & 10 & 10 & 10 & 50 \end{bmatrix}$$
请使用标准 $3 \times 3$ $\text{Sobel}_X$ 和 $\text{Sobel}_Y$ 核，计算中心像素 $(r=2, c=2)$ 处的：
1. 水平梯度 $G_x$ 与垂直梯度 $G_y$；
2. 精确 $L_2$ 梯度幅值 $|\nabla I|$ 与 $L_1$ 近似幅值；
3. 梯度方向角 $\theta = \operatorname{atan2}(G_y, G_x)$（精确到度，保留 1 位小数），并指出其在 NMS 中应量化到哪一个方向（$0^\circ, 45^\circ, 90^\circ, 135^\circ$）。

**(b)** 现有一张已完成梯度计算与方向量化的 $3 \times 4$ 局部区域（忽略最外圈边界，仅考虑内部可比较像素或给定邻居），其梯度幅值矩阵 $M$ 与对应的 NMS 量化梯度方向 $\Theta_{\text{quant}}$ 如下（行 $r=0\dots 2$，列 $c=0\dots 3$）：
$$M = \begin{bmatrix} 10 & 90 & 90 & 15 \\ 20 & 75 & 75 & 10 \\ 85 & 60 & 55 & 10 \end{bmatrix}, \qquad \Theta_{\text{quant}} = \begin{bmatrix} 0^\circ & 0^\circ & 0^\circ & 0^\circ \\ 0^\circ & 0^\circ & 0^\circ & 0^\circ \\ 0^\circ & 0^\circ & 0^\circ & 0^\circ \end{bmatrix}$$
假设边界外像素幅值视为 $0$：
1. 请按照教材 **Slide 67 的 `>=` 规则** 对上述 $3 \times 4$ 矩阵执行 NMS，写出抑制后的幅值矩阵 $M_{\text{NMS}}$，并指出第 0 行和第 1 行发生了什么异常现象。
2. 设双阈值 $T_{\text{low}} = 50,\; T_{\text{high}} = 80$。在 $M_{\text{NMS}}$ 基础上执行双阈值分类（Strong / Weak / Non-edge）和 **8-连通滞后边缘追踪 (Hysteresis)**，写出最终保留的二值边缘矩阵 $E_{\text{final}}$（保留为 $1$，抑制为 $0$）。

**9. 【理论推导与形状描述子计算】**
**(a) 高斯导数与 LoG 零交叉推导**：
设 1D 高斯核为 $G_\sigma(x) = \frac{1}{\sqrt{2\pi}\sigma} e^{-\frac{x^2}{2\sigma^2}}$。
1. 请推导其一阶导数 $G_\sigma'(x)$ 与二阶导数（1D LoG）$G_\sigma''(x)$ 的解析表达式。
2. 求出 1D LoG 核 $G_\sigma''(x)$ 的零交叉点位置（即 $G_\sigma''(x) = 0$ 的解），并说明为何在实际滤波中可以直接将 $G_\sigma''(x)$ 预先离散化为一个卷积核与图像 $I$ 卷积，而无需先模糊再求导两步操作。

**(b) 旋转正方形的矩与形状描述子**：
设有一个边长为 $a = 10$ 的实心正方形目标，将其绕中心旋转 $45^\circ$ 后进行二值化（忽略离散采样锯齿，按连续几何计算）：
1. 求该正方形的面积 $A$（即 $m_{00}$）、周长 $P$ 及圆度 $\text{Circularity}$。
2. 求其轴对齐外接正矩形（`cv2.boundingRect`）的宽 $w$、高 $h$，以及纵横比 $\text{Aspect Ratio}$ 和占空比 $\text{Extent}$。
3. 对比未旋转正方形（Extent $= 1.0$），解释为什么“圆度”适合作为旋转不变的形状筛选特征，而“占空比 Extent”却不适合。

---

### Part IV. 综合简答与设计题

**10. 【经典视觉流水线设计与失效诊断（对应 Final Exam Part IV Q1）】**
某工厂需要部署一套无深度学习的轻量级视觉质检系统，用于自动统计传送带上的**圆形金属垫片（带中心圆孔）**数量，并剔除混入的细长金属碎屑与微小粉尘。现场环境存在较强的**椒盐噪声（Salt-and-Pepper Noise）**以及部分垫片表面有**轻微划痕/反光纹理**。
1. 请设计一条完整的经典计算机视觉流水线，依次写出每一步选用的具体算子/OpenCV API 及关键参数选择理由：**预处理 $\to$ 边缘检测 $\to$ 形态学修复 $\to$ 轮廓提取 $\to$ 轮廓过滤与计数**。
2. 说明为什么在预处理阶段，针对椒盐噪声应当优先选用中值滤波（或中值+高斯）而非单纯高斯模糊。
3. 诊断以下两种真实失效模式并给出改进方案：
   - **失效模式 A（类比第 13 枚罗马银币案例）**：某垫片表面反光纹理严重，导致 Canny 检出大量内部纹理边缘而外轮廓断裂，计数漏检。
   - **失效模式 B**：两枚垫片在传送带上紧密贴合/轻微接触，导致它们在计数时被合并为一个轮廓并被形状过滤剔除。

**11. 【算子选型与工程权衡分析】**
在以下 4 个具体工程场景中，分别应从 **Sobel、Laplacian、LoG、Canny** 中选择哪一种算子？请逐一给出选择理由及不选其他算子的关键原因：
1. **场景 1**：嵌入式小车循迹系统，算力极其有限，且后续算法明确需要每个边缘像素的**梯度方向角 $\theta$** 来估计赛道法线方向。
2. **场景 2**：工业精密零件尺寸测量，要求边缘**单像素宽、定位极其精确、且不能因为光照微弱渐变而断裂**。
3. **场景 3**：显微镜下各向同性细胞/斑点（Blob）的闭合零交叉边界定位，图像存在中等高斯噪声，且不关心边缘方向。
4. **场景 4**：在强烈随机白噪声背景下，某工程师尝试直接对原图使用 $3 \times 3$ 8-邻域 Laplacian 核提取边缘，结果输出全图雪花噪点。请从数学与频域角度解释其原因，并给出两种可行的修正方案。

---

## 参考答案与深度解析

### Part I. 单项选择题答案与解析

**1. 答案：B**
- **解析**：
  - **A 错误、B 正确**：在教材 Slide 67 中，NMS 的判定规则为 `Current >= both neighbors -> keep`。对于水平梯度序列 $[20, 150, 150, 20]$，左侧的 $150$ 满足 $150 \ge 20$ 且 $150 \ge 150$，因此被**保留**；右侧的 $150$ 同样满足 $150 \ge 150$ 且 $150 \ge 20$，也被**保留**。结果产生 2 像素宽的粗边缘，违背了 Canny “单响应（Single response）”的设计目标。
  - **C 错误**：若改为严格不等号 `Current > both neighbors`，两个 $150$ 均不满足 $150 > 150$，会**同时被抑制为 $0$**，导致边缘断裂。
  - **D 错误**：滞后边缘追踪（Hysteresis）只负责通过 8-连通性将弱边缘晋升为强边缘，**不具备**细化或合并多像素宽边缘的能力。

**2. 答案：B**
- **解析**：
  - `Sobel_X` 核左侧为负（$-1, -2, -1$），右侧为正（$1, 2, 1$），计算的是“右侧像素值减去左侧像素值”。
  - 在矩形块**左边界**（从白底 $220$ 进入黑块 $20$），右侧暗、左侧亮，因此 $G_x = 4 \times (20 - 220) = -800 < 0$。若输出深度设为 `cv2.CV_8U`（无符号 8 位整数，范围 $0 \sim 255$），所有负值都会被截断为 $0$，导致左边界**完全消失**（A、D 错误）。
  - 在矩形块**右边界**（从黑块 $20$ 回到白底 $220$），$G_x = +800 > 0$，被截断饱和为 $255$ 而保留（C 错误，B 正确）。因此工程上必须使用 `cv2.CV_64F`（Slide 49）。

**3. 答案：D**
- **解析**：
  - **A、B 正确**：阶跃边缘的一阶导数是尖峰，二阶导数在跳变点过零；斜坡边缘的一阶导数在整个斜坡区间保持常数平台，因此二阶导数在斜坡内部为 $0$，仅在斜坡起点（斜率从 $0$ 变正）和终点（斜率从正变 $0$）出现两个符号相反的峰值。
  - **C 正确**：二阶导数对高频噪声的放大倍率（$\propto \omega^2$）远高于一阶导数（$\propto \omega$），直接用 Laplacian 对噪声极其敏感。
  - **D 错误**：Laplacian 是标量二阶微分算子（$\nabla^2 I = I_{xx} + I_{yy}$），具有**各向同性**，其输出是一个标量，**不包含方向信息**，无法直接得到梯度方向角 $\theta$（Slide 57）。

---

### Part II. 多项选择题答案与解析

**4. 答案：A, B, D**
- **解析**：
  - **A 正确**：$\text{Sobel}_X = [1, 2, 1]^T * [-1, 0, 1]$，利用卷积结合律可拆分为两个 1D 卷积，乘加次数从 $3 \times 3 = 9$ 降至 $3 + 3 = 6$（Slide 48）。
  - **B 正确**：所有微分核权重之和为 $0$，因此平坦区域输出恒为 $0$（Slide 45）。
  - **C 错误**：Sobel 是**方向性（各向异性）**算子，$\text{Sobel}_X$ 只对水平亮度变化敏感，旋转图像后响应剧烈变化；即使计算梯度幅值 $|\nabla I|$，在离散 $3 \times 3$ 网格下也只是近似旋转不变，并非严格各向同性。
  - **D 正确**：方向 X 指导数方向（水平变化），对应的边界走向为垂直方向（Slide 46）。

**5. 答案：A, C, D**
- **解析**：
  - **A 正确**：Slide 75 明确指出 `L2gradient` 默认为 `False`，此时 OpenCV 使用 $|G_x| + |G_y|$ 替代 $\sqrt{G_x^2 + G_y^2}$ 以加速计算。
  - **B 错误**：NMS 比较的是**梯度方向**（垂直于边缘的方向）上的两个邻居，而不是边缘切线方向！（Slide 66）。
  - **C 正确**：若跳过 Hysteresis 且丢弃弱边缘，等于退化为高单阈值 $T_{\text{high}}$，真实边缘上幅值在 $[T_{\text{low}}, T_{\text{high}})$ 之间的段落会断裂（Slide 76）。
  - **D 正确**：在图像坐标系（$x$ 向右、$y$ 向下）中，$G_x > 0, G_y > 0$ 表示亮度向右下方向增强，即 $\theta = 45^\circ$ 指向右下 ($\searrow$)，反方向指向左上 ($\nwarrow$)，对应 $(x-1, y-1)$ 和 $(x+1, y+1)$（Slide 67 图示）。

**6. 答案：A, B, C**
- **解析**：
  - **A 正确**：`RETR_EXTERNAL` 仅返回最外层轮廓，忽略内部子轮廓/孔洞（Slide 88）。
  - **B 正确**：`RETR_TREE` 返回完整树形层级结构 `[Next, Previous, First_Child, Parent]`（Slides 86, 88）。
  - **C 正确**：`CHAIN_APPROX_SIMPLE` 压缩共线像素，矩形仅存 4 个顶点（Slide 89）。
  - **D 错误**：如 Slide 116 第 13 枚罗马银币案例所示，断裂的开放边缘无法构成闭合外环，`RETR_EXTERNAL` 无法将其自动闭合，常导致漏检或仅提取到微小碎片。

**7. 答案：A, B, C**
- **解析**：
  - **A、B 正确**：闭运算（先膨胀后腐蚀）擅长弥合断裂与填孔；开运算（先腐蚀后膨胀）擅长去除小亮噪点。
  - **C 正确**：尺度缩放 $k$ 倍时，面积缩放 $k^2$、周长平方缩放 $k^2$，比值不变；正方形圆度 $= \frac{4\pi a^2}{(4a)^2} = \frac{\pi}{4} \approx 0.785$（Slide 98）。
  - **D 错误**：`cv2.boundingRect` 是**轴对齐**外接矩形，正方形旋转 $45^\circ$ 后外接框面积变成 $2a^2$，Extent 从 $1.0$ 暴跌至 $0.5$，不具旋转不变性。

---

### Part III. 计算与推导题解答

**8. 【端到端手算解答】**

**(a) Sobel 梯度计算（中心像素 $r=2, c=2$）**：
提取以 $(2, 2)$ 为中心的 $3 \times 3$ 邻域（行 $1\dots 3$，列 $1\dots 3$）：
$$P = \begin{bmatrix} 10 & 50 & 90 \\ 10 & 50 & 90 \\ 10 & 10 & 50 \end{bmatrix}$$
1. 计算 $G_x$（与 $\text{Sobel}_X$ 逐元素相乘求和）：
   $$G_x = (-1)(10) + 0(50) + 1(90) + (-2)(10) + 0(50) + 2(90) + (-1)(10) + 0(10) + 1(50)$$
   $$G_x = (-10 + 90) + (-20 + 180) + (-10 + 50) = 80 + 160 + 40 = \mathbf{280}$$
   计算 $G_y$（与 $\text{Sobel}_Y$ 逐元素相乘求和）：
   $$G_y = (-1)(10) + (-2)(50) + (-1)(90) + 0 + 1(10) + 2(10) + 1(50)$$
   $$G_y = (-10 - 100 - 90) + (10 + 20 + 50) = -200 + 80 = \mathbf{-120}$$
2. 梯度幅值：
   - 精确 $L_2$ 幅值：$|\nabla I| = \sqrt{280^2 + (-120)^2} = \sqrt{78400 + 14400} = \sqrt{92800} \approx \mathbf{304.63}$
   - $L_1$ 近似幅值：$|G_x| + |G_y| = 280 + 120 = \mathbf{400}$
3. 梯度方向角与量化：
   $$\theta = \operatorname{atan2}(-120, 280) = \arctan\left(-\frac{3}{7}\right) \approx \mathbf{-23.2^\circ}$$
   对照量化区间（Slide 67）：$-23.2^\circ$ 落在 $(-67.5^\circ, -22.5^\circ)$ 区间（等价于模 $180^\circ$ 后的 $112.5^\circ \sim 157.5^\circ$），即 **$135^\circ$ 方向**（对比右上与左下邻居）。

**(b) NMS 与双阈值滞后追踪**：
1. **执行 NMS（$0^\circ$ 方向比较左右邻居，规则为 `>=`）**：
   - 第 0 行 $[10, 90, 90, 15]$：
     - $(0,0)=10 < 90 \to 0$
     - $(0,1)=90 \ge 10$ 且 $90 \ge 90 \to \mathbf{90}$
     - $(0,2)=90 \ge 90$ 且 $90 \ge 15 \to \mathbf{90}$
     - $(0,3)=15 < 90 \to 0$
   - 第 1 行 $[20, 75, 75, 10]$：
     - $(1,0)=20 < 75 \to 0$
     - $(1,1)=75 \ge 20$ 且 $75 \ge 75 \to \mathbf{75}$
     - $(1,2)=75 \ge 75$ 且 $75 \ge 10 \to \mathbf{75}$
     - $(1,3)=10 < 75 \to 0$
   - 第 2 行 $[85, 60, 55, 10]$：
     - $(2,0)=85 \ge 0$（左边界外）且 $85 \ge 60 \to \mathbf{85}$
     - $(2,1)=60 < 85 \to 0$
     - $(2,2)=55 < 60 \to 0$
     - $(2,3)=10 < 55 \to 0$
   因此 NMS 输出矩阵为：
   $$M_{\text{NMS}} = \begin{bmatrix} 0 & 90 & 90 & 0 \\ 0 & 75 & 75 & 0 \\ 85 & 0 & 0 & 0 \end{bmatrix}$$
   **异常现象**：由于第 0 行与第 1 行均存在平顶平局（Tie），`>=` 规则导致这两行**各自保留了两个相邻像素**（形成 2 像素宽的粗边缘），违背了单像素宽原则。

2. **双阈值分类（$T_{\text{low}}=50, T_{\text{high}}=80$）与 8-连通滞后追踪**：
   - **强边缘**（$\ge 80$）：$(0,1)=90,\; (0,2)=90,\; (2,0)=85$。
   - **弱边缘**（$[50, 80)$）：$(1,1)=75,\; (1,2)=75$。
   - **非边缘**（$< 50$）：其余为 $0$ 的像素。
   - **8-连通追踪**：$(1,1)$ 与强边缘 $(0,1)$、$(0,2)$、$(2,0)$ 均 8-连通（例如正上方 $(0,1)$ 与斜左下 $(2,0)$），因此 $(1,1)$ **晋升为强边缘**；$(1,2)$ 与强边缘 $(0,2)$（正上方）和 $(0,1)$（斜左上）8-连通，因此 $(1,2)$ 也**晋升为强边缘**。
   最终二值边缘矩阵为：
   $$E_{\text{final}} = \begin{bmatrix} 0 & 1 & 1 & 0 \\ 0 & 1 & 1 & 0 \\ 1 & 0 & 0 & 0 \end{bmatrix}$$

---

**9. 【理论推导与形状描述子解答】**

**(a) 高斯导数与 LoG 零交叉推导**：
1. 对 $G_\sigma(x) = \frac{1}{\sqrt{2\pi}\sigma} e^{-\frac{x^2}{2\sigma^2}}$ 求一阶导数：
   $$G_\sigma'(x) = \frac{1}{\sqrt{2\pi}\sigma} e^{-\frac{x^2}{2\sigma^2}} \cdot \left(-\frac{x}{\sigma^2}\right) = -\frac{x}{\sqrt{2\pi}\sigma^3} e^{-\frac{x^2}{2\sigma^2}}$$
   再对 $x$ 求导得二阶导数（1D LoG）：
   $$G_\sigma''(x) = -\frac{1}{\sqrt{2\pi}\sigma^3} \left[ 1 \cdot e^{-\frac{x^2}{2\sigma^2}} + x \cdot \left(-\frac{x}{\sigma^2}\right) e^{-\frac{x^2}{2\sigma^2}} \right] = \frac{x^2 - \sigma^2}{\sqrt{2\pi}\sigma^5} e^{-\frac{x^2}{2\sigma^2}}$$
2. **零交叉点**：令 $G_\sigma''(x) = 0$。由于指数项与分母恒正，故 $x^2 - \sigma^2 = 0 \implies \mathbf{x = \pm \sigma}$。
   **单步卷积原理**：卷积运算是线性且可微的（满足微分结合律），即 $\frac{d^2}{dx^2}(G_\sigma * I) = \left(\frac{d^2 G_\sigma}{dx^2}\right) * I$。因此可预先计算好离散化的 LoG 卷积核 $G_\sigma''$，只需对图像做**一次卷积**即可同时完成高斯去噪与二阶求导。

**(b) 旋转正方形的矩与形状描述子**：
1. 旋转不改变连续几何的面积与周长：
   - 面积 $A = m_{00} = a^2 = 10^2 = \mathbf{100}$
   - 周长 $P = 4a = 4 \times 10 = \mathbf{40}$
   - 圆度 $\text{Circularity} = \frac{4\pi A}{P^2} = \frac{4\pi \times 100}{40^2} = \frac{400\pi}{1600} = \frac{\pi}{4} \approx \mathbf{0.7854}$
2. 正方形绕中心旋转 $45^\circ$ 后，其四个顶点分别位于上下左右四个方向，外接轴对齐正方形的边长等于原正方形的对角线长度：
   - 宽 $w = \sqrt{2}a = 10\sqrt{2} \approx \mathbf{14.14}$，高 $h = \sqrt{2}a = 10\sqrt{2} \approx \mathbf{14.14}$
   - 纵横比 $\text{Aspect Ratio} = \frac{w}{h} = \mathbf{1.0}$
   - 外接框面积 $w \cdot h = (\sqrt{2}a)^2 = 2a^2 = 200$，因此占空比 $\text{Extent} = \frac{A}{w \cdot h} = \frac{100}{200} = \mathbf{0.5}$
3. **分析**：未旋转正方形的 $\text{Extent} = 1.0$，旋转 $45^\circ$ 后骤降至 $0.5$，这是因为 `cv2.boundingRect` 强制与坐标轴对齐，导致**Extent 不具有旋转不变性**；而圆度仅由面积与周长决定，二者在连续欧氏变换下均严格保持旋转与尺度不变，因此圆度是更可靠的几何筛选特征。

---

### Part IV. 综合简答与设计题参考要点

**10. 【经典视觉流水线设计与失效诊断】**
1. **完整流水线设计（每步 1–2 分）**：
   - **Step 1 预处理**：`cv2.cvtColor(BGR2GRAY)` 转灰度 $\to$ `cv2.medianBlur(gray, 5)` 去除椒盐噪声（必要时再接轻微 `cv2.GaussianBlur` 平滑纹理）。
   - **Step 2 边缘检测**：`cv2.Canny(preprocessed, T_low, T_high)`（如 $50, 150$），获得单像素宽的精细边缘。
   - **Step 3 形态学修复**：`cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)`（使用 $3\times 3$ 或 $5\times 5$ 椭圆/矩形核进行**闭运算**），弥合反光/纹理导致的边缘微小断裂，确保外边界闭合。
   - **Step 4 轮廓提取**：`cv2.findContours(closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)`。使用 `RETR_EXTERNAL` 仅提取垫片最外圈轮廓，自动忽略垫片中心的圆孔内轮廓，避免重复计数。
   - **Step 5 轮廓过滤与计数**：遍历轮廓，先用 `cv2.contourArea(c)` 过滤过小的残余噪点与过大的背景框；再计算圆度 `4*pi*area / (perim**2)`（如要求 $> 0.75$）和纵横比 $w/h$（如 $0.8 \sim 1.2$），剔除细长金属碎屑，统计最终有效轮廓数量。
2. **中值滤波优于高斯模糊的原因**：
   - 椒盐噪声是极端离群值（$0$ 或 $255$）。高斯模糊是线性加权平均，会把极端像素值“涂抹”扩散到周围邻域，形成灰斑并在后续 Canny 中产生环状伪边缘；中值滤波是非线性排序统计滤波器，直接用邻域中位数替换极端离群点，能彻底消除椒盐噪声且不模糊真实阶跃边缘。
3. **两种失效模式诊断与改进**：
   - **失效模式 A（纹理导致外轮廓断裂）**：内部纹理产生了大量高频强梯度，而外边界局部对比度低导致断裂成开放弧段，`RETR_EXTERNAL` 无法闭合。**改进**：增大平滑核尺度或使用双边滤波（保边去纹理）抑制表面细微划痕；在 Canny 后加强形态学闭运算（`MORPH_CLOSE`）桥接断口；若前景与背景灰度差异稳定，也可改用自适应阈值二值化（`cv2.adaptiveThreshold`）直接提取实心前景后再用 `findContours`。
   - **失效模式 B（两枚垫片粘连合并）**：紧贴的两枚垫片外轮廓连通成一个“8 字形”大轮廓，面积翻倍且圆度大幅下降，导致被圆度过滤误删（计数少 2）。**改进**：在二值前景图上执行**形态学腐蚀**（或开运算）断开窄颈粘连，或使用距离变换（Distance Transform）+ 分水岭算法（Watershed）分离粘连目标；在过滤阶段，也可对面积约为单个垫片 $2$ 倍且圆度较低的轮廓进行特殊标记或分割后重计。

**11. 【算子选型与工程权衡分析】**
1. **场景 1（嵌入式实时 + 需梯度方向）$\to$ 选 Sobel**：
   - **理由**：Sobel 计算量极小（可分离 1D 卷积，单次通过即可完成），且直接输出 $G_x, G_y$，可精确计算梯度方向 $\theta = \operatorname{atan2}(G_y, G_x)$。
   - **排除其他**：Laplacian / LoG 是标量算子，**无方向信息**；Canny 包含 NMS 与 BFS 滞后追踪，在算力受限的嵌入式端开销过大，且其最终输出是二值边缘图，不直接保留方向角。
2. **场景 2（精密测量、单像素、防渐变断裂）$\to$ 选 Canny**：
   - **理由**：Canny 通过 **NMS** 保证了单像素宽与精确定位，通过**双阈值 + 滞后追踪**保留了与强边缘相连的弱渐变段，完美契合精密测量需求。
   - **排除其他**：Sobel 边缘粗（5+ 像素）且无阈值化/连接机制；Laplacian/LoG 虽有零交叉，但在弱对比度处易受噪声干扰且缺少滞后连通机制。
3. **场景 3（各向同性闭合零交叉 + 中等噪声 + 无方向需求）$\to$ 选 LoG**：
   - **理由**：LoG 先用高斯平滑抑制中等噪声，再用各向同性的 Laplacian 定位零交叉，天然形成闭合的斑点/细胞边界，且对所有方向一视同仁。
   - **排除其他**：直接 Laplacian 会被噪声淹没；Sobel 具有方向性且边缘较粗；Canny 虽好但未必保证每个闭合斑点在低对比度下完全闭合（除非调参），而 LoG 零交叉面天然封闭。
4. **场景 4（直接用 Laplacian 产生雪花噪点）**：
   - **原因**：从离散差分来看，二阶差分对单像素随机跳变的响应幅度远大于一阶差分（例如单点脉冲噪声 $A$ 在 8-邻域 Laplacian 中心产生 $8A$ 的剧烈响应）；从频域来看，Laplacian 的传递函数正比于 $-\omega^2$，对高频白噪声进行**平方级放大**。
   - **修正方案**：① **使用 LoG（高斯拉普拉斯）**，先进行高斯低通滤波压制高频噪声后再求二阶导；② **改用 Canny**，利用前置高斯平滑与双阈值+滞后追踪过滤孤立噪声点。
