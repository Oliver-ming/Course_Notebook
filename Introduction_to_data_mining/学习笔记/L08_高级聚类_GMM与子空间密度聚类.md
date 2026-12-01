# AIAA 3111 数据挖掘导论：第 8 课 高级聚类：FCM、GMM-EM、子空间与图谱聚类（Cluster Analysis: Advanced Concepts and Algorithms）

> **对应课件**：`PPT/L8_Clustering_Advanced-updated 1109.pptx`（共 98 页，含 Session 1/2 及 Appendix）  
> **配套练习**：`../Practice/L08_高级聚类_综合练习.ipynb`  
> **考纲权重 & 难度提示**：高阶聚类专题。重点考察 **Fuzzy C-means 软隶属度计算与模糊指数 $m$ 作用、GMM 与 EM 算法两步闭环/协方差形状/BIC 选型、SOM 拓扑映射、CLIQUE（Apriori 子空间剪枝）与 DENCLUE（核密度山峰与吸引子）、CHAMELEON（RI 与 RC 计算）、谱聚类（拉普拉斯 $L=D-W$ 与特征向量行嵌入）以及 SNN 共享近邻抗变密度机理**。

---

## 一、 本章知识框架与核心脉络

![第8课知识脉络图](images/ch08_roadmap.svg)

基础聚类（K-means / 层次 / DBSCAN）各自假设紧凑球形、固定链接或单一全局密度尺度；而真实数据往往存在**边界模糊、统计重叠、仅在部分维度聚集（子空间）、或具有复杂图连通结构**。第 8 课正是通过**改变表示（Representation）与目标函数**来应对这些挑战：

| 家族 | 代表算法 | 表示与核心输出 | 关键参数与典型风险 | 对应课件页码 |
| :--- | :--- | :--- | :--- | :--- |
| **软/模糊聚类** | Fuzzy C-means (FCM) | 几何隶属度权重 $u_{ij}\in[0,1]$ | 簇数 $K$、模糊指数 $m>1$；局部最优 | Slide 8–17, 45 |
| **概率生成模型** | GMM + EM | 潜变量 $z_i$ 与后验责任 $\gamma_{ik}$ | $K$、协方差类型；奇异协方差坍缩、BIC 选型 | Slide 18–30, 46–47 |
| **拓扑映射** | 自组织映射 (SOM) | 2D 网格单元存 $d$ 维原型 $w_j$ | 网格大小、学习率与邻域衰减；探索工具 | Slide 31–34, 48 |
| **子空间与核密度** | CLIQUE / DENCLUE | 轴平行网格单元 / 核密度吸引子 | 区间数与密度阈值 / 核宽 $\sigma$ 与阈值 $\xi$ | Slide 35–42, 49–51 |
| **动态图合并** | CHAMELEON | 稀疏 kNN 图过划分 + 动态合并 | 相对互连度 RI、相对紧密度 RC、指数 $\alpha$ | Slide 52–67 |
| **谱图划分** | Spectral Clustering | 亲和矩阵 $W$ 与拉普拉斯 $L$ 特征嵌入 | 构图尺度、$k$；特征分解耗时 | Slide 68–77, 94–95 |
| **共享近邻** | Jarvis-Patrick / SNN | kNN 重叠数替代绝对欧氏距离 | $k$、SNN 阈值 $\text{Eps}$、$\text{MinPts}$ | Slide 78–88, 96–98 |

---

## 二、 核心概念与底层原理精讲

![第8课核心机制图](images/ch08_mechanism.svg)

### 2.1 模糊 C 均值（Fuzzy C-means, FCM，Slide 8–17, 45）

- **目标函数**：允许边界点以连续权重 $u_{ij} \in [0, 1]$（满足 $\sum_{j=1}^{K} u_{ij} = 1$）同时属于多个簇，极小化：
  $$J_m = \sum_{i=1}^{n} \sum_{j=1}^{K} u_{ij}^m \, \|x_i - c_j\|^2, \qquad m > 1$$
- **交替优化更新公式（拉格朗日乘子法推导，Slide 12–13）**：
  - **更新隶属度**（若 $x_i$ 与某质心 $c_j$ 重合，则 $u_{ij}=1$ 其余为 0；否则）：
    $$u_{ij} = \frac{1}{\sum_{l=1}^{K} \left(\frac{\|x_i - c_j\|}{\|x_i - c_l\|}\right)^{\frac{2}{m - 1}}}$$
  - **更新质心**（隶属度加权均值）：
    $$c_j = \frac{\sum_{i=1}^{n} u_{ij}^m \, x_i}{\sum_{i=1}^{n} u_{ij}^m}$$
- **模糊指数 $m$ 的几何意义（Slide 15, 17）**：当 $m \to 1^+$ 时，隶属度趋近 $\{0, 1\}$ 硬划分（逼近 K-means）；$m$ 增大时，所有簇的隶属度趋于均匀软化（工程常取 $m=2$），过大则会模糊真实边界。

---

### 2.2 高斯混合模型与 EM 算法（GMM + EM，Slide 18–30, 46–47）

> 【第一性原理重讲】FCM 的隶属度只是几何距离比值的副产品，**不是概率**；GMM 则假设数据由 $K$ 个高斯分布按混合权重 $\pi_k$ ($\sum \pi_k = 1$) 生成：$p(x) = \sum_{k=1}^{K} \pi_k \mathcal{N}(x \mid \mu_k, \Sigma_k)$。若直接对对数似然 $\sum_i \ln\bigl(\sum_k \pi_k \mathcal{N}(x_i \mid \mu_k, \Sigma_k)\bigr)$ 求导，**$\ln$ 内部的求和号**使所有参数高度耦合而无闭式解。因此引入隐变量 $z_i$ 指示样本来源，用 **EM 算法**构建并交替最大化可解的下界（Slide 21, 46）：

1. **E-step（计算后验责任 Responsibility）**：利用贝叶斯定理计算样本 $x_i$ 由第 $k$ 个高斯生成的后验概率：
   $$\gamma_{ik} = \frac{\pi_k \, \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{\sum_{j=1}^{K} \pi_j \, \mathcal{N}(x_i \mid \mu_j, \Sigma_j)}$$
2. **M-step（加权最大似然更新参数）**：令 $N_k = \sum_{i=1}^{n} \gamma_{ik}$ 作为第 $k$ 簇的“软样本数”：
   $$\pi_k = \frac{N_k}{n}, \qquad \mu_k = \frac{1}{N_k}\sum_{i=1}^{n}\gamma_{ik}x_i, \qquad \Sigma_k = \frac{1}{N_k}\sum_{i=1}^{n}\gamma_{ik}(x_i - \mu_k)(x_i - \mu_k)^\top$$
3. **单调性与协方差控制（Slide 25–29）**：EM 每轮严格不降低观测对数似然，但同样只保证**局部最优**。协方差矩阵决定簇形状：**球形（Spherical）** $\rightarrow$ 正圆、**对角（Diagonal）** $\rightarrow$ 轴平行椭圆、**全协方差（Full）** $\rightarrow$ 任意旋转椭圆（参数最多，易过拟合）。
4. **失效模式与 BIC 选 $K$（Slide 28–29）**：当某高斯组件仅坍缩到单个样本上时，方差 $\to 0$ 导致密度 $\to \infty$（**协方差奇异 Collapse**），需通过正则化（$\Sigma_k + \epsilon I$）或限制协方差类型防范。选择成分数 $K$ 常用 **BIC**：
   $$\text{BIC} = -2\ln(\hat{L}) + p\ln(n)$$
   其中 $p$ 为自由参数总数，**BIC 越小越好**（惩罚过多成分带来的复杂度）。

---

### 2.3 自组织映射（SOM，Slide 31–34, 48）

- **核心结构**：将 $d$ 维输入空间映射到**二维原型网格**。关键区分：**网格拓扑位置 $r_j \in \mathbb{R}^2$ 是二维的，但每个网格单元存储的原型向量 $w_j \in \mathbb{R}^d$ 仍与输入同维**！
- **训练过程**：随机抽样输入 $x$，找距离最近的**最佳匹配单元（BMU）** $c = \arg\min_j \|x - w_j\|$，然后同时把 BMU 及其**网格邻域**内的原型向 $x$ 移动；随迭代推进逐步衰减学习率与邻域半径。训练后相邻网格对应相似原型，可用 **U-matrix** 展示邻接原型距离以辅助探索（不直接决定唯一簇数）。

---

### 2.4 高维子空间（CLIQUE）与核密度山峰（DENCLUE）（Slide 35–42, 49–51）

1. **CLIQUE（网格 + Apriori 子空间聚类，Slide 35–37, 49）**：
   - **动机**：高维下无关维度淹没距离，且不同簇可能仅在**不同属性子集（子空间）**中呈现。
   - **核心机理**：将每维划分为等宽区间，若某网格单元点数超过阈值则为稠密单元。利用 **Apriori 单调性**：**若一个 $k$ 维单元是稠密的，则它在任意 $(k-1)$ 维上的投影单元也必稠密**。因此自底向上逐维生成候选并剪枝，最后合并相邻稠密单元。允许同一对象在不同子空间属于不同簇（重叠），但局限于轴平行矩形区域。
2. **DENCLUE（核密度估计 + 吸引子，Slide 38–42, 50–51）**：
   - 将每个样本的影响力建模为高斯核（带宽 $\sigma$），全集叠加形成光滑连续密度函数 $f(x)$。
   - **五步流程**：(1) 核叠加估计密度；(2) 沿密度梯度爬坡寻找局部极大值（**密度吸引子 Density Attractor**）；(3) 将爬向同一吸引子的点归为一组；(4) **过滤阈值 $\xi$**：峰值低于 $\xi$ 的吸引子及其点判为噪声；(5) **路径合并**：若两个保留峰值之间存在全程密度高于 $\xi$ 的连接路径，则合并为一个簇。带宽 $\sigma$ 过大易合并多峰，过小产生碎峰。

---

### 2.5 图聚类：CHAMELEON、谱聚类与 SNN（Slide 52–88, 94–97）

#### 1. 邻近图构建与稀疏化（Slide 54–56）
把样本看作顶点，常见构图方式有：$\varepsilon$-邻域图、**$k$NN 图**（有向/非对称）、**Mutual $k$NN 图**（互为近邻才连边，更保守）、全连接核图。稀疏化能减少算力并锐化簇边界，但过度剪枝会切断真实簇。

#### 2. CHAMELEON 两阶段动态建模（Slide 57–67）
静态层次聚类（如 Single/Average）用统一全局准则处理所有候选簇，容易误连或忽略簇内密度差异。CHAMELEON 分为两步：
- **Phase 1**：在稀疏 $k$NN 图上用图划分切去弱边，**故意过划分**成许多紧凑小亚簇；
- **Phase 2**：动态凝聚合并，考察候选对 $(C_i, C_j)$ 的两个相对指标：
  - **相对互连度（RI，考察总割边权）**：
    $$\text{RI}(C_i, C_j) = \frac{\text{EC}(C_i, C_j)}{\frac{1}{2}\bigl(\text{EC}(C_i) + \text{EC}(C_j)\bigr)}$$
    其中 $\text{EC}(C_i, C_j)$ 是跨簇边权总和，$\text{EC}(C_i)$ 是将 $C_i$ 近似等分二分（Balanced Bisection）的最小割边权和。
  - **相对紧密度（RC，考察平均边权）**：
    $$\text{RC}(C_i, C_j) = \frac{\bar{S}_{\text{EC}}(C_i, C_j)}{a_i \bar{S}_{\text{EC}}(C_i) + a_j \bar{S}_{\text{EC}}(C_j)}, \qquad a_i = \frac{|C_i|}{|C_i| + |C_j|}$$
    其中 $\bar{S}_{\text{EC}}$ 是对应割边上的**平均边权**。RC 防止高密度紧致簇轻易与松散邻簇合并。
  - **合并得分**：$\text{Score}(C_i, C_j) = \text{RI}(C_i, C_j) \cdot \text{RC}(C_i, C_j)^\alpha$。

#### 3. 谱聚类（Spectral Clustering，Slide 68–77, 94–95）
- **核心思想**：平衡图割是 NP-hard 问题，图拉普拉斯矩阵提供了连续松弛解。
- **五步算法**：
  1. 构建对称亲和矩阵 $W$（边权 $w_{ij} \ge 0$）；
  2. 计算对角度矩阵 $D_{ii} = \sum_j w_{ij}$ 与非归一化拉普拉斯矩阵 $L = D - W$（满足 $f^\top L f = \frac{1}{2}\sum_{i,j} w_{ij}(f_i - f_j)^2$）；
  3. 对 $L$ 做特征值分解，取**最小的 $k$ 个特征值**对应的特征向量作为列，组成 $n \times k$ 矩阵 $U$；
  4. （可选行归一化后）将 $U$ 的每一行视为第 $i$ 个顶点在 $k$ 维谱嵌入空间中的新坐标；
  5. **对 $U$ 的行向量运行 K-means**。
  > 【真知拓展】为什么取“最小”特征值？若图有 $k$ 个互不连通的连通分量，则 $L$ 恰好有 $k$ 个特征值为 $0$，对应特征向量在各分量内取常数值（分段常数），从而将图连通性直接转化为可被 K-means 轻松分开的欧氏坐标（Slide 94）。

#### 4. 共享近邻（SNN：Jarvis-Patrick 与 SNN 密度聚类，Slide 78–88）
- **核心洞察**：高维或变密度下绝对欧氏距离失效，但同簇点往往共享相似的局部邻居列表。因此仅在互为 $k$NN 的点对间连边，并把边权定义为**共享近邻数** $|k\text{NN}(p) \cap k\text{NN}(q)| \in [0, k]$。
- **Jarvis-Patrick**：要求互为 $k$NN 且共享邻居数 $\ge S$ 即连边取连通分量（对阈值 $S$ 极为敏感，$S$ 减 1 就可能把独立簇连成一片，Slide 82）。
- **SNN 密度聚类**：将 DBSCAN 逻辑搬到 SNN 相似度图上——统计 SNN 相似度超过 $\text{Eps}$ 的邻居数，达到 $\text{MinPts}$ 即为核心点并扩展。由于共享邻居数是相对上下文度量，稀疏簇也能保持较高的内部 SNN 相似度，从而有效应对**变密度与高维数据**。

---

## 三、 核心算法：教材伪代码 vs. 工程实现与复杂度推导

### 3.1 Fuzzy C-means 迭代与 1D GMM-EM 单步实现（0-indexed Python）

```python
import math


def fcm_step(points, centroids, m=2.0):
    """Fuzzy C-means 单轮更新：返回 (U, new_centroids)。"""
    n = len(points)
    k = len(centroids)
    d = len(points[0])
    power = 2.0 / (m - 1.0)
    U = [[0.0] * k for _ in range(n)]

    for i, x in enumerate(points):
        dists = [math.sqrt(sum((x[dim] - c[dim]) ** 2 for dim in range(d))) for c in centroids]
        if 0.0 in dists:
            zero_idx = dists.index(0.0)
            U[i][zero_idx] = 1.0
        else:
            for j in range(k):
                denom = sum((dists[j] / dists[l]) ** power for l in range(k))
                U[i][j] = 1.0 / denom

    new_centroids = []
    for j in range(k):
        weights = [U[i][j] ** m for i in range(n)]
        w_sum = sum(weights)
        c_j = [sum(weights[i] * points[i][dim] for i in range(n)) / w_sum for dim in range(d)]
        new_centroids.append(c_j)
    return U, new_centroids


def gaussian_1d(x, mu, var):
    return (1.0 / math.sqrt(2.0 * math.pi * var)) * math.exp(-((x - mu) ** 2) / (2.0 * var))


def gmm_em_1d_step(xs, pis, mus, vars_, reg=1e-6):
    """1D GMM 的单轮 E-step + M-step（含方差正则防坍缩）。"""
    n = len(xs)
    k = len(pis)
    gamma = [[0.0] * k for _ in range(n)]

    # E-step
    for i, x in enumerate(xs):
        weighted = [pis[j] * gaussian_1d(x, mus[j], vars_[j]) for j in range(k)]
        total = sum(weighted)
        gamma[i] = [w / total for w in weighted]

    # M-step
    new_pis, new_mus, new_vars = [], [], []
    for j in range(k):
        nk = sum(gamma[i][j] for i in range(n))
        pi_j = nk / n
        mu_j = sum(gamma[i][j] * xs[i] for i in range(n)) / nk
        var_j = sum(gamma[i][j] * (xs[i] - mu_j) ** 2 for i in range(n)) / nk + reg
        new_pis.append(pi_j)
        new_mus.append(mu_j)
        new_vars.append(var_j)
    return gamma, new_pis, new_mus, new_vars
```

### 3.2 复杂度瓶颈与缓解策略（Slide 97）
- **FCM**：每轮 $O(nKd)$，大规模可用 mini-batch。
- **GMM + EM**：每轮涉及 $n \times K$ 责任与 $d\times d$ 协方差更新，Full 协方差下 $O(nKd^2 + Kd^3)$，高维易参数爆炸，可用对角/球形协方差缓解。
- **CLIQUE**：高维子空间候选组合数随维度指数增长，依赖 Apriori 剪枝与限制最大子空间深度。
- **Spectral Clustering**：构建全连接图及特征分解耗时 $O(n^3)$、空间 $O(n^2)$，工程上必用**稀疏 $k$NN 图 + 近似特征求解器（如 Lanczos）**。
- **SNN**：瓶颈在构建精确 $k$NN 列表（暴力 $O(n^2 d)$），大规模可用近似最近邻（ANN）。

---

## 四、 高频考点、深度辨析与考场陷阱（Pitfalls）

1. **陷阱 1：课件 Slide 11 的 FCM 数值与公式笔误！**
   - 原课件 Slide 11 给出 $x=2.5, c_1=1, c_2=5, m=2$（$d_1=1.5, d_2=2.5$），却写成了 `u₁ᵐ (u₂ᵐ = 1 - u₁ᵐ)` 且结论写成 `u1 = 0.74, u2 = 0.36`——**注意 $0.74 + 0.36 = 1.10 \neq 1$！**
   - **正确推导**：FCM 约束是线性之和 $u_1 + u_2 = 1$（而非 $u_1^m + u_2^m = 1$）。代入 $m=2$：
     $$u_1 = \frac{1}{1 + (1.5/2.5)^2} = \frac{2.5^2}{1.5^2 + 2.5^2} = \frac{6.25}{8.50} \approx \mathbf{0.735}, \quad u_2 = 1 - u_1 \approx \mathbf{0.265}$$
     此时目标值为 $0.735^2 \times 2.25 + 0.265^2 \times 6.25 \approx \mathbf{1.654}$（目标值 $1.654$ 是对的，只是 $u_2$ 错印成了 $0.36$）。
2. **陷阱 2：CHAMELEON 中 RI 与 RC 的分子分母别混用**
   - **RI（相对互连度）** 全部用**边权总和**（$\text{EC}$），分母是两簇内部割边权和的**算术平均** $\frac{1}{2}(\text{EC}(C_i)+\text{EC}(C_j))$；
   - **RC（相对紧密度）** 全部用**平均边权**（$\bar{S}_{\text{EC}}$），分母是按簇大小比例 $a_i = |C_i|/(|C_i|+|C_j|)$ 的**加权平均**！
3. **陷阱 3：SOM 的“二维”是指什么？**
   - SOM 把高维数据映射到 2D 网格用于可视化，但每个网格节点的原型向量 $w_j$ 依然是 **$d$ 维**（与输入同维），否则无法计算 $\|x - w_j\|$ 找 BMU。
4. **陷阱 4：谱聚类最后的 K-means 跑在哪里？**
   - 跑在选出的 $k$ 个特征向量构成的 $n \times k$ 矩阵 $U$ 的**每一行**（即谱嵌入坐标）上，**不是**跑在原始特征向量或邻接矩阵上（Slide 77）。

---

## 五、 教材经典例题完整推演（Step-by-Step Trace）

### 例题 1：CHAMELEON 合并指标 RI 与 RC 手算（Slide 64）
簇 $C_i$（4 顶点，链边权 $8, 4, 8$）与簇 $C_j$（4 顶点，链边权 $8, 6, 8$），两簇间有 2 条跨簇边，权重均为 $2.5$：
1. **内部平衡最小割（2+2 切分，忽略跨簇边）**：
   - $C_i$ 切中间权重 $4$ 的边代价最低（切外边代价 $8$），故 $\text{EC}(C_i) = 4$，$\bar{S}_{\text{EC}}(C_i) = 4/1 = 4$；
   - $C_j$ 切中间权重 $6$ 的边，故 $\text{EC}(C_j) = 6$，$\bar{S}_{\text{EC}}(C_j) = 6/1 = 6$。
2. **跨簇连接**：2 条边权均为 $2.5$，故 $\text{EC}(C_i, C_j) = 2.5 + 2.5 = 5$，$\bar{S}_{\text{EC}}(C_i, C_j) = 5/2 = 2.5$。
3. **计算 RI 与 RC**（两簇大小相等，故 $a_i = a_j = 4/8 = 0.5$）：
   $$\text{RI}(C_i, C_j) = \frac{5}{(4 + 6)/2} = \frac{5}{5} = \mathbf{1.0}$$
   $$\text{RC}(C_i, C_j) = \frac{2.5}{0.5 \times 4 + 0.5 \times 6} = \frac{2.5}{5} = \mathbf{0.5}$$
   可见两簇虽然相对互连度高（$\text{RI}=1$），但跨簇边平均相似度明显弱于内部（$\text{RC}=0.5$），最终是否合并取决于 $\alpha$ 与停止阈值。

### 例题 2：DENCLUE 阈值 $\xi$ 对簇数的影响（Slide 40–41）
一维数据 $\{1.0, 1.4, 1.8, 4.2, 4.6, 5.0, 8.0\}$：
- 当 $\xi = 2.0$ 时：$\{1.0, 1.4, 1.8\}$ 爬升至 Peak A，$\{4.2, 4.6, 5.0\}$ 爬升至 Peak B，两峰间山谷密度低于 $2.0$，而 $8.0$ 所在峰值低于 $2.0$ $\Rightarrow$ **2 个簇 + 1 个噪声点**；
- 当阈值降至 $\xi = 1.2$ 时：Peak A 与 Peak B 之间山谷全程密度高于 $1.2$，两峰合并，但孤立点 $8.0$ 仍低于 $1.2$ $\Rightarrow$ **1 个合并簇 + 1 个噪声点**。

---

## 六、 考前自检清单

- [ ] 能写出 FCM 的隶属度与质心更新公式，准确手算 1D 算例（切记 $u_1 + u_2 = 1$），并解释 $m \to 1$ 与 $m \to \infty$ 的极端行为。
- [ ] 能写出 GMM-EM 的 E-step（后验责任）与 M-step 公式，说明协方差坍缩原因及对策，并能用 BIC 公式权衡成分数 $K$。
- [ ] 能对比 CLIQUE（Apriori 子空间剪枝、允许重叠）与 DENCLUE（核宽 $\sigma$、吸引子、阈值 $\xi$ 过滤与路径合并）。
- [ ] 能独立计算 CHAMELEON 的 $\text{RI}$ 与 $\text{RC}$，并解释为何需要 Phase 1 过划分与动态相对指标。
- [ ] 能默写谱聚类 5 步流程，说明 $L=D-W$ 取最小 $k$ 个特征向量的数学原因。
- [ ] 能解释 SNN 为何能应对高维与变密度数据，并对比 Jarvis-Patrick 与 SNN 密度聚类。
