# AIAA 3111 数据挖掘导论：第 7 课 聚类基础：K-means、层次聚类、DBSCAN 与评估（Cluster Analysis: Basic Concepts and Methods）

> **对应课件**：`PPT/L7_Clustering_Basic-updated 1102.pptx`（共 110 页，含 Session 1/2 及 Appendix）  
> **配套练习**：`../Practice/L07_聚类基础_综合练习.ipynb`  
> **考纲权重 & 难度提示**：聚类板块核心基础章节。计算题必考 **K-means 迭代与 SSE/SSB/SST 分解、凝聚层次聚类（Single / Complete / Average / Ward）距离矩阵更新、DBSCAN 核心点/边界点/噪声点判定、轮廓系数 $s(i)$ 手算**；概念题高频考察 **K-means++ 与 Bisecting K-means、K-means 四大失效边界、质心链接倒置（Inversion）、$k$-距离图找 $\varepsilon$、零模型置换检验（Permutation Test）**。

---

## 一、 本章知识框架与核心脉络

![第7课知识脉络图](images/ch07_roadmap.svg)

聚类分析（Cluster Analysis）是无监督学习的核心任务：在没有类别标签的情况下，使**簇内对象尽可能相似（Cohesion），簇间对象尽可能相异（Separation）**。全章遵循统一工作流：**表示（Represent）$\rightarrow$ 相似性度量（Measure Proximity）$\rightarrow$ 发现结构（Find Structure）$\rightarrow$ 有效性验证（Validate）**。

| 模块 | 核心主题 | 关键概念与算法 | 对应课件页码 |
| :--- | :--- | :--- | :--- |
| **Session 1** | 簇的语义与数据结构 | 划分 vs. 层次；互斥/重叠/模糊/部分；5 类簇模型；缩放与依赖 | Slide 1–23 |
| **Session 1** | K-means 与目标优化 | $\text{SSE}$ 目标、分配↔更新交替、单调收敛与局部最优、$O(nkdI)$ | Slide 24–32, 48, 50 |
| **Session 1** | 初始化与失效边界 | K-means++（$O(\log k)$ 近似）、Bisecting K-means；4 大失效场景 | Slide 33–47, 49 |
| **Session 2** | 凝聚层次聚类与树状图 | 自底向上合并；Single / Complete / Average / Ward / Centroid 链接 | Slide 55–73, 100–104 |
| **Session 2** | DBSCAN 密度聚类 | $\varepsilon$ 与 $\text{MinPts}$；核心/边界/噪声点；密度可达/相连；$k$-距离图 | Slide 74–85 |
| **Session 2** | 聚类评估与显著性 | 内部（SSE/SSB/Silhouette）、外部（Purity/ARI/NMI）、零模型置换检验 | Slide 86–98, 105–110 |

---

## 二、 核心概念与底层原理精讲

![第7课核心机制图](images/ch07_mechanism.svg)

### 2.1 簇的输出形式、成员语义与五大簇模型（Slide 4–23）

1. **两种输出结构（Slide 9）**：
   - **划分聚类（Partitional）**：将对象直接划分为互不相交的 $k$ 个平面组（如 K-means）。
   - **层次聚类（Hierarchical）**：生成嵌套簇的树状结构（Dendrogram），在不同高度做水平切割即可得到不同粒度的平面划分。
2. **四种成员语义（Slide 10）**：
   - **互斥（Exclusive）**：每个对象只属于唯一一个簇（标准 K-means）；
   - **重叠（Overlapping）**：一个对象可同时属于多个簇（如多主题文档）；
   - **模糊（Fuzzy）**：对每个簇都有 $[0, 1]$ 的隶属度且和为 1（Fuzzy C-means）；
   - **部分（Partial）**：允许部分对象不被分配到任何簇（DBSCAN 中的噪声点）。
3. **五类簇模型与数据表示（Slide 11–22）**：
   - **良好分离（Well-separated）**：簇内任意两点距离小于它到任何其他簇点的距离（理想化）。
   - **基于原型（Prototype-based）**：用质心（Centroid，均值）或中心点（Medoid，真实样本）代表簇，适合紧凑凸形簇。
   - **基于连通（Contiguity-based）**：通过近邻点链连接成簇（如单链），能发现不规则形状但易受桥接噪声产生**链式效应（Chaining）**。
   - **基于密度（Density-based）**：高密度区域被低密度稀疏带隔开（如 DBSCAN）。
   - **基于目标/模型（Objective/Model-based）**：显式优化数学目标（SSE）或拟合概率混合模型（GMM）。
   - **表示决定几何**：算法只看数值表示与距离度量（欧氏/曼哈顿/余弦），不做标准化会导致高量纲特征主导距离；空间/时间/图依赖结构也需体现在表示中。

---

### 2.2 K-means 算法、优化本质与改进（Slide 24–50）

- **目标函数（SSE，Within-Cluster Sum of Squared Errors）**：
  $$J = \text{SSE} = \sum_{j=1}^{k} \sum_{x_i \in C_j} \|x_i - \mu_j\|^2$$
  > 【第一性原理重讲】为什么 K-means 必须用“算术均值”作为原型？因为固定分配 $C_j$ 对 $\mu_j$ 求导并令 $\frac{\partial J}{\partial \mu_j} = -2\sum_{x_i \in C_j}(x_i - \mu_j) = 0$，唯一极小值点正是算术均值 $\mu_j = \frac{1}{|C_j|}\sum_{x_i \in C_j} x_i$（Slide 31）。若改用曼哈顿距离，最优原型则变为中位数（K-medians）。
- **两步交替与收敛性（Slide 25–28, 50）**：
  1. **分配步（Assignment）**：固定质心 $\mu_j$，将每个 $x_i$ 分配给欧氏距离最近的质心；
  2. **更新步（Update）**：固定分配，将每个质心更新为其簇内样本均值。
  每步都严格不增加目标函数 $J^{(t+1)} \le J^{(t)}$，且有限样本的划分方案总数有限，因此 **K-means 必然在有限步内收敛**；但全局最优 SSE 是 NP-hard 问题，标准算法**仅保证收敛到局部最优**，结果高度依赖初始化。
- **初始化风险与三大补救（Slide 33–39, 47）**：
  - 若有 $k$ 个等大分离簇，均匀随机选 $k$ 个点恰好每簇一个的概率仅为 $k! / k^k$（随 $k$ 急剧趋近于 0）。
  - **多次重启（Multiple Restarts）**：跑多组随机种子，取最终 SSE 最小者。
  - **K-means++**：第 1 个中心均匀随机选取；后续每个点 $x$ 被选为下一个中心的概率正比于它到当前最近已选中心的距离平方 $D(x)^2$。该初始化使得期望初始 SSE 具有 **$O(\log k)$ 的近似质量保证**（注意：这是解的质量界，不是运行时间）。
  - **Bisecting K-means（二分 K-means）**：从全部样本作为 1 个簇开始，每次挑选 SSE 最大（或样本最多）的簇跑多次 2-means 保留最佳二分，重复直至得到 $k$ 个簇，将困难的 $k$ 路初始化拆解为稳定的序列 2 路分裂。
- **空簇处理（Slide 48）**：若某次分配后质心无点落入，可重初始化为当前误差最大点、分裂高 SSE 簇，或在允许减少簇数时直接丢弃。
- **K-means 四大失效边界（Slide 40–43）**：
  1. **大小悬殊**：倾向切分大簇或吞并小簇（SSE 偏爱空间方差均衡）；
  2. **密度悬殊**：稀疏簇容易被邻近高密度簇吸收；
  3. **非球形/弯曲形状**：最近质心诱导出的是**凸 Voronoi 多边形**，必然切穿月牙/环形簇；
  4. **离群点（Outliers）**：均值对极端值极不鲁棒，质心会被严重拉偏（可用 **K-medoids** 缓解）。

---

### 2.3 凝聚层次聚类与四大链接规则（Slide 57–73, 100–104）

- **凝聚式（Bottom-up）vs. 分裂式（Top-down）**：凝聚式从每个对象自成一簇开始，反复合并最近簇对并更新距离矩阵，直至剩 1 个簇；树状图（Dendrogram）的**纵轴合并高度**记录簇间相异度，水平位置仅用于排版可读性。注意：早期贪心合并错误通常**无法在后续撤销**。
- **四大常用链接准则（Linkage Criteria）**：

| 链接规则 | 簇间距离 $D(A, B)$ 定义 | 倾向发现的簇形状 | 核心优点与风险 |
| :--- | :--- | :--- | :--- |
| **Single（单链）** | $\min_{x\in A, y\in B} d(x, y)$ | 连通型、细长/不规则 | 抗非球形；极易受桥接噪声产生**链式效应（Chaining）** |
| **Complete（全链）** | $\max_{x\in A, y\in B} d(x, y)$ | 紧凑、有界直径球形 | 抗链式；易撕裂大簇或拉长簇，受最远异常点影响大 |
| **Average（平均链）** | $(1 / (|A||B|))\sum_{x\in A}\sum_{y\in B} d(x, y)$ | 折中紧凑与连通 | 兼顾整体分离度；仍受缩放与离群点影响 |
| **Ward（离差平方和）** | 合并 $A, B$ 后导致的 **SSE 增量** | 紧凑、方差最小球形 | 层次版 K-means，效果常稳健；偏向欧氏球形簇 |

- **质心链接陷阱（Centroid Linkage Inversion，Slide 104）**：若直接用质心距 $\|\mu_A - \mu_B\|$ 合并，新合并后的质心可能移动到离第三个簇更近的位置，导致**后续合并高度低于前一次合并高度**（树状图出现**倒置 Inversion**，失去单调性），因此工程中较少作为默认首选。

---

### 2.4 DBSCAN 密度聚类（Slide 74–85）

- **核心参数**：邻域半径 $\varepsilon$ 与密度阈值 $\text{MinPts}$。**约定检查（Slide 76）**：需明确 $N_\varepsilon(p) = \{q \mid d(p, q) \le \varepsilon\}$ 是否包含 $p$ 自身（主流教科书与 `sklearn` 通常计入自身）。
- **三类点定义（先判核心点，再定边界与噪声）**：
  1. **核心点（Core Point）**：$|N_\varepsilon(p)| \ge \text{MinPts}$；
  2. **边界点（Border Point）**：非核心点，但落在至少一个核心点的 $\varepsilon$-邻域内；
  3. **噪声点（Noise Point）**：既非核心点，也不在任何核心点的邻域内（不归属任何簇）。
- **三种密度关系（Slide 78）**：
  - **直接密度可达**：$q \in N_\varepsilon(p)$ 且 $p$ 是核心点（**不对称**，当 $q$ 是边界点时不可逆）；
  - **密度可达**：存在核心点链 $p_1 \rightarrow p_2 \rightarrow \dots \rightarrow p_m$（不对称）；
  - **密度相连**：存在共同核心点 $o$，使得 $p$ 和 $q$ 均从 $o$ 密度可达（**对称关系**，DBSCAN 簇即极大密度相连点集）。
- **动态细节与 $k$-距离图选 $\varepsilon$（Slide 79, 83–84）**：
  - 算法遍历时，**最初被暂标为 Noise 的点，后续若落入邻近核心点的扩展邻域，会转正为 Border 点**！
  - **$k$-距离图（k-distance plot）**：固定 $\text{MinPts}$ 后（若 $\text{MinPts}=5$ 含自身，则取 $k = \text{MinPts} - 1 = 4$），计算每个点到其第 $k$ 近邻的距离并升序排列，寻找曲线陡峭上升的**拐点（Knee）**作为候选 $\varepsilon$。
  - **优缺点**：无需预设 $k$、可发现任意形状簇并抗噪声；但**单一全局 $(\varepsilon, \text{MinPts})$ 无法同时处理密度悬殊的多个簇**，且高维下欧氏距离退化。

---

### 2.5 聚类有效性评估与零模型检验（Slide 86–98, 105–110）

1. **三类验证维度**：内部（仅用数据与划分）、外部（对照未参与训练的参考标签）、相对（比较不同参数/重采样稳定性）。
2. **方差分解（Slide 89–90）**：对于固定数据集，总离差平方和 $\text{SST} = \text{SSE} + \text{SSB}$ 恒定，其中组间离差 $\text{SSB} = \sum_{j=1}^{k} |C_j| \|\mu_j - \mu\|^2$。随 $k$ 增大，SSE 单调下降、SSB 单调上升，因此**绝不能直接比较不同 $k$ 下的原始 SSE 大小**；**肘部法则（Elbow Heuristic）**只是观察边际收益递减拐点的启发式方法，而非“真实 $k$”的数学证明。
3. **轮廓系数（Silhouette Coefficient，Slide 91–92）**：
   对于样本 $i$，设 $a(i)$ 为其到**同簇其他点**的平均距离（凝聚度），$b(i)$ 为其到**最近其他簇所有点**的平均距离（分离度）：
   $$s(i) = \frac{b(i) - a(i)}{\max\bigl(a(i),\, b(i)\bigr)} \in [-1, 1]$$
   $s(i) \approx 1$ 表示归属极佳，$s(i) \approx 0$ 处于两簇边界，$s(i) < 0$ 提示可能被错分。
4. **外部评估指标（Slide 94）**：**Purity**（单调随 $k$ 增大而虚高）、**Entropy**、**Rand / Adjusted Rand Index (ARI)**（ARI 对随机一致做了期望校正）、**NMI**（归一化互信息）。
5. **零模型置换检验（Null Baseline / Permutation Test，Slide 95, 105–106, 110）**：即便在纯随机均匀点集上，聚类算法依然会“强行”输出看似合理的簇！因此应生成 $B$ 个随机零模型数据集运行相同流程，计算经验 $p$ 值（以越小越好的 SSE 为例）：
   $$p = \frac{1 + \#\{\text{SSE}_{\text{null}} \le \text{SSE}_{\text{obs}}\}}{B + 1}$$
   同样地，比较聚类共现矩阵 $M$（同簇为 1、异簇为 0，仅取上三角非对角元）与相似度/距离矩阵的相关性时，因矩阵元素共享节点**不独立**，必须用置换检验而非普通独立相关性检验。

---

## 三、 核心算法：教材伪代码 vs. 工程实现与复杂度推导

### 3.1 K-means（含 SSE 记录）与 DBSCAN（0-indexed Python 实现）

```python
import math


def euclidean(p, q):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p, q)))


def kmeans(points, init_centroids, max_iter=100):
    """标准 K-means 迭代：返回 (assignments, centroids, sse)。"""
    k = len(init_centroids)
    centroids = [list(c) for c in init_centroids]
    d = len(points[0])
    assignments = [-1] * len(points)

    for _ in range(max_iter):
        # 1. 分配步
        new_assign = []
        for x in points:
            dists = [sum((x[dim] - c[dim]) ** 2 for dim in range(d)) for c in centroids]
            new_assign.append(dists.index(min(dists)))
        if new_assign == assignments:
            break
        assignments = new_assign

        # 2. 更新步
        for j in range(k):
            members = [points[i] for i, a in enumerate(assignments) if a == j]
            if members:
                centroids[j] = [
                    sum(m[dim] for m in members) / len(members) for dim in range(d)
                ]

    sse = sum(
        sum((points[i][dim] - centroids[assignments[i]][dim]) ** 2 for dim in range(d))
        for i in range(len(points))
    )
    return assignments, centroids, sse


def dbscan(points, eps, min_pts):
    """标准 DBSCAN（N_eps(p) 包含 p 自身）：噪声标签为 -1，簇标签从 0 开始。"""
    n = len(points)
    labels = [None] * n  # None=未访问, -1=噪声, >=0=簇ID

    def region_query(idx):
        return [j for j in range(n) if euclidean(points[idx], points[j]) <= eps]

    cluster_id = 0
    for i in range(n):
        if labels[i] is not None:
            continue
        neighbors = region_query(i)
        if len(neighbors) < min_pts:
            labels[i] = -1  # 暂标为噪声，后续可能被核心点吸收为边界点
            continue

        labels[i] = cluster_id
        queue = [nb for nb in neighbors if nb != i]
        head = 0
        while head < len(queue):
            q = queue[head]
            head += 1
            if labels[q] == -1:
                labels[q] = cluster_id  # 暂标噪声转正为边界点
            if labels[q] is not None:
                continue
            labels[q] = cluster_id
            q_neighbors = region_query(q)
            if len(q_neighbors) >= min_pts:
                for nb in q_neighbors:
                    if labels[nb] is None or labels[nb] == -1:
                        queue.append(nb)
        cluster_id += 1
    return labels
```

### 3.2 算法时空复杂度参考（Slide 32, 72, 108）
- **K-means**：时间 $O(n \cdot k \cdot d \cdot I)$，空间 $O((n + k)d)$，线性可扩展性最好。
- **稠密凝聚层次聚类**：存储成对距离矩阵需 **$O(n^2)$ 内存**，朴素实现反复扫描矩阵耗时 **$O(n^3)$**（部分链接用优先队列可优化至 $O(n^2 \log n)$ 或 $O(n^2)$）。
- **DBSCAN**：低维下配合空间索引（如 KD-Tree / R-Tree）邻域查询可接近 **$O(n \log n)$**；无索引或高维退化为 **$O(n^2)$**。
- **直接计算轮廓系数**：需成对距离，复杂度为 **$O(n^2)$**。

---

## 四、 高频考点、深度辨析与考场陷阱（Pitfalls）

1. **陷阱 1：DBSCAN 的 `MinPts` 是否包含自身？**
   - 若包含自身，孤立点 $|N_\varepsilon(p)| = 1$，因此 $\text{MinPts} = 5$ 时在 $k$-距离图中应查第 $k = 4$ 近邻距离（Slide 84 明确指出 `k=4 excludes the point itself; MinPts=5 includes it`）。考场计算前务必先看清题干约定！
2. **陷阱 2：边界点与噪声点的动态转化**
   - 严禁认为“只要某点在遍历时邻居数 $<\text{MinPts}$，它就永远是噪声点”。如果之后邻近核心点扩展过来，它会从暂定噪声变成边界点；且一个边界点若同时落在两个核心点邻域内，其最终归属可能取决于遍历顺序（核心点归属则是确定唯一的）。
3. **陷阱 3：K-means++ 的 $O(\log k)$ 到底指什么？**
   - 它指初始中心期望 SSE 不超过全局最优 SSE 的 $O(\log k)$ 倍（**解质量近似比**），绝不是运行时间复杂度（Slide 39）。
4. **陷阱 4：凝聚层次聚类中“所有链接共享初始距离矩阵”**
   - 第一步合并最近的两个单点时，Single、Complete、Average 的选择完全一致；只有当簇内包含多个点之后，不同链接公式才会导致更新后的距离矩阵分道扬镳（Slide 61, 69）。

---

## 五、 教材经典例题完整推演（Step-by-Step Trace）

### 例题 1：1D K-means 迭代与 SSE 计算（Slide 30）
数据 $X = \{1, 2, 3, 8, 9, 10\}$，$k = 2$，初始质心 $\mu_1 = 2, \mu_2 = 8$：
1. **分配步**：$1,2,3$ 距 $2$ 更近 $\rightarrow C_1=\{1,2,3\}$；$8,9,10$ 距 $8$ 更近 $\rightarrow C_2=\{8,9,10\}$。
   - **更新前 SSE**：$(1-2)^2+(2-2)^2+(3-2)^2 + (8-8)^2+(9-8)^2+(10-8)^2 = 1+0+1+0+1+4 = \mathbf{7}$。
2. **更新步**：$\mu_1 = (1+2+3)/3 = \mathbf{2}$，$\mu_2 = (8+9+10)/3 = \mathbf{9}$。
   - **更新后 SSE**：$(1-2)^2+(2-2)^2+(3-2)^2 + (8-9)^2+(9-9)^2+(10-9)^2 = 1+0+1+1+0+1 = \mathbf{4}$。
3. **下一轮分配**：簇划分不变，算法收敛停止。

### 例题 2：凝聚层次聚类距离矩阵更新（Slide 69）
已知 $d(x_1, x_2)=2, d(x_1, x_3)=4, d(x_2, x_3)=7$。最小非对角元为 $2$，合并 $A=\{x_1, x_2\}$。更新 $D(A, x_3)$：
- **Single**：$\min(4, 7) = \mathbf{4}$
- **Complete**：$\max(4, 7) = \mathbf{7}$
- **Average**：$(4 + 7)/2 = \mathbf{5.5}$

### 例题 3：SSE、SSB 与 SST 分解（Slide 90）
设 $X=\{1, 2, 4, 5\}$，全局均值 $\mu = 3$；划分 $C_1=\{1,2\}$（$\mu_1=1.5$），$C_2=\{4,5\}$（$\mu_2=4.5$）：
- $\text{SSE} = (1-1.5)^2 + (2-1.5)^2 + (4-4.5)^2 + (5-4.5)^2 = 0.25 \times 4 = \mathbf{1}$
- $\text{SSB} = 2(1.5-3)^2 + 2(4.5-3)^2 = 2(2.25) + 2(2.25) = \mathbf{9}$
- $\text{SST} = \text{SSE} + \text{SSB} = 1 + 9 = \mathbf{10}$（验证总离差 $(1-3)^2+(2-3)^2+(4-3)^2+(5-3)^2 = 4+1+1+4 = 10$）。

---

## 六、 考前自检清单

- [ ] 能写出 K-means 目标函数，并证明固定划分时使 SSE 最小的原型必为算术均值。
- [ ] 能对比随机初始化、多次重启、K-means++（$D(x)^2$ 采样）与 Bisecting K-means 的原理，并列举 K-means 失效的 4 种几何场景。
- [ ] 能手动执行 Single、Complete、Average 链接的距离矩阵合并更新，并解释 Ward 链接含义与 Centroid 链接倒置现象。
- [ ] 能准确判定 DBSCAN 中的核心点、边界点与噪声点，区分密度直达、密度可达（非对称）与密度相连（对称），并说明 $k$-距离图如何选取 $\varepsilon$。
- [ ] 能手算 $\text{SSE}$、$\text{SSB}$、$\text{SST}$ 与轮廓系数 $s(i)$，理解为何随机数据也能产生假簇以及零模型置换检验的 $p$ 值公式。
