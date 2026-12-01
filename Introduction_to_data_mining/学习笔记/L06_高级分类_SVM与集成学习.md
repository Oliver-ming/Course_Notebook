# AIAA 3111 数据挖掘导论：第 6 课 高级分类：特征选择、贝叶斯网络、SVM 与弱监督（Classification: Advanced Methods）

> **对应课件**：`PPT/L6_Classification_Advanced-updated 1023.pptx`（共 90 页，含 Session 1/2 及 Appendix 1/2）  
> **配套练习**：`../Practice/L06_高级分类_综合练习.ipynb`  
> **考纲权重 & 难度提示**：高阶分类核心专题。重点考察 **Filter / Wrapper / Embedded（LASSO 坐标下降与软阈值）区分、贝叶斯网络联合分布分解、SVM 最大间隔/松弛变量 $C$/核参数 $\gamma$/OvR vs. OvO、IF-THEN 规则覆盖率与准确率计算、弱监督学习（Self-training/Co-training/Active/TrAdaBoost/Zero-shot）以及流/序列/图分类**。

---

## 一、 本章知识框架与核心脉络

![第6课知识脉络图](images/ch06_roadmap.svg)

第 6 课从“如何挑选证据与刻画几何边界”（Session 1）跃迁至“当监督信号变弱或输入变为非表格富结构时如何分类”（Session 2），贯穿一条设计主线：**表示（Representation）$\rightarrow$ 学习目标（Objective）$\rightarrow$ 模型假设（Assumptions）$\rightarrow$ 评估（Evaluation）**。

| 模块 | 核心主题 | 关键方法与机制 | 对应课件页码 |
| :--- | :--- | :--- | :--- |
| **Session 1** | 特征选择与稀疏学习 | Filter（Fisher/MI）、Wrapper（前向/后向）、Embedded（LASSO/Elastic Net/Group LASSO） | Slide 3–13 |
| **Session 1** | 贝叶斯网络（BBN） | DAG 有向无环图 + CPT 条件概率表；联合分布分解与 4 种学习场景 | Slide 14–22, 44–45 |
| **Session 1** | 支持向量机（SVM） | 最大间隔超平面、软间隔 $\xi_i$ 与 $C$、核技巧与 RBF $\gamma$、OvR vs. OvO | Slide 23–41, 46 |
| **Session 2** | 规则与关联分类 | Coverage vs. Rule Accuracy；冲突消解；顺序覆盖与 CBA | Slide 47–58 |
| **Session 2** | 弱监督学习体系 | Self-training、Co-training、主动学习、TrAdaBoost、远程监督、零样本 | Slide 59–72, 86–87 |
| **Session 2** | 富数据结构、多分类与可解释性 | 流（VFDT/漂移）、序列（n-gram/DTW）、图（GNN/拓扑）、ECOC、LIME | Slide 73–84, 88–90 |

---

## 二、 核心概念与底层原理精讲

![第6课核心机制图](images/ch06_mechanism.svg)

### 2.1 特征选择与稀疏学习（Slide 4–13）

- **特征选择 vs. 特征工程**：特征选择从现有 $p$ 个特征中剔除**无关特征**（如学号预测 GPA）与**冗余特征**（如月收入与年收入）；特征工程则是构造更有判别力的新特征（如由每日阳性数和检测数构造阳性率）。
- **三大特征选择家族对比（Slide 5–12）**：

| 家族 | 选择信号与时机 | 计算代价 | 典型风险与局限 |
| :--- | :--- | :--- | :--- |
| **Filter（过滤式）** | 训练前用统计量打分（如 Fisher Score、互信息） | 低 | 独立评估单特征，易遗漏特征间交互作用 |
| **Wrapper（包装式）** | 迭代训练分类器，用子集验证性能反馈搜索 | 高（穷举 $2^p - 1$，常用前向/后向/混合贪心） | 极耗时，且易对子集选择本身过拟合 |
| **Embedded（嵌入式）** | 特征选择内嵌于模型训练目标中同步完成 | 中 | 强依赖具体模型与正则项形式 |

- **LASSO 与坐标下降（Coordinate Descent，Slide 8–11）**：
  - LASSO 在损失函数中加入 $L_1$ 惩罚：$\min_w \text{Prediction Error} + \lambda \|w\|_1$。
  - **重要区分（Slide 114 注释）**：LASSO 是模型目标，坐标下降是求解算法。每轮固定其余权重，仅对第 $t$ 个权重 $w_t$ 对偏残差 $r_i$ 做单变量回归并施加**软阈值（Soft-thresholding）**算子：将绝对值小于阈值的系数精确压缩为 $0$，实现自动稀疏选择。
  - **稀疏拓展**：**Elastic Net**（$L_1 + L_2$）、**Group LASSO**（组内 $L_2$、组间 $L_1$，同组特征同时入选或同时淘汰）、**Fused LASSO**（鼓励相邻特征协同变化）。
  - **防泄漏铁律**：所有特征选择步骤（哪怕是 Filter）都只能基于训练集拟合，严禁窥探验证/测试集标签。

---

### 2.2 贝叶斯网络（Bayesian Belief Networks，Slide 14–22, 44–45）

- **核心动机**：朴素贝叶斯假定给定类 $C$ 后所有特征完全条件独立，在现实中往往过强。贝叶斯网络（DAG 概率图模型）允许在变量子集间显式建模局部条件依赖。
- **两大组成部分**：
  1. **结构**：有向无环图（DAG），节点为随机变量，有向边表示直接依赖；
  2. **参数**：每个节点对应的**条件概率表（CPT）** $P(X_i \mid \text{Parents}(X_i))$。
- **联合分布分解公式（Slide 17）**：
  $$P(X_1, \dots, X_d) = \prod_{i=1}^{d} P\bigl(X_i \mid \text{Parents}(X_i)\bigr)$$
- **推断与学习（Slide 20–21, 44–45）**：
  - **精确推断**（如变量消元 Variable Elimination）在图稠密时中间因子会指数膨胀，此时改用**近似推断**（采样方法）。用于分类时即求 $\hat{y} = \arg\max_y P(Y=y \mid E=e)$。
  - **学习四场景**：(1) 结构已知+全观测 $\rightarrow$ 直接计数/MLE 填 CPT；(2) 结构已知+含隐变量 $\rightarrow$ EM 或梯度爬山（局部最优）；(3) 结构未知+全观测 $\rightarrow$ 图结构搜索或独立性检验；(4) 结构未知+全隐变量 $\rightarrow$ 最困难，尚无通用良法。

---

### 2.3 支持向量机（SVM，Slide 23–41, 46）

> 【第一性原理重讲】决策树用轴平行规则切分空间，贝叶斯模型用概率生成分布解释数据，而 **SVM 直接从几何出发**：在无限多条能分开两类的超平面中，寻找使**两类最近样本到超平面距离之和（即 Margin）最大**的边界（Maximum Marginal Hyperplane, MMH）。直觉上，最宽的“隔离带”对测试集扰动容忍度最高。

1. **硬间隔与支持向量（Slide 29–31）**：
   - 超平面 $w^\top x + b = 0$，两类边界超平面为 $w^\top x + b = \pm 1$，几何间隔宽度为 $\frac{2}{\|w\|}$。
   - 最大化间隔等价于极小化 $\frac{1}{2}\|w\|^2$，约束为 $y_i(w^\top x_i + b) \ge 1$。
   - **支持向量（Support Vectors）**：紧贴边界超平面、决定 MMH 位置的少数关键样本。SVM 的模型复杂度由支持向量个数而非原始维度决定，因此在高维小样本下依然能泛化良好。
2. **软间隔与超参数 $C$（Slide 32–34, 41）**：
   - 当数据线性不可分或含噪声时，引入非负松弛变量 $\xi_i \ge 0$：
     $$\min_{w, b, \xi} \frac{1}{2}\|w\|^2 + C \sum_{i=1}^{n} \xi_i \quad \text{s.t. } y_i(w^\top x_i + b) \ge 1 - \xi_i$$
   - **惩罚系数 $C$ 的作用**：**$C$ 越小**，对违例惩罚越轻 $\rightarrow$ 允许更多样本跨界/落入间隔内 $\rightarrow$ 间隔更宽、边界更平滑；**$C$ 越大**，容忍度越低 $\rightarrow$ 间隔更窄、紧贴训练点（易过拟合）。
3. **核技巧（Kernel Trick）与 RBF $\gamma$（Slide 35–36, 41）**：
   - 对线性不可分问题（如异或 XOR），通过非线性映射 $\phi(x)$ 升维使其线性可分。核函数 $K(x, z) = \langle \phi(x), \phi(z) \rangle$ 直接在低维计算高维内积，避免显式构造高维向量。
   - **RBF 核参数 $\gamma$**：控制单个训练样本的影响范围。**$\gamma$ 越小**影响越广，边界越平滑；**$\gamma$ 越大**影响越局部，边界越扭曲复杂（高方差）。
   - **缩放与规模警示**：SVM 目标是**凸优化**（保证全局最优），但训练前**必须标准化特征**，且核 SVM 在超大数据集上时间/显存开销随样本数剧增。
4. **多分类策略（Slide 37）**：对于 $N$ 个类别，**One-vs-Rest (OvR)** 训练 $N$ 个分类器（选决策得分最高者）；**One-vs-One (OvO)** 训练 $N(N-1)/2$ 个两两分类器（选得票最多者）。

---

### 2.4 规则分类与 CBA（Slide 48–58）

- **规则评估双指标（Slide 48–49）**：设训练集共 $N$ 条记录，规则 $R$ 的前件（IF 部分）命中 $n_{\text{cover}}$ 条，其中类别（THEN 部分）预测正确 $n_{\text{correct}}$ 条：
  $$\text{Coverage}(R) = \frac{n_{\text{cover}}}{N}, \qquad \text{Rule Accuracy}(R) = \frac{n_{\text{correct}}}{n_{\text{cover}}}$$
  **注意**：高规则准确率不代表规则很有用（可能仅覆盖极少数样本）；且规则准确率只是局部指标，全局准确率还依赖其余规则与默认规则（Default Rule）。
- **冲突消解（多条规则同时触发）**：
  - **大小排序（Size ordering）**：测试条件最多（最苛刻）的规则优先；
  - **类别排序（Class-based）**：按类别流行度或误分代价降序；
  - **规则排序（Decision list）**：按专家或规则质量指标排成有序列表，取首条命中者。
- **决策树提取 vs. 顺序覆盖（Sequential Covering）**：从决策树每条根到叶路径提取出的规则是**互斥且完备**的（Slide 50）；而顺序覆盖每次为目标类学习一条高纯度规则，按策略移除已覆盖样本（有序列表移除全部覆盖样本；单类策略仅移除已覆盖正例、保留负例作反例），迭代学习后加默认规则（Slide 51–55）。
- **CBA（Classification Based on Associations，Slide 57）**：挖掘高支持度、高置信度的类关联规则（前件为属性-值合取，后件为类标签），按置信度与支持度降序排列。因同时联合多个属性，常能克服决策树每次只看单一属性的局部贪心局限。

---

### 2.5 弱监督学习体系（Slide 59–72, 86–87）

| 学习设定 | 核心思想与流程 | 关键前提 / 典型风险 |
| :--- | :--- | :--- |
| **Self-training（自训练）** | 用 $L$ 训练 $f^{(t)}$，将 $U$ 中置信度 $>\tau$ 的伪标签样本加入 $L$ 迭代重训 | **风险**：早期错误伪标签会被后续轮次不断自我强化 |
| **Co-training（协同训练）** | 两个互补特征视图 $X^{(1)}, X^{(2)}$ 各自训练 $f_1, f_2$，互相把高置信伪标签喂给对方 | **前提**：两视图各自充分有效，且**不犯相同错误** |
| **Active Learning（主动学习）** | 学习器主动从 $U$ 中挑选最不确定/最有价值的样本询问 **Oracle（人类专家）** | 用最少标注预算换取最大性能提升（区分归纳式 SSL 与直推式 Transductive） |
| **Transfer Learning（TrAdaBoost）** | 借用源域知识服务目标域。**TrAdaBoost 核心**：目标域错分样本增权，**源域错分样本减权** | 源域错分说明与目标分布不相关，减权以抑制**负迁移（Negative Transfer）** |
| **Distant Supervision（远程监督）** | 用启发式规则/外部知识库自动批量生成标签（如含 `:-)` 推文标正） | **挑战**：标注量极大但**噪声高**（讽刺/反语） |
| **Zero-shot Learning（零样本）** | 训练时未见的新类，通过**共享语义属性空间**将视觉特征与新类原型匹配 | **关键**：语义属性作为已知类与未知新类的桥梁（广义零样本需同时区分已见与未见类） |

> 【真知拓展】半监督学习为何有时反而降低准确率？Slide 63 & 86–87 指出其成立依赖三大几何假设之一：**平滑假设（Smoothness）**、**聚类假设（Cluster，如 S3VM 穿过低密度区）** 或 **流形假设（Manifold，如图半监督）**。当无标签数据的几何聚集与真实类别边界冲突时，引入无标签数据只会把边界推向错误方向。

---

### 2.6 富数据结构、多分类与可解释性（Slide 73–84, 88–90）

1. **流数据（Stream Data，Slide 74–76）**：核心挑战是高速到达、无限长度、**单遍扫描约束（One-pass）**与**概念漂移（Concept Drifting）**。应对策略：基于最近数据块更新集成权重、使用 **VFDT / 霍夫丁树（Hoeffding Tree）** 采样建树及滑动窗口。
2. **序列数据（Sequence，Slide 77–79）**：特征向量描述“固定属性集合”，序列描述“按顺序发生的事件”。方法：(a) 特征工程（符号序列用 `n-gram` 二值/频次向量，数值序列先离散化，或用 RNN）；(b) 距离/核函数（如考虑时间伸缩对齐的 **DTW 动态时间规整**、字符串核）。
3. **图数据（Graph，Slide 80–81）**：分节点级（如网页分类）与图级（如分子毒性分类）。方法：提取拓扑特征（度、三角形数、中心性、PageRank、图直径）或用图神经网络 **GNN** 自动提取，或基于邻近度做 kNN。
4. **多分类与可解释性（Slide 82–83）**：除 OVA/AVA 外，**纠错输出码（ECOC）**为每个类分配编码位串，通过多个二分类器组合抗单点错误；可解释性除天然可解释的树/线性模型外，**LIME** 通过在待解释样本局部拟合稀疏线性代理模型（Surrogate Model），在局部保真度与可读性间取得平衡。

---

## 三、 核心算法：教材伪代码 vs. 工程实现与复杂度推导

### 3.1 软间隔 SVM 梯度近似（Hinge Loss）与 LASSO 软阈值坐标下降（0-indexed Python）

```python
def soft_threshold(rho, lam):
    """LASSO 坐标下降单变量软阈值算子。"""
    if rho < -lam:
        return rho + lam
    if rho > lam:
        return rho - lam
    return 0.0


def lasso_coordinate_descent(X, y, lam=0.1, n_iters=50):
    """
    假设 X 已做列中心化与单位方差缩放，y 已中心化。
    逐坐标最小化 (1 / (2n)) ||y - Xw||^2 + lam ||w||_1
    """
    n = len(X)
    p = len(X[0])
    w = [0.0] * p
    col_sq = [sum(X[i][j] ** 2 for i in range(n)) / n for j in range(p)]

    for _ in range(n_iters):
        for j in range(p):
            if col_sq[j] == 0:
                continue
            # 计算剔除第 j 个特征后的偏残差内积 rho_j
            rho_j = 0.0
            for i in range(n):
                pred_without_j = sum(X[i][k] * w[k] for k in range(p) if k != j)
                r_i = y[i] - pred_without_j
                rho_j += X[i][j] * r_i
            rho_j /= n
            w[j] = soft_threshold(rho_j, lam) / col_sq[j]
    return w


def rule_metrics(records, condition_fn, target_label):
    """计算 IF-THEN 规则的覆盖率 (Coverage) 与规则准确率 (Rule Accuracy)。"""
    n = len(records)
    covered = [r for r in records if condition_fn(r)]
    if n == 0 or len(covered) == 0:
        return 0.0, 0.0
    correct = sum(1 for r in covered if r[-1] == target_label)
    return len(covered) / n, correct / len(covered)
```

### 3.2 复杂度与扩展性对比
- **SVM**：线性 SVM 求解复杂度接近样本与特征数的线性/准线性；核 SVM 需构建并维护 $n \times n$ 核矩阵，内存 $O(n^2)$、求解时间通常 $O(n^2 \sim n^3)$，故在超大规模数据下受限（Slide 38, 40）。
- **Wrapper vs. Filter**：设特征数 $p$，穷举子集需训练 $2^p - 1$ 个模型；前向选择最多训练 $O(p^2)$ 个模型；Filter 仅需 $O(n p)$ 计算统计量。

---

## 四、 高频考点、深度辨析与考场陷阱（Pitfalls）

1. **陷阱 1：SVM 参数 $C$ 与 $\gamma$ 的方向切勿记反**
   - **$C$ 越大 $\rightarrow$ 惩罚越重 $\rightarrow$ 间隔越窄（过拟合风险）**；**$C$ 越小 $\rightarrow$ 容忍度越高 $\rightarrow$ 间隔越宽**。
   - **RBF $\gamma$ 越大 $\rightarrow$ 单样本高斯核越尖窄 $\rightarrow$ 局部复杂边界（过拟合风险）**。
2. **陷阱 2：LASSO 必须先做特征缩放，且坐标下降 $\neq$ LASSO**
   - LASSO 对所有权重施加相同的 $\lambda$ 惩罚；若特征量纲不同（如米 vs. 毫米），大尺度数值特征对应的权重天然较小，会不公平地逃避惩罚或被过度惩罚。
3. **陷阱 3：规则准确率 95% $\neq$ 分类器准确率 95%**
   - 若规则仅覆盖 $2\%$ 的数据（Slide 58），即便这 $2\%$ 里对了 $95\%$，其余 $98\%$ 样本仍完全依赖后续规则或默认规则，切不可将局部规则精度等同于全局性能。
4. **陷阱 4：TrAdaBoost 为什么对错分源域样本“降权”？**
   - 标准 AdaBoost 对所有错分样本增权以强迫后续模型攻克难例；但迁移学习中源域与目标域分布可能存在偏移，源域样本被目标域当前分类器错分，往往意味着它来自**分布不匹配的噪声区域**，继续增权会导致严重的**负迁移**。

---

## 五、 教材经典例题完整推演（Step-by-Step Trace）

### 例题 1：贝叶斯网络联合概率计算（Slide 16–17）
已知 DAG 结构：$F(\text{Fire}) \rightarrow S(\text{Smoke})$，且 $F, T(\text{Tampering}) \rightarrow A(\text{Alarm})$。
1. **写出联合分布分解**：
   $$P(F, T, S, A) = P(F)\,P(T)\,P(S \mid F)\,P(A \mid F, T)$$
2. **查表计算 $P(F=\text{True}, T=\text{False}, S=\text{True}, A=\text{True})$**（设 $P(F=\text{True})=0.01, P(T=\text{False})=0.98$）：
   由 Slide 16 CPT 得 $\Theta_{s\mid f=\text{T}} = 0.90$，$\Theta_{a\mid f=\text{T}, t=\text{F}} = 0.99$：
   $$P(\text{T}, \text{F}, \text{T}, \text{T}) = 0.01 \times 0.98 \times 0.90 \times 0.99 = \mathbf{0.0087318}$$

### 例题 2：规则覆盖率与准确率（Slide 49）
在 100 条记录上评估某规则，命中 20 条，其中 16 条分类正确：
- $\text{Coverage} = 20 / 100 = \mathbf{20\%}$（规则适用面较窄）
- $\text{Rule Accuracy} = 16 / 20 = \mathbf{80\%}$（命中时较为可靠，但属于特化规则，全局表现需看整个规则集）。

### 例题 3：多分类 SVM 模型数量（Slide 37）
若共有 $N = 5$ 个类别：
- **One-vs-Rest (OvR)** 需训练 $N = \mathbf{5}$ 个二分类器；
- **One-vs-One (OvO)** 需训练 $N(N-1)/2 = 5 \times 4 / 2 = \mathbf{10}$ 个二分类器。

---

## 六、 考前自检清单

- [ ] 能清晰区分 Filter、Wrapper、Embedded 三类特征选择，并解释 LASSO 软阈值为何能产生精确零权重。
- [ ] 能根据给定的有向无环图（DAG）写出联合概率分解式，区分参数学习与结构学习在有无隐变量时的复杂度。
- [ ] 能画出 SVM 硬/软间隔几何意义，准确说出 $C$、RBF $\gamma$ 增减对间隔宽度与过拟合的影响，并比较 OvR 与 OvO。
- [ ] 能区分规则覆盖率与规则准确率的分母差异，并说明顺序覆盖中“有序规则列表”与“单类规则学习”的样本移除策略差异。
- [ ] 能分辨 Self-training、Co-training、Active learning、TrAdaBoost、Distant supervision 与 Zero-shot learning 的适用场景与核心前提。
- [ ] 能说出流数据（One-pass + 概念漂移）、序列（n-gram/DTW）与图数据分类的典型特征表示方法及 LIME 的核心思想。
