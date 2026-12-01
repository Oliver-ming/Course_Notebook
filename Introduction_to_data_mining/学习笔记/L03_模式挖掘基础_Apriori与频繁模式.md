# AIAA 3111 数据挖掘导论：第 3 课 模式挖掘基础：Apriori 与频繁模式（Pattern Mining: Basic Concepts and Methods）

> **对应课件**：`PDF/L3-PatternMining1-updated 0920.pdf`（共 113 页）  
> **配套练习**：`../Practice/L03_模式挖掘基础_综合练习.ipynb`  
> **考纲权重 & 难度提示**：期中**绝对核心重头戏**（约占期中 30%–35%）。必考手推题：**Apriori 自连接与剪枝**、**ECLAT 垂直交集与 Diffset**、**FP-Tree 构建与条件模式基递归**、**闭频繁项集（Closed）vs 极大频繁项集（Maximal）判定**、**Lift 与零不变测度（Kulc + IR）计算**。

---

## 一、 本章知识框架与核心脉络

![第3课知识脉络图](images/ch03_roadmap.svg)

本章（Slides 1–113）围绕频繁模式挖掘的三大核心问题展开：**如何高效搜索（Search：Apriori / ECLAT / FP-Growth）**、**如何无损/有损压缩输出（Compress：Closed / Maximal）**、以及**如何科学评估规则的真实关联度（Evaluate：Lift / χ² / Null-Invariant Measures）**。

---

## 二、 核心概念与底层原理精讲

### 2.1 事务数据库、支持度、置信度与组合爆炸（Slides 4–24）

* **事务与项集（Slides 8–16）**：事务数据库 $TDB$ 由若干 `(TID, Items)` 组成。含 $k$ 个项的集合称为 $k$-项集。包含 $k$ 个项的单条事务共支持 $2^k - 1$ 个非空子集（**支持度 = 包含该项集的事务数**，不要求精确相等，允许事务含额外项）。
  * 绝对支持度 $\sup(X)$：包含 $X$ 的事务条数；相对支持度 $s(X) = \sup(X)/N$。
  * **事务单元决定支持度语义（Slide 10）**：同一批共享单车日志，按“单次骑行”、按“用户-天”或按“站点-小时”聚合，得到的支持度回答完全不同的业务问题。
* **关联规则两阶段挖掘（Slides 17–22）**：
  1. 找出所有满足 $s(X) \ge \text{minsup}$ 的频繁项集；
  2. 对每个频繁 $k$-项集，将其拆分为非空互斥的 $X$ 与 $Y$（共 $2^k - 2$ 条候选规则），过滤保留 $\text{conf}(X \Rightarrow Y) = s(X \cup Y) / s(X) \ge \text{minconf}$ 的强规则。
  * **关键性质**：支持度对项集是**对称的**（$s(X\cup Y) = s(Y\cup X)$），而置信度是**有方向的**（分母为左侧前件的支持度 $\sup(X)$）。
* **组合搜索空间爆炸（Slides 23–24）**：若共有 $d$ 个不同项，非空项集总数达 $2^d - 1$（$d=100$ 时超过 $10^{30}$），且长模式（如 $T_1=\{a_1,\dots,a_{50}\}, T_2=\{a_1,\dots,a_{100}\}$）在 $\text{minsup}=1$ 时会生成 $2^{100}-1$ 个频繁项集，无法直接枚举存储。

### 2.2 输出压缩：Closed（闭）vs. Maximal（极大）频繁项集（Slides 25–28, 80–83）

| 压缩类型 | 严格定义 | 压缩性质与信息保留 | 经典代表 |
| :--- | :--- | :--- | :--- |
| **闭频繁项集 (Closed)** | $X$ 频繁，且**不存在真超集** $Y \supset X$ 使得 $\sup(Y) = \sup(X)$ | **无损压缩**：可精确恢复任意频繁子集的支持度：$\sup(X) = \max\{\sup(Y) : Y \in \text{Closed}, X \subseteq Y\}$ | `CLOSET+`, `CHARM` |
| **极大频繁项集 (Maximal)** | $X$ 频繁，且**不存在频繁真超集** $Y \supset X$ | **有损压缩**：仅保留频繁边界，可知子集是否频繁，但**丢失其精确支持度** | Max-patterns |

> 【第一性原理重讲】为什么 **Every Maximal is Closed**（极大必闭，闭未必极大）？  
> 用反证法：若 $X$ 是极大的但不是闭的，则存在真超集 $Y \supset X$ 满足 $\sup(Y) = \sup(X) \ge \text{minsup}$，这意味着 $Y$ 也是**频繁真超集**，直接矛盾于 $X$ 的极大性！反之，若 $X$ 支持度为 5，无支持度为 5 的超集，但存在支持度为 3（仍 $\ge \text{minsup}$）的超集，则 $X$ **闭而不极大**（Slide 28）。

### 2.3 向下封闭性与三大挖掘算法家族（Slides 29–79）

* **向下封闭性（Downward Closure / Apriori Property, Slides 30–32）**：
  $$\forall Y \subset X \implies \sup(Y) \ge \sup(X)$$
  逆否命题：**若任一子集非频繁，则其所有超集必非频繁**。这是所有频繁模式剪枝算法的基石（注意：**Confidence 不满足向下封闭性**！）。
* **家族 1：Apriori（水平 BFS，Slides 33–38, 54–59）**：
  * **机制**：逐层由 $F_{k-1}$ 自连接生成 $C_k$（仅合并前 $k-2$ 项字典序相同者，避免重复），再用 $F_{k-1}$ 对每个候选的全部 $(k-1)$-子集做**子集剪枝**，最后扫描 $TDB$ 精确计数。
  * **两大优化**：
    1. **Partitioning（仅 2 次磁盘扫描, Slides 55–56）**：定理——若 $X$ 全局频繁（$\sup_D(X) \ge \sigma|TDB|$），则 $X$ 至少在一个分区内局部频繁（$\sup_i(X) \ge \sigma|TDB_i|$，注意用**同一相对阈值 $\sigma$**）。Scan 1 各分区在内存挖局部频繁集并取并集得 $C$（无假阴性）；Scan 2 扫全库验证 $C$ 去除假阳性。
    2. **DHP（Direct Hashing and Pruning, Slides 57–58）**：首遍扫描计数 1-项集的同时将所有 2-项集哈希到桶中累加桶计数。若某桶计数 $< \text{minsup}$，则该桶内所有 2-项集必非频繁（上界剪枝：$\sup(X) \le \text{bucketCount}[\text{hash}(X)]$）。
* **家族 2：ECLAT（垂直 DFS，Slides 60–65）**：
  * 将水平表转为垂直 `TID-list` $t(X)$，支持度计算简化为集合交集 $\sup(X \cup Y) = |t(X) \cap t(Y)|$。
  * 按固定项序划分**前缀等价类（Equivalence Classes）**深度优先搜索。
  * **Diffset 加速（Slide 64）**：在稠密数据上，记录父节点扩展到子节点时“丢失的 TID”：$\Delta(e \to ce) = t(e) - t(ce)$，大幅压缩内存。
* **家族 3：FP-Growth（前缀树投影增长，Slides 66–79）**：
  * **仅 2 次全库扫描，零全局候选集**：Scan 1 统计频次并构建按频次降序排列的 `f-list`；Scan 2 过滤非频繁项、按 `f-list` 重排每条事务并插入 **FP-tree**（共享前缀累加计数，不同前缀后的同名项绝不合并，由 Header Table 链表串联）。
  * **条件模式基（Conditional Pattern Base）**：按 `f-list` **自底向上**选取后缀项 $p$，沿链表追踪每个 $p$ 节点到根的前缀路径（权重等于该 $p$ 节点计数），统计条件频次并剔除非频繁项，递归构建条件 FP-tree。
  * **单前缀路径优化（Slides 74–75）**：若条件 FP-tree 退化为单一路径（如 `f:3 → c:3 → a:3`），直接输出其非空子集组合（$2^3 - 1 = 7$ 个）拼接后缀，一步到位。
  * **外存大数据扩展（Slide 77）**：当全局 FP-tree 放不进内存时，可用 **Parallel Projection**（并行投影，空间换并行度）或 **Partition Projection**（分区增量传递投影，省空间）。

### 2.4 超越 Support-Confidence：Lift、$\chi^2$ 与零不变性测度（Slides 84–111）

* **高置信度陷阱（Slide 85）**：学校学生中打篮球且吃麦片占 40%，打篮球占 60%，则 $\text{conf}(\text{篮球} \Rightarrow \text{麦片}) = 400/600 = 66.7\%$。但全体学生吃麦片比例高达 $75\% > 66.7\%$！因此 $\text{lift} = 0.667 / 0.75 = 0.889 < 1$，二者实际上是**负相关**。
* **零事务（Null-Transactions）与零不变性（Null-Invariance, Slides 88–93, 105–111）**：
  设 2×2 列联表中 $a = \sup(AB),\; b = \sup(A\bar{B}),\; c = \sup(\bar{A}B),\; d = \sup(\bar{A}\bar{B})$，$N = a+b+c+d$。在稀疏大库中，$d$（既不含 $A$ 也不含 $B$ 的零事务）往往极大且不稳定。
  * **Lift** $= \frac{aN}{(a+b)(a+c)}$ 与 **$\chi^2$** 均依赖 $d$ 和 $N$，**不具备零不变性**（加入十万条零事务会把本不相关的两项变成 $\text{Lift}=8.44, \chi^2=670$）。
  * **五大零不变测度（公式中不含 $d$ 和 $N$）**：
    1. **Jaccard**：$a / (a+b+c)$
    2. **Cosine**：$a / \sqrt{(a+b)(a+c)}$
    3. **All-confidence**：$\min\bigl(a/(a+b),\; a/(a+c)\bigr)$
    4. **Max-confidence**：$\max\bigl(a/(a+b),\; a/(a+c)\bigr)$
    5. **Kulczynski (Kulc)**：$\frac{1}{2}\bigl(a/(a+b) + a/(a+c)\bigr)$（双向置信度均值，推荐搭配不平衡比 $\text{IR} = \frac{|b - c|}{a + b + c}$ 使用，区分对称强关联与导师-学生式非对称强关联）。

---

## 三、 核心算法：教材伪代码 vs. 工程实现与复杂度推导

![第3课核心机制图](images/ch03_mechanism.svg)

### 3.1 1-indexed 教材伪代码（Apriori 候选生成 `apriori_gen`）

```text
Algorithm: AprioriGen(F[k-1])   // Each itemset in F[k-1] is 1-indexed and sorted
Input:  Frequent (k-1)-itemsets F[k-1]
Output: Candidate k-itemsets C[k]

1. C[k] <- ∅
2. for each l1 in F[k-1] do
3.     for each l2 in F[k-1] do
4.         if l1[1..k-2] = l2[1..k-2] and l1[k-1] < l2[k-1] then
5.             c <- l1 ∪ {l2[k-1]}          // Join step
6.             if not HasInfrequentSubset(c, F[k-1]) then
7.                 C[k] <- C[k] ∪ {c}       // Prune step
8. return C[k]
```

### 3.2 0-indexed Python 工程实现（Apriori 完整版 + 零不变性评估）

```python
from itertools import combinations


def apriori(transactions, minsup_count):
    """完整 Apriori 算法：返回 {k: {tuple(sorted_items): support_count}}。"""
    tx_sets = [set(tx) for tx in transactions]
    item_counts = {}
    for t in tx_sets:
        for item in t:
            item_counts[item] = item_counts.get(item, 0) + 1

    f_prev = {
        (item,): cnt
        for item, cnt in sorted(item_counts.items())
        if cnt >= minsup_count
    }
    results = {}
    if not f_prev:
        return results
    results[1] = f_prev
    k = 2

    while f_prev:
        prev_list = sorted(f_prev.keys())
        prev_set = set(prev_list)
        candidates = []
        n_prev = len(prev_list)
        for i in range(n_prev):
            for j in range(i + 1, n_prev):
                l1, l2 = prev_list[i], prev_list[j]
                if l1[:-1] == l2[:-1]:
                    cand = l1 + (l2[-1],)
                    # 子集剪枝：检查所有 k-1 子集是否均在 F_{k-1}
                    if all(sub in prev_set for sub in combinations(cand, k - 1)):
                        candidates.append(cand)
                else:
                    break  # 已按字典序排序，前缀不同可提前终止内层循环

        if not candidates:
            break

        cand_counts = {c: 0 for c in candidates}
        for t in tx_sets:
            for c in candidates:
                if set(c).issubset(t):
                    cand_counts[c] += 1

        f_curr = {c: cnt for c, cnt in cand_counts.items() if cnt >= minsup_count}
        if not f_curr:
            break
        results[k] = f_curr
        f_prev = f_curr
        k += 1
    return results


def eval_null_invariant(a, b, c):
    """输入 2x2 列联表的 a, b, c，返回 Jaccard, Cosine, Kulc 与 IR。"""
    jaccard = a / (a + b + c)
    cosine = a / ((a + b) * (a + c)) ** 0.5
    kulc = 0.5 * (a / (a + b) + a / (a + c))
    ir = abs(b - c) / (a + b + c)
    return {"Jaccard": jaccard, "Cosine": cosine, "Kulc": kulc, "IR": ir}
```

* **复杂度推导**：设最大频繁项集长度为 $L$，数据库有 $n$ 条事务，第 $k$ 层有 $|F_{k-1}|$ 个频繁项集与 $|C_k|$ 个候选。自连接最坏为 $O(|F_{k-1}|^2 \cdot k)$，子集剪枝对每个候选检查 $k$ 个子集耗时 $O(|C_k| \cdot k^2)$，扫库计数耗时 $O(n \cdot |C_k| \cdot k)$。在稠密低阈值场景下 $|C_2| = O(|F_1|^2)$ 会成为瓶颈，这也是 FP-Growth 与 ECLAT 诞生的直接动因。

---

## 四、 高频考点、深度辨析与考场陷阱（Pitfalls）

1. **陷阱 1：FP-Tree 中把不同前缀后的同名项合并成一个节点（自测卷 Q5C）**
   * *辨析*：**错误**！FP-Tree 仅合并**共享相同有序前缀**的路径。如 `f, b` 与 `c, b, p` 中的两个 `b` 节点各自独立存在，通过 Header Table 的链表指针串联。
2. **陷阱 2：Apriori 规则生成误以为“Confidence 也满足向下封闭性”（Slide 31）**
   * *辨析*：支持度 $\sup(X)$ 随项集增大单调不增，但置信度 $\text{conf}(X \Rightarrow Y) = \sup(X \cup Y)/\sup(X)$ 分子分母同时变化，**不满足**向下封闭性（注：在同一频繁项集 $Z$ 内部拆分规则时，若把后件 $Y$ 的子集移到前件 $X$，分母变小导致置信度单调不减，但这仅限于固定 $Z$ 内部）。
3. **陷阱 3：混淆 Closed 与 Maximal 的判定（Slides 27–28 & 参考题 Q7b）**
   * *口诀*：**“闭看等支持度超集，极大看频繁超集”**。若 $\{A, B\}$ 支持度为 3，且 $\{A, B, D\}$ 支持度也为 3，则 $\{A, B\}$ 既不闭也不极大；若 $\{A, D\}$ 支持度为 4，无超集支持度为 4，但 $\{A, B, D\}$ 支持度为 3（仍 $\ge 3$），则 $\{A, D\}$ **闭而不极大**。
4. **陷阱 4：Partitioning 中各分区使用全局绝对支持度计数（Slide 55）**
   * *辨析*：必须使用**相同的相对支持度阈值 $\sigma$**（即第 $i$ 分区局部阈值为 $\sigma |TDB_i|$），若错用全局绝对计数会导致大量假阴性漏报！

---

## 五、 教材经典例题完整推演（Step-by-Step Trace）

**例题（源自 Slides 68–74）**：给定 $TDB$（5 条事务），$\text{minsup} = 3$：
`T100: {f,a,c,d,g,i,m,p}`, `T200: {a,b,c,f,l,m,o}`, `T300: {b,f,h,j,o,w}`, `T400: {b,c,k,s,p}`, `T500: {a,f,c,e,l,p,m,n}`。

**完整推演**：
1. **Scan 1 与 `f-list`**：统计频次得 $f:4, c:4, a:3, b:3, m:3, p:3$（其余 $d,g,i,l,o,h,j,w,k,s,e,n$ 均 $<3$ 被剔除）。按频次降序排得 `f-list = f-c-a-b-m-p`。
2. **Scan 2 重排事务并建树**：
   * `T100 -> [f, c, a, m, p]`
   * `T200 -> [f, c, a, b, m]`
   * `T300 -> [f, b]`
   * `T400 -> [c, b, p]`
   * `T500 -> [f, c, a, m, p]`
   建树后根下有两棵子树：`f:4`（下挂 `c:3 -> a:3 -> [m:2 -> p:2, b:1 -> m:1]` 与 `b:1`）以及 `c:1 -> b:1 -> p:1`。
3. **自底向上挖掘（以 `p` 和 `m` 为例）**：
   * **后缀 `p`**：追踪 `p` 链表得条件模式基 `{fcam: 2, cb: 1}`。条件频次 $c:3, f:2, a:2, m:2, b:1$，仅 $c$ 满足 $\ge 3$，故产出 `{cp: 3}`（加上单身 `{p: 3}`）。
   * **后缀 `m`**：条件模式基 `{fca: 2, fcab: 1}`。条件频次 $f:3, c:3, a:3, b:1$，剔除 $b$ 后条件 FP-tree 退化为**单前缀路径** `<f:3 -> c:3 -> a:3>`，直接枚举非空子集拼接 `m` 得：`{fm:3, cm:3, am:3, fcm:3, fam:3, cam:3, fcam:3}`！

---

## 六、 考前自检清单

- [ ] 能否手推 Apriori 从 $F_1 \to C_2 \to F_2 \to C_3 \to F_3$ 的完整自连接与子集剪枝过程？
- [ ] 能否解释 Partitioning 为何仅需 2 次磁盘扫描且绝对无假阴性？DHP 的桶计数剪枝为何安全？
- [ ] 能否手推 ECLAT 的垂直交集与 Diffset 计算？
- [ ] 能否从原始事务表出发，手算 `f-list`、画出 FP-tree、写出任意后缀项的条件模式基与条件 FP-tree？
- [ ] 给定支持度表，能否快速判定哪些项集是 Closed、哪些是 Maximal，并从 Closed 集合恢复任意子集的支持度？
- [ ] 能否区分 Lift / $\chi^2$ 与五大零不变测度的适用边界，并解释为何建议 `Kulc + IR` 联用？
