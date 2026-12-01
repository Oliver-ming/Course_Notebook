# AIAA 3111 数据挖掘导论：第 4 课 高级模式挖掘：FP-Growth 深化、约束下推、序列与图模式（Pattern Mining: Advanced Methods）

> **对应课件**：`PDF/L4-PatternMining2-updated 0927.pdf`（共 93 页）  
> **配套练习**：`../Practice/L04_高级模式挖掘_综合练习.ipynb`  
> **考纲权重 & 难度提示**：期中/期末**拉分压轴章节**（约占期中 20%–25%）。核心高频大题：**GSP 长度-2 候选生成与长度-3 剪枝辨析**（参考题 Q8 原型）、**PrefixSpan 后缀投影**、**五大约束性质判定与安全下推（尤其 Convertible 约束与 Apriori 的冲突）**、**Kulczynski 解决负相关零事务反转**、**gSpan 最小 DFS 编码与右最路径扩展**。

---

## 一、 本章知识框架与核心脉络

![第4课知识脉络图](images/ch04_roadmap.svg)

L03 聚焦于“平坦项集 + 单一支持度 + 无序事务”，而 L04（Slides 1–93）将其全面拓展至真实复杂场景：**Part 1** 引入概念层次、多维度谓词、稀有/负相关模式与五大约束下推；**Part 2** 将“无序集合”升级为**有序序列（GSP / PrefixSpan）**与**图结构（AGM / FSG / gSpan / CloseGraph）**。

---

## 二、 核心概念与底层原理精讲

### 2.1 Part 1：多层、多维、稀有与负相关模式（Slides 5–15, 41–45）

1. **多层关联规则与祖先冗余过滤（Slides 6–8, 42）**：
   * 概念层次（如 `milk → 2% milk`）：若采用统一支持度（Uniform minsup），底层细粒度项极易被漏掉；通常采用**逐层递减支持度（Level-reduced minsup）**，并用最低层阈值做共享候选下推。
   * **祖先冗余过滤（Redundancy Filtering）**：若祖先规则 `milk ⇒ wheat bread [s=8%, c=70%]`，且已知 `2% milk` 占总牛奶销量的 $1/4$，则预期后代规则支持度约为 $8\% \times 1/4 = 2\%$。若观测到 `2% milk ⇒ wheat bread [s=2%, c=72%]`，由于支持度与置信度均未显著偏离祖先预期，应**剪去后代规则**。
2. **多维关联规则（Slides 10–11）**：
   * **单维（Single-dimensional）**：仅涉及一个重复谓词，如 `buys(X, milk) ⇒ buys(X, bread)`。
   * **维间（Inter-dimensional）**：无重复谓词，如 `age(X, 18-25) ∧ occupation(X, student) ⇒ buys(X, coke)`。
   * **混合维（Hybrid-dimensional）**：至少一个谓词重复出现，如 `age(X, 18-25) ∧ buys(X, popcorn) ⇒ buys(X, coke)`。
3. **稀有模式 vs. 负相关模式（Slides 12–15, 43, 45）**：
   * **稀有模式**：支持度极低但价值高（如劳力士手表），需采用**分组自定义最小支持度**（如 `{diamond, watch}: 0.05%` vs `{bread, milk}: 5%`）。
   * **负相关模式**：$A$ 和 $B$ 各自频繁，但极少同时出现。若用非零不变的支持度乘积定义 $\sup(A\cup B) \ll \sup(A)\times\sup(B)$，在 $N=200$ 时成立，但加入 19,800 条零事务后（$N=20,000$），$s(A\cup B)=0.00005 > s(A)s(B)=0.000025$，**结论竟然反转**！
   * **正确定义**：必须使用零不变测度 **Kulczynski**，即 $A, B$ 频繁且 $\text{Kulc}(A, B) = \frac{1}{2}\bigl(P(B|A) + P(A|B)\bigr) < \epsilon$。上述例子中无论 $N=200$ 还是 $20,000$，$\text{Kulc}$ 恒等于 $0.01$。

### 2.2 基于约束的模式挖掘与五大性质（Slides 16–40, 46–48）

将用户约束深度下推（Push Deep）到挖掘搜索过程中，可分为**模式空间剪枝**与**数据空间剪枝**两大类：

| 约束类别 | 数学定义（$S \subset S'$） | 搜索剪枝动作 | 典型示例（假设 `price > 0`） |
| :--- | :--- | :--- | :--- |
| **反单调 (Anti-monotone)** | $S$ 不满足 $\implies S'$ 必不满足 | 立即终止该分支生长 | $\sup(S) \ge \sigma$、$\text{sum}(S.\text{price}) \le v$、$\text{range}(S.\text{profit}) \le 15$ |
| **单调 (Monotone)** | $S$ 满足 $\implies S'$ 必满足 | 后续超集无需再检验该约束 | $\text{sum}(S.\text{price}) \ge v$、$\min(S.\text{price}) \le v$、$\text{range}(S.\text{profit}) \ge 15$ |
| **简明 (Succinct)** | 可在挖掘前通过直接操作数据精确强制 | 直接过滤数据或锚定投影项 | 含项 $i$、不含项 $i$、$\min(S.\text{price}) \le v$ |
| **可转换 (Convertible)** | 对项按特定序排列后变为(反)单调 | **仅限有序前缀增长**（如 FP-Growth） | $\text{avg}(S.\text{profit}) > 20$（按利润降序变为可转换反单调） |
| **数据反单调 (Data anti-monotone)** | 事务 $t$ 无法支持 $p$ 下任何满足约束的扩展 | 从当前投影库中**直接删除事务 $t$** | $\text{sum}(S.\text{profit}) \ge 25$、$\text{range}(S.\text{profit}) > 25$、$\min(S.\text{price}) \le v$ |

> 【第一性原理重讲】为什么 **可转换约束（如 $\text{avg}(S.\text{profit}) > 20$）不能直接用于 Apriori 的全子集剪枝（Slides 25–26）**？  
> 按利润降序 `<a(40), g(30), h(5), b(0), f(-5), ...>` 排列时，在前缀增长树上，一旦前缀平均利润 $\le 20$，后续加入的项利润更低，均值绝无可能回升，因此**前缀剪枝安全**。但在 Apriori 的子集格中，$\text{avg}(gf)=12.5 < 20$ 且 $\text{avg}(af)=17.5 < 20$，两者都被 Apriori 剪掉后，就**无法连接生成** $\text{avg}(agf) = (40+30-5)/3 = 21.7 > 20$ 的合法模式！因此重排序只对**前缀增长**安全，对 Apriori 失效。

* **多约束冲突处理（Slides 35–36）**：若两约束所需排序冲突（如 $\text{avg}(\text{profit}) > 20$ 需利润降序，而 $\text{avg}(\text{price}) < 50$ 需价格升序），应先按**剪枝能力更强**的约束全局排序下推，再在生成的投影数据库中按另一约束重排。

### 2.3 Part 2：序列模式挖掘：GSP 与 PrefixSpan（Slides 50–68）

* **序列表示法（Slides 51–56）**：
  * 序列是由有序事件（Element）构成的列表，记作 $\langle e_1 e_2 \dots e_m \rangle$。每个事件 $e_i$ 是一个无序项集（通常用括号括起并按字母序排列，单元素事件可省括号）。
  * **长度（Length）**通常指序列中的**总项数**，**大小（Size）**指事件个数。例如 $\langle a (bc) d \rangle$ 大小为 3，长度为 4。
  * **子序列匹配（Ordered Containment）**：$s = \langle a_1 \dots a_p \rangle$ 是 $S = \langle b_1 \dots b_q \rangle$ 的子序列，当且仅当存在严格递增下标 $1 \le i_1 < i_2 < \dots < i_p \le q$ 使 $a_r \subseteq b_{i_r}$（**允许跳步，且事件内允许真子集**）。
  * **支持度计数（Slide 57）**：按 **SID 数量**计数，同一条序列内哪怕出现多次，也**至多贡献 1 次支持度**。
* **GSP 算法（Slides 58–64）**：
  * 将 Apriori 推广到序列：若 $m$ 个长度-1 序列频繁，则生成长度-2 候选共 $m^2 + \frac{m(m-1)}{2}$ 个——其中 $m^2$ 个为跨事件有序对 $\langle x y \rangle$（允许重复如 $\langle a a \rangle$），$\frac{m(m-1)}{2}$ 个为同事件无序对 $\langle (x y) \rangle$（事件内不允许重复项）。
  * **GSP 的关键痛点**：生成大量库中根本不存在的候选，且需多次全库扫描做昂贵的子序列匹配。
* **PrefixSpan（Slides 65–68）**：
  * **核心思想**：选定频繁前缀（如 $\langle a \rangle$），构建只保留每个 SID 中首次出现 $\langle a \rangle$ 之后**后缀（Suffix）**的投影数据库，局部统计频繁扩展项并递归增长，彻底消除全局候选集。

### 2.4 频繁子图挖掘：AGM/FSG、gSpan 与 CloseGraph（Slides 69–92）

* **支持度定义（Slides 72–73）**：在图事务数据库 $D = \{G_1, \dots, G_n\}$ 中，$\sup(g) = |D_g| / |D|$，其中 $D_g = \{G_i \in D \mid g \subseteq G_i\}$。**切勿把单图内的多个嵌入（Embedding）次数当成图级支持度**！
* **核心挑战（Slide 74）**：子图同构判定是 NP-complete 问题，且同一图结构有多种顶点编号与遍历顺序，极易产生大量同构重复候选。
* **Apriori 类方法（Slides 77–79）**：**AGM**（按顶点增长）与 **FSG**（按边增长，重复候选更少），需先连接再做规范化去重与子集剪枝。
* **gSpan（Yan & Han, ICDM'02, Slides 81–84）**：
  1. **最小 DFS 编码（Minimum DFS Code）**：将图按深度优先遍历展平为边序列，所有有效遍历中字典序最小的 DFS 编码作为该同构类的**唯一规范代表**。若扩展出的编码不是最小 DFS 编码，直接剪枝。
  2. **右最路径扩展（Right-Most Path Extension）**：只允许在 DFS 树的**右最路径**（根到最新发现顶点 $v_n$ 的路径）上做两类扩展——**前向扩展（Forward）**（从右最路径任意顶点连向新顶点）与**后向扩展（Backward）**（只能从右最顶点 $v_n$ 连回右最路径上的祖先成环）。既保证完备性，又彻底避免跨枝重复。
* **CloseGraph（Slides 85–89）**：直接挖掘**闭频繁子图**（不存在等支持度的真超图）。通过**发生级等价扩展（Occurrence-level equivalence）**实现早停：若 $G$ 的每一次出现都能扩展成 $G_1$ 且不损失支持度，则可安全剪去 $G$ 的后续冗余增长。

---

## 三、 核心算法：教材伪代码 vs. 工程实现与复杂度推导

![第4课核心机制图](images/ch04_mechanism.svg)

下面给出考试最高频的 **序列子序列匹配判定 + GSP 长度-2 候选生成 + PrefixSpan 单层投影计数** 的 1-indexed 伪代码与 0-indexed Python 实现。

### 3.1 1-indexed 教材伪代码（有序子序列包含判定）

```text
Algorithm: IsSubsequence(pat[1..p], seq[1..q])
Input:  Pattern sequence pat[1..p], target sequence seq[1..q] (each element is a set of items)
Output: true if pat is a subsequence of seq, else false

1. i <- 1; j <- 1
2. while i <= p and j <= q do
3.     if pat[i] ⊆ seq[j] then
4.         i <- i + 1
5.     j <- j + 1
6. return (i > p)
```

### 3.2 0-indexed Python 工程实现（子序列匹配 + GSP L2 候选 + PrefixSpan 投影）

```python
def is_subsequence(pattern, sequence):
    """判定有序序列 pattern 是否为 sequence 的子序列（贪心双指针）。"""
    i = 0
    j = 0
    p_len = len(pattern)
    q_len = len(sequence)
    while i < p_len and j < q_len:
        if set(pattern[i]).issubset(set(sequence[j])):
            i += 1
        j += 1
    return i == p_len


def gsp_gen_len2(f1_items):
    """由 m 个频繁单项（已排序）生成 GSP 全部长度-2 候选（跨事件与同事件）。"""
    items = sorted(f1_items)
    cross_event = [((a,), (b,)) for a in items for b in items]
    same_event = [((a, b),) for i, a in enumerate(items) for b in items[i + 1 :]]
    return cross_event + same_event


def prefixspan_project_single(sequences, prefix_item):
    """构建单元素前缀 <prefix_item> 的投影数据库（仅保留首次匹配后的后缀）。"""
    projected = []
    for seq in sequences:
        for idx, event in enumerate(seq):
            if prefix_item in event:
                # 若同事件内还有排在 prefix_item 之后的元素，工程上用占位符('_item',)表示；
                # 简化版仅展示跨事件后缀（对应 Slide 66 示例）
                suffix = seq[idx + 1 :]
                if suffix:
                    projected.append(suffix)
                break
    return projected
```

* **复杂度推导**：`is_subsequence` 贪心双指针单遍扫描目标序列，设目标序列含 $q$ 个事件、每事件平均 $w$ 个项，时间复杂度为 $O(q \cdot w)$，空间 $O(w)$。`gsp_gen_len2` 输出规模精确为 $m^2 + m(m-1)/2 = \Theta(m^2)$。

---

## 四、 高频考点、深度辨析与考场陷阱（Pitfalls）

1. **陷阱 1：GSP 中“所有 2-子序列均频繁，所以 3-序列一定频繁”（参考题 Q8c）**
   * *辨析*：**错误**！如 $\langle B A C \rangle$ 的三个长度-2 子序列 $\langle B A \rangle, \langle B C \rangle, \langle A C \rangle$ 全部频繁，仅说明 $\langle B A C \rangle$ **通过 Apriori 子序列剪枝测试、获准进入扫库计数阶段**。在数据库中，可能 $S_1$ 是 $\langle (AB) C A \rangle$、$S_4$ 是 $\langle A B C \rangle$，它们各自只满足部分 2-子序列，无法在**同一条序列**内拼出严格递增的 $B \to A \to C$ 匹配，最终 $\sup(\langle B A C \rangle) < \text{minsup}$ 仍是非频繁！
2. **陷阱 2：序列长度（Length）按事件数计算，或同一事件内重复/有序（Slides 53–54, 62）**
   * *辨析*：序列长度通常指**总项数**（如 $\langle (AB) C \rangle$ 长度为 3，事件数为 2）。同一事件括号内**无序且不允许重复项**（$\langle (AB) \rangle = \langle (BA) \rangle$，不存在 $\langle (AA) \rangle$）；但跨事件允许重复（如 $\langle A A \rangle$ 合法）。
3. **陷阱 3：单图内多次出现（Embedding）累加进支持度（Slides 73, 75）**
   * *辨析*：子图 $g$ 在 $G_1$ 出现 5 次、$G_2$ 出现 1 次、$G_3$ 出现 0 次，其图级支持度计数是 **2**，绝不是 6！
4. **陷阱 4：把 `range(S.profit) > 25` 当成模式反单调约束（Slides 19, 27）**
   * *辨析*：`range = max - min` 随项集增大**只增不减**。因此 `range <= v` 是**模式反单调**（违反则超集全违反）；而 `range >= v`（或 `> v`）是**模式单调**兼**数据反单调**（若某条事务自身最大利润差都不超过 25，则它绝不可能支持任何满足 `range > 25` 的模式，可直接删去该事务）。

---

## 五、 教材经典例题完整推演（Step-by-Step Trace）

**例题（源自 Slides 27–29 数据空间递归剪枝）**：给定约束 $c_3: \text{range}(S.\text{profit}) > 25$，$\text{minsup} = 2$。
事务表：`T10: {a,b,c,d,f,h}`, `T20: {b,c,d,f,g,h}`, `T30: {b,c,d,f,g}`, `T40: {a,c,e,f,g}`。
利润表：`a:40, b:0, c:-20, d:-15, e:-30, f:-10, g:20, h:5`。

**完整推演（展示支持度剪枝与数据反单调剪枝的递归协同）**：
1. **在 $b$-投影数据库中**：包含 $b$ 的事务为 `T10, T20, T30`，去掉 $b$ 后得：
   * `T10': {a, c, d, f, h}`
   * `T20': {c, d, f, g, h}`
   * `T30': {c, d, f, g}`
2. **局部支持度剪枝**：统计得 `a` 仅在 `T10'` 出现（支持度 $= 1 < 2$），故从 $b$-投影库中**删除 `a`**。
3. **触发数据反单调剪枝**：删除 `a(40)` 后，`T10'` 剩余 `{b(0), c(-20), d(-15), f(-10), h(5)}`，其极差 $\text{range} = 5 - (-20) = 25 \not> 25$！因此 `T10'` 绝不可能生成任何满足 $c_3$ 的模式，**整条 `T10'` 被删除**！
4. **连锁支持度剪枝**：删去 `T10'` 后，`h` 仅在 `T20'` 中出现（支持度 $= 1 < 2$），故 `T20'` 中的 **`h` 也被剪除**！
5. **最终结果**：$b$-投影库仅剩两条完全相同的支路 `T20'': {c, d, f, g}` 与 `T30'': {c, d, f, g}`，合并为单分支 `cdfg: 2`，极大简化了后续搜索！

---

## 六、 考前自检清单

- [ ] 能否计算多层次关联中的“预期支持度”并判断何时剪去冗余后代规则？
- [ ] 能否区分单维、维间、混合维关联规则？
- [ ] 能否用 2 万条零事务反例说明为何负相关必须用 `Kulc` 而非支持度乘积或 Lift？
- [ ] 给定一个新约束（如 `max(price) <= 50` 或 `avg(profit) > 20`），能否准确判定它属于 Anti-monotone / Monotone / Convertible / Succinct / Data Anti-monotone 中的哪几类，并说明能否用于 Apriori？
- [ ] 给定 5 条序列和 $\text{minsup}$，能否零失误写出 GSP 全部长度-2 候选，并解释长度-3 候选“通过剪枝却非频繁”的原因？
- [ ] 能否说明 gSpan 中最小 DFS 编码与右最路径（前向/后向）扩展如何解决同构与重复候选问题？
