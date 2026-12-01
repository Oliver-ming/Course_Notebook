# UFUG 2602 数据结构与算法：第 1 课学习笔记
## 课程导论、抽象数据类型与数组（Course Intro, ADT and Arrays）

> **对应课件**：`1 Course Intro & ADT and Array.pdf`（共 47 页）
> **教材参考**：Rance D. Necaise, *Data Structures & Algorithms Using Python*（第 1–2 章对应内容）；参考书：Cormen 等《算法导论》（CLRS）
> **考纲权重 & 难度提示**：本章是全课的理论地基与内存模型基础，随堂测验与期中考试高频考查 **算法五大准则**、**RAM 模型操作代价**、**ADT 的两处分离与封装原则**、**数组内存地址计算公式**、**动态数组倍增扩容的均摊 $O(1)$ 原理**、**二维列表浅拷贝陷阱 `[[0]*c]*r`** 以及 **二维数组遍历（Tic-Tac-Toe 泛化胜负判定）**。概念表面直观，但考场极易在“引用语义 vs. 底层连续内存”、“均摊复杂度 vs. 单次最坏复杂度”和“副对角线下标关系”等细节处失分。

---

## 一、 本章知识框架与核心脉络

### 1.1 课程全景与学习目标（Slides 1–8）
UFUG 2602 的四大预期学习成果（ILOs）贯穿后续 13 周：
1. **用 Python 实现**基本数据结构与算法；
2. 运用列表（Lists）、矩阵（Matrices）、散列表（Hash tables）、树（Trees）等数据结构解决实际问题；
3. 掌握贪心（Greedy）、分治（Divide and Conquer）、回溯（Backtrack search）等算法设计范式；
4. 针对特定问题**选择并组合**最合适的数据结构与算法。

### 1.2 第 1 课核心逻辑链条

![第1课核心知识脉络图](images/ch01_roadmap.svg)

---

## 二、 核心概念与底层原理精讲

### 2.1 编程语言、算法与数据结构三元辨析（Slides 11–12）

1. **编程语言层级（Slide 11）**：
   - **自然语言**：中文、英语、日语等（存在歧义，无法直接驱动机器）。
   - **高级编程语言（High-level PL）**：Pascal、C、Java、Python 等，贴近人类逻辑抽象。
   - **低级编程语言（Low-level PL）**：汇编语言（Assembly）与由 CPU 直接执行的机器语言（Machine Language）。
   - **编程的本质**：把解决问题的逻辑拆解为 CPU 可以一步步执行的指令序列（如完成“输入 $\to$ 计算 $2+3$ $\to$ 输出结果”）。

2. **三大基础概念区分（Slide 12）**：
   - **算法（Algorithm）**：计算过程的纲要与本质（Outline / Essence），即解决问题的**逐步指令**，独立于具体编程语言。
   - **程序（Program）**：算法在某种特定编程语言中的**具体实现**（Implementation）。
   - **数据结构（Data Structure）**：为解决特定问题而对数据进行的**逻辑组织方式**（Organization of data）。

---

### 2.2 算法的本质、五大准则与基本指令（Slides 13–16）

#### 1. 直观理解：流程图与菜谱类比（Slides 13–14）
- **Sheldon Cooper 的《友谊算法》（Slide 13）**：课件用《生活大爆炸》的经典流程图引入算法——包含顺序执行、条件分支（如 `HOME?`）、循环迭代（尝试寻找共同兴趣），以及**带终止条件的有界循环**（`N = N + 1` 并检查 `N > 6?`，若超过则选择最不反感的兴趣结束循环，避免死循环）。
- **菜谱类比（Slide 14）**：食材（输入数据）+ 厨具（计算资源/数据结构）+ 步骤清单（算法指令序列）。

#### 2. 算法的形式化定义与五大准则（Slide 15，必背！）
**定义**：算法是一组**有限的指令（finite set of instructions）**，若严格按其执行，能够完成特定任务以解决某一问题。所有算法必须同时满足以下 **5 条准则（Criteria）**：

| 准则（Criterion） | 英文术语 | 核心含义与严格要求 | 常见违规反例 |
| :--- | :--- | :--- | :--- |
| **1. 输入** | Input | 由外部提供 **$0$ 个或多个**量。 | （注意：可以没有外部输入，例如直接输出固定常数的算法） |
| **2. 输出** | Output | **至少产生 $1$ 个**量（返回值、打印结果或可观察输出）。 | 仅在内部做计算却不输出、不改变任何外部状态的“黑洞”过程 |
| **3. 确定性** | Definiteness | 每条指令必须**清晰、无歧义**（Unambiguous）。 | “找一个比较合适的数”、“把大一点的数放前面”（未定义何为“合适”） |
| **4. 有穷性** | Finiteness | 对**所有合法输入情况**，算法都在**有限步后终止**。 | `while True:` 死循环；Collatz 猜想程序在尚未证明全终止前严格意义上不能称为已被证明满足有穷性 |
| **5. 可行性/有效性** | Effectiveness | 每条指令都必须**足够基本（Basic enough / Feasible）**，原则上可由人工用纸笔在有限时间内精确完成。 | “在一步之内求无穷级数的精确十进制全展开”、“一步判断任意程序是否停机” |

#### 3. 什么是基本指令？（Slide 16）
- 与人类“一眼能扫视整副扑克牌并迅速排序”不同，计算机在单条指令中**不能同时观察所有数据**，只能完成最基础的原子动作：
  - 读/写单个数据值（Read / Write a single data value）；
  - 比较两个数据值（Compare two data values）；
  - 执行基本算术运算（`+`, `-`, `×`, `÷`）。

---

### 2.3 计算模型与 RAM 模型（Slides 17–20）

#### 1. 为什么需要计算模型（Models of Computation，Slide 17）？
真实计算机极其复杂：存在 CPU 缓存与内存层次（Memory hierarchy）、浮点精度差异、垃圾回收器（Garbage Collector）、编译器优化以及不同编程语言的开销差异。为了脱离具体硬件和语言客观评价算法优劣，计算机科学引入了**计算模型**：
- 它是计算机的**简化数学抽象**，明确规定“游戏规则”：
  1. 算法允许执行哪些操作？
  2. 每个操作的代价（Cost）是多少？
  3. 算法总代价 $= \sum$ 所有执行操作的代价。

#### 2. RAM 模型（Random Access Machine Model，Slides 18–19）
- **硬件抽象结构**：
  - **无限容量的随机访问内存（Infinite RAM）**：可看作一个从地址 `1` 开始的无限大一维数组 `M[1], M[2], ...`，每个内存单元（Cell）拥有唯一地址，且恰好存储**一个字（Word）**（如一个整数、一个字符、一个内存地址等）。
  - **输入与输出**：均存放在 RAM 中。
  - **寄存器（Registers）**：有限个（常数个，例如 $4$ 个）高速寄存器 `R1, R2, R3, R4`。
- **单步允许的操作（每步耗时记为 $1$ 个单位时间）**：
  1. **Load**：从 RAM 某个地址加载一个字到寄存器；
  2. **Compute**：在寄存器之间执行算术（`+`, `-`, `*`, `/`）、位运算、大小比较等操作；
  3. **Store**：将一个字从寄存器写回 RAM 某个地址。
- **课件实例（Slide 19）**：计算 `M[1]` 与 `M[2]` 两整数之和并写入 `M[3]`：
  - Load `M[1]` $\to$ `R1`；Load `M[2]` $\to$ `R2`；Compute `R3 = R1 + R2`；Store `R3` $\to$ `M[3]`（共常数步基本操作）。
- **算法代价的双维度量**：
  - **运行时间（Runtime）**：执行基本操作（Elementary operations）的总次数；
  - **空间（Space）**：算法运行过程中使用的内存单元（Memory cells）总数。

> **Slide 20 核心洞察**：编程只是软件开发在算法清晰之后的**最后一步**；计算机科学本质上是数学的一个分支，其艺术性正体现在算法的优雅与严谨之中。

---

### 2.4 数据类型、数据结构、用户自定义数据类型与 ADT（Slides 21–32）

这一组概念是期中概念题的绝对重点，务必理清四者之间的递进关系：

#### 1. 数据类型（Data Type，Slide 22）
- 编程中的概念，定义为：**一组对象（数据值集合）+ 作用在这些对象上的一组操作**。
- 例如整数类型 `int`：值集为 $\{\dots, -100, 0, 200, \dots\}$，操作集为 $\{+, -, *, /, \dots\}$。编程语言内置基础数据类型（Basic Data Types）如 `int`, `char`, `float`, `double`。

#### 2. 数据结构（Data Structure，Slide 23）
- 定义：**数据的逻辑组织方式**（Logical organization of data），例如学生记录由 `name` 与 `student_id` 等字段组成。
- Python 中常用字典 `dict` 或类 `class` 的属性来把相关联的数据字段聚合在一起。

#### 3. 关键转折：数据结构 $\ne$ 数据类型！如何构建用户自定义数据类型？（Slides 24–27）
- **核心等式（Slides 24, 31）**：
  $$\text{数据结构（表示/组织）} + \text{配套操作（Operations）} = \text{数据类型（Data Type）}$$
- **基本类型 vs. 用户自定义数据类型（UDDT）的认知差异（Slide 25）**：
  - 使用基本类型（如 `int`）时，我们只需调用语言提供的 `+`, `-`，**无需知道**它在内存中如何以补码表示、如何由电路实现；
  - 但使用自己写的 `Student` 类时，我们**太了解**它在内存中的表示和实现细节了！
- **知道太多内部细节的危害（Slide 26）**：
  - 外部代码会直接依赖底层数据表示（例如直接写 `student_1.student_id = 7654321` 或按特定下标硬编码读取内部字段）。
  - 一旦未来需要修改内部存储结构或优化算法实现，由于无法追踪所有外部代码是如何直接访问内部字段的，整个系统将极难维护和重构！
- **解决之道：信息隐藏与封装（Slide 27）**：
  - 使用 `class` 定义用户自定义数据类型；
  - 强制通过**方法（Methods）**操纵数据，隐藏实现细节；
  - 使用单下划线 `_attr`（约定私有）或双下划线 `__attr`（名称改写保护）避免外部直接读写属性。

#### 4. 抽象数据类型（Abstract Data Type, ADT，Slides 28–32）
- **定义**：ADT 规定了**可以执行什么操作（What / Interface）**，但严格隐藏了**这些操作如何实现（How / Implementation）**。
- **ADT 的两处分离（Two Separations，Slide 31 必背！）**：
  1. **数据值的定义** 与 **其底层表示（Representation）** 相分离；
  2. **操作的定义** 与 **其具体实现（Implementation）** 相分离。
- **封装（Encapsulation）**：把数据表示与实现细节包装隐藏在接口之后。
- **课件实例：集合 ADT（Set ADT，Slide 29）**：
  - **数据值**：数学集合如 $\{1, 3, 5, 8\}$、$\{5, 8, 12\}$；
  - **抽象操作**：`search(integer, set)`、`intersection(set, set)`、`union(set, set)`；
  - **隐藏的实现细节**：底层既可以用数组（有序或无序），也可以用链表、树或哈希表；不同底层结构与不同算法实现决定了操作效率的差异。
- **常见 ADT 与效率公式（Slide 30）**：
  - 常见 ADT：列表（Lists）、栈（Stacks）、队列（Queues）、树（Trees）、图（Graphs）。
  - **ADT 的效率** $=$ **数据表示（数据结构）** $+$ **操作实现（算法）**。
- **语言支持（Slide 32）**：面向对象语言（Python、C++、Java）通过 `class` 原生支持 ADT；C 语言没有 `class` 语法，但仍可通过 `struct` 结合头文件隐藏定义来设计 ADT。

---

### 2.5 基于数组的序列与底层数组（Slides 33–37）

#### 1. Python 三大序列类型（Slide 35）
- Python 内置序列类：`list`（可变动态序列）、`tuple`（不可变序列）、`str`（不可变字符序列）。
- **共同点**：都支持下标索引 `seq[k]`，且底层均基于**数组（Array）**概念。
- **差异点**：各自提供的抽象语义（可变 vs. 不可变、通用对象 vs. 字符）与底层具体实现不同。

#### 2. 物理内存与底层数组（Slides 36–37）
- **物理内存结构（Slide 36）**：
  - 主存由比特（bit）构成，通常 $8\text{ bits} = 1\text{ byte}$（字节）；
  - 每个字节拥有唯一的编号，称为**内存地址（Memory Address）**；
  - **RAM 硬件特性**：无论逻辑上地址排得多远，CPU 取第 `#8675309` 号字节与取第 `#309` 号字节所需时间完全相同，即**任意字节均可 $O(1)$ 时间存取**。
- **底层数组（Low-level Array，Slide 37）**：
  - 定义：一组相关变量在计算机主存中**连续存放（Contiguous memory）**。
  - 数组中每个位置称为一个**单元（Cell）**，由整数**下标（Index）**标识。
  - **核心前提**：数组的每个单元**必须占用相同数量的字节（`cellsize`）**！只有这样，任意下标 $k$ 的起始地址才能通过一次乘法与一次加法在 **$O(1)$ 时间**内算出来：
    $$\text{Address}(k) = \text{start} + \text{cellsize} \times k \quad (k = 0, 1, \dots, n-1)$$
  - **课件 `'SAMPLE'` 字符串图解**：
    - 每个 Unicode 字符占 $16\text{ bits} = 2\text{ bytes}$；
    - 6 个字符 `'S','A','M','P','L','E'` 占连续 $12$ 个字节（地址 `2146`–`2157`）；
    - 下标 $k=4$ 的字符 `'L'` 地址 $= 2146 + 2 \times 4 = 2154$（占用字节 `2154` 和 `2155`）。

> **深度连接（为什么 Python `list` 能混存 `int`, `str`, `list` 且仍保持 $O(1)$ 索引？）**：
> 如果直接把变长字符串或大对象“内联”塞进连续数组，每个单元大小不一致，地址公式就会失效！因此 Python 的 `list` 底层数组是一个**引用数组（Array of object references）**——每个单元只存放指向真实对象的**内存地址指针**。在 64 位 CPU 上，每个地址固定占 $64\text{ bits} = 8\text{ bytes}$！单元大小恒为 8 字节，故 `L[k]` 仍只需一次地址计算 + 一次解引用，保持 $O(1)$ 随机访问！

#### 3. 第一性原理深潜：现代 CPU 硬件现实与“内存墙”（Beyond the RAM Model）
第 1 课 2.3 节介绍的 RAM 模型假设“每次内存访问代价恒为 1”，这在渐近阶分析上无比成功，却掩盖了一个决定现代程序真实速度 **5–10 倍甚至数十倍差距** 的硬件真相：

1. **缓存行（64-Byte Cache Line）与空间局部性（Spatial Locality）**
   - 现代 CPU 访问 L1 缓存只需约 **$1\text{ ns}$**，访问 L2 缓存约 **$4\text{ ns}$**，而一旦发生缓存未命中（Cache Miss）去主存 DRAM 取数，耗时飙升至 **$80\text{--}100\text{ ns}$**（相差近 **100 倍**！）。
   - 因此，CPU 从不一次只从内存搬运 1 个字节或 8 个字节——每当你读取 `A[0]`，内存控制器都会把包含它在内的**一整条 64 字节缓存行（Cache Line）**一次性拉入 L1/L2 缓存（相当于顺手把紧挨着的 `A[0]..A[7]` 共 8 个 64 位整数或指针全部预装好了！）。更进一步，硬件**步长预取器（Stride Prefetcher）**检测到你在顺序读 `A[0], A[1], A[2]...` 时，会在循环还没走到 `A[8]` 之前就提前把下一条缓存行拉进缓存。
   - **为什么同为 $O(n)$ 遍历，连续数组比链表快 5–10 倍以上？**
     - 连续数组遍历时几乎每次访问都命中 L1 缓存（Hit Rate $> 95\%$），且 CPU 可用流水线并行执行；
     - 链表节点分散在堆内存各处，每次 `cur = cur.next` 都是随机跳地址（**Pointer Chasing，指针追逐**），几乎每次跳转都会触发 Cache Miss（等待 ~100ns），且在当前指针从内存返回之前，CPU 根本不知道下一个节点地址在哪，**乱序执行与硬件预取全部失效**！

2. **Python `list` vs. `array.array` / `numpy.ndarray`（对象指针数组 vs. 拆箱连续数值）**
   同样叫“连续数组”，Python `list` 与 `array.array` / `numpy.ndarray` 在硬件缓存面前的表现却有云泥之别：

| 对比维度 | Python `list`（对象指针数组） | `array.array` / `numpy.ndarray`（拆箱连续值数组） |
| :--- | :--- | :--- |
| **底层连续区域存什么** | 8 字节 `PyObject*` **指针**（指向堆上分散的对象） | **直接存储原始数值（Unboxed C values）**，如裸 64 位整数 |
| **存储 $10^6$ 个整数的内存** | 约 $8\text{ B (指针)} + 28\text{ B (PyLongObject)} \approx 36\text{ MB}$ | 仅 $8\text{ B} \times 10^6 = \mathbf{8\text{ MB}}$（紧凑 **4.5 倍**） |
| **单条 64B 缓存行利用率** | 1 条缓存行只能装 8 个指针，读值还得二次跳转（易 Cache Miss） | 1 条缓存行直接装满 **8 个可用整数**，零解引用开销 |
| **异构类型支持 & SIMD** | 支持任意混合类型；难以使用 CPU SIMD 向量指令 | 要求元素**同构（Homogeneous）**；支持 C 级循环与 SIMD 并行加速 |

```python
import array
import sys

# 对比存放 1000 个整数时，容器本身占用的连续缓冲区大小与元素语义差异
py_list = list(range(1000))                # 存 1000 个 8B 指针 -> 指向堆上 1000 个 PyLongObject
c_array = array.array('q', range(1000))    # 'q' = signed 64-bit int，直接内联连续存放 1000 个裸整数

print(f"list container bytes : {sys.getsizeof(py_list)}")   # 仅指针数组头+槽位（不含 1000 个 int 对象本体！）
print(f"array.array bytes    : {sys.getsizeof(c_array)}")   # 对象头 + 全部 1000*8 = 8000 字节数据本体
```

---

### 2.6 动态数组（Dynamic Arrays）与扩容机制（Slides 38–41）

#### 1. 静态数组 vs. 动态数组（Slide 38）
- 创建底层低级数组时，必须在实例化时明确指定固定大小（Fixed size）。Python 的 `tuple` 和 `str` 因为**不可变（Immutable）**，一旦创建长度和内容均不可更改，因此可以直接分配刚好的空间。
- Python 的 `list` 是**动态数组（Dynamic Array）**：允许随时 `append` 或删除元素。其核心语义是**空间换时间**：底层维护一块**容量（Capacity）大于当前实际元素数量（Length $n$）**的数组；当预留容量耗尽时，重新分配一块更大的数组，迁移旧元素，并由系统回收旧数组。

#### 2. Python `list` 内存实测剖析（Slide 39）
课件通过 `sys.getsizeof(data)` 测试连续 `append(None)` 观察容量阶跃：
- **空列表 `[]` 的开销（64 字节）**：即使没有任何元素，列表对象本身也需保存至少三项元信息：
  1. 当前实际存放的元素个数 `n`；
  2. 当前底层数组的最大容量 `capacity`；
  3. 指向当前已分配底层数组的引用指针。
- **64 位系统上的扩容轨迹**：每个对象引用占 $8\text{ bytes}$。课件实验输出显示每次容量用尽时，总字节数呈阶梯跳跃：
  - 长度 `0` $\to$ `64 B`（0 槽位）
  - 长度 `1..4` $\to$ `96 B`（增加 $32\text{ B} = 4$ 个引用槽位）
  - 长度 `5..8` $\to$ `128 B`（扩容至 $8$ 个槽位，总多出 $64\text{ B}$）
  - 长度 `9..16` $\to$ `192 B`（扩容至 $16$ 个槽位，总多出 $128\text{ B}$）
  - 长度 `17..25` $\to$ `264 B`（扩容至 $25$ 个槽位，总多出 $200\text{ B}$）
  - 长度 `26..` $\to$ `344 B`（扩容至 $35$ 个槽位，总多出 $280\text{ B}$）
  - *(注：CPython 内部出于内存对齐与平滑因子考量采用了类似 `new + new//8 + 6` 的增长公式，而算法课程标准实现通常采用更简洁的**倍增策略 $2 \times \text{capacity}$**，两者在渐近复杂度上完全等价！)*

#### 3. 动态数组实现四步曲（Slides 40–41）
当 `self._n == self._capacity`（数组已满）再执行 `append(obj)` 时：
1. 分配容量为 $2 \times \text{capacity}$ 的新底层数组 `B`；
2. 逐个复制旧元素：`B[i] = A[i]`（$i = 0, \dots, n - 1$）；
3. 切换引用：`self._A = B`（旧数组因失去引用被垃圾回收机制回收）；
4. 在 `self._A[self._n]` 放入新元素 `obj`，并令 `self._n += 1`。

---

### 2.7 多维数组（Multidimensional Arrays）、浅拷贝陷阱与 Tic-Tac-Toe（Slides 42–46）

#### 1. 多维数据集与表示（Slide 42）
- 超过一维的数据集合，二维列表常称作**矩阵（Matrix）**。
- 课件实例：地理信息（2D）、激光雷达（LiDAR）距离点云数据（3D）、灰度图像（Monochrome images，2D）。
- 嵌套列表索引：`data[r][c]` 访问第 `r` 行第 `c` 列。

#### 2. 构造二维列表的致命陷阱（Slides 43–44，必考！）
一维列表可以安全使用 `data = [0] * n`（因为 `0` 是不可变整数），但把 `*` 照搬到二维会酿成严重 Bug：

| 写法 | 实际效果 | 本质原因与后果 |
| :--- | :--- | :--- |
| `data = ([0] * c) * r` | **错！** 生成长度为 $c \times r$ 的**1D 列表** | 括号没有构造列表嵌套，`[0]*c` 是列表，再 `*r` 只是把元素平铺重复 $r$ 次 |
| `data = [[0] * c] * r` | **错！浅拷贝引用共享陷阱** | 外层列表的 $r$ 个槽位全部指向**同一个内层列表实例**！修改 `data[2][0] = 5` 会导致**所有行**的第 0 列同时变成 `5`！ |
| `data = [[0] * c for j in range(r)]` | **正确！** | 列表推导式每迭代一次都会重新求值 `[0] * c`，生成 $r$ 个**彼此独立**的子列表对象 |

> **进阶警示**：如果二维数组里的每个单元格本身还要存放**可变对象**（例如邻接表 `[[ ] for _ in range(r)]` 或三维数组），连内层的 `[0] * c` 也不能用 `[[]] * c`，而必须全部使用推导式：`[[[] for _ in range(c)] for _ in range(r)]`！

#### 3. 底层连续内存中的 2D 映射（延伸联系 RAM 模型）
在 C/Fortran 等底层连续内存或 NumPy 中，一个 $R \times C$ 矩阵并非“指针数组”，而是拉平后连续存储的 $R \times C$ 个单元：
- **行主序（Row-Major，如 C / Python NumPy 默认）**：一行接一行存放。
  $$\text{Address}(i, j) = \text{start} + \text{cellsize} \times (i \cdot C + j)$$
- **列主序（Column-Major，如 Fortran / MATLAB）**：一列接一列存放。
  $$\text{Address}(i, j) = \text{start} + \text{cellsize} \times (j \cdot R + i)$$

![底层连续内存、Python引用数组与二维浅拷贝陷阱图解](images/ch01_memory_array.svg)

---

## 三、 核心算法：教材/课件代码 vs. 0-indexed Python 实现与复杂度推导

### 3.1 动态数组 `DynamicArray`（Slide 41 完整代码与均摊复杂度证明）

```python
import ctypes


class DynamicArray:
    """简化版 Python list：基于 ctypes 低级数组实现的动态数组"""

    def __init__(self):
        """创建一个空动态数组，初始容量为 1"""
        self._n = 0                                # 当前实际元素个数
        self._capacity = 1                         # 当前底层数组最大容量
        self._A = self._make_array(self._capacity) # 分配低级连续数组

    def __len__(self):
        """返回数组中实际存储的元素个数: O(1)"""
        return self._n

    def __getitem__(self, k):
        """返回下标 k 处的元素: O(1)"""
        if not 0 <= k < self._n:
            raise IndexError('invalid index')
        return self._A[k]

    def append(self, obj):
        """在数组末尾追加元素: 最坏 O(n)，均摊 O(1)"""
        if self._n == self._capacity:              # 容量已满，触发倍增扩容
            self._resize(2 * self._capacity)
        self._A[self._n] = obj
        self._n += 1

    def _resize(self, c):
        """将底层数组扩容（或调整）至新容量 c: Theta(n)"""
        B = self._make_array(c)                    # 申请更大的连续数组 B
        for k in range(self._n):                   # 逐个复制引用: n 次赋值
            B[k] = self._A[k]
        self._A = B                                # 切换底层数组引用
        self._capacity = c

    def _make_array(self, c):
        """私有辅助函数：返回容量为 c 的 ctypes 对象指针数组"""
        return (c * ctypes.py_object)()
```

#### 均摊复杂度（Amortized Analysis）三视角完整证明与安全缩容原理
结合 Slide 41 柱状图（当元素数达到 $1, 2, 4, 8, 16, \dots$ 后再追加时出现高度突刺），下面用算法分析中最核心的**三大视角**（聚合、记账、势能）给出动态数组 `append` 均摊 $O(1)$ 的完整证明，并揭示它们本质上的数学等价性：

- **视角一：聚合分析法（Aggregate Method —— 算总账再平摊）**
  - 每次 `append` 自身写入新元素耗费 **$1$** 次基本赋值，共 $n$ 次。
  - 触发 `_resize` 复制旧元素的时刻发生在当前长度恰好为 $1, 2, 4, \dots, 2^{k}$（其中 $2^k < n$）时，分别需要复制 $1, 2, 4, \dots, 2^k$ 个元素。
  - 总基本写操作次数 $T(n)$ 为：
    $$T(n) = n + \sum_{j=0}^{\lfloor \log_2(n-1) \rfloor} 2^j < n + 2n = 3n$$
  - 因此，**均摊时间复杂度**为：
    $$\frac{T(n)}{n} < \frac{3n}{n} = 3 = O(1)$$
  - **单次最坏情况（Worst-case for a single `append`）**：发生在恰好触发扩容的那一步，需复制全部 $n$ 个元素，故单次最坏为 $\Theta(n)$。

- **视角二：记账法（Accounting Method —— 每次预存 2 枚额外金币）**
  - 每次 `append` 收取 **$3$ 枚“计算金币”**：$1$ 枚立即支付本次写入新元素的开销，剩下 **$2$ 枚额外金币存放在刚插入的元素上**作为未来的“搬家费”。
  - 当容量从 $c/2$ 翻倍到 $c$ 时，新数组前半段（下标 $0 \dots c/2-1$）的搬家费刚刚耗尽；随后新放入的后半段 $c/2$ 个元素（下标 $c/2 \dots c-1$）每人手头存有 $2$ 枚金币，合计 $2 \times (c/2) = c$ 枚金币，**分毫不差地**支付了下一次从 $c$ 扩容到 $2c$ 时复制全部 $c$ 个元素的开销！
  - 因为“银行存款”永远非负，实际总代价 $\le$ 预收总代价 $= 3n$，故均摊 $O(1)$ 得证。

- **视角三：势能法（Potential Method —— CLRS 标准 $\Phi(n, \text{cap}) = 2n - \text{cap}$）**
  - **物理直觉**：把数组想象成一根弹簧——每往里塞一个元素，弹簧被压缩一次，**势能 $\Phi$** 随之升高；一旦容量满载触发倍增扩容，之前积蓄的势能瞬间释放，把 $\Theta(n)$ 的复制尖峰完全抵消！
  - 定义第 $i$ 步操作后状态（元素数 $n_i$，容量 $\text{cap}_i$）的势能函数为：
    $$\Phi_i = 2n_i - \text{cap}_i$$
    - **边界检验**：按 CLRS 习惯设初始空表 $\text{cap}_0 = 0, n_0 = 0$（首次插入分配 $\text{cap}_1 = 1$），则 $\Phi_0 = 0$；对任意 $i \ge 1$，由于只有满载才会扩容，总有 $n_i \ge \text{cap}_i / 2$，故 $\Phi_i = 2n_i - \text{cap}_i \ge 0 = \Phi_0$！（注：若像上文 `DynamicArray` 代码那样初始设 $\text{cap}_0 = 1, n_0 = 0$，则 $\Phi_0 = -1$，后续一切 $i \ge 1$ 仍有 $\Phi_i \ge 0 > \Phi_0$，同样满足 $\Phi_i - \Phi_0 \ge 0$，从而保证总均摊代价始终是总实际代价的上界。）
  - 由均摊代价定义 $\hat{c}_i = c_i + (\Phi_i - \Phi_{i-1})$，分两种情况计算第 $i$ 次 `append`：
    1. **未触发扩容（$n_{i-1} < \text{cap}_{i-1}$）**：实际代价 $c_i = 1$；新状态 $n_i = n_{i-1} + 1,\ \text{cap}_i = \text{cap}_{i-1}$。
       $$\Delta \Phi = (2n_{i-1} + 2 - \text{cap}_{i-1}) - (2n_{i-1} - \text{cap}_{i-1}) = 2 \implies \hat{c}_i = 1 + 2 = \mathbf{3}$$
    2. **触发倍增扩容（$n_{i-1} = \text{cap}_{i-1}$）**：需复制 $n_{i-1}$ 个旧元素并写入 $1$ 个新元素，实际代价 $c_i = n_{i-1} + 1$。扩容后 $n_i = n_{i-1} + 1,\ \text{cap}_i = 2\text{cap}_{i-1} = 2n_{i-1}$。
       $$\Phi_{i-1} = 2n_{i-1} - n_{i-1} = n_{i-1}, \qquad \Phi_i = 2(n_{i-1} + 1) - 2n_{i-1} = 2$$
       $$\Delta \Phi = 2 - n_{i-1} \implies \hat{c}_i = (n_{i-1} + 1) + (2 - n_{i-1}) = \mathbf{3}$$
  - **大统一洞察**：无论是否扩容，每步均摊代价**恒等于 $3$**！仔细观察会发现：**势能值 $\Phi(n, \text{cap}) = 2n - \text{cap} = 2(n - \text{cap}/2)$ 恰好就是记账法中存放在后半段元素身上的金币总数！**

- **反面对比：如果每次只增加固定常数 $k$ 个槽位（如每次 $+4$）会怎样？**
  - 扩容发生于 $n = k, 2k, 3k, \dots, mk$（其中 $m \approx n/k$）。
  - 总复制次数为 $\sum_{i=1}^{m} i \cdot k = k \cdot \frac{m(m+1)}{2} = \Theta\left(\frac{n^2}{k}\right) = \Theta(n^2)$！
  - 均摊到每次 `append` 的代价退化为 $\Theta(n^2) / n = \Theta(n)$！这就是为什么动态数组必须按**常数倍（如 $2\times$）**扩容而非固定步长扩容的数学根源。

- **真知拓展：动态缩容为什么“阈值 `1/2` 会雪崩抖动（Thrashing），阈值 `1/4` 才能保住均摊 $O(1)$”？**
  - **1/2 缩容的致命反例（Thrashing）**：假设规则是 `n == cap` 时倍增，`n == cap // 2` 时减半。考虑在刚翻倍后的状态（`n = 2^k + 1, cap = 2^{k+1}`，或者删除至 `n = 2^k` 时立刻缩容为 `cap = 2^k`）：如果用户反复交替执行 `append` $\to$ `pop` $\to$ `append` $\to$ `pop`：
    - `append`：从 `n = 2^k, cap = 2^k` 满载扩容至 `cap = 2^{k+1}`，拷贝 $2^k$ 个元素；
    - `pop`：元素数降回 `n = 2^k = cap // 2`，立即缩容至 `cap = 2^k`，又拷贝 $2^k$ 个元素！
    - 如此往复，**每一次** `append` 和 `pop` 都消耗 $\Theta(n)$ 时间，均摊复杂度彻底崩溃为 $\Theta(n)$！
  - **1/4 缩容至 1/2 的分段势能严格证明**：改用“当 $n < \text{cap}/4$（或 `n == cap // 4`）时将容量减半为 $\text{cap}/2$”，定义分段势能（始终在 $n = \text{cap}/2$ 处取最小值 $0$）：
    $$\Phi(n, \text{cap}) = \begin{cases} 2n - \text{cap}, & n \ge \text{cap}/2 \\ \text{cap}/2 - n, & n < \text{cap}/2 \end{cases}$$
    - 当元素从 $\text{cap}/2$ 一路删到 $\text{cap}/4$ 时，每执行 1 次普通 `pop`，元素数减 1，$\Phi$ 增加 $1$（积攒 $1$ 单位势能），故普通 `pop` 均摊代价 $\hat{c} = 1 + 1 = 2$。
    - 经过 $\text{cap}/4$ 次删除后，终于在 $n = \text{cap}/4$ 处触发缩容（`cap' = cap / 2`）：此时实际代价 $c = 1 + \text{cap}/4$（删除 + 搬迁 $\text{cap}/4$ 个元素），缩容前 $\Phi_{\text{before}} \approx \text{cap}/4$，缩容后由于 $n' = \text{cap}/4 = \text{cap}'/2$，**势能瞬间归零 $\Phi_{\text{after}} = 0$**！于是 $\Delta \Phi \approx -\text{cap}/4$，**刚好把搬迁 $\text{cap}/4$ 个元素的真实代价全部抵消**，均摊代价仍为 $\hat{c} = O(1)$！
    - **核心本质**：无论是扩容还是缩容，改变容量后必须保证新数组处于**半满（$50\%$ 负载）的零势能安全区**，才能隔绝紧邻的再次扩容或缩容！

---

### 3.2 井字棋（Tic-Tac-Toe）与 $N \times N$ 泛化胜负判定（Slides 45–46）

#### 课件原版（$3 \times 3$ 硬编码版，Slide 45）
课件原版在 `TicTacToe.__init__` 中使用 `[[' '] * 3 for j in range(3)]` 安全构建了 $3 \times 3$ 棋盘，`mark(i, j)` 检查越界、是否已被占用、游戏是否已结束，落子后切换 `'X'` / `'O'`；`_is_win(mark)` 则硬编码了 8 种获胜组合（3 行 + 3 列 + 2 条对角线）。

#### 随堂练习进阶版（无硬编码、任意 $N \times N$ 棋盘，Slide 46）
> **下标映射提示（0-indexed vs. 1-indexed）**：
> 在数学矩阵（1-indexed，下标 $1 \dots N$）中，副对角线满足 $i + j = N + 1$；而在 Python 0-indexed 二维数组中（下标 $0 \dots N-1$），**主对角线**满足 $i = j$（`board[i][i]`），**副对角线**满足 $i + j = N - 1$（`board[i][N - 1 - i]`）。

```python
class GeneralizedTicTacToe:
    """支持任意 N x N 棋盘的 Tic-Tac-Toe 抽象数据类型"""

    def __init__(self, n=3):
        if n <= 0:
            raise ValueError("Board size must be positive")
        self._n = n
        # 务必使用列表推导式，避免浅拷贝陷阱
        self._board = [[' '] * n for _ in range(n)]
        self._player = 'X'

    def mark(self, i, j):
        """在 (i, j) 位置落子，并切换执子方"""
        n = self._n
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError('Invalid board position')
        if self._board[i][j] != ' ':
            raise ValueError('Board position occupied')
        if self.winner() is not None:
            raise ValueError('Game is already complete')
        self._board[i][j] = self._player
        self._player = 'O' if self._player == 'X' else 'X'

    def _is_win(self, mark):
        """泛化胜负判定（无任何硬编码下标，适用于任意 N x N 棋盘）"""
        board = self._board
        n = self._n

        # 1. 检查所有 n 行
        for r in range(n):
            if all(board[r][c] == mark for c in range(n)):
                return True

        # 2. 检查所有 n 列
        for c in range(n):
            if all(board[r][c] == mark for r in range(n)):
                return True

        # 3. 检查主对角线 (r == c)
        if all(board[i][i] == mark for i in range(n)):
            return True

        # 4. 检查副对角线 (r + c == n - 1)
        if all(board[i][n - 1 - i] == mark for i in range(n)):
            return True

        return False

    def winner(self):
        """返回获胜者标记 ('X' 或 'O')；若暂无人获胜或平局，返回 None"""
        for mark in 'XO':
            if self._is_win(mark):
                return mark
        return None

    def __str__(self):
        rows = ['|'.join(self._board[r]) for r in range(self._n)]
        sep = '\n' + '-' * (2 * self._n - 1) + '\n'
        return sep.join(rows)
```

- **复杂度分析**：
  - `_is_win(mark)`：检查 $n$ 行（每行最多 $n$ 格）、$n$ 列（每列最多 $n$ 格）、$2$ 条对角线（每条最多 $n$ 格），总比较次数不超过 $(2n + 2)n = \Theta(n^2)$；额外空间为 $O(1)$（`all(...)` 使用生成器表达式，无需额外列表）。
  - 空间复杂度：棋盘存储占用 $\Theta(n^2)$ 内存单元。
  - *(思考拓展)*：如果允许在 `TicTacToe` 对象中维护行/列/对角线计数数组（用 $\Theta(n)$ 额外空间），甚至可以把每次落子后的胜负检查优化到 **$O(1)$**！

---

## 四、 高频考点、深度辨析与考场陷阱（Pitfalls）

1. **陷阱一：算法五大准则中的“输入数量”与“输出数量”**
   - **易错点**：误以为算法“必须至少有一个输入”。
   - **正解**：**Input $\ge 0$**（允许 $0$ 个输入），但 **Output $\ge 1$**（必须至少产生 $1$ 个输出）。
2. **陷阱二：数据结构 vs. 数据类型 vs. ADT**
   - **易错点**：把 `dict` 或仅有字段的 `class` 直接称作“数据类型”或“ADT”。
   - **正解**：数据结构只是数据的组织形式；加上**操作集合**才成为数据类型；再实现**值与表示分离、操作与实现分离（封装）**才构成 ADT。
3. **陷阱三：Python `list` 异构存储与数组 $O(1)$ 访问的“表观矛盾”**
   - **易错点**：认为 Python `list` 里可以同时放 `123`、`'hello'`、`[1,2]`，说明底层数组单元大小不必相等。
   - **正解**：`list` 底层数组存的**不是对象本体**，而是等长的**64 位（8 字节）对象引用地址**！因此依然严格遵守“等长单元 $\implies O(1)$ 索引公式”。
4. **陷阱四：动态数组 `append` 的“单次”与“均摊”混淆**
   - **易错点**：误以为每次 `append` 都是 $O(1)$，或者因为有 `_resize` 就说均摊复杂度是 $O(n)$。
   - **正解**：单次最坏 $\Theta(n)$，连续 $n$ 次的均摊时间复杂度为 $O(1)$（且必须是几何倍数增长，如 $2\times$；若线性固定增量 $+k$，均摊退化为 $\Theta(n)$）。
5. **陷阱五：`[[0] * c] * r` 浅拷贝的“行赋值”与“元素赋值”区分**
   - 设 `a = [[0] * 3] * 3`：
     - 执行 `a[0][1] = 9` $\implies$ **修改了共享内层列表对象**，所有 3 行全变成 `[0, 9, 0]`！
     - 执行 `a[0] = [9, 9, 9]` $\implies$ 仅仅改变了外层列表第 `0` 格的**引用指向**，`a[1]` 和 `a[2]` 依然还是 `[0, 0, 0]`！考场常借此考你对“引用数组”的深度理解。
6. **陷阱六：泛化 `_is_win` 循环里的“提前 `return False`”大坑**
   - **易错点**：在检查第 0 行没满后直接写 `else: return False`，导致根本没检查第 1 行、各列和对角线！
   - **正解**：必须等**所有行、所有列、两条对角线全部检查完**仍未命中后，才能在函数末尾 `return False`。
7. **陷阱七：副对角线下标 `n - 1 - i` 写成 `n - i`**
   - 当 $i = 0$ 时，`board[0][n]` 直接触发 `IndexError: list index out of range`。永远记住：**0-indexed 下副对角线坐标满足 $r + c = n - 1$**。

---

## 五、 教材经典例题完整推演（Step-by-Step Trace）

### 例题 1：低级数组地址计算（Slide 37 延伸）
> 设字符串 `'SAMPLE'` 存储在起始地址为 `2146` 的连续内存中，每个 Unicode 字符占 $2$ 字节（16 bits）。
> 1. 求下标 $k = 4$ 的字符及其占用的字节地址；
> 2. 若另有一个 $3 \times 4$ 的 32 位整数矩阵（每元素 $4$ 字节），起始地址为 `1000`，按**行主序**存储时 `M[2][1]` 的起始字节地址是多少？

**完整推演**：
1. 字符串 `'SAMPLE'`：
   - 下标 $0$: `'S'` $\to 2146, 2147$
   - 下标 $1$: `'A'` $\to 2148, 2149$
   - 下标 $2$: `'M'` $\to 2150, 2151$
   - 下标 $3$: `'P'` $\to 2152, 2153$
   - 下标 $4$: `'L'` $\to \text{Address}(4) = 2146 + 2 \times 4 = 2154$，占用字节 `2154` 和 `2155`。
2. $3 \times 4$ 矩阵 `M[2][1]`（$R=3, C=4, \text{cellsize}=4$）：
   - 在 `M[2][1]` 之前完整经过了第 0 行（4 个元素）和第 1 行（4 个元素），加上第 2 行前面的 1 个元素 `M[2][0]`，偏移单元数为 $2 \times 4 + 1 = 9$。
   - 字节地址 $= 1000 + 4 \times 9 = \mathbf{1036}$（占用字节 `1036`–`1039`）。

---

### 例题 2：`DynamicArray` 连续 `append` 状态追踪（Slides 40–41）
假设 `A = DynamicArray()`（初始 `_n = 0, _capacity = 1`），依次 `append` 元素 `x1` 到 `x5`，追踪每一步内部状态：

| 步骤 | 调用操作 | 执行前 `(n, cap)` | 是否触发 `_resize`? | 拷贝元素次数 | 本步新元素写入 | 本步总写操作数 | 执行后 `(n, cap)` | 累计总写操作 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `append(x1)` | `(0, 1)` | 否 | $0$ | $1$ | $1$ | `(1, 1)` | $1$ |
| 2 | `append(x2)` | `(1, 1)` | **是** ($1 \to 2$) | $1$ | $1$ | $2$ | `(2, 2)` | $3$ |
| 3 | `append(x3)` | `(2, 2)` | **是** ($2 \to 4$) | $2$ | $1$ | $3$ | `(3, 4)` | $6$ |
| 4 | `append(x4)` | `(3, 4)` | 否 | $0$ | $1$ | $1$ | `(4, 4)` | $7$ |
| 5 | `append(x5)` | `(4, 4)` | **是** ($4 \to 8$) | $4$ | $1$ | $5$ | `(5, 8)` | $12$ |

- 观察：累计 $5$ 次 `append` 共产生 $12$ 次写操作（$< 3 \times 5 = 15$），扩容发生在容量即将突破 $2^k$ 边界时。

---

### 例题 3：Slide 45 `TicTacToe` 完整棋局推演
Slide 45 给出了如下 9 步对弈过程（X 先手）：
1. X: `(1, 1)`（中心） $\to$ O: `(0, 2)`（右上）
2. X: `(2, 2)`（右下） $\to$ O: `(0, 0)`（左上）
3. X: `(0, 1)`（上中） $\to$ O: `(2, 1)`（下中）
4. X: `(1, 2)`（右中） $\to$ O: `(1, 0)`（左中）
5. X: `(2, 0)`（左下）

最终棋盘状态与打印输出如下：
```text
O|X|O
-----
O|X|X
-----
X|O|X
Tie
```
检验：3 行、3 列、两条对角线均未出现连续三个 `'X'` 或三个 `'O'`，因此 `winner()` 返回 `None`，程序打印 `'Tie'`。

---

## 六、 延伸思考与考前自检清单

### 延伸思考（连接第 2–4 课）
1. **为什么 Python `list.append()` 是均摊 $O(1)$，而 `list.insert(0, x)` 和 `list.pop(0)` 却是 $\Theta(n)$？**
   - 因为底层数组必须维持连续性：在头部插入或删除元素时，必须把后面全部 $n$ 个元素依次右移或左移一位。
2. **动态数组如何安全地“缩容（Shrinking）”？**
   - 如果一发现 `n == capacity // 2` 就立刻把容量减半，当用户在满容量边界反复交替执行 `append` 与 `pop` 时，每次操作都会触发复制，造成**抖动（Thrashing）**，均摊时间退化为 $\Theta(n)$！
   - **经典工程解**：只有当实际元素数降至容量的 **$1/4$**（`n <= capacity // 4`）时，才把容量缩减为原来的 **$1/2$**，使缩容后负载因子恰为 $50\%$，留出充分缓冲空间，从而同时保持增、删均为均摊 $O(1)$！

### 考前自检清单（Self-Check）
- [ ] 我能默写出算法的**五大准则**，并指出各自的反例。
- [ ] 我能清晰解释 **RAM 模型**的构成、单步基本操作及时间/空间代价定义。
- [ ] 我能严格区分 **Data Type / Data Structure / User-Defined Data Type / ADT**，并说出 ADT 的**两处分离**。
- [ ] 我能解释为什么数组可以实现 $O(1)$ 随机访问，并熟练使用 $\text{Address}(k) = \text{start} + \text{cellsize} \times k$ 计算一维与行主序/列主序二维数组地址。
- [ ] 我能从 **64B 缓存行（Cache Line）与空间局部性** 解释为什么连续数组遍历远快于链表，并讲清 Python `list`（对象指针数组）与 `array.array` / `numpy.ndarray`（拆箱连续值）的本质差异。
- [ ] 我能解释为什么 Python `list` 既能混装不同类型对象，又能保持 $O(1)$ 索引，并看懂 `sys.getsizeof` 实验结果。
- [ ] 我能用 `ctypes` 手写 `DynamicArray` 的扩容逻辑，并用**聚合分析法、记账法（+2 金币）和势能法（$\Phi = 2n - \text{cap}$）**三种视角证明倍增扩容的均摊 $O(1)$ 复杂度，并能解释为何 `1/4` 缩容才能防止抖动。
- [ ] 我能一眼识别 `[[0] * c] * r` 与 `([0] * c) * r` 的 Bug，并能手写无硬编码的任意 $N \times N$ 棋盘 `_is_win(mark)`。
