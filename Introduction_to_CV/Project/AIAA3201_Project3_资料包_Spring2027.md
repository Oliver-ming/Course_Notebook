# AIAA3201 Project 3 资料包（更新版 Spring2027）

> 题目：**Monocular Metric Depth Estimation & Video Consistency**  
> 依据：`AIAA3201_Project3_Monocular_Metric_Depth_Video_Consistency_Spring2027.pdf`（Canvas 文件约 2026-10-01/03 更新；相对旧 Fall2026 版的主要变化见文末）  
> 整理时间：2026-10-31

---

## 1. 任务一句话

给定单张 RGB 或普通单目视频，估计稠密深度、恢复有意义的**度量尺度（metric scale）**，并在时间上保持稳定；最终要能支撑点云可视化、测距、景深效果或障碍提醒等应用。**2 人一组。**

三部分都必做：Part 1 几何与逐帧基线 → Part 2 复现 SOTA（度量深度 + 视频一致性）→ Part 3 轻量改进与应用。跳过 Part 3 = Incomplete。

---

## 2. 相对旧版（Fall 2026 文件名）的主要更新

| 点 | 旧版倾向 | Spring2027 更新 |
| --- | --- | --- |
| 学期标注 | Fall 2026 | **Spring 2027** |
| 数据集范围 | 提到 NYUv2/KITTI sample + 额外公开集拿高分 | **完成可下载的 Middlebury Stereo v3 + NYU Depth V2 即可及格**；**不要求额外公开数据集**；高分靠更强分析、自拍视频时序测试、应用 demo |
| Part1 立体 | “provided rectified pair” | 明确用下载的 **Middlebury** 校正对 |
| 实验步骤 | “provided image and video samples” | 从 **§6.1** 下载数据与权重；先在公开 split 上复现固定图像指标 |
| Video Depth | 可能暗示公开视频集 | **不要求额外公开视频数据集**；用自拍短视频 + Video Depth Anything |

（若 Canvas 后续还有更新，以最新 PDF 为准；当前同步里 Project3 最新仍是该 Spring2027 文件。）

---

## 3. 提交物

1. **PDF 报告**：CVPR LaTeX，6–8 页（不含参考文献）；须上传 arXiv（camera-ready）；首页写 arXiv ID；摘要末尾写公开 GitHub 链接；Related Work 至少覆盖阅读清单全部论文。  
2. **代码**：公开 GitHub + README（依赖、数据准备、权重、训练/评测命令、可视化）；**不要**把裸代码打到 Canvas。  
3. **深度 demo 与视频**：所有必做片段的处理后视频 + 可运行或录制的应用 demo（RGB、预测深度、一种应用输出）→ 打成 `depth_results.zip`。

---

## 4. 三部分路线图（摘要）

### Part 1 — Geometry & Frame-Wise Depth
- Middlebury：StereoBM/SGBM → 视差 → \(z=fB/d\) → 误差分析  
- 逐帧相对深度：MiDaS/DPT 或 Depth Anything V2-Small；评测时才做 median / scale-shift；**对齐后的相对深度不要叫 metric**  
- 时序诊断：静止镜头 flicker、运动镜头 scale drift  

### Part 2 — SOTA 复现
- 单图度量深度：选 **UniDepthV2** 或 **Depth Pro** 之一（有代码和权重），**不做 test-set scale alignment**  
- 视频：Video Depth Anything Small/Base；与逐帧 Depth Anything V2 同分辨率/可视化范围对比；优先 Small + FP16，Large 超显存别用  

### Part 3 — 探索（选一可测局限并做轻量改进）
方向 A 光流引导融合 · B 度量尺度标定 · C 边缘感知细化 · D 不确定性平滑 · E 高效部署 · F 深度应用评测  

---

## 5. 必下数据与代码（§6.1）

### 5.1 Middlebury Stereo v3 Quarter（约 30MB + 13MB GT）
- 官方页：https://vision.middlebury.edu/stereo/eval3/  
- 常用 quarter 包（以官网当前链接为准）：  
  - 输入：`MiddEval3-data-Q.zip`  
  - GT：`MiddEval3-GT0-Q.zip`（或页面标注的 left-view GT quarter）  
- 用途：15 对 training；标定文件随输入包  

### 5.2 NYU Depth V2 Labeled（约 2.77GB `.mat`）
- 说明：https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html  
- **只下 labeled 单文件**，不要下 428GB raw  
- 评测：用 Depth Anything V2 metric-depth 代码的标准 NYUv2 split / protocol；**不要从头训 foundation model**  

### 5.3 权重与仓库
| 项目 | 链接 |
| --- | --- |
| Depth Anything V2 | https://github.com/DepthAnything/Depth-Anything-V2 |
| Video Depth Anything | https://github.com/DepthAnything/Video-Depth-Anything |
| UniDepth / UniDepthV2 | https://github.com/lpiccinelli-eth/UniDepth |
| Depth Pro | https://github.com/apple/ml-depth-pro |
| RAFT（Part3 可选） | https://github.com/princeton-vl/RAFT |

---

## 6. 必报指标（§6.2）

- 度量精度：AbsRel, SqRel, RMSE, RMSE-log, δ1/δ2/δ3（写明 metric 还是 test-time alignment）  
- 边界质量：depth-edge P/R 或合理边界误差  
- 时序：光流对齐后的 temporal error；逐帧 median-scale drift  
- 效率：FPS、延迟、峰值显存、模型大小、输入分辨率  
- 定性：固定可视化范围（勿每帧独立归一化掩盖 flicker）；镜子/玻璃/天空/运动模糊/细结构失败例  

---

## 7. 推荐阅读（报告 Related Work 至少全覆盖）

1. Hirschmüller SGM — TPAMI 2008  
2. KITTI — CVPR 2012  
3. DPT — ICCV 2021  
4. Depth Anything — CVPR 2024  
5. Depth Anything V2 — NeurIPS 2024  
6. UniDepth — CVPR 2024  
7. Depth Pro — ICLR 2025  
8. UniDepthV2 — arXiv:2502.20110  
9. RAFT — ECCV 2020  
10. Video Depth Anything — CVPR 2025  
(+ NYUv2 Silberman ECCV 2012；TUM RGB-D Sturm IROS 2012 在参考文献中)

---

## 8. 本地文件位置

- 英文任务书（更新版）：`~/Desktop/教材/Introduction_to_CV/Project/AIAA3201_Project3_Monocular_Metric_Depth_Video_Consistency_Spring2027.pdf`  
- 旧版对照：`~/Desktop/教材/Introduction_to_CV/Project/Project 3- Monocular Metric Depth Estimation Video Consistency.pdf`  
- 中文译本：交由翻译家写入 `Introduction_to_CV/中文版/PDF/`（完成后通知）

---

## 9. 自查清单

- [ ] Middlebury Q + NYU labeled `.mat` 已下  
- [ ] DA-V2 / Video DA / UniDepthV2 或 Depth Pro 可跑 demo  
- [ ] Part1–3 都有定量 + 可视化 + 失败分析  
- [ ] 深度视频用**固定色标范围**  
- [ ] GitHub README、arXiv、Canvas 交 `depth_results.zip` + 报告  
