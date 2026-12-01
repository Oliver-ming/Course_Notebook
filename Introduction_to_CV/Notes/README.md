# HKUST(GZ) AIAA 3201: Introduction to Computer Vision — 全学期精讲课件与高难度备考题库

本目录包含对 `PDF/` 目录下全部 10 周课程教材的逐页精读讲义与对标期末考试难度（偏难）的综合性练习题库。

## 统一课件标准
每章均严格按照以下 5 个模块编写：
1. **本章定位与考纲地图**：梳理核心脉络，精确映射 `AIAA_3201_Final_Exam_2025.pdf` 的对应题型与高频陷阱。
2. **核心知识精讲**：逐页覆盖教材所有知识点，每个核心概念均拆解为「直觉与动机 (Why) → 数学定义与严格推导 → 算法步骤与边界情况 → 对比与权衡 → 真题/考点链接」。
3. **本章公式与复杂度速查表**：汇总核心公式、维度变换、时间/空间复杂度与常见陷阱。
4. **高难度综合性练习题**（每章 11 题，对标期末题型）：
   - **Part I**：单项选择题（3 题，概念辨析与边界陷阱）
   - **Part II**：不定项选择题（4 题，1–4 个正确选项，仿照真题“全对满分、漏选半分、错选零分”机制）
   - **Part III**：计算与推导题（2 题，要求完整中间步骤，含符号化/数值计算与复杂度分析）
   - **Part IV**：综合简答与设计题（2 题，跨知识点融合、Pipeline 故障分析、架构对比与权衡）
5. **参考答案与深度解析**：逐选项、分步骤与采分点级别的详细解答。

---

## 章节目录与真题考点映射

| 周次 | 课件文件 | 对应教材 | 核心主题 | 期末真题直接映射 |
| :--- | :--- | :--- | :--- | :--- |
| Week 1 | [Week01_Introduction_to_CV.md](./Week01_Introduction_to_CV.md) | `PDF/week-1.pdf` (95p) | CV 演进三幕、数字图像矩阵、`uint8`、坐标系与 BGR/RGB/HSV 转换 | Part I Q1（8-bit 灰度像素值） |
| Week 2 | [Week02_Image_Filtering.md](./Week02_Image_Filtering.md) | `PDF/image filters-week2.pdf` (91p) | 相关与卷积、LSI 系统、高斯可分离性、双边/中值滤波、模板匹配、采样混叠与金字塔 | Part II Q1（高斯金字塔与混叠）、Q3（Sobel 可分离性）、Part III Q1（可分离高斯卷积与乘法次数缩减比） |
| Week 3 | [Week03_Edges_and_Contours.md](./Week03_Edges_and_Contours.md) | `PDF/lecture-week03.pdf` (118p) | 图像梯度、Prewitt/Sobel、LoG/DoG、Canny 5 步（含 NMS 平顶失效）、形态学开闭、轮廓与形状描述子 | Part I Q10（NMS 平顶失效）、Part II Q3（Sobel）、Part IV Q1（去噪+Canny+形态学+轮廓硬币计数流水线） |
| Week 4 | [Week04_Features_and_Matching.md](./Week04_Features_and_Matching.md) | `PDF/lecture-week04.pdf` (92p) | 孔径问题、Harris 结构张量与特征值、SIFT 尺度空间与 128 维描述子、Lowe's Ratio Test、单应矩阵与 RANSAC | Part I Q2（SIFT 128 维）、Q3（Ratio Test）、Part II Q4（Harris $\lambda_1,\lambda_2$ 与 $R$）、Q5（RANSAC）、Part IV Q3（手工特征 vs 深度特征） |
| Week 5 | [Week05_Machine_Learning_Basis.md](./Week05_Machine_Learning_Basis.md) | `PDF/AIAA3201-week5_.pdf` (142p) | 线性代数、KNN、线性分类器、Multi-class SVM 合页损失、Softmax 交叉熵、SGD 与计算图反向传播 | Part II Q7（交叉熵损失 vs 准确率梯度特性） |
| Week 6 | [Week06_MLP_and_CNN.md](./Week06_MLP_and_CNN.md) | `PDF/AIAA3201-week6.pdf` (117p) | XOR 问题与 MLP、Sigmoid/Tanh/ReLU 梯度动力学、2D 卷积维度/参数量/MACs、感受野递推、池化 | Part I Q8（3 层 $3\times 3$ CNN 感受野）、Part II Q2（Sigmoid 梯度消失）、Q6（XOR 问题）、Part III Q2（CNN 特征图尺寸与含偏置参数量） |
| Week 7 | [Week07_CNN_Optimization.md](./Week07_CNN_Optimization.md) | `PDF/AIAA3201-week7.pdf` (103p) | BatchNorm 原理与推理融合、AlexNet/VGG/GoogLeNet/ResNet 退化问题与残差高速路、Momentum/RMSProp/Adam、Dropout、迁移学习 | Part I Q7（ResNet $H(x)=F(x)+x$）、Part II Q8（Dropout）、Q10（Batch Normalization） |
| Week 8 | [Week08_RNN_and_Transformer.md](./Week08_RNN_and_Transformer.md) | `PDF/transformer-v2 .pdf` (164p) | RNN/LSTM/GRU、Attention、Scaled Dot-Product、排列等变性与位置编码、Multi-Head、ViT Patchify、CNN vs ViT 归纳偏置与复杂度、DINO | Part I Q4（ViT Patch）、Q5（$O(N^2)$）、Q9（位置编码）、Part II Q9（$QK^\top$ 与显存）、Part III Q3（Attention 矩阵手算）、Part IV Q2（CNN vs ViT） |
| Week 9 | [Week09_Detection_and_Segmentation.md](./Week09_Detection_and_Segmentation.md) | `PDF/AIAA3201-week9.pdf` (149p) | 语义/实例/全景分割、FCN 与转置卷积、U-Net、R-CNN 系列、RoI Align、YOLO/SSD/RetinaNet、NMS 与 mAP、DETR、CAM/Grad-CAM、SAM | Part I Q6（Semantic vs Instance Segmentation） |
| Week 10 | [Week10_Generative_Models_and_3D.md](./Week10_Generative_Models_and_3D.md) | `PDF/AIAA3201-week10.pdf` (140p) | AE/VAE（ELBO 与重参数化）、GAN/CycleGAN、DDPM 与 LDM/ControlNet、NeRF 与 3D Gaussian Splatting（SfM/协方差分解/ADC/Tile Splatting）、世界模型 | 综合与前沿拓展（VAE/GAN/Diffusion/3DGS 数学推导与对比） |
