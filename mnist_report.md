# MNIST 手写数字识别项目技术报告

## 项目概述
- 目标：在 MNIST 手写数字数据集上比较多种传统机器学习模型的分类性能。
- 代码入口：`mnist_models.py`，输出目录：`result/mnist/`。
- 对比模型：线性 SVM（子集训练）、随机森林、MLP。
- 随机种子：42。

## 数据说明
- 数据来源：标准 MNIST gzip 格式四文件，默认放置在项目根目录。
- 读入方式：自实现 IDX 解析 `_read_idx_images/_read_idx_labels`。
- 预处理：图像展平成向量并缩放至 `[0,1]` 浮点数；标签保持 0-9。
- 特殊处理：SVM 仅使用 20,000 条训练子集以控制训练时间，其他模型使用完整训练集。

## 模型配置
- 线性 SVM：`C=2.0`，`dual=False`，`max_iter=4000`，`StandardScaler(with_mean=False)`。
- 随机森林：`n_estimators=150`，`max_depth=None`，`n_jobs=-1`。
- MLP：隐藏层 `(256, 128)`，`relu`，`batch_size=256`，学习率 `1e-3`，`max_iter=25`，`solver="adam"`。

## 训练与评估
- 评估集：官方 MNIST 测试集 10,000 张图片。
- 指标：准确率、精确率、召回率、F1；额外输出微平均 ROC 曲线。
- 结果摘要（来自 `result/mnist/metrics.txt`）：
  - **最佳模型：MLP，acc=0.9837，训练耗时≈28.4s。**
  - RandomForest：acc=0.9706，耗时≈12.7s。
  - Linear SVM（子集）：acc=0.8917，耗时≈59.7s。

## 产出文件（`result/mnist/`）
- 指标与报告：`metrics.txt`。
- 准确率柱状图：`accuracy_comparison.png`。
- 混淆矩阵：`confusion_matrix_linear_svm_subset.png`、`confusion_matrix_randomforest.png`、`confusion_matrix_mlp.png`、`confusion_matrix_best.png`。
- ROC 曲线：`roc_curves.png`（多分类微平均）。
- 样本预测可视化：`sample_predictions.png`。

## 复现步骤
1. 安装依赖：`pip install -r requirements.txt`（或手动安装 `numpy scikit-learn matplotlib`）。
2. 将 MNIST 四个 gzip 文件放在项目根目录：`train-images-idx3-ubyte.gz`、`train-labels-idx1-ubyte.gz`、`t10k-images-idx3-ubyte.gz`、`t10k-labels-idx1-ubyte.gz`。
3. 运行：`python mnist_models.py`。
4. 输出文件将在 `result/mnist/` 生成。


