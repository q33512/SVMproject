# 垃圾邮件分类项目技术报告

## 项目概述
- 目标：基于 UCI Spambase 数据集构建二分类模型，识别邮件是否为垃圾邮件。
- 代码入口：`spam_models.py`，输出目录：`result/spam/`。
- 对比模型：线性 SVM、随机森林、MLP（多层感知机）。
- 随机种子：1，测试集比例：20%，按标签分层切分。

## 数据说明
- 数据集：`spambase.csv`（已包含在项目根目录）。
- 特征：去除标签列 `is_spam` 后的全部数值特征（float32）。
- 标签：`is_spam`（0=正常邮件，1=垃圾邮件）。
- 预处理：
  - SVM：`StandardScaler(with_mean=False)`，保持稀疏友好。
  - MLP：`StandardScaler()`。
  - 随机森林：使用原始特征。

## 模型配置
- 线性 SVM：`C=1.5`，`max_iter=1000`。
- 随机森林：`n_estimators=200`，`max_features="sqrt"`，`min_samples_split=150`，`min_samples_leaf=150`，`n_jobs=-1`。
- MLP：隐藏层 `(32, 16)`，`relu` 激活，`batch_size=32`，学习率 `3e-5`，`alpha=1e-8`，`max_iter=40`，`solver="adam"`。

## 训练与评估
- 训练/验证划分：`train_test_split(test_size=0.2, stratify=y, random_state=1)`。
- 评估指标：准确率、精确率、召回率、F1；另绘制混淆矩阵与 ROC 曲线。
- 结果摘要（来自 `result/spam/metrics.txt`）：
  - **最佳模型：Linear SVM，acc=0.9316，训练耗时≈0.02s。**
  - RandomForest：acc=0.9001，耗时≈0.30s。
  - MLP：acc=0.9099，耗时≈1.43s。

## 产出文件（`result/spam/`）
- 指标与报告：`metrics.txt`。
- 准确率柱状图：`accuracy_comparison.png`。
- 混淆矩阵：`confusion_matrix_linear_svm.png`、`confusion_matrix_randomforest.png`、`confusion_matrix_mlp.png`、`confusion_matrix_best.png`。
- ROC 曲线：`roc_curves.png`。
- 样本预测：`sample_predictions.csv`。
- 最优模型得分分布：`score_distribution_best.png`。

## 复现步骤
1. 安装依赖：`pip install -r requirements.txt`（若无文件，可手动安装 `numpy pandas scikit-learn matplotlib`）。
2. 确保 `spambase.csv` 位于项目根目录。
3. 运行：`python spam_models.py`。
4. 输出文件将在 `result/spam/` 生成。


