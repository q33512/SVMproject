import gzip
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.preprocessing import label_binarize


def _read_idx_images(path: Path) -> np.ndarray:
    """读取 IDX 图像文件，返回 (N, H, W) 的 uint8 数组。"""
    with gzip.open(path, "rb") as f:
        magic, n_items, n_rows, n_cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Unexpected magic for images: {magic}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(n_items, n_rows, n_cols)


def _read_idx_labels(path: Path) -> np.ndarray:
    """读取 IDX 标签文件，返回 (N,) 的 uint8 数组。"""
    with gzip.open(path, "rb") as f:
        magic, n_items = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Unexpected magic for labels: {magic}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(n_items)


def load_mnist(dataset_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """读取 MNIST 并做展平/归一化预处理。"""
    x_train = _read_idx_images(dataset_dir / "train-images-idx3-ubyte.gz")
    y_train = _read_idx_labels(dataset_dir / "train-labels-idx1-ubyte.gz")
    x_test = _read_idx_images(dataset_dir / "t10k-images-idx3-ubyte.gz")
    y_test = _read_idx_labels(dataset_dir / "t10k-labels-idx1-ubyte.gz")

    # 将 28x28 图像展平成向量并缩放到 [0, 1]
    x_train = x_train.reshape(len(x_train), -1).astype(np.float32) / 255.0
    x_test = x_test.reshape(len(x_test), -1).astype(np.float32) / 255.0
    return x_train, y_train, x_test, y_test


def train_and_eval(model, x_train, y_train, x_test, y_test, name: str) -> Dict:
    """训练单个模型并返回精度/耗时/预测结果。"""
    start = time.perf_counter()
    model.fit(x_train, y_train)
    duration = time.perf_counter() - start
    y_pred = model.predict(x_test)
    acc = metrics.accuracy_score(y_test, y_pred)
    print(f"{name}: accuracy={acc:.4f}, train_time={duration:.1f}s")
    return {"name": name, "model": model, "acc": acc, "train_time": duration, "y_pred": y_pred}


def main() -> None:
    dataset_dir = Path(".")
    result_dir = Path("result") / "mnist"
    result_dir.mkdir(parents=True, exist_ok=True)
    rng_seed = 42

    # 读取并预处理 MNIST 数据
    x_train, y_train, x_test, y_test = load_mnist(dataset_dir)
    print(f"Loaded MNIST: train={x_train.shape}, test={x_test.shape}")

    # 为了控制 SVM 训练耗时，仅使用前 20k 条训练样本
    svm_subset = 20000
    x_svm = x_train[:svm_subset]
    y_svm = y_train[:svm_subset]

    # 线性 SVM：适用于高维稀疏特征，with_mean=False 便于稀疏矩阵
    svm = make_pipeline(
        StandardScaler(with_mean=False),
        LinearSVC(C=2.0, dual=False, max_iter=4000, random_state=rng_seed),
    )

    # 随机森林：150 棵树，利用多核并行
    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=None,
        n_jobs=-1,
        random_state=rng_seed,
    )

    # MLP：两层全连接，较大 batch 以提高吞吐
    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=25,
        solver="adam",
        random_state=rng_seed,
        verbose=False,
    )

    print("Training models...")
    results: List[Dict] = []
    results.append(train_and_eval(svm, x_svm, y_svm, x_test, y_test, "Linear SVM (subset)"))
    results.append(train_and_eval(rf, x_train, y_train, x_test, y_test, "RandomForest"))
    results.append(train_and_eval(mlp, x_train, y_train, x_test, y_test, "MLP"))

    # 绘制各模型准确率柱状图
    plt.figure(figsize=(6, 4))
    names = [r["name"] for r in results]
    accs = [r["acc"] for r in results]
    plt.bar(names, accs, color=["#4c72b0", "#55a868", "#c44e52"])
    plt.ylim(0.8, 1.0)
    plt.ylabel("Accuracy")
    plt.title("MNIST model accuracy")
    for i, acc in enumerate(accs):
        plt.text(i, acc + 0.002, f"{acc:.3f}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(result_dir / "accuracy_comparison.png", dpi=150)
    plt.close()

    # 输出每个模型的混淆矩阵
    for r in results:
        cm = metrics.confusion_matrix(y_test, r["y_pred"])
        disp = metrics.ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(cmap="Blues", values_format="d")
        plt.title(f"Confusion Matrix - {r['name']}")
        plt.tight_layout()
        safe_name = r["name"].lower().replace(" ", "_").replace("(", "").replace(")", "")
        plt.savefig(result_dir / f"confusion_matrix_{safe_name}.png", dpi=150)
        plt.close()

    # 再单独保存准确率最高模型的混淆矩阵
    best = max(results, key=lambda r: r["acc"])
    cm = metrics.confusion_matrix(y_test, best["y_pred"])
    disp = metrics.ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix - {best['name']}")
    plt.tight_layout()
    plt.savefig(result_dir / "confusion_matrix_best.png", dpi=150)
    plt.close()

    # 微平均 ROC 曲线，兼容决策函数与概率输出
    y_test_bin = label_binarize(y_test, classes=list(range(10)))
    plt.figure(figsize=(6, 5))
    for r in results:
        model = r["model"]
        if hasattr(model, "decision_function"):
            scores = model.decision_function(x_test)
        else:
            scores = model.predict_proba(x_test)
        fpr, tpr, _ = metrics.roc_curve(y_test_bin.ravel(), scores.ravel())
        auc = metrics.auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{r['name']} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("MNIST micro-average ROC")
    plt.legend()
    plt.tight_layout()
    plt.savefig(result_dir / "roc_curves.png", dpi=150)
    plt.close()

    # 抽样 16 张测试图片，展示真实/预测标签
    rng = np.random.default_rng(rng_seed)
    idx = rng.choice(len(x_test), size=16, replace=False)
    images = x_test[idx].reshape(-1, 28, 28)
    preds = best["y_pred"][idx]
    truths = y_test[idx]

    fig, axes = plt.subplots(4, 4, figsize=(6, 6))
    for ax, img, pred, true in zip(axes.flat, images, preds, truths):
        ax.imshow(img, cmap="gray")
        ax.axis("off")
        ax.set_title(f"T:{true} P:{pred}", fontsize=8)
    plt.suptitle(f"Sample predictions - {best['name']}")
    plt.tight_layout()
    plt.savefig(result_dir / "sample_predictions.png", dpi=150)
    plt.close()

    # 将关键指标写入文本报告
    report_lines = [
        "MNIST results",
        f"Best model: {best['name']} (acc={best['acc']:.4f}, train_time={best['train_time']:.1f}s)",
        "",
    ]
    for r in results:
        report_lines.append(f"{r['name']}: acc={r['acc']:.4f}, train_time={r['train_time']:.1f}s")
        report_lines.append(metrics.classification_report(y_test, r["y_pred"]))
        report_lines.append("")
    (result_dir / "metrics.txt").write_text("\n".join(report_lines), encoding="utf-8")


if __name__ == "__main__":
    main()

