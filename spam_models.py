import time
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def load_spambase(path: Path):
    """读取 Spambase 数据集并拆分特征/标签。"""
    df = pd.read_csv(path)
    # 特征全部转为 float32，标签保持 0/1
    x = df.drop(columns=["is_spam"]).to_numpy(dtype=np.float32)
    y = df["is_spam"].to_numpy()
    return x, y


def train_and_eval(model, x_train, y_train, x_test, y_test, name: str) -> Dict:
    """训练单个模型并返回评估结果（含预测与耗时）。"""
    start = time.perf_counter()
    model.fit(x_train, y_train)
    duration = time.perf_counter() - start
    y_pred = model.predict(x_test)
    acc = metrics.accuracy_score(y_test, y_pred)
    print(f"{name}: accuracy={acc:.4f}, train_time={duration:.2f}s")
    return {"name": name, "model": model, "acc": acc, "train_time": duration, "y_pred": y_pred}


def main() -> None:
    rng_seed = 1
    result_dir = Path("result") / "spam"
    result_dir.mkdir(parents=True, exist_ok=True)

    # 载入数据并按 8:2 分层划分训练/测试
    x, y = load_spambase(Path("spambase.csv"))
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=rng_seed
    )
    print(f"Loaded spambase: train={x_train.shape}, test={x_test.shape}")

    # 线性 SVM：稀疏友好的标准化 + 线性核
    svm = make_pipeline(
        StandardScaler(with_mean=False),
        LinearSVC(C=1.5, class_weight=None, max_iter=1000, random_state=rng_seed),
    )

    # 随机森林：较多树，较大的 min_samples* 以防过拟合
    rf = RandomForestClassifier(
        n_estimators=200,
        criterion="gini",
        max_depth=None,
        max_features="sqrt",
        min_samples_split=150,
        min_samples_leaf=150,
        bootstrap=True,
        oob_score=False,
        n_jobs=-1,
        random_state=rng_seed,
    )

    # MLP：两层小型全连接网络，输入特征需做标准化
    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            batch_size=32,
            learning_rate_init=3e-5,
            alpha=1e-8,
            max_iter=40,
            solver="adam",
            random_state=rng_seed,
            verbose=False,
        ),
    )

    print("Training models...")
    results: List[Dict] = []
    results.append(train_and_eval(svm, x_train, y_train, x_test, y_test, "Linear SVM"))
    results.append(train_and_eval(rf, x_train, y_train, x_test, y_test, "RandomForest"))
    results.append(train_and_eval(mlp, x_train, y_train, x_test, y_test, "MLP"))

    # 绘制准确率柱状图对比
    plt.figure(figsize=(6, 4))
    names = [r["name"] for r in results]
    accs = [r["acc"] for r in results]
    plt.bar(names, accs, color=["#4c72b0", "#55a868", "#c44e52"])
    plt.ylim(0.8, 1.0)
    plt.ylabel("Accuracy")
    plt.title("Spam model accuracy")
    for i, acc in enumerate(accs):
        plt.text(i, acc + 0.005, f"{acc:.3f}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(result_dir / "accuracy_comparison.png", dpi=150)
    plt.close()

    # 为每个模型输出混淆矩阵
    for r in results:
        cm = metrics.confusion_matrix(y_test, r["y_pred"])
        disp = metrics.ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(cmap="Blues", values_format="d")
        plt.title(f"Confusion Matrix - {r['name']}")
        plt.tight_layout()
        safe_name = r["name"].lower().replace(" ", "_").replace("(", "").replace(")", "")
        plt.savefig(result_dir / f"confusion_matrix_{safe_name}.png", dpi=150)
        plt.close()

    # 额外保存最佳模型的混淆矩阵便于快速查看
    best = max(results, key=lambda r: r["acc"])
    cm = metrics.confusion_matrix(y_test, best["y_pred"])
    disp = metrics.ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix - {best['name']}")
    plt.tight_layout()
    plt.savefig(result_dir / "confusion_matrix_best.png", dpi=150)
    plt.close()

    # 绘制三种模型的 ROC 曲线
    plt.figure(figsize=(6, 5))
    for r in results:
        if hasattr(r["model"], "decision_function"):
            scores = r["model"].decision_function(x_test)
        else:
            scores = r["model"].predict_proba(x_test)[:, 1]
        fpr, tpr, _ = metrics.roc_curve(y_test, scores)
        auc = metrics.auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{r['name']} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(result_dir / "roc_curves.png", dpi=150)
    plt.close()

    # 抽样导出最佳模型的预测得分，便于事后分析
    if hasattr(best["model"], "decision_function"):
        scores_best = best["model"].decision_function(x_test)
        scores_1d = scores_best if scores_best.ndim == 1 else scores_best[:, 0]
    else:
        scores_best = best["model"].predict_proba(x_test)[:, 1]
        scores_1d = scores_best

    rng = np.random.default_rng(rng_seed)
    sample_idx = rng.choice(len(x_test), size=min(30, len(x_test)), replace=False)
    sample = {
        "true_label": y_test[sample_idx],
        "pred_label": best["y_pred"][sample_idx],
        "score": np.asarray(scores_1d)[sample_idx],
    }
    sample_df = pd.DataFrame(sample)
    sample_df.to_csv(result_dir / "sample_predictions.csv", index=False)

    plt.figure(figsize=(6, 4))
    plt.hist(scores_1d, bins=30, color="#4c72b0", alpha=0.8)
    plt.xlabel("Spam score (best model)")
    plt.ylabel("Count")
    plt.title(f"Score distribution - {best['name']}")
    plt.tight_layout()
    plt.savefig(result_dir / "score_distribution_best.png", dpi=150)
    plt.close()

    # 将关键指标写入文本报告
    report_lines = [
        "Spambase results",
        f"Best model: {best['name']} (acc={best['acc']:.4f}, train_time={best['train_time']:.2f}s)",
        "",
    ]
    for r in results:
        report_lines.append(f"{r['name']}: acc={r['acc']:.4f}, train_time={r['train_time']:.2f}s")
        report_lines.append(metrics.classification_report(y_test, r["y_pred"]))
        report_lines.append("")
    (result_dir / "metrics.txt").write_text("\n".join(report_lines), encoding="utf-8")


if __name__ == "__main__":
    main()

