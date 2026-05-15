"""Модельдерді бағалау және визуализация модулі / Model evaluation and visualization module"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from pathlib import Path


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """Бір модельді толық бағалау."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Атауы": model_name,
        "Дәлдік (Accuracy)": accuracy_score(y_test, y_pred),
        "Прецизия (Precision)": precision_score(y_test, y_pred),
        "Қайтару (Recall)": recall_score(y_test, y_pred),
        "F1-мәні": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
    }

    print(f"\n{'='*50}")
    print(f"  {model_name} нәтижелері")
    print(f"{'='*50}")
    for k, v in metrics.items():
        if k != "Атауы":
            print(f"  {k}: {v:.4f}")

    print(f"\nЖіктелу есебі:")
    print(classification_report(y_test, y_pred, target_names=["Заңды (0)", "Алаяқтық (1)"]))

    return metrics, y_pred, y_prob


def evaluate_all_models(models, X_test, y_test):
    """Барлық модельдерді бағалау және салыстырмалы кесте құрастыру."""
    all_metrics = []
    predictions = {}

    for name, model in models.items():
        metrics, y_pred, y_prob = evaluate_model(model, X_test, y_test, name)
        all_metrics.append(metrics)
        predictions[name] = {"y_pred": y_pred, "y_prob": y_prob}

    comparison_df = pd.DataFrame(all_metrics)
    comparison_df = comparison_df.set_index("Атауы")

    print(f"\n{'='*60}")
    print("  МОДЕЛЬДЕРДІ САЛЫСТЫРУ / Model Comparison")
    print(f"{'='*60}")
    print(comparison_df.to_string(float_format="{:.4f}".format))

    return comparison_df, predictions


def plot_confusion_matrix(y_test, y_pred, model_name, save_path=None):
    """Шатасу матрицасы (Confusion Matrix)."""
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Заңды", "Алаяқтық"],
        yticklabels=["Заңды", "Алаяқтық"],
        ax=ax
    )
    ax.set_xlabel("Болжам / Predicted", fontsize=12)
    ax.set_ylabel("Шын / Actual", fontsize=12)
    ax.set_title(f"Шатасу матрицасы — {model_name}", fontsize=14)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Сурет сақталды: {save_path}")
    plt.close(fig)


def plot_roc_curves(models, X_test, y_test, save_path=None):
    """ROC-қисықтарды салу (барлық модельдер үшін)."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.4f})", linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Кездейсоқ")
    ax.set_xlabel("Жалған оң (FPR)", fontsize=12)
    ax.set_ylabel("Шын оң (TPR)", fontsize=12)
    ax.set_title("ROC-қисықтар / ROC Curves", fontsize=14)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Сурет сақталды: {save_path}")
    plt.close(fig)


def plot_precision_recall(models, X_test, y_test, save_path=None):
    """Precision-Recall қисығы."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        ax.plot(recall, precision, label=f"{name} (AP = {ap:.4f})", linewidth=2)

    ax.set_xlabel("Қайтару (Recall)", fontsize=12)
    ax.set_ylabel("Прецизия (Precision)", fontsize=12)
    ax.set_title("Прецизия-Қайтару қисығы / Precision-Recall Curve", fontsize=14)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.3)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Сурет сақталды: {save_path}")
    plt.close(fig)


def plot_class_distribution(y, title="Класстар таралуы", save_path=None):
    """Класстар теңгерімін визуализациялау."""
    fig, ax = plt.subplots(figsize=(6, 5))

    counts = pd.Series(y).value_counts()
    colors = ["#2ecc71", "#e74c3c"]
    labels = [f"Заңды (0)\n{counts.get(0, 0)}", f"Алаяқтық (1)\n{counts.get(1, 0)}"]

    ax.bar([0, 1], [counts.get(0, 0), counts.get(1, 0)], color=colors, width=0.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Саны", fontsize=12)
    ax.set_title(title, fontsize=14)

    for i, v in enumerate([counts.get(0, 0), counts.get(1, 0)]):
        ax.text(i, v + max(counts) * 0.02, str(v), ha="center", fontsize=12, fontweight="bold")

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Сурет сақталды: {save_path}")
    plt.close(fig)


def plot_feature_importance(model, feature_names, model_name="Random Forest", top_n=15, save_path=None):
    """Белгілер маңыздылығы (тек Random Forest үшін)."""
    if not hasattr(model, "feature_importances_"):
        print(f"{model_name} — feature_importances_ жоқ")
        return

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        range(len(indices)),
        importances[indices],
        align="center",
        color="#3498db"
    )
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel("Маңыздылық / Importance", fontsize=12)
    ax.set_title(f"Белгілер маңыздылығы — {model_name}", fontsize=14)
    ax.invert_yaxis()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Сурет сақталды: {save_path}")
    plt.close(fig)


def plot_model_comparison(comparison_df, save_path=None):
    """Модельдерді салыстырмалы диаграммада көрсету."""
    metrics_cols = [c for c in comparison_df.columns]
    n_cols = len(metrics_cols)
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12", "#9b59b6"]
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 5))
    if n_cols == 1:
        axes = [axes]

    for i, col in enumerate(metrics_cols):
        ax = axes[i]
        bars = ax.bar(
            range(len(comparison_df)),
            comparison_df[col],
            color=colors[i],
            width=0.5
        )
        ax.set_xticks(range(len(comparison_df)))
        ax.set_xticklabels(comparison_df.index, rotation=25, ha="right", fontsize=9)
        ax.set_title(col, fontsize=11)
        ax.set_ylim(0, 1.05)

        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                    f"{height:.3f}", ha="center", va="bottom", fontsize=9)

    plt.suptitle("Модельдерді салыстыру / Model Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Сурет сақталды: {save_path}")
    plt.close(fig)