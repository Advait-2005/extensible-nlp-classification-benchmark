from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src.data.loader import load_config, prepare_splits
from src.models.distilbert_clf import DistilBertClassifier
from src.models.tfidf_hybrid import TfidfHybridClassifier
from src.models.w2v_mlp import Word2VecMlpClassifier

ARTIFACTS_DIR = Path("artifacts")
MODELS_DIR = ARTIFACTS_DIR / "models"


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(bins[:-1], bins[1:]):
        mask = (confidences > low) & (confidences <= high)
        if np.any(mask):
            ece += np.abs(accuracies[mask].mean() - confidences[mask].mean()) * mask.mean()
    return round(float(ece), 4)


def measure_single_latency_ms(model, sample_texts: list[str]) -> tuple[float, float]:
    for txt in sample_texts[:5]:
        model.predict_proba([txt])
    latencies = []
    for txt in sample_texts:
        t0 = time.perf_counter()
        model.predict_proba([txt])
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.percentile(latencies, 50)), 2), round(float(np.percentile(latencies, 95)), 2)


def build_error_analysis(texts: list[str], y_true: np.ndarray, labels: list[str], all_probs: dict[str, np.ndarray]) -> list[dict]:
    bert_probs = all_probs["distilbert"]
    bert_preds = np.argmax(bert_probs, axis=1)
    bert_conf = np.max(bert_probs, axis=1)
    tfidf_preds = np.argmax(all_probs["tfidf_hybrid"], axis=1)
    w2v_preds = np.argmax(all_probs["w2v_mlp"], axis=1)

    wrong_idx = np.where(bert_preds != y_true)[0]
    ranked = wrong_idx[np.argsort(bert_conf[wrong_idx])[::-1]][:25]
    return [
        {
            "headline": texts[i],
            "true_label": labels[int(y_true[i])],
            "distilbert_pred": labels[int(bert_preds[i])],
            "distilbert_confidence": round(float(bert_conf[i]), 4),
            "tfidf_hybrid_pred": labels[int(tfidf_preds[i])],
            "w2v_mlp_pred": labels[int(w2v_preds[i])],
        }
        for i in ranked
    ]


def render_dashboard(summary: dict, labels: list[str], best_cm: np.ndarray, out_path: Path) -> None:
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        pass

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2), dpi=180)
    fig.patch.set_facecolor("white")

    model_keys = ["tfidf_hybrid", "w2v_mlp", "distilbert"]
    display_names = ["Tier 1:\nTF-IDF Hybrid", "Tier 2:\nWord2Vec MLP", "Tier 3:\nDistilBERT (MPS)"]
    colors = ["#2563eb", "#f59e0b", "#10b981"]

    ax1 = axes[0]
    metric_names = labels + ["MACRO-F1"]
    x = np.arange(len(metric_names))
    width = 0.25
    for idx, (m_key, m_name, col) in enumerate(zip(model_keys, display_names, colors)):
        m = summary["models"][m_key]
        vals = [m["per_class_f1"][lbl] for lbl in labels] + [m["macro_f1"]]
        bars = ax1.bar(x + (idx - 1) * width, vals, width=width, label=m_name.replace("\n", " "), color=col, edgecolor="#1e293b", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metric_names, fontsize=8.5, fontweight="bold")
    ax1.set_ylim(0.50, 1.06)
    ax1.set_ylabel("F1-Score", fontsize=9.5)
    ax1.set_title("Per-Class & Macro-F1 Across Paradigms\n(17:1 Imbalanced News Headlines)", fontsize=10.5, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True)

    ax2 = axes[1]
    p50s = [summary["models"][k]["latency_p50_ms"] for k in model_keys]
    f1s = [summary["models"][k]["macro_f1"] for k in model_keys]
    sizes = [summary["models"][k]["artifact_size_mb"] for k in model_keys]
    ax2.scatter(p50s, f1s, s=[max(s * 2.4, 90) for s in sizes], c=colors, edgecolors="#0f172a", linewidth=1.2, zorder=4)
    for name, px, fy, sz in zip(display_names, p50s, f1s, sizes):
        ax2.annotate(f"{name.replace(chr(10), ' ')}\n({px:.1f} ms | {sz:.1f} MB)", (px, fy), textcoords="offset points", xytext=(0, 12), ha="center", fontsize=8, fontweight="bold")
    ax2.set_xscale("log")
    ax2.set_xlim(min(p50s) * 0.5, max(p50s) * 2.5)
    ax2.set_ylim(0.80, 0.94)
    ax2.set_xlabel("p50 Single-Headline Latency (ms, log scale)", fontsize=9.5)
    ax2.set_ylabel("Test Macro-F1", fontsize=9.5)
    ax2.set_title("Accuracy vs. Latency & Disk Footprint\n(Bubble Area = Model Size in MB)", fontsize=10.5, fontweight="bold", pad=10)

    ax3 = axes[2]
    cm_norm = best_cm.astype(np.float64) / np.maximum(best_cm.sum(axis=1, keepdims=True), 1)
    im = ax3.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax3.set_xticks(np.arange(len(labels)))
    ax3.set_yticks(np.arange(len(labels)))
    ax3.set_xticklabels(labels, fontsize=8.5, fontweight="bold")
    ax3.set_yticklabels(labels, fontsize=8.5, fontweight="bold")
    ax3.set_xlabel("Predicted Category", fontsize=9.5)
    ax3.set_ylabel("True Category", fontsize=9.5)
    ax3.set_title("DistilBERT Normalized Confusion Matrix\n(Row Recall % & Raw Test Counts)", fontsize=10.5, fontweight="bold", pad=10)
    for r in range(len(labels)):
        for c in range(len(labels)):
            pct = cm_norm[r, c] * 100.0
            txt_col = "white" if cm_norm[r, c] > 0.55 else "#0f172a"
            ax3.text(c, r, f"{pct:.1f}%\n({best_cm[r, c]:,})", ha="center", va="center", fontsize=8.2, fontweight="bold", color=txt_col)
    fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)

    fig.suptitle("Extensible NLP Text Classification Benchmark (Apple M2 • 54,848 HuffPost Headlines)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def generate_readme(summary: dict, labels: list[str], readme_path: Path) -> None:
    rows = []
    titles = {
        "tfidf_hybrid": "Tier 1: Word+Char TF-IDF + SpaCy NER + LinearSVC",
        "w2v_mlp": "Tier 2: Domain Word2Vec (IDF-Pool) + Metadata MLP",
        "distilbert": "Tier 3: Fine-Tuned DistilBERT (`MPS` GPU)",
    }
    for k in ["tfidf_hybrid", "w2v_mlp", "distilbert"]:
        m = summary["models"][k]
        rows.append(
            f"| **{titles[k]}** | {m['accuracy']*100:.2f}% | **{m['macro_f1']:.4f}** | {m['per_class_f1']['TECH']:.4f} | {m['ece']:.4f} | {m['latency_p50_ms']:.2f} ms | {m['artifact_size_mb']:.2f} MB |"
        )
    table_body = "\n".join(rows)
    fence = chr(96) * 3

    readme = f"""# Extensible NLP Text Classification Benchmark

An upgradable, configuration-driven NLP benchmarking and serving suite built from scratch in **Python**, **scikit-learn**, **SpaCy**, **Gensim**, **PyTorch**, **Hugging Face Transformers**, and **FastAPI** on **Apple Silicon (`{summary['hardware']['machine']}`)**.

![NLP Benchmark Dashboard](artifacts/nlp_benchmark_dashboard.png)

## Benchmark Results (Test Split: `10,970` Headlines)

| Model Tier | Accuracy | Macro-F1 | `TECH` F1 | Calibration (ECE) | p50 Latency | Disk Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{table_body}

## Quickstart & Live API

{fence}bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m src.evaluation.benchmark
uvicorn src.api.server:app --reload
{fence}
"""
    readme_path.write_text(readme, encoding="utf-8")


def main() -> None:
    cfg = load_config()
    _, _, test_df, labels = prepare_splits(cfg)
    test_texts = test_df["text"].tolist()
    y_true = test_df["label_id"].to_numpy()
    latency_sample = test_texts[:100]

    loaded_models = {
        "tfidf_hybrid": (TfidfHybridClassifier.load(MODELS_DIR), MODELS_DIR / "tfidf_hybrid.joblib"),
        "w2v_mlp": (Word2VecMlpClassifier.load(MODELS_DIR), MODELS_DIR / "w2v_mlp"),
        "distilbert": (DistilBertClassifier.load(MODELS_DIR), MODELS_DIR / "distilbert"),
    }

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {"platform": platform.platform(), "machine": platform.machine(), "python_version": platform.python_version()},
        "test_samples": len(test_texts),
        "labels": labels,
        "models": {},
    }
    all_probs = {}
    best_cm = None

    for key, (model, artifact_path) in loaded_models.items():
        print(f"[Benchmark] Evaluating '{key}' on {len(test_texts):,} test headlines...")
        probs = model.predict_proba(test_texts)
        preds = np.argmax(probs, axis=1)
        all_probs[key] = probs

        p50_ms, p95_ms = measure_single_latency_ms(model, latency_sample)
        per_f1 = f1_score(y_true, preds, average=None)
        per_rec = recall_score(y_true, preds, average=None)
        per_prec = precision_score(y_true, preds, average=None)

        summary["models"][key] = {
            "accuracy": round(float(accuracy_score(y_true, preds)), 4),
            "macro_f1": round(float(f1_score(y_true, preds, average="macro")), 4),
            "ece": expected_calibration_error(probs, y_true),
            "latency_p50_ms": p50_ms,
            "latency_p95_ms": p95_ms,
            "artifact_size_mb": model.artifact_size_mb(artifact_path),
            "per_class_f1": {lbl: round(float(v), 4) for lbl, v in zip(labels, per_f1)},
            "per_class_recall": {lbl: round(float(v), 4) for lbl, v in zip(labels, per_rec)},
            "per_class_precision": {lbl: round(float(v), 4) for lbl, v in zip(labels, per_prec)},
        }
        if key == "distilbert":
            best_cm = confusion_matrix(y_true, preds)

    assert best_cm is not None
    errors = build_error_analysis(test_texts, y_true, labels, all_probs)

    (ARTIFACTS_DIR / "benchmark_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "error_analysis.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    render_dashboard(summary, labels, best_cm, ARTIFACTS_DIR / "nlp_benchmark_dashboard.png")
    generate_readme(summary, labels, Path("README.md"))

    print("\n=== Benchmark Complete ===")
    for k, m in summary["models"].items():
        print(f"  {k:14s} | Macro-F1: {m['macro_f1']:.4f} | TECH F1: {m['per_class_f1']['TECH']:.4f} | ECE: {m['ece']:.4f} | p50: {m['latency_p50_ms']:.2f} ms")
    print("Saved artifacts/benchmark_results.json, artifacts/error_analysis.json, artifacts/nlp_benchmark_dashboard.png, and README.md")


if __name__ == "__main__":
    main()
