from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC

from src.data.loader import load_config, prepare_splits
from src.features.linguistic import LinguisticMetadataExtractor, clean_headline
from src.models.registry import BaseTextClassifier, register_model


@register_model("tfidf_hybrid")
class TfidfHybridClassifier(BaseTextClassifier):
    """Tier 1: Word + Char TF-IDF fused with SpaCy NER/length metadata + Calibrated LinearSVC."""

    def __init__(self, labels: list[str], cfg: dict) -> None:
        super().__init__(labels, cfg)
        feat_cfg = cfg["features"]
        seed = cfg["project"]["random_state"]
        max_feats = feat_cfg["tfidf_max_features"]
        ngram_range = tuple(feat_cfg["tfidf_ngram_range"])

        meta_pipe = Pipeline(
            steps=[
                (
                    "extract",
                    LinguisticMetadataExtractor(
                        spacy_model=feat_cfg["spacy_model"],
                        ner_labels=tuple(feat_cfg["ner_labels"]),
                    ),
                ),
                ("scale", MaxAbsScaler()),
            ]
        )

        features = ColumnTransformer(
            transformers=[
                (
                    "word_tfidf",
                    TfidfVectorizer(
                        preprocessor=clean_headline,
                        ngram_range=ngram_range,
                        max_features=max_feats,
                        sublinear_tf=True,
                    ),
                    "text",
                ),
                (
                    "char_tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        max_features=max_feats,
                        sublinear_tf=True,
                    ),
                    "text",
                ),
                ("meta", meta_pipe, "text"),
            ]
        )

        base_svc = LinearSVC(C=0.5, class_weight="balanced", random_state=seed)
        calibrated_svc = CalibratedClassifierCV(estimator=base_svc, cv=3, method="sigmoid")
        self.pipeline = Pipeline(steps=[("features", features), ("clf", calibrated_svc)])

    @staticmethod
    def _to_frame(texts: list[str]) -> pd.DataFrame:
        return pd.DataFrame({"text": [str(t) for t in texts]})

    def fit(
        self,
        train_texts: list[str],
        train_y: np.ndarray,
        val_texts: list[str] | None = None,
        val_y: np.ndarray | None = None,
    ) -> "TfidfHybridClassifier":
        self.pipeline.fit(self._to_frame(train_texts), train_y)
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.pipeline.predict_proba(self._to_frame(texts))

    def top_features_per_class(self, top_k: int = 8) -> dict[str, list[str]]:
        """Extracts top weighted n-grams and metadata signals per category."""
        feat_names = self.pipeline.named_steps["features"].get_feature_names_out()
        cal_clfs = self.pipeline.named_steps["clf"].calibrated_classifiers_
        coefs = np.mean([c.estimator.coef_ for c in cal_clfs], axis=0)
        summary = {}
        for idx, label in enumerate(self.labels):
            top_idx = np.argsort(coefs[idx])[::-1][:top_k]
            summary[label] = [str(feat_names[i]).split("__", 1)[-1] for i in top_idx]
        return summary

    def save(self, artifact_dir: str | Path) -> Path:
        out_path = Path(artifact_dir) / "tfidf_hybrid.joblib"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"labels": self.labels, "cfg": self.cfg, "pipeline": self.pipeline}, out_path)
        return out_path

    @classmethod
    def load(cls, artifact_dir: str | Path) -> "TfidfHybridClassifier":
        payload = joblib.load(Path(artifact_dir) / "tfidf_hybrid.joblib")
        model = cls(labels=payload["labels"], cfg=payload["cfg"])
        model.pipeline = payload["pipeline"]
        return model


if __name__ == "__main__":
    cfg = load_config()
    train_df, val_df, test_df, labels = prepare_splits(cfg)

    t0 = time.perf_counter()
    model = TfidfHybridClassifier(labels=labels, cfg=cfg).fit(
        train_df["text"].tolist(), train_df["label_id"].to_numpy()
    )
    train_sec = time.perf_counter() - t0

    preds = model.predict(test_df["text"].tolist())
    macro_f1 = f1_score(test_df["label_id"].to_numpy(), preds, average="macro")
    saved_path = model.save("artifacts/models")

    print(f"\n[Tier 1: TF-IDF Hybrid] Train time: {train_sec:.2f}s | Test Macro-F1: {macro_f1:.4f} | Size: {model.artifact_size_mb(saved_path)} MB")
    print(classification_report(test_df["label_id"].to_numpy(), preds, target_names=labels, digits=4))
    print("Top predictive signals per class:", model.top_features_per_class(top_k=6))
