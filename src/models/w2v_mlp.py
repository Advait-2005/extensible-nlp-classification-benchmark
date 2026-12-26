from pathlib import Path
import time
from gensim.models import Word2Vec
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.loader import load_config, prepare_splits
from src.features.linguistic import LinguisticMetadataExtractor, clean_headline
from src.models.registry import BaseTextClassifier, register_model


class _DenseFusionMLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@register_model("w2v_mlp")
class Word2VecMlpClassifier(BaseTextClassifier):
    """Tier 2: Domain-trained Word2Vec (IDF-mean + max pooling) + SpaCy metadata + PyTorch MLP."""

    def __init__(self, labels: list[str], cfg: dict) -> None:
        super().__init__(labels, cfg)
        self.w2v_cfg = cfg["models"]["word2vec"]
        feat_cfg = cfg["features"]
        self.seed = cfg["project"]["random_state"]
        self.meta_extractor = LinguisticMetadataExtractor(
            spacy_model=feat_cfg["spacy_model"],
            ner_labels=tuple(feat_cfg["ner_labels"]),
        )
        self.w2v: Word2Vec | None = None
        self.idf_map: dict[str, float] = {}
        self.scaler = StandardScaler()
        self.in_dim = self.w2v_cfg["vector_size"] * 2 + 7 + len(feat_cfg["ner_labels"])
        self.net = _DenseFusionMLP(self.in_dim, len(self.labels))

    def _featurize(self, texts: list[str]) -> np.ndarray:
        assert self.w2v is not None, "Model must be fitted before featurizing."
        dim = self.w2v_cfg["vector_size"]
        wv = self.w2v.wv
        emb_feats = np.zeros((len(texts), dim * 2), dtype=np.float32)

        for idx, raw in enumerate(texts):
            tokens = clean_headline(raw).split()
            vecs, weights = [], []
            for tok in tokens:
                if tok in wv:
                    vecs.append(wv[tok])
                    weights.append(self.idf_map.get(tok, 1.0))
            if vecs:
                mat = np.asarray(vecs, dtype=np.float32)
                w = np.asarray(weights, dtype=np.float32)[:, None]
                emb_feats[idx, :dim] = (mat * w).sum(axis=0) / max(float(w.sum()), 1e-6)
                emb_feats[idx, dim:] = mat.max(axis=0)

        meta_feats = self.meta_extractor.transform(texts)
        return np.hstack([emb_feats, meta_feats])

    def fit(
        self,
        train_texts: list[str],
        train_y: np.ndarray,
        val_texts: list[str] | None = None,
        val_y: np.ndarray | None = None,
    ) -> "Word2VecMlpClassifier":
        torch.manual_seed(self.seed)
        tokenized = [clean_headline(t).split() for t in train_texts]
        self.w2v = Word2Vec(
            sentences=tokenized,
            vector_size=self.w2v_cfg["vector_size"],
            window=self.w2v_cfg["window"],
            min_count=self.w2v_cfg["min_count"],
            sg=1,
            workers=4,
            epochs=self.w2v_cfg["epochs"],
            seed=self.seed,
        )

        tfidf = TfidfVectorizer(preprocessor=clean_headline, token_pattern=r"(?u)\b\w+\b")
        tfidf.fit(train_texts)
        self.idf_map = dict(zip(tfidf.get_feature_names_out(), tfidf.idf_))

        X_train = self.scaler.fit_transform(self._featurize(train_texts))
        counts = np.bincount(train_y, minlength=len(self.labels)).astype(np.float32)
        weights = (1.0 / np.sqrt(np.maximum(counts, 1.0)))
        weights = weights / weights.mean()

        ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(train_y, dtype=torch.long))
        loader = DataLoader(ds, batch_size=256, shuffle=True)
        opt = torch.optim.AdamW(self.net.parameters(), lr=1.5e-3, weight_decay=1e-2)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))

        self.net.train()
        for _ in range(14):
            for bx, by in loader:
                opt.zero_grad()
                loss = loss_fn(self.net(bx), by)
                loss.backward()
                opt.step()
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        X = self.scaler.transform(self._featurize(texts))
        self.net.eval()
        with torch.no_grad():
            logits = self.net(torch.tensor(X, dtype=torch.float32))
            return torch.softmax(logits, dim=-1).numpy()

    def save(self, artifact_dir: str | Path) -> Path:
        out_dir = Path(artifact_dir) / "w2v_mlp"
        out_dir.mkdir(parents=True, exist_ok=True)
        assert self.w2v is not None
        self.w2v.save(str(out_dir / "w2v.model"))
        torch.save(self.net.state_dict(), out_dir / "mlp_weights.pt")
        joblib.dump({"labels": self.labels, "cfg": self.cfg, "idf_map": self.idf_map, "scaler": self.scaler}, out_dir / "meta.joblib")
        return out_dir

    @classmethod
    def load(cls, artifact_dir: str | Path) -> "Word2VecMlpClassifier":
        out_dir = Path(artifact_dir) / "w2v_mlp"
        meta = joblib.load(out_dir / "meta.joblib")
        model = cls(labels=meta["labels"], cfg=meta["cfg"])
        model.idf_map = meta["idf_map"]
        model.scaler = meta["scaler"]
        model.w2v = Word2Vec.load(str(out_dir / "w2v.model"))
        model.net.load_state_dict(torch.load(out_dir / "mlp_weights.pt", map_location="cpu", weights_only=True))
        return model


if __name__ == "__main__":
    cfg = load_config()
    train_df, val_df, test_df, labels = prepare_splits(cfg)

    t0 = time.perf_counter()
    model = Word2VecMlpClassifier(labels=labels, cfg=cfg).fit(
        train_df["text"].tolist(), train_df["label_id"].to_numpy()
    )
    train_sec = time.perf_counter() - t0

    preds = model.predict(test_df["text"].tolist())
    macro_f1 = f1_score(test_df["label_id"].to_numpy(), preds, average="macro")
    saved_dir = model.save("artifacts/models")

    print(f"\n[Tier 2: Word2Vec + Metadata MLP] Train time: {train_sec:.2f}s | Test Macro-F1: {macro_f1:.4f} | Size: {model.artifact_size_mb(saved_dir)} MB")
    print(classification_report(test_df["label_id"].to_numpy(), preds, target_names=labels, digits=4))
