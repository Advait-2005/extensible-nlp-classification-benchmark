import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pathlib import Path
import time
import joblib
import numpy as np
from sklearn.metrics import classification_report, f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data.loader import load_config, prepare_splits
from src.models.registry import BaseTextClassifier, register_model


def _select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@register_model("distilbert")
class DistilBertClassifier(BaseTextClassifier):
    """Tier 3: Fine-tuned DistilBERT sequence classifier accelerated on Apple Silicon MPS."""

    def __init__(self, labels: list[str], cfg: dict) -> None:
        super().__init__(labels, cfg)
        self.bert_cfg = cfg["models"]["distilbert"]
        self.seed = cfg["project"]["random_state"]
        self.device = _select_device()
        self.pretrained_name = self.bert_cfg["pretrained_name"]
        self.max_length = int(self.bert_cfg["max_length"])
        self.tokenizer = None
        self.model = None

    def _ensure_initialized(self) -> None:
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.pretrained_name)
        if self.model is None:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.pretrained_name,
                num_labels=len(self.labels),
            )

    def _tokenize(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.tokenizer is not None
        enc = self.tokenizer(
            [str(t) for t in texts],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return enc["input_ids"], enc["attention_mask"]

    def fit(
        self,
        train_texts: list[str],
        train_y: np.ndarray,
        val_texts: list[str] | None = None,
        val_y: np.ndarray | None = None,
    ) -> "DistilBertClassifier":
        torch.manual_seed(self.seed)
        self._ensure_initialized()
        assert self.model is not None

        self.model.to(self.device)
        ids, mask = self._tokenize(train_texts)
        ds = TensorDataset(ids, mask, torch.tensor(train_y, dtype=torch.long))
        batch_size = int(self.bert_cfg["batch_size"])
        epochs = int(self.bert_cfg["epochs"])
        lr = float(self.bert_cfg["learning_rate"])

        loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
        counts = np.bincount(train_y, minlength=len(self.labels)).astype(np.float32)
        weights = 1.0 / np.sqrt(np.maximum(counts, 1.0))
        weights = weights / weights.mean()

        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=self.device))
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = max(len(loader) * epochs, 1)
        scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.1, total_iters=total_steps)

        best_val_f1 = -1.0
        best_state = None

        for epoch in range(1, epochs + 1):
            self.model.train()
            running_loss = 0.0
            for b_ids, b_mask, b_y in loader:
                b_ids = b_ids.to(self.device)
                b_mask = b_mask.to(self.device)
                b_y = b_y.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(input_ids=b_ids, attention_mask=b_mask)
                loss = loss_fn(outputs.logits, b_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                running_loss += float(loss.item())

            avg_loss = running_loss / max(len(loader), 1)
            if val_texts is not None and val_y is not None:
                val_preds = self.predict(val_texts)
                val_f1 = float(f1_score(val_y, val_preds, average="macro"))
                print(f"  [DistilBERT | {self.device}] Epoch {epoch}/{epochs} | Loss: {avg_loss:.4f} | Val Macro-F1: {val_f1:.4f}")
                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                print(f"  [DistilBERT | {self.device}] Epoch {epoch}/{epochs} | Loss: {avg_loss:.4f}")

        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.model.to(self.device)
        return self

    def predict_proba(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        if not texts:
            return np.empty((0, len(self.labels)), dtype=np.float32)
        self._ensure_initialized()
        assert self.model is not None

        self.model.to(self.device)
        self.model.eval()
        ids, mask = self._tokenize(texts)
        probs_list = []

        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                b_ids = ids[start : start + batch_size].to(self.device)
                b_mask = mask[start : start + batch_size].to(self.device)
                logits = self.model(input_ids=b_ids, attention_mask=b_mask).logits
                probs_list.append(torch.softmax(logits, dim=-1).cpu().numpy())

        return np.vstack(probs_list)

    def save(self, artifact_dir: str | Path) -> Path:
        out_dir = Path(artifact_dir) / "distilbert"
        out_dir.mkdir(parents=True, exist_ok=True)
        assert self.model is not None and self.tokenizer is not None
        self.model.save_pretrained(out_dir)
        self.tokenizer.save_pretrained(out_dir)
        joblib.dump({"labels": self.labels, "cfg": self.cfg}, out_dir / "meta.joblib")
        return out_dir

    @classmethod
    def load(cls, artifact_dir: str | Path) -> "DistilBertClassifier":
        out_dir = Path(artifact_dir) / "distilbert"
        meta = joblib.load(out_dir / "meta.joblib")
        model = cls(labels=meta["labels"], cfg=meta["cfg"])
        model.tokenizer = AutoTokenizer.from_pretrained(out_dir)
        model.model = AutoModelForSequenceClassification.from_pretrained(out_dir)
        model.model.to(model.device)
        return model


if __name__ == "__main__":
    cfg = load_config()
    train_df, val_df, test_df, labels = prepare_splits(cfg)

    t0 = time.perf_counter()
    model = DistilBertClassifier(labels=labels, cfg=cfg).fit(
        train_df["text"].tolist(),
        train_df["label_id"].to_numpy(),
        val_texts=val_df["text"].tolist(),
        val_y=val_df["label_id"].to_numpy(),
    )
    train_sec = time.perf_counter() - t0

    preds = model.predict(test_df["text"].tolist())
    macro_f1 = f1_score(test_df["label_id"].to_numpy(), preds, average="macro")
    saved_dir = model.save("artifacts/models")

    print(f"\n[Tier 3: DistilBERT ({model.device})] Train time: {train_sec:.2f}s | Test Macro-F1: {macro_f1:.4f} | Size: {model.artifact_size_mb(saved_dir)} MB")
    print(classification_report(test_df["label_id"].to_numpy(), preds, target_names=labels, digits=4))
