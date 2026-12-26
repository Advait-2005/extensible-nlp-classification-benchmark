import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import spacy

URL_RE = re.compile(r"https?://\S+|www\.\S+")
NON_ALPHA_RE = re.compile(r"[^a-z0-9\s]")
MULTI_SPACE_RE = re.compile(r"\s+")
STOPWORDS = set(ENGLISH_STOP_WORDS) - {"not", "no", "nor", "never", "against"}


def clean_headline(text: str) -> str:
    """Normalizes text and prevents empty strings on stopword-only headlines."""
    raw = str(text).strip()
    lowered = URL_RE.sub(" ", raw.lower())
    alpha_only = NON_ALPHA_RE.sub(" ", lowered)
    tokens = [
        tok for tok in MULTI_SPACE_RE.sub(" ", alpha_only).strip().split()
        if tok not in STOPWORDS
    ]
    if tokens:
        return " ".join(tokens)
    fallback = MULTI_SPACE_RE.sub(" ", alpha_only).strip()
    return fallback if fallback else "empty_headline"


class LinguisticMetadataExtractor(BaseEstimator, TransformerMixin):
    """Extracts structural length features and batched SpaCy NER entity counts."""

    def __init__(
        self,
        spacy_model: str = "en_core_web_sm",
        ner_labels: tuple[str, ...] = ("PERSON", "ORG", "GPE", "PRODUCT", "EVENT", "NORP"),
        batch_size: int = 1024,
    ) -> None:
        self.spacy_model = spacy_model
        self.ner_labels = tuple(ner_labels)
        self.batch_size = batch_size
        self._nlp = None

    def _get_nlp(self):
        if self._nlp is None:
            self._nlp = spacy.load(
                self.spacy_model,
                disable=["tagger", "parser", "attribute_ruler", "lemmatizer"],
            )
        return self._nlp

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        base = [
            "char_count",
            "word_count",
            "avg_word_len",
            "upper_ratio",
            "digit_count",
            "has_quote_or_qmark",
            "total_entities",
        ]
        ner_cols = [f"ner_{lbl.lower()}" for lbl in self.ner_labels]
        return np.array(base + ner_cols, dtype=object)

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> np.ndarray:
        texts = [str(t) for t in X]
        feats = np.zeros((len(texts), 7 + len(self.ner_labels)), dtype=np.float32)
        label_to_col = {lbl: 7 + idx for idx, lbl in enumerate(self.ner_labels)}

        nlp = self._get_nlp()
        for row_idx, (raw, doc) in enumerate(
            zip(texts, nlp.pipe(texts, batch_size=self.batch_size))
        ):
            words = raw.split()
            word_cnt = len(words)
            feats[row_idx, 0] = len(raw)
            feats[row_idx, 1] = word_cnt
            feats[row_idx, 2] = sum(len(w) for w in words) / max(word_cnt, 1)
            feats[row_idx, 3] = sum(1 for c in raw if c.isupper()) / max(len(raw), 1)
            feats[row_idx, 4] = sum(1 for c in raw if c.isdigit())
            feats[row_idx, 5] = float(("?" in raw) or ("'" in raw) or ('"' in raw))
            feats[row_idx, 6] = len(doc.ents)
            for ent in doc.ents:
                col = label_to_col.get(ent.label_)
                if col is not None:
                    feats[row_idx, col] += 1.0

        return feats


if __name__ == "__main__":
    samples = [
        "What If?",
        "Apple Unveils New iPhone 16 Pro in Cupertino",
        "Senate Republicans Block Tech Antitrust Bill",
    ]
    extractor = LinguisticMetadataExtractor()
    matrix = extractor.transform(samples)
    cols = extractor.get_feature_names_out()
    for text, row in zip(samples, matrix):
        active = {c: round(float(v), 2) for c, v in zip(cols, row) if v > 0}
        print(f"Headline: '{text}' -> Clean: '{clean_headline(text)}'")
        print(f"  Active Features: {active}")
