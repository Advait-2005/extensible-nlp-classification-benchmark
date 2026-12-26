import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
import yaml


def load_config(config_path: str | Path = "configs/benchmark.yaml") -> dict:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _read_jsonl(path: Path) -> pd.DataFrame:
    records = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return pd.DataFrame(records)


def load_raw_news_df(cfg: dict) -> pd.DataFrame:
    """Loads local JSONL news data if present, or downloads & caches from Hugging Face."""
    data_cfg = cfg["data"]
    for candidate in data_cfg.get("local_candidates", []):
        p = Path(candidate).expanduser()
        if p.exists():
            print(f"[Data] Loading local dataset -> {p}")
            return _read_jsonl(p)

    cache_path = Path(data_cfg["cache_path"])
    if cache_path.exists():
        print(f"[Data] Loading cached dataset -> {cache_path}")
        return _read_jsonl(cache_path)

    from datasets import load_dataset

    hf_id = data_cfg["hf_dataset_id"]
    print(f"[Data] Downloading '{hf_id}' from Hugging Face...")
    ds = load_dataset(hf_id, split="train")
    df = ds.to_pandas()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(cache_path, orient="records", lines=True, force_ascii=False)
    print(f"[Data] Cached {len(df):,} rows -> {cache_path}")
    return df


def prepare_splits(
    cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Cleans, deduplicates, filters categories, and returns stratified train/val/test splits."""
    data_cfg = cfg["data"]
    seed = cfg["project"]["random_state"]

    df = load_raw_news_df(cfg)
    df["category"] = df["category"].astype(str).str.strip()

    target_cats = data_cfg.get("categories") or []
    if target_cats:
        df = df[df["category"].isin(target_cats)].copy()

    headline = df["headline"].fillna("").astype(str).str.strip()
    if data_cfg.get("use_short_description", False) and "short_description" in df.columns:
        desc = df["short_description"].fillna("").astype(str).str.strip()
        df["text"] = (headline + ". " + desc).str.strip(" .")
    else:
        df["text"] = headline

    df = df[df["text"].str.len() > 0][["category", "text"]].rename(
        columns={"category": "label"}
    )
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["label", "text"]).reset_index(drop=True)
    removed = before_dedup - len(df)

    labels = sorted(df["label"].unique().tolist())
    label_to_id = {lbl: idx for idx, lbl in enumerate(labels)}
    df["label_id"] = df["label"].map(label_to_id)

    test_size = data_cfg["test_size"]
    val_size = data_cfg["val_size"]

    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df["label_id"],
    )
    rel_val_size = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=rel_val_size,
        random_state=seed,
        stratify=train_val_df["label_id"],
    )

    print(f"[Data] Deduplicated {removed:,} exact duplicates | Usable rows: {len(df):,}")
    print(f"[Data] Split sizes -> Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")
    dist = df["label"].value_counts().to_dict()
    print(f"[Data] Class distribution: {dist}")

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
        labels,
    )


if __name__ == "__main__":
    config = load_config()
    prepare_splits(config)
