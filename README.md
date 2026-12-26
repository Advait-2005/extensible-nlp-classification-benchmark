# Extensible NLP Text Classification Benchmark

An upgradable, configuration-driven NLP benchmarking and serving suite built from scratch in **Python**, **scikit-learn**, **SpaCy**, **Gensim**, **PyTorch**, **Hugging Face Transformers**, and **FastAPI** on **Apple Silicon (`arm64`)**.

![NLP Benchmark Dashboard](artifacts/nlp_benchmark_dashboard.png)

## Benchmark Results (Test Split: `10,970` Headlines)

| Model Tier | Accuracy | Macro-F1 | `TECH` F1 | Calibration (ECE) | p50 Latency | Disk Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier 1: Word+Char TF-IDF + SpaCy NER + LinearSVC** | 93.93% | **0.8663** | 0.7184 | 0.0178 | 3.65 ms | 21.32 MB |
| **Tier 2: Domain Word2Vec (IDF-Pool) + Metadata MLP** | 92.11% | **0.8335** | 0.6533 | 0.0232 | 1.57 ms | 15.20 MB |
| **Tier 3: Fine-Tuned DistilBERT (`MPS` GPU)** | 95.58% | **0.9073** | 0.8053 | 0.0184 | 8.60 ms | 256.11 MB |

## Quickstart & Live API

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m src.evaluation.benchmark
uvicorn src.api.server:app --reload
```
