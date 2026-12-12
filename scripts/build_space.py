"""Assemble a self-contained Hugging Face Space (Gradio SDK) in ./space_build.

Usage:  uv run python scripts/build_space.py [--github-url URL]
Then:   uv run --with huggingface_hub hf upload <user>/<space> space_build . --repo-type space
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "space_build"
SERVING_MODULES = [
    "__init__.py",
    "config.py",
    "evaluation/__init__.py",
    "evaluation/business.py",
    "serving/__init__.py",
    "serving/predictor.py",
]
MODEL_FILES = [
    "lightgbm.txt",
    "gru.onnx",
    "model_meta.json",
    "metrics.json",
    "latest_snapshot.parquet",
    "latest_sequences.npz",
]
REQUIREMENTS = """numpy>=1.26
pandas>=2.2
pyarrow>=17
lightgbm>=4.5
onnxruntime>=1.19
pydantic>=2.8
pyyaml>=6.0
matplotlib>=3.9
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--github-url", default="https://github.com/")
    args = ap.parse_args()
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "models").mkdir(parents=True)
    shutil.copy(ROOT / "app" / "app.py", OUT / "app.py")
    shutil.copy(ROOT / "params.yaml", OUT / "params.yaml")
    for rel in SERVING_MODULES:
        dst = OUT / "src" / "churn_intel" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / "src" / "churn_intel" / rel, dst)
    for f in MODEL_FILES:
        shutil.copy(ROOT / "models" / f, OUT / "models" / f)
    (OUT / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    (OUT / "README.md").write_text(
        f"""---
title: Customer Churn Intelligence
emoji: 📉
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
license: mit
short_description: Who will stop buying - and is it worth keeping them?
---

Interactive demo of an end-to-end churn system trained on ~800k real e-commerce transactions
(UCI Online Retail II): leakage-safe labels, LightGBM + PyTorch GRU (served via ONNX), SHAP
explanations and profit-optimal retention targeting.

Code, tests, methodology: {args.github_url}
""",
        encoding="utf-8",
    )
    print(f"space bundle ready: {OUT}")


if __name__ == "__main__":
    main()
