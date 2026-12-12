# ADR-0004: Serve LightGBM natively and the GRU through ONNX Runtime

**Status:** accepted

## Context
PyTorch is ~200 MB (CPU) to ~2.5 GB (CUDA) and is only needed to *train*. Shipping it in the API
image makes builds slow, images large and the attack surface wider.

## Decision
* Runtime dependencies in `pyproject.toml` are exactly what serving needs (FastAPI, LightGBM,
  ONNX Runtime, pandas, pydantic). Training libraries live in the `pipeline` / `dl` groups.
* The GRU is exported to ONNX with **preprocessing baked in as buffers** (NaN imputation,
  signed-log, standardisation), so the serving code passes raw features and cannot drift from
  training. Export parity is checked in the training stage.
* Multi-stage Dockerfile, non-root user, `HEALTHCHECK` on `/ready`; CI builds the image and
  smoke-tests `/ready`, `/model-info`, `/predict`.

## Consequences
* Serving artifacts (`models/*.txt|onnx|json`, a few MB) are committed so the image, API tests and
  the Hugging Face demo work without re-running the pipeline.
