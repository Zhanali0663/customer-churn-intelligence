"""API contract tests against the committed serving artifacts (skipped if models are not built)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from churn_intel.serving import api

pytestmark = pytest.mark.skipif(
    not (api.MODELS_DIR / "model_meta.json").exists(), reason="model artifacts not built"
)


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with TestClient(api.app) as c:
        yield c


def test_health_and_ready(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").status_code == 200


def test_model_info(client: TestClient) -> None:
    info = client.get("/model-info").json()
    assert info["champion"] in {"lightgbm", "gru", "ensemble"}
    assert "recency_days" in info["features"]


def test_predict_partial_features_is_imputed(client: TestClient) -> None:
    body = {"customers": [{"features": {"recency_days": 200, "orders_total": 1, "revenue_365d": 80}}]}
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    p = r.json()["predictions"][0]
    assert 0 <= p["churn_probability"] <= 1
    assert p["warnings"]
    assert len(p["top_drivers"]) == 5


def test_risk_is_monotone_in_recency(client: TestClient) -> None:
    """Sanity: same customer, longer silence -> not lower churn risk."""
    base = {"orders_total": 5, "revenue_365d": 900, "orders_365d": 5, "tenure_days": 400}
    rows = [{"features": {**base, "recency_days": d}} for d in (5, 300)]
    probs = [
        p["churn_probability"]
        for p in client.post("/predict", json={"customers": rows}).json()["predictions"]
    ]
    assert probs[1] >= probs[0]


def test_sequence_shape_validated(client: TestClient) -> None:
    body = {"customers": [{"features": {"recency_days": 10}, "sequence": [[1, 1, 1, 0]] * 3}]}
    assert client.post("/predict", json=body).status_code == 422


def test_unknown_feature_rejected(client: TestClient) -> None:
    body = {"customers": [{"features": {"shoe_size": 42}}]}
    assert client.post("/predict", json=body).status_code == 422


def test_score_known_and_unknown_customer(client: TestClient) -> None:
    snap = api.STATE.get("snapshot")
    if snap is None:
        pytest.skip("no snapshot bundled")
    cid = int(snap.index[0])
    r = client.get(f"/customers/{cid}")
    assert r.status_code == 200
    assert r.json()["model"] in {"lightgbm", "gru", "ensemble"}
    assert client.get("/customers/999999999").status_code == 404
