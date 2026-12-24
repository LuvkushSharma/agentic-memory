from fastapi.testclient import TestClient


METRICS_TOKEN = "test-metrics-token-with-more-than-32-characters"


def test_metrics_endpoint_requires_authentication(client: TestClient) -> None:
    assert client.get("/metrics").status_code == 503


def test_metrics_endpoint_rejects_wrong_token(client: TestClient, monkeypatch) -> None:
    monkeypatch.setenv("MEMORY_METRICS_TOKEN", METRICS_TOKEN)
    assert client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_metrics_endpoint_uses_prometheus_format_and_records_api_requests(
    client: TestClient, monkeypatch,
) -> None:
    monkeypatch.setenv("MEMORY_METRICS_TOKEN", METRICS_TOKEN)
    client.get("/health")

    response = client.get("/metrics", headers={"Authorization": f"Bearer {METRICS_TOKEN}"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "agentic_memory_http_requests_total" in response.text
    assert 'method="GET",route="/health",status="200"' in response.text
    # Scraping metrics must not itself add a new request sample.
    assert 'route="/metrics"' not in response.text


def test_readiness_metric_is_set_by_readiness_probe(client: TestClient, monkeypatch) -> None:
    monkeypatch.setenv("MEMORY_METRICS_TOKEN", METRICS_TOKEN)
    assert client.get("/ready").status_code == 200

    metrics = client.get("/metrics", headers={"Authorization": f"Bearer {METRICS_TOKEN}"}).text

    assert "agentic_memory_api_ready 1.0" in metrics
