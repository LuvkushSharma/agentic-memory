from fastapi.testclient import TestClient


def test_metrics_endpoint_uses_prometheus_format_and_records_api_requests(
    client: TestClient,
) -> None:
    client.get("/health")

    response = client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "agentic_memory_http_requests_total" in response.text
    assert 'method="GET",route="/health",status="200"' in response.text
    # Scraping metrics must not itself add a new request sample.
    assert 'route="/metrics"' not in response.text


def test_readiness_metric_is_set_by_readiness_probe(client: TestClient) -> None:
    assert client.get("/ready").status_code == 200

    metrics = client.get("/metrics").text

    assert "agentic_memory_api_ready 1.0" in metrics
