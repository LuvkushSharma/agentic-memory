"""Low-cardinality Prometheus metrics for service health and HTTP traffic."""

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from prometheus_client import REGISTRY

HTTP_REQUESTS = Counter(
    "agentic_memory_http_requests_total",
    "Completed HTTP requests.",
    ("method", "route", "status"),
)
HTTP_REQUEST_DURATION = Histogram(
    "agentic_memory_http_request_duration_seconds",
    "Time spent handling HTTP requests.",
    ("method", "route"),
)
API_READY = Gauge(
    "agentic_memory_api_ready",
    "Whether the most recent readiness check succeeded.",
)
WORKER_OPERATIONS = Counter(
    "agentic_memory_worker_operations_total",
    "Extraction operations completed by the worker, including retries.",
    ("outcome",),
)
WORKER_OPERATION_DURATION = Histogram(
    "agentic_memory_worker_operation_duration_seconds",
    "Time spent processing one extraction attempt.",
)
WORKER_QUEUE_DEPTH = Gauge(
    "agentic_memory_worker_queue_depth",
    "Current number of extraction operations by state.",
    ("status",),
)
WORKER_FAILED_OPERATIONS = Gauge(
    "agentic_memory_worker_failed_operations",
    "Current number of extraction operations in the failed state.",
)


def render_metrics() -> tuple[bytes, str]:
    """Render process metrics in the Prometheus text exposition format."""
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
