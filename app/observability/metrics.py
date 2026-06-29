"""Metrics collection and export."""

from typing import Any, Optional

import structlog
from opentelemetry import metrics
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource

from ..config import Settings

logger = structlog.get_logger()

_meter: Optional[metrics.Meter] = None
_counters: dict[str, metrics.Counter] = {}
_histograms: dict[str, metrics.Histogram] = {}


def setup_metrics(settings: Settings) -> None:
    """Initialize OpenTelemetry metrics."""
    global _meter

    if not settings.observability.enabled:
        logger.info("Metrics disabled")
        return

    resource = Resource.create({
        "service.name": settings.observability.service_name,
        "service.version": "1.0.0",
    })

    exporter = OTLPMetricExporter(
        endpoint=f"{settings.observability.otlp_endpoint}/v1/metrics"
    )
    reader = PeriodicExportingMetricReader(exporter, export_interval_millis=60000)

    provider = MeterProvider(resource=resource, metric_readers=[reader])
    metrics.set_meter_provider(provider)

    _meter = metrics.get_meter(settings.observability.service_name)

    # Create standard metrics
    _counters["requests_total"] = _meter.create_counter(
        name="agent_requests_total",
        description="Total number of agent requests",
        unit="1",
    )

    _counters["tool_calls_total"] = _meter.create_counter(
        name="agent_tool_calls_total",
        description="Total number of tool calls",
        unit="1",
    )

    _counters["errors_total"] = _meter.create_counter(
        name="agent_errors_total",
        description="Total number of errors",
        unit="1",
    )

    _histograms["request_duration"] = _meter.create_histogram(
        name="agent_request_duration_seconds",
        description="Request duration in seconds",
        unit="s",
    )

    _histograms["tool_duration"] = _meter.create_histogram(
        name="agent_tool_duration_seconds",
        description="Tool execution duration in seconds",
        unit="s",
    )

    _histograms["llm_tokens"] = _meter.create_histogram(
        name="agent_llm_tokens",
        description="LLM token usage",
        unit="1",
    )

    logger.info(
        "Metrics initialized",
        service_name=settings.observability.service_name,
    )


def get_meter() -> metrics.Meter:
    """Get the configured meter."""
    global _meter
    if _meter is None:
        _meter = metrics.get_meter("private-react-agent")
    return _meter


def record_metric(
    name: str,
    value: float,
    metric_type: str = "counter",
    attributes: Optional[dict[str, Any]] = None,
) -> None:
    """Record a metric value."""
    attrs = attributes or {}

    if metric_type == "counter":
        if name in _counters:
            _counters[name].add(value, attrs)
        else:
            logger.warning(f"Counter {name} not found")
    elif metric_type == "histogram":
        if name in _histograms:
            _histograms[name].record(value, attrs)
        else:
            logger.warning(f"Histogram {name} not found")


def increment_counter(name: str, attributes: Optional[dict[str, Any]] = None) -> None:
    """Increment a counter by 1."""
    record_metric(name, 1, "counter", attributes)


def record_duration(
    name: str, duration_seconds: float, attributes: Optional[dict[str, Any]] = None
) -> None:
    """Record a duration histogram."""
    record_metric(name, duration_seconds, "histogram", attributes)
