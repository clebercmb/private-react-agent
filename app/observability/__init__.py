"""Observability module with tracing and metrics."""

from .tracing import setup_tracing, get_tracer, create_span
from .metrics import setup_metrics, record_metric

__all__ = [
    "setup_tracing",
    "get_tracer",
    "create_span",
    "setup_metrics",
    "record_metric",
]
