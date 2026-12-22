"""Bounded-cardinality Prometheus metrics for the inference service."""
import time

from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest


def instrument(app: FastAPI) -> None:
    registry = CollectorRegistry()
    requests = Counter("mlops_http_requests", "HTTP requests",
                       ["method", "route", "status"], registry=registry)
    latency = Histogram("mlops_http_request_duration_seconds", "HTTP latency",
                        ["method", "route"], registry=registry)

    @app.middleware("http")
    async def collect(request: Request, call_next):
        if request.url.path == "/metrics":
            return await call_next(request)
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = getattr(request.scope.get("route"), "path", "unmatched")
            requests.labels(request.method, route, str(status)).inc()
            latency.labels(request.method, route).observe(time.perf_counter() - start)

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)
