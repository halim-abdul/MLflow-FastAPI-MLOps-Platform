# Operations runbook

## Startup
1. Start the tracking service and wait until healthy.
2. Train a model, register its run, and promote the desired version.
3. Start the serving profile and inspect /ready.
4. Send a sample prediction, then inspect /metrics or Prometheus.

## Troubleshooting
- **API exits at startup:** verify the champion alias exists and the tracking service is reachable. The API intentionally fails fast instead of serving random predictions.
- **Artifact upload fails:** check MinIO bucket initialization and tracking-service credentials.
- **422 validation error:** supply all four positive numeric measurements in an instances list; batch size must be 1–128.
- **Stale model:** alias updates do not reload an existing process. Restart the API.
- **Metrics:** inspect the request rate with rate(mlops_http_requests_total[5m]) and latency with histogram_quantile(0.95, sum by (le) (rate(mlops_http_request_duration_seconds_bucket[5m]))).

Back up SQLite metadata and MinIO artifacts together; test restoration before relying on backups. Do not expose demo services directly to the internet.
