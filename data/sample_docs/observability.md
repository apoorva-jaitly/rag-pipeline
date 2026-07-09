# Observability

## Metrics

Service metrics are scraped by Prometheus every 15 seconds and visualized
in Grafana. Every service must expose request rate, error rate, and latency
histograms. Dashboards are provisioned from code and live in the
observability repository.

## Logs

Structured JSON logs are shipped to Elasticsearch through the logging agent.
Logs are retained for 30 days in the hot tier and 90 days in cold storage.
Use the trace identifier field to correlate logs across services for a
single request.

## Alerting

Alerts are defined as code and routed through the on-call tool. Page-level
alerts require a runbook link. The golden rule: every alert must be
actionable. If an alert fires and the response is to ignore it, delete the
alert or fix the threshold.
