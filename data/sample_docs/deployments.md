# Deployment Runbook

## Standard Deployments

All services deploy through the CI pipeline. A deployment is triggered by
merging to the main branch. The pipeline runs unit tests, builds a container
image, pushes it to the registry, and performs a rolling update across the
Kubernetes cluster with a maximum surge of 25 percent.

## Rollbacks

Rollbacks are triggered automatically when the error rate for a service
exceeds two percent over a five minute window after a deployment. A manual
rollback can be performed with the deploy tool using the rollback command
and the previous release tag.

## Canary Releases

High-risk changes should use the canary track. Canary deployments route
five percent of traffic to the new version for 30 minutes before promoting.
Latency and error budgets are compared against the stable version, and the
canary is aborted automatically if the p95 latency regresses by more than
20 percent.
