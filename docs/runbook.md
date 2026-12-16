# Runbook: batch inference job

> **Skeleton.** Filled in during Milestone 4, once the Azure Container Apps job exists. Architecture: [pipeline.md, section 6](pipeline.md#6-production-architecture-milestone-4).

## What the job does

Once a day: reads the latest sales and stockout data, recovers latent demand, builds features, runs the ONNX model, computes order quantities, runs drift checks, and writes forecasts, orders and a drift report.

## Where things are

| Item | Location |
|---|---|
| Container image | Azure Container Registry: name and tag |
| Model file | Blob Storage path |
| Inputs | Blob Storage path |
| Outputs | Blob Storage path |
| Schedule | cron expression and time zone |
| Logs | Azure portal location |

## Run it by hand

- Locally in Docker:
- On Azure (start the job once):

## Check a run

- Expected outputs and row counts.
- How to read the drift report and what the thresholds mean.

## When something goes wrong

| Symptom | Likely cause | What to do |
|---|---|---|
| Job fails on start | | |
| Inputs missing | | |
| Drift threshold exceeded | | |
| Outputs look wrong | | |

## Roll back

- Point the job at the previous image tag or model version.

## Costs and shutdown

- What the job costs per run and per month.
- How to pause the schedule and delete resources.
