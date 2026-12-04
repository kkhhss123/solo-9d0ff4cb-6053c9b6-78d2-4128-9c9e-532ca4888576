# Probe Calibration Async SGD API

A FastAPI + NumPy service for asynchronous, bounded-staleness gradient descent
over two local simulated training workstations. It ingests measured/reference
sample pairs keyed by lot id, trains a linear regression online, and exposes
model weights, version, per-batch progress and recompute counters.

## Run

```bash
docker compose up --build
```

Then open <http://localhost:8000/docs> and try the endpoints:

| Method | Path | Purpose |
|---|---|---|
| GET | `/model` | Current weights `{intercept, slope}`, version, update/recompute totals |
| GET | `/stations` | Both stations: LR, simulated latency, allowed lag, busy, queue depth, counters |
| PATCH | `/stations/{id}` | Set `learning_rate`, `latency_ms`, `max_staleness`, `max_recomputes` |
| POST | `/batches` | Submit `{batch_id, samples:[{x,y}], station_id?}`; idempotent on `batch_id`; bounded preparation, 503 while discovery is down |
| GET | `/batches/{id}` | Status, attempts, recomputes, committed version, staleness, loss |
| GET | `/batches?limit=` | Recent batches |
| GET | `/healthz` | Liveness (used by the Compose healthcheck) |

Example from `/docs` or curl:

```bash
curl -X POST localhost:8000/batches -H 'content-type: application/json' -d '{
  "batch_id": "LOT-1",
  "samples": [{"x": 0.1, "y": 1.2}, {"x": 0.2, "y": 1.4}],
  "station_id": 1
}'
```

## Bounded preparation and service discovery

`POST /batches` does four things per request: decode the JSON body, validate the
schema, convert the samples to a NumPy array, and enqueue the batch. All four
run inside a **preparation gate** backed by an `asyncio.Semaphore`, so only a
configurable number of submissions prepare at the same time.

* `PREP_CONCURRENCY` (default `4`, Compose sets `2`) is the maximum number of
  in-flight preparations. When every slot is taken, new requests wait for a free
  one before they start decoding — they queue rather than fail. Reads (`/model`,
  `/batches`, `/stations`, `/healthz`) and the station training loops do not
  pass through the gate, so they keep answering and already-enqueued batches
  keep training while the limit is saturated.
* A small **service-discovery registry** runs as a second Compose service
  (`python -m app.discovery`). The API keeps one TCP connection to it
  (`DISCOVERY_ADDR=host:port`) with periodic heartbeats. While the connection is
  healthy submissions are admitted; if it drops:
  * a request that has **not yet been enqueued** is rejected with
    `503 {"detail": ...}` (the standard FastAPI error envelope);
  * requests already waiting on a slot are woken and rejected the same way
    instead of taking a slot while disconnected;
  * a request whose batch was already enqueued keeps its slot, but the slot is
    returned only **after that batch's actual training finishes** (not at
    response time), so preparation capacity is not reused for work that has not
    drained;
  * batches already in a station queue train to completion regardless.

  On reconnect (`DISCOVERY_RECONNECT_MS`, default 500 ms) admissions resume.
  With `DISCOVERY_ADDR` unset the API uses an always-connected in-process
  backend and behaves as a standalone single service.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `PREP_CONCURRENCY` | `4` | Max simultaneous POST /batches preparations (>= 1) |
| `DISCOVERY_ADDR` | _(unset)_ | `host:port` of the discovery registry; unset = standalone always-accept mode |
| `DISCOVERY_HEARTBEAT_MS` | `1000` | Heartbeat interval over the discovery socket |
| `DISCOVERY_RECONNECT_MS` | `500` | Delay between reconnect attempts after a drop |

## Semantics

* **Model**: `y_hat = intercept + slope * x`; MSE loss; gradient computed with
  NumPy as `2/n * Xᵀ(Xw - y)` on the batch's actual samples.
* **Stations**: two independent async workers, each with its own queue, learning
  rate, simulated compute delay (`asyncio.sleep`, not blocking) and
  `max_staleness`. They update independently — no lockstep round barrier; only a
  short commit critical section serialises version bumps.
* **Staleness rule**: a station snapshots version + weights when it starts an
  attempt. After the simulated delay it commits only if
  `current_version - snapshot_version <= max_staleness`; the stale gradient is
  applied to the *current* weights. Otherwise the gradient is discarded and the
  batch is recomputed from a fresh snapshot.
* **Bounded recompute / eventual completion**: after `max_recomputes` discarded
  attempts the station takes an exclusive fence (freezing the version across
  snapshot + delay + commit), computes once more and commits it
  unconditionally (`forced_commit: true`, `staleness_at_commit: 0`). An old slow
  batch therefore always finishes under a continuous fast-batch backlog.
* **Idempotency**: `POST /batches` with an existing `batch_id` returns the
  original record and `duplicate: true`; it is never enqueued twice and the
  model is updated at most once per lot. A legal retry is answered even while
  discovery is disconnected, since it is a read against the existing registry.
* **Tuning**: `PATCH /stations/{id}` applies to the next attempt; in-flight
  attempts finish with the parameters they snapshotted.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Covers gradient correctness (analytic + finite differences), independent
two-station updates, stale-discard/recompute, bounded completion under backlog,
duplicate-id idempotency, learning-rate effect, convergence, and API validation.
`tests/test_prep_gate.py` adds coverage for the preparation slot limit (waiting
when full, reads unaffected), discovery disconnect (503 rejection, waiter
interruption, slot return deferred until training ends, in-flight batches still
training), duplicate-id retries, the unchanged 422/404 error shapes, and a real
subprocess-driven registry kill/restart for the TCP discovery client.

## Notes / limits

* State is in-process in one asyncio loop: run a **single** uvicorn worker
  (the Dockerfile does). Multiple replicas would each hold separate models.
* Batch registry is unbounded in memory (no eviction); fine for demo-scale use.
