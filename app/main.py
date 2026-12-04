"""FastAPI surface for the asynchronous bounded-staleness SGD trainer."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError, field_validator

from .discovery import DiscoveryClient, NullDiscovery
from .engine import PrepHolder, ServiceUnavailableError, TrainingEngine


def _body_validation_errors(exc: ValidationError) -> list[dict[str, Any]]:
    """Build FastAPI-style 422 error dicts with the standard ``("body",)`` loc.

    Mirrors FastAPI's own body-model error construction so the public
    ``{"detail": [...]}`` response shape is unchanged.
    """

    return [
        {**err, "loc": ("body",) + err.get("loc", ())}
        for err in exc.errors(include_url=False)
    ]


# --------------------------------------------------------------------- schemas


class Sample(BaseModel):
    x: float = Field(description="Measured value (probe reading)")
    y: float = Field(description="Reference value (ground truth)")


class BatchSubmit(BaseModel):
    batch_id: str = Field(
        min_length=1,
        max_length=128,
        description="Client-supplied lot/batch identifier; re-posting it is an idempotent retry",
    )
    samples: list[Sample] = Field(min_length=1)
    station_id: int | None = Field(
        default=None, description="Pin the batch to a station; omit to auto-balance"
    )

    @field_validator("batch_id")
    @classmethod
    def _strip_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("batch_id must not be blank")
        return value

    @field_validator("samples")
    @classmethod
    def _finite_samples(cls, values: list[Sample]) -> list[Sample]:
        for sample in values:
            if not (np.isfinite(sample.x) and np.isfinite(sample.y)):
                raise ValueError("sample values must be finite")
        return values


class StationPatch(BaseModel):
    learning_rate: float | None = Field(default=None, gt=0.0, le=10.0)
    latency_ms: float | None = Field(default=None, ge=0.0, le=3600_000.0)
    max_staleness: int | None = Field(default=None, ge=0, le=1_000_000)
    max_recomputes: int | None = Field(default=None, ge=0, le=1_000_000)


class ModelOut(BaseModel):
    weights: dict[str, float]
    version: int
    updates: int
    total_recomputes: int
    last_update_at: Any = None
    last_batch_id: str | None = None


class BatchOut(BaseModel):
    batch_id: str
    station_id: int
    status: str
    sample_count: int
    attempts: int
    recomputes: int
    committed_version: int | None
    staleness_at_commit: int | None
    forced_commit: bool
    loss: float | None
    gradient_norm: float | None
    error: str | None
    submitted_at: Any = None
    started_at: Any = None
    finished_at: Any = None


class StationOut(BaseModel):
    station_id: int
    learning_rate: float
    latency_ms: float
    max_staleness: int
    max_recomputes: int
    busy: bool
    current_batch_id: str | None
    queue_depth: int
    batches_processed: int
    batches_committed: int
    recomputes: int


class SubmitResult(BaseModel):
    duplicate: bool = Field(
        description="True when batch_id already existed; no second enqueue/update happened"
    )
    batch: BatchOut


# --------------------------------------------------------------------- app


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got {raw!r}") from exc
    if value < 1:
        raise RuntimeError(f"{name} must be >= 1, got {value}")
    return value


def build_default_engine() -> TrainingEngine:
    """Construct the production engine from environment configuration.

    ``PREP_CONCURRENCY`` bounds how many POST /batches requests may run the
    preparation phase (request decode, schema validation, array conversion and
    enqueue) at once.  ``DISCOVERY_ADDR`` as ``host:port`` selects the real
    service-discovery TCP client; when unset the engine stays in always-accept
    standalone mode.
    """

    prep_concurrency = _env_int("PREP_CONCURRENCY", 4)
    addr = os.environ.get("DISCOVERY_ADDR", "").strip()
    if not addr:
        discovery: Any = NullDiscovery()
    else:
        host, _, port_s = addr.rpartition(":")
        if not host or not port_s:
            raise RuntimeError(
                f"DISCOVERY_ADDR must be host:port, got {addr!r}"
            )
        discovery = DiscoveryClient(
            host=host,
            port=int(port_s),
            heartbeat_ms=float(os.environ.get("DISCOVERY_HEARTBEAT_MS", 1000.0)),
            reconnect_ms=float(os.environ.get("DISCOVERY_RECONNECT_MS", 500.0)),
        )
    return TrainingEngine(
        prep_concurrency=prep_concurrency, discovery=discovery
    )


def create_app(engine: TrainingEngine | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine or build_default_engine()
        await app.state.engine.start()
        try:
            yield
        finally:
            await app.state.engine.stop()

    app = FastAPI(
        title="Probe Calibration Async SGD API",
        version="1.0.0",
        description=(
            "Asynchronous bounded-staleness SGD over two local training stations "
            "with simulated per-station compute latency. Batches carry a lot id, "
            "are idempotent on retry, and expose weights, version, progress and "
            "recompute counts. POST /batches preparation runs under a bounded, "
            "configurable concurrency limit (PREP_CONCURRENCY); while the service "
            "discovery connection is down new submissions are rejected with 503."
        ),
        lifespan=lifespan,
    )

    @app.exception_handler(ServiceUnavailableError)
    async def _service_unavailable(
        request: Request, exc: ServiceUnavailableError
    ) -> JSONResponse:
        # Standard FastAPI error envelope, only the status code differs.
        return JSONResponse(
            status_code=503,
            content={"detail": str(exc)},
        )

    def eng() -> TrainingEngine:
        return app.state.engine

    def station_or_404(station_id: int) -> None:
        if station_id not in eng().stations:
            raise HTTPException(
                status_code=404, detail=f"unknown station {station_id}"
            )

    async def prep_gate(request: Request) -> PrepHolder:
        """Bound the whole preparation phase of POST /batches.

        FastAPI decodes the raw request body before ordinary dependencies run,
        so the endpoint deliberately takes the raw :class:`Request` and parses
        it itself inside this gate: JSON decoding, schema validation (the 422
        path), ``np.array`` conversion and enqueue all count against the
        configurable prep slot budget (``PREP_CONCURRENCY``).  When every slot
        is occupied the request waits here until one frees; GET endpoints and
        the station training loops never pass through this gate, so /model,
        batch queries and in-flight training keep working.
        """

        holder = PrepHolder()
        async with eng().prep_slot(holder):
            yield holder

    @app.post("/batches", response_model=SubmitResult, status_code=202)
    async def submit_batch(
        request: Request,
        holder: PrepHolder = Depends(prep_gate),
    ) -> SubmitResult:
        """Accept a lot of samples; idempotent on ``batch_id``.

        Preparation (decode, validation, array conversion, enqueue) runs under
        the bounded prep gate.  While the service-discovery connection is down
        a not-yet-enqueued batch is rejected with 503; existing JSON formats and
        the 422/404 error responses are unchanged.
        """

        # Decode inside the gate; mirror FastAPI's own 422 shapes exactly.
        body_bytes = await request.body()
        if not body_bytes:
            # Same as FastAPI: an absent request body is a missing body field,
            # not a pydantic "model_type" error from validating None.
            raise RequestValidationError(
                [
                    {
                        "type": "missing",
                        "loc": ("body",),
                        "msg": "Field required",
                        "input": None,
                    }
                ],
                body=body_bytes,
            )
        try:
            raw = json.loads(body_bytes)
        except json.JSONDecodeError as exc:
            raise RequestValidationError(
                [
                    {
                        "type": "json_invalid",
                        "loc": ("body", exc.pos),
                        "msg": "JSON decode error",
                        "input": {},
                        "ctx": {"error": exc.msg},
                    }
                ],
                body=body_bytes.decode("latin-1", "replace"),
            )

        # Validate inside the gate; reuse FastAPI's RequestValidationError so
        # the standard {"detail": [...]} 422 response shape is preserved,
        # including the ("body", ...) loc prefix FastAPI normally adds.
        try:
            payload = BatchSubmit.model_validate(raw)
        except ValidationError as exc:
            raise RequestValidationError(
                _body_validation_errors(exc), body=raw
            )

        if payload.station_id is not None:
            station_or_404(payload.station_id)
        samples = np.array(
            [[s.x, s.y] for s in payload.samples], dtype=np.float64
        )
        record, duplicate = await eng().submit_batch(
            payload.batch_id, samples, payload.station_id, holder
        )
        return SubmitResult(
            duplicate=duplicate, batch=BatchOut(**eng().batch_view(record))
        )

    @app.get("/batches/{batch_id}", response_model=BatchOut)
    async def get_batch(batch_id: str) -> BatchOut:
        record = eng().get_batch(batch_id)
        if record is None:
            raise HTTPException(status_code=404, detail="unknown batch")
        return BatchOut(**eng().batch_view(record))

    @app.get("/batches", response_model=list[BatchOut])
    async def list_batches(limit: int = Query(default=50, ge=1, le=500)) -> list[BatchOut]:
        return [BatchOut(**eng().batch_view(r)) for r in eng().recent_batches(limit)]

    @app.get("/model", response_model=ModelOut)
    async def get_model() -> ModelOut:
        return ModelOut(**eng().model_view())

    @app.get("/stations", response_model=list[StationOut])
    async def list_stations() -> list[StationOut]:
        return [
            StationOut(**eng().station_view(sid))
            for sid in sorted(eng().stations)
        ]

    @app.get("/stations/{station_id}", response_model=StationOut)
    async def get_station(station_id: int) -> StationOut:
        station_or_404(station_id)
        return StationOut(**eng().station_view(station_id))

    @app.patch("/stations/{station_id}", response_model=StationOut)
    async def patch_station(station_id: int, patch: StationPatch) -> StationOut:
        """Tune learning rate, simulated latency and staleness/recompute limits.

        Changes apply to the next attempt a station starts; an in-flight
        computation finishes with the parameters it snapshotted.
        """

        station_or_404(station_id)
        eng().update_station(station_id, patch.model_dump(exclude_unset=True))
        return StationOut(**eng().station_view(station_id))

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
