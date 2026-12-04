"""Tests for the bounded preparation gate and service-discovery admission.

Covers:

* prep slots cap concurrent POST preparation; new requests wait for a free slot;
* GET endpoints and station training keep working while all slots are taken;
* discovery disconnect rejects not-yet-enqueued requests (503), interrupts
  waiters, and defers slot release until the admitted batch's real work ends;
* already-enqueued batches keep training through a disconnect;
* duplicate batch ids enqueue at most once and retries return original progress;
* the real TCP DiscoveryClient tracks registry restarts (connect/reconnect).
"""

from __future__ import annotations

import asyncio
import contextlib
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from app.discovery import (
    DEFAULT_HEARTBEAT_MS,
    DEFAULT_RECONNECT_MS,
    DiscoveryClient,
    FakeDiscovery,
)
from app.engine import (
    PrepHolder,
    ServiceUnavailableError,
    StationConfig,
    TrainingEngine,
)
from app.main import create_app


def make_body(batch_id: str, station: int = 1) -> dict:
    return {
        "batch_id": batch_id,
        "samples": [
            {"x": 0.1, "y": 1.2},
            {"x": 0.2, "y": 1.4},
            {"x": 0.3, "y": 1.6},
        ],
        "station_id": station,
    }


class LifespanManager:
    """Minimal ASGI lifespan driver so async tests share one event loop."""

    def __init__(self, app) -> None:
        self.app = app
        self._startup = asyncio.Event()
        self._receive_queue: asyncio.Queue[dict] = asyncio.Queue()
        self._exc: BaseException | None = None

    async def __aenter__(self) -> "LifespanManager":
        self._task = asyncio.create_task(self._run())
        await self._startup.wait()
        if self._exc is not None:
            raise self._exc
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self._receive_queue.put({"type": "lifespan.shutdown"})
        await self._task

    async def _run(self) -> None:
        async def receive() -> dict:
            return await self._receive_queue.get()

        async def send(message: dict) -> None:
            if message["type"] == "lifespan.startup.complete":
                self._startup.set()
            elif message["type"] == "lifespan.startup.failed":
                self._exc = RuntimeError(message.get("message"))
                self._startup.set()

        await self._receive_queue.put({"type": "lifespan.startup"})
        try:
            await self.app({"type": "lifespan"}, receive, send)
        except BaseException as exc:  # pragma: no cover - surfaced via aenter
            self._exc = exc
            self._startup.set()


async def wait_status(
    engine: TrainingEngine, batch_id: str, timeout: float = 10.0
) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        record = engine.get_batch(batch_id)
        if record is not None and record.status in ("committed", "failed"):
            return record.status
        await asyncio.sleep(0.005)
    raise AssertionError(f"batch {batch_id} did not finish")


def slow_engine(
    *, prep_concurrency: int = 2, discovery: FakeDiscovery | None = None
) -> TrainingEngine:
    discovery = discovery or FakeDiscovery()
    return TrainingEngine(
        {
            1: StationConfig(latency_ms=300, max_staleness=5, max_recomputes=2),
            2: StationConfig(latency_ms=300, max_staleness=5, max_recomputes=2),
        },
        prep_concurrency=prep_concurrency,
        discovery=discovery,
    )


@contextlib.asynccontextmanager
async def async_app(prep_concurrency: int = 2, connected: bool = True):
    """Yield (httpx client, engine, discovery) on a single event loop."""

    discovery = FakeDiscovery(connected=connected)
    engine = slow_engine(
        prep_concurrency=prep_concurrency, discovery=discovery
    )
    app = create_app(engine)
    async with LifespanManager(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as http:
            yield http, engine, discovery


# ------------------------------------------------------------- engine-level


@pytest.mark.anyio
async def test_prep_slots_cap_concurrent_preparation_and_waiters_block():
    engine = slow_engine(prep_concurrency=2)
    await engine.start()
    try:
        holders = [PrepHolder() for _ in range(2)]
        cm1 = engine.prep_slot(holders[0])
        cm2 = engine.prep_slot(holders[1])
        await cm1.__aenter__()
        await cm2.__aenter__()
        assert engine.prep_in_use == 2
        assert engine.prep_available == 0

        async def grab() -> None:
            async with engine.prep_slot(PrepHolder()):
                pass

        waiter = asyncio.create_task(grab())
        await asyncio.sleep(0.05)
        assert not waiter.done()  # capacity exhausted: waits for a free slot

        await cm1.__aexit__(None, None, None)
        await asyncio.wait_for(waiter, timeout=2.0)
        assert engine.prep_in_use == 1
        await cm2.__aexit__(None, None, None)
        assert engine.prep_in_use == 0
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_disconnected_discovery_rejects_new_requests_before_slot_acquire():
    discovery = FakeDiscovery(connected=True)
    engine = slow_engine(prep_concurrency=2, discovery=discovery)
    await engine.start()
    try:
        discovery.set_connected(False)
        with pytest.raises(ServiceUnavailableError):
            async with engine.prep_slot(PrepHolder()):
                pass
        # No slot was taken by the rejected request.
        assert engine.prep_in_use == 0
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_disconnect_while_waiting_aborts_waiter_without_taking_slot():
    discovery = FakeDiscovery(connected=True)
    engine = slow_engine(prep_concurrency=1, discovery=discovery)
    await engine.start()
    try:
        holder = PrepHolder()
        cm = engine.prep_slot(holder)
        await cm.__aenter__()
        assert engine.prep_in_use == 1

        waiter = asyncio.create_task(
            engine.prep_slot(PrepHolder()).__aenter__()
        )
        await asyncio.sleep(0.05)
        assert not waiter.done()

        discovery.set_connected(False)
        with pytest.raises(ServiceUnavailableError):
            await waiter
        # The aborted waiter must not have consumed the single slot.
        assert engine.prep_in_use == 1
        await cm.__aexit__(None, None, None)
        assert engine.prep_in_use == 0
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_enqueued_batch_trains_and_deferred_slot_returns_after_work():
    discovery = FakeDiscovery(connected=True)
    engine = slow_engine(prep_concurrency=1, discovery=discovery)
    await engine.start()
    try:
        import numpy as np

        rng = np.random.default_rng(0)
        samples = np.stack(
            [rng.uniform(-1, 1, 20), 1.0 + 2.0 * rng.uniform(-1, 1, 20)],
            axis=1,
        )

        holder = PrepHolder()
        cm = engine.prep_slot(holder)
        await cm.__aenter__()
        record, duplicate = await engine.submit_batch(
            "deferred-1", samples, station_id=1, holder=holder
        )
        assert duplicate is False
        assert holder.enqueued is True

        # Discovery drops while the request still holds its prep slot.
        discovery.set_connected(False)

        # A new, not-yet-enqueued request is refused immediately.
        with pytest.raises(ServiceUnavailableError):
            async with engine.prep_slot(PrepHolder()):
                pass

        # Exit the request scope while disconnected: release is deferred until
        # the batch's actual training work finishes.
        exit_task = asyncio.create_task(cm.__aexit__(None, None, None))
        await asyncio.sleep(0.05)
        assert not exit_task.done()
        assert engine.prep_in_use == 1  # slot not returned yet

        status = await wait_status(engine, "deferred-1")
        assert status == "committed"  # enqueued batch trains regardless

        await asyncio.wait_for(exit_task, timeout=5.0)
        assert engine.prep_in_use == 0  # slot returns only after work ends
        assert engine.model_view()["version"] == 1
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_normal_release_is_immediate_when_still_connected():
    discovery = FakeDiscovery(connected=True)
    engine = slow_engine(prep_concurrency=1, discovery=discovery)
    await engine.start()
    try:
        holder = PrepHolder()
        cm = engine.prep_slot(holder)
        await cm.__aenter__()
        await cm.__aexit__(None, None, None)
        assert engine.prep_in_use == 0
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_duplicate_id_enqueues_once_even_through_disconnect():
    discovery = FakeDiscovery(connected=True)
    engine = slow_engine(prep_concurrency=2, discovery=discovery)
    await engine.start()
    try:
        import numpy as np

        samples = np.array([[0.5, 2.0], [1.5, 4.0]], dtype=np.float64)
        first, dup1 = await engine.submit_batch("lot-99", samples, station_id=1)
        assert dup1 is False

        discovery.set_connected(False)
        # Legal retry while disconnected: still answered (read-only), returns
        # the original record's progress, and never enqueues a second job.
        second, dup2 = await engine.submit_batch(
            "lot-99", samples * 10, station_id=1
        )
        assert dup2 is True
        assert second is first

        await wait_status(engine, "lot-99")
        assert engine.model_view()["version"] == 1  # exactly one update
    finally:
        await engine.stop()


# ----------------------------------------------------------------- API level


@pytest.fixture()
def api_env():
    discovery = FakeDiscovery(connected=True)
    engine = slow_engine(prep_concurrency=2, discovery=discovery)
    app = create_app(engine)
    with TestClient(app) as client:
        yield client, engine, discovery


def test_validation_shapes_unchanged_inside_gate(api_env):
    client, _, _ = api_env

    malformed = client.post(
        "/batches", content=b"{not json", headers={"content-type": "application/json"}
    )
    assert malformed.status_code == 422
    body = malformed.json()
    assert set(body.keys()) == {"detail"}
    assert body["detail"][0]["type"] == "json_invalid"

    blank_id = client.post(
        "/batches", json={"batch_id": "  ", "samples": [{"x": 1, "y": 1}]}
    )
    assert blank_id.status_code == 422
    detail = blank_id.json()["detail"]
    assert isinstance(detail, list)
    assert detail[0]["loc"][0] == "body"

    empty_samples = client.post(
        "/batches", json={"batch_id": "x", "samples": []}
    )
    assert empty_samples.status_code == 422

    missing_station = client.post(
        "/batches", json=make_body("x", station=99)
    )
    assert missing_station.status_code == 404
    assert missing_station.json() == {"detail": "unknown station 99"}


@pytest.mark.anyio
async def test_api_slots_full_blocks_post_but_gets_and_training_continue():
    async with async_app(prep_concurrency=2) as (http, engine, _discovery):
        # Occupy both prep slots at engine level (simulates two in-flight POSTs
        # whose preparation phase has not finished).
        cms = [engine.prep_slot(PrepHolder()), engine.prep_slot(PrepHolder())]
        await cms[0].__aenter__()
        await cms[1].__aenter__()
        try:
            assert engine.prep_available == 0

            blocked = asyncio.create_task(
                http.post("/batches", json=make_body("BLOCKED", station=1))
            )
            await asyncio.sleep(0.1)
            assert not blocked.done()

            # Reads never pass through the gate: model and batch queries work.
            model = await http.get("/model")
            assert model.status_code == 200
            assert model.json()["version"] == 0
            health = await http.get("/healthz")
            assert health.status_code == 200
        finally:
            await cms[0].__aexit__(None, None, None)
            await cms[1].__aexit__(None, None, None)

        resp = await asyncio.wait_for(blocked, timeout=5.0)
        assert resp.status_code == 202
        assert resp.json()["duplicate"] is False

        # The batch that waited then entered training normally.
        deadline = time.monotonic() + 10
        view = {}
        while time.monotonic() < deadline:
            view = (await http.get("/batches/BLOCKED")).json()
            if view["status"] in ("committed", "failed"):
                break
            await asyncio.sleep(0.02)
        assert view["status"] == "committed"


@pytest.mark.anyio
async def test_api_in_flight_batch_trains_while_disconnected():
    async with async_app(prep_concurrency=2) as (http, engine, discovery):
        resp = await http.post("/batches", json=make_body("LIVE-1", station=1))
        assert resp.status_code == 202

        discovery.set_connected(False)
        # New submissions rejected with the standard error envelope.
        refused = await http.post(
            "/batches", json=make_body("REFUSED", station=1)
        )
        assert refused.status_code == 503
        assert set(refused.json().keys()) == {"detail"}

        # Reads remain available...
        assert (await http.get("/model")).status_code == 200
        assert (await http.get("/batches/LIVE-1")).status_code == 200

        # ...and the already-enqueued batch commits anyway.
        deadline = time.monotonic() + 10
        status = None
        while time.monotonic() < deadline:
            status = (await http.get("/batches/LIVE-1")).json()["status"]
            if status in ("committed", "failed"):
                break
            await asyncio.sleep(0.02)
        assert status == "committed"


@pytest.mark.anyio
async def test_api_disconnect_defers_slot_release_until_work_finishes():
    async with async_app(prep_concurrency=1) as (http, engine, discovery):
        # Take the only prep slot directly, enqueue a batch through the engine
        # while holding it, then drop discovery before the request "returns".
        holder = PrepHolder()
        cm = engine.prep_slot(holder)
        await cm.__aenter__()
        import numpy as np

        rng = np.random.default_rng(1)
        xs = rng.uniform(-1, 1, 20)
        samples = np.stack([xs, 1.0 + 2.0 * xs], axis=1)
        await engine.submit_batch("DEFER-API", samples, station_id=1, holder=holder)
        assert holder.enqueued is True

        discovery.set_connected(False)
        # A fresh POST is refused while disconnected (no slot consumed).
        refused = await http.post(
            "/batches", json=make_body("NOPE", station=1)
        )
        assert refused.status_code == 503

        # Releasing the request scope now blocks until real training ends.
        exit_task = asyncio.create_task(cm.__aexit__(None, None, None))
        await asyncio.sleep(0.05)
        assert not exit_task.done()
        assert engine.prep_in_use == 1

        status = await wait_status(engine, "DEFER-API")
        assert status == "committed"
        await asyncio.wait_for(exit_task, timeout=5.0)
        assert engine.prep_in_use == 0

        # After reconnect the slot accepts new work again.
        discovery.set_connected(True)
        ok = await http.post("/batches", json=make_body("AFTER", station=1))
        assert ok.status_code == 202
        assert await wait_status(engine, "AFTER") == "committed"
        assert engine.model_view()["version"] == 2


def test_api_duplicate_retry_returns_original_progress(api_env):
    client, engine, _ = api_env
    body = make_body("LOT-DUP", station=1)
    first = client.post("/batches", json=body)
    assert first.status_code == 202
    assert first.json()["duplicate"] is False

    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        view = client.get("/batches/LOT-DUP").json()
        if view["status"] in ("committed", "failed"):
            break
        time.sleep(0.02)
    assert view["status"] == "committed"
    version_before = client.get("/model").json()["version"]

    retry = client.post("/batches", json=body)
    assert retry.status_code == 202
    payload = retry.json()
    assert payload["duplicate"] is True
    assert payload["batch"]["batch_id"] == "LOT-DUP"
    assert payload["batch"]["attempts"] == view["attempts"]
    assert client.get("/model").json()["version"] == version_before


@pytest.mark.anyio
async def test_discovery_client_tracks_registry_restart():
    """Real TCP registry in a subprocess: kill -> disconnect -> restart -> up.

    A separate process is required because closing an asyncio server *inside
    the same event loop* injects CancelledError into an in-process client's
    read rather than the EOF/RST a real registry crash produces over the wire.
    """

    import os
    import sys

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    port = 47321
    env = {
        **os.environ,
        "PYTHONPATH": project_root,
        "DISCOVERY_HOST": "127.0.0.1",
        "DISCOVERY_PORT": str(port),
        "PYTHONUNBUFFERED": "1",
    }

    async def launch_registry() -> asyncio.subprocess.Process:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "app.discovery",
            cwd=project_root,
            env=env,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        # Give the listener a moment to bind before the client dials in.
        await asyncio.sleep(0.4)
        return proc

    proc = await launch_registry()
    client = DiscoveryClient(
        "127.0.0.1", port, heartbeat_ms=100, reconnect_ms=200
    )
    try:
        await client.start()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not client.connected:
            await asyncio.sleep(0.02)
        assert client.connected is True

        # Kill the registry process outright -> real TCP teardown (RST/EOF).
        proc.kill()
        await proc.wait()
        await asyncio.wait_for(client.disconnected.wait(), timeout=5.0)
        assert client.connected is False

        # Restart on the same port: the supervisor reconnects automatically.
        proc2 = await launch_registry()
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and not client.connected:
            await asyncio.sleep(0.02)
        assert client.connected is True
        proc2.kill()
        await proc2.wait()
    finally:
        await client.stop()
        assert client.connected is False


def test_default_heartbeat_constants_are_positive():
    assert DEFAULT_HEARTBEAT_MS > 0
    assert DEFAULT_RECONNECT_MS > 0
