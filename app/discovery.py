"""Service-discovery client plus the tiny in-stack registry it talks to.

The calibration service registers itself with a (simulated) service-discovery
agent over one plain TCP connection.  While that socket is alive the discovery
layer reports *connected*; if the registry restarts or the agent drops the
connection the client flips to *disconnected* and keeps retrying until it can
re-establish the session.

Discovery state gates admission of new ``POST /batches`` preparation work in
:class:`~app.engine.TrainingEngine`.  Two backends are provided:

* :class:`DiscoveryClient` - the real TCP client, used when ``DISCOVERY_ADDR``
  is configured (the Docker Compose stack runs :func:`run_registry` beside the
  API and wires the two services together);
* :class:`NullDiscovery` - an always-connected in-process stand-in used when no
  registry is configured, so the API stays usable standalone;
* :class:`FakeDiscovery` - an in-memory on/off switch used by the test suite.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from typing import Protocol

logger = logging.getLogger(__name__)

DEFAULT_HEARTBEAT_MS = 1000.0
DEFAULT_RECONNECT_MS = 500.0
REGISTRY_PORT_DEFAULT = 9000


class Discovery(Protocol):
    """Minimal surface the engine depends on."""

    @property
    def connected(self) -> bool: ...

    @property
    def disconnected(self) -> asyncio.Event:
        """An event that is set exactly while the backend is disconnected."""

    async def start(self) -> None: ...

    async def stop(self) -> None: ...


class NullDiscovery:
    """Always-connected backend for standalone runs without a registry."""

    def __init__(self) -> None:
        # Created lazily inside a running loop where possible; Event() binds to
        # the running loop on first await in modern asyncio anyway.
        self._disconnected = asyncio.Event()  # never set

    @property
    def connected(self) -> bool:
        return True

    @property
    def disconnected(self) -> asyncio.Event:
        return self._disconnected

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None


class FakeDiscovery:
    """In-memory discovery switch used by tests and manual demos."""

    def __init__(self, connected: bool = True) -> None:
        self._connected = connected
        self._disconnected = asyncio.Event()
        if not connected:
            self._disconnected.set()

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def disconnected(self) -> asyncio.Event:
        return self._disconnected

    def set_connected(self, value: bool) -> None:
        value = bool(value)
        if value == self._connected:
            return
        self._connected = value
        if value:
            self._disconnected.clear()
        else:
            self._disconnected.set()
        logger.info("fake discovery connected=%s", value)

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None


class DiscoveryClient:
    """TCP discovery client with heartbeats, liveness reads and auto-reconnect.

    A *session* is one outbound connection (:meth:`_session`).  Inside it the
    client awaits a continuous read pump (EOF/reset means the registry went
    away) while a background heartbeat writer keeps the socket warm and fails
    its drain once the socket is dead.  The supervisor (:meth:`_run`) catches a
    dropped session, flips the client to disconnected and reconnects after
    ``reconnect_ms``.  The read pump is awaited directly rather than via
    ``asyncio.wait`` over sibling tasks, so cancellation of the pump and the
    heartbeat cannot race each other.
    """

    def __init__(
        self,
        host: str,
        port: int,
        *,
        heartbeat_ms: float = DEFAULT_HEARTBEAT_MS,
        reconnect_ms: float = DEFAULT_RECONNECT_MS,
        register_payload: bytes = b"probe-sgd-api\n",
    ) -> None:
        self._host = host
        self._port = port
        self._heartbeat = max(heartbeat_ms, 1.0) / 1000.0
        self._reconnect = max(reconnect_ms, 1.0) / 1000.0
        self._payload = register_payload
        self._connected = False
        self._disconnected = asyncio.Event()
        self._disconnected.set()  # disconnected until the first connect lands
        self._stopping = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    # ------------------------------------------------------------- lifecycle

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def disconnected(self) -> asyncio.Event:
        return self._disconnected

    async def start(self) -> None:
        if self._task is not None:
            return
        self._stopping.clear()
        self._task = asyncio.create_task(self._run(), name="discovery-client")

    async def stop(self) -> None:
        self._stopping.set()
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._mark_down()

    async def _run(self) -> None:
        """Supervisor: keep one live session, reconnecting after each drop."""

        while not self._stopping.is_set():
            try:
                await self._session()
            except asyncio.CancelledError:
                # Only shutdown cancels the supervisor; honour that.  Any other
                # cancellation must not kill the reconnect loop.
                if self._stopping.is_set():
                    raise
                logger.warning("discovery session cancelled; reconnecting")
            except OSError as exc:
                logger.warning("discovery session failed: %s", exc)
            self._mark_down()
            if not self._stopping.is_set():
                await self._sleep_or_stop(self._reconnect)

    async def _session(self) -> None:
        """One outbound connection; ends when the socket can no longer live.

        The read pump is awaited directly as the session's primary wait point
        and the heartbeat writer runs as a guarded background task.  When the
        registry drops, the pump sees EOF/reset; a heartbeat write failure also
        breaks the socket and unblocks the pump.  Awaiting the pump directly
        (instead of ``asyncio.wait`` over nested tasks) keeps cancellation
        semantics explicit and robust.
        """

        reader, writer = await asyncio.open_connection(self._host, self._port)
        self._mark_up()
        heartbeat = asyncio.create_task(
            self._heartbeat_loop(writer), name="discovery-heartbeat"
        )
        try:
            writer.write(self._payload)
            await writer.drain()
            while True:
                data = await reader.read(1024)
                if not data:
                    raise ConnectionResetError(
                        "discovery registry closed the connection"
                    )
        finally:
            heartbeat.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await heartbeat
            with contextlib.suppress(Exception):
                writer.close()
                await writer.wait_closed()

    async def _heartbeat_loop(self, writer: asyncio.StreamWriter) -> None:
        while True:
            await asyncio.sleep(self._heartbeat)
            writer.write(self._payload)
            await writer.drain()  # raises once the socket is dead

    async def _sleep_or_stop(self, delay: float) -> None:
        """Interruptible sleep that returns immediately on shutdown."""

        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._stopping.wait(), timeout=delay)

    # ---------------------------------------------------------------- state

    def _mark_up(self) -> None:
        if not self._connected:
            self._connected = True
            self._disconnected.clear()
            logger.info(
                "service discovery connected to %s:%d", self._host, self._port
            )

    def _mark_down(self) -> None:
        if self._connected:
            self._connected = False
            self._disconnected.set()
            logger.warning(
                "service discovery disconnected from %s:%d",
                self._host,
                self._port,
            )


# --------------------------------------------------------------------- registry


async def _registry_handler(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    """Absorb heartbeats until the peer hangs up; no protocol payload needed."""

    peer = writer.get_extra_info("peername")
    logger.info("registry: client connected: %s", peer)
    try:
        while True:
            data = await reader.read(4096)
            if not data:
                break
    except ConnectionError:
        pass
    finally:
        logger.info("registry: client gone: %s", peer)
        with contextlib.suppress(Exception):
            writer.close()
            await writer.wait_closed()


async def run_registry(host: str, port: int) -> None:
    server = await asyncio.start_server(_registry_handler, host=host, port=port)
    addrs = ", ".join(str(sock.getsockname()) for sock in server.sockets)
    logger.info("service-discovery registry listening on %s", addrs)
    async with server:
        await server.serve_forever()


def registry_main() -> None:
    logging.basicConfig(level=logging.INFO)
    host = os.environ.get("DISCOVERY_HOST", "0.0.0.0")
    port = int(os.environ.get("DISCOVERY_PORT", str(REGISTRY_PORT_DEFAULT)))
    try:
        asyncio.run(run_registry(host, port))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    registry_main()
