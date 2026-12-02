"""
websocket_policy.py

Lightweight WebSocket + msgpack transport for OASIS real-robot deployment.

Depends only on `numpy`, `msgpack`, and `websockets` so robot control machines can import
`WebsocketClientPolicy` without installing PyTorch, TensorFlow, or model backbones.

Wire protocol (compatible with OpenPI-style WebSocket policy servers/clients):
  - HTTP GET /healthz -> 200 OK
  - On connect        -> server sends msgpack-encoded metadata dict
  - Per step          -> client sends msgpack-encoded observation dict;
                         server returns msgpack-encoded dict with `actions`,
                         `predicted_trajs`, and `server_timing`.
"""

import asyncio
import functools
import http
import logging
import time
import traceback
from typing import Any, Dict, Optional, Protocol, Tuple

import msgpack
import numpy as np
import websockets
import websockets.asyncio.server as _ws_server
import websockets.frames
import websockets.sync.client as _ws_client

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# NumPy-aware msgpack serialization (safe binary codec, no pickle fallback)
# ---------------------------------------------------------------------------


def _pack_array(obj: Any) -> Any:
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported NumPy dtype for msgpack serialization: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    return obj


def _unpack_array(obj: Any) -> Any:
    if isinstance(obj, dict):
        if b"__ndarray__" in obj:
            return np.ndarray(
                buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"]
            ).copy()
        if b"__npgeneric__" in obj:
            return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


MsgpackPacker = functools.partial(msgpack.Packer, default=_pack_array)
packb = functools.partial(msgpack.packb, default=_pack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array)


class ServingPolicyProtocol(Protocol):
    @property
    def metadata(self) -> Dict[str, Any]: ...

    def infer(self, payload: Dict[str, Any]) -> Dict[str, Any]: ...


def _health_check(
    connection: _ws_server.ServerConnection, request: _ws_server.Request
) -> Optional[_ws_server.Response]:
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None


class WebsocketPolicyServer:
    """Serves a policy implementing `infer(obs)` over WebSocket + msgpack."""

    def __init__(
        self,
        policy: ServingPolicyProtocol,
        host: str = "0.0.0.0",
        port: int = 8000,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata if metadata is not None else getattr(policy, "metadata", {})
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self) -> None:
        logger.info(f"Starting OASIS WebSocket policy server on ws://{self._host}:{self._port}")
        async with _ws_server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
            process_request=_health_check,
        ) as server:
            await server.serve_forever()

    async def _handler(self, websocket: _ws_server.ServerConnection) -> None:
        logger.info(f"Connection from {websocket.remote_address} opened")
        packer = MsgpackPacker()
        await websocket.send(packer.pack(self._metadata))

        prev_total_time: Optional[float] = None
        while True:
            try:
                start_time = time.monotonic()
                obs = unpackb(await websocket.recv())

                t0 = time.monotonic()
                response = await asyncio.to_thread(self._policy.infer, obs)
                infer_ms = (time.monotonic() - t0) * 1000.0

                timing: Dict[str, float] = {"infer_ms": infer_ms}
                if prev_total_time is not None:
                    timing["prev_total_ms"] = prev_total_time * 1000.0
                response["server_timing"] = timing

                await websocket.send(packer.pack(response))
                prev_total_time = time.monotonic() - start_time
            except websockets.ConnectionClosed:
                logger.info(f"Connection from {websocket.remote_address} closed")
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise


class WebsocketClientPolicy:
    """Synchronous WebSocket + msgpack client for querying `WebsocketPolicyServer`."""

    def __init__(
        self,
        host: str = "localhost",
        port: Optional[int] = 8000,
        api_key: Optional[str] = None,
        retry_interval_s: float = 2.0,
    ) -> None:
        self._uri = f"ws://{host}" if port is None else f"ws://{host}:{port}"
        self._packer = MsgpackPacker()
        self._api_key = api_key
        self._retry_interval_s = retry_interval_s
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> Dict[str, Any]:
        return self._server_metadata

    def _wait_for_server(self) -> Tuple[_ws_client.ClientConnection, Dict[str, Any]]:
        logger.info(f"Connecting to OASIS WebSocket server at {self._uri}...")
        while True:
            try:
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                conn = _ws_client.connect(
                    self._uri, compression=None, max_size=None, additional_headers=headers
                )
                metadata = unpackb(conn.recv())
                return conn, metadata
            except ConnectionRefusedError:
                logger.info(f"Server not ready at {self._uri}; retrying in {self._retry_interval_s:.1f}s...")
                time.sleep(self._retry_interval_s)

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        self._ws.send(self._packer.pack(obs))
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Error in inference server:\n{response}")
        return unpackb(response)

    def close(self) -> None:
        self._ws.close()
