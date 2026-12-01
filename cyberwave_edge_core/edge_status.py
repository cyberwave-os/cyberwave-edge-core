"""Shared SDK transport for edge status reports."""

from __future__ import annotations

import hashlib
import logging
import threading
from collections.abc import Mapping
from typing import Any

logger = logging.getLogger(__name__)

SENT, GONE, UNDELIVERED = "sent", "gone", "undelivered"


# Keep one successful identity for the current credentials/control plane. Misses
# remain retryable, and the lock makes concurrent reports share the same lookup.
_StatusIdentity = tuple[str, str | None, str]
_EDGE_UUID_LOCK = threading.Lock()
_EDGE_UUID_CACHE: tuple[_StatusIdentity, str] | None = None


def _cached_edge_uuid(token: str) -> tuple[_StatusIdentity, str | None]:
    from . import startup

    global _EDGE_UUID_CACHE
    context = (
        hashlib.sha256(token.encode()).hexdigest(),
        startup.get_or_create_fingerprint(),
        startup.get_runtime_env_var("CYBERWAVE_BASE_URL", startup.DEFAULT_API_URL)
        or startup.DEFAULT_API_URL,
    )
    with _EDGE_UUID_LOCK:
        if _EDGE_UUID_CACHE is not None and _EDGE_UUID_CACHE[0] == context:
            return _EDGE_UUID_CACHE
        _EDGE_UUID_CACHE = None
        edge_uuid = startup._resolve_edge_uuid(token)
        if edge_uuid and context[1]:
            _EDGE_UUID_CACHE = (context, edge_uuid)
        return context, edge_uuid


def _reject_edge_uuid(context: _StatusIdentity | None, edge_uuid: str | None) -> None:
    global _EDGE_UUID_CACHE
    with _EDGE_UUID_LOCK:
        # A late rejection from old credentials must not evict a newer identity.
        if _EDGE_UUID_CACHE == (context, edge_uuid):
            _EDGE_UUID_CACHE = None


def post_edge_status(
    resource_path: str, path_params: Mapping[str, str], body: Mapping[str, Any]
) -> str:
    """Report under the current edge identity. Each caller decides how to handle a gone resource."""
    from . import startup

    context = None
    edge_uuid = None
    try:
        token = startup.load_token()
        if not token:
            return UNDELIVERED
        context, edge_uuid = _cached_edge_uuid(token)
        if not edge_uuid:
            return UNDELIVERED
        api = startup._build_cyberwave_client(token).api.api_client
        _post_edge_json(api, resource_path, {"uuid": edge_uuid, **path_params}, body)
        return SENT
    except Exception as exc:
        status = getattr(exc, "status", None)
        if status in (401, 403, 404):
            _reject_edge_uuid(context, edge_uuid)
        if status == 404:
            return GONE
        logger.warning(
            "Could not report edge status for %s %s: %s", resource_path, path_params, exc
        )
        return UNDELIVERED


def _post_edge_json(
    api: Any,
    resource_path: str,
    path_params: Mapping[str, str],
    body: Mapping[str, Any],
) -> None:
    """Send a JSON status report through the SDK transport."""
    param = api.param_serialize(
        method="POST",
        resource_path=resource_path,
        path_params=dict(path_params),
        body=dict(body),
        auth_settings=["CustomTokenAuthentication"],
    )
    response = api.call_api(*param)
    response.read()
    api.response_deserialize(response_data=response, response_types_map={"200": "object"})
