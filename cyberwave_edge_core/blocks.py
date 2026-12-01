"""Blocks: Cyberwave-published images that run next to a twin or an environment.

The backend sends the full list of blocks this edge must run, over MQTT
(``ensure_blocks`` on ``edges/{uuid}/command``) and in the ``blocks`` key of the
``/edges/discover`` response. :func:`reconcile` makes the containers match it:

- one container per block, named ``cyberwave-block-<uuid>`` so nothing that
  selects ``cyberwave-driver-*`` ever sees it;
- labelled with the block uuid, its twin (empty for an environment block) and a
  hash of its spec, so an unchanged running block is left alone and a changed one
  is recreated;
- labelled containers that are no longer desired are removed.

Each block's state (pulling, starting, running, failed, exited) is reported to
``POST /api/v1/edges/{uuid}/blocks/{block_uuid}/status`` when it changes: by the
reconcile as it starts a container, and by :func:`report_health` on every
edge-core tick for containers that crash or exit later. Each desired-list reconcile
also reasserts unchanged states because the backend may have reset them to pending.

A block placed in the cloud runs on a cloud node through
``python -m cyberwave_edge_core.blocks run <params.json>``, which starts the same
container with the workload labels and waits on it.

A release whose entry declares ``requires_driver_slot: true`` runs only with
its twin's translated driver service. It cannot fall back to standalone edge
or cloud execution while that wiring is unavailable.

Spec: ``cyberwave-design-specs/blocks.md``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from . import container_spec, docker_helpers, driver_credentials
from .edge_status import GONE as GONE
from .edge_status import SENT as SENT
from .edge_status import UNDELIVERED, post_edge_status

if TYPE_CHECKING:
    from .driver_selection import _ServiceSpec

logger = logging.getLogger(__name__)

CAPABILITY = "blocks"
ENSURE_COMMAND = "ensure_blocks"

CONTAINER_PREFIX = "cyberwave-block-"
BLOCK_LABEL_PREFIX = "io.cyberwave.block."
UUID_LABEL = f"{BLOCK_LABEL_PREFIX}uuid"
SLOT_LABEL = f"{BLOCK_LABEL_PREFIX}slot"
TWIN_LABEL = f"{BLOCK_LABEL_PREFIX}twin"
SPEC_HASH_LABEL = f"{BLOCK_LABEL_PREFIX}spec-hash"

PULL_TIMEOUT_S = 600
_ENVIRONMENT_IMAGE_REFUSAL = (
    "Environment edge blocks require the matching cyberwaveos package image"
)

# Env keys that never go into the spec hash: a rotated credential must not
# recreate a running block.
_SECRET_MARKERS = ("KEY", "TOKEN", "PASSWORD", "SECRET")


@dataclass(frozen=True)
class BlockEntry:
    """One block the backend wants running, as the spec's entry shape."""

    uuid: str
    package: str
    version: str
    image: str
    environment_uuid: str
    params: Mapping[str, Any] = field(default_factory=dict)
    twin_uuid: Optional[str] = None
    inputs: Mapping[str, Any] = field(default_factory=dict)
    output_frames: Mapping[str, str] = field(default_factory=dict)
    #: Capabilities the block serves (``navigate.pose.v1``), from its release manifest.
    provides: tuple[str, ...] = ()
    #: Trusted release metadata: this build needs its twin driver's translated wiring.
    requires_driver_slot: bool = False

    @property
    def container_name(self) -> str:
        return f"{CONTAINER_PREFIX}{self.uuid}"


# ------------------------------------------------------------------------- reporting

PULLING = "pulling"
STARTING = "starting"
RUNNING = "running"
FAILED = "failed"
EXITED = "exited"


def _post_status(block_uuid: str, body: Mapping[str, str]) -> str:
    return post_edge_status(
        "/api/v1/edges/{uuid}/blocks/{block_uuid}/status", {"block_uuid": block_uuid}, body
    )


class StatusReporter:
    """Reports a block's state when it changes.

    An undelivered report is sent again by the next :meth:`report` of the same
    state (the health tick repeats it). A 404 means the block no longer runs on
    this edge; that state is not sent again.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last: dict[str, tuple[str, str]] = {}

    def report(self, block_uuid: str, status: str, message: str = "") -> None:
        state = (status, message)
        with self._lock:
            if self._last.get(block_uuid) == state:
                return
        if _post_status(block_uuid, {"status": status, "message": message}) == UNDELIVERED:
            return
        with self._lock:
            self._last[block_uuid] = state

    def forget(self, block_uuids: Iterable[str]) -> None:
        with self._lock:
            for block_uuid in block_uuids:
                self._last.pop(block_uuid, None)

    def known(self) -> set[str]:
        with self._lock:
            return set(self._last)


REPORTER = StatusReporter()
# A surviving old container must not make a refused reconciliation look healthy.
_reconcile_failures: dict[str, str] = {}


def _report_failure(block_uuid: str, message: str) -> None:
    _reconcile_failures[block_uuid] = message
    REPORTER.report(block_uuid, FAILED, message)


# --------------------------------------------------------------------------- parsing


def _text(raw: Mapping[str, Any], key: str) -> str:
    value = raw.get(key)
    return value.strip() if isinstance(value, str) else ""


def parse_entry(raw: Any) -> Optional[BlockEntry]:
    """A :class:`BlockEntry` from one backend entry, or None (logged) when malformed."""
    if not isinstance(raw, Mapping):
        logger.warning("Skipping block entry that is not an object: %r", raw)
        return None
    missing = [
        key
        for key in ("uuid", "package", "version", "image", "environment_uuid")
        if not _text(raw, key)
    ]
    if missing:
        logger.warning(
            "Skipping block entry %s: missing %s", raw.get("uuid") or "?", ", ".join(missing)
        )
        return None
    params = raw.get("params")
    if params is None:
        params = {}
    if not isinstance(params, Mapping):
        logger.warning("Skipping block %s: params is not an object", raw.get("uuid"))
        return None
    inputs = raw.get("inputs", {})
    output_frames = raw.get("output_frames", {})
    if not isinstance(inputs, Mapping) or not isinstance(output_frames, Mapping):
        logger.warning("Skipping block %s: invalid frame bindings", raw.get("uuid"))
        return None
    twin_uuid = raw.get("twin_uuid")
    if twin_uuid is not None and not (isinstance(twin_uuid, str) and twin_uuid.strip()):
        logger.warning("Skipping block %s: twin_uuid is not a uuid", raw.get("uuid"))
        return None
    requires_driver_slot = raw.get("requires_driver_slot", False)
    if not isinstance(requires_driver_slot, bool):
        logger.warning("Skipping block %s: requires_driver_slot is not a boolean", raw.get("uuid"))
        return None
    return BlockEntry(
        uuid=_text(raw, "uuid"),
        package=_text(raw, "package"),
        version=_text(raw, "version"),
        image=_text(raw, "image"),
        environment_uuid=_text(raw, "environment_uuid"),
        params=dict(params),
        inputs=dict(inputs),
        output_frames=dict(output_frames),
        twin_uuid=twin_uuid.strip() if isinstance(twin_uuid, str) else None,
        provides=_provides(raw.get("provides")),
        requires_driver_slot=requires_driver_slot,
    )


def _provides(raw: Any) -> tuple[str, ...]:
    """The capability names of *raw*; anything that is not a list of names is none."""
    if not isinstance(raw, list):
        return ()
    return tuple(item.strip() for item in raw if isinstance(item, str) and item.strip())


def parse_entries(raw: Any) -> list[BlockEntry]:
    """Every well-formed entry of *raw*; malformed ones are logged and skipped.

    A repeated uuid keeps its first entry.
    """
    if not isinstance(raw, list):
        return []
    entries: list[BlockEntry] = []
    seen: set[str] = set()
    for item in raw:
        entry = parse_entry(item)
        if entry is None:
            continue
        if entry.uuid in seen:
            logger.warning("Skipping duplicate block entry %s", entry.uuid)
            continue
        seen.add(entry.uuid)
        entries.append(entry)
    return entries


# ----------------------------------------------------------------------- container


def block_env(entry: BlockEntry) -> dict[str, str]:
    """The block's own variables; the caller adds the API key and control-plane env."""
    env = {
        "CYBERWAVE_BLOCK_UUID": entry.uuid,
        "CYBERWAVE_BLOCK_PARAMS": json.dumps(entry.params, sort_keys=True),
        "CYBERWAVE_ENVIRONMENT_UUID": entry.environment_uuid,
    }
    if entry.inputs:
        env["CYBERWAVE_BLOCK_INPUTS"] = json.dumps(entry.inputs, sort_keys=True)
    if entry.output_frames:
        env["CYBERWAVE_BLOCK_OUTPUT_FRAMES"] = json.dumps(entry.output_frames, sort_keys=True)
    if entry.twin_uuid:
        env["CYBERWAVE_TWIN_UUID"] = entry.twin_uuid
    if entry.provides:
        # The capabilities the backend routes to this block (blocks spec, routing).
        env["CYBERWAVE_BLOCK_PROVIDES"] = ",".join(entry.provides)
    return env


def _is_secret(key: str) -> bool:
    return any(marker in key.upper() for marker in _SECRET_MARKERS)


def spec_hash(
    entry: BlockEntry,
    env: Optional[Mapping[str, str]] = None,
    slot: Optional[_ServiceSpec] = None,
    *,
    edge_twin_credentials: bool = False,
) -> str:
    """Hash effective wiring without making credential rotation recreate a block.

    Legacy callers retain their historical hash. Edge reconciliation upgrades
    twin blocks once so pre-policy containers cannot retain the edge credential.
    """
    if slot is not None:
        env = _slot_env(entry, env or {}, slot)
    payload = {
        "image": entry.image,
        "params": entry.params,
        "twin": entry.twin_uuid or "",
        "environment": entry.environment_uuid,
        "env": {key: value for key, value in (env or {}).items() if not _is_secret(key)},
    }
    if entry.twin_uuid and edge_twin_credentials:
        payload["edge_twin_credential_policy"] = 1
    # Preserve existing hashes for legacy entries and explicit false values.
    if entry.inputs:
        payload["inputs"] = entry.inputs
    if entry.output_frames:
        payload["output_frames"] = entry.output_frames
    if entry.requires_driver_slot:
        payload["requires_driver_slot"] = True
    if slot is not None:
        payload["slot"] = {
            "params": slot.params,
            "command": slot.command or [],
            "extra_networks": slot.extra_networks,
        }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()[:16]


def block_labels(entry: BlockEntry, digest: str) -> dict[str, str]:
    return {
        UUID_LABEL: entry.uuid,
        TWIN_LABEL: entry.twin_uuid or "",
        SPEC_HASH_LABEL: digest,
    }


def edge_env(entry: BlockEntry) -> dict[str, str]:
    """Env for a block container on this edge, without the API key.

    Base URL, MQTT and ``CYBERWAVE_ENVIRONMENT`` come from the same helpers that
    build a driver container's env.
    """
    from . import driver_launcher

    runtime_environment = driver_launcher.runtime_environment()
    env = block_env(entry)
    for key, value in driver_launcher.control_plane_env(runtime_environment).items():
        env.setdefault(key, value)
    # The edge's own key never reaches the container through the forwarded env;
    # resolve_api_key decides which credential the block gets.
    env.pop("CYBERWAVE_API_KEY", None)
    driver_launcher.infer_mqtt_tls(env)
    base_url = driver_launcher.control_plane_base_url()
    env["CYBERWAVE_BASE_URL"] = base_url
    env["CYBERWAVE_API_URL"] = base_url
    return env


def _resolve_edge_credential(
    entry: BlockEntry, token: str
) -> Optional[driver_credentials.DriverCredential]:
    """Retain scoping metadata until all translated container env has been merged."""
    if not entry.twin_uuid:
        return (
            driver_credentials.DriverCredential(api_key=token, scoped=False)
            if _environment_edge_image_allowed(entry)
            else None
        )
    from . import driver_launcher

    return driver_launcher._resolve_driver_credential(
        twin_uuid=entry.twin_uuid,
        token=token,
        child_camera_twin_uuids=None,
        image=entry.image,
    )


def resolve_api_key(entry: BlockEntry, token: str) -> Optional[str]:
    """Twin blocks get the twin's driver credential; environment blocks the edge token."""
    credential = _resolve_edge_credential(entry, token)
    return credential.api_key if credential is not None else None


def _environment_edge_image_allowed(entry: BlockEntry) -> bool:
    """Match the canonical first-party repository before exposing an edge token."""
    return bool(entry.twin_uuid) or _first_party_image_allowed(entry.image)


def _first_party_image_allowed(image: str) -> bool:
    """Require the canonical publisher namespace, without registry or path aliases."""
    from docker.utils import parse_repository_tag  # type: ignore[import-untyped]

    repository, _ = parse_repository_tag(image.partition("@")[0])
    parts = repository.split("/")
    return len(parts) == 2 and parts[0] == "cyberwaveos" and bool(parts[1])


def run_argv(
    entry: BlockEntry,
    env: Mapping[str, str],
    labels: Mapping[str, str],
    *,
    restart: bool = True,
    slot: Optional[_ServiceSpec] = None,
) -> list[str]:
    if entry.requires_driver_slot and slot is None:
        raise ValueError(f"Block {entry.package!r} requires its twin's translated driver slot")
    argv = ["docker", "run", "--detach", "--name", entry.container_name]
    if slot is None:
        argv += ["--network", "host"]
    else:
        argv += slot.params
    if restart:
        argv += ["--restart", "unless-stopped"]
    argv += container_spec.label_args(labels)
    for key, value in env.items():
        argv += ["-e", f"{key}={value}"]
    argv.append(entry.image)
    if slot is not None:
        argv += slot.command or []
    return argv


def ensure_image(image: str) -> bool:
    """Reuse an exact cached digest, or pull with a bounded local fallback."""
    from .driver_logs import _run_docker_pull

    if re.search(r"@sha256:[0-9a-f]{64}\Z", image) and docker_helpers.docker_image_exists_locally(
        image
    ):
        return True
    try:
        _run_docker_pull(
            image,
            timeout=PULL_TIMEOUT_S,
            deadline=time.monotonic() + PULL_TIMEOUT_S,
        )
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        detail = (getattr(exc, "stderr", "") or "").strip() or str(exc)
        if docker_helpers.docker_image_exists_locally(image):
            logger.warning("Failed to pull block image %s (%s); using local copy", image, detail)
            return True
        logger.error("Failed to pull block image %s: %s", image, detail)
        return False


def _uses_local_build(image: str) -> bool:
    from . import startup

    return bool(startup._use_local_build(image))


def _running_with_hash(name: str, digest: str) -> bool:
    inspect = docker_helpers.docker_inspect(name)
    if inspect is None or docker_helpers.container_status_of(inspect) != "running":
        return False
    labels = (inspect.get("Config") or {}).get("Labels") or {}
    return labels.get(SPEC_HASH_LABEL) == digest


def _remove(name: str) -> bool:
    from . import startup
    from .docker_launch import remove_existing_container

    return remove_existing_container(name, get_runtime_env_var=startup.get_runtime_env_var)


def _slot_env(entry: BlockEntry, env: Mapping[str, str], slot: _ServiceSpec) -> dict[str, str]:
    """Keep translated ROS wiring while the block owns identity and credentials."""
    # Operator-resolved values win over driver defaults, as in the driver
    # launcher. Never import a stale control-plane endpoint or auth setting
    # from shared driver env, including one the edge deliberately left unset.
    merged = {
        key: value
        for key, value in slot.env.items()
        if key not in {"CYBERWAVE_BASE_URL", "CYBERWAVE_API_URL", "CYBERWAVE_ENVIRONMENT"}
        and not key.startswith(("CYBERWAVE_MQTT_", "CYBERWAVE_AUTH_"))
    }
    merged.update(env)
    for key in (
        "CYBERWAVE_BLOCK_UUID",
        "CYBERWAVE_BLOCK_PARAMS",
        "CYBERWAVE_BLOCK_INPUTS",
        "CYBERWAVE_BLOCK_OUTPUT_FRAMES",
        "CYBERWAVE_BLOCK_PROVIDES",
        "CYBERWAVE_TWIN_UUID",
        "CYBERWAVE_ENVIRONMENT_UUID",
        "CYBERWAVE_API_KEY",
    ):
        merged.pop(key, None)
    merged.update(block_env(entry))
    return merged


def _slot_occupants(twin_uuid: str, package: str) -> Optional[set[str]]:
    return docker_helpers.docker_names_with_label(f"{SLOT_LABEL}={twin_uuid}/{package}")


def _remove_slot_default(entry: BlockEntry, slot: _ServiceSpec) -> bool:
    """Remove the replaced driver service and its restart bookkeeping."""
    from . import startup

    if not entry.twin_uuid:
        return True
    occupants = _slot_occupants(entry.twin_uuid, entry.package)
    if occupants is None or occupants - {entry.container_name}:
        _report_failure(entry.uuid, "Could not confirm exclusive ownership of the block slot")
        return False
    name = docker_helpers.driver_container_name(entry.twin_uuid, slot.name)
    inspect = docker_helpers.docker_inspect(name)
    if inspect is not None:
        labels = (inspect.get("Config") or {}).get("Labels") or {}
        owner = labels.get(container_spec.TWIN_LABEL) or docker_helpers.container_env_of(
            inspect
        ).get("CYBERWAVE_TWIN_UUID")
        if owner != entry.twin_uuid:
            _report_failure(entry.uuid, f"Cannot verify twin ownership of {name}")
            return False
        if not _remove(name):
            _report_failure(entry.uuid, f"Could not remove slot default {name}")
            return False
    # Inspect returning None can mean either absence or a daemon error, and the
    # removal wrapper has the same ambiguity. Never claim a slot on that alone.
    if docker_helpers.docker_container_exists(name) is not False:
        _report_failure(entry.uuid, f"Could not confirm slot default {name} is absent")
        return False
    remember_claim(entry)
    startup._forget_driver_container(name)
    return True


def _start(
    entry: BlockEntry,
    token: str,
    env: dict[str, str],
    digest: str,
    slot: Optional[_ServiceSpec] = None,
) -> bool:
    from . import startup
    from .docker_launch import launch_detached_container

    name = entry.container_name
    if not _environment_edge_image_allowed(entry):
        _report_failure(entry.uuid, _ENVIRONMENT_IMAGE_REFUSAL)
        return False
    credential = _resolve_edge_credential(entry, token)
    if credential is None or not credential.api_key:
        logger.error("Block %s: no credential for twin %s; not starting", name, entry.twin_uuid)
        _report_failure(entry.uuid, f"No credential for twin {entry.twin_uuid}")
        return False
    if not _uses_local_build(entry.image):
        REPORTER.report(entry.uuid, PULLING, entry.image)
        if not ensure_image(entry.image):
            _report_failure(entry.uuid, f"Could not pull {entry.image}")
            return False
    # Resolve credentials and the image before disrupting a working default.
    if slot is not None and not _remove_slot_default(entry, slot):
        return False
    if not _remove(name):
        logger.error("Block %s: could not remove the old container", name)
        _report_failure(entry.uuid, "Could not remove the old container")
        return False
    REPORTER.report(entry.uuid, STARTING, entry.image)
    labels = block_labels(entry, digest)
    if slot is not None:
        labels[SLOT_LABEL] = f"{entry.twin_uuid}/{entry.package}"
    launch_env = dict(env)
    driver_credentials.apply_to_container(launch_env, credential, token)
    argv = run_argv(
        entry,
        launch_env,
        labels,
        slot=slot,
    )
    failure: list[str] = []
    started = launch_detached_container(
        container_name=name,
        run_argv=argv,
        get_runtime_env_var=startup.get_runtime_env_var,
        on_container_created=lambda: None,
        extra_networks=slot.extra_networks if slot is not None else (),
        on_running=lambda: None,
        on_failure=lambda description, phase: failure.append(f"{phase}: {description}"),
    )
    if started:
        REPORTER.report(entry.uuid, RUNNING)
    else:
        logger.error("Block %s (%s) failed to start: %s", name, entry.image, "; ".join(failure))
        _report_failure(entry.uuid, "; ".join(failure) or "Container did not start")
    return started


@dataclass
class ReconcileResult:
    started: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


_RECONCILE_LOCK = threading.Lock()


def reconcile(entries: Sequence[BlockEntry], token: str) -> ReconcileResult:
    """Make this edge's block containers match *entries*. One reconcile runs at a time."""
    from . import startup

    with _RECONCILE_LOCK:
        # Use the same exclusive twin claim as a driver deployment. A later discover
        # retries any twin currently launching or rolling back a driver.
        with _PENDING_LOCK:
            twins = {twin for twin, _ in _claims}
        twins.update(
            e.twin_uuid
            for e in entries
            if e.twin_uuid and (e.requires_driver_slot or slot_for(e) is not None)
        )
        acquired = {twin for twin in sorted(twins) if startup.begin_driver_activation(twin)}
        try:
            return _reconcile(entries, token, acquired)
        finally:
            for twin in acquired:
                startup.end_driver_activation(twin)


def _reconcile(entries: Sequence[BlockEntry], token: str, acquired: set[str]) -> ReconcileResult:
    result = ReconcileResult()
    desired_uuids = {entry.uuid for entry in entries}
    for block_uuid in _reconcile_failures.keys() - desired_uuids:
        _reconcile_failures.pop(block_uuid, None)
    if not docker_helpers.docker_available():
        logger.warning("Docker is not available; cannot reconcile %d block(s)", len(entries))
        result.failed = [entry.container_name for entry in entries]
        for entry in entries:
            _report_failure(entry.uuid, "Docker is not available on the edge")
        return result
    # A new desired list may follow a change the backend reset to ``pending``;
    # report every block's state again, kept ones included (the next health tick).
    REPORTER.forget(REPORTER.known())

    desired = {entry.container_name for entry in entries}
    with _PENDING_LOCK:
        held = {name for (twin, _), name in _claims.items() if twin not in acquired}
    existing = docker_helpers.docker_names_with_label(UUID_LABEL)
    if existing is None:
        logger.warning("Could not list block containers; not removing any this time")
    else:
        for name in sorted(existing - desired - held):
            if _remove(name):
                logger.info("Removed block container %s", name)
                result.removed.append(name)
            else:
                logger.error("Could not remove block container %s", name)
                result.failed.append(name)

    for entry in entries:
        name = entry.container_name
        try:
            slot = slot_for(entry)
            if name in held or (
                entry.twin_uuid
                and (slot is not None or entry.requires_driver_slot)
                and entry.twin_uuid not in acquired
            ):
                # Also covers a slot first published after this pass took its claims.
                continue
            detail = None
            if entry.requires_driver_slot and slot is None:
                detail = f"Block {entry.package!r} requires its twin's translated driver slot"
            elif not _environment_edge_image_allowed(entry):
                detail = _ENVIRONMENT_IMAGE_REFUSAL
            if detail is not None:
                if docker_helpers.docker_inspect(name) is not None:
                    if _remove(name):
                        result.removed.append(name)
                    else:
                        detail += "; could not remove the old container"
                _report_failure(entry.uuid, detail)
                result.failed.append(name)
                continue
            env = edge_env(entry)
            digest = spec_hash(entry, env, slot, edge_twin_credentials=True)
            if slot is not None:
                env = _slot_env(entry, env, slot)
            if _running_with_hash(name, digest):
                if slot is not None and not _remove_slot_default(entry, slot):
                    result.failed.append(name)
                    continue
                result.kept.append(name)
                _reconcile_failures.pop(entry.uuid, None)
                continue
            action = "Recreating" if docker_helpers.docker_inspect(name) else "Starting"
            logger.info("%s block container %s (spec %s, %s)", action, name, digest, entry.image)
            if _start(entry, token, env, digest, slot):
                result.started.append(name)
                _reconcile_failures.pop(entry.uuid, None)
            else:
                result.failed.append(name)
        except Exception as exc:
            logger.exception("Block %s failed to reconcile", name)
            _report_failure(entry.uuid, f"Reconcile error: {exc}")
            result.failed.append(name)
    if existing is not None:
        _restore_defaults(entries, existing - set(result.removed), token, acquired)
    return result


def container_state(inspect: Mapping[str, Any]) -> Optional[tuple[str, str]]:
    """``(status, message)`` to report for an inspected block container, or None.

    A container in a restart loop is ``failed``; one that stopped is ``exited``.
    """
    state = inspect.get("State") or {}
    if not isinstance(state, Mapping):
        return None
    status = str(state.get("Status", "")).lower()
    code = state.get("ExitCode")
    if status == "running" and not state.get("Restarting"):
        return RUNNING, ""
    if status == "restarting" or state.get("Restarting"):
        return FAILED, f"Restarting after exit code {code}"
    if status in ("exited", "dead"):
        return EXITED, f"Exit code {code}"
    return None


def report_health() -> int:
    """Report the state of every block container on this edge; return how many were seen.

    Called on each edge-core tick. Sends changes, retries undelivered reports,
    and reasserts unchanged states after a desired-list reconcile.
    """
    if not _RECONCILE_LOCK.acquire(blocking=False):
        # A reconcile is starting containers and reports what it does.
        return 0
    try:
        names = docker_helpers.docker_names_with_label(UUID_LABEL)
        if not names:
            return 0
        snapshots = docker_helpers.docker_inspect_containers(names) or {}
        for name in sorted(names):
            inspect = snapshots.get(name)
            if inspect is None:
                continue
            labels = (inspect.get("Config") or {}).get("Labels") or {}
            block_uuid = labels.get(UUID_LABEL)
            state = container_state(inspect)
            if block_uuid and state is not None:
                failure = _reconcile_failures.get(block_uuid)
                if failure:
                    state = FAILED, failure
                REPORTER.report(block_uuid, *state)
        return len(names)
    finally:
        _RECONCILE_LOCK.release()


# Latest desired list wins: a request that arrives while a reconcile runs replaces
# any earlier pending one, and the worker picks it up when the current one ends.
_PENDING_LOCK = threading.Lock()
_pending: Optional[tuple[list[BlockEntry], str]] = None
_worker: Optional[threading.Thread] = None


# Keep the latest authoritative list after the worker consumes its pending job.
_latest: Optional[tuple[list[BlockEntry], str]] = None
_slots: dict[str, dict[str, _ServiceSpec]] = {}
# A default may have been skipped at boot even if the block itself failed to start.
_claims: dict[tuple[str, str], str] = {}
_driver_starts = 0


def _schedule_locked() -> None:
    global _worker
    if _pending is not None and not _driver_starts and _worker is None:
        _worker = threading.Thread(target=_drain, name="cyberwave-blocks", daemon=True)
        _worker.start()


@contextmanager
def defer_during_driver_start() -> Iterator[None]:
    """Discover can arrive before the boot pass materializes its twin's navigation bundle."""
    global _driver_starts
    with _PENDING_LOCK:
        _driver_starts += 1
    try:
        yield
    finally:
        with _PENDING_LOCK:
            _driver_starts -= 1
            _schedule_locked()


def set_twin_slots(twin_uuid: str, slots: dict[str, _ServiceSpec]) -> set[str]:
    """Cache fully translated wiring and return claimed driver service names."""
    global _pending
    # A block can outlive the edge-core process. During boot, discover and graph
    # resolution race. Keep an occupied slot vacant in the driver until its old
    # block is removed, even when the first desired list is already empty.
    occupied: dict[str, set[str]] = {}
    for package in slots:
        names = _slot_occupants(twin_uuid, package)
        if names is None:
            raise RuntimeError(
                f"Could not list occupants of block slot {package!r} for twin {twin_uuid}; "
                "refusing to start a potentially duplicate default. Check Docker daemon "
                "access and retry driver startup."
            )
        if names:
            occupied[package] = names
    with _PENDING_LOCK:
        previous = _slots.pop(twin_uuid, {})
        if slots:
            _slots[twin_uuid] = slots
        for package in previous.keys() - slots.keys():
            _claims.pop((twin_uuid, package), None)
        skipped = {slots[package].name for package in occupied}
        for package, names in occupied.items():
            _claims[(twin_uuid, package)] = min(names)
        if _latest is None:
            return skipped
        for entry in _latest[0]:
            if entry.twin_uuid != twin_uuid:
                continue
            if entry.package in slots:
                skipped.add(slots[entry.package].name)
                _claims[(twin_uuid, entry.package)] = entry.container_name
            if slots.get(entry.package) != previous.get(entry.package):
                _pending = _latest
        _schedule_locked()
        return skipped


def retain_linked_twins(linked: set[str]) -> None:
    """Discard wiring for twins that moved off this edge."""
    with _PENDING_LOCK:
        unlinked = _slots.keys() - linked
    for twin_uuid in unlinked:
        set_twin_slots(twin_uuid, {})


def slot_for(entry: BlockEntry) -> Optional[_ServiceSpec]:
    with _PENDING_LOCK:
        return _slots.get(entry.twin_uuid or "", {}).get(entry.package)


def remember_claim(entry: BlockEntry) -> None:
    if entry.twin_uuid:
        with _PENDING_LOCK:
            _claims[(entry.twin_uuid, entry.package)] = entry.container_name


def _restore_defaults(
    entries: Sequence[BlockEntry], remaining: set[str], token: str, acquired: set[str]
) -> None:
    """Relaunch only vacated defaults through the normal driver path, retrying on failure."""
    from . import startup

    wanted = {(e.twin_uuid, e.package) for e in entries}
    with _PENDING_LOCK:
        candidates = {
            key: (block_name, docker_helpers.driver_container_name(key[0], slot.name))
            for key, block_name in _claims.items()
            if key not in wanted and block_name not in remaining and key[0] in acquired
            if (slot := _slots.get(key[0], {}).get(key[1])) is not None
        }
    released = {}
    for key, (block_name, default_name) in candidates.items():
        # A removal can report success after an inspect timeout. Confirm the
        # exact old block name is absent before starting its differently named
        # default, retaining the claim so a later reconcile retries on failure.
        if docker_helpers.docker_container_exists(block_name) is not False:
            logger.warning(
                "Could not confirm block %s is absent; deferring slot default %s",
                block_name,
                default_name,
            )
            continue
        released[key] = default_name
    if not released:
        return
    fingerprint = startup.load_saved_fingerprint()
    environment = startup.load_environment_uuid()
    if not (fingerprint and environment):
        return
    results = startup.fetch_and_run_twin_drivers(
        token,
        environment,
        fingerprint,
        only_container_names=set(released.values()),
        only_twin_uuids={twin for twin, _ in released},
        pull_images=False,
    )
    started = {
        docker_helpers.driver_container_name(row["twin_uuid"], row.get("service_name"))
        for row in results
        if row.get("success")
    }
    with _PENDING_LOCK:
        for key, name in released.items():
            if name in started:
                _claims.pop(key, None)


def request_reconcile(entries: Iterable[BlockEntry], token: str) -> None:
    """Reconcile *entries* on a background thread."""
    global _pending, _latest
    with _PENDING_LOCK:
        _pending = _latest = (list(entries), token)
        _schedule_locked()


def _drain() -> None:
    global _pending, _worker
    while True:
        with _PENDING_LOCK:
            if _driver_starts or _pending is None:
                _worker = None
                return
            job, _pending = _pending, None
        try:
            reconcile(*job)
        except Exception:
            logger.exception("Block reconcile failed")


def _desired_from(blocks: Any, source: str) -> Optional[list[BlockEntry]]:
    """Entries to reconcile, or None when *blocks* is not a list (leave containers alone)."""
    if not isinstance(blocks, list):
        if blocks is not None:
            logger.warning("Ignoring %s blocks that are not a list: %r", source, type(blocks))
        return None
    return parse_entries(blocks)


def _start_reconcile(blocks: Any, token: Optional[str], source: str) -> bool:
    entries = _desired_from(blocks, source)
    if entries is None:
        return False
    if not token:
        logger.warning("No edge token; cannot reconcile blocks from %s", source)
        return False
    logger.info("Reconciling %d block(s) from %s", len(entries), source)
    request_reconcile(entries, token)
    return True


def handle_ensure_blocks(payload: Mapping[str, Any]) -> None:
    """The ``ensure_blocks`` edge command: reconcile the full desired list off-thread."""
    from . import startup

    _start_reconcile(payload.get("blocks"), startup.load_token(), ENSURE_COMMAND)


def on_discover(blocks: Any, token: str) -> bool:
    """Discover-response hook. A list (even empty) reconciles; null or missing does nothing."""
    return _start_reconcile(blocks, token, "discover")


# ------------------------------------------------------------------- cloud entry point


class _Terminated(Exception):  # noqa: N818 -- a signal, not an error
    pass


def _raise_terminated(signum: int, _frame: Any) -> None:
    raise _Terminated(signum)


def _load_params(arg: str) -> Any:
    """The cloud node passes a params file path; inline JSON is accepted too."""
    text = arg.strip()
    if not text.startswith(("{", "[")):
        text = Path(arg).read_text()
    return json.loads(text)


# The node normally injects a workload credential; legacy dispatch can supply its
# service credential instead. Forward only the SDK's control-plane settings, not
# other supervisor settings, host paths, simulation controls, or node/workload
# identity (those remain host-side labels).
_CLOUD_CONTROL_PLANE_ENV = frozenset(
    {
        "CYBERWAVE_API_KEY",
        "CYBERWAVE_API_URL",
        "CYBERWAVE_BASE_URL",
        "CYBERWAVE_API_TIMEOUT",
        "CYBERWAVE_ENVIRONMENT",
        "CYBERWAVE_MQTT_HOST",
        "CYBERWAVE_MQTT_PORT",
        "CYBERWAVE_MQTT_USERNAME",
        "CYBERWAVE_MQTT_PASSWORD",
        "CYBERWAVE_MQTT_USE_TLS",
        "CYBERWAVE_MQTT_TLS_CA_CERT",
        "CYBERWAVE_MQTT_PROTOCOL",
        "CYBERWAVE_MQTT_TOPIC_PREFIX",
        "CYBERWAVE_TOPIC_PREFIX",
        "CYBERWAVE_MQTT_CONNECT_TIMEOUT",
        "CYBERWAVE_MQTT_CONNECT_ATTEMPTS",
    }
)


def cloud_env(entry: BlockEntry, environ: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """The block identity and the explicitly supported API/MQTT transport settings."""
    from . import driver_launcher

    environ = os.environ if environ is None else environ
    env = block_env(entry)
    for key, value in environ.items():
        if key in _CLOUD_CONTROL_PLANE_ENV and isinstance(value, str) and value.strip():
            env.setdefault(key, value.strip())
    if env.get("CYBERWAVE_BASE_URL"):
        env.setdefault("CYBERWAVE_API_URL", env["CYBERWAVE_BASE_URL"])
    driver_launcher.infer_mqtt_tls(env)
    return env


def _docker_wait(name: str) -> int:
    proc = subprocess.run(["docker", "wait", name], capture_output=True, text=True, check=False)
    try:
        return int(proc.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        logger.error("docker wait %s failed: %s", name, proc.stderr.strip())
        return 1


def run(params_arg: str) -> int:
    """Run one block on a cloud node until its container exits; return its exit code."""
    try:
        entry = parse_entry(_load_params(params_arg))
    except (OSError, ValueError) as exc:
        logger.error("Cannot read block params %s: %s", params_arg, exc)
        return 2
    if entry is None:
        return 2

    if not _first_party_image_allowed(entry.image):
        logger.error(
            "Refusing cloud block image outside the cyberwaveos namespace: %s", entry.image
        )
        return 2

    if entry.requires_driver_slot:
        logger.error(
            "Block %r requires a per-twin driver slot; refusing standalone cloud execution",
            entry.package,
        )
        docker_helpers.docker_stop(entry.container_name)
        docker_helpers.docker_rm(entry.container_name)
        return 2

    name = entry.container_name
    env = cloud_env(entry)
    labels = {**block_labels(entry, spec_hash(entry, env)), **container_spec.workload_labels()}
    if not ensure_image(entry.image):
        return 1
    docker_helpers.docker_stop(name)
    docker_helpers.docker_rm(name)
    # No restart policy: the workload owns the lifecycle and reports the exit code.
    argv = run_argv(entry, env, labels, restart=False)

    previous = signal.signal(signal.SIGTERM, _raise_terminated)
    try:
        try:
            subprocess.run(argv, check=True, capture_output=True, text=True, timeout=120)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
            detail = (getattr(exc, "stderr", "") or "").strip() or str(exc)
            logger.error("Failed to start block container %s: %s", name, detail)
            docker_helpers.docker_rm(name)
            return 1
        logger.info("Block container %s running (%s)", name, entry.image)
        code = _docker_wait(name)
        logger.info("Block container %s exited with %d", name, code)
        docker_helpers.docker_rm(name)
        return code
    except (_Terminated, KeyboardInterrupt):
        logger.info("Stopping block container %s", name)
        docker_helpers.docker_stop(name)
        docker_helpers.docker_rm(name)
        return 128 + signal.SIGTERM
    finally:
        signal.signal(signal.SIGTERM, previous)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2 or args[0] != "run":
        print("usage: python -m cyberwave_edge_core.blocks run <params.json>", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return run(args[1])


if __name__ == "__main__":
    sys.exit(main())
