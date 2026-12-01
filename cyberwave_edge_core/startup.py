"""Boot-time startup checks for the Cyberwave Edge Core.

On every boot the edge core must:
  1. Read the API token from ``~/.cyberwave/credentials.json``
  2. Validate the token against the Cyberwave REST API
  3. Verify that it can connect to the MQTT broker
  4. Check whether an environment is linked via ``~/.cyberwave/environment.json``

The config directory defaults to ``~/.cyberwave`` on all platforms
(under the invoking user's home, even when running via ``sudo``).
It can be overridden with the ``CYBERWAVE_EDGE_CONFIG_DIR`` environment variable.
Legacy installs using ``/etc/cyberwave`` are migrated automatically.

This module exposes each check individually (for the ``status`` command)
and a single ``run_startup_checks()`` orchestrator for the boot path.
"""

import errno
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import platform
import re
import shlex
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from cyberwave import Cyberwave
from cyberwave.edge.platform import is_usbip_server_running as _is_usbip_server_running
from cyberwave.fingerprint import generate_fingerprint
from rich.console import Console

# Module-level is safe: docker_helpers is stdlib-only, so this cannot
# reintroduce the cycle the bottom-of-file relative imports exist to break.
# Re-exported because DRIVER_CONTAINER_PREFIX was defined here historically and
# other modules still read it off ``startup``.
from . import (
    blocks,
    driver_activation,
    driver_update_state,
    driver_updates,
    health_gating,
    remote_access,
)
from ._clock import now_monotonic
from .docker_helpers import DRIVER_CONTAINER_PREFIX as DRIVER_CONTAINER_PREFIX
from .docker_helpers import driver_container_name, parse_docker_timestamp_ns

# Graceful fallback for edge-cores paired with an older SDK wheel that
# predates ``read_host_power_draw`` — matches the pattern in
# ``resource_monitor.py`` for the other host-metric readers.
try:
    from cyberwave.edge.host_metrics import (
        read_host_power_draw as _read_host_power_draw,
    )
except ImportError:  # pragma: no cover - defensive

    def _read_host_power_draw():  # type: ignore[misc]
        return None


from . import __version__ as PACKAGE_EDGE_CORE_VERSION
from .jetson_power import (
    JETSON_NVP_MODEL_ENV,
    configure_jetson_nvpmodel,
    resolve_jetson_nvpmodel_request,
)
from .utils import (
    EDGE_CORE_RESTART_PHASE_COMPLETED,
    EDGE_CORE_RESTART_PHASE_FAILED,
    EDGE_CORE_RESTART_PHASE_IN_PROGRESS,
    PROTECTED_CONFIG_JSON_FILES,
    DriverStartingAlertContext,
    EdgeCoreRestartAlertContext,
    WorkerStartingAlertContext,
    atomic_write_text,
    is_driver_twin_json_file,
    resolve_active_alerts_for_twin,
)
from .zenoh_config import (
    ZenohConfig,
    build_zenoh_env_vars,
    log_zenoh_diagnostics,
    start_zenoh_router,
    stop_zenoh_router,
)


def _resolve_sudo_user_home() -> Optional[Path]:
    """Return invoking user's home when running via sudo (best effort)."""
    sudo_user = os.getenv("SUDO_USER", "").strip()
    if not sudo_user:
        return None

    try:
        import pwd

        home = pwd.getpwnam(sudo_user).pw_dir
    except Exception:
        return None
    if not home:
        return None
    return Path(home)


def _resolve_default_config_dir() -> Path:
    """Return default edge config directory for this platform.

    All platforms now resolve to ``~/.cyberwave`` (under the invoking
    user's home, even when running via ``sudo``).  The legacy Linux
    path ``/etc/cyberwave`` is handled by migration.
    """
    sudo_home = _resolve_sudo_user_home()
    base_home = sudo_home or Path.home()
    return base_home / ".cyberwave"


def _resolve_config_dir() -> Path:
    """Resolve config dir honoring explicit environment override first."""
    override = os.getenv("CYBERWAVE_EDGE_CONFIG_DIR", "").strip()
    if override:
        return Path(override)
    return _resolve_default_config_dir()


_LEGACY_SYSTEM_CONFIG_DIR = Path("/etc/cyberwave")


def _migrate_legacy_config(config_dir: Path) -> None:
    """Best-effort migration from legacy /etc/cyberwave to user config dir.

    Older versions stored config under ``/etc/cyberwave`` on Linux (and
    briefly on macOS).  Now all platforms use ``~/.cyberwave``.  This
    copies JSON files from the legacy path so users don't lose their
    configuration after an upgrade.  Existing files are never overwritten.
    """
    if os.getenv("CYBERWAVE_EDGE_CONFIG_DIR", "").strip():
        return
    if config_dir == _LEGACY_SYSTEM_CONFIG_DIR:
        return
    if not _LEGACY_SYSTEM_CONFIG_DIR.exists():
        return

    try:
        config_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return

    bootstrap_logger = logging.getLogger(__name__)
    copied_files = 0
    for json_file in _LEGACY_SYSTEM_CONFIG_DIR.glob("*.json"):
        if not json_file.is_file():
            continue
        target_file = config_dir / json_file.name
        if target_file.exists():
            continue
        try:
            shutil.copy2(json_file, target_file)
            if os.name != "nt":
                os.chmod(target_file, 0o600)
            copied_files += 1
        except OSError:
            continue
    if copied_files:
        bootstrap_logger.info(
            "Migrated %d legacy edge config file(s) from %s to %s",
            copied_files,
            _LEGACY_SYSTEM_CONFIG_DIR,
            config_dir,
        )


def _bootstrap_runtime_env_vars() -> None:
    """Load persisted runtime env vars into process env for child imports."""
    if os.name != "nt":
        os.umask(0o077)
    config_dir = _resolve_config_dir()
    _migrate_legacy_config(config_dir)
    credentials_file = config_dir / "credentials.json"
    try:
        if not credentials_file.exists():
            return
        with open(credentials_file) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return

    if not isinstance(data, dict):
        return

    envs: dict[str, str] = {}
    raw_envs = data.get("envs")
    if isinstance(raw_envs, dict):
        for key, value in raw_envs.items():
            if isinstance(key, str) and isinstance(value, str) and value.strip():
                envs[key] = value.strip()

    for key, value in envs.items():
        os.environ.setdefault(key, value)


_bootstrap_runtime_env_vars()

logger = logging.getLogger(__name__)
_edge_log_level_name = os.getenv("CYBERWAVE_EDGE_LOG_LEVEL", "info").strip().upper()
logger.setLevel(getattr(logging, _edge_log_level_name, logging.INFO))
console = Console()


def _resolve_package_version(package_name: str, fallback: str | None = None) -> str | None:
    """Resolve an installed package version with an optional fallback."""
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return fallback
    except Exception:
        return fallback


try:
    from cyberwave import __version__ as PACKAGE_CYBERWAVE_SDK_VERSION
except Exception:
    PACKAGE_CYBERWAVE_SDK_VERSION = None


EDGE_CORE_VERSION = _resolve_package_version(
    "cyberwave-edge-core",
    fallback=PACKAGE_EDGE_CORE_VERSION,
)
CYBERWAVE_SDK_VERSION = _resolve_package_version(
    "cyberwave",
    fallback=PACKAGE_CYBERWAVE_SDK_VERSION,
)

# Re-exported from driver_logs for backward compat and in-module use.
from .driver_logs import (  # noqa: E402
    _CONTAINER_LOG_LAST_SEEN,
    _CONTAINER_LOG_THREADS,
    _build_driver_log_payload,  # noqa: F401 — re-export consumed by tests
    _DockerPullProgress,
    _log_and_publish_driver_message,  # noqa: F401 — re-export consumed by tests
    _pull_docker_image_with_progress,
    _pull_docker_image_with_progress_multi,
    _PullDeliveryContext,
    _stream_container_logs,
    reconcile_driver_log_streams,
)

# Map container names to twin UUIDs so log threads can publish telemetry.
_CONTAINER_TWIN_MAP: dict[str, str] = {}

# Containers whose relaunch this process refused only on their restart floor;
# revival brings them back even when they are declared ``restart: "no"``.
_RESTART_FLOOR_DEFERRED: set[str] = set()

_CONTAINER_RESTART_POLICY: dict[str, str] = {}

# Shared MQTT client for publishing driver log telemetry.
_shared_mqtt_client: Optional[Any] = None
_shared_mqtt_lock = threading.Lock()

# Module-level shutdown event; set by SIGTERM handler or KeyboardInterrupt
# in main.py to signal run_runtime_loop to stop.
shutdown_event = threading.Event()

# Track which token/path combination has already been announced to avoid
# repeated "Loaded token ..." info logs during steady-state polling.
_last_logged_token_signature: Optional[str] = None
_token_log_lock = threading.Lock()

# ---- constants ---------------------------------------------------------------

# Edge config directory. The systemd unit sets CYBERWAVE_EDGE_CONFIG_DIR on
# Linux. For manual invocation, defaults to ~/.cyberwave on all platforms.
CONFIG_DIR = _resolve_config_dir()
CREDENTIALS_FILE = CONFIG_DIR / "credentials.json"
FINGERPRINT_FILE = CONFIG_DIR / "fingerprint.json"
ENVIRONMENT_FILE = CONFIG_DIR / "environment.json"
EDGE_JSON_FILE = CONFIG_DIR / "edge.json"
DEFAULT_API_URL = "https://api.cyberwave.com"
DEFAULT_ENVIRONMENT = "production"
LOG_FOLLOWER_RECONCILE_INTERVAL_SECONDS = 15.0
EDGE_COMMAND_RESTART = "restart_edge_core"
DRIVER_RESTART_LOOP_THRESHOLD = int(os.getenv("CYBERWAVE_DRIVER_RESTART_LOOP_THRESHOLD", "4"))
DRIVER_RESTART_LOOP_WINDOW_SECONDS = float(
    os.getenv("CYBERWAVE_DRIVER_RESTART_LOOP_WINDOW_SECONDS", "60")
)

CONTAINER_PRUNE_INTERVAL_SECONDS = float(
    os.getenv("CYBERWAVE_CONTAINER_PRUNE_INTERVAL_SECONDS", "1800")  # 30 minutes
)
IMAGE_PRUNE_INTERVAL_SECONDS = float(
    os.getenv("CYBERWAVE_IMAGE_PRUNE_INTERVAL_SECONDS", "10800")  # 3 hours
)
VOLUME_PRUNE_INTERVAL_SECONDS = float(
    os.getenv("CYBERWAVE_VOLUME_PRUNE_INTERVAL_SECONDS", "10800")  # 3 hours
)
# Data-root usage at which an SD-card host stops deferring cleanup for
# flash-wear reasons. See ``_is_periodic_docker_cleanup_disabled``.
SD_CARD_CLEANUP_USAGE_PERCENT = float(
    os.getenv("CYBERWAVE_SD_CARD_CLEANUP_USAGE_PERCENT", "80")
)


def resolve_config_owner_uid_gid(config_dir: "Path | None" = None) -> "tuple[int, int] | None":
    """Return the ``(uid, gid)`` that should own files inside *config_dir*.

    Used to repair ownership when edge-core runs as root — either via
    ``sudo`` (where ``SUDO_UID`` is set) or via ``systemd`` (where it is
    not).  Resolution order:

    1. If ``SUDO_UID`` is present, use it (falling back to ``SUDO_UID``
       for the gid when ``SUDO_GID`` is absent).  Matches the previous
       ``sudo``-only behavior exactly.
    2. Otherwise, look at the owner of ``config_dir.parent`` (e.g.
       ``/home/alice`` for ``/home/alice/.cyberwave``).  When that
       directory is owned by a non-root user, return its uid/gid.  This
       is the systemd-case fallback: the unit file bakes in
       ``CYBERWAVE_EDGE_CONFIG_DIR=/home/<user>/.cyberwave`` at install
       time, so the home-directory owner is the user we want to chown to.

    Returns ``None`` when the process is not root on Linux or when no
    sensible non-root owner can be determined.
    """
    if platform.system() != "Linux" or os.getuid() != 0:
        return None

    sudo_uid = os.environ.get("SUDO_UID", "").strip()
    if sudo_uid:
        sudo_gid = os.environ.get("SUDO_GID", "").strip()
        try:
            uid = int(sudo_uid)
            gid = int(sudo_gid) if sudo_gid else uid
        except ValueError:
            return None
        return uid, gid

    cfg = config_dir if config_dir is not None else CONFIG_DIR
    try:
        st = cfg.parent.stat()
    except OSError:
        return None
    if st.st_uid == 0:
        return None
    return st.st_uid, st.st_gid

DEFAULT_DRIVER_TROUBLESHOOTING_URL = "https://docs.cyberwave.com"
DRIVER_TROUBLESHOOTING_URL = (
    os.getenv("CYBERWAVE_DRIVER_TROUBLESHOOTING_URL", DEFAULT_DRIVER_TROUBLESHOOTING_URL).strip()
    or DEFAULT_DRIVER_TROUBLESHOOTING_URL
)
_EDGE_COMMAND_SUBSCRIBED = False
_EDGE_COMMAND_SUBSCRIPTION_LOCK = threading.Lock()
_EDGE_RESTART_LOCK = threading.Lock()
_EDGE_RESTART_IN_PROGRESS = False


def _edge_core_restart_in_progress() -> bool:
    """Thread-safe read of the edge-core restart flag.

    Used by the worker health monitor's ``expected_running_probe`` to
    suppress the spontaneous-exit warning while a restart is tearing
    the worker container down and bringing it back. Read under the
    lock so the watcher doesn't race with the start/end transitions
    in :func:`_run_edge_core_restart_worker`.
    """
    with _EDGE_RESTART_LOCK:
        return _EDGE_RESTART_IN_PROGRESS


# Twins whose drivers a staged update is switching right now. Revival, the settings
# reconciler and an edge-core restart all start the same containers, so each leaves
# these alone (or, for a restart, waits) until the switch has finished or been rolled back.
_ACTIVATION_CONDITION = threading.Condition()
_ACTIVATING_TWINS: set[str] = set()
# Twins the runtime loop is starting containers for right now (driver revival, a settings
# restart), with a count each. An activation of such a twin is refused until they are up, as
# they are refused while it runs: the claim has to hold in both directions.
_LAUNCHING_TWINS: dict[str, int] = {}


def begin_loop_launch(twin_uuids: Iterable[str]) -> bool:
    """Claim *twin_uuids* for a launch from the runtime loop; False if one is being activated."""
    twins = {twin for twin in twin_uuids if twin}
    with _ACTIVATION_CONDITION:
        if twins & _ACTIVATING_TWINS:
            return False
        for twin in twins:
            _LAUNCHING_TWINS[twin] = _LAUNCHING_TWINS.get(twin, 0) + 1
        return True


def end_loop_launch(twin_uuids: Iterable[str]) -> None:
    with _ACTIVATION_CONDITION:
        for twin in {twin for twin in twin_uuids if twin}:
            if _LAUNCHING_TWINS.get(twin, 0) <= 1:
                _LAUNCHING_TWINS.pop(twin, None)
            else:
                _LAUNCHING_TWINS[twin] -= 1


def begin_driver_activation(twin_uuid: str) -> bool:
    """Claim *twin_uuid* for an activation; False when it, or the whole edge, is busy.

    Refused while an edge-core restart or a camera-drift restart is running, while this twin
    is already being activated, and while the runtime loop is starting its containers.
    Release it with :func:`end_driver_activation`.
    """
    with _ACTIVATION_CONDITION:
        with _CAMERA_DRIFT_RESTART_LOCK:
            drift_restart = _CAMERA_DRIFT_RESTART_IN_PROGRESS
        if (
            twin_uuid in _ACTIVATING_TWINS
            or twin_uuid in _LAUNCHING_TWINS
            or drift_restart
            or _edge_core_restart_in_progress()
        ):
            return False
        _ACTIVATING_TWINS.add(twin_uuid)
        return True


def end_driver_activation(twin_uuid: str) -> None:
    with _ACTIVATION_CONDITION:
        _ACTIVATING_TWINS.discard(twin_uuid)
        _ACTIVATION_CONDITION.notify_all()


def driver_activation_in_progress(twin_uuid: Optional[str] = None) -> bool:
    """Whether *twin_uuid* (or, with None, any twin) is being activated."""
    with _ACTIVATION_CONDITION:
        return bool(_ACTIVATING_TWINS) if twin_uuid is None else twin_uuid in _ACTIVATING_TWINS


def wait_for_driver_activations(timeout: float) -> bool:
    """Block until no activation is running; False if *timeout* seconds passed first.

    A restart sets its own flag first, which stops new activations from starting, so
    this only has to outwait the ones already under way.
    """
    with _ACTIVATION_CONDITION:
        return _ACTIVATION_CONDITION.wait_for(lambda: not _ACTIVATING_TWINS, timeout)


#: How long a restart waits for an activation in flight before it goes ahead regardless.
ACTIVATION_WAIT_BEFORE_RESTART_SECONDS = 600.0


# Shared handle to the watcher's monitored ``WorkerManager``.
#
# ``_reconcile_worker_watcher`` creates the manager + attaches the
# health monitor on its first run and registers the instance here.
# ``reconcile_worker_lifecycle`` (and any other deliberate-stop path
# that runs after the watcher has booted) reuses it so a ``.stop()``
# call fires ``record_stop()`` on the monitor and the next health
# check doesn't false-positive on a deliberate deactivation.
#
# ``None`` until the runtime loop's first ``_reconcile_worker_watcher``
# tick. Callers that may run before then (MQTT command handlers on
# cold boot) fall back to a fresh, monitor-less ``WorkerManager`` —
# the ``expected_running_probe`` keeps that leg covered as a safety net.
_MONITORED_WORKER_MANAGER_LOCK = threading.Lock()
_MONITORED_WORKER_MANAGER: Optional[Any] = None


def _set_monitored_worker_manager(manager: Optional[Any]) -> None:
    """Register the watcher's monitored ``WorkerManager`` for reuse."""
    global _MONITORED_WORKER_MANAGER
    with _MONITORED_WORKER_MANAGER_LOCK:
        _MONITORED_WORKER_MANAGER = manager


def _get_monitored_worker_manager() -> Optional[Any]:
    """Return the registered monitored ``WorkerManager``, if any."""
    with _MONITORED_WORKER_MANAGER_LOCK:
        return _MONITORED_WORKER_MANAGER


_ACTIVE_WORKER_WATCHER_LOCK = threading.Lock()
_ACTIVE_WORKER_WATCHER: Optional[Any] = None


def _set_active_worker_watcher(watcher: Optional[Any]) -> None:
    global _ACTIVE_WORKER_WATCHER
    with _ACTIVE_WORKER_WATCHER_LOCK:
        _ACTIVE_WORKER_WATCHER = watcher


def _get_active_worker_watcher() -> Optional[Any]:
    with _ACTIVE_WORKER_WATCHER_LOCK:
        return _ACTIVE_WORKER_WATCHER


_HANDLED_EDGE_COMMAND_REQUEST_IDS: deque[str] = deque(maxlen=1024)
_EDGE_COMMAND_HANDLERS: dict[str, Callable[[dict[str, Any]], None]] = {}
# Guards "seen this request_id?" then "record it": MQTT and the keepalive thread both land here.
_EDGE_COMMAND_DEDUPE_LOCK = threading.Lock()
# Twin UUIDs whose ``cyberwave/twin/{uuid}/command`` topic is currently
# subscribed. Tracked as a set rather than a boolean so that twins paired
# *after* edge-core started are picked up automatically and twins that get
# unpaired stop being listened to (CYB-1766 follow-up).
_SUBSCRIBED_TWIN_COMMAND_UUIDS: set[str] = set()
_TWIN_COMMAND_SUBSCRIPTION_LOCK = threading.Lock()
TWIN_COMMAND_SYNC_WORKFLOWS = "sync_workflows"
TWIN_COMMAND_REMOVE_WORKFLOW_WORKER = "remove_workflow_worker"
# Bounded dedupe for every twin command carrying a ``request_id``
# (``sync_workflows`` and ``remove_workflow_worker``). FIFO eviction;
# ``in`` is O(n=1024). At human cadence 1024 entries cover many hours
# of lifecycle events.
_HANDLED_TWIN_COMMAND_REQUEST_IDS: deque[str] = deque(maxlen=1024)
# ``remove_workflow_worker`` filenames: ``wf_`` + 1-32 hex + ``.py``.
# Covers both 8-char legacy and 12-char assembler outputs; rejects
# path separators and traversal implicitly.
_REMOVE_WORKER_FILENAME_RE = re.compile(r"^wf_[a-f0-9]{1,32}\.py$")
_TWIN_FILE_CHECKSUMS: dict[str, str] = {}
_TWIN_JSON_LAST_GOOD: dict[str, str] = {}
_TWIN_JSON_REPAIR_WARNED: set[str] = set()
_CONTAINER_LAST_RESTART_COUNT: dict[str, int] = {}
_CONTAINER_RESTART_HISTORY: dict[str, deque[float]] = {}
_EDGE_HEALTH_CHECK: Optional[Any] = None
_EDGE_HEALTH_CHECK_LOCK = threading.Lock()

# Resolved once per process at first use; shared by all container launches.
_ZENOH_CONFIG: Optional[ZenohConfig] = None
_ZENOH_CONFIG_LOCK = threading.Lock()
_TWIN_UPDATE_ALLOWED_FIELDS = frozenset(
    {
        "name",
        "description",
        "position_x",
        "position_y",
        "position_z",
        "rotation_w",
        "rotation_x",
        "rotation_y",
        "rotation_z",
        "scale_x",
        "scale_y",
        "scale_z",
        "kinematics_override",
        "joint_calibration",
        "metadata",
        "controller_policy_uuid",
        "attach_to_twin_uuid",
        "attach_to_link",
        "attach_offset_x",
        "attach_offset_y",
        "attach_offset_z",
        "attach_offset_rotation_w",
        "attach_offset_rotation_x",
        "attach_offset_rotation_y",
        "attach_offset_rotation_z",
        "fixed_base",
    }
)

# Sensor types that require camera device selection (RGB cameras)
RGB_SENSOR_TYPES = frozenset({"rgb", "camera", "rgb_camera", "rgbd"})
EDGE_HEALTH_PUBLISH_INTERVAL_SECONDS = max(
    1,
    int(os.getenv("CYBERWAVE_EDGE_HEALTH_PUBLISH_INTERVAL_SECONDS", "5")),
)


def _twin_has_rgb_sensor(asset: Any) -> bool:
    """Return True if the asset has an RGB sensor (camera).

    Checks universal_schema.sensors, metadata.capabilities.sensors, or
    registry_id for known camera assets.
    """
    return len(_get_device_requiring_sensor_ids(asset)) > 0


def _get_asset_registry_id(asset: Any) -> str:
    """Return normalized asset registry id or an empty string."""
    metadata = getattr(asset, "metadata", None) or {}
    registry_id = getattr(asset, "registry_id", None)
    if not registry_id and isinstance(metadata, dict):
        registry_id = metadata.get("registry_id")
    return str(registry_id).strip() if registry_id else ""


def _get_device_requiring_sensor_ids(asset: Any) -> list[str]:
    """Return sensor IDs that require a device port (e.g. /dev/video0).

    Sensors with type in RGB_SENSOR_TYPES need a port in metadata.sensors_devices.
    Uses "id" from schema if present, else "sensor_0", "sensor_1", etc.
    """
    sensor_ids: list[str] = []
    schema = None
    metadata = getattr(asset, "metadata", None) or {}
    if isinstance(metadata, dict):
        schema = metadata.get("universal_schema")
    if not schema:
        schema = getattr(asset, "universal_schema", None)
    if schema and isinstance(schema, dict):
        sensors = schema.get("sensors", [])
        if isinstance(sensors, list):
            for i, s in enumerate(sensors):
                if isinstance(s, dict) and (s.get("type") or "").lower() in RGB_SENSOR_TYPES:
                    sid = s.get("id") or f"sensor_{i}"
                    sensor_ids.append(str(sid))

    # Fallback: check capabilities.sensors from metadata
    if not sensor_ids:
        caps = metadata.get("capabilities", {}) if isinstance(metadata, dict) else {}
        if isinstance(caps, dict):
            sensors = caps.get("sensors", [])
            if isinstance(sensors, list):
                for i, s in enumerate(sensors):
                    if isinstance(s, dict) and (s.get("type") or "").lower() in RGB_SENSOR_TYPES:
                        sid = s.get("id") or f"sensor_{i}"
                        sensor_ids.append(str(sid))

    # Fallback: known camera registry IDs - assume single "camera" sensor
    if not sensor_ids:
        rid = _get_asset_registry_id(asset).lower()
        if "standard-cam" in rid or "realsense" in rid or "camera" in rid:
            sensor_ids.append("camera")

    return sensor_ids


def _get_unassigned_sensor_ids(twin_metadata: dict, sensor_ids: list[str]) -> list[str]:
    """Return sensor IDs that need a device port but have none in metadata.sensors_devices."""
    sensors_devices = twin_metadata.get("sensors_devices") or {}
    if not isinstance(sensors_devices, dict):
        return list(sensor_ids)
    unassigned: list[str] = []
    for sid in sensor_ids:
        port = sensors_devices.get(sid)
        if not port or not str(port).strip():
            unassigned.append(sid)
    return unassigned


def _check_and_alert_sensors_devices(
    twin_uuid: str, twin_name: str, asset: Any, twin_metadata: dict
) -> None:
    """If twin has device-requiring sensors but any lack a port in sensors_devices, send alert."""
    sensor_ids = _get_device_requiring_sensor_ids(asset)
    if not sensor_ids:
        return
    unassigned = _get_unassigned_sensor_ids(twin_metadata, sensor_ids)
    if unassigned:
        _send_alert_for_twin(
            twin_uuid,
            "Sensor device not assigned",
            f"Twin '{twin_name}' has sensors requiring device ports but no port is assigned "
            f"for: {', '.join(unassigned)}. Set metadata.sensors_devices (e.g. "
            '{{"camera": "/dev/video0"}}) via the frontend.',
            "sensors_devices",
            severity="warning",
        )


def _resolve_macos_camera_bridge_candidates(asset: Any, twin_metadata: dict[str, Any]) -> list[str]:
    """Resolve macOS camera bridge candidates for default metadata flows.

    This keeps Linux-oriented camera drivers transparent on macOS by providing
    default ``/dev/video*`` targets for the bridge command even when driver
    metadata has no explicit ``--device`` params.
    """
    candidate_devices: list[str] = []
    sensor_ids = _get_device_requiring_sensor_ids(asset)

    sensors_devices = twin_metadata.get("sensors_devices")
    if isinstance(sensors_devices, dict):
        for sensor_id in sensor_ids:
            value = sensors_devices.get(sensor_id)
            if isinstance(value, str) and value.strip().startswith("/dev/video"):
                candidate_devices.append(value.strip())

    video_device = twin_metadata.get("video_device")
    if isinstance(video_device, str) and video_device.strip().startswith("/dev/video"):
        candidate_devices.append(video_device.strip())

    if not candidate_devices and sensor_ids:
        candidate_devices.append("/dev/video0")

    return list(dict.fromkeys(candidate_devices))


def write_or_update_edge_json_file(edge_data: dict) -> bool:
    """Write the edge API record to ``edge.json`` atomically.

    Callers are expected to pass a plain-dict representation (e.g. from
    ``json.loads(edge.to_json())``) so all values are already JSON-serializable.

    Written with mode ``0o644`` (world-readable) because edge.json contains no
    secrets — only the edge UUID, hostname, platform, and metadata like camera
    selection.  This matters when edge-core runs as root (systemd) but the
    invoking user later reads the file via the CLI or worker container: a
    restrictive ``0o600`` owned by root would make reads silently fail and
    cause camera config to fall back to stale values.

    Returns True on success.
    """
    try:
        atomic_write_text(EDGE_JSON_FILE, json.dumps(edge_data, indent=2) + "\n", mode=0o644)
        return True
    except Exception as exc:
        logger.warning("Could not write edge.json: %s", exc)
        return False


def _read_edge_json() -> Optional[dict]:
    """Return the cached edge API record from ``edge.json``, or ``None``."""
    if not EDGE_JSON_FILE.exists():
        return None
    try:
        with open(EDGE_JSON_FILE) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        logger.debug("Could not read edge.json")
        return None


def _read_cameras_config() -> Optional[dict]:
    """Return the camera config dict, preferring ``edge.json`` over ``cameras.json``.

    A twin only in ``cameras.json``'s ``twin_to_device`` keeps that entry; otherwise a network
    camera whose URL never reached the backend falls back to the global USB ``selected_device``.
    """
    local = _read_cameras_json()
    edge_data = _read_edge_json()
    if edge_data:
        cameras = (edge_data.get("metadata") or {}).get("cameras")
        if isinstance(cameras, dict) and cameras:
            local_map = local.get("twin_to_device") if isinstance(local, dict) else None
            edge_map = cameras.get("twin_to_device")
            edge_map = edge_map if isinstance(edge_map, dict) else {}
            if isinstance(local_map, dict):
                missing = {k: v for k, v in local_map.items() if k not in edge_map}
                if missing:
                    return {**cameras, "twin_to_device": {**edge_map, **missing}}
            return cameras
    return local


def _read_cameras_json() -> Optional[dict]:
    """Return the CLI's local ``cameras.json``, or ``None``."""
    cameras_file = CONFIG_DIR / "cameras.json"
    if not cameras_file.exists():
        return None
    try:
        with open(cameras_file) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        logger.debug("Could not read cameras.json")
        return None


def _coerce_video_index(value: Any) -> Optional[int]:
    """Best-effort conversion of a stored video index to ``int``."""
    if value is None:
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _load_audio_streams_json() -> dict[str, Any]:
    """Load ``audio_streams.json`` from the edge config directory."""
    streams_file = CONFIG_DIR / "audio_streams.json"
    if not streams_file.exists():
        return {}
    try:
        with open(streams_file) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        logger.debug("Could not read audio_streams.json")
        return {}
    return data if isinstance(data, dict) else {}


def _load_audio_stream_url_for_twin(twin_uuid: Optional[str]) -> Optional[str]:
    """Return the host PCM bridge URL assigned to *twin_uuid* on macOS, if any."""
    if not twin_uuid:
        return None
    mapping = _load_audio_streams_json().get("twin_to_stream_url") or {}
    url = mapping.get(str(twin_uuid))
    if isinstance(url, str) and url.strip():
        return url.strip()
    return None


def _load_audio_playback_url_for_twin(twin_uuid: Optional[str]) -> Optional[str]:
    """Return the host PCM playback sink URL assigned to *twin_uuid* on macOS, if any."""
    if not twin_uuid:
        return None
    mapping = _load_audio_streams_json().get("twin_to_playback_url") or {}
    url = mapping.get(str(twin_uuid))
    if isinstance(url, str) and url.strip():
        return url.strip()
    return None


def _load_audio_stream_capture_settings() -> tuple[Optional[int], Optional[int]]:
    """Return ``(capture_sample_rate, channels)`` from ``audio_streams.json``, if set."""
    data = _load_audio_streams_json()
    sample_rate: Optional[int] = None
    channels: Optional[int] = None
    try:
        if data.get("capture_sample_rate") is not None:
            sample_rate = int(data["capture_sample_rate"])
    except (TypeError, ValueError):
        sample_rate = None
    try:
        if data.get("channels") is not None:
            parsed = int(data["channels"])
            if parsed in {1, 2}:
                channels = parsed
    except (TypeError, ValueError):
        channels = None
    return sample_rate, channels


_MACOS_DOCKER_BRIDGE_HOST = "host.docker.internal"
_MACOS_CAPTURE_BRIDGE_PORT_START = 8101
_MACOS_CAPTURE_BRIDGE_PORT_END = 8110
_MACOS_PLAYBACK_BRIDGE_PORT_START = 8201
_MACOS_PLAYBACK_BRIDGE_PORT_END = 8210


def _probe_macos_host_tcp_port(host: str, port: int, *, timeout: float = 0.35) -> bool:
    import socket

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _probe_macos_bridge_url(
    *,
    port_start: int,
    port_end: int,
    docker_host: str = _MACOS_DOCKER_BRIDGE_HOST,
    probe_host: str = "127.0.0.1",
) -> Optional[str]:
    """Return an HTTP bridge URL when a host listener is reachable on localhost."""
    for port in range(port_start, port_end + 1):
        if _probe_macos_host_tcp_port(probe_host, port):
            return f"http://{docker_host}:{port}"
    return None


def _probe_macos_capture_bridge_url() -> Optional[str]:
    return _probe_macos_bridge_url(
        port_start=_MACOS_CAPTURE_BRIDGE_PORT_START,
        port_end=_MACOS_CAPTURE_BRIDGE_PORT_END,
    )


def _probe_macos_playback_bridge_url() -> Optional[str]:
    return _probe_macos_bridge_url(
        port_start=_MACOS_PLAYBACK_BRIDGE_PORT_START,
        port_end=_MACOS_PLAYBACK_BRIDGE_PORT_END,
    )


def _load_audio_playback_settings() -> tuple[Optional[int], Optional[int]]:
    """Return ``(playback_sample_rate, channels)`` from ``audio_streams.json``, if set."""
    data = _load_audio_streams_json()
    sample_rate: Optional[int] = None
    channels: Optional[int] = None
    for key in ("playback_sample_rate", "capture_sample_rate"):
        if sample_rate is None and data.get(key) is not None:
            try:
                sample_rate = int(data[key])
            except (TypeError, ValueError):
                sample_rate = None
    try:
        if data.get("channels") is not None:
            parsed = int(data["channels"])
            if parsed in {1, 2}:
                channels = parsed
    except (TypeError, ValueError):
        channels = None
    return sample_rate, channels


def _is_generic_microphone_driver_image(image: str) -> bool:
    lowered = image.lower()
    return "generic-microphone" in lowered or "microphone-driver" in lowered


def _is_camera_driver_image(image: str) -> bool:
    lowered = image.lower()
    return "camera-driver" in lowered or "camera_driver" in lowered


def _is_generic_speaker_driver_image(image: str) -> bool:
    lowered = image.lower()
    return "generic-speaker" in lowered or "speaker-driver" in lowered


def _is_linux_alsa_audio_driver_image(image: str) -> bool:
    return _is_generic_microphone_driver_image(image) or _is_generic_speaker_driver_image(
        image
    )


def _is_generic_webcam_driver_image(image: str) -> bool:
    return "webcam" in image.lower()


def _is_sensor_driver_image(image: str) -> bool:
    return (
        _is_camera_driver_image(image)
        or _is_linux_alsa_audio_driver_image(image)
        or _is_generic_webcam_driver_image(image)
    )


def _ensure_linux_microphone_docker_params(image: str, params: list[str]) -> list[str]:
    """Append ALSA passthrough for generic audio drivers on Linux.

    Uses a live ``/dev/snd`` bind mount plus an ALSA cgroup rule so USB audio
    devices plugged in after the container starts remain visible to PortAudio.
    A static ``--device /dev/snd`` snapshot only reflects devices present at
    container creation time.
    """
    if platform.system() != "Linux" or not _is_linux_alsa_audio_driver_image(image):
        return params

    from .docker_args import (
        _LINUX_ALSA_DEVICE_CGROUP_RULE,
        _docker_params_include_alsa_cgroup_rule,
        _docker_params_include_snd_volume,
        _strip_snd_device_mappings,
    )

    updated = _strip_snd_device_mappings(list(params))
    if not _docker_params_include_snd_volume(updated):
        updated.extend(["-v", "/dev/snd:/dev/snd"])
    if not _docker_params_include_alsa_cgroup_rule(updated):
        updated.extend(["--device-cgroup-rule", _LINUX_ALSA_DEVICE_CGROUP_RULE])

    has_audio_group = False
    idx = 0
    while idx < len(updated):
        token = updated[idx]
        if token == "--group-add" and idx + 1 < len(updated):
            if updated[idx + 1] == "audio":
                has_audio_group = True
            idx += 2
            continue
        if token == "--group-add=audio":
            has_audio_group = True
        idx += 1
    if not has_audio_group:
        updated.extend(["--group-add", "audio"])
    return updated


def _ensure_linux_camera_docker_params(
    image: str, params: list[str], video_device: Optional[str] = None
) -> list[str]:
    """Mount the host's ``/dev/v4l`` read-only for camera images and for a *video_device* under it."""
    from .docker_args import (
        _docker_params_include_v4l_volume,
        _extract_docker_volume_mappings,
        _is_v4l_device_path,
    )

    if platform.system() != "Linux" or not os.path.isdir("/dev/v4l"):
        return params
    if _is_camera_driver_image(image):
        mounted = _docker_params_include_v4l_volume(params)
    elif video_device and _is_v4l_device_path(video_device):
        mounted = any(
            host.rstrip("/") == container.rstrip("/")
            and video_device.startswith(container.rstrip("/") + "/")
            for host, container in _extract_docker_volume_mappings(params)
        )
    else:
        return params
    return params if mounted else [*params, "-v", "/dev/v4l:/dev/v4l:ro"]


def _load_camera_stream_urls_for_twins(twin_uuids: list[str]) -> dict[str, str]:
    """Return valid macOS MJPEG stream URLs for the requested twin UUIDs.

    Reads ``~/.cyberwave/camera_streams.json`` (written by the CLI installer
    when multiple camera twins are mapped to different AVFoundation cameras).
    Missing, malformed, and non-string entries are ignored.
    """
    normalized = (str(uuid).strip() for uuid in twin_uuids)
    requested = list(dict.fromkeys(uuid for uuid in normalized if uuid))
    if not requested:
        return {}
    streams_file = CONFIG_DIR / "camera_streams.json"
    if not streams_file.exists():
        return {}
    try:
        with open(streams_file) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        logger.debug("Could not read camera_streams.json")
        return {}
    if not isinstance(data, dict):
        return {}
    mapping = data.get("twin_to_stream_url") or {}
    if not isinstance(mapping, dict):
        return {}
    urls: dict[str, str] = {}
    for twin_uuid in requested:
        url = mapping.get(twin_uuid)
        if isinstance(url, str) and url.strip():
            urls[twin_uuid] = url.strip()
    return urls


def _load_camera_stream_url_for_twin(twin_uuid: Optional[str]) -> Optional[str]:
    """Return the MJPEG stream URL assigned to *twin_uuid* on macOS, if any."""
    if not twin_uuid:
        return None
    return _load_camera_stream_urls_for_twins([str(twin_uuid)]).get(str(twin_uuid))


def _load_serial_bridge_ports() -> list[int]:
    """Return the host TCP ports serving USB serial devices on macOS, in order.

    Reads ``~/.cyberwave/serial_bridges.json`` (written by the CLI installer,
    same shape as ``camera_streams.json``). macOS keeps its own CDC driver
    attached to these devices, so USB/IP enumerates them but cannot carry their
    bulk data; the CLI publishes each one as a TCP listener instead and the
    driver container turns the ports back into PTYs.

    Order is significant: it decides which arm becomes ``/dev/ttyACM0``.
    Returns ``[]`` when unconfigured or unreadable, so callers fall back to the
    existing USB/IP path rather than failing to start.
    """
    bridges_file = CONFIG_DIR / "serial_bridges.json"
    if not bridges_file.exists():
        return []
    try:
        with open(bridges_file) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        logger.warning("Could not read serial_bridges.json; ignoring serial bridge config")
        return []
    if not isinstance(data, dict):
        logger.warning(
            "serial_bridges.json must contain an object; ignoring serial bridge config"
        )
        return []

    bridges = data.get("bridges") or []
    if not isinstance(bridges, list):
        logger.warning(
            "serial_bridges.json bridges must contain a list; ignoring serial bridge config"
        )
        return []

    ports: list[int] = []
    for entry in bridges:
        if not isinstance(entry, dict):
            continue
        try:
            port = int(entry.get("port"))
        except (TypeError, ValueError):
            continue
        if port <= 0:
            continue
        # The file is a snapshot from install time with a /dev/cu.* path baked
        # into each wrapper, and macOS callout names encode USB location. Move a
        # device to another port and its wrapper waits forever on a name that
        # never returns, so nothing listens. Without this check a stale entry
        # would still suppress the USB/IP fallback and leave no path at all.
        if not _probe_macos_host_tcp_port("127.0.0.1", port):
            logger.warning(
                "serial_bridges.json lists port %s but nothing is listening; "
                "ignoring it (re-run `cyberwave edge install` if a device moved)",
                port,
            )
            continue
        ports.append(port)
    return ports


# udev's stable-name trees, as published by the CLI into ``twin_to_device``.
_V4L_STABLE_PREFIXES = ("/dev/v4l/by-id/", "/dev/v4l/by-path/")
# Prefix the CLI uses for a hardware serial it could not resolve to a local
# node. A serial is not a video source -- see ``_load_selected_camera_device``.
_SERIAL_SOURCE_PREFIX = "serial:"


def _is_stable_camera_source(value: str) -> bool:
    """True when *value* names one specific camera and must pass through intact.

    Mirrors the camera driver's ``_is_stable_device_identifier`` and the CLI's
    ``_is_stable_camera_device``: a bare index or a ``/dev/...`` node is
    positional and substitutable; anything else -- a ``by-id`` / ``by-path``
    entry, a ``scheme://`` URL, or any other explicit source -- names one
    device.

    This was previously a narrower allow-list (udev trees and URLs only), which
    made the three definitions disagree. A value the CLI accepted as a pin but
    this function rejected was silently replaced by the global
    ``selected_device``, and because the injected env var wins over the twin's
    own ``metadata.video_device`` (the driver entrypoint skips a variable that
    is already set), the twin opened a substitute camera with no prompt and no
    warning. Matching the driver means an unresolvable pin fails loudly in the
    driver, which is what a pin is for.
    """
    candidate = value.strip()
    if not candidate:
        return False
    if candidate.startswith(_V4L_STABLE_PREFIXES):
        return True
    if candidate.startswith("/dev/"):
        return False
    try:
        int(candidate)
    except ValueError:
        return True
    return False


def _load_selected_camera_device(twin_uuid: Optional[str] = None) -> Optional[str]:
    """Read the selected video device from ``cameras.json``.

    When ``twin_uuid`` is provided, first look it up in the optional
    ``twin_to_device`` mapping persisted by the CLI.  Fall back to the global
    ``selected_device`` value for backward compatibility.  Returns the
    ``/dev/video<N>`` path for an index entry, the stored source verbatim for
    a stable one, ``None`` for a ``serial:`` entry (which is not a video
    source at all), or ``None`` when no selection is available.
    """
    data = _read_cameras_config()
    if data is None:
        return None

    if twin_uuid:
        mapping = data.get("twin_to_device") or {}
        raw = mapping.get(str(twin_uuid))
        # The string forms are checked BEFORE ``_coerce_video_index``: a
        # librealsense serial is an all-digit string, so ``int()`` accepts it
        # and the index branch would render ``/dev/video213722070420``.
        if isinstance(raw, str):
            candidate = raw.strip()
            if candidate.startswith(_SERIAL_SOURCE_PREFIX):
                # A serial reaches the driver as
                # ``CYBERWAVE_METADATA_SERIAL_NUMBER``, exported from the twin
                # JSON. Returning None leaves
                # ``CYBERWAVE_METADATA_VIDEO_DEVICE`` unset so the twin's own
                # ``metadata.video_device`` (if any) still applies; inventing a
                # device here would only shadow it and log a spurious
                # "device does not exist inside the container" warning.
                return None
            # A stable source the CLI resolved once -- a ``by-id`` path, a
            # stream URL, or any other explicit source -- must reach the driver
            # verbatim: rendering it as ``/dev/video{N}`` would hand the driver
            # a positional path it is allowed to substitute away from, which is
            # exactly the identity the pin exists to preserve.
            if _is_stable_camera_source(candidate):
                return candidate
        mapped = _coerce_video_index(raw)
        if mapped is not None:
            return f"/dev/video{mapped}"

    selected_index = _coerce_video_index(data.get("selected_device"))
    if selected_index is None:
        return None
    return f"/dev/video{selected_index}"


def _resolve_mqtt_kwargs() -> dict[str, Any]:
    """Derive MQTT connection kwargs from runtime config.

    When the backend base URL is a local or private-network address the MQTT
    broker is assumed to be co-located on the same host at port 1883 (no TLS),
    matching the standard ``local.yml`` Docker Compose layout.  Otherwise the
    persisted ``CYBERWAVE_MQTT_HOST`` value is forwarded.
    """
    import ipaddress
    from urllib.parse import urlparse

    base_url = get_runtime_env_var("CYBERWAVE_BASE_URL", DEFAULT_API_URL) or DEFAULT_API_URL
    parsed = urlparse(base_url)
    hostname = (parsed.hostname or "").lower()

    is_local = hostname in ("localhost", "0.0.0.0")
    if not is_local:
        try:
            is_local = ipaddress.ip_address(hostname).is_private
        except ValueError:
            pass

    if is_local:
        return {"mqtt_host": parsed.hostname, "mqtt_port": 1883}

    mqtt_host = get_runtime_env_var("CYBERWAVE_MQTT_HOST")
    if mqtt_host:
        return {"mqtt_host": mqtt_host}
    return {}


SDK_REQUEST_TIMEOUT_SECONDS = 10.0
# A dead uplink shows up as a connect that never completes; bound it on its own
# so a connect attempt does not spend the whole read budget.
SDK_CONNECT_TIMEOUT_SECONDS = 4.0


def _bounded_sdk_retries() -> Any:
    """urllib3 retries for the SDK pool: one retry of a failed connect, nothing else.

    urllib3's default ``Retry(3)`` retried connects and reads four times over, so
    one call to an unreachable backend took ~40 s. With the default timeouts a
    call now gives up after ~8 s when it cannot connect and ~14 s when the server
    stays silent (18 s at worst, a retried connect followed by a silent server).
    A read timeout is not retried: the server got the request and stayed silent,
    and waiting again would double the bound. A connection dropped before any
    response is retried once, on a fresh connection, for the idempotent methods
    urllib3 retries reads for (never a POST): a pooled keep-alive connection the
    peer or a NAT closed mid-request is not an outage, and failing on it would
    open the cloud breaker. Redirects keep urllib3's default. Name resolution is not
    covered: ``getaddrinfo`` runs under the resolver's own timeout (10 s on the
    Jetson), so a failed lookup is not retried either: the next one right after
    would fail the same way.
    """
    from urllib3.exceptions import MaxRetryError, ReadTimeoutError
    from urllib3.util.retry import Retry

    dns_errors: tuple[type[BaseException], ...]
    try:
        from urllib3.exceptions import NameResolutionError

        dns_errors = (NameResolutionError,)
    except ImportError:  # urllib3 < 2 reports DNS failures as NewConnectionError
        dns_errors = ()

    class _BoundedRetry(Retry):
        def increment(  # type: ignore[no-untyped-def]
            self, method=None, url=None, response=None, error=None, _pool=None, _stacktrace=None
        ):
            if isinstance(error, (*dns_errors, ReadTimeoutError)):
                raise MaxRetryError(_pool, url, error) from error
            return super().increment(method, url, response, error, _pool, _stacktrace)

    return _BoundedRetry(
        total=None,
        connect=1,
        read=1,
        status=0,
        other=0,
        redirect=3,
        respect_retry_after_header=False,
    )


def _bound_sdk_pool_retries(rest_client: Any) -> None:
    """Install :func:`_bounded_sdk_retries` on *rest_client*'s pool manager, once.

    A ``retries`` the SDK configuration set itself is kept.
    """
    pool_manager = getattr(rest_client, "pool_manager", None)
    pool_kw = getattr(pool_manager, "connection_pool_kw", None)
    if not isinstance(pool_kw, dict) or "retries" in pool_kw:
        return
    try:
        pool_kw["retries"] = _bounded_sdk_retries()
    except ImportError:
        return
    # Pools already built keep the default; in-flight requests are unaffected.
    pool_manager.clear()


def _bound_sdk_default_timeout(timeout: tuple[float, float]) -> None:
    """Make *timeout* the SDK's own default for a call that passes none.

    SDKs that bound REST calls themselves fill the timeout in ``Cyberwave.call_api``
    from ``config.timeout`` (300 s read, sized for uploads), so the request reaches
    the patched ``RESTClientObject.request`` with a timeout already set and the
    edge bound never applies. Older SDKs have no such default; nothing to do there.
    """
    try:
        from cyberwave import client as sdk_client
    except ImportError:
        return
    if not callable(getattr(sdk_client, "_default_request_timeout", None)):
        return

    def _default_request_timeout(
        _configured: Any, *, has_body: bool = False, **_ignored: Any
    ) -> tuple[Optional[float], float]:
        # Unlike the SDK, a call with a body keeps the connect bound too. urllib3
        # applies it to sending the body as well, but edge-core's SDK bodies are
        # small JSON (twin updates, alerts, host facts), and an unbounded connect
        # on a silent uplink lasts the kernel's ~127 s SYN retries, past the
        # watchdog. Large transfers go through httpx. Unknown keywords from a
        # newer SDK are ignored rather than failing every call.
        return timeout

    sdk_client._default_request_timeout = _default_request_timeout


def bound_sdk_request_timeouts(
    seconds: float = SDK_REQUEST_TIMEOUT_SECONDS,
    *,
    connect_seconds: float = SDK_CONNECT_TIMEOUT_SECONDS,
) -> None:
    """Bound SDK requests that carry no timeout (idempotent; no-op if unpatchable).

    Such a request gets ``(connect_seconds, seconds)`` as its (connect, read)
    timeout, and the client's pool gets :func:`_bounded_sdk_retries`. A caller
    that passes its own ``_request_timeout`` keeps it, so a long read stays
    possible. Still not a loop bound: calls add up, see :func:`cloud_reconciliation_paused`.
    While the breaker is open on an unreachable backend, every request fails at
    once instead, whoever makes it (see :func:`cloud_calls_fail_fast`). Any answer
    that is not an outage (a status below 500, other than 429) closes the breaker,
    whichever call got it.
    """
    import inspect

    timeout = (min(connect_seconds, seconds), seconds)
    _bound_sdk_default_timeout(timeout)
    try:
        from cyberwave.rest import rest
    except ImportError:
        return
    original = rest.RESTClientObject.request
    if getattr(original, "_cw_bounded", False):
        return
    parameters = list(inspect.signature(original).parameters)
    if "_request_timeout" not in parameters:
        return
    position = parameters.index("_request_timeout") - 1  # among the arguments after self

    def request(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        if cloud_calls_fail_fast():
            raise ConnectionError("Cyberwave backend unreachable; cloud calls paused")
        if not getattr(self, "_cw_retries_bounded", False):
            _bound_sdk_pool_retries(self)
            self._cw_retries_bounded = True
        if len(args) > position:
            if args[position] is None:
                args = (*args[:position], timeout, *args[position + 1 :])
        elif kwargs.get("_request_timeout") is None:
            kwargs["_request_timeout"] = timeout
        response = original(self, *args, **kwargs)
        if _cloud_backoff_seconds:
            status = getattr(response, "status", None)
            if isinstance(status, int) and 0 < status < 500 and status != 429:
                note_cloud_success()
        return response

    request._cw_bounded = True  # type: ignore[attr-defined]
    rest.RESTClientObject.request = request


# -- Backend reachability ----------------------------------------------------
#
# Outcomes of the boot-time cloud checks. "unreachable" means the request never
# got a verdict from the backend (connection, timeout, DNS, TLS, 5xx, 429); the
# edge then runs degraded instead of exiting, see run_startup_checks.
TOKEN_VALID = "valid"
TOKEN_REJECTED = "rejected"
CLOUD_UNREACHABLE = "unreachable"
EDGE_REGISTERED = "registered"
EDGE_REGISTRATION_FAILED = "failed"
# The backend's 403 on POST /edges: a restart cannot fix it (CYB-5279).
EDGE_REGISTRATION_FORBIDDEN = "forbidden"

# EX_CONFIG; the unit sets RestartPreventExitStatus=78.
EXIT_REGISTRATION_FORBIDDEN = 78


def _http_status_of(exc: BaseException) -> Optional[int]:
    """The HTTP status an SDK error carries (``status_code`` or ``status``), if any."""
    for attribute in ("status_code", "status"):
        value = getattr(exc, attribute, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _first_http_status(exc: BaseException) -> Optional[int]:
    """The first HTTP status found along *exc*'s ``__cause__``/``__context__`` chain."""
    seen: set[int] = set()
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        status = _http_status_of(current)
        if status is not None:
            return status
        current = current.__cause__ or current.__context__
    return None


def _backend_error_detail(exc: BaseException) -> Optional[str]:
    """The backend ``detail`` from the SDK error chain (JSON body), else None."""
    seen: set[int] = set()
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        body = getattr(current, "body", None)
        if isinstance(body, (str, bytes)):
            try:
                detail = json.loads(body).get("detail")
            except (ValueError, AttributeError):
                detail = None
            if isinstance(detail, str) and detail.strip():
                return detail.strip()
        current = current.__cause__ or current.__context__
    return None


# Socket errors that are not ConnectionError subclasses but still mean the
# network, not this host, is at fault (a connect on a dead route).
_NETWORK_ERRNOS = frozenset(
    getattr(errno, name)
    for name in ("ENETUNREACH", "ENETDOWN", "EHOSTUNREACH", "EHOSTDOWN", "ETIMEDOUT")
    if hasattr(errno, name)
)


def _is_cloud_unreachable_error(exc: BaseException) -> bool:
    """Whether *exc* means the backend could not be reached, not that it said no.

    Walks ``__cause__`` / ``__context__``: the SDK re-raises a urllib3 error as a
    ``CyberwaveAPIError`` without a status. The first status found decides: 0 (the
    generated client's TLS failure), 429 and 5xx are an outage, any other is the
    backend's answer.
    """
    try:
        from urllib3 import exceptions as urllib3_exceptions

        transport_errors: tuple[type[BaseException], ...] = (
            urllib3_exceptions.MaxRetryError,
            urllib3_exceptions.NewConnectionError,
            urllib3_exceptions.TimeoutError,
            urllib3_exceptions.ProtocolError,
            urllib3_exceptions.SSLError,
            urllib3_exceptions.ProxyError,
        )
    except ImportError:  # pragma: no cover - urllib3 ships with the SDK
        transport_errors = ()
    try:
        from cyberwave.exceptions import CyberwaveConnectionError

        transport_errors += (CyberwaveConnectionError,)
    except ImportError:  # pragma: no cover - defensive, older SDK
        pass

    seen: set[int] = set()
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        status = _http_status_of(current)
        if status is not None:
            return status == 0 or status == 429 or status >= 500
        # Not any OSError: a missing CA bundle, a permission error or running out
        # of file descriptors is a local fault to surface, not an outage.
        if isinstance(current, (ConnectionError, TimeoutError, socket.gaierror, *transport_errors)):
            return True
        if isinstance(current, OSError) and current.errno in _NETWORK_ERRNOS:
            return True
        current = current.__cause__ or current.__context__
    return False


# Circuit breaker for the runtime loop's cloud steps. One unreachable backend
# costs every REST call its full timeout, and a tick makes many of them, so
# after a network error the cloud steps are skipped for a while (30 s doubling
# to 5 min) instead of starving the watchdog. Local supervision (log
# followers, flap detection, Docker cleanup) keeps running. Monotonic clock.
# When the backend could not be reached at all, every SDK request fails at once
# during the pause too (see bound_sdk_request_timeouts): it would only wait out
# its DNS and connect timeouts. A backend that answered 5xx or 429 costs a call
# no such wait, so calls outside the loop's cloud steps still go through then.
_CLOUD_BACKOFF_INITIAL_SECONDS = 30.0
_CLOUD_BACKOFF_MAX_SECONDS = 300.0
_cloud_backoff_seconds = 0.0
_cloud_paused_until = 0.0
_cloud_unreachable = False
_cloud_breaker_lock = threading.Lock()


def note_cloud_failure(exc: BaseException) -> bool:
    """Pause cloud reconciliation when *exc* is a network error; True when it did."""
    global _cloud_backoff_seconds, _cloud_paused_until, _cloud_unreachable
    if not _is_cloud_unreachable_error(exc):
        return False
    status = _first_http_status(exc)
    unreachable = status is None or status == 0
    now = time.monotonic()
    with _cloud_breaker_lock:
        if now < _cloud_paused_until:
            # A call that was already in flight when the breaker opened, or one
            # that failed fast because it is open.
            _cloud_unreachable = _cloud_unreachable or unreachable
            return True
        if _cloud_backoff_seconds and now - _cloud_paused_until < _CLOUD_BACKOFF_MAX_SECONDS:
            backoff = min(_cloud_backoff_seconds * 2, _CLOUD_BACKOFF_MAX_SECONDS)
        else:
            backoff = _CLOUD_BACKOFF_INITIAL_SECONDS
        _cloud_backoff_seconds = backoff
        _cloud_paused_until = now + backoff
        _cloud_unreachable = unreachable
    logger.warning(
        "Backend unreachable (%s: %s); pausing cloud reconciliation for %.0fs",
        type(exc).__name__,
        exc,
        backoff,
    )
    return True


def note_twin_call_failure(exc: BaseException) -> None:
    """Like :func:`note_cloud_failure`, for a call about one twin: an HTTP answer never pauses.

    A 5xx or 429 on one twin's update or fetch says something about that twin, and
    it fails again on every tick: pausing on it would skip every later cloud step
    for as long as that twin stays broken. Only a backend that could not be
    reached (no status, or the generated client's TLS failure 0) opens the breaker.
    """
    if _first_http_status(exc) in (None, 0):
        note_cloud_failure(exc)


def note_cloud_success() -> None:
    """Close the breaker: the backend answered."""
    global _cloud_backoff_seconds, _cloud_paused_until, _cloud_unreachable
    with _cloud_breaker_lock:
        if _cloud_backoff_seconds:
            logger.info("Backend reachable again; resuming cloud reconciliation")
        _cloud_backoff_seconds = 0.0
        _cloud_paused_until = 0.0
        _cloud_unreachable = False


def cloud_reconciliation_paused() -> bool:
    """Whether the runtime loop should skip its cloud steps this tick."""
    return time.monotonic() < _cloud_paused_until


def cloud_calls_fail_fast() -> bool:
    """Whether an SDK request should fail at once: paused on a backend that could not be reached."""
    return _cloud_unreachable and cloud_reconciliation_paused()


# Whether the shared MQTT client was connected at the previous runtime tick.
_shared_mqtt_was_connected: Optional[bool] = None


def _end_cloud_pause_on_mqtt_reconnect() -> None:
    """Probe the backend now when the shared MQTT client has just reconnected.

    The broker coming back is the first sign the uplink has, while the breaker
    may still have up to 5 minutes to sit out. Only the transition counts: a
    broker that stays up during an API-only outage leaves the backoff alone.
    The backoff itself is kept, so a probe that fails again pauses for longer.
    """
    global _shared_mqtt_was_connected, _cloud_paused_until, _last_degraded_retry_at
    client = _shared_mqtt_client
    if client is None:
        return
    connected = bool(getattr(client.mqtt, "connected", False))
    reconnected = connected and _shared_mqtt_was_connected is False
    _shared_mqtt_was_connected = connected
    if not reconnected:
        return
    now = time.monotonic()
    with _cloud_breaker_lock:
        if now >= _cloud_paused_until:
            return
        _cloud_paused_until = now
    _last_degraded_retry_at = None
    logger.info("MQTT broker reachable again; probing the backend instead of waiting out the pause")


def _connect_shared_mqtt_in_background(mqtt: Any) -> bool:
    """Let paho's network thread keep (re)connecting *mqtt*; False without that SDK support."""
    connect_in_background = getattr(mqtt, "connect_in_background", None)
    if connect_in_background is None:
        return False
    try:
        connect_in_background()
    except Exception as exc:
        logger.warning("Shared MQTT client could not start connecting in the background: %s", exc)
        return False
    return True


def _get_shared_mqtt_client(token: str) -> Any:
    """Return the shared MQTT client, creating it on first call.

    A client that lost its connection is returned as it is, not replaced: paho's
    network thread reconnects it and the SDK resubscribes every handler on
    connect, so the command subscriptions recorded against it
    (``_EDGE_COMMAND_SUBSCRIBED``, ``_SUBSCRIBED_TWIN_COMMAND_UUIDS``) stay true.
    A replacement would have left them on the dead client. A client whose first
    connect failed is kept the same way, connecting in the background; its
    publishes are dropped until then.
    """
    global _shared_mqtt_client
    with _shared_mqtt_lock:
        existing = _shared_mqtt_client
        if existing is not None:
            mqtt = existing.mqtt
            if not mqtt.connected and not getattr(mqtt, "connecting_in_background", True):
                _connect_shared_mqtt_in_background(mqtt)
            return existing
        base_url = get_runtime_env_var("CYBERWAVE_BASE_URL", DEFAULT_API_URL) or DEFAULT_API_URL
        mqtt_kwargs = _resolve_mqtt_kwargs()
        try:
            client = Cyberwave(base_url=base_url, api_key=token, **mqtt_kwargs)
        except Exception as exc:
            logger.warning("Failed to create shared MQTT client: %s", exc)
            return None
        try:
            # paho's default reconnect backoff grows to 120 s.
            client.mqtt._client.client.reconnect_delay_set(min_delay=1, max_delay=30)
        except Exception:
            logger.debug("Could not shorten the MQTT reconnect delay", exc_info=True)
        # The blocking connect waits ~30 s on a dead uplink; skip it while the
        # backend is known to be unreachable.
        if not cloud_reconciliation_paused():
            try:
                client.mqtt.connect()
                _shared_mqtt_client = client
                logger.info("Shared MQTT client connected for log forwarding")
                return client
            except Exception as exc:
                logger.warning("Failed to connect the shared MQTT client: %s", exc)
        if not _connect_shared_mqtt_in_background(client.mqtt):
            return None
        _shared_mqtt_client = client
        logger.info("Shared MQTT client connecting in the background")
        return client


def _mask_token(token: str) -> str:
    """Return a masked token string suitable for logs."""
    return f"{token[:6]}…{token[-4:]}" if len(token) > 12 else "***"


def _reset_logged_token_signature() -> None:
    """Clear token log dedupe state after missing/invalid credential reads."""
    global _last_logged_token_signature
    with _token_log_lock:
        _last_logged_token_signature = None


def _log_loaded_token_once(token: str) -> None:
    """Log the loaded token once per credentials path + token value."""
    global _last_logged_token_signature
    signature = f"{CREDENTIALS_FILE}:{hashlib.sha256(token.encode()).hexdigest()}"
    with _token_log_lock:
        if _last_logged_token_signature == signature:
            logger.debug("Token reloaded from %s without changes", CREDENTIALS_FILE)
            return
        _last_logged_token_signature = signature
    logger.info("Loaded token from %s (token: %s)", CREDENTIALS_FILE, _mask_token(token))


def load_token() -> Optional[str]:
    """Load the API token from the edge config credentials file.

    Returns the token string, or ``None`` if the file is missing or
    cannot be parsed.
    """
    if not CREDENTIALS_FILE.exists():
        _reset_logged_token_signature()
        logger.warning("Credentials file not found: %s", CREDENTIALS_FILE)
        return None
    try:
        with open(CREDENTIALS_FILE) as f:
            data = json.load(f)
        token = data.get("token") or None
        if token:
            _log_loaded_token_once(token)
        else:
            _reset_logged_token_signature()
            logger.warning(
                "Credentials file %s exists but has no 'token' field. Keys present: %s",
                CREDENTIALS_FILE,
                list(data.keys()) if isinstance(data, dict) else type(data).__name__,
            )
        return token
    except (json.JSONDecodeError, OSError) as exc:
        _reset_logged_token_signature()
        logger.warning("Failed to read credentials file %s: %s", CREDENTIALS_FILE, exc)
        return None


def load_credentials_envs() -> dict[str, str]:
    """Load persisted runtime env vars from credentials.json.

    Expected schema:
        {"envs": {"CYBERWAVE_BASE_URL": "..."}}
    """
    if not CREDENTIALS_FILE.exists():
        return {}
    try:
        with open(CREDENTIALS_FILE) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}

    if not isinstance(data, dict):
        return {}

    envs: dict[str, str] = {}
    raw_envs = data.get("envs")
    if isinstance(raw_envs, dict):
        for key, value in raw_envs.items():
            if (
                isinstance(key, str)
                and key.startswith("CYBERWAVE_")
                and isinstance(value, str)
                and value.strip()
            ):
                envs[key] = value.strip()
    return envs


def load_driver_overrides() -> dict[str, str]:
    """Load local driver image overrides from credentials.json.

    Allows overriding the cloud-configured driver image for a specific twin
    without needing cloud write access.  Useful when the asset's driver in the
    cloud cannot be updated (e.g. permission denied) but a different local image
    should be used instead.

    Expected schema:
        {"driver_overrides": {"<twin_uuid>": "<docker_image>"}}
    """
    if not CREDENTIALS_FILE.exists():
        return {}
    try:
        with open(CREDENTIALS_FILE) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}

    if not isinstance(data, dict):
        return {}

    overrides: dict[str, str] = {}
    raw = data.get("driver_overrides")
    if isinstance(raw, dict):
        for twin_uuid, image in raw.items():
            if isinstance(twin_uuid, str) and isinstance(image, str) and image.strip():
                overrides[twin_uuid.strip()] = image.strip()
    return overrides


def load_worker_resource_limits() -> "Optional[Any]":
    """Build ResourceLimits for the worker container from credentials envs.

    Reads ``CYBERWAVE_WORKER_CPU_PERCENT`` (float, percent of one CPU; e.g.
    ``100`` = 1 CPU core, ``200`` = 2 cores) and
    ``CYBERWAVE_WORKER_MEMORY_MB`` (int, MiB) from the resolved env.

    When neither is explicitly set, auto-detects memory-constrained hosts
    (<=4 GB) and applies a safe default limit to prevent the worker from
    consuming all available memory and triggering the OOM killer.
    """
    from .worker_manager import ResourceLimits

    cpu_str = get_runtime_env_var("CYBERWAVE_WORKER_CPU_PERCENT")
    mem_str = get_runtime_env_var("CYBERWAVE_WORKER_MEMORY_MB")

    cpu: Optional[float] = None
    mem: Optional[int] = None

    if cpu_str:
        try:
            cpu = float(cpu_str)
        except ValueError:
            logger.warning("Invalid CYBERWAVE_WORKER_CPU_PERCENT=%r; ignoring", cpu_str)

    if mem_str:
        try:
            mem = int(mem_str)
        except ValueError:
            logger.warning("Invalid CYBERWAVE_WORKER_MEMORY_MB=%r; ignoring", mem_str)

    if cpu is None and mem is None:
        auto_limits = _auto_detect_worker_memory_limit()
        if auto_limits is not None:
            return auto_limits
        return None

    return ResourceLimits(cpu_quota_percent=cpu, memory_mb=mem)


def _auto_detect_worker_memory_limit() -> "Optional[Any]":
    """Auto-detect and apply a memory limit on memory-constrained hosts.

    On devices with <=4 GB total RAM (e.g. Raspberry Pi 4), running an ML
    inference worker without a memory limit risks the OOM killer terminating
    the edge-core orchestrator process.  This function reserves ~25% of
    total memory for the OS and edge-core, capping the worker at the rest.

    Opt out via ``CYBERWAVE_WORKER_AUTO_MEMORY_LIMIT=false``.

    Known limitation: ``/proc/meminfo`` reports the **host** total even
    when edge-core runs inside a cgroup-constrained container, so this
    function may misclassify edge-core-in-a-container hosts.  We don't
    run edge-core in a container today; if that changes, add a fallback
    that reads ``/sys/fs/cgroup/memory.max`` (cgroup v2) or
    ``memory.limit_in_bytes`` (cgroup v1) and uses the smaller value.
    """
    from .resource_monitor import read_memory_info
    from .worker_manager import ResourceLimits

    opt_out = (
        get_runtime_env_var("CYBERWAVE_WORKER_AUTO_MEMORY_LIMIT") or ""
    ).lower()
    if opt_out in ("0", "false", "no", "off"):
        return None

    mem_info = read_memory_info()
    if mem_info is None:
        return None

    total_mb = mem_info.total_mb
    if total_mb > 4096:
        return None

    reserved_mb = max(512, total_mb * 0.25)
    limit_mb = int(total_mb - reserved_mb)
    limit_mb = max(256, limit_mb)

    logger.info(
        "Auto-detected memory-constrained host (total=%.0fMB); "
        "setting worker container memory limit to %dMB "
        "(override with CYBERWAVE_WORKER_MEMORY_MB)",
        total_mb,
        limit_mb,
    )
    return ResourceLimits(memory_mb=limit_mb)


def get_runtime_env_var(name: str, default: Optional[str] = None) -> Optional[str]:
    """Resolve runtime env var preferring process env, then credentials envs."""
    process_value = os.getenv(name)
    if isinstance(process_value, str) and process_value.strip():
        return process_value.strip()

    credentials_value = load_credentials_envs().get(name)
    if isinstance(credentials_value, str) and credentials_value.strip():
        return credentials_value.strip()
    return default


def check_token(token: str, *, base_url: Optional[str] = None) -> str:
    """Check *token* by listing workspaces via the Cyberwave SDK.

    Returns :data:`TOKEN_VALID`, :data:`CLOUD_UNREACHABLE` when the backend gave
    no verdict (see :func:`_is_cloud_unreachable_error`), or
    :data:`TOKEN_REJECTED` for any answer that is not a success (401/403, and
    also an unexpected 4xx such as a wrong base URL's 404).
    """
    base_url = base_url or get_runtime_env_var("CYBERWAVE_BASE_URL", DEFAULT_API_URL)
    masked_token = f"{token[:6]}…{token[-4:]}" if len(token) > 12 else "***"
    logger.info("Validating token against %s via SDK (token: %s)", base_url, masked_token)
    try:
        client = Cyberwave(base_url=base_url, api_key=token)
        client.workspaces.list()
    except Exception as exc:
        if note_cloud_failure(exc):
            logger.warning("Token validation could not reach %s: %s", base_url, exc)
            return CLOUD_UNREACHABLE
        logger.warning("Token validation failed (%s): %s", base_url, exc)
        return TOKEN_REJECTED
    logger.info("Token validated successfully (workspaces listed)")
    note_cloud_success()
    return TOKEN_VALID


def validate_token(token: str, *, base_url: Optional[str] = None) -> bool:
    """Validate *token* by listing workspaces via the Cyberwave SDK.

    Returns ``True`` when the SDK call succeeds (i.e. the token is valid).
    """
    return check_token(token, base_url=base_url) == TOKEN_VALID


def check_mqtt_connection(token: str) -> bool:
    """Try to connect to the MQTT broker via the Cyberwave Python SDK.

    The SDK reads broker host / port / credentials from environment
    variables (``CYBERWAVE_MQTT_HOST``, etc.) and falls back to sensible
    defaults.  Returns ``True`` if the connection succeeds.
    """
    base_url = get_runtime_env_var("CYBERWAVE_BASE_URL", DEFAULT_API_URL) or DEFAULT_API_URL
    mqtt_kwargs = _resolve_mqtt_kwargs()
    logger.info(
        "Attempting MQTT connection (base_url=%s, mqtt_kwargs=%s)",
        base_url,
        mqtt_kwargs,
    )
    try:
        client = Cyberwave(base_url=base_url, api_key=token, **mqtt_kwargs)
        client.mqtt.connect()
        connected: bool = client.mqtt.connected
        if connected:
            logger.info("MQTT connection successful")
            client.mqtt.disconnect()
        else:
            logger.warning("MQTT client connected but reports not connected")
        return connected
    except Exception as exc:
        logger.warning("MQTT connection check failed: %s: %s", type(exc).__name__, exc)
        return False


def load_environment_uuid(*, retries: int = 0, retry_delay_seconds: float = 0.2) -> Optional[str]:
    """Load linked environment UUID from the edge config environment file.

    Expected format:
        {"uuid": "unique-uuid-of-the-environment"}
    """
    if not ENVIRONMENT_FILE.exists():
        return None

    max_attempts = max(1, retries + 1)
    for attempt in range(1, max_attempts + 1):
        try:
            with open(ENVIRONMENT_FILE) as f:
                data = json.load(f)
            if not isinstance(data, dict):
                logger.warning("environment.json should contain a JSON object")
                return None

            env_uuid = data.get("uuid")
            if not isinstance(env_uuid, str) or not env_uuid.strip():
                if attempt < max_attempts:
                    time.sleep(retry_delay_seconds)
                    continue
                logger.warning("environment.json must contain a non-empty 'uuid' field")
                return None

            normalized_uuid = str(uuid.UUID(env_uuid.strip()))
            return normalized_uuid
        except ValueError:
            logger.warning("environment.json contains an invalid UUID format")
            return None
        except (json.JSONDecodeError, OSError) as exc:
            if attempt < max_attempts:
                time.sleep(retry_delay_seconds)
                continue
            logger.warning("Failed to read environment file: %s", exc)
            return None
    raise RuntimeError("Failed to load environment UUID from environment.json")


# ---- orchestrator ------------------------------------------------------------


def load_saved_fingerprint() -> Optional[str]:
    """Load a previously persisted fingerprint from disk."""
    if not FINGERPRINT_FILE.exists():
        return None
    try:
        with open(FINGERPRINT_FILE) as f:
            data = json.load(f)
        fingerprint = data.get("fingerprint")
        if isinstance(fingerprint, str) and fingerprint.strip():
            return fingerprint.strip()
        return None
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to read fingerprint file: %s", exc)
        return None


def save_fingerprint(fingerprint: str) -> bool:
    """Persist fingerprint to the edge config directory.

    Written with mode ``0o644`` (world-readable) because the fingerprint
    is a hardware identifier, not a secret.  This matters when edge-core
    runs as root (systemd) but the invoking user later reads the file
    via the CLI: a restrictive ``0o600`` owned by root would make the
    CLI silently fall back to regenerating a fresh fingerprint,
    desynchronising it from the one registered with the backend.
    """
    try:
        atomic_write_text(
            FINGERPRINT_FILE,
            json.dumps({"fingerprint": fingerprint}, indent=2) + "\n",
            mode=0o644,
        )
        return True
    except OSError as exc:
        logger.warning("Failed to save fingerprint file: %s", exc)
        return False


def get_or_create_fingerprint() -> Optional[str]:
    """Load fingerprint from disk, or generate and persist a new one."""
    saved = load_saved_fingerprint()
    if saved:
        return saved
    fingerprint = generate_fingerprint()
    if not save_fingerprint(fingerprint):
        return None
    return fingerprint


# Re-exported from docker_args for backward compat.
from .docker_args import (  # noqa: E402
    _build_driver_network_args,
    _extract_docker_device_mappings,
    _extract_docker_env_map,
    _is_video_device_path,
    _normalize_macos_bridge_candidates,
    _parse_bridge_resolved_device,
    _resolve_bool_env_var,
    _rewrite_macos_container_base_url,
    _rewrite_macos_container_hostname,
    _strip_video_device_mappings,
)


def _get_zenoh_config() -> ZenohConfig:
    """Return the process-wide Zenoh configuration, resolved once on first call."""
    global _ZENOH_CONFIG
    if _ZENOH_CONFIG is not None:
        return _ZENOH_CONFIG
    with _ZENOH_CONFIG_LOCK:
        if _ZENOH_CONFIG is None:
            _ZENOH_CONFIG = ZenohConfig()
    return _ZENOH_CONFIG


from .driver_launcher import _run_docker_image, _run_macos_device_bridge_commands  # noqa: E402

def _list_driver_containers(*, include_stopped: bool) -> list[str]:
    """Return edge-core managed driver container names."""
    return _list_driver_containers_or_none(include_stopped=include_stopped) or []


def _list_driver_containers_or_none(*, include_stopped: bool) -> Optional[list[str]]:
    if not shutil.which("docker"):
        return None

    command = ["docker", "ps"]
    if include_stopped:
        command.append("-a")
    command.extend(
        [
            "--format",
            "{{.Names}}",
            "--filter",
            f"name=^{DRIVER_CONTAINER_PREFIX}",
        ]
    )

    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("Failed to list running driver containers: %s", exc)
        return None

    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _list_running_driver_containers() -> list[str]:
    """Return running driver container names managed by edge-core."""
    return _list_driver_containers(include_stopped=False)


def _docker_image_exists_locally(image: str) -> bool:
    """Return True when Docker already has *image* locally."""
    if not shutil.which("docker"):
        return False
    try:
        subprocess.run(
            ["docker", "image", "inspect", image],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return False


def _split_image_tag(image: str) -> tuple[str, Optional[str]]:
    """Split ``repo[:tag]`` into ``(repo, tag)``; *tag* is ``None`` when absent.

    Docker's rule: the tag is what follows the last ``:``, but only if no
    ``/`` comes after that colon. In ``registry:5000/repo`` the only colon
    is the registry port, so there is no tag. Callers handle digest
    references (``repo@sha256:…``) before calling this.
    """
    repo, colon, tag = image.rpartition(":")
    if not colon or "/" in tag:
        return image, None
    return repo, tag


def _use_local_build(image: str) -> bool:
    """True for a ``local``/``local-*``/``*-local`` tag on this host, which a pull would replace."""
    if "@" in image:
        return False
    tag = _split_image_tag(image)[1]
    if tag is None or not (tag == "local" or tag.startswith("local-") or tag.endswith("-local")):
        return False
    return _docker_image_exists_locally(image)


def _resolve_driver_image_tag(image: str) -> str:
    """Append the environment tag to a driver image reference when missing."""
    if "@" in image or _split_image_tag(image)[1] is not None:
        return image
    runtime_environment = (
        get_runtime_env_var("CYBERWAVE_ENVIRONMENT", DEFAULT_ENVIRONMENT) or DEFAULT_ENVIRONMENT
    ).lower()
    if runtime_environment != "production":
        return f"{image}:{runtime_environment}"
    return image


def _maybe_rewrite_jetson_tag(image: str, twin_name: str = "") -> str:
    """On Jetson hardware, try the ``jetson-`` prefixed image tag.

    For example ``cyberwaveos/go2-ros2-driver:humble`` becomes
    ``cyberwaveos/go2-ros2-driver:jetson-humble``.

    If the tag already starts with ``jetson-`` or the platform is not Jetson,
    the image reference is returned unchanged.

    Digest references (``repo@sha256:…``) and untagged ``registry:5000/repo``
    (whose only colon is the port) are also returned unchanged.
    """
    from .driver_selection import is_jetson

    if not is_jetson():
        return image

    if "@" in image:
        logger.info(
            "[Jetson] Image %s for twin '%s' is pinned by digest — keeping as-is",
            image,
            twin_name,
        )
        return image

    repo, tag = _split_image_tag(image)
    if tag is None:
        logger.info(
            "[Jetson] Detected Jetson platform for twin '%s' but image "
            "%s has no explicit tag — keeping as-is",
            twin_name,
            image,
        )
        return image

    if tag.startswith("jetson-"):
        return image

    jetson_tag = f"jetson-{tag}"
    jetson_image = f"{repo}:{jetson_tag}"
    logger.info(
        "[Jetson] Detected Jetson platform — rewriting driver tag for "
        "twin '%s': %s -> %s (will fall back to %s if pull fails)",
        twin_name,
        image,
        jetson_image,
        image,
    )
    return jetson_image


# A tag CI mints for exactly one build (`humble-dev-sha-<sha12>`, `sha-<sha40>`):
# nothing re-points it, so a copy on disk is current. Keep in sync with
# `_IMMUTABLE_TAG` in .github/scripts/pin_driver_compose.py (a CI-only script that
# cannot be imported from here).
_IMMUTABLE_IMAGE_TAG = re.compile(r"(^|-)sha-[0-9a-f]{7,40}$")


def _image_tag_can_move(image: str) -> bool:
    """True when pulling *image* again can return a different build.

    A digest reference and a per-build ``...-sha-<sha>`` tag cannot move. Anything
    else (``humble-dev``, ``humble``, an untagged reference) can.
    """
    if "@" in image:
        return False
    _repo, tag = _split_image_tag(image)
    if tag is None:
        return True
    return _IMMUTABLE_IMAGE_TAG.search(tag) is None


# A tag that names one build: a version (``humble-0.2.0``) or a commit (``...-sha-1a2b3c4``),
# the two the release manifest accepts. A tag led by a moving name (``dev``, ``latest``)
# never counts, whatever follows it.
#
# This is deliberately wider than `_image_tag_can_move` above, which only trusts a per-build
# ``sha`` tag: that one decides whether an image is pulled again to *refresh* it before its
# labels are read, this one whether a copy already on disk may stand in for a pull, which is
# what a release's version tags are for. If a version tag is ever re-pointed at a new build,
# only the per-build tags are safe in both places.
_PINNED_IMAGE_TAG = re.compile(r"\d+\.\d+\.\d+|(?:^|-)sha-[0-9a-f]{7,40}$")


def _image_is_pinned(image: str) -> bool:
    """True when *image* names one build, so a copy already on disk is the one it names."""
    from .worker_manager import _MUTABLE_TAG_BASENAMES

    if "@" in image:
        return True
    tag = _split_image_tag(image)[1]
    if tag is None or tag.split("-", 1)[0].lower() in _MUTABLE_TAG_BASENAMES:
        return False
    return _PINNED_IMAGE_TAG.search(tag) is not None


def _ensure_image_for_topology(
    image: str,
    twin_name: str,
    twin_uuid: str,
    *,
    token: Optional[str],
    watchdog: Optional[Any],
    refreshed: set[str],
    refresh: bool,
) -> bool:
    """Make *image* readable: True once it is on disk, pulling it first if need be.

    The labels live in the image, which means the image has to be on disk before
    the graph is known — hence the extra single-image pull ahead of the main
    parallel pull phase. On a warm edge that pull is a no-op; on a cold one it
    costs one serialized pull, which is the price of the image owning its own
    topology.

    *watchdog* is forwarded for the same reason the main pull phase takes one:
    this runs inside ``fetch_and_run_twin_drivers``, which at boot happens
    before ``start_pinging``, so a multi-gigabyte ROS image pulled here with no
    ``EXTEND_TIMEOUT_USEC`` heartbeat can outrun ``TimeoutStartSec`` and have
    systemd kill the boot -- the failure CYB-2049 added that heartbeat to stop.
    """
    # Refresh a moving tag before its label is read: once CI pins the driver in its
    # own graph by an immutable tag, nothing later pulls the tag this twin points at.
    # CI gates staging/production pinning on this (PIN_DRIVER_IMAGES_* in the driver
    # workflows). `refreshed` lets twins sharing an image pull it once.
    needs_pull = (
        refresh and _image_tag_can_move(image) and image not in refreshed
    ) or not _docker_image_exists_locally(image)
    if not needs_pull:
        return True
    logger.info(
        "Pulling %s ahead of the main pull phase to read its declared topology",
        image,
    )
    # Topology discovery precedes the per-service startup cards. A cold
    # image can take minutes here, so give this phase its own twin alert
    # and log delivery target rather than leaving the dashboard silent.
    _clear_stale_driver_starting_alerts([twin_uuid], log_context="topology discovery")
    alert = DriverStartingAlertContext(twin_uuid=twin_uuid, image=image)
    alert.create()
    try:
        pulled = _pull_driver_images_parallel(
            [image],
            watchdog=watchdog,
            token=token,
            pull_contexts_by_image={
                image: [
                    _PullDeliveryContext(
                        twin_uuid=twin_uuid,
                        container_name=driver_container_name(twin_uuid),
                        driver_alert_ctx=alert,
                    )
                ],
            },
        ).get(image, False)
    finally:
        # The main pass owns subsequent per-service alerts, including
        # failures. Do not leave a topology card active on cancellation.
        alert.resolve()
    if not pulled:
        # Not fatal here: the main pull phase reports the failure for this
        # twin with the alerting the operator already expects.
        logger.warning(
            "Could not pull %s; cannot read image-declared topology for twin '%s'",
            image,
            twin_name,
        )
        return False
    refreshed.add(image)
    return True


def _image_repo_name(image: str) -> str:
    """Repository name of *image* without namespace, tag or digest."""
    repo = _split_image_tag(image.split("@", 1)[0])[0]
    return repo.rsplit("/", 1)[-1]


def _image_namespace(image: str) -> str:
    """Registry namespace of *image*: ``cyberwaveos`` for ``cyberwaveos/ros2-slam:x``."""
    repo = _split_image_tag(image.split("@", 1)[0])[0]
    return repo.rpartition("/")[0]


class UnpinnedStackError(RuntimeError):
    """A driver image's sibling services are not pinned to a release."""


def _run_the_twin_image_in_its_own_services(
    specs: list[Any], image: str, twin_name: str
) -> None:
    """Make the services of the twin's own driver image run exactly *image*.

    The graph names its own repository as `<repo>:${CW_CHANNEL_TAG}`, which resolves
    to a channel, not to the tag written in the twin. A service of the same repository
    takes the twin's reference (tag or digest) so `docker ps` shows what was asked for.
    Sibling repositories are untouched; `CYBERWAVE_DRIVER_CHANNEL_TAG` keeps the whole graph.
    """
    if "CW_CHANNEL_TAG" in _explicit_pin_overrides(None, None):
        return
    own_repo = _image_repo_name(image)
    namespace = _image_namespace(image)
    for spec in specs:
        if (
            _image_repo_name(spec.image) == own_repo
            and _image_namespace(spec.image) == namespace
            and spec.image != image
        ):
            logger.info(
                "Twin %s: service %s runs the twin's image %s, not %s",
                twin_name,
                spec.name,
                image,
                spec.image,
            )
            spec.image = image


def _refuse_unpinned_siblings(
    specs: list[Any], image: str, twin_name: str, explicit: set[str]
) -> None:
    """Raise :class:`UnpinnedStackError` when a sibling of *image* is not pinned to a build.

    A sibling (same registry namespace, other repository) is pinned only when CI wrote
    its tag literally. One on a moving tag, or still declared by placeholder, is refused
    even if the tag looks like a version: siblings keep their own version counters, so
    `ros2-slam:humble-0.1.23` is not a published build. Services in
    `service_image_overrides` (*explicit*) and `CYBERWAVE_DRIVER_CHANNEL_TAG` pass. A twin
    on a moving tag names no build, only a channel its siblings follow, so it is not refused.
    """
    if "CW_CHANNEL_TAG" in _explicit_pin_overrides(None, None):
        return
    if not _image_is_pinned(image):
        return
    own_repo = _image_repo_name(image)
    namespace = _image_namespace(image)
    if not namespace:
        # No namespace (a local build): nothing tells a sibling from a third-party image.
        return
    explicit_placeholders = _explicit_pin_overrides(None, None)

    def follows_a_channel(spec: Any) -> str:
        match = re.search(r"\$\{(\w+)\}", spec.declared_image)
        if match and match.group(1) not in explicit_placeholders:
            return match.group(1)
        return ""

    floating = [
        f"{spec.name}={spec.image}"
        + (f" (follows ${{{follows_a_channel(spec)}}})" if follows_a_channel(spec) else "")
        for spec in specs
        if spec.name not in explicit
        and _image_repo_name(spec.image) != own_repo
        and _image_namespace(spec.image) == namespace
        and (not _image_is_pinned(spec.image) or follows_a_channel(spec))
    ]
    if floating:
        raise UnpinnedStackError(
            f"driver image {image} does not pin its sibling services to a release, so they "
            f"would run moving tags and may not come from the same release as the driver: "
            f"{', '.join(floating)}. Use a driver release whose images are pinned, or pin "
            f"each of these services in service_image_overrides."
        )


def _image_declared_services_for_twin(
    drivers: Dict[str, Any],
    twin: Any,
    twin_uuid: str,
    *,
    child_registry_ids: set[str],
    token: Optional[str],
    watchdog: Optional[Any] = None,
    refreshed_images: Optional[set[str]] = None,
    refresh: bool = True,
) -> Optional[tuple[list[Any], dict[str, str], list[str]]]:
    """Service graph the twin's driver image declares, or None.

    With *refresh* False an image on disk is read as it is; only a missing one is pulled.

    On Jetson the image is the ``jetson-`` rewrite of the driver's tag. Not every driver
    publishes one, so when that tag cannot be pulled the graph is read from the original tag,
    as the main pull phase does for the primary image; without that the twin fell back to a
    single container and lost every sibling the graph declares.

    Consulted only when twin metadata carries no ``services`` array, so metadata
    stays authoritative and this path is dormant until a twin is trimmed.

    The image is pulled first when it is not on disk or its tag moves (see
    :func:`_ensure_image_for_topology`).

    The returned ``shared_env`` is the TWIN's, not the translator's -- see the
    substitution at the end of this function.
    """
    candidate, _params, _prefer_gpu, _gpu = _get_best_driver_image_and_params(
        drivers, child_registry_ids=child_registry_ids
    )
    if not candidate:
        return None

    resolved = _resolve_driver_image_tag(candidate)
    rewritten = _maybe_rewrite_jetson_tag(resolved, twin.name)
    refreshed = refreshed_images if refreshed_images is not None else set()
    image = None
    for tag in [rewritten] if rewritten == resolved else [rewritten, resolved]:
        if _ensure_image_for_topology(
            tag,
            twin.name,
            twin_uuid,
            token=token,
            watchdog=watchdog,
            refreshed=refreshed,
            refresh=refresh,
        ):
            image = tag
            break
    if image is None:
        return None

    declared = get_image_declared_services(image, twin_uuid=twin_uuid)
    if declared is None:
        return None
    specs, _translator_shared_env, shared_params = declared
    _run_the_twin_image_in_its_own_services(specs, image, twin.name)

    image_overrides = select_driver_service_image_overrides(
        drivers, child_registry_ids=child_registry_ids
    )
    if image_overrides:
        unknown = set(image_overrides) - {spec.name for spec in specs}
        if unknown:
            raise ValueError(
                "service_image_overrides names unknown service(s): "
                + ", ".join(sorted(unknown))
            )
        for spec in specs:
            if spec.name in image_overrides:
                logger.info(
                    "Pinning image-declared service %s for twin %s to %s",
                    spec.name,
                    twin.name,
                    image_overrides[spec.name],
                )
                spec.image = image_overrides[spec.name]
    _refuse_unpinned_siblings(specs, image, twin.name, set(image_overrides or {}))

    # The twin's `shared_env`, in place of the translator's empty one.
    #
    # `get_image_declared_services` returns `(specs, {}, [])` BY CONSTRUCTION: a
    # rendered Compose document has no shared-env concept, because
    # `docker compose config` already expanded every anchor into each service. So
    # that `{}` is the right answer from the translator and the wrong one to hand
    # the launcher, which merges it as the middle layer of
    # `{**shared_env, **svc.env}`.
    #
    # Nothing was filling that layer. The compose files leave
    # `${NAME:-default}` for the container shell to expand -- the translator
    # passes that form through untouched precisely so a host can answer it -- and
    # `drivers.<profile>.shared_env` was read only by the inline-`services` form
    # (`_get_driver_services`). A twin trimmed from `services` to a bare
    # `docker_image` therefore lost every key silently: the Go2's
    # GO2_LOCAL_COSTMAP_FPS fell from 10 back to the launch default of 5 and
    # GO2_GLOBAL_COSTMAP_FPS from 10 to 2, with nothing reporting a downgrade
    # because the bridges publish either way. cyberwave-sim already substitutes
    # here (`DeclaredTopologyContainers.start`); the robot path did not.
    #
    # Same resolver that just picked `image` above, so the env comes from the
    # profile the image came from -- a cloud node cannot end up reading the
    # Jetson variant's values against an x86 image, which is silent because both
    # variants look plausible. That shared-resolver property is why
    # `select_driver_shared_env` exists rather than each caller re-matching.
    #
    # Precedence is unchanged and stays the launcher's: the declaration's own
    # `environment:` still wins (the image owns its graph), so this can answer a
    # placeholder the declaration left open but never overrule a value it states
    # outright.
    return (
        specs,
        select_driver_shared_env(drivers, child_registry_ids=child_registry_ids),
        shared_params,
    )


def _pull_driver_images_parallel(
    images: list[str],
    *,
    timeout: int = 600,
    watchdog: Optional[Any] = None,
    pull_contexts_by_image: Optional[dict[str, list[_PullDeliveryContext]]] = None,
    token: Optional[str] = None,
    heartbeat_interval_seconds: float = 5.0,
    heartbeat_extend_seconds: float = 30.0,
) -> dict[str, bool]:
    """Pull unique driver images in parallel with byte-aware progress logging.

    Returns ``image -> success``.  Images already present locally are
    still re-pulled to pick up newer tags, but a failure with a local
    copy on disk is treated as success. A local build already on the host
    (a ``local`` tag, see ``_use_local_build``) is never pulled.

    When *pull_contexts_by_image* is provided, byte-level progress
    is fanned out to every twin sharing the image (alert metadata +
    ``driverlog`` MQTT topic).  When *watchdog* is provided, the
    heartbeat sends ``EXTEND_TIMEOUT_USEC`` and a phase-aware
    ``STATUS=`` notification on every interval; that's what keeps
    ``TimeoutStartSec`` from killing the service mid-download (CYB-2049).

    *heartbeat_interval_seconds* / *heartbeat_extend_seconds* are
    exposed for tests; production defaults (5 s / 30 s) are unchanged.
    """
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace

    unique_images = list(dict.fromkeys(images))
    if not unique_images:
        return {}

    results: dict[str, bool] = {}
    for image in [img for img in unique_images if _use_local_build(img)]:
        logger.info("Using the local build of %s; local-only tags are not pulled", image)
        results[image] = True
        unique_images.remove(image)
    # A tag that names one build needs no pull when the build is already here: a staged
    # update's images, and every driver on a restart.
    for image in [img for img in unique_images if _image_is_pinned(img)]:
        if _docker_image_exists_locally(image):
            logger.info("Using the local copy of %s; its tag names one build", image)
            results[image] = True
            unique_images.remove(image)
    if not unique_images:
        return results
    contexts_map = pull_contexts_by_image or {}

    # Worker threads write a *snapshot* (not the live tracker dataclass)
    # under ``progress_lock`` so the heartbeat thread can never see a
    # torn read of e.g. ``downloaded_bytes`` paired with ``total_bytes``
    # from the next update.
    progress_lock = threading.Lock()
    progress_by_image: dict[str, _DockerPullProgress] = {}

    def _pull_one(image: str) -> tuple[str, bool]:
        if shutdown_event.is_set():
            return image, False

        def _record(progress: _DockerPullProgress) -> None:
            snapshot = replace(progress)
            with progress_lock:
                progress_by_image[image] = snapshot

        try:
            _pull_docker_image_with_progress_multi(
                image,
                contexts=contexts_map.get(image, []),
                token=token,
                timeout=timeout,
                on_progress=_record,
            )
            return image, True
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, OSError):
            return image, False
        except Exception:
            logger.exception("Unexpected error pulling driver image %s", image)
            return image, False

    logger.info(
        "Pulling %d unique driver image(s) in parallel: %s",
        len(unique_images),
        ", ".join(unique_images),
    )

    futures_map: dict[Any, str] = {}
    with ThreadPoolExecutor(max_workers=min(len(unique_images), 4)) as pool:
        for img in unique_images:
            future = pool.submit(_pull_one, img)
            futures_map[future] = img

        pending = set(futures_map.keys())
        while pending:
            done_batch: set[Any] = set()
            for future in list(pending):
                if future.done():
                    done_batch.add(future)
            if done_batch:
                for future in done_batch:
                    pending.discard(future)
                    img = futures_map[future]
                    img_name, pulled = future.result()
                    if pulled:
                        logger.info("Pulled %s", img_name)
                        driver_update_state.record_pull(img_name)
                        results[img_name] = True
                    elif _docker_image_exists_locally(img_name):
                        logger.warning(
                            "Pull failed for %s; using local copy", img_name
                        )
                        results[img_name] = True
                    else:
                        logger.error("Failed to pull %s and no local copy", img_name)
                        results[img_name] = False
            else:
                pulling_names = [futures_map[f] for f in pending]
                with progress_lock:
                    summaries = [
                        progress_by_image[img].format_summary()
                        if img in progress_by_image
                        else f"{img} starting"
                        for img in pulling_names
                    ]
                status_line = "; ".join(summaries)
                logger.info("Still pulling: %s", status_line)
                if watchdog is not None and not shutdown_event.is_set():
                    watchdog.extend_timeout(heartbeat_extend_seconds)
                    watchdog.notify_status(f"Pulling: {status_line}")
                time.sleep(heartbeat_interval_seconds)

    if watchdog is not None:
        watchdog.notify_status("Driver image pull complete")

    pulled_count = sum(1 for v in results.values() if v)
    failed_count = len(results) - pulled_count
    if failed_count:
        logger.warning(
            "Image pull complete: %d succeeded, %d failed", pulled_count, failed_count
        )
    else:
        logger.info("All %d driver image(s) ready", pulled_count)

    return results


def _inspect_driver_container(container_name: str) -> Optional[dict[str, Any]]:
    """Return raw ``docker inspect`` payload for one driver container."""
    if not shutil.which("docker"):
        return None
    try:
        result = subprocess.run(
            ["docker", "inspect", container_name],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return None

    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        logger.warning("Invalid docker inspect JSON for container %s", container_name)
        return None
    if not isinstance(payload, list) or not payload:
        return None
    inspect_data = payload[0]
    return inspect_data if isinstance(inspect_data, dict) else None


def _resolve_container_twin_uuid(
    container_name: str, inspect_data: Optional[dict[str, Any]] = None
) -> Optional[str]:
    """Resolve twin UUID for a driver container from cache or inspect env vars."""
    cached = _CONTAINER_TWIN_MAP.get(container_name)
    if cached:
        return cached

    config = (inspect_data or {}).get("Config")
    envs = config.get("Env") if isinstance(config, dict) else None
    if not isinstance(envs, list):
        return None
    for env in envs:
        if not isinstance(env, str):
            continue
        if not env.startswith("CYBERWAVE_TWIN_UUID="):
            continue
        twin_uuid = env.split("=", 1)[1].strip()
        if twin_uuid:
            _CONTAINER_TWIN_MAP[container_name] = twin_uuid
            return twin_uuid
    return None


def _resolve_container_driver_image(
    inspect_data: Optional[dict[str, Any]] = None,
) -> Optional[str]:
    """Resolve the configured driver image for a container from inspect data."""
    config = (inspect_data or {}).get("Config")
    config_image = config.get("Image") if isinstance(config, dict) else None
    if isinstance(config_image, str) and config_image.strip():
        return config_image.strip()

    image_id = (inspect_data or {}).get("Image")
    if isinstance(image_id, str) and image_id.strip():
        return image_id.strip()
    return None


def _track_container_restarts(container_name: str, restart_count: int) -> tuple[int, int]:
    """Track per-container restart events and return (new_restarts, restarts_in_window)."""
    # Monotonic: a device without an RTC battery boots at its last saved time
    # and NTP then steps the clock, which on wall time skews this window.
    now = now_monotonic()
    window_start = now - DRIVER_RESTART_LOOP_WINDOW_SECONDS
    history = _CONTAINER_RESTART_HISTORY.setdefault(container_name, deque())
    while history and history[0] < window_start:
        history.popleft()

    previous_count = _CONTAINER_LAST_RESTART_COUNT.get(container_name)
    _CONTAINER_LAST_RESTART_COUNT[container_name] = restart_count
    if previous_count is None:
        return 0, len(history)

    if restart_count < previous_count:
        # Container was recreated; reset local restart tracking baseline.
        history.clear()
        return 0, 0

    new_restarts = restart_count - previous_count
    if new_restarts > 0:
        for _ in range(min(new_restarts, DRIVER_RESTART_LOOP_THRESHOLD + 1)):
            history.append(now)
        while history and history[0] < window_start:
            history.popleft()
    return new_restarts, len(history)


def _container_health_status(container_name: str) -> tuple[bool, str]:
    """``(the container exists, its health status)`` for one driver container.

    A named indirection rather than a plain alias: the launch loop's tests swap
    this out for a scripted probe, which only works while the lookup happens at
    call time.
    """
    return health_gating.container_health_status(container_name)


def _defer_health_gated_twins(driver_specs: list[Any]) -> list[Any]:
    """Move every twin with a ``service_healthy`` dependency to the end.

    The launch loop is serial across EVERY twin on the edge and waits inline for
    each health-gated dependency. ``HealthGate``'s memo bounds what one dead
    dependency costs (once per pass rather than once per dependent -- four times
    over on the Go2 graph); it does not bound WHO pays it. A Go2 whose plant
    never becomes healthy held every camera on the edge behind it for the full
    timeout, and whether that happened at all depended on the order the backend
    happened to return twins in. Afterwards, ungated twins always start first.

    By TWIN, not by spec. ``depends_on`` only ever names services of the same
    twin -- the loop resolves it as
    ``driver_container_name(spec.twin_uuid, dependency)`` -- so moving a whole
    twin preserves every dependency relationship, and both comprehensions are
    stable so ``_order_by_dependencies``' sequence survives inside each twin.
    Per-spec would hoist the ungated ``plant`` away from its five siblings:
    still correct, but it interleaves one robot across the whole pass and makes
    the logs unreadable.

    Call this immediately after ``driver_specs`` is built and BEFORE pass 1b.
    ``alert_by_spec_index`` and everything derived from it
    (``pull_contexts_by_image``, the post-pull metadata update, the Jetson
    fallback contexts, the launch loop itself) are keyed by position in this
    list, so reordering after any of those exist attaches every alert to the
    wrong twin.

    What this does NOT do is bound the tail: N sick twins still cost up to N
    timeouts between them, they are just no longer in front of the healthy ones.
    """
    gated = {
        spec.twin_uuid
        for spec in driver_specs
        if any(
            condition == "service_healthy"
            for condition in (getattr(spec, "depends_on", None) or {}).values()
        )
    }
    if not gated:
        return driver_specs

    ungated_specs = [s for s in driver_specs if s.twin_uuid not in gated]
    logger.info(
        "Deferring %d health-gated twin(s) behind %d ungated driver(s): %s",
        len(gated),
        len(ungated_specs),
        ",".join(sorted(uuid[:8] for uuid in gated)),
    )
    return ungated_specs + [s for s in driver_specs if s.twin_uuid in gated]


def _health_gate(watchdog: Optional[Any] = None) -> health_gating.HealthGate:
    """One gate per launch pass, wired to this module's probe and logger.

    Per PASS, not per service: the gate's whole job is to spend a dependency's
    health budget once rather than once per dependent.
    """
    return health_gating.HealthGate(
        probe=_container_health_status,
        watchdog=watchdog,
        log=logger,
    )


def _stop_driver_container(container_name: str) -> bool:
    """Stop one flapping driver container and disable its restart policy."""
    try:
        subprocess.run(
            ["docker", "update", "--restart=no", container_name],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        # Best-effort: continue with stop even if update is not available.
        logger.debug("Could not set restart=no for %s", container_name, exc_info=True)

    try:
        subprocess.run(
            ["docker", "stop", container_name],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        _CONTAINER_LOG_THREADS.pop(container_name, None)
        _CONTAINER_LOG_LAST_SEEN.pop(container_name, None)
        _CONTAINER_RESTART_POLICY[container_name] = "no"
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("Failed to stop flapping driver container %s: %s", container_name, exc)
        return False


def _build_driver_restart_loop_message(
    *,
    twin_name: str,
    container_name: str,
    restart_count: int,
    restart_window_count: int,
) -> str:
    return (
        f"Driver container '{container_name}' for twin '{twin_name}' restarted "
        f"{restart_window_count} times in the last "
        f"{int(DRIVER_RESTART_LOOP_WINDOW_SECONDS)} seconds "
        f"(total restarts reported by Docker: {restart_count}). "
        f"The container was stopped, and Edge Core will start it again in "
        f"{int(_FLAP_REVIVAL_BACKOFF_INITIAL_SECONDS // 60)} minutes, then at "
        f"growing intervals up to {int(_FLAP_REVIVAL_BACKOFF_MAX_SECONDS // 60)} "
        f"minutes, until it has run for {int(_FLAP_STABLE_RUN_SECONDS // 60)} "
        f"minutes. Stop the twin's driver before working on the robot. "
        f"Troubleshooting: {DRIVER_TROUBLESHOOTING_URL}"
    )


# Drivers the flap detector stopped. They used to stay down until edge-core
# restarted, yet a crash loop is often caused outside the driver (an unplugged
# device, a dead uplink), so revival brings them back on a capped backoff: 2 min
# after the stop, doubling with each revival up to 30 min. The record is dropped
# once the container has kept running for 10 min, however it came back, or after
# six revivals in a row that find no spec for it. The restart-loop alert goes out once
# per such episode, not once per revival; one no stop could deliver goes out at revival.
_FLAP_REVIVAL_BACKOFF_INITIAL_SECONDS = 120.0
_FLAP_REVIVAL_BACKOFF_MAX_SECONDS = 1800.0
_FLAP_STABLE_RUN_SECONDS = 600.0
# A pass whose asset lookup failed also finds no spec, so one miss proves nothing.
# Six misses on the capped backoff take about 90 min, which rides out a backend
# outage and still forgets a service that really left the topology.
_FLAP_FORGET_AFTER_MISSES = 6


@dataclass
class _FlapStop:
    backoff: float
    due_at: float  # monotonic; revival waits until then
    revivals: int = 0
    no_spec_passes: int = 0  # revival passes that found no spec for the container
    image: Optional[str] = None  # image ID, kept from image GC while the record lives
    alerted: bool = False  # an alert for this episode reached the backend
    # (twin, message) of the last stop's alert that the backend did not get
    undelivered_alert: Optional[tuple[str, str]] = None


_FLAP_STOPPED: dict[str, _FlapStop] = {}


def _record_flap_stop(container_name: str, inspect_data: dict[str, Any]) -> bool:
    """Schedule the revival of a container the flap detector stopped; True for a new episode."""
    now = time.monotonic()
    image = inspect_data.get("Image")
    image = image if isinstance(image, str) and image else None
    record = _FLAP_STOPPED.get(container_name)
    if record is None:
        _FLAP_STOPPED[container_name] = _FlapStop(
            backoff=_FLAP_REVIVAL_BACKOFF_INITIAL_SECONDS,
            due_at=now + _FLAP_REVIVAL_BACKOFF_INITIAL_SECONDS,
            image=image,
        )
        return True
    record.due_at = now + record.backoff
    record.image = image or record.image
    logger.warning(
        "Driver container %s flapped again after %d revival(s); next revival in %ds",
        container_name,
        record.revivals,
        int(record.backoff),
    )
    return False


def _note_flap_revival(container_name: str, now: float) -> None:
    """Count a revival of a flap-stopped container and double its backoff."""
    record = _FLAP_STOPPED.get(container_name)
    if record is None:
        return
    record.revivals += 1
    record.backoff = min(record.backoff * 2, _FLAP_REVIVAL_BACKOFF_MAX_SECONDS)
    # A launch that fails leaves the container down; this spaces out the next try.
    record.due_at = now + record.backoff


def _flap_stopped_images() -> set[str]:
    # Staging reads this from its worker thread while the loop thread adds and
    # drops records; list() copies the values without yielding to it.
    return {record.image for record in list(_FLAP_STOPPED.values()) if record.image}


def _send_restart_loop_alert(twin_uuid: str, message: str) -> None:
    _send_alert_for_twin(
        twin_uuid,
        "Driver restart loop detected",
        message,
        "driver_restart_loop",
        severity="error",
    )


def _send_undelivered_flap_alert(container_name: str) -> None:
    """Send the alert of an episode whose every stop happened while the backend was down."""
    flap = _FLAP_STOPPED.get(container_name)
    if flap is None or flap.alerted or flap.undelivered_alert is None:
        return
    twin_uuid, message = flap.undelivered_alert
    try:
        _send_restart_loop_alert(
            twin_uuid,
            f"{message} It was stopped while the backend was unreachable and is being "
            "revived now.",
        )
    except Exception as exc:
        # Kept for the next stop or revival of the episode.
        logger.warning(
            "Failed to send the delayed restart-loop alert for twin %s (container=%s): %s",
            twin_uuid,
            container_name,
            exc,
        )
        return
    flap.alerted = True
    flap.undelivered_alert = None


def _container_running(inspect_data: dict[str, Any]) -> bool:
    state = inspect_data.get("State")
    return isinstance(state, dict) and state.get("Running") is True


def _seconds_since_started(inspect_data: dict[str, Any]) -> float:
    """How long the container has run since docker last started it; 0 when unknown."""
    state = inspect_data.get("State")
    started_ns = parse_docker_timestamp_ns(
        str((state if isinstance(state, dict) else {}).get("StartedAt") or "")
    )
    if started_ns is None:
        return 0.0
    return max(0.0, time.time() - started_ns / 1e9)


def reconcile_driver_restart_failures() -> dict[str, int]:
    """Detect flapping drivers and stop them after too many restarts.

    A stopped driver is revived later on a backoff, see :data:`_FLAP_STOPPED`.
    """
    all_containers = _list_driver_containers(include_stopped=True)
    active_names = set(all_containers)

    for stale in set(_CONTAINER_LAST_RESTART_COUNT) - active_names:
        _CONTAINER_LAST_RESTART_COUNT.pop(stale, None)
    for stale in set(_CONTAINER_RESTART_HISTORY) - active_names:
        _CONTAINER_RESTART_HISTORY.pop(stale, None)
    # A flap-stopped container a failed revival removed stays mapped and
    # due; one this edge no longer manages (its twin unlinked) is dropped.
    for stale in set(_FLAP_STOPPED) - set(_CONTAINER_TWIN_MAP):
        _FLAP_STOPPED.pop(stale, None)

    summary = {"inspected": 0, "flapping": 0, "stopped": 0, "alerts_sent": 0}
    for container_name in all_containers:
        inspect_data = _inspect_driver_container(container_name)
        if not inspect_data:
            continue
        summary["inspected"] += 1

        # Uptime comes from docker, so it holds whoever started the container
        # (a revival, an activation, an operator), and a docker restart resets it.
        if (
            container_name in _FLAP_STOPPED
            and _container_running(inspect_data)
            and _seconds_since_started(inspect_data) >= _FLAP_STABLE_RUN_SECONDS
        ):
            del _FLAP_STOPPED[container_name]
            logger.info(
                "Driver container %s has run %ds since its last start; flap backoff reset",
                container_name,
                int(_FLAP_STABLE_RUN_SECONDS),
            )

        try:
            restart_count = int(inspect_data.get("RestartCount") or 0)
        except (TypeError, ValueError):
            restart_count = 0
        new_restarts, restarts_in_window = _track_container_restarts(container_name, restart_count)
        if new_restarts <= 0:
            continue
        if restarts_in_window <= DRIVER_RESTART_LOOP_THRESHOLD:
            continue

        state = inspect_data.get("State") if isinstance(inspect_data.get("State"), dict) else {}
        state_status = str(state.get("Status", "")).lower()
        state_error = str(state.get("Error", "")).strip()
        twin_uuid = _resolve_container_twin_uuid(container_name, inspect_data)
        twin_name = f"twin-{(twin_uuid or 'unknown')[:8]}"
        summary["flapping"] += 1

        stopped = _stop_driver_container(container_name)
        if stopped:
            summary["stopped"] += 1
        _record_flap_stop(container_name, inspect_data)
        flap = _FLAP_STOPPED[container_name]

        _CONTAINER_RESTART_HISTORY.pop(container_name, None)
        logger.error(
            (
                "Driver container %s exceeded restart threshold (%d > %d in %ss). "
                "status=%s docker_error=%s stopped=%s"
            ),
            container_name,
            restarts_in_window,
            DRIVER_RESTART_LOOP_THRESHOLD,
            int(DRIVER_RESTART_LOOP_WINDOW_SECONDS),
            state_status or "unknown",
            state_error or "none",
            stopped,
        )

        # One alert per episode. A stop while the backend is unreachable cannot
        # deliver it, so a later stop in the same episode, or its revival, sends it.
        if not twin_uuid or flap.alerted:
            continue
        message = _build_driver_restart_loop_message(
            twin_name=twin_name,
            container_name=container_name,
            restart_count=restart_count,
            restart_window_count=restarts_in_window,
        )
        try:
            _send_restart_loop_alert(twin_uuid, message)
            flap.alerted = True
            flap.undelivered_alert = None
            summary["alerts_sent"] += 1
        except Exception as exc:
            flap.undelivered_alert = (twin_uuid, message)
            logger.warning(
                "Failed to send restart-loop alert for twin %s (container=%s): %s",
                twin_uuid,
                container_name,
                exc,
            )
    return summary


_DRIVER_HEALTH_PREVIOUS: dict[str, str] = {}
_DRIVER_HEALTH_STALE = False


def reconcile_driver_health_for_worker() -> dict[str, str]:
    """Check whether any driver container has gone down since the last cycle.

    Returns a mapping of ``container_name -> status`` for all tracked drivers.
    When a driver transitions from ``running`` to ``exited``/``dead``/``none``,
    a warning is logged and an alert is sent to the corresponding twin.

    This complements ``reconcile_driver_restart_failures`` which handles
    crash-loop detection — this function catches clean exits and removals.

    Note: if a driver is stopped by the restart-loop handler in the same
    reconcile cycle, both this function and the restart handler may send
    alerts.  The alert types differ (``driver_health`` vs
    ``driver_restart_loop``), so this is informative rather than redundant.
    """
    global _DRIVER_HEALTH_STALE
    running = _list_driver_containers_or_none(include_stopped=False)
    all_containers = _list_driver_containers_or_none(include_stopped=True)
    _DRIVER_HEALTH_STALE = running is None or all_containers is None
    if _DRIVER_HEALTH_STALE:
        return dict(_DRIVER_HEALTH_PREVIOUS)
    known = set(_DRIVER_HEALTH_PREVIOUS.keys())

    statuses: dict[str, str] = {}
    for name in set(all_containers) | known:
        if name in running:
            statuses[name] = "running"
        elif name in all_containers:
            statuses[name] = "down"
        else:
            statuses[name] = "removed"

    for name, status in statuses.items():
        prev = _DRIVER_HEALTH_PREVIOUS.get(name)
        if prev == "running" and status in {"down", "removed"}:
            twin_uuid = _CONTAINER_TWIN_MAP.get(name)
            logger.warning(
                "Driver container %s (twin %s) went %s while worker may be running",
                name,
                (twin_uuid or "unknown")[:8],
                status,
            )
            # A revived flap-stopped driver that flaps again was alerted on
            # for its episode already.
            flap = _FLAP_STOPPED.get(name)
            if twin_uuid and not (flap is not None and flap.revivals):
                try:
                    _send_alert_for_twin(
                        twin_uuid,
                        "Driver container stopped",
                        f"Driver container '{name}' is no longer running ({status}). "
                        f"Frames from this camera will not be available to the worker.",
                        "driver_health",
                        severity="warning",
                    )
                except Exception as exc:
                    logger.debug("Could not send driver-down alert: %s", exc)

    _DRIVER_HEALTH_PREVIOUS.clear()
    _DRIVER_HEALTH_PREVIOUS.update(statuses)
    return statuses


# Debounce state for ``reconcile_driver_revival``.  Module-level so the
# 60s minimum gap between revival attempts persists across loop ticks.
# A monotonic timestamp is used so wall-clock jumps cannot bypass the
# debounce.
_LAST_REVIVAL_ATTEMPT_AT: Optional[float] = None
_REVIVAL_BACKOFF_SECONDS = 60
_REMOVED_REVIVAL_GRACE_SECONDS = 300.0
_REMOVED_SINCE: dict[str, float] = {}
# Consecutive revival passes without a spec for a removed container: one miss may be a
# swallowed backend error, not an unlinked twin.
_REMOVED_MISSES: dict[str, int] = {}
_REMOVED_FORGET_AFTER_MISSES = 3


def _removed_containers_due(now: float) -> list[str]:
    raw = get_runtime_env_var("CYBERWAVE_DRIVER_REMOVED_REVIVAL_SECONDS", None)
    try:
        grace = float(raw) if raw not in (None, "") else _REMOVED_REVIVAL_GRACE_SECONDS
    except (TypeError, ValueError):
        grace = _REMOVED_REVIVAL_GRACE_SECONDS
    removed = {
        name
        for name, status in _DRIVER_HEALTH_PREVIOUS.items()
        if status == "removed"
        and name in _CONTAINER_TWIN_MAP
        and (
            _CONTAINER_RESTART_POLICY.get(name) != "no"
            or name in _RESTART_FLOOR_DEFERRED
            or name in _FLAP_STOPPED
        )
    }
    for name in [n for n in _REMOVED_SINCE if n not in removed]:
        del _REMOVED_SINCE[name]
        _REMOVED_MISSES.pop(name, None)
    for name in removed:
        _REMOVED_SINCE.setdefault(name, now)
    if grace <= 0:
        return []
    return sorted(name for name in removed if now - _REMOVED_SINCE[name] >= grace)


def reconcile_driver_revival(
    *,
    skip_revival: bool = False,
    watchdog: Optional[Any] = None,
) -> dict[str, int]:
    """Re-spawn driver containers that exited cleanly.

    Reads the driver health snapshot populated by
    :func:`reconcile_driver_health_for_worker` earlier in the same
    runtime-loop tick.  When at least one driver is in ``down`` state
    (the container still exists but is not running — e.g. clean exit
    via SIGTERM) and the debounce window has elapsed, re-runs
    :func:`fetch_and_run_twin_drivers` to bring the missing container
    back up.

    Fully removed containers are revived after :data:`_REMOVED_REVIVAL_GRACE_SECONDS`.

    Only containers that this edge-core process started (tracked in
    ``_CONTAINER_TWIN_MAP``) are eligible for revival.  Any other stopped
    driver container is treated as an orphan and skipped, otherwise every
    revival cycle would re-run :func:`fetch_and_run_twin_drivers` — which
    forcibly recreates the *currently healthy* drivers as a side effect of
    iterating linked twins (CYB-2231).

    This complements:

    * :func:`reconcile_driver_restart_failures` — only *stops* flapping
      drivers; it never starts anything.
    * The Docker ``--restart unless-stopped`` policy on driver
      containers — ``unless-stopped`` does not auto-revive containers
      that exited cleanly (exit 0 after SIGTERM), only crashed ones.

    Without this reconciler a driver that's stopped via ``docker stop``
    (or by ``_graceful_shutdown`` followed by an edge-core restart that
    didn't actually re-run boot-time startup) stays down forever.

    Caller-supplied *skip_revival* lets the runtime loop opt out for one
    tick — used when the flap detector just stopped a driver, so we
    don't immediately undo its decision.

    A ``restart: "no"`` service stays down even once pruned, unless its
    relaunch was refused on its floor; one with a ``min_restart_interval_s``
    floor waits until the floor has passed. One the flap detector stopped
    comes back once its backoff has passed (see :data:`_FLAP_STOPPED`).

    The relaunch runs on the images already on disk (only a missing one is
    pulled) and forwards *watchdog*: this runs inside the runtime loop, whose
    watchdog a long pull would outlast. Nothing is relaunched while the
    backend is unreachable, since a launch needs it.

    Returns a summary dict.  All values default to 0 so callers can log
    a single line regardless of which branch fired.
    """
    global _LAST_REVIVAL_ATTEMPT_AT
    summary = {
        "down": 0,
        "skipped_orphan": 0,
        "skipped_restart_no": 0,
        "skipped_restart_floor": 0,
        "skipped_flap_protection": 0,
        "skipped_flap_backoff": 0,
        "skipped_debounce": 0,
        "skipped_no_credentials": 0,
        "skipped_backend_unreachable": 0,
        "revived_attempted": 0,
    }
    if _DRIVER_HEALTH_STALE:
        return summary

    now = time.monotonic()
    all_down_names = [n for n, s in _DRIVER_HEALTH_PREVIOUS.items() if s == "down"]
    all_down_names += _removed_containers_due(now)
    if not all_down_names:
        return summary

    # Skip stopped containers we don't manage.  ``_CONTAINER_TWIN_MAP`` is
    # populated only when this process successfully starts a driver, so
    # membership identifies containers belonging to twins currently linked
    # to this edge.  Without this filter, a leftover stopped container from
    # an unlinked twin keeps re-triggering ``fetch_and_run_twin_drivers``
    # and force-recreating the healthy drivers via the idempotent
    # ``docker rm -f`` step (CYB-2231).
    orphan_names = [n for n in all_down_names if n not in _CONTAINER_TWIN_MAP]
    down_names = [n for n in all_down_names if n in _CONTAINER_TWIN_MAP]
    if orphan_names:
        summary["skipped_orphan"] = len(orphan_names)
        logger.debug(
            "Driver revival ignoring %d orphan stopped container(s) "
            "(twin no longer linked to this edge): %s",
            len(orphan_names),
            ", ".join(orphan_names),
        )
    if not down_names:
        return summary
    summary["down"] = len(down_names)

    if skip_revival:
        summary["skipped_flap_protection"] = len(down_names)
        return summary

    if cloud_reconciliation_paused():
        summary["skipped_backend_unreachable"] = len(down_names)
        return summary

    if (
        _LAST_REVIVAL_ATTEMPT_AT is not None
        and (now - _LAST_REVIVAL_ATTEMPT_AT) < _REVIVAL_BACKOFF_SECONDS
    ):
        summary["skipped_debounce"] = len(down_names)
        return summary

    # An activation recreates its twin's containers itself.
    down_names = [
        name
        for name in down_names
        if not driver_activation_in_progress(_CONTAINER_TWIN_MAP.get(name, ""))
    ]
    if not down_names:
        return summary

    # After the debounce: it inspects every down container.
    down_names = _revivable_driver_containers(down_names, summary)
    if not down_names:
        return summary

    token = load_token()
    fingerprint = load_saved_fingerprint()
    environment_uuid = load_environment_uuid()
    if not (token and fingerprint and environment_uuid):
        summary["skipped_no_credentials"] = len(down_names)
        return summary

    last_attempt_at = _LAST_REVIVAL_ATTEMPT_AT
    _LAST_REVIVAL_ATTEMPT_AT = now
    # Containers handed to the scoped pass, not ones it launched: a down
    # container whose service has left the topology matches no spec.
    summary["revived_attempted"] = len(down_names)

    logger.info(
        "Reviving %d down driver container(s): %s",
        len(down_names),
        ", ".join(down_names),
    )
    twins_by_name = {name: _CONTAINER_TWIN_MAP.get(name, "") for name in down_names}
    revived_twins = set(twins_by_name.values())
    if not begin_loop_launch(revived_twins):
        return summary
    # The state each flap record had before this attempt, given back if the
    # attempt cannot reach the backend: that is not a revival.
    flap_before = {
        name: (record.revivals, record.backoff, record.due_at)
        for name in down_names
        if (record := _FLAP_STOPPED.get(name)) is not None
    }
    for name in down_names:
        _note_flap_revival(name, now)
    try:
        # Only the down containers: launching recreates its container, so an
        # unscoped pass would restart every healthy sibling as well.
        results = fetch_and_run_twin_drivers(
            token,
            environment_uuid,
            fingerprint,
            watchdog=watchdog,
            only_container_names=set(down_names),
            pull_images=False,
        )
    except Exception as exc:
        if note_cloud_failure(exc):
            # Nothing was launched. The breaker spaces out the retry, and the
            # first pass after the backend answers revives the drivers.
            _LAST_REVIVAL_ATTEMPT_AT = last_attempt_at
            for name, (revivals, backoff, due_at) in flap_before.items():
                record = _FLAP_STOPPED.get(name)
                if record is not None:
                    record.revivals, record.backoff, record.due_at = revivals, backoff, due_at
        else:
            logger.exception("Driver revival run failed")
        return summary
    finally:
        end_loop_launch(revived_twins)
    # After the launch, so the report does not delay the robot coming back.
    for name in down_names:
        _send_undelivered_flap_alert(name)

    launched = {
        driver_container_name(result["twin_uuid"], result.get("service_name"))
        for result in results or []
    }
    for name in down_names:
        if _DRIVER_HEALTH_PREVIOUS.get(name) != "removed":
            _note_flap_revival_outcome(name, launched=name in launched)
            continue
        if name in launched:
            _REMOVED_MISSES.pop(name, None)
            continue
        # A failed flap revival removes its container, so a flap-stopped
        # driver usually lands here; it keeps the longer outage allowance.
        forget_after = (
            _FLAP_FORGET_AFTER_MISSES if name in _FLAP_STOPPED else _REMOVED_FORGET_AFTER_MISSES
        )
        misses = _REMOVED_MISSES.get(name, 0) + 1
        if misses < forget_after:
            _REMOVED_MISSES[name] = misses
            logger.info(
                "Removed driver container %s got no spec (%d/%d); retrying before forgetting it",
                name,
                misses,
                forget_after,
            )
            continue
        logger.info("Forgetting removed driver container %s: no linked twin declares it", name)
        _forget_driver_container(name)

    # A launch that fails after create removes the container and unmaps it.
    # Keep a flap-stopped one mapped, so its record outlives the stale sweep
    # and the removed-container path revives it again on its backoff.
    for name in down_names:
        if name in _FLAP_STOPPED and twins_by_name[name]:
            _CONTAINER_TWIN_MAP.setdefault(name, twins_by_name[name])

    return summary


def _note_flap_revival_outcome(name: str, *, launched: bool) -> None:
    """Drop the flap record of a container no linked twin declares any more.

    Its service has left the topology, so revival would retry it forever and
    the record would keep it from the prune and its image from image GC.
    """
    flap = _FLAP_STOPPED.get(name)
    if flap is None:
        return
    if launched:
        flap.no_spec_passes = 0
        return
    flap.no_spec_passes += 1
    if flap.no_spec_passes < _FLAP_FORGET_AFTER_MISSES:
        return
    logger.info("Dropping the flap record of driver container %s: no linked twin declares it", name)
    del _FLAP_STOPPED[name]


def _forget_driver_container(name: str) -> None:
    _FLAP_STOPPED.pop(name, None)
    _CONTAINER_TWIN_MAP.pop(name, None)
    _CONTAINER_RESTART_POLICY.pop(name, None)
    _DRIVER_HEALTH_PREVIOUS.pop(name, None)
    _REMOVED_SINCE.pop(name, None)
    _REMOVED_MISSES.pop(name, None)


def _restart_floor_seconds(inspect: dict[str, Any]) -> int:
    from .docker_helpers import MIN_RESTART_INTERVAL_LABEL

    config = inspect.get("Config") if isinstance(inspect.get("Config"), dict) else {}
    labels = config.get("Labels") if isinstance(config.get("Labels"), dict) else {}
    try:
        return int(labels.get(MIN_RESTART_INTERVAL_LABEL) or 0)
    except (TypeError, ValueError):
        return 0


def _revivable_driver_containers(down_names: list[str], summary: dict[str, int]) -> list[str]:
    """The down containers revival may recreate now, counting the rest in *summary*.

    An uninspectable container is judged on the restart policy it was launched with.
    """
    from .docker_helpers import docker_inspect
    from .driver_launcher import _restart_floor_decision

    eligible: list[str] = []
    now = time.monotonic()
    for name in down_names:
        flap = _FLAP_STOPPED.get(name)
        if flap is not None and now < flap.due_at:
            summary["skipped_flap_backoff"] += 1
            logger.debug(
                "Driver container %s was stopped for flapping; revival in %ds",
                name,
                int(flap.due_at - now),
            )
            continue
        inspect = docker_inspect(name)
        if isinstance(inspect, dict):
            host_config = inspect.get("HostConfig")
            host_config = host_config if isinstance(host_config, dict) else {}
            policy = host_config.get("RestartPolicy")
            policy = policy if isinstance(policy, dict) else {}
            restart = str(policy.get("Name") or "")
        else:
            inspect = {}
            restart = _CONTAINER_RESTART_POLICY.get(name, "")
        # restart=no is about the driver exiting on its own, not about the
        # stop-then-refuse edge-core did itself (a restart inside the floor),
        # nor about the flap detector's stop.
        if restart == "no" and name not in _RESTART_FLOOR_DEFERRED and flap is None:
            summary["skipped_restart_no"] += 1
            logger.debug(
                "Driver container %s exited and is declared restart=no; leaving it stopped",
                name,
            )
            continue
        floor_s = _restart_floor_seconds(inspect)
        if floor_s > 0:
            decision, detail = _restart_floor_decision(inspect, min_restart_interval_s=floor_s)
            if decision == "refuse":
                summary["skipped_restart_floor"] += 1
                logger.debug(
                    "Driver container %s finished too recently to restart; retry in %s s",
                    name,
                    detail.get("retry_after_s"),
                )
                continue
        eligible.append(name)
    return eligible


def _launch_deferred_by_restart_floor(spec: Any) -> bool:
    """Whether *spec*'s failed launch was refused only by its restart floor.

    Re-asks the launcher's question; a floor that has since passed reads as a failure.
    """
    floor_s = getattr(spec, "min_restart_interval_s", None)
    if not floor_s:
        return False
    from .docker_helpers import docker_inspect
    from .driver_launcher import _restart_floor_decision

    inspect = docker_inspect(driver_container_name(spec.twin_uuid, spec.service_name))
    decision, _ = _restart_floor_decision(inspect, min_restart_interval_s=floor_s)
    return decision == "refuse"


_cameras_json_mtime: Optional[float] = None
_edge_json_mtime: Optional[float] = None
_CAMERA_DRIFT_RESTART_LOCK = threading.Lock()
_CAMERA_DRIFT_RESTART_IN_PROGRESS = False


def _get_container_env_var(inspect_data: dict[str, Any], key: str) -> Optional[str]:
    """Extract a single env var value from ``docker inspect`` output."""
    config = inspect_data.get("Config") or {}
    for entry in config.get("Env") or []:
        if isinstance(entry, str) and entry.startswith(f"{key}="):
            return entry.split("=", 1)[1]
    return None


def _run_camera_config_drift_restart_worker(token: str) -> None:
    """Restart drivers in the background after a ``cameras.json`` change."""
    global _EDGE_RESTART_IN_PROGRESS, _CAMERA_DRIFT_RESTART_IN_PROGRESS

    with _EDGE_RESTART_LOCK:
        already_restarting = _EDGE_RESTART_IN_PROGRESS
        if not already_restarting:
            _EDGE_RESTART_IN_PROGRESS = True
    if already_restarting:
        logger.info("Skipping camera config drift restart: edge restart already in progress")
        # Nothing else clears the flag on this path, and it also refuses driver
        # activations, so leaving it set would answer every one of them with "busy".
        with _CAMERA_DRIFT_RESTART_LOCK:
            _CAMERA_DRIFT_RESTART_IN_PROGRESS = False
        return

    try:
        try:
            if not wait_for_driver_activations(ACTIVATION_WAIT_BEFORE_RESTART_SECONDS):
                logger.warning("Restarting drivers with a driver activation still running")
            _perform_edge_core_restart(token)
        except Exception:
            logger.exception("Camera config drift restart failed")
    finally:
        with _EDGE_RESTART_LOCK:
            _EDGE_RESTART_IN_PROGRESS = False
        with _CAMERA_DRIFT_RESTART_LOCK:
            _CAMERA_DRIFT_RESTART_IN_PROGRESS = False


def _start_camera_config_drift_restart(token: str) -> None:
    """Schedule a background driver restart to apply a camera config change."""
    global _CAMERA_DRIFT_RESTART_IN_PROGRESS

    with _CAMERA_DRIFT_RESTART_LOCK:
        if _CAMERA_DRIFT_RESTART_IN_PROGRESS:
            logger.info(
                "Camera config drift restart already scheduled; skipping duplicate"
            )
            return
        _CAMERA_DRIFT_RESTART_IN_PROGRESS = True

    worker = threading.Thread(
        target=_run_camera_config_drift_restart_worker,
        args=(token,),
        name="camera-config-drift-restart",
        daemon=True,
    )
    worker.start()


SENSOR_DEVICE_MISSING_ALERT = "sensor_device_missing"
_SENSOR_DEVICE_CHECKS_TO_FLIP = 2
_MISSING_SENSOR_DEVICES: dict[str, str] = {}
_SENSOR_DEVICE_STREAKS: dict[str, int] = {}
_SENSOR_DEVICE_ALERTS_CLEARED: set[str] = set()


def _resolve_sensor_device_alert(twin_uuid: str) -> bool:
    try:
        resolve_active_alerts_for_twin(twin_uuid, SENSOR_DEVICE_MISSING_ALERT, strict=True)
    except Exception:
        logger.warning(
            "Could not resolve %s for twin %s; retrying", SENSOR_DEVICE_MISSING_ALERT, twin_uuid
        )
        return False
    _SENSOR_DEVICE_ALERTS_CLEARED.add(twin_uuid)
    return True


def reconcile_sensor_device_presence(exists: Callable[[str], bool] = os.path.exists) -> None:
    """Alert while a managed camera twin's pinned ``/dev`` node is missing."""
    data = _read_cameras_config() or {}
    mapping = data.get("twin_to_device") if isinstance(data.get("twin_to_device"), dict) else {}
    managed_twins = set(_CONTAINER_TWIN_MAP.values())
    checked: set[str] = set()
    for twin_uuid in mapping:
        if twin_uuid not in managed_twins:
            continue
        device = _load_selected_camera_device(twin_uuid)
        if not device or not device.startswith("/dev/"):
            continue
        checked.add(twin_uuid)
        missing = not exists(device)
        if missing == (twin_uuid in _MISSING_SENSOR_DEVICES):
            _SENSOR_DEVICE_STREAKS.pop(twin_uuid, None)
            if not missing and twin_uuid not in _SENSOR_DEVICE_ALERTS_CLEARED:
                _resolve_sensor_device_alert(twin_uuid)
            continue
        streak = _SENSOR_DEVICE_STREAKS.get(twin_uuid, 0) + 1
        if streak < _SENSOR_DEVICE_CHECKS_TO_FLIP:
            _SENSOR_DEVICE_STREAKS[twin_uuid] = streak
            continue
        _SENSOR_DEVICE_STREAKS.pop(twin_uuid, None)
        if missing:
            _MISSING_SENSOR_DEVICES[twin_uuid] = device
            logger.warning("Pinned sensor device %s of twin %s is missing", device, twin_uuid)
            try:
                _send_alert_for_twin(
                    twin_uuid,
                    "Sensor device missing",
                    f"The pinned device {device} is not present on the edge host.",
                    SENSOR_DEVICE_MISSING_ALERT,
                    severity="error",
                    metadata={"device": device},
                )
            except Exception:
                logger.warning(
                    "Could not raise %s for twin %s", SENSOR_DEVICE_MISSING_ALERT, twin_uuid
                )
        else:
            logger.info("Pinned sensor device %s of twin %s is back", device, twin_uuid)
            if _resolve_sensor_device_alert(twin_uuid):
                del _MISSING_SENSOR_DEVICES[twin_uuid]

    for twin_uuid in [t for t in _SENSOR_DEVICE_STREAKS if t not in checked]:
        del _SENSOR_DEVICE_STREAKS[twin_uuid]
    for twin_uuid in [t for t in _MISSING_SENSOR_DEVICES if t not in checked]:
        if _resolve_sensor_device_alert(twin_uuid):
            del _MISSING_SENSOR_DEVICES[twin_uuid]


def reconcile_camera_config_drift() -> bool:
    """Detect ``cameras.json`` changes and restart the edge when a driver's device drifted.

    Compares the video device in ``cameras.json`` against what each running
    driver container was launched with.  When they diverge, the whole edge is
    restarted (``_perform_edge_core_restart``), not just the drifted driver.

    NOTE (CYB-2004): this function reads ``edge.json`` and ``cameras.json``
    mtimes alongside ``docker inspect`` env vars.  It does not inspect any
    ``edge_health`` payload, MQTT subscription, or per-stream
    ``stream_config`` block.  Changes to the ``edge_health`` schema are
    therefore behaviourally invisible here.  A regression test in
    ``tests/test_startup_core.py`` pins this property so a future
    refactor that would couple the two cannot land without an explicit
    edit to that test.

    Returns True if a background restart was scheduled.
    """
    global _cameras_json_mtime, _edge_json_mtime

    if platform.system() != "Linux":
        return False

    changed = False

    cameras_file = CONFIG_DIR / "cameras.json"
    if cameras_file.exists():
        try:
            current_mtime = cameras_file.stat().st_mtime
            if _cameras_json_mtime is None:
                _cameras_json_mtime = current_mtime
            elif current_mtime != _cameras_json_mtime:
                _cameras_json_mtime = current_mtime
                changed = True
        except OSError:
            pass

    if EDGE_JSON_FILE.exists():
        try:
            current_mtime = EDGE_JSON_FILE.stat().st_mtime
            if _edge_json_mtime is None:
                _edge_json_mtime = current_mtime
            elif current_mtime != _edge_json_mtime:
                _edge_json_mtime = current_mtime
                changed = True
        except OSError:
            pass

    if not changed:
        return False

    if not cameras_file.exists() and not EDGE_JSON_FILE.exists():
        return False

    # Fallback to the legacy global device when no per-twin mapping exists;
    # otherwise each container is compared against the device its twin is
    # bound to.
    fallback_device = _load_selected_camera_device()

    containers = _list_running_driver_containers()
    stale_containers: list[str] = []
    restart_reason_device = fallback_device

    for container_name in containers:
        inspect_data = _inspect_driver_container(container_name)
        if not inspect_data:
            continue
        current_device = _get_container_env_var(
            inspect_data, "CYBERWAVE_METADATA_VIDEO_DEVICE"
        )
        if current_device is None:
            continue
        container_twin_uuid = _get_container_env_var(
            inspect_data, "CYBERWAVE_TWIN_UUID"
        )
        desired_device = (
            _load_selected_camera_device(container_twin_uuid)
            if container_twin_uuid
            else fallback_device
        ) or fallback_device
        if desired_device is None:
            continue
        if current_device != desired_device:
            logger.info(
                "Camera config drift detected for %s (twin=%s): "
                "container has %s, cameras.json wants %s",
                container_name,
                container_twin_uuid or "<unknown>",
                current_device,
                desired_device,
            )
            stale_containers.append(container_name)
            restart_reason_device = desired_device

    if not stale_containers:
        return False

    logger.info(
        "Triggering edge restart to apply camera config change (%s)",
        restart_reason_device,
    )
    token = load_token()
    if not token:
        logger.warning("Cannot restart drivers for camera config change: no token")
        return False

    _start_camera_config_drift_restart(token)
    return True


def _stop_and_prune_driver_containers() -> tuple[list[str], list[str]]:
    """Force-remove edge-core driver containers and prune stopped containers.

    A restart-floor container is stopped gracefully and kept instead: SIGKILL
    strands the arm in its servoing mode, and removal loses the
    ``State.FinishedAt`` the relaunch measures the floor from.

    Returns the names of the ``(removed, stopped and kept)`` containers.
    """
    from .docker_helpers import MIN_RESTART_INTERVAL_LABEL, docker_names_with_label

    containers = _list_driver_containers(include_stopped=True)
    floor_names = docker_names_with_label(MIN_RESTART_INTERVAL_LABEL)
    if floor_names is None:
        # Unknown which ones hold a robot session: a graceful stop is safe for all.
        logger.warning("Could not list restart-floor containers; stopping every driver gracefully")
        floor_names = set(containers)
    removed: list[str] = []
    stopped: list[str] = []
    for container_name in containers:
        try:
            if container_name in floor_names:
                _stop_driver_container_gracefully(container_name)
                stopped.append(container_name)
            else:
                subprocess.run(
                    ["docker", "rm", "-f", "-v", container_name],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                removed.append(container_name)
            _CONTAINER_TWIN_MAP.pop(container_name, None)
            _CONTAINER_LOG_THREADS.pop(container_name, None)
            _CONTAINER_LOG_LAST_SEEN.pop(container_name, None)
            _CONTAINER_LAST_RESTART_COUNT.pop(container_name, None)
            _CONTAINER_RESTART_HISTORY.pop(container_name, None)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
            logger.warning("Failed to stop or remove driver container %s: %s", container_name, exc)

    if shutil.which("docker"):
        try:
            subprocess.run(
                [
                    "docker",
                    "container",
                    "prune",
                    "--force",
                    "--filter",
                    f"label!={MIN_RESTART_INTERVAL_LABEL}",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
            logger.warning("Failed to prune stopped containers: %s", exc)

    return removed, stopped


def _stop_driver_container_gracefully(container_name: str) -> None:
    """``docker stop`` without ``-t`` so the container's own stop timeout applies; raises."""
    from .docker_helpers import docker_inspect

    inspect = docker_inspect(container_name) or {}
    config = inspect.get("Config") if isinstance(inspect.get("Config"), dict) else {}
    stop_timeout = config.get("StopTimeout")
    if not isinstance(stop_timeout, int) or isinstance(stop_timeout, bool) or stop_timeout < 0:
        stop_timeout = 60
    logger.info(
        "Stopping %s gracefully (up to %d s); it declares a restart floor, so it is kept",
        container_name,
        stop_timeout,
    )
    subprocess.run(
        ["docker", "stop", container_name],
        check=True,
        capture_output=True,
        text=True,
        timeout=stop_timeout + 30,
    )


def _remove_cached_twin_json_files() -> list[str]:
    """Remove cached twin JSON objects so they can be re-downloaded."""
    removed: list[str] = []
    for json_file in CONFIG_DIR.glob("*.json"):
        if json_file.name in PROTECTED_CONFIG_JSON_FILES:
            continue

        # Driver twin object files are UUID-based (<twin_uuid>.json). Skip any
        # user/system JSON files that don't match that naming contract.
        try:
            uuid.UUID(json_file.stem)
        except ValueError:
            continue

        try:
            if json_file.is_file() or json_file.is_symlink():
                json_file.unlink()
            elif json_file.is_dir():
                shutil.rmtree(json_file)
            removed.append(json_file.name)
        except OSError as exc:
            logger.warning("Failed to remove cached twin object %s: %s", json_file, exc)
    return removed


def _resolve_attach_to_twin_uuid(client: Any, twin: Any, twin_metadata: dict) -> Optional[str]:
    """Resolve attach_to_twin_uuid from list payload, metadata, or raw twin fetch."""
    attach_to = getattr(twin, "attach_to_twin_uuid", None)
    if not attach_to and hasattr(twin, "_data"):
        data = twin._data
        attach_to = (
            getattr(data, "attach_to_twin_uuid", None)
            if not isinstance(data, dict)
            else data.get("attach_to_twin_uuid")
        )
    if not attach_to:
        attach_to = twin_metadata.get("attach_to_twin_uuid")
    if not attach_to:
        try:
            full = client.twins.get_raw(str(getattr(twin, "uuid", "")))
            if hasattr(full, "attach_to_twin_uuid"):
                attach_to = full.attach_to_twin_uuid
            elif isinstance(full, dict):
                attach_to = full.get("attach_to_twin_uuid")
        except Exception:
            pass
    return str(attach_to) if attach_to else None


def _persist_twin_json_for_driver(twin: Any, twin_uuid: str, asset: Any) -> None:
    """Persist the twin+asset JSON file consumed by edge drivers."""
    twin_data = (
        twin.to_dict()
        if hasattr(twin, "to_dict")
        else {"uuid": twin_uuid, "name": getattr(twin, "name", None)}
    )
    asset_data = asset.to_dict() if hasattr(asset, "to_dict") else {}
    write_or_update_twin_json_file(twin_uuid, twin_data, asset_data)


def _selected_driver_image_for_twin(
    twin_uuid: str,
    twin_metadata: dict,
    asset: Any,
    *,
    child_registry_ids: set[str],
    driver_overrides: dict[str, str],
) -> str:
    """The driver image the launch pass selects for a twin, or ``""``.

    Same precedence as that pass: a local override, then the profile the twin's
    (or else the asset's) ``drivers`` resolve to, children's registry IDs
    included. No pull and no tag rewrite: callers match the repository only.
    """
    override = driver_overrides.get(twin_uuid)
    if override:
        return override
    drivers = twin_metadata.get("drivers")
    if not drivers:
        asset_metadata = getattr(asset, "metadata", None) or {}
        if isinstance(asset_metadata, dict):
            drivers = asset_metadata.get("drivers")
    if not isinstance(drivers, dict) or not drivers:
        return ""
    try:
        image, _params, _prefer_gpu, _gpu = _get_best_driver_image_and_params(
            drivers, child_registry_ids=child_registry_ids
        )
    except ValueError:
        # An inline ``services`` profile has no single image.
        return ""
    return image


def _is_legacy_edge_configs_map(edge_configs: dict[str, Any]) -> bool:
    """Return True for legacy edge_configs maps keyed by fingerprint."""
    if not edge_configs:
        return False
    if "edge_fingerprint" in edge_configs or "camera_config" in edge_configs:
        return False
    return all(isinstance(entry, dict) for entry in edge_configs.values())


def _is_twin_linked_to_fingerprint(twin_metadata: dict[str, Any], fingerprint: str) -> bool:
    """Return True when twin metadata indicates linkage to *fingerprint*."""
    candidate = str(twin_metadata.get("edge_fingerprint", "")).strip()
    if candidate and candidate == fingerprint:
        return True

    edge_configs = twin_metadata.get("edge_configs")
    if not isinstance(edge_configs, dict):
        return False

    nested_fingerprint = str(edge_configs.get("edge_fingerprint", "")).strip()
    if nested_fingerprint and nested_fingerprint == fingerprint:
        return True

    if _is_legacy_edge_configs_map(edge_configs):
        return fingerprint in edge_configs
    return False


def _list_linked_twin_uuids_for_fingerprint(
    token: str,
    environment_uuid: str,
    fingerprint: str,
) -> list[str]:
    """Resolve linked twin UUIDs for one edge fingerprint."""
    base_url = get_runtime_env_var("CYBERWAVE_BASE_URL", DEFAULT_API_URL) or DEFAULT_API_URL
    client = Cyberwave(base_url=base_url, api_key=token)
    twins = client.twins.list(environment_id=environment_uuid)
    if not twins:
        return []

    linked: list[str] = []
    for twin in twins:
        twin_uuid = str(getattr(twin, "uuid", "")).strip()
        if not twin_uuid:
            continue
        twin_metadata = twin.metadata if isinstance(twin.metadata, dict) else {}
        if _is_twin_linked_to_fingerprint(twin_metadata, fingerprint):
            linked.append(twin_uuid)
    return list(dict.fromkeys(linked))


def load_selected_twin_uuids() -> Optional[list[str]]:
    """Twin UUIDs the operator picked at install time, from ``environment.json``.

    Returns a (possibly empty) list when ``twin_uuids`` is present, or ``None``
    when the file or field is missing so callers can fall back to fingerprint
    discovery for installs that predate the field (pre–Feb 2026).
    """
    try:
        data = json.loads(ENVIRONMENT_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    raw = data.get("twin_uuids") if isinstance(data, dict) else None
    if not isinstance(raw, list):
        return None
    return list(dict.fromkeys(str(u).strip() for u in raw if isinstance(u, str) and u.strip()))


# How often each twin is checked against the API by ``_drop_missing_twins``.
_TWIN_EXISTENCE_CHECK_INTERVAL_SECONDS = 300.0
# Twin UUID -> (monotonic time of its last check, whether the API answered 404).
_TWIN_EXISTENCE_CHECKS: dict[str, tuple[float, bool]] = {}


def _twin_found(token: str, twin_uuid: str) -> Optional[bool]:
    """Whether the API returns *twin_uuid*: False on a 404, None when it gave no verdict."""
    base_url = get_runtime_env_var("CYBERWAVE_BASE_URL", DEFAULT_API_URL) or DEFAULT_API_URL
    try:
        Cyberwave(base_url=base_url, api_key=token).twins.get_raw(twin_uuid)
    except Exception as exc:
        if _first_http_status(exc) == 404:
            return False
        note_twin_call_failure(exc)
        logger.debug("Could not check whether twin %s exists: %s", twin_uuid, exc)
        return None
    return True


def _drop_missing_twins(token: str, twin_uuids: list[str]) -> list[str]:
    """*twin_uuids* without the twins the API answers 404 for.

    A deleted twin stays in ``environment.json``, and the broker ACL refuses
    every topic of a twin that is gone. Each twin is checked again every few
    minutes, so one deleted while edge-core runs drops out and a restored one
    comes back. A check that gets no verdict keeps the last one.
    """
    now = time.monotonic()
    kept: list[str] = []
    for twin_uuid in twin_uuids:
        checked_at, missing = _TWIN_EXISTENCE_CHECKS.get(twin_uuid, (None, False))
        due = checked_at is None or now - checked_at >= _TWIN_EXISTENCE_CHECK_INTERVAL_SECONDS
        if due and not cloud_reconciliation_paused():
            found = _twin_found(token, twin_uuid)
            if found is False and not missing:
                logger.warning(
                    "Twin %s no longer exists; edge-core stops using it. "
                    "Select this edge's twins again or re-pair it.",
                    twin_uuid,
                )
            elif found and missing:
                logger.info("Twin %s exists again; edge-core uses it again", twin_uuid)
            if found is not None:
                missing = not found
            _TWIN_EXISTENCE_CHECKS[twin_uuid] = (now, missing)
        if not missing:
            kept.append(twin_uuid)
    return kept


def _resolve_worker_sync_twin_uuids(
    token: str,
    environment_uuid: str,
    fingerprint: str,
) -> list[str]:
    """Twin UUIDs to pull workflow workers for.

    The operator's selection in ``environment.json`` wins when present (incl.
    an explicit empty list), less the twins the API no longer returns. Falls
    back to fingerprint metadata discovery only for legacy installs missing
    the field.
    """
    selected = load_selected_twin_uuids()
    if selected is not None:
        return _drop_missing_twins(token, selected)
    return _list_linked_twin_uuids_for_fingerprint(token, environment_uuid, fingerprint)


def _worker_health_topic(prefix: str, twin_uuid: str) -> str:
    return f"{prefix}cyberwave/twin/{twin_uuid}/worker_health"


def _publish_health_on_first_live_twin(
    token: str, twin_uuids: list[str], prefix: str, publish: Callable[[str, bytes], Any]
) -> Callable[[str, bytes], None]:
    """*publish* on the health topic of the first of *twin_uuids* that still exists.

    The watcher is built once, so the topic it passes would stay on a twin
    deleted later, which the broker refuses. The topic is re-picked on each
    call instead, and nothing is published once none of the twins exists.
    """

    def gated(_topic: str, payload: bytes) -> None:
        live = _drop_missing_twins(token, twin_uuids)
        if live:
            publish(_worker_health_topic(prefix, live[0]), payload)

    return gated


def _build_host_metrics_provider(
    resource_monitor: Optional[Any],
    watchdog: Optional[Any],
) -> Optional[Any]:
    """Return a zero-arg provider that merges host pressure into edge_health.

    Returns ``None`` when neither ``resource_monitor`` nor ``watchdog`` is
    available so :class:`EdgeHealthCheck` can keep its existing minimal
    payload shape (any subclass / older edge node without the host
    instrumentation continues to publish unchanged).

    Power draw bypasses ``resource_monitor``'s 30 s throttle and is
    sampled fresh every heartbeat (draw can jump 3x sub-second between
    idle and motion).  ``CYBERWAVE_BATTERY_WH`` is captured once here
    because the battery pack is static hardware config.
    """
    if resource_monitor is None and watchdog is None:
        return None

    battery_wh: Optional[float] = None
    battery_wh_str = os.environ.get("CYBERWAVE_BATTERY_WH", "").strip()
    if battery_wh_str:
        # ``nan``/``inf`` parse without raising but serialise as bare JSON
        # tokens no strict parser accepts, so they are rejected here on the
        # same terms as garbage.  ``read_host_facts()`` applies the same rule
        # to its own copy of this value.
        try:
            parsed = float(battery_wh_str)
        except ValueError:
            parsed = None
        if parsed is not None and math.isfinite(parsed):
            battery_wh = parsed
        else:
            logger.warning(
                "CYBERWAVE_BATTERY_WH is not a finite number: %r; battery "
                "uptime estimate on the dashboard will be hidden.",
                battery_wh_str,
            )

    def _provider() -> dict[str, Any]:
        out: dict[str, Any] = {}
        if resource_monitor is not None:
            try:
                snap = resource_monitor.last_snapshot
                if snap is not None:
                    out.update(snap.to_publish_dict())
                out["consecutive_critical"] = resource_monitor.consecutive_critical_count
            except Exception:  # pragma: no cover - defensive
                logger.debug("resource_monitor metrics unavailable", exc_info=True)
        if watchdog is not None:
            try:
                out["watchdog_layers"] = watchdog.active_layers()
            except Exception:  # pragma: no cover - defensive
                logger.debug("watchdog active_layers() raised", exc_info=True)
        try:
            power = _read_host_power_draw()
            if power is not None:
                out["power_mw"] = power.milliwatts
        except Exception:  # pragma: no cover - defensive
            logger.debug("read_host_power_draw() raised", exc_info=True)
        if battery_wh is not None:
            out["battery_wh"] = battery_wh
        return out

    return _provider


def _start_bootstrap_edge_health_publisher(
    token: str,
    twin_uuids: list[str],
    *,
    edge_id: str,
    resource_monitor: Optional[Any] = None,
    watchdog: Optional[Any] = None,
) -> bool:
    """Start (or refresh) a lightweight edge_health publisher for linked twins.

    ``resource_monitor`` and ``watchdog``, when supplied, are folded into a
    provider closure that augments every published payload with host-level
    metrics (memory %, CPU temp, watchdog layers, consecutive-critical
    counter).  Only the bootstrap publisher running on the edge host should
    pass these; driver containers see their container's ``/proc``, not the
    host's, so they must publish without a provider.
    """
    global _EDGE_HEALTH_CHECK
    if not twin_uuids:
        return False

    try:
        from cyberwave.edge.health import EdgeHealthCheck
    except Exception as exc:
        logger.warning("Cannot start edge health publisher: %s", exc)
        return False

    mqtt_client = _get_shared_mqtt_client(token)
    if not mqtt_client or not getattr(mqtt_client, "mqtt", None):
        logger.warning("Cannot start edge health publisher: shared MQTT client unavailable")
        return False

    normalized_twin_uuids = list(
        dict.fromkeys(
            [str(twin_uuid).strip() for twin_uuid in twin_uuids if str(twin_uuid).strip()]
        )
    )
    if not normalized_twin_uuids:
        return False

    host_metrics_provider = _build_host_metrics_provider(resource_monitor, watchdog)

    with _EDGE_HEALTH_CHECK_LOCK:
        if _EDGE_HEALTH_CHECK is not None:
            existing = list(getattr(_EDGE_HEALTH_CHECK, "twin_uuids", []) or [])
            _EDGE_HEALTH_CHECK.twin_uuids = list(dict.fromkeys(existing + normalized_twin_uuids))
            _EDGE_HEALTH_CHECK.edge_id = edge_id
            # Refresh the provider when a caller upgraded from a no-monitor
            # invocation to one that has the monitor wired (legitimate when
            # the runtime loop spins up after early bootstrap).
            if host_metrics_provider is not None:
                _EDGE_HEALTH_CHECK.host_metrics_provider = host_metrics_provider
            _EDGE_HEALTH_CHECK.start()
            return True

        _EDGE_HEALTH_CHECK = EdgeHealthCheck(
            mqtt_client=mqtt_client.mqtt,
            twin_uuids=normalized_twin_uuids,
            edge_id=edge_id,
            interval=EDGE_HEALTH_PUBLISH_INTERVAL_SECONDS,
            host_metrics_provider=host_metrics_provider,
        )
        _EDGE_HEALTH_CHECK.start()
        logger.info(
            "Started bootstrap edge health publisher for %d twin(s) (edge_id=%s, host_metrics=%s)",
            len(normalized_twin_uuids),
            edge_id,
            "on" if host_metrics_provider is not None else "off",
        )
        return True


def _stop_bootstrap_edge_health_publisher() -> None:
    """Stop the bootstrap edge_health publisher.

    Called once driver containers are running because drivers publish their
    own health — keeping the bootstrap publisher alive produces a duplicate
    ``edge_id`` that confuses the frontend.
    """
    global _EDGE_HEALTH_CHECK
    with _EDGE_HEALTH_CHECK_LOCK:
        if _EDGE_HEALTH_CHECK is not None:
            try:
                _EDGE_HEALTH_CHECK.stop()
            except Exception:
                pass
            _EDGE_HEALTH_CHECK = None
            logger.info("Stopped bootstrap edge health publisher (drivers running)")


def _clear_stale_driver_starting_alerts(
    twin_uuids: Iterable[str],
    *,
    log_context: str,
) -> int:
    """Resolve orphan ``driver_starting`` and ``worker_starting`` alerts for the given twins.

    Best-effort: failures are logged and never raised.  Returns the number
    of alerts resolved.  *twin_uuids* may contain duplicates; each twin is
    processed at most once.
    """
    seen: set[str] = set()
    cleared = 0
    for twin_uuid in twin_uuids:
        if not twin_uuid or twin_uuid in seen:
            continue
        seen.add(twin_uuid)
        try:
            cleared += DriverStartingAlertContext.resolve_active_for_twin(twin_uuid)
        except Exception:
            logger.debug(
                "Failed to clear stale driver_starting alerts for twin %s",
                twin_uuid,
                exc_info=True,
            )
        try:
            cleared += WorkerStartingAlertContext.resolve_active_for_twin(twin_uuid)
        except Exception:
            logger.debug(
                "Failed to clear stale worker_starting alerts for twin %s",
                twin_uuid,
                exc_info=True,
            )
    if cleared:
        logger.info(
            "Cleared %d stale driver/worker starting alert(s) before %s",
            cleared,
            log_context,
        )
    return cleared


def _container_is_twins(container_name: str, twin_uuid: str) -> bool:
    """Whether *container_name* is one of the twin's driver containers (any service)."""
    base = driver_container_name(twin_uuid)
    return container_name == base or container_name.startswith(f"{base}-")


@dataclass
class _DriverSpec:
    twin: Any
    twin_uuid: str
    driver_image: str
    driver_params: list[str]
    child_camera_twin_uuids: list[str]
    macos_bridge_candidates: list[str]
    prefer_gpu: bool = False
    gpu_spec: str = "all"
    # Multi-container fields (None/empty for single-container mode)
    service_name: str | None = None
    command: list[str] | None = None
    service_env: dict[str, str] | None = None
    # Attached after create; see launch_detached_container.
    extra_networks: list[str] | None = None
    # ``{dependency service: compose condition}``; only ``service_healthy``
    # makes the launch loop wait. See _wait_for_dependency_health.
    depends_on: dict[str, str] | None = None
    # Inline-``services`` lifecycle fields (see _ServiceSpec).
    restart: str = "unless-stopped"
    stop_timeout_s: int = 5
    privileged: bool = True
    min_restart_interval_s: int | None = None
    host_env_file: str | None = None


class DriverResolutionError(Exception):
    """A twin's driver cannot be resolved. *kind* tells the caller which alert to raise."""

    UNUSABLE_TOPOLOGY = "unusable_topology"
    UNPINNED_STACK = "unpinned_stack"
    NO_DRIVER_IMAGE = "no_driver_image"

    def __init__(self, kind: str, detail: str = "") -> None:
        super().__init__(detail or kind)
        self.kind = kind


def resolve_twin_driver_specs(
    twin: Any,
    twin_uuid: str,
    drivers: Dict[str, Any],
    *,
    child_registry_ids: set[str],
    child_camera_twin_uuids: list[str],
    macos_bridge_candidates: list[str],
    token: Optional[str],
    watchdog: Optional[Any] = None,
    refreshed_images: Optional[set[str]] = None,
    refresh: bool = True,
) -> list[_DriverSpec]:
    """The containers one twin runs, resolved from its ``drivers`` block.

    Twin metadata wins so a robot pinned to a one-off topology keeps it; the
    image-declared graph is what a trimmed twin resolves to (CYB-3469); a plain
    ``docker_image`` is the single-container fallback. Raises
    :class:`DriverResolutionError` when the twin declares a topology this edge cannot
    resolve, or names no image. Alerting and the launch itself stay with the caller.

    It reads the driver image's labels, so an image that is not on disk is pulled (with
    *refresh* False only a missing one is). A local driver override applies as before.
    """
    try:
        multi = _get_driver_services(drivers, child_registry_ids=child_registry_ids)
        if multi is None:
            multi = _image_declared_services_for_twin(
                drivers,
                twin,
                twin_uuid,
                child_registry_ids=child_registry_ids,
                token=token,
                watchdog=watchdog,
                refreshed_images=refreshed_images,
                refresh=refresh,
            )
        if multi is not None:
            svc_specs, shared_env, shared_params = multi
            multi = (
                services_for_twin_blocks(twin_uuid, svc_specs, shared_env),
                shared_env,
                shared_params,
            )
    except (RuntimeError, ValueError) as exc:
        # A declared bundle must not degrade to intelligence defaults,
        # but its failure (an unusable image graph, or invalid inline
        # ``services`` metadata) is local to this twin. Let the remaining
        # twins proceed to the pull and launch passes.
        if isinstance(exc, UnpinnedStackError):
            logger.error("Twin '%s' refused: %s", twin.name, exc)
            raise DriverResolutionError(DriverResolutionError.UNPINNED_STACK, str(exc)) from exc
        logger.error("Twin '%s' declares an unusable topology: %s", twin.name, exc)
        raise DriverResolutionError(DriverResolutionError.UNUSABLE_TOPOLOGY, str(exc)) from exc
    if multi is not None:
        svc_specs, shared_env, shared_params = multi
        logger.info(
            "Multi-container mode for twin '%s': %d service(s)",
            twin.name,
            len(svc_specs),
        )
        specs: list[_DriverSpec] = []
        for svc in svc_specs:
            svc_image = _resolve_driver_image_tag(svc.image)
            svc_image = _maybe_rewrite_jetson_tag(svc_image, twin.name)
            merged_env = {**shared_env, **svc.env}
            merged_params = shared_params + svc.params
            specs.append(_DriverSpec(
                twin=twin,
                twin_uuid=twin_uuid,
                driver_image=svc_image,
                driver_params=merged_params,
                child_camera_twin_uuids=child_camera_twin_uuids,
                macos_bridge_candidates=macos_bridge_candidates,
                prefer_gpu=svc.prefer_gpu,
                gpu_spec=svc.gpu_spec,
                service_name=svc.name,
                command=svc.command,
                service_env=merged_env,
                extra_networks=list(svc.extra_networks),
                depends_on=dict(svc.depends_on),
                restart=svc.restart,
                stop_timeout_s=svc.stop_timeout_s,
                privileged=svc.privileged,
                min_restart_interval_s=svc.min_restart_interval_s,
                host_env_file=svc.host_env_file,
            ))
        return specs

    driver_image, driver_params, driver_prefer_gpu, driver_gpu_spec = (
        _get_best_driver_image_and_params(drivers, child_registry_ids=child_registry_ids)
    )

    overrides = load_driver_overrides()
    if twin_uuid in overrides:
        override_image = overrides[twin_uuid]
        logger.info(
            "Applying local driver override for twin '%s': %s -> %s",
            twin.name,
            driver_image,
            override_image,
        )
        driver_image = override_image
        driver_params = []

    if not driver_image:
        logger.info("No driver_docker_image in asset metadata for twin '%s'", twin.name)
        raise DriverResolutionError(DriverResolutionError.NO_DRIVER_IMAGE)

    driver_image = _resolve_driver_image_tag(driver_image)
    driver_image = _maybe_rewrite_jetson_tag(driver_image, twin.name)

    blocks.set_twin_slots(twin_uuid, {})
    return [
        _DriverSpec(
            twin=twin,
            twin_uuid=twin_uuid,
            driver_image=driver_image,
            driver_params=driver_params,
            child_camera_twin_uuids=child_camera_twin_uuids,
            macos_bridge_candidates=macos_bridge_candidates,
            prefer_gpu=driver_prefer_gpu,
            gpu_spec=driver_gpu_spec,
        )
    ]


def _alert_unresolved_driver(twin: Any, twin_uuid: str, error: DriverResolutionError) -> None:
    """Raise the ``driver_start_failure`` alert for a twin whose driver did not resolve."""
    if error.kind == DriverResolutionError.UNUSABLE_TOPOLOGY:
        name = "Unusable declared topology"
        description = (
            f"Twin '{twin.name}' declares a topology this edge "
            f"cannot resolve: {error}. Troubleshooting: "
            f"{DRIVER_TROUBLESHOOTING_URL}"
        )
    elif error.kind == DriverResolutionError.UNPINNED_STACK:
        name = "Driver stack is not pinned to one release"
        description = (
            f"Twin '{twin.name}' was not started: {error}. Troubleshooting: "
            f"{DRIVER_TROUBLESHOOTING_URL}"
        )
    else:
        name = "No driver_docker_image in asset metadata"
        description = f"No driver_docker_image in asset metadata for twin '{twin.name}'"
    try:
        _send_alert_for_twin(
            twin_uuid, name, description, "driver_start_failure", severity="error"
        )
    except Exception as alert_exc:
        logger.warning(
            "Could not send %s alert for twin %s: %s", error.kind, twin_uuid, alert_exc
        )


@blocks.defer_during_driver_start()
def fetch_and_run_twin_drivers(
    token: str,
    environment_uuid: str,
    fingerprint: str,
    *,
    watchdog: Optional[Any] = None,
    only_container_names: Optional[set[str]] = None,
    pull_images: bool = True,
    only_twin_uuids: Optional[set[str]] = None,
    drivers_override: Optional[Mapping[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Fetch twins for the environment, match by edge fingerprint, and run drivers.

    For each twin in the environment whose ``metadata.edge_fingerprint``
    matches the local fingerprint, this function fetches the twin's asset,
    looks for a ``driver_docker_image`` key in the asset metadata, and starts
    the corresponding Docker container.

    When *watchdog* is provided, it is forwarded to the parallel image pull
    so that ``EXTEND_TIMEOUT_USEC`` keeps the systemd start timeout alive
    during large downloads.

    *only_container_names* limits the pull and launch passes to those
    containers; revival passes only the down ones, since launching recreates.

    With *pull_images* False a driver relaunches on the image already on disk and only a
    missing image is pulled: a settings restart applies settings, it does not upgrade the
    driver, and it runs inside the runtime loop, whose watchdog a long pull would outlast.

    *only_twin_uuids* limits both passes to those twins (and the twins attached to them), and
    unlike *only_container_names* starts every service the twin's topology now declares, so a
    release that adds a service gets it. *drivers_override* maps a twin to the ``drivers``
    block to resolve instead of the one in its metadata: how a failed activation starts the
    previous release again after the backend has already written the new one.

    Returns a list of result dicts with twin info and whether the container
    started successfully.
    """
    base_url = get_runtime_env_var("CYBERWAVE_BASE_URL", DEFAULT_API_URL) or DEFAULT_API_URL
    client = Cyberwave(base_url=base_url, api_key=token)

    # List twins for the environment via the SDK
    twins = client.twins.list(environment_id=environment_uuid)
    if not twins:
        blocks.retain_linked_twins(set())
        logger.info("No twins found for environment %s", environment_uuid)
        return []

    linked_twin_uuids: set[str] = set()
    twin_metadata_by_uuid: dict[str, dict] = {}
    assets_by_twin_uuid: dict[str, Any] = {}
    attach_to_by_twin_uuid: dict[str, str] = {}
    camera_children_by_parent: dict[str, list[str]] = {}
    child_registry_ids_by_parent: dict[str, set[str]] = {}

    for twin in twins:
        twin_uuid = str(getattr(twin, "uuid", ""))
        if not twin_uuid:
            continue

        twin_metadata = twin.metadata if isinstance(twin.metadata, dict) else {}
        if twin_metadata.get("edge_fingerprint") != fingerprint:
            continue
        linked_twin_uuids.add(twin_uuid)
        twin_metadata_by_uuid[twin_uuid] = twin_metadata

        attach_to = _resolve_attach_to_twin_uuid(client, twin, twin_metadata)
        if attach_to:
            attach_to_by_twin_uuid[twin_uuid] = attach_to

        asset_uuid = getattr(twin, "asset_uuid", None) or getattr(twin, "asset_id", "")
        if not asset_uuid:
            continue
        try:
            asset = client.assets.get(asset_uuid)
        except Exception as exc:
            logger.warning(
                "Failed to get asset %s for twin %s while collecting child twin maps: %s",
                asset_uuid,
                twin_uuid,
                exc,
            )
            continue

        assets_by_twin_uuid[twin_uuid] = asset
        if attach_to:
            child_registry_id = _get_asset_registry_id(asset)
            if child_registry_id:
                child_registry_ids_by_parent.setdefault(attach_to, set()).add(child_registry_id)
        if attach_to and _twin_has_rgb_sensor(asset):
            camera_children_by_parent.setdefault(attach_to, []).append(twin_uuid)

    blocks.retain_linked_twins(linked_twin_uuids)

    # Docking is a scene relationship, not driver ownership. A docked camera is
    # left to its parent only when the parent's selected image opens camera
    # children itself (SO101, OpenArm); any other parent ignores
    # CYBERWAVE_CHILD_TWIN_UUIDS, so the camera runs its own image. CYB-4171.
    driver_overrides = load_driver_overrides()
    parent_managed_cameras_by_parent: dict[str, list[str]] = {}
    independent_docked_camera_uuids: set[str] = set()
    for parent_uuid, child_uuids in camera_children_by_parent.items():
        if parent_uuid not in linked_twin_uuids:
            continue
        child_uuids = list(dict.fromkeys(child_uuids))
        parent_image = _selected_driver_image_for_twin(
            parent_uuid,
            twin_metadata_by_uuid.get(parent_uuid, {}),
            assets_by_twin_uuid.get(parent_uuid),
            child_registry_ids=child_registry_ids_by_parent.get(parent_uuid, set()),
            driver_overrides=driver_overrides,
        )
        if driver_image_manages_camera_children(parent_image):
            parent_managed_cameras_by_parent[parent_uuid] = child_uuids
        else:
            independent_docked_camera_uuids.update(child_uuids)
            logger.info(
                "Parent twin %s driver image %r does not manage camera children; "
                "docked camera twin(s) %s will launch their own driver",
                parent_uuid,
                parent_image or None,
                ",".join(child_uuids),
            )
    parent_managed_camera_uuids = {
        child_uuid
        for child_uuids in parent_managed_cameras_by_parent.values()
        for child_uuid in child_uuids
    }

    # ------------------------------------------------------------------
    # Pass 1: Resolve driver images and collect per-twin launch specs.
    # ------------------------------------------------------------------

    driver_specs: list[_DriverSpec] = []
    # Entry images already refreshed this boot: twins that share one pull it once.
    refreshed_images: set[str] = set()

    for twin in twins:
        twin_uuid = str(getattr(twin, "uuid", ""))
        if not twin_uuid:
            continue

        twin_metadata = twin.metadata if isinstance(twin.metadata, dict) else {}
        if twin_metadata.get("edge_fingerprint") != fingerprint:
            continue
        # A twin attached to a revived one is kept too: this pass writes the
        # child JSON the relaunched parent reads. A parent-managed child owns no
        # container; an independent docked camera stops after its JSON write.
        scope_twins = (twin_uuid, attach_to_by_twin_uuid.get(twin_uuid))
        if only_container_names is not None and not any(
            _container_is_twins(name, uuid)
            for name in only_container_names
            for uuid in scope_twins
            if uuid
        ):
            continue
        if only_twin_uuids is not None and not any(
            uuid in only_twin_uuids for uuid in scope_twins if uuid
        ):
            continue

        logger.info(
            "Twin '%s' (%s) is linked to this edge (fingerprint=%s)",
            twin.name,
            twin_uuid,
            fingerprint,
        )

        asset_uuid = getattr(twin, "asset_uuid", None) or getattr(twin, "asset_id", "")
        if not asset_uuid:
            # The backend stores no asset on this twin, so there is no driver
            # metadata to read and no container we could possibly spawn. Make
            # it loud — this was previously a silent ``continue`` that made
            # ``No twins with driver images matched this edge.`` unhelpful.
            logger.error(
                "Twin '%s' (%s) has no asset attached on the backend — "
                "driver startup is impossible. Attach an asset via the "
                "dashboard and restart edge-core.",
                twin.name,
                twin_uuid,
            )
            try:
                _send_alert_for_twin(
                    twin_uuid,
                    "Twin has no asset",
                    (
                        f"Twin '{twin.name}' has no asset attached on the backend. "
                        "The edge cannot spawn a driver for this twin until an "
                        "asset is attached via the dashboard."
                    ),
                    "driver_start_failure",
                    severity="error",
                )
            except Exception as alert_exc:
                logger.warning(
                    "Could not send no-asset alert for twin %s: %s",
                    twin_uuid,
                    alert_exc,
                )
            continue

        asset = assets_by_twin_uuid.get(twin_uuid)
        if asset is None:
            try:
                asset = client.assets.get(asset_uuid)
                assets_by_twin_uuid[twin_uuid] = asset
            except Exception as exc:
                # Blocking: without the asset we cannot resolve a driver image,
                # so this twin would otherwise be skipped silently.
                logger.error(
                    "Failed to get asset %s for twin %s: %s",
                    asset_uuid,
                    twin_uuid,
                    exc,
                )
                try:
                    _send_alert_for_twin(
                        twin_uuid,
                        "Driver could not start: asset unavailable",
                        (
                            f"The edge could not load the asset for twin "
                            f"'{getattr(twin, 'name', twin_uuid)}', so its driver was "
                            "not started. The asset may have been deleted or is no "
                            "longer accessible. Check the edge logs for details. "
                            f"Troubleshooting: {DRIVER_TROUBLESHOOTING_URL}"
                        ),
                        "driver_start_failure",
                        severity="error",
                    )
                except Exception as alert_exc:
                    logger.warning(
                        "Could not send asset-unavailable alert for twin %s: %s",
                        twin_uuid,
                        alert_exc,
                    )
                continue

        attach_to = attach_to_by_twin_uuid.get(twin_uuid)
        if attach_to is None:
            attach_to = _resolve_attach_to_twin_uuid(client, twin, twin_metadata)
            if attach_to:
                attach_to_by_twin_uuid[twin_uuid] = attach_to

        if twin_uuid in parent_managed_camera_uuids:
            logger.info(
                "Twin '%s' (%s) is a child camera managed by parent twin %s's driver; "
                "writing JSON and skipping dedicated driver startup",
                twin.name,
                twin_uuid,
                attach_to,
            )
            _persist_twin_json_for_driver(twin, twin_uuid, asset)
            continue

        drivers = twin_metadata.get("drivers")
        if drivers_override and twin_uuid in drivers_override:
            drivers = drivers_override[twin_uuid]
        asset_metadata = getattr(asset, "metadata", {}) or {}
        if not isinstance(asset_metadata, dict):
            asset_metadata = {}
        if not drivers:
            drivers = asset_metadata.get("drivers")
            if not drivers:
                if twin_uuid in independent_docked_camera_uuids:
                    # Its parent's driver does not manage cameras, so nothing reads
                    # this JSON: without a driver of its own the camera cannot stream.
                    _persist_twin_json_for_driver(twin, twin_uuid, asset)
                    if only_container_names is not None:
                        # In scope only for its parent's revival; the full pass alerts.
                        continue
                elif attach_to:
                    logger.info(
                        "Twin '%s' has no driver but is attached to %s; "
                        "writing JSON for parent driver to use",
                        twin.name,
                        attach_to,
                    )
                    _persist_twin_json_for_driver(twin, twin_uuid, asset)
                    continue

                logger.warning("No drivers specified in asset metadata for twin '%s'", twin.name)
                try:
                    _send_alert_for_twin(
                        twin_uuid,
                        "No drivers specified",
                        f"No drivers specified in asset metadata for twin '{twin.name}'",
                        "driver_start_failure",
                        severity="error",
                    )
                except Exception as alert_exc:
                    logger.warning(
                        "Could not send no-drivers alert for twin %s: %s",
                        twin_uuid,
                        alert_exc,
                    )
                continue
            else:
                logger.warning(
                    (
                        "No drivers specified in twin metadata for twin '%s', "
                        "found drivers in asset metadata"
                    ),
                    twin.name,
                )
        _persist_twin_json_for_driver(twin, twin_uuid, asset)
        if twin_uuid in independent_docked_camera_uuids:
            if only_container_names is not None and not any(
                _container_is_twins(name, twin_uuid) for name in only_container_names
            ):
                # In scope only for its parent's revival: its JSON is fresh and its
                # own container is not being relaunched, so pull and alert nothing.
                continue
            logger.info(
                "Twin '%s' (%s) is a child camera docked to parent twin %s; "
                "launching its own driver independently",
                twin.name,
                twin_uuid,
                attach_to,
            )

        child_camera_uuids = parent_managed_cameras_by_parent.get(twin_uuid, [])
        if child_camera_uuids:
            logger.info(
                "Passing %d parent-managed child camera twin UUID(s) to parent twin '%s': %s",
                len(child_camera_uuids),
                twin.name,
                ",".join(child_camera_uuids),
            )

        macos_bridge_candidates: list[str] = []
        if platform.system() == "Darwin":
            macos_bridge_candidates = _resolve_macos_camera_bridge_candidates(asset, twin_metadata)
            if macos_bridge_candidates:
                logger.info(
                    "Resolved %d macOS camera bridge candidate(s) for twin '%s': %s",
                    len(macos_bridge_candidates),
                    twin.name,
                    ",".join(macos_bridge_candidates),
                )

        try:
            specs = resolve_twin_driver_specs(
                twin,
                twin_uuid,
                drivers,
                child_registry_ids=child_registry_ids_by_parent.get(twin_uuid, set()),
                child_camera_twin_uuids=child_camera_uuids,
                macos_bridge_candidates=macos_bridge_candidates,
                token=token,
                watchdog=watchdog,
                refreshed_images=refreshed_images,
                refresh=pull_images,
            )
        except DriverResolutionError as exc:
            _alert_unresolved_driver(twin, twin_uuid, exc)
            continue
        driver_specs.extend(specs)

    # ------------------------------------------------------------------
    # Pass 0: Health-gated twins go last.
    #
    #         The launch loop below is serial across EVERY twin on the edge, and
    #         it waits inline for each `service_healthy` dependency. HealthGate's
    #         memo bounds what one dead dependency costs (once per pass, not once
    #         per dependent — four times over on the Go2 graph); it does not bound
    #         WHO pays it. A Go2 whose plant never becomes healthy held every
    #         camera on the edge behind it for the full timeout, and whether that
    #         happened at all depended on the order the backend happened to return
    #         twins in.
    #
    #         Partitioning by TWIN, not by spec: `depends_on` only ever names
    #         services of the same twin (the loop resolves it as
    #         `driver_container_name(spec.twin_uuid, dependency)`), so moving a
    #         whole twin preserves every dependency relationship, and both
    #         comprehensions are stable so `_order_by_dependencies`' sequence
    #         survives inside each twin. Per-spec would hoist the ungated `plant`
    #         away from its five siblings — still correct, but it interleaves one
    #         robot across the whole pass and makes the logs unreadable.
    #
    #         HERE, immediately after the list is built, and NOT next to the gate:
    #         `alert_by_spec_index` and everything derived from it
    #         (`pull_contexts_by_image`, the post-pull metadata update, the Jetson
    #         fallback contexts, the launch loop itself) are keyed by position in
    #         this list. Reordering after any of those are built would attach
    #         every alert to the wrong twin.
    # ------------------------------------------------------------------
    driver_specs = _defer_health_gated_twins(driver_specs)
    # Before any position-keyed map below is built, for the same reason.
    if only_container_names is not None:
        driver_specs = [
            spec
            for spec in driver_specs
            if driver_container_name(spec.twin_uuid, spec.service_name) in only_container_names
        ]
    if only_twin_uuids is not None:
        driver_specs = [spec for spec in driver_specs if spec.twin_uuid in only_twin_uuids]

    # ------------------------------------------------------------------
    # Pass 1a: Drop orphan ``driver_starting`` alerts left by interrupted
    #          prior attempts (watchdog kill, crash loop, OOM, etc.).
    #          Fresh alerts are created with ``force=True`` in pass 1b, so
    #          without this cleanup the dashboard keeps stale "Downloading
    #          driver image …" banners after a successful recovery boot.
    # ------------------------------------------------------------------

    _clear_stale_driver_starting_alerts(
        (spec.twin_uuid for spec in driver_specs),
        log_context="driver startup",
    )

    # ------------------------------------------------------------------
    # Pass 1b: Create driver_starting alerts *before* the pull so the
    #          user sees "Downloading driver image …" during the actual
    #          download, not only after it finishes.
    # ------------------------------------------------------------------

    alert_by_spec_index: dict[int, DriverStartingAlertContext] = {}
    for idx, spec in enumerate(driver_specs):
        ctx = DriverStartingAlertContext(
            twin_uuid=spec.twin_uuid,
            image=spec.driver_image,
            service_name=spec.service_name,
        )
        ctx.create()
        alert_by_spec_index[idx] = ctx

    # ------------------------------------------------------------------
    # Pass 2: Pull all unique driver images in parallel.
    # ------------------------------------------------------------------

    if driver_specs:
        images_to_pull = [spec.driver_image for spec in driver_specs]
        on_disk = (
            set()
            if pull_images
            else {image for image in set(images_to_pull) if _docker_image_exists_locally(image)}
        )
        # Discovery already refreshed these exact references during this
        # startup. This also covers images with no topology label (cameras).
        on_disk.update(refreshed_images)
        images_to_pull = [image for image in images_to_pull if image not in on_disk]
        # Fan-out map so progress on a shared image lands on every twin's
        # alert + ``driverlog`` topic, not just the first to claim it.
        pull_contexts_by_image: dict[str, list[_PullDeliveryContext]] = {}
        for idx, spec in enumerate(driver_specs):
            pull_contexts_by_image.setdefault(spec.driver_image, []).append(
                _PullDeliveryContext(
                    twin_uuid=spec.twin_uuid,
                    container_name=driver_container_name(spec.twin_uuid),
                    driver_alert_ctx=alert_by_spec_index.get(idx),
                )
            )
        pull_results = _pull_driver_images_parallel(
            images_to_pull,
            watchdog=watchdog,
            pull_contexts_by_image=pull_contexts_by_image,
            token=token,
        )
        pull_results.update(dict.fromkeys(on_disk, True))
    else:
        pull_results = {}

    if shutdown_event.is_set():
        return []

    # Update alert metadata now that the pull phase has finished so the
    # dashboard shows "pull_complete" while the container is being created.
    for idx, spec in enumerate(driver_specs):
        ctx = alert_by_spec_index.get(idx)
        if ctx is None:
            continue
        if pull_results.get(spec.driver_image, False):
            ctx.update_metadata({"phase": "pull_complete"}, force=True)

    # If a Jetson-rewritten tag failed to pull, fall back to the
    # original (non-jetson) tag and re-pull.
    from .driver_selection import is_jetson as _is_jetson_platform

    if _is_jetson_platform():
        fallback_needed: list[tuple[_DriverSpec, str]] = []
        for spec in driver_specs:
            if not pull_results.get(spec.driver_image, False):
                repo, tag = _split_image_tag(spec.driver_image)
                if tag is not None and tag.startswith("jetson-"):
                    original_tag = tag[len("jetson-"):]
                    original_image = f"{repo}:{original_tag}"
                    logger.warning(
                        "[Jetson] jetson-prefixed image %s not found — "
                        "falling back to %s for twin '%s'",
                        spec.driver_image,
                        original_image,
                        spec.twin.name,
                    )
                    fallback_needed.append((spec, original_image))

        if fallback_needed:
            fallback_images = [img for _, img in fallback_needed]
            # Reuse the same alert + MQTT fan-out so alerts don't go silent
            # during the fallback round.
            fallback_contexts_by_image: dict[str, list[_PullDeliveryContext]] = {}
            for spec, original_image in fallback_needed:
                idx = driver_specs.index(spec)
                fallback_contexts_by_image.setdefault(original_image, []).append(
                    _PullDeliveryContext(
                        twin_uuid=spec.twin_uuid,
                        container_name=driver_container_name(spec.twin_uuid),
                        driver_alert_ctx=alert_by_spec_index.get(idx),
                    )
                )
            fallback_results = _pull_driver_images_parallel(
                fallback_images,
                watchdog=watchdog,
                pull_contexts_by_image=fallback_contexts_by_image,
                token=token,
            )
            for spec, original_image in fallback_needed:
                if fallback_results.get(original_image, False):
                    pull_results[original_image] = True
                    spec.driver_image = original_image

    # ------------------------------------------------------------------
    # Pass 3: Start containers (images are already local).
    # ------------------------------------------------------------------

    results: List[Dict[str, Any]] = []
    # One gate for the whole pass. It owns the per-dependency memo that keeps a
    # dead plant from costing the health budget once per dependent -- see
    # health_gating.HealthGate.
    health_gate = _health_gate(watchdog)
    requested_nvpmodel = resolve_jetson_nvpmodel_request(
        (spec.service_env or {}).get(JETSON_NVP_MODEL_ENV)
        for spec in driver_specs
        if pull_results.get(spec.driver_image, False)
    )
    if requested_nvpmodel is not None:
        configure_jetson_nvpmodel(requested_nvpmodel)

    for idx, spec in enumerate(driver_specs):
        if shutdown_event.is_set():
            return results
        alert_ctx = alert_by_spec_index.get(idx)

        if not pull_results.get(spec.driver_image, False):
            logger.error(
                "Skipping driver for twin '%s' — image %s not available",
                spec.twin.name,
                spec.driver_image,
            )
            if alert_ctx is not None:
                alert_ctx.mark_failed_and_resolve(
                    f"Driver image '{spec.driver_image}' could not be pulled for twin "
                    f"'{spec.twin.name}'.",
                    phase="pull_failed",
                )
            try:
                _send_alert_for_twin(
                    spec.twin_uuid,
                    "Driver image not available",
                    f"Driver image '{spec.driver_image}' could not be pulled for twin "
                    f"'{spec.twin.name}'. Troubleshooting: {DRIVER_TROUBLESHOOTING_URL}",
                    "driver_start_failure",
                    severity="error",
                )
            except Exception as alert_exc:
                # Don't let an alert-send failure abort the rest of this loop.
                logger.warning(
                    "Could not send driver-image-not-available alert for twin %s: %s",
                    spec.twin_uuid,
                    alert_exc,
                )
            fail_entry: Dict[str, Any] = {
                "twin_uuid": spec.twin_uuid,
                "twin_name": spec.twin.name,
                "driver_image": spec.driver_image,
                "success": False,
            }
            if spec.service_name:
                fail_entry["service_name"] = spec.service_name
            results.append(fail_entry)
            continue

        # `depends_on` ordering already put dependencies earlier in this list;
        # this is the second half of the contract, waiting for the health state
        # the dependency's own healthcheck reports.
        #
        # Called for its side effect -- the delay -- and never branched on: the
        # service starts once the budget is spent, whatever the dependency's
        # state. The gate spends each dependency's budget at most once per pass.
        #
        # A revival pass is scoped to the down containers and not closed over
        # `depends_on`: a revived dependency leaves its running dependents alone
        # (as Docker's own restart of it does), and a revived dependent whose
        # dependency is `removed` waits out that budget here and starts anyway.
        for dependency, condition in (spec.depends_on or {}).items():
            if condition != "service_healthy":
                continue
            health_gate.wait_once(driver_container_name(spec.twin_uuid, dependency))

        if shutdown_event.is_set():
            return results

        logger.info(
            "Starting driver container %s%s for twin '%s'",
            spec.driver_image,
            f" (service={spec.service_name})" if spec.service_name else "",
            spec.twin.name,
        )
        result_entry: Dict[str, Any] = {
            "twin_uuid": spec.twin_uuid,
            "twin_name": spec.twin.name,
            "driver_image": spec.driver_image,
            "success": False,
        }
        if spec.service_name:
            result_entry["service_name"] = spec.service_name
        results.append(result_entry)
        try:
            success = _run_docker_image(
                spec.driver_image,
                spec.driver_params,
                twin_uuid=spec.twin_uuid,
                token=token,
                child_camera_twin_uuids=spec.child_camera_twin_uuids,
                macos_bridge_device_candidates=spec.macos_bridge_candidates,
                skip_pull=True,
                prefer_gpu=spec.prefer_gpu,
                gpu_spec=spec.gpu_spec,
                service_name=spec.service_name,
                command=spec.command,
                service_env=spec.service_env,
                extra_networks=spec.extra_networks,
                driver_alert_ctx=alert_ctx,
                **_driver_spec_lifecycle_kwargs(spec),
            )
            result_entry["success"] = success
            if success:
                # Clears a stale driver_start_failure alert now that the start succeeded.
                try:
                    resolved = resolve_active_alerts_for_twin(
                        spec.twin_uuid, "driver_start_failure"
                    )
                    if resolved:
                        logger.info(
                            "Resolved %d driver_start_failure alert(s) for twin %s "
                            "after successful driver start",
                            resolved,
                            spec.twin_uuid,
                        )
                except Exception as alert_exc:
                    logger.warning(
                        "Could not resolve driver_start_failure alerts for twin %s: %s",
                        spec.twin_uuid,
                        alert_exc,
                    )
            if not success and _launch_deferred_by_restart_floor(spec):
                # Not a hardware fault: revival starts it once the floor has passed.
                logger.info(
                    "Driver %s for twin '%s' is waiting out its restart floor",
                    spec.driver_image,
                    spec.twin.name,
                )
            elif not success:
                try:
                    startup_failure_message = (
                        f"Driver image '{spec.driver_image}' for twin '{spec.twin.name}' "
                        "failed to start on this edge. Check that required hardware is "
                        f"connected and accessible. Troubleshooting: {DRIVER_TROUBLESHOOTING_URL}"
                    )
                    _send_alert_for_twin(
                        spec.twin_uuid,
                        "Driver failed to start",
                        startup_failure_message,
                        "driver_start_failure",
                        severity="error",
                    )
                except Exception as alert_exc:
                    logger.warning(
                        "Could not send startup-failure alert for twin %s: %s",
                        spec.twin_uuid,
                        alert_exc,
                    )
        except Exception as exc:
            try:
                _send_alert_for_twin(
                    spec.twin_uuid,
                    "Failed to run driver docker image",
                    f"Failed to run driver docker image for twin '{spec.twin.name}': {exc}",
                    "driver_start_failure",
                    severity="error",
                )
            except Exception as alert_exc:
                # Don't let this mask the original driver-run exception below.
                logger.warning(
                    "Could not send driver-run-failure alert for twin %s: %s",
                    spec.twin_uuid,
                    alert_exc,
                )
            logger.error(
                "Failed to run driver docker image %s for twin '%s': %s",
                spec.driver_image,
                spec.twin.name,
                exc,
            )

    # Worker start has been moved to ``run_startup_checks``. It now runs
    # *after* ``_sync_workers_for_twins`` so that the workers/ directory
    # reflects the currently-active workflows for the twins the operator
    # actually selected (env.json) — rather than firing against a stale
    # snapshot left over from a previous activation. This gates the
    # ``cyberwaveos/edge-ml-worker`` image pull on the presence of active
    # workflows (CYB-1766).
    return results


def _wait_for_driver_readiness(
    twin_uuids: list[str],
    *,
    timeout_seconds: float = 30.0,
    poll_interval: float = 2.0,
) -> dict[str, str]:
    """Wait for all expected driver containers to reach a running state.

    Returns a mapping of ``container_name -> status`` for each driver.
    Containers that do not exist (e.g. child-camera twins with no dedicated
    driver) are silently skipped.
    """
    expected_containers: dict[str, str] = {}
    for tu in twin_uuids:
        container_name = driver_container_name(tu)
        if container_name in expected_containers:
            logger.warning(
                "UUID prefix collision: twins %s and %s both map to container %s",
                expected_containers[container_name][:12],
                tu[:12],
                container_name,
            )
        expected_containers[container_name] = tu
    if not expected_containers:
        return {}

    # Identify which containers actually exist (some twins are children and
    # share a parent's driver, so they have no dedicated container).
    all_driver_names = set(_list_driver_containers(include_stopped=True))
    relevant = {
        name: tu
        for name, tu in expected_containers.items()
        if name in all_driver_names
    }
    if not relevant:
        logger.debug("No driver containers found for twin UUIDs; skipping readiness wait")
        return {}

    # Monotonic: NTP often steps the clock forward during boot, which on wall
    # time would end this wait at once and report every driver as timed out.
    deadline = time.monotonic() + timeout_seconds
    final_statuses: dict[str, str] = {}

    while time.monotonic() < deadline:
        pending = []
        for container_name in relevant:
            if container_name in final_statuses:
                continue
            status = _get_container_status_fast(container_name)
            if status == "running":
                final_statuses[container_name] = "running"
            elif status in {"exited", "dead", "restarting"}:
                final_statuses[container_name] = status
            else:
                pending.append(container_name)

        if not pending:
            break
        time.sleep(poll_interval)

    for container_name in relevant:
        if container_name not in final_statuses:
            final_statuses[container_name] = "timeout"

    healthy = [n for n, s in final_statuses.items() if s == "running"]
    unhealthy = {n: s for n, s in final_statuses.items() if s != "running"}

    logger.info(
        "Driver readiness check complete: %d/%d healthy",
        len(healthy),
        len(final_statuses),
    )
    for name in healthy:
        logger.info("  ✓ %s (twin %s): running", name, relevant[name][:8])
    for name, status in unhealthy.items():
        logger.warning("  ✗ %s (twin %s): %s", name, relevant[name][:8], status)

    return final_statuses


def _get_container_status_fast(container_name: str) -> str:
    """Return the container status string without a full inspect."""
    try:
        result = subprocess.run(
            [
                "docker", "inspect",
                "--format", "{{.State.Status}}",
                container_name,
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip().lower()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return "none"


def _start_worker_after_drivers(
    *,
    token: str,
    environment_uuid: str,
    twin_uuids: list[str],
    watchdog: Optional[Any] = None,
) -> None:
    """Start the worker container after verifying driver readiness.

    Waits for all driver containers to reach a stable state (running or
    failed), pre-downloads required ML models, then starts the worker.
    Proceeds even if some drivers are unhealthy so that healthy cameras
    can still be utilized.

    Callers are expected to invoke this *after* ``_sync_workers_for_twins``
    so that ``WorkerManager.start()`` sees the up-to-date set of
    ``wf_*.py`` files and can correctly skip the image pull when no active
    workflows exist (CYB-1766).
    """
    if shutdown_event.is_set():
        return
    from .watchdog import startup_heartbeat

    with startup_heartbeat(
        watchdog,
        shutdown_event=shutdown_event,
        status="Preparing ML worker (models, image pull, container start)",
    ):
        try:
            logger.info(
                "Preparing worker startup with %d twin(s): %s",
                len(twin_uuids),
                ", ".join(tu[:8] + "..." for tu in twin_uuids) if twin_uuids else "(none)",
            )

            driver_statuses = _wait_for_driver_readiness(twin_uuids)
            if shutdown_event.is_set():
                return
            unhealthy = {n: s for n, s in driver_statuses.items() if s != "running"}
            if unhealthy:
                logger.warning(
                    "Starting worker despite %d unhealthy driver(s): %s",
                    len(unhealthy),
                    ", ".join(f"{n}={s}" for n, s in unhealthy.items()),
                )

            from .docker_helpers import docker_container_status  # noqa: PLC0415
            from .model_manager import ModelManager  # noqa: PLC0415
            from .worker_manager import (  # noqa: PLC0415
                WORKER_CONTAINER_PREFIX,
                WorkerManager,
                resolve_worker_image,
            )

            workers_dir = CONFIG_DIR / "workers"
            models_dir = CONFIG_DIR / "models"

            container_name = f"{WORKER_CONTAINER_PREFIX}{environment_uuid[:8]}"
            worker_already_running = docker_container_status(container_name) == "running"

            model_ensure_failures: dict[str, str] = {}
            if workers_dir.is_dir():
                model_ids = ModelManager.scan_worker_model_ids(workers_dir)
                if model_ids and not worker_already_running:
                    logger.info("Pre-downloading %d model(s) before worker startup: %s", len(model_ids), model_ids)
                    base_url = get_runtime_env_var("CYBERWAVE_BASE_URL", DEFAULT_API_URL) or DEFAULT_API_URL
                    mm = ModelManager(
                        cache_dir=models_dir,
                        api_token=token,
                        base_url=base_url,
                        # Keep new cache entries readable from the worker container
                        # when edge-core itself runs as root (systemd). Without this,
                        # root-owned per-model directories crash ``cw.models.load``
                        # with ``PermissionError`` on ``iterdir`` inside the worker.
                        owner_uid_gid=resolve_config_owner_uid_gid(),
                    )
                    mm.ensure_models(model_ids, should_stop=shutdown_event.is_set)
                    if shutdown_event.is_set():
                        return
                    model_ensure_failures = dict(mm.last_ensure_failures)
                    _send_model_failure_alerts(
                        twin_uuids=twin_uuids,
                        failures=model_ensure_failures,
                    )
                elif model_ids and worker_already_running:
                    logger.debug(
                        "Worker container %s already running; skipping model pre-download "
                        "(worker resolves models on first inference — CYB-2182).",
                        container_name,
                    )

            # Refuse to start the worker when ensure_models reports genuine
            # failures (runtime-deferred downloads are pruned upstream).
            if model_ensure_failures:
                logger.error(
                    "Refusing to start worker for env %s: %d model(s) failed: %s",
                    environment_uuid,
                    len(model_ensure_failures),
                    ", ".join(sorted(model_ensure_failures)),
                )
                return

            worker_manager = WorkerManager(
                config_dir=CONFIG_DIR,
                environment_uuid=environment_uuid,
                token=token,
                twin_uuids=twin_uuids,
                image=resolve_worker_image(),
                resource_limits=load_worker_resource_limits(),
                shutdown_event=shutdown_event,
            )
            if shutdown_event.is_set():
                return
            worker_manager.start()
            # Clears stale worker_start_failure alerts now that the start succeeded.
            for twin_uuid in twin_uuids:
                try:
                    resolved = resolve_active_alerts_for_twin(twin_uuid, "worker_start_failure")
                    if resolved:
                        logger.info(
                            "Resolved %d worker_start_failure alert(s) for twin %s "
                            "after successful worker start",
                            resolved,
                            twin_uuid,
                        )
                except Exception as alert_exc:
                    logger.warning(
                        "Could not resolve worker_start_failure alerts for twin %s: %s",
                        twin_uuid,
                        alert_exc,
                    )
        except Exception as exc:
            logger.warning("Failed to start worker container after driver startup: %s", exc)
            _send_worker_start_failure_alerts(twin_uuids=twin_uuids, error=str(exc))


def _send_alert_for_twin(
    twin_uuid: str,
    alert_title: str,
    alert_description: str,
    alert_type: str,
    severity: str = "warning",
    metadata: dict[str, Any] | None = None,
) -> None:
    """
    Send an alert to the twin.
    """
    base_url = get_runtime_env_var("CYBERWAVE_BASE_URL", DEFAULT_API_URL) or DEFAULT_API_URL
    client = Cyberwave(base_url=base_url, api_key=load_token())
    twin = client.twin(twin_id=twin_uuid)
    # Create an alert
    twin.alerts.create(
        name=alert_title,
        description=alert_description,
        severity=severity,  # info | warning | error | critical
        alert_type=alert_type,
        source_type="edge",  # edge | cloud | workflow
        metadata=metadata,
    )


def _send_model_failure_alerts(
    *,
    twin_uuids: list[str],
    failures: dict[str, str],
) -> None:
    """Send an ``error``-severity alert per (model, twin) on download failure.

    Severity is ``error`` because the worker container is not started when
    ensure_models reports any failure.
    """
    if not failures:
        return
    for model_id, error_msg in failures.items():
        for twin_uuid in twin_uuids:
            try:
                _send_alert_for_twin(
                    twin_uuid,
                    f"Model could not be loaded: {model_id}",
                    (
                        f"Failed to download model '{model_id}' required by an "
                        f"active workflow. The worker container will not be "
                        f"started until this is resolved — any workflow that "
                        f"depends on this model is currently NOT running, "
                        f"regardless of whether downstream alerts continue to "
                        f"surface for other twins on this edge. "
                        f"Error: {error_msg}"
                    ),
                    "model_download_failure",
                    severity="error",
                )
            except Exception as alert_exc:
                logger.debug(
                    "Failed to send model-download alert for twin %s, model %s: %s",
                    twin_uuid,
                    model_id,
                    alert_exc,
                )


def _send_worker_start_failure_alerts(
    *,
    twin_uuids: list[str],
    error: str = "",
) -> None:
    """Send an ``error``-severity alert when the worker container fails to start."""
    detail = f" Error: {error}" if error else ""
    for twin_uuid in twin_uuids:
        try:
            _send_alert_for_twin(
                twin_uuid,
                "Worker container failed to start",
                (
                    f"The edge ML worker container could not be started. "
                    f"No workflow on this edge will run until this is "
                    f"resolved.{detail}"
                ),
                "worker_start_failure",
                severity="error",
            )
        except Exception as alert_exc:
            logger.debug(
                "Failed to send worker-start-failure alert for twin %s: %s",
                twin_uuid,
                alert_exc,
            )


# Re-exported from driver_selection for backward compat.
from .driver_selection import (
    _get_best_driver_image_and_params as _get_best_driver_image_and_params,  # noqa: E402
)
from .driver_selection import (  # noqa: E402
    _explicit_pin_overrides as _explicit_pin_overrides,
)
from .driver_selection import _get_driver_services as _get_driver_services  # noqa: E402
from .driver_selection import (  # noqa: E402
    _service_lifecycle_overrides as _driver_spec_lifecycle_kwargs,
)
from .driver_selection import (  # noqa: E402
    driver_image_manages_camera_children as driver_image_manages_camera_children,
)
from .driver_selection import (  # noqa: E402
    get_image_declared_services as get_image_declared_services,
    services_for_twin_blocks,
)
from .driver_selection import (  # noqa: E402
    select_driver_shared_env as select_driver_shared_env,
)
from .driver_selection import (  # noqa: E402
    select_driver_service_image_overrides as select_driver_service_image_overrides,
)


def register_edge(token: str) -> bool:
    return register_edge_outcome(token) == EDGE_REGISTERED


def register_edge_outcome(token: str) -> str:
    """Register this edge; :data:`EDGE_REGISTERED`, :data:`CLOUD_UNREACHABLE`,
    :data:`EDGE_REGISTRATION_FORBIDDEN` (the backend's own 403) or
    :data:`EDGE_REGISTRATION_FAILED`."""
    global _edge_registration_refusal
    fingerprint = get_or_create_fingerprint()
    if not fingerprint:
        logger.warning("Could not load or create edge fingerprint")
        return EDGE_REGISTRATION_FAILED

    base_url = get_runtime_env_var("CYBERWAVE_BASE_URL", DEFAULT_API_URL) or DEFAULT_API_URL
    logger.info("Registering edge with fingerprint=%s at %s", fingerprint, base_url)
    try:
        client = Cyberwave(base_url=base_url, api_key=token)
        edge = client.edges.create(
            fingerprint=fingerprint,
        )
        if edge:
            logger.info("Edge registered successfully")
            try:
                edge_dict = json.loads(edge.to_json()) if hasattr(edge, "to_json") else dict(edge)
                write_or_update_edge_json_file(edge_dict)
            except Exception as exc:
                logger.debug("Could not persist edge.json after registration: %s", exc)
        else:
            logger.warning("Edge registration returned falsy response")
        return EDGE_REGISTERED if edge else EDGE_REGISTRATION_FAILED
    except Exception as exc:
        logger.warning("Edge registration failed: %s: %s", type(exc).__name__, exc)
        if note_cloud_failure(exc):
            return CLOUD_UNREACHABLE
        # A 403 from a proxy or WAF in front of the API has no JSON detail and
        # may pass; only the backend's refusal is permanent.
        detail = _backend_error_detail(exc) if _first_http_status(exc) == 403 else None
        if detail:
            _edge_registration_refusal = detail
            return EDGE_REGISTRATION_FORBIDDEN
        return EDGE_REGISTRATION_FAILED


# Set by a 403 at registration: the backend's reason, and main()'s exit code.
_edge_registration_refusal = ""
_requested_exit_code: Optional[int] = None


def requested_exit_code() -> Optional[int]:
    return _requested_exit_code


def _report_edge_registration_forbidden() -> None:
    """Print and log why a 403 at registration stops edge-core, and what fixes it."""
    lines = (
        f'The backend refused to register this edge: "'
        f'{_edge_registration_refusal or "HTTP 403 Forbidden"}".',
        "Pairing or registering a device needs the 'developer' role or higher in the workspace.",
        "Ask a workspace admin for that role, then run "
        "'sudo systemctl restart cyberwave-edge-core' on Linux, "
        "'cyberwave edge restart' on macOS, or 'cyberwave pair' again.",
        f"Edge Core is exiting with code {EXIT_REGISTRATION_FORBIDDEN}: systemd does not "
        "restart it, while launchd on macOS relaunches it until the role is granted.",
    )
    logger.error(" ".join(lines))
    for line in lines:
        # The backend's text is not Rich markup.
        console.print(f"  {line}", style="red", markup=False, highlight=False)


# Period for the REST keepalive that bumps ``Edge.last_seen_at``. The
# backend's "Standby" window is 90 s, so a 30 s cadence tolerates two
# missed posts before the row drops to "Offline" — the same 3-strikes
# rule we use elsewhere (e.g. MQTT debounce).
HOST_FACTS_KEEPALIVE_PERIOD_SECONDS = 30.0

# Module-level singletons so repeat callers don't spawn duplicate
# threads. The thread is a daemon so process exit doesn't hang on it.
_HOST_FACTS_KEEPALIVE_THREAD: Optional[threading.Thread] = None
_HOST_FACTS_KEEPALIVE_STOP: Optional[threading.Event] = None
_HOST_FACTS_KEEPALIVE_LOCK = threading.Lock()


def _post_host_facts_once(token: str, watchdog: Optional[Any] = None) -> bool:
    """Single ``POST /api/v1/edges/discover`` with current host facts.

    Returns ``True`` when the call succeeded. Failure is non-fatal at
    every call site: we just lose one keepalive cycle (the dashboard
    will hold "Online/Standby" within its window) and the next 30 s
    tick retries.

    *watchdog* is folded in because the SDK cannot see it: ``read_host_facts()``
    only probes ``/dev/watchdog``, so it knows the device exists but not which
    layers are supervising this process.  Riding REST rather than the
    ``edge_health`` heartbeat is the point -- the heartbeat stops at the first
    driver start, and which layers protect an edge is exactly what an operator
    wants to know about an edge that is *running drivers*.
    """
    try:
        from cyberwave.edge.host_metrics import read_host_facts
    except Exception as exc:
        logger.debug("Host facts uploader: read_host_facts unavailable: %s", exc)
        return False

    fingerprint = get_or_create_fingerprint()
    if not fingerprint:
        logger.debug("Host facts uploader: missing fingerprint")
        return False

    base_url = get_runtime_env_var("CYBERWAVE_BASE_URL", DEFAULT_API_URL) or DEFAULT_API_URL
    try:
        facts = read_host_facts().to_dict()
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Host facts uploader: read_host_facts() raised: %s", exc)
        return False

    if watchdog is not None:
        try:
            layers = watchdog.active_layers()
        except Exception:  # pragma: no cover - defensive
            logger.debug("watchdog active_layers() raised", exc_info=True)
        else:
            # Omit the key rather than sending ``[]``: an edge with no layers
            # enabled and an edge running a build that predates this upload are
            # different states, and only the absent key can express the second.
            if layers:
                facts["watchdog_layers"] = list(layers)

    facts["capabilities"] = [driver_updates.CAPABILITY, blocks.CAPABILITY]

    hostname = socket.gethostname() or ""
    try:
        plat = f"{platform.system()}-{platform.machine()}".strip("-")
    except Exception:
        plat = ""

    try:
        client = Cyberwave(base_url=base_url, api_key=token)
        result = client.edges.discover(
            fingerprint=fingerprint,
            hostname=hostname,
            platform=plat,
            host_facts=facts,
        )
        logger.debug(
            "Uploaded host_facts (%d keys) for edge fingerprint=%s",
            len(facts),
            fingerprint,
        )
        # An MQTT command sent while this edge was offline is never replayed;
        # the next tick delivers it here.
        for command in (result or {}).get("driver_deployments") or []:
            try:
                handle_edge_command(command)
            except Exception:
                logger.exception(
                    "Edge command %s (request_id=%s) from /discover failed",
                    command.get("command") if isinstance(command, dict) else "?",
                    command.get("request_id") if isinstance(command, dict) else "?",
                )
        # A list (even empty) is the full desired set; null means the
        # organization has no blocks, so block containers are left alone.
        try:
            blocks.on_discover((result or {}).get("blocks"), token)
        except Exception:
            logger.exception("Blocks from /discover failed")
        network_interfaces = facts.get("network_interfaces")
        if network_interfaces:
            try:
                from .driver_logs import publish_network_facts_log_async

                twin_uuids = [
                    binding["twin_uuid"] for binding in (result or {}).get("twins", [])
                ]
                # Deliberately off-thread: this function runs on the REST
                # keepalive thread, and an MQTT connect against an unreachable
                # broker would stall the next /discover POST past the window
                # that keeps Edge.last_seen_at (and the liveness pill) fresh.
                publish_network_facts_log_async(twin_uuids, network_interfaces, token=token)
            except Exception as exc:
                logger.debug("Network facts log publish failed: %s", exc, exc_info=True)
        return True
    except Exception as exc:
        logger.warning(
            "Host facts upload failed (%s: %s); will retry on next keepalive tick",
            type(exc).__name__,
            exc,
        )
        return False


def _start_host_facts_keepalive(
    token: str,
    *,
    period_seconds: float = HOST_FACTS_KEEPALIVE_PERIOD_SECONDS,
    fire_immediately: bool = True,
    watchdog: Optional[Any] = None,
) -> bool:
    """Spawn (once) a daemon thread that POSTs host facts to ``/discover``.

    The thread fires its first tick **immediately** when
    ``fire_immediately=True`` (the default), then every ``period_seconds``
    after that. Returns ``True`` synchronously as soon as the thread is
    scheduled — the caller never waits for the first POST.

    Doing the bootstrap POST in-thread (instead of synchronously on the
    caller's stack) is critical for systemd ``Type=notify`` units: the
    boot path can fire ``READY=1`` before any network I/O completes, so
    ``systemctl restart`` returns in seconds rather than waiting for the
    backend round-trip — important on slow / flaky links where the POST
    can otherwise sit on its TCP timeout for tens of seconds and push
    the unit past ``TimeoutStartSec``.

    This is also what powers the "Standby" state on the dashboard: the
    backend bumps ``Edge.last_seen_at`` on every ``/discover`` call, and
    the keepalive guarantees that signal stays fresh even when an edge
    has no bound twins (so no MQTT ``edge_health`` is being published).

    Idempotent — repeat calls return immediately if a keepalive is
    already running.
    """
    global _HOST_FACTS_KEEPALIVE_THREAD, _HOST_FACTS_KEEPALIVE_STOP

    with _HOST_FACTS_KEEPALIVE_LOCK:
        existing = _HOST_FACTS_KEEPALIVE_THREAD
        if existing is not None and existing.is_alive():
            return True

        stop_event = threading.Event()
        _HOST_FACTS_KEEPALIVE_STOP = stop_event

        def _loop() -> None:
            # Bootstrap tick: do the first POST on entry when requested.
            # We swallow exceptions both here and on subsequent ticks —
            # a failed upload is recoverable on the next iteration, and
            # propagating would kill the daemon thread silently.
            if fire_immediately:
                try:
                    _post_host_facts_once(token, watchdog=watchdog)
                except Exception as exc:  # pragma: no cover - defensive
                    logger.warning(
                        "Host facts bootstrap tick raised: %s: %s",
                        type(exc).__name__,
                        exc,
                    )

            while not stop_event.wait(timeout=period_seconds):
                try:
                    _post_host_facts_once(token, watchdog=watchdog)
                except Exception as exc:  # pragma: no cover - defensive
                    logger.warning(
                        "Host facts keepalive tick raised: %s: %s",
                        type(exc).__name__,
                        exc,
                    )

        thread = threading.Thread(
            target=_loop,
            name="cyberwave-edge-core.host-facts-keepalive",
            daemon=True,
        )
        _HOST_FACTS_KEEPALIVE_THREAD = thread
        thread.start()

    logger.info(
        "Started host-facts keepalive (period=%.0fs, fire_immediately=%s) — "
        "Edge.last_seen_at will stay fresh independent of twin MQTT activity",
        period_seconds,
        fire_immediately,
    )
    return True


def _stop_host_facts_keepalive() -> None:
    """Signal the keepalive thread to stop. Test/teardown only."""
    global _HOST_FACTS_KEEPALIVE_THREAD, _HOST_FACTS_KEEPALIVE_STOP
    with _HOST_FACTS_KEEPALIVE_LOCK:
        stop_event = _HOST_FACTS_KEEPALIVE_STOP
        thread = _HOST_FACTS_KEEPALIVE_THREAD
        _HOST_FACTS_KEEPALIVE_STOP = None
        _HOST_FACTS_KEEPALIVE_THREAD = None
    if stop_event is not None:
        stop_event.set()
    if thread is not None and thread.is_alive():
        thread.join(timeout=1.0)


def _upload_host_facts_on_startup(token: str, watchdog: Optional[Any] = None) -> bool:
    """Schedule background host-facts upload and the 30 s REST keepalive.

    Called once near the end of :func:`run_startup_checks`. Returns as
    soon as the keepalive thread is *scheduled* — no network I/O happens
    on the caller's stack. The first ``/discover`` POST is performed by
    the keepalive thread itself on entry (see
    :func:`_start_host_facts_keepalive`), and then again every
    ``HOST_FACTS_KEEPALIVE_PERIOD_SECONDS``.

    Why off-stack:

    - Under systemd ``Type=notify``, ``run_startup_checks`` runs before
      ``READY=1`` is sent. A blocking REST POST against a slow or flaky
      backend can push past ``TimeoutStartSec`` and cause
      ``systemctl restart`` to time out with a confusing "job failed"
      error. Doing the bootstrap upload from a daemon thread means the
      service signals ready in seconds even when the network is misbehaving.
    - The previous synchronous-then-keepalive pattern had no upside —
      both paths POSTed the exact same payload to the same endpoint,
      so collapsing them into one in-thread bootstrap loses nothing.

    The function always returns ``True`` because the upload outcome is
    not known synchronously. Visibility of the upload result is via the
    keepalive thread's logs.
    """
    _start_host_facts_keepalive(token, fire_immediately=True, watchdog=watchdog)
    return True


def _build_cyberwave_client(token: str) -> Cyberwave:
    """Create a configured SDK client using runtime environment settings."""
    base_url = get_runtime_env_var("CYBERWAVE_BASE_URL", DEFAULT_API_URL) or DEFAULT_API_URL
    return Cyberwave(base_url=base_url, api_key=token)


def _resolve_edge_for_fingerprint(client: Cyberwave, fingerprint: str) -> Optional[Any]:
    """Resolve the current edge record by fingerprint, creating it if needed."""
    try:
        for edge in client.edges.list():
            if getattr(edge, "fingerprint", None) == fingerprint:
                return edge
    except Exception as exc:
        logger.warning("Failed to list edges while resolving fingerprint %s: %s", fingerprint, exc)

    try:
        return client.edges.create(fingerprint=fingerprint)
    except Exception as exc:
        logger.warning(
            "Failed to create edge while resolving fingerprint %s: %s",
            fingerprint,
            exc,
        )
        return None


def _stop_worker_container_for_restart() -> None:
    """Best-effort graceful stop of the worker container before a full edge restart.

    Calls :meth:`WorkerManager.stop`, which performs a ``docker stop``
    (not ``docker rm``) — the container is left in ``exited`` state so
    operators can ``docker logs`` it and the symmetric
    :func:`_start_worker_container_after_restart` brings it back up on
    a clean ``docker run`` cycle.
    """
    try:
        from .worker_manager import WorkerManager

        environment_uuid = load_environment_uuid() or ""
        if not environment_uuid:
            return
        token = load_token()
        if not token:
            return
        worker_manager = WorkerManager(
            config_dir=CONFIG_DIR,
            environment_uuid=environment_uuid,
            token=token,
        )
        worker_manager.stop()
    except Exception as exc:
        logger.warning("Failed to stop worker container before restart: %s", exc)


def _start_worker_container_after_restart(
    token: str,
    environment_uuid: str,
    fingerprint: str,
) -> bool:
    """Best-effort start of the worker container after a full edge restart.

    Symmetric counterpart to :func:`_stop_worker_container_for_restart`.

    Without this step every edge-core restart command — for example one
    triggered by an admin "Restart edge" action or an operator
    deactivate/reactivate cycle — would tear the worker container down
    via :func:`_stop_worker_container_for_restart` and leave it down
    until :func:`reconcile_worker_lifecycle` ticked again on the runtime
    loop (~5 minutes by default, ``CYBERWAVE_WORKER_SYNC_INTERVAL_LOOPS``
    × loop period). During that window every workflow-driven feature
    that depends on the worker (frame filter, ML inference, detection
    overlays, etc.) silently degrades — the camera driver visibly logs
    ``[FRAME_FILTER] 100.0% of N frames in last 30 s emitted blank
    fallback ... Worker likely down or not publishing on this channel``
    while the user has no immediate way to recover other than waiting.

    The Zenoh router is already restarted on the symmetric path
    (:func:`stop_zenoh_router` / :func:`start_zenoh_router`); this
    function closes the analogous gap for workers.

    Behaves as a no-op when there are no active worker files in
    ``CONFIG_DIR/workers/`` — matching the steady-state semantics of
    :func:`reconcile_worker_lifecycle`, which deliberately leaves the
    worker stopped when no workflows are linked to avoid pulling the
    ``cyberwaveos/edge-ml-worker`` image needlessly (CYB-1766).

    Returns ``True`` when the worker was started, ``False`` when the
    start was skipped (no worker files) or when the start failed
    (best-effort: failure is logged at WARNING and does not propagate
    so the calling restart flow still completes successfully — the
    runtime loop's :func:`reconcile_worker_lifecycle` will retry on the
    next tick, which is exactly the recovery path that exists today).
    """
    try:
        workers_dir = CONFIG_DIR / "workers"
        has_active_workers = workers_dir.is_dir() and any(workers_dir.glob("*.py"))
        if not has_active_workers:
            logger.debug(
                "Skipping worker container start after restart: no active workflow files in %s",
                workers_dir,
            )
            return False

        try:
            twin_uuids = _resolve_worker_sync_twin_uuids(token, environment_uuid, fingerprint)
        except Exception:
            logger.warning(
                "Could not resolve twins for worker container start after "
                "restart; runtime loop reconcile will retry shortly",
                exc_info=True,
            )
            return False

        _start_worker_after_drivers(
            token=token,
            environment_uuid=environment_uuid,
            twin_uuids=twin_uuids,
        )
        return True
    except Exception as exc:
        logger.warning(
            "Failed to start worker container after restart "
            "(runtime loop will retry on next reconcile): %s",
            exc,
        )
        return False


def _utc_now_iso() -> str:
    """ISO-8601 UTC timestamp string for ``Alert.metadata`` annotations.

    Centralised so the edge-core side matches the backend (which uses
    ``timezone.now().isoformat()``).  Mixing unix-epoch floats with
    ISO strings inside the same ``metadata`` bag would force every
    downstream reader (UI, analytics, CLI) to handle both — keep it
    one shape, the ISO string.
    """
    return datetime.now(tz=timezone.utc).isoformat()


def _perform_edge_core_restart(
    token: str,
    *,
    restart_alert: EdgeCoreRestartAlertContext | None = None,
) -> dict[str, Any]:
    """Execute restart workflow: cleanup local state and re-run driver startup.

    ``restart_alert`` is the lifecycle alert created by the backend.
    When present, this function transitions it to ``in_progress`` at
    entry and ``completed`` (with resolve) on a successful return.  The
    ``failed`` transition is owned by the caller
    (:func:`_run_edge_core_restart_worker`) because it needs the
    exception object for the metadata annotation.
    """
    if restart_alert is not None:
        restart_alert.transition(
            EDGE_CORE_RESTART_PHASE_IN_PROGRESS,
            resolve=False,
            extra_metadata={"in_progress_at": _utc_now_iso()},
        )

    # Capture the twins whose driver containers we are about to tear down so
    # we can clear any in-flight ``driver_starting`` alerts that would
    # otherwise be orphaned by the restart.  ``_stop_and_prune_driver_containers``
    # mutates ``_CONTAINER_TWIN_MAP`` in place, so we snapshot it first.
    twin_uuids_to_clear = {
        twin_uuid for twin_uuid in _CONTAINER_TWIN_MAP.values() if twin_uuid
    }

    _stop_worker_container_for_restart()
    removed_json_files = _remove_cached_twin_json_files()
    removed_containers, stopped_containers = _stop_and_prune_driver_containers()

    _clear_stale_driver_starting_alerts(
        twin_uuids_to_clear,
        log_context="edge-core restart",
    )

    environment_uuid = load_environment_uuid(retries=5, retry_delay_seconds=0.2)

    # Stop the Zenoh router container so it is restarted cleanly alongside
    # the driver containers.  Best-effort: failure does not block the restart.
    if environment_uuid:
        stop_zenoh_router(environment_uuid)

    if not environment_uuid:
        logger.warning("No linked environment found; restart completed with cleanup only")
        return {
            "environment_uuid": None,
            "removed_twin_json_files": removed_json_files,
            "removed_driver_containers": removed_containers,
            "stopped_driver_containers": stopped_containers,
            "drivers_started": 0,
            "drivers_discovered": 0,
        }

    fingerprint = get_or_create_fingerprint()
    if not fingerprint:
        raise RuntimeError("Could not load or create edge fingerprint")

    # Re-start Zenoh router before driver containers if configured.
    zenoh_cfg = _get_zenoh_config()
    if zenoh_cfg.router_enabled:
        router_ok = start_zenoh_router(zenoh_cfg, environment_uuid)
        if not router_ok:
            logger.warning(
                "Zenoh router failed to start during restart; "
                "driver containers will use peer-to-peer discovery"
            )

    results = fetch_and_run_twin_drivers(token, environment_uuid, fingerprint)
    started = sum(1 for result in results if result.get("success"))

    if started > 0:
        _stop_bootstrap_edge_health_publisher()

    worker_started = _start_worker_container_after_restart(
        token, environment_uuid, fingerprint
    )

    summary = {
        "environment_uuid": environment_uuid,
        "removed_twin_json_files": removed_json_files,
        "removed_driver_containers": removed_containers,
        "stopped_driver_containers": stopped_containers,
        "drivers_started": started,
        "drivers_discovered": len(results),
        "worker_started": worker_started,
    }
    logger.info(
        "Edge-core restart complete: env=%s removed_json=%d removed_containers=%d "
        "stopped_containers=%d started=%d/%d worker_started=%s",
        environment_uuid,
        len(removed_json_files),
        len(removed_containers),
        len(stopped_containers),
        started,
        len(results),
        worker_started,
    )
    return summary


def _run_edge_core_restart_worker(
    request_id: str, alert_uuid: Optional[str] = None
) -> None:
    """Execute restart flow in a background thread.

    Owns the terminal phase transitions for the ``edge_core_restart``
    alert created by the backend:

    - ``completed`` (with resolve) on a clean return.
    - ``failed``    (with resolve) when ``_perform_edge_core_restart``
      raises.  The exception text is recorded under
      ``metadata.error`` so operators can diagnose without combing
      through journalctl.
    - ``failed``    (with resolve, ``metadata.reason='concurrent_restart'``)
      when another restart is already in flight in this process — without
      this branch the new alert would orphan in ``requested`` until the
      backend reaper times it out (5 min), confusing operators staring at
      what looks like a stuck restart.

    The ``in_progress`` transition lives inside
    :func:`_perform_edge_core_restart` itself so it fires *after* we
    have committed to doing work but *before* any side-effects, which
    is the right semantic for "I have started".
    """
    global _EDGE_RESTART_IN_PROGRESS

    # Build the alert context before we touch the lock so we can use it
    # in the "already in progress" branch below without holding the
    # lock across HTTP calls (transition() reaches out to the backend).
    restart_alert = EdgeCoreRestartAlertContext(alert_uuid=alert_uuid)

    with _EDGE_RESTART_LOCK:
        already_in_progress = _EDGE_RESTART_IN_PROGRESS
        if not already_in_progress:
            _EDGE_RESTART_IN_PROGRESS = True

    if already_in_progress:
        logger.info(
            "Ignoring restart request %s: restart already in progress",
            request_id or "no-request-id",
        )
        restart_alert.transition(
            EDGE_CORE_RESTART_PHASE_FAILED,
            resolve=True,
            extra_metadata={
                "reason": "concurrent_restart",
                "error": "another edge-core restart was already in progress",
                "failed_at": _utc_now_iso(),
            },
        )
        return

    try:
        if not wait_for_driver_activations(ACTIVATION_WAIT_BEFORE_RESTART_SECONDS):
            logger.warning("Restarting edge-core with a driver activation still running")
        token = load_token()
        if not token:
            logger.warning(
                "Ignoring restart request %s: no token available",
                request_id or "no-request-id",
            )
            # Without a token we cannot transition the alert either —
            # the backend reaper will eventually time it out.
            return
        try:
            _perform_edge_core_restart(token, restart_alert=restart_alert)
        except Exception as exc:
            logger.exception(
                "Edge-core restart request %s failed",
                request_id or "no-request-id",
            )
            restart_alert.transition(
                EDGE_CORE_RESTART_PHASE_FAILED,
                resolve=True,
                extra_metadata={
                    "error": str(exc)[:500],
                    "failed_at": _utc_now_iso(),
                },
            )
            return
        restart_alert.transition(
            EDGE_CORE_RESTART_PHASE_COMPLETED,
            resolve=True,
            extra_metadata={"completed_at": _utc_now_iso()},
        )
    finally:
        with _EDGE_RESTART_LOCK:
            _EDGE_RESTART_IN_PROGRESS = False


def _handle_restart_command(payload: dict[str, Any]) -> None:
    request_id = str(payload.get("request_id", "")).strip()
    # ``alert_uuid`` is the lifecycle alert created by the backend in
    # ``POST /api/v1/edges/{uuid}/restart-core``.  Missing when the
    # restart was triggered by something other than that endpoint
    # (direct CLI publish, smoke-test harness, …) — the worker treats
    # the missing UUID as a no-op for alert updates.
    alert_uuid = str(payload.get("alert_uuid", "")).strip() or None

    logger.info(
        "Received edge restart command request_id=%s alert=%s",
        request_id or "none",
        alert_uuid or "none",
    )
    worker = threading.Thread(
        target=_run_edge_core_restart_worker,
        args=(request_id, alert_uuid),
        name=f"edge-core-restart-{(request_id or 'no-id')[:12]}",
        daemon=True,
    )
    worker.start()


def register_edge_command(command: str, handler: Callable[[dict[str, Any]], None]) -> None:
    """Act on ``command`` however the backend delivers it (MQTT or ``/edges/discover``).

    A handler sees each ``request_id`` once and must return quickly: hand slow work
    to a thread.
    """
    _EDGE_COMMAND_HANDLERS[command.strip().lower()] = handler


def _edge_command_key(command: str, request_id: str) -> str:
    """The dedupe key. One deployment's stage and activate commands share a request_id, so
    the command is part of it. Empty (never deduplicated) without a request_id."""
    return f"{command}:{request_id}" if request_id else ""


def forget_edge_command(command: str, request_id: str) -> None:
    """Let the backend's next delivery of *command* run again.

    For a handler that hands its work to a thread and so cannot raise when the work fails:
    the thread calls this when it could not finish the job in a way the backend will see.
    """
    key = _edge_command_key(command, request_id)
    if not key:
        return
    with _EDGE_COMMAND_DEDUPE_LOCK:
        try:
            _HANDLED_EDGE_COMMAND_REQUEST_IDS.remove(key)
        except ValueError:  # already evicted from the bounded window
            pass


def handle_edge_command(payload: Any) -> bool:
    """Run the handler registered for ``payload["command"]``; True when one ran.

    An unregistered command is ignored, so a newer backend can send an older edge
    a command it does not know. A command and ``request_id`` pair is recorded before
    the handler runs, so a repeat is dropped even while the first is still in flight.
    A handler that raises releases it, so the backend's next delivery gets a second try.
    """
    if not isinstance(payload, dict):
        logger.warning("Ignoring edge command with non-dict payload: %r", payload)
        return False

    command = str(payload.get("command", "")).strip().lower()
    handler = _EDGE_COMMAND_HANDLERS.get(command)
    if handler is None:
        return False

    request_id = str(payload.get("request_id", "")).strip()
    dedupe_key = _edge_command_key(command, request_id)
    if dedupe_key:
        with _EDGE_COMMAND_DEDUPE_LOCK:
            if dedupe_key in _HANDLED_EDGE_COMMAND_REQUEST_IDS:
                return False
            _HANDLED_EDGE_COMMAND_REQUEST_IDS.append(dedupe_key)

    try:
        handler(payload)
    except Exception:
        if dedupe_key:
            with _EDGE_COMMAND_DEDUPE_LOCK:
                try:
                    _HANDLED_EDGE_COMMAND_REQUEST_IDS.remove(dedupe_key)
                except ValueError:  # already evicted from the bounded window
                    pass
        raise
    return True


def _handle_edge_command_message(*args: Any) -> None:
    """Handle MQTT command message for this edge."""
    if len(args) == 1:
        payload = args[0]
    elif len(args) >= 2:
        payload = args[1]
    else:
        return
    handle_edge_command(payload)


def _register_builtin_edge_commands() -> None:
    register_edge_command(EDGE_COMMAND_RESTART, _handle_restart_command)
    register_edge_command(driver_updates.STAGE_COMMAND, driver_updates.handle_stage_command)
    register_edge_command(
        driver_activation.ACTIVATE_COMMAND, driver_activation.handle_activate_command
    )
    register_edge_command(blocks.ENSURE_COMMAND, blocks.handle_ensure_blocks)
    for command in remote_access.COMMANDS:
        # ``handle_command`` is looked up per call so tests can patch it.
        register_edge_command(
            command,
            lambda payload, command=command: remote_access.handle_command(command, payload),
        )


_register_builtin_edge_commands()


def _resolve_edge_uuid(token: str) -> Optional[str]:
    """Resolve this edge's backend UUID from its fingerprint."""
    fingerprint = get_or_create_fingerprint()
    if not fingerprint:
        logger.warning("Cannot resolve edge: edge fingerprint unavailable")
        return None

    client = _build_cyberwave_client(token)
    edge = _resolve_edge_for_fingerprint(client, fingerprint)
    if not edge:
        return None

    edge_uuid = str(getattr(edge, "uuid", "") or "")
    if not edge_uuid:
        logger.warning("Cannot resolve edge: resolved edge has no UUID")
        return None
    return edge_uuid


def ensure_edge_command_subscription() -> bool:
    """Subscribe once to this edge's MQTT command topic."""
    global _EDGE_COMMAND_SUBSCRIBED
    if _EDGE_COMMAND_SUBSCRIBED:
        return True

    token = load_token()
    if not token:
        return False

    with _EDGE_COMMAND_SUBSCRIPTION_LOCK:
        if _EDGE_COMMAND_SUBSCRIBED:
            return True

        edge_uuid = _resolve_edge_uuid(token)
        if not edge_uuid:
            return False

        mqtt_client = _get_shared_mqtt_client(token)
        if not mqtt_client:
            logger.warning("Cannot subscribe to edge commands: MQTT client unavailable")
            return False

        try:
            remote_access.on_edge_resolved(edge_uuid)
        except Exception:
            logger.exception("Remote access setup failed")

        topic = f"{mqtt_client.mqtt.topic_prefix}edges/{edge_uuid}/command"
        mqtt_client.mqtt.subscribe(topic, _handle_edge_command_message)
        _EDGE_COMMAND_SUBSCRIBED = True
        logger.info("Subscribed to edge command topic: %s", topic)
        return True


# ---------------------------------------------------------------------------
# Twin command subscription (handles sync_workflows from CLI)
# ---------------------------------------------------------------------------


def _handle_twin_command_message(*args: Any) -> None:
    """Handle MQTT command message received on a twin command topic."""
    if len(args) == 1:
        payload = args[0]
    elif len(args) >= 2:
        payload = args[1]
    else:
        return

    if not isinstance(payload, dict):
        logger.warning("Ignoring twin command with non-dict payload: %r", payload)
        return

    command = str(payload.get("command", "")).strip().lower()

    # Shared dedupe across every known twin command. MQTT QoS retries and
    # broker re-publishes can deliver the same message multiple times, and
    # ``sync_workflows`` (cheap but not free — spawns a thread, hits the
    # backend) benefits from the same idempotency that ``remove_workflow_worker``
    # needs for correctness on duplicate filenames.
    if command in {
        TWIN_COMMAND_SYNC_WORKFLOWS,
        TWIN_COMMAND_REMOVE_WORKFLOW_WORKER,
    }:
        request_id = str(payload.get("request_id", "")).strip()
        if request_id:
            if request_id in _HANDLED_TWIN_COMMAND_REQUEST_IDS:
                logger.debug(
                    "Skipping duplicate %s command request_id=%s",
                    command,
                    request_id,
                )
                return
            _HANDLED_TWIN_COMMAND_REQUEST_IDS.append(request_id)

    if command == TWIN_COMMAND_SYNC_WORKFLOWS:
        logger.info(
            "Received %s command via MQTT — triggering immediate worker sync",
            command,
        )
        worker = threading.Thread(
            target=_run_immediate_worker_sync,
            name="twin-cmd-sync-workflows",
            daemon=True,
        )
        worker.start()
        return

    if command == TWIN_COMMAND_REMOVE_WORKFLOW_WORKER:
        logger.info(
            "Received %s command via MQTT — surgical worker file removal "
            "request_id=%s workflow=%s",
            command,
            str(payload.get("request_id", "")).strip() or "none",
            payload.get("workflow_uuid") or "unknown",
        )
        worker = threading.Thread(
            target=_run_remove_workflow_worker,
            args=(payload,),
            name="twin-cmd-remove-workflow-worker",
            daemon=True,
        )
        worker.start()
        return

    logger.debug("Ignoring unknown twin command: %s", command)


def _run_immediate_worker_sync() -> None:
    """Run an immediate worker sync, then reconcile the container lifecycle.

    Chains :func:`reconcile_worker_lifecycle` so the container starts
    or stops *now* rather than on the next periodic tick. Skipped on
    sync errors to avoid churning on transient backend failures.
    """
    try:
        summary = reconcile_worker_sync()
        logger.info(
            "Immediate worker sync complete: written=%d removed=%d unchanged=%d errors=%d",
            summary["written"],
            summary["removed"],
            summary["unchanged"],
            summary["errors"],
        )
    except Exception:
        logger.exception("Immediate worker sync failed")
        return

    if summary.get("errors"):
        return

    try:
        reconcile_worker_lifecycle(summary)
    except Exception:
        logger.exception(
            "Worker lifecycle reconcile after immediate sync failed"
        )
        return

    try:
        _hot_reload_running_worker(summary, reason="immediate-worker-sync")
    except Exception:
        logger.exception("Worker hot-reload after immediate sync failed")


def _hot_reload_running_worker(
    summary: dict[str, int], *, reason: str
) -> None:
    """Bounce an already-running worker container so new ``wf_*.py`` load.

    ``reconcile_worker_lifecycle`` only calls ``WorkerManager.start()``,
    which is a no-op while the container is already running — without
    this the MQTT-driven sync leaves stale modules loaded until the
    next file-watch tick (~15 s + 10 s cool-down). Routes through
    :meth:`WorkerWatcher.force_restart` so model pre-download, failure
    alerts, and watcher state-sync happen the same way as the file-watch
    restart path. No-op when nothing changed, no watcher is registered
    yet (cold-boot), the container is not currently ``running``, or the
    container started after the writes and therefore already loaded them.
    """
    from .docker_helpers import (  # noqa: PLC0415
        container_status_of,
        docker_inspect,
    )

    if not summary.get("written") and not summary.get("removed"):
        return

    watcher = _get_active_worker_watcher()
    if watcher is None:
        return

    container_name = watcher.worker_manager.container_name
    # One inspect, two questions: is it running, and is it newer than the
    # files we just wrote. ``container_status_of`` reads the same payload.
    try:
        inspect = docker_inspect(container_name)
    except Exception:
        logger.debug("Worker container status lookup failed", exc_info=True)
        return

    if container_status_of(inspect) != "running":
        return

    if watcher.worker_manager.container_started_after_worker_writes(inspect):
        logger.info(
            "Skipping hot-reload of worker container %s (reason=%r): it started "
            "after the newest change in the workers directory, so it already "
            "loaded them",
            container_name,
            reason,
        )
        return

    logger.info(
        "Hot-reloading worker container %s (reason=%r, written=%d, removed=%d)",
        container_name,
        reason,
        summary.get("written", 0),
        summary.get("removed", 0),
    )
    watcher.force_restart(reason=reason)


def _run_remove_workflow_worker(payload: dict) -> None:
    """Surgically unlink the ``wf_*.py`` file(s) named in *payload*.

    Handler for the backend ``remove_workflow_worker`` MQTT command.
    Idempotent: ``unlink(missing_ok=True)`` plus the ``request_id``
    dedupe in :func:`_handle_twin_command_message` make duplicate
    deliveries safe. Always reconciles container lifecycle so the
    worker container stops the moment the directory is empty.
    """
    workers_dir = CONFIG_DIR / "workers"

    raw_filenames = payload.get("worker_filenames") or []
    if not isinstance(raw_filenames, list):
        logger.warning(
            "Ignoring remove_workflow_worker with non-list worker_filenames: %r",
            raw_filenames,
        )
        return

    removed_any = False
    for raw_filename in raw_filenames:
        if not isinstance(raw_filename, str):
            logger.warning(
                "Skipping non-string worker_filename in remove_workflow_worker: %r",
                raw_filename,
            )
            continue

        filename = raw_filename.strip()
        if not _REMOVE_WORKER_FILENAME_RE.match(filename):
            logger.warning(
                "Refusing remove_workflow_worker filename outside wf_<hex>.py shape: %r",
                filename,
            )
            continue

        target = workers_dir / filename
        try:
            existed = target.exists()
            target.unlink(missing_ok=True)
            # Clear the bulk-sync two-strikes record so the next
            # periodic tick doesn't emit a bogus stale-file warning.
            _WORKER_SYNC_PREVIOUSLY_MISSING.discard(filename)
            if existed:
                removed_any = True
                logger.info(
                    "remove_workflow_worker unlinked %s",
                    filename,
                )
            else:
                logger.info(
                    "remove_workflow_worker no-op (already absent): %s",
                    filename,
                )
        except OSError:
            logger.exception(
                "remove_workflow_worker failed to unlink %s",
                filename,
            )

    # Reconcile is idempotent: stops the container only when the
    # workers directory is now empty.
    summary = {
        "written": 0,
        "removed": 1 if removed_any else 0,
        "unchanged": 0,
        "errors": 0,
    }
    try:
        reconcile_worker_lifecycle(summary)
    except Exception:
        logger.exception(
            "Worker lifecycle reconcile after remove_workflow_worker failed"
        )

    if removed_any:
        try:
            _hot_reload_running_worker(summary, reason="remove-workflow-worker")
        except Exception:
            logger.exception(
                "Worker hot-reload after remove_workflow_worker failed"
            )


def ensure_twin_command_subscriptions() -> bool:
    """Reconcile MQTT command topic subscriptions with the linked twin set.

    Subscribes to ``cyberwave/twin/{twin_uuid}/command`` for every twin
    currently linked to this edge, and unsubscribes from topics for twins
    that are no longer linked. Idempotent and cheap when nothing changed.

    Listens for ``sync_workflows`` commands published either by the CLI
    (``cyberwave workflow sync`` / ``cyberwave edge sync-workflows``) or
    by the dashboard (``POST /api/v1/twins/{uuid}/sync-workflows``).

    Returns ``True`` when the subscription set is in sync with the API
    (including the case where there are no linked twins), and ``False``
    when reconciliation could not be attempted (missing token / env /
    fingerprint, API failure, or no MQTT client available).
    """
    token = load_token()
    if not token:
        return False

    with _TWIN_COMMAND_SUBSCRIPTION_LOCK:
        environment_uuid = load_environment_uuid()
        if not environment_uuid:
            return False

        fingerprint = get_or_create_fingerprint()
        if not fingerprint:
            return False

        try:
            desired_uuids = set(
                _resolve_worker_sync_twin_uuids(
                    token, environment_uuid, fingerprint
                )
            )
        except Exception as exc:
            if not note_cloud_failure(exc):
                logger.exception("Could not list linked twins for command subscription")
            return False

        # Fast path: nothing to add or remove. Avoids touching the MQTT
        # client (and creating one when no twins are linked yet).
        if desired_uuids == _SUBSCRIBED_TWIN_COMMAND_UUIDS:
            return True

        mqtt_client = _get_shared_mqtt_client(token)
        if not mqtt_client:
            return False

        prefix = mqtt_client.mqtt.topic_prefix
        to_subscribe = desired_uuids - _SUBSCRIBED_TWIN_COMMAND_UUIDS
        to_unsubscribe = _SUBSCRIBED_TWIN_COMMAND_UUIDS - desired_uuids

        for twin_uuid in sorted(to_subscribe):
            topic = f"{prefix}cyberwave/twin/{twin_uuid}/command"
            try:
                mqtt_client.mqtt.subscribe(topic, _handle_twin_command_message)
            except Exception:
                logger.exception(
                    "Failed to subscribe to twin command topic: %s", topic
                )
                continue
            _SUBSCRIBED_TWIN_COMMAND_UUIDS.add(twin_uuid)
            logger.info("Subscribed to twin command topic: %s", topic)

        for twin_uuid in sorted(to_unsubscribe):
            topic = f"{prefix}cyberwave/twin/{twin_uuid}/command"
            try:
                mqtt_client.mqtt.unsubscribe(topic)
            except Exception:
                logger.exception(
                    "Failed to unsubscribe from twin command topic: %s", topic
                )
                # Drop from the tracked set anyway so we don't loop forever
                # trying to unsubscribe a topic the broker already forgot.
            _SUBSCRIBED_TWIN_COMMAND_UUIDS.discard(twin_uuid)
            logger.info("Unsubscribed from twin command topic: %s", topic)

        return True


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base* and return the result.

    - Dict values are merged recursively.
    - All other values in *override* take precedence over *base*.
    - Keys that only exist in *base* are preserved.
    """
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def write_or_update_twin_json_file(twin_uuid: str, twin_data: dict, asset_data: dict) -> bool:
    """
    Writes the content of the JSON twin into the disk, so that the docker container can read it
    and use it to start the driver correctly.

    If the JSON file already exists on disk, the new data is deep-merged on top
    of the existing content so that any locally-written keys are preserved.
    Existing files are rewritten in place so bind-mounted driver containers keep
    seeing the same inode.

    Written with mode ``0o644`` (world-readable) — same rationale as
    ``edge.json``/``fingerprint.json``: the file carries device metadata (no
    secrets) and is bind-mounted into driver containers that run as an
    unprivileged user (UID 1001). A restrictive ``0o600`` owned by ``root``/the
    edge user makes the in-container read fail with ``PermissionError`` and
    silently disables metadata-driven device selection.
    """
    twin_data["asset"] = asset_data
    twin_json_file = CONFIG_DIR / f"{twin_uuid}.json"

    # Docker bind mounts create a directory when the source path doesn't exist.
    # Clean up so we can write a regular file.
    if twin_json_file.is_dir():
        logger.warning(
            "Twin file path %s is a directory (likely from a Docker bind mount), removing it",
            twin_json_file,
        )
        shutil.rmtree(twin_json_file)

    # Merge with existing data so local-only keys are not lost.
    if twin_json_file.exists():
        try:
            with open(twin_json_file) as f:
                existing_data: dict = json.load(f)
            twin_data = _deep_merge(existing_data, twin_data)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning(
                "Could not read existing twin file %s, overwriting: %s",
                twin_json_file,
                exc,
            )

    def _json_default(obj: Any) -> Any:
        """Handle non-serializable types (e.g. datetime from SDK responses)."""
        if isinstance(obj, (datetime, date)):
            return obj.isoformat()
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    rendered_json = json.dumps(twin_data, indent=2, default=_json_default) + "\n"

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    if twin_json_file.exists():
        _rewrite_twin_json_in_place(twin_json_file, rendered_json)
    else:
        temp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                dir=CONFIG_DIR,
                prefix=f"{twin_uuid}.",
                suffix=".tmp",
                delete=False,
                encoding="utf-8",
            ) as temp_file:
                temp_file.write(rendered_json)
                temp_file.flush()
                os.fsync(temp_file.fileno())
                temp_path = temp_file.name
            if os.name != "nt":
                os.chmod(temp_path, 0o644)
            os.replace(temp_path, twin_json_file)
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.unlink(temp_path)
                except OSError:
                    logger.debug(
                        "Failed to remove temp twin JSON file %s",
                        temp_path,
                        exc_info=True,
                    )

    checksum = _calculate_file_checksum(twin_json_file)
    if checksum:
        _TWIN_FILE_CHECKSUMS[twin_uuid] = checksum
    else:
        _TWIN_FILE_CHECKSUMS.pop(twin_uuid, None)
    _TWIN_JSON_LAST_GOOD[twin_uuid] = rendered_json
    _reset_driver_metadata_baseline(twin_uuid, twin_data.get("metadata"))
    return True


def _rewrite_twin_json_in_place(twin_json_file: Path, rendered: str) -> None:
    """Overwrite *twin_json_file* keeping its inode, which single-file bind mounts follow."""
    data = rendered.encode("utf-8")
    with tempfile.NamedTemporaryFile(
        dir=twin_json_file.parent, prefix=f"{twin_json_file.stem}.", suffix=".tmp"
    ) as probe:
        probe.write(data)
        probe.flush()
        os.fsync(probe.fileno())
        # No O_TRUNC, so the file is never empty; a shorter document is padded with spaces, which JSON ignores.
    fd = os.open(twin_json_file, os.O_WRONLY | getattr(os, "O_BINARY", 0))
    try:
        view = memoryview(data.ljust(os.fstat(fd).st_size, b" "))
        while view:
            view = view[os.write(fd, view) :]
        os.ftruncate(fd, len(data))
        os.fsync(fd)
    finally:
        os.close(fd)
    if os.name != "nt":
        try:
            os.chmod(twin_json_file, 0o644)
        except OSError:
            pass


def _calculate_file_checksum(path: Path) -> Optional[str]:
    """Return SHA-256 checksum for *path* or None on read failures."""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as file_handle:
            for chunk in iter(lambda: file_handle.read(8192), b""):
                digest.update(chunk)
    except OSError as exc:
        logger.warning("Failed to read twin JSON file %s: %s", path, exc)
        return None
    return digest.hexdigest()


def _extract_twin_update_payload(twin_json_data: dict[str, Any]) -> dict[str, Any]:
    """Build safe payload for PUT /api/v1/twins/{uuid} from local twin JSON.

    Only fields the edge legitimately owns are included.  Asset and
    environment assignments are managed via the UI/API, not the edge.
    """
    return {
        key: twin_json_data[key] for key in _TWIN_UPDATE_ALLOWED_FIELDS if key in twin_json_data
    }


def _sync_twin_json_file_with_backend(
    client: Cyberwave, twin_uuid: str, twin_json_file: Path
) -> bool:
    """Push one changed twin JSON file to backend using the REST twin update."""
    try:
        with open(twin_json_file) as file_handle:
            twin_json_data = json.load(file_handle)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Twin JSON sync skipped for %s: invalid JSON (%s)", twin_json_file, exc)
        return False

    if not isinstance(twin_json_data, dict):
        logger.warning(
            "Twin JSON sync skipped for %s: expected object root",
            twin_json_file,
        )
        return False

    payload = _extract_twin_update_payload(twin_json_data)
    if not payload:
        logger.warning(
            "Twin JSON sync skipped for %s: no updatable fields found",
            twin_json_file,
        )
        return False

    try:
        client.twins.update(twin_uuid, **payload)
        logger.info(
            "Synced updated twin JSON for %s (fields=%s)",
            twin_uuid,
            sorted(payload.keys()),
        )
        return True
    except Exception as exc:
        note_twin_call_failure(exc)
        logger.warning("Failed to sync twin JSON for %s: %s", twin_uuid, exc)
        return False


# Fields the edge will overwrite from the backend twin into the local JSON
# file when the local file has not changed since the last cycle. Kept narrow
# on purpose:
#
#   * ``metadata`` is the canonical case — operator-driven flags such as
#     ``frame_filter_enabled`` are toggled in the UI and need to reach the
#     driver container's environment via ``entrypoint.sh``. Without a pull
#     leg the only way to push a UI change to the edge was to restart
#     edge-core (which re-fetches twins on startup).
#
# Adding more fields here is OK as long as they are *backend-owned* — i.e.
# the edge never legitimately mutates them locally. Pulling a field that
# the edge also writes would silently clobber the local edit on the next
# cycle.
_TWIN_PULL_ALLOWED_FIELDS = frozenset({"metadata"})


def _coerce_twin_to_dict(twin: Any) -> dict[str, Any] | None:
    """Best-effort conversion of an SDK twin object to a plain dict."""
    if isinstance(twin, dict):
        return twin
    for attr in ("to_dict", "model_dump", "dict"):
        method = getattr(twin, attr, None)
        if callable(method):
            try:
                value = method()
            except Exception:
                continue
            if isinstance(value, dict):
                return value
    if hasattr(twin, "__dict__") and isinstance(twin.__dict__, dict):
        return {k: v for k, v in twin.__dict__.items() if not k.startswith("_")}
    return None


def _changed_top_level_keys(old: Any, new: Any) -> frozenset[str]:
    old_dict = old if isinstance(old, dict) else {}
    new_dict = new if isinstance(new, dict) else {}
    return frozenset(
        key
        for key in old_dict.keys() | new_dict.keys()
        if key not in old_dict or key not in new_dict or old_dict[key] != new_dict[key]
    )


def _pull_twin_json_file_from_backend(
    client: Cyberwave, twin_uuid: str, twin_json_file: Path
) -> Optional[frozenset[str]]:
    """Apply backend-managed twin fields to the local JSON file, rewriting it in place.

    An unreadable local file is rebuilt from the last copy edge-core wrote or read intact. Returns
    the top-level ``metadata`` keys that changed, or None when the file was not rewritten.
    """
    if not twin_json_file.exists():
        return None

    try:
        with open(twin_json_file, encoding="utf-8") as file_handle:
            text = file_handle.read()
        local_data = json.loads(text)
    except (OSError, ValueError):
        local_data = None
    repair = not isinstance(local_data, dict)
    if not repair:
        _TWIN_JSON_LAST_GOOD[twin_uuid] = text
        _TWIN_JSON_REPAIR_WARNED.discard(twin_uuid)
    elif twin_uuid not in _TWIN_JSON_LAST_GOOD:
        if twin_uuid not in _TWIN_JSON_REPAIR_WARNED:
            _TWIN_JSON_REPAIR_WARNED.add(twin_uuid)
            logger.warning(
                "Twin JSON for %s is unreadable and edge-core holds no intact copy; "
                "the next driver launch rewrites it",
                twin_uuid,
            )
        return None
    else:
        logger.warning("Twin JSON for %s is unreadable; repairing it", twin_uuid)
        local_data = json.loads(_TWIN_JSON_LAST_GOOD[twin_uuid])

    try:
        twin = client.twins.get_raw(twin_uuid)
    except Exception as exc:
        note_twin_call_failure(exc)
        logger.debug("Twin pull skipped for %s: backend fetch failed (%s)", twin_uuid, exc)
        return None
    note_cloud_success()

    backend_data = _coerce_twin_to_dict(twin)
    if backend_data is None:
        logger.debug("Twin pull skipped for %s: cannot serialize backend twin", twin_uuid)
        return None

    changed_fields = sorted(
        field
        for field in _TWIN_PULL_ALLOWED_FIELDS
        if field in backend_data and (repair or local_data.get(field) != backend_data[field])
    )
    if not changed_fields and not repair:
        return None
    old_metadata = local_data.get("metadata")
    for field in changed_fields:
        local_data[field] = backend_data[field]

    def _json_default(obj: Any) -> Any:
        if isinstance(obj, (datetime, date)):
            return obj.isoformat()
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    rendered = json.dumps(local_data, indent=2, default=_json_default) + "\n"
    try:
        _rewrite_twin_json_in_place(twin_json_file, rendered)
    except OSError as exc:
        logger.warning("Failed to write twin JSON %s: %s", twin_json_file, exc)
        return None
    _TWIN_JSON_LAST_GOOD[twin_uuid] = rendered

    changed_keys = _changed_top_level_keys(old_metadata, local_data.get("metadata"))
    logger.info(
        "Pulled twin JSON updates for %s from backend (fields=%s, metadata keys=%s)",
        twin_uuid,
        changed_fields,
        sorted(changed_keys),
    )
    return changed_keys


def _build_twin_sync_client() -> Optional[Cyberwave]:
    """Construct an SDK client for twin sync, returning None on failure."""
    token = load_token()
    if not token:
        logger.warning("Cannot reconcile twin JSON files: no API token available")
        return None

    base_url = get_runtime_env_var("CYBERWAVE_BASE_URL", DEFAULT_API_URL) or DEFAULT_API_URL
    try:
        return Cyberwave(base_url=base_url, token=token)
    except Exception as exc:
        logger.warning("Cannot reconcile twin JSON files: failed to create client (%s)", exc)
        return None


def reconcile_twin_json_file_sync() -> dict[str, Any]:
    """Push locally changed twin JSON files to the backend and pull backend metadata into the rest.

    Returns counters plus ``metadata_changes``, the top-level metadata keys each pull changed.
    """
    changed_candidates: list[tuple[str, Path, str]] = []
    active_twin_uuids: set[str] = set()

    for json_file in sorted(CONFIG_DIR.glob("*.json")):
        if not is_driver_twin_json_file(json_file):
            continue

        twin_uuid = json_file.stem
        active_twin_uuids.add(twin_uuid)
        checksum = _calculate_file_checksum(json_file)
        if not checksum:
            continue

        previous_checksum = _TWIN_FILE_CHECKSUMS.get(twin_uuid)
        if previous_checksum is None:
            _TWIN_FILE_CHECKSUMS[twin_uuid] = checksum
            continue
        if previous_checksum == checksum:
            continue

        changed_candidates.append((twin_uuid, json_file, checksum))

    for stale_twin_uuid in set(_TWIN_FILE_CHECKSUMS) - active_twin_uuids:
        _TWIN_FILE_CHECKSUMS.pop(stale_twin_uuid, None)
        _TWIN_JSON_LAST_GOOD.pop(stale_twin_uuid, None)

    metadata_changes: dict[str, frozenset[str]] = {}
    summary: dict[str, Any] = {
        "tracked": len(active_twin_uuids),
        "changed": len(changed_candidates),
        "synced": 0,
        "pulled": 0,
        "metadata_changes": metadata_changes,
    }
    # A paused breaker leaves the local changes unsynced (their checksums are
    # not advanced), so they are pushed once the backend is back.
    if not active_twin_uuids or cloud_reconciliation_paused():
        return summary

    client = _build_twin_sync_client()
    if client is None:
        return summary

    pushed_uuids: set[str] = set()
    for twin_uuid, twin_json_file, checksum in changed_candidates:
        if cloud_reconciliation_paused():
            return summary
        if _sync_twin_json_file_with_backend(client, twin_uuid, twin_json_file):
            _TWIN_FILE_CHECKSUMS[twin_uuid] = checksum
            summary["synced"] += 1
            pushed_uuids.add(twin_uuid)
            _rebaseline_driver_metadata(twin_uuid)

    for twin_uuid in sorted(active_twin_uuids):
        if cloud_reconciliation_paused():
            break
        if twin_uuid in pushed_uuids:
            # Already in sync this cycle; the next cycle's pull will surface
            # any concurrent backend edits.
            continue
        twin_json_file = CONFIG_DIR / f"{twin_uuid}.json"
        changed_keys = _pull_twin_json_file_from_backend(client, twin_uuid, twin_json_file)
        if changed_keys is not None:
            new_checksum = _calculate_file_checksum(twin_json_file)
            if new_checksum:
                _TWIN_FILE_CHECKSUMS[twin_uuid] = new_checksum
            summary["pulled"] += 1
            metadata_changes[twin_uuid] = changed_keys

    return summary


DRIVER_RESTART_NEEDED_ALERT = "driver_restart_needed"
DRIVER_METADATA_RESTART_SUPPRESSED_ALERT = "driver_metadata_restart_suppressed"
# Metadata the backend, an edge bridge or a dedicated endpoint writes while the
# robot runs. None of it configures a driver, so the config digest and the
# changed-key list both ignore it. Keep it a superset of the backend registry's
# reported Twin.metadata keys (test_entity_keys.py checks this copy).
_RUNTIME_METADATA_KEYS = frozenset(
    {
        "status",
        "power",
        "motor_temps",
        "performance",
        "active_map_uuid",
        "active_map_type",
        "active_map_resolution",
        "finalize_active_map_request",
        "last_finalized_map_uuid",
        "last_finalized_map_name",
        "navigation_lifecycle",
        "localization",
        "active_map_abort",
        "relocalization_retry_request",
        "fiducial_relocalization",
        "mapping_fiducials",
        "speaker_device",
        "audio_routing",
        "robot_dump",
        "edge_fingerprint",
        # Staged-update progress the backend patches into each pin's deployment
        # while an image downloads, every few seconds. Not driver configuration.
        "driver_pins",
        # Sensor readings and their out-of-range verdict, live and simulated: the
        # backend rewrites them with every reading a driver sends (CYB-5121).
        "readings",
        "sensor_status",
        "simulation_telemetry",
        # The newest time the twin's live readings are from (CYB-5140), which the
        # backend rewrites with every reading; its simulation counterpart sits in
        # `simulation_telemetry`.
        "readings_at",
        # The origin tag of recorded readings (run, feed, data time). A backend
        # that stores it on the twin rewrites it on every tick; no driver reads it.
        "replay",
        # The sensors switched off per mode (CYB-5141), written on every switch.
        # No driver reads it; the backend leaves those sensors' values out.
        "sensors_off",
        # The sensors' dataset bindings and range overrides, edited in the Data
        # sources section. No driver reads them; the backend judges the ranges.
        "data_sources",
        "operating_ranges",
    }
)
_METADATA_RESTART_DEBOUNCE_SECONDS = 10.0
_METADATA_RESTART_STARTUP_GRACE_SECONDS = 90.0
_METADATA_RESTART_MIN_GAP_SECONDS = 120.0
_METADATA_RESTART_WINDOW_SECONDS = 1800.0
_METADATA_RESTART_MAX_IN_WINDOW = 3


@dataclass
class _DriverMetadataState:
    applied: str
    pending: Optional[str] = None
    changed_at: float = 0.0
    changed_wall: float = 0.0
    keys: frozenset[str] = frozenset()

    def apply(self, digest: str) -> None:
        self.applied, self.pending, self.keys = digest, None, frozenset()


_DRIVER_METADATA_STATE: dict[str, _DriverMetadataState] = {}
_UNREAD_METADATA = "unread"
_METADATA_RESTART_TIMES: dict[str, deque[float]] = {}
_METADATA_RESTART_SUPPRESSED: set[str] = set()


def _driver_config_digest(metadata: Any) -> str:
    config = {
        key: value
        for key, value in (metadata if isinstance(metadata, dict) else {}).items()
        if key not in _RUNTIME_METADATA_KEYS
        and not (key == "audio_device" and isinstance(value, dict))
    }
    if isinstance(config.get("sensors"), list):
        sensors = [
            sensor
            for sensor in config.pop("sensors")
            if not isinstance(sensor, dict) or sensor.get("parameters")
        ]
        if sensors:
            config["sensors"] = sensors
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()


def _read_twin_json(twin_uuid: str) -> Optional[dict[str, Any]]:
    try:
        with open(CONFIG_DIR / f"{twin_uuid}.json") as file_handle:
            data = json.load(file_handle)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _reset_driver_metadata_baseline(twin_uuid: str, metadata: Any) -> None:
    digest = _driver_config_digest(metadata)
    state = _DRIVER_METADATA_STATE.get(twin_uuid)
    if state is None:
        _DRIVER_METADATA_STATE[twin_uuid] = _DriverMetadataState(applied=digest)
    else:
        state.apply(digest)


def _rebaseline_driver_metadata(twin_uuid: str) -> None:
    state = _DRIVER_METADATA_STATE.get(twin_uuid)
    data = _read_twin_json(twin_uuid) if state else None
    if state is None or data is None:
        return
    digest = _driver_config_digest(data.get("metadata"))
    if state.pending is None:
        state.applied = digest
    elif state.pending != _UNREAD_METADATA:
        state.pending = digest


def _rebaseline_after_rollback(twin_uuid: str, previous_drivers: dict[str, Any]) -> None:
    """Treat the metadata with the earlier ``drivers`` block as what the twin now runs.

    The backend puts that block back when it learns the update failed; the reconciler must
    not then restart drivers that are already running it.
    """
    state = _DRIVER_METADATA_STATE.get(twin_uuid)
    data = _read_twin_json(twin_uuid) if state else None
    if state is None or data is None:
        return
    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    state.apply(_driver_config_digest({**metadata, "drivers": previous_drivers}))


def _metadata_restart_target(twin_uuid: str, data: dict[str, Any]) -> str:
    if twin_uuid in _CONTAINER_TWIN_MAP.values():
        return twin_uuid
    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    parent = data.get("attach_to_twin_uuid") or metadata.get("attach_to_twin_uuid")
    return str(parent) if parent else twin_uuid


def _send_metadata_restart_alert(
    twin_uuid: str, name: str, description: str, alert_type: str, state: _DriverMetadataState
) -> bool:
    try:
        _send_alert_for_twin(
            twin_uuid,
            name,
            description,
            alert_type,
            severity="warning",
            metadata={"keys": sorted(state.keys)},
        )
    except Exception:
        logger.warning("Could not raise %s for twin %s; retrying", alert_type, twin_uuid)
        return False
    return True


def reconcile_driver_metadata_restarts(
    changes: dict[str, frozenset[str]], *, watchdog: Optional[Any] = None
) -> None:
    """Restart a twin's sensor drivers once a configuration change in its metadata has settled.

    *changes* maps twins to the metadata keys this tick's pull changed. Other drivers get a
    ``driver_restart_needed`` alert instead of a restart. *watchdog* is the runtime loop's:
    a relaunch runs inside the loop, so its waits must ping it.
    """
    pending = {twin for twin, state in _DRIVER_METADATA_STATE.items() if state.pending}
    for twin_uuid in sorted(set(changes) | pending):
        state = _DRIVER_METADATA_STATE.get(twin_uuid)
        if state is None:
            continue
        data = _read_twin_json(twin_uuid)
        keys = changes.get(twin_uuid, frozenset())
        if data is None:
            if not (CONFIG_DIR / f"{twin_uuid}.json").exists():
                del _DRIVER_METADATA_STATE[twin_uuid]
                continue
            state.pending = state.pending or _UNREAD_METADATA
            state.keys |= keys - _RUNTIME_METADATA_KEYS
            continue
        digest = _driver_config_digest(data.get("metadata"))
        if digest == state.applied or "edge_fingerprint" in keys:
            state.apply(digest)
            continue
        if digest != state.pending:
            state.pending, state.changed_at, state.changed_wall = (
                digest,
                time.monotonic(),
                time.time(),
            )
        state.keys |= keys - _RUNTIME_METADATA_KEYS
        _settle_driver_metadata_change(twin_uuid, data, state, digest, watchdog)


def _container_metadata_change_state(
    inspect: dict[str, Any], changed_wall: float, now_wall: float
) -> str:
    from .docker_helpers import container_status_of, parse_docker_timestamp_ns

    if container_status_of(inspect) != "running":
        return "taken"
    state = inspect.get("State") if isinstance(inspect.get("State"), dict) else {}
    started_ns = parse_docker_timestamp_ns(str(state.get("StartedAt") or ""))
    if started_ns is None:
        return "stale"
    if started_ns / 1e9 > changed_wall:
        return "taken"
    if now_wall < started_ns / 1e9 + _METADATA_RESTART_STARTUP_GRACE_SECONDS:
        return "grace"
    return "stale"


def _scheduled_update_requests(twin_uuids: Iterable[str]) -> Optional[set[str]]:
    """Request ids of the downloaded updates the operator has chosen to apply.

    Read from the ``driver_pins`` the backend syncs into twin metadata: a deployment counts
    once it carries an activation choice ("now" or "at next restart"). A cancelled one is
    gone from the metadata and a merely downloaded one has no choice yet, so neither holds a
    settings change back. None when no twin has ``driver_pins`` at all (a backend that does
    not write them), which keeps every staged record counting.
    """
    scheduled: set[str] = set()
    known = False
    for twin_uuid in twin_uuids:
        data = _read_twin_json(twin_uuid)
        metadata = data.get("metadata") if isinstance(data, dict) else None
        pins = metadata.get("driver_pins") if isinstance(metadata, dict) else None
        if not isinstance(pins, dict):
            continue
        known = True
        for entry in pins.values():
            deployment = entry.get("deployment") if isinstance(entry, dict) else None
            if not isinstance(deployment, dict) or not deployment.get("request_id"):
                continue
            if deployment.get("activation") or deployment.get("phase") == "activating":
                scheduled.add(str(deployment["request_id"]))
    return scheduled if known else None


def _settle_driver_metadata_change(
    twin_uuid: str,
    data: dict[str, Any],
    state: _DriverMetadataState,
    digest: str,
    watchdog: Optional[Any] = None,
) -> None:
    now = time.monotonic()
    if now - state.changed_at < _METADATA_RESTART_DEBOUNCE_SECONDS:
        return
    with _CAMERA_DRIFT_RESTART_LOCK:
        drift_restart = _CAMERA_DRIFT_RESTART_IN_PROGRESS
    if drift_restart or _edge_core_restart_in_progress():
        return

    target = _metadata_restart_target(twin_uuid, data)
    if driver_activation_in_progress(target) or driver_activation_in_progress(twin_uuid):
        return
    containers = sorted(name for name, owner in _CONTAINER_TWIN_MAP.items() if owner == target)
    inspected = [_inspect_driver_container(name) for name in containers]
    inspects = [i for i in inspected if i]
    if len(inspects) < len(containers):
        return
    change_states = {
        _container_metadata_change_state(i, state.changed_wall, time.time()) for i in inspects
    }
    if "grace" in change_states:
        return
    if change_states <= {"taken"}:
        state.apply(digest)
        return

    keys = ", ".join(sorted(state.keys)) or "metadata"
    images = [_resolve_container_driver_image(i) or "" for i in inspects]
    # A downloaded update is applied when the operator chooses, so its metadata change must
    # not restart a driver on its own, however harmless that driver's restart would be.
    scheduled = _scheduled_update_requests({target, twin_uuid})
    update_waiting = driver_update_state.twin_has_staged_update(
        target, running=images, scheduled_requests=scheduled
    ) or driver_update_state.twin_has_staged_update(
        twin_uuid, running=images, scheduled_requests=scheduled
    )
    if (
        update_waiting
        or not all(map(_is_sensor_driver_image, images))
        or any(map(_restart_floor_seconds, inspects))
    ):
        logger.info(
            "Twin %s settings changed (%s); %s needs a manual restart",
            twin_uuid,
            keys,
            ", ".join(containers),
        )
        if _send_metadata_restart_alert(
            twin_uuid,
            "Driver update waiting" if update_waiting else "Driver restart needed",
            (
                "A driver update has been downloaded; it applies the next time the driver "
                "restarts."
                if update_waiting
                else "Settings changed; restart the driver to apply them."
            ),
            DRIVER_RESTART_NEEDED_ALERT,
            state,
        ):
            state.apply(digest)
        return

    times = _METADATA_RESTART_TIMES.setdefault(target, deque())
    while times and now - times[0] >= _METADATA_RESTART_WINDOW_SECONDS:
        times.popleft()
    if len(times) >= _METADATA_RESTART_MAX_IN_WINDOW:
        if target not in _METADATA_RESTART_SUPPRESSED:
            logger.warning(
                "Not restarting %s for twin %s settings (%s): %d restarts in the last %d min",
                ", ".join(containers),
                twin_uuid,
                keys,
                len(times),
                int(_METADATA_RESTART_WINDOW_SECONDS // 60),
            )
            if not _send_metadata_restart_alert(
                twin_uuid,
                "Driver restarts suppressed",
                "Settings changed too often to restart the driver each time; restart it to "
                "apply them.",
                DRIVER_METADATA_RESTART_SUPPRESSED_ALERT,
                state,
            ):
                return
            _METADATA_RESTART_SUPPRESSED.add(target)
        state.apply(digest)
        return
    if times and now - times[-1] < _METADATA_RESTART_MIN_GAP_SECONDS:
        return

    token = load_token()
    fingerprint = load_saved_fingerprint()
    environment_uuid = load_environment_uuid()
    if not (token and fingerprint and environment_uuid):
        return
    restarted_twins = {target, twin_uuid}
    if not begin_loop_launch(restarted_twins):
        return
    times.append(now)
    _METADATA_RESTART_SUPPRESSED.discard(target)
    logger.info(
        "Restarting %s to apply twin %s settings (%s)", ", ".join(containers), twin_uuid, keys
    )
    applied, pending_keys = state.applied, state.keys
    try:
        results = fetch_and_run_twin_drivers(
            token,
            environment_uuid,
            fingerprint,
            watchdog=watchdog,
            only_container_names=set(containers),
            pull_images=False,
        )
    except Exception:
        logger.exception("Restart of %s for twin %s settings failed", target, twin_uuid)
        results = []
    finally:
        end_loop_launch(restarted_twins)
    outcomes = [
        bool(result.get("success"))
        for result in results or []
        if driver_container_name(result.get("twin_uuid", ""), result.get("service_name"))
        in containers
    ]
    if outcomes and all(outcomes):
        if state.pending == digest:
            state.apply(digest)
        return
    logger.warning("Restart of %s for twin %s settings will be retried", target, twin_uuid)
    state.applied, state.pending, state.keys = applied, digest, pending_keys


def _fix_config_dir_ownership() -> None:
    """Re-chown CONFIG_DIR entries that were written as root back to the invoking user.

    Only runs on Linux when the process is root.  The target uid/gid is
    resolved via :func:`resolve_config_owner_uid_gid`, which handles both
    the ``sudo`` case (``SUDO_UID`` set) and the ``systemd`` case (no
    ``SUDO_UID``, but ``CONFIG_DIR.parent`` is owned by a non-root user).
    Non-root processes cannot chown files they don't own, so they skip
    the fix as well.
    """
    target = resolve_config_owner_uid_gid()
    if target is None:
        return
    target_uid, target_gid = target
    fixed = 0

    try:
        for dirpath, _dirnames, filenames in os.walk(CONFIG_DIR):
            for name in [dirpath] + [os.path.join(dirpath, f) for f in filenames]:
                try:
                    st = os.lstat(name)
                except OSError:
                    continue
                if st.st_uid != target_uid:
                    try:
                        os.lchown(name, target_uid, target_gid)
                        fixed += 1
                    except OSError as exc:
                        logger.debug("Cannot chown %s: %s", name, exc)
    except OSError as exc:
        logger.debug("Cannot walk %s for ownership fix: %s", CONFIG_DIR, exc)

    if fixed:
        logger.info(
            "Fixed ownership on %d file(s) in %s (uid=%d, gid=%d)",
            fixed,
            CONFIG_DIR,
            target_uid,
            target_gid,
        )


def _ensure_config_subdirs() -> None:
    """Eagerly create standard subdirectories under CONFIG_DIR.

    ``workers/`` and ``models/`` were historically created lazily — the
    first at worker-container launch, the second at the first model
    download.  On an edge node with no linked twins or a failed workflow
    sync, neither path runs and the directories simply never exist,
    leaving users and standalone SDK scripts confused about where to
    drop pre-staged weights.

    Creating them eagerly at startup (with ownership matching
    :func:`resolve_config_owner_uid_gid`) gives operators a predictable
    layout they can inspect from a regular shell.  ``CONFIG_DIR``
    itself is also chowned when newly created so the subdirectories do
    not live inside a root-only parent.
    """
    target = resolve_config_owner_uid_gid()

    def _chown_if_needed(path: Path) -> None:
        if target is None:
            return
        try:
            st = path.stat()
            if st.st_uid != target[0] or st.st_gid != target[1]:
                os.chown(path, target[0], target[1])
        except OSError as exc:
            logger.debug("Cannot chown %s: %s", path, exc)

    try:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.debug("Cannot create %s: %s", CONFIG_DIR, exc)
        return
    _chown_if_needed(CONFIG_DIR)

    for name in ("workers", "models"):
        subdir = CONFIG_DIR / name
        try:
            subdir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.debug("Cannot create %s: %s", subdir, exc)
            continue
        _chown_if_needed(subdir)


# Set when startup ran degraded (backend unreachable); the runtime loop then
# finishes the skipped cloud steps through ``retry_degraded_startup``.
_DEGRADED_STARTUP_PENDING = False
_DEGRADED_RETRY_INTERVAL_SECONDS = 60.0
_last_degraded_retry_at: Optional[float] = None


def _begin_degraded_startup() -> None:
    global _DEGRADED_STARTUP_PENDING, _last_degraded_retry_at
    _DEGRADED_STARTUP_PENDING = True
    _last_degraded_retry_at = time.monotonic()
    logger.warning(
        "Backend unreachable during startup; running degraded on the containers already "
        "on this edge and retrying the cloud steps every %ds",
        int(_DEGRADED_RETRY_INTERVAL_SECONDS),
    )


# Drivers edge-core stopped on its way down. ``docker stop`` keeps an
# ``unless-stopped`` container down across reboots, and an online boot relaunches
# drivers from the backend; an offline boot cannot, so it restarts these instead
# of leaving the robot without drivers until the uplink returns.
STOPPED_DRIVERS_FILE = CONFIG_DIR / "stopped_drivers.json"


def _remember_drivers_stopped_at_shutdown(drivers: dict[str, str]) -> None:
    try:
        if drivers:
            STOPPED_DRIVERS_FILE.write_text(json.dumps(drivers))
        elif not _DEGRADED_STARTUP_PENDING:
            # A degraded boot that could not list Docker adopted nothing; an
            # empty map then says nothing about the drivers, so keep the record.
            STOPPED_DRIVERS_FILE.unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not record the drivers stopped at shutdown", exc_info=True)


def _forget_drivers_stopped_at_shutdown() -> None:
    try:
        STOPPED_DRIVERS_FILE.unlink(missing_ok=True)
    except OSError:
        logger.debug("Could not remove %s", STOPPED_DRIVERS_FILE, exc_info=True)


def _resume_drivers_stopped_at_shutdown() -> list[str]:
    """Start the drivers the last shutdown stopped; returns the ones started.

    Each started container is adopted into ``_CONTAINER_TWIN_MAP`` so it is
    supervised like a driver launched this boot. The record is kept: a
    shutdown before the backend answers rewrites it from that map, and the
    deferred startup drops it once the backend has relaunched the drivers.
    """
    try:
        recorded = json.loads(STOPPED_DRIVERS_FILE.read_text())
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        logger.warning("Ignoring unreadable %s", STOPPED_DRIVERS_FILE, exc_info=True)
        return []
    if not isinstance(recorded, dict):
        return []
    existing = _list_driver_containers_or_none(include_stopped=True)
    if existing is None:
        return []
    running = set(_list_driver_containers(include_stopped=False))
    resumed: list[str] = []
    for name, twin_uuid in recorded.items():
        if not isinstance(name, str) or not isinstance(twin_uuid, str) or name not in existing:
            continue
        if name not in running:
            try:
                result = subprocess.run(
                    ["docker", "start", name], capture_output=True, text=True, timeout=30
                )
            except (subprocess.TimeoutExpired, OSError) as exc:
                logger.warning("Could not restart driver %s offline: %s", name, exc)
                continue
            if result.returncode != 0:
                logger.warning(
                    "Could not restart driver %s offline: %s", name, result.stderr.strip()
                )
                continue
            resumed.append(name)
        _CONTAINER_TWIN_MAP[name] = twin_uuid
    if resumed:
        logger.info(
            "Backend unreachable; restarted %d driver(s) stopped at the last shutdown: %s",
            len(resumed),
            ", ".join(resumed),
        )
    return resumed


def degraded_startup_pending() -> bool:
    return _DEGRADED_STARTUP_PENDING


@blocks.defer_during_driver_start()
def retry_degraded_startup(
    *, resource_monitor: Optional[Any] = None, watchdog: Optional[Any] = None
) -> bool:
    """Finish a degraded startup once the backend answers; ``True`` when it did.

    Repeats what :func:`run_startup_checks` skipped: token check, edge
    registration, the early edge heartbeat, the Zenoh router and the driver
    launch (on the images already on disk, since this runs inside the runtime
    loop and a long pull would outlast its watchdog). Like a normal boot, the
    launch recreates every driver, the ones the degraded boot restarted from
    ``stopped_drivers.json`` included: they run the settings recorded at the
    last shutdown, and the backend's may have changed since (a new service, new
    driver params). Worker sync and start are left to their periodic reconcilers.
    A token the backend now rejects, or a 403 at registration, is only logged:
    exiting would stop the drivers this degraded boot kept running. The retry
    goes on, and the next boot exits 78 if the role is still missing.
    """
    global _DEGRADED_STARTUP_PENDING, _last_degraded_retry_at
    if not _DEGRADED_STARTUP_PENDING or cloud_reconciliation_paused():
        return False
    now = time.monotonic()
    if (
        _last_degraded_retry_at is not None
        and now - _last_degraded_retry_at < _DEGRADED_RETRY_INTERVAL_SECONDS
    ):
        return False
    _last_degraded_retry_at = now

    token = load_token()
    if not token:
        return False
    token_state = check_token(token)
    if token_state == TOKEN_REJECTED:
        logger.error(
            "Backend rejected the edge token after a degraded start; run 'cyberwave login'. "
            "Drivers already running are left as they are."
        )
    if token_state != TOKEN_VALID:
        return False
    edge_state = register_edge_outcome(token)
    if edge_state == EDGE_REGISTRATION_FORBIDDEN:
        logger.error(
            'The backend refused to register this edge after a degraded start: "%s". '
            "Pairing needs the 'developer' role or higher in the workspace. "
            "Drivers already running are left as they are, and the registration is retried.",
            _edge_registration_refusal or "HTTP 403 Forbidden",
        )
        return False
    if edge_state != EDGE_REGISTERED:
        return False

    environment_uuid = load_environment_uuid()
    fingerprint = get_or_create_fingerprint()
    if environment_uuid and fingerprint:
        # Steps 6 and 6c of a normal boot: without them an edge whose drivers
        # all fail to start sends no heartbeat until edge-core restarts.
        try:
            linked_twin_uuids = _list_linked_twin_uuids_for_fingerprint(
                token, environment_uuid, fingerprint
            )
        except Exception as exc:
            if note_cloud_failure(exc):
                return False
            logger.warning("Deferred edge heartbeat bootstrap failed: %s", exc)
        else:
            _start_bootstrap_edge_health_publisher(
                token,
                linked_twin_uuids,
                edge_id=fingerprint,
                resource_monitor=resource_monitor,
                watchdog=watchdog,
            )
        zenoh_cfg = _get_zenoh_config()
        if zenoh_cfg.router_enabled:
            _ping_watchdog(watchdog)
            start_zenoh_router(zenoh_cfg, environment_uuid)
            _ping_watchdog(watchdog)
        logger.info(
            "Relaunching this edge's drivers with the backend's current settings "
            "(the ones restarted offline included)"
        )
        try:
            results = fetch_and_run_twin_drivers(
                token, environment_uuid, fingerprint, watchdog=watchdog, pull_images=False
            )
        except Exception as exc:
            if note_cloud_failure(exc):
                return False
            logger.exception("Deferred driver startup failed")
        else:
            logger.info(
                "Deferred driver startup launched %d/%d driver(s)",
                sum(1 for r in results if r.get("success")),
                len(results),
            )
            if any(r.get("success") for r in results):
                _stop_bootstrap_edge_health_publisher()
    _forget_drivers_stopped_at_shutdown()
    _DEGRADED_STARTUP_PENDING = False
    logger.info("Backend reachable again; completed the startup steps deferred while offline")
    return True


@blocks.defer_during_driver_start()
def run_startup_checks(
    *,
    resource_monitor: Optional[Any] = None,
    watchdog: Optional[Any] = None,
) -> bool:
    """Execute every boot-time check in sequence.

    Prints a Rich-formatted report to the console.
    Returns ``True`` when startup may proceed (fatal checks passed).
    Returns ``False`` only for missing credentials, a token the backend
    rejects, or an edge registration the backend refuses — conditions that
    make edge-core unusable. Non-fatal issues (MQTT, environment link,
    drivers, workers) are reported as warnings but do not block boot.

    A backend that cannot be reached (see :func:`_is_cloud_unreachable_error`)
    is not fatal: startup returns ``True`` in degraded mode right after the
    registration step, and the runtime loop finishes the skipped cloud work
    once the backend answers (:func:`retry_degraded_startup`). Exiting would
    not help an offline edge: systemd restarts it straight into the same
    failure, and nothing would supervise the drivers in between.

    ``resource_monitor`` and ``watchdog``, when provided, are folded into
    the bootstrap ``edge_health`` publisher so the very first heartbeat
    payload already carries host pressure data.  ``watchdog`` additionally
    rides the REST host-facts keepalive, which outlives that publisher.
    Both default to ``None`` so callers that just want the legacy startup
    behaviour (e.g. tests, one-shot CLI flows) are unaffected.

    A 403 at registration also returns ``False`` and requests exit code 78.
    """
    global _requested_exit_code
    _fix_config_dir_ownership()
    _ensure_config_subdirs()

    had_warnings = False

    console.print("\n[bold]Cyberwave Edge Core — Startup Checks[/bold]\n")

    # Log resolved configuration for troubleshooting
    base_url = get_runtime_env_var("CYBERWAVE_BASE_URL", DEFAULT_API_URL) or DEFAULT_API_URL
    runtime_environment = (
        get_runtime_env_var("CYBERWAVE_ENVIRONMENT", DEFAULT_ENVIRONMENT) or DEFAULT_ENVIRONMENT
    )
    console.print(f"  [dim]Config dir:  {CONFIG_DIR}[/dim]")
    console.print(f"  [dim]Base URL:    {base_url}[/dim]")
    console.print(f"  [dim]Environment: {runtime_environment}[/dim]")
    console.print()

    # 1 — credentials file
    _t0 = time.perf_counter()
    token = load_token()
    if not token:
        console.print(f"  [red]✗[/red] Credentials [dim]({time.perf_counter() - _t0:.3f}s)[/dim]")
        console.print(f"  [red]No credentials found at {CREDENTIALS_FILE}[/red]")
        console.print("  [dim]Run 'cyberwave login' on this device first.[/dim]")
        return False
    console.print(f"  [green]✓[/green] Credentials [dim]({time.perf_counter() - _t0:.3f}s)[/dim]")

    # 2 — token validity
    _t0 = time.perf_counter()
    token_state = check_token(token)
    degraded = token_state == CLOUD_UNREACHABLE
    if token_state == TOKEN_VALID:
        console.print(f"  [green]✓[/green] Token [dim]({time.perf_counter() - _t0:.3f}s)[/dim]")
    elif degraded:
        had_warnings = True
        console.print(
            f"  [yellow]⚠[/yellow] Token [dim](backend unreachable, "
            f"{time.perf_counter() - _t0:.3f}s)[/dim]"
        )
    else:
        console.print(f"  [red]✗[/red] Token [dim]({time.perf_counter() - _t0:.3f}s)[/dim]")
        console.print(f"  [red]Token validation failed against {base_url}[/red]")
        console.print("  [dim]Check 'journalctl -u cyberwave-edge-core' for details.[/dim]")
        console.print("  [dim]Run 'cyberwave login' to refresh your credentials.[/dim]")
        return False

    # 3 — MQTT broker. Skipped when degraded: its blocking connect retries
    # would add ~30 s to a boot that already knows the uplink is down.
    _t0 = time.perf_counter()
    mqtt_ok = False if degraded else check_mqtt_connection(token)
    if degraded:
        console.print("  [yellow]⚠[/yellow] MQTT broker [dim](skipped: backend unreachable)[/dim]")
    elif mqtt_ok:
        console.print(
            f"  [green]✓[/green] MQTT broker [dim]({time.perf_counter() - _t0:.3f}s)[/dim]"
        )
    else:
        had_warnings = True
        console.print(f"  [red]✗[/red] MQTT broker [dim]({time.perf_counter() - _t0:.3f}s)[/dim]")
        console.print("  [red]Could not connect to the MQTT broker.[/red]")
        console.print("  [dim]Check network connectivity and MQTT configuration.[/dim]")

    # 4: Edge registering
    _t0 = time.perf_counter()
    edge_state = CLOUD_UNREACHABLE if degraded else register_edge_outcome(token)
    if edge_state == EDGE_REGISTERED:
        console.print(
            f"  [green]✓[/green] Edge registration [dim]({time.perf_counter() - _t0:.3f}s)[/dim]"
        )
    elif edge_state == CLOUD_UNREACHABLE:
        degraded = had_warnings = True
        console.print(
            f"  [yellow]⚠[/yellow] Edge registration [dim](backend unreachable, "
            f"{time.perf_counter() - _t0:.3f}s)[/dim]"
        )
    elif edge_state == EDGE_REGISTRATION_FORBIDDEN:
        console.print(
            f"  [red]✗[/red] Edge registration [dim]({time.perf_counter() - _t0:.3f}s)[/dim]"
        )
        _report_edge_registration_forbidden()
        _requested_exit_code = EXIT_REGISTRATION_FORBIDDEN
        return False
    else:
        console.print(
            f"  [red]✗[/red] Edge registration [dim]({time.perf_counter() - _t0:.3f}s)[/dim]"
        )
        console.print("  [red]Could not register the edge.[/red]")
        return False

    # 4b — refresh static host facts on Edge.metadata. Non-fatal: the
    # dashboard's "what hardware is this" row simply lags by one boot
    # cycle if the call fails.
    _t0 = time.perf_counter()
    host_facts_ok = _upload_host_facts_on_startup(token, watchdog=watchdog)
    elapsed = time.perf_counter() - _t0
    if host_facts_ok:
        console.print(f"  [green]✓[/green] Host facts [dim]({elapsed:.3f}s)[/dim]")
    else:
        had_warnings = True
        console.print(f"  [yellow]⚠[/yellow] Host facts [dim]({elapsed:.3f}s)[/dim]")

    if degraded:
        _begin_degraded_startup()
        resumed = _resume_drivers_stopped_at_shutdown()
        console.print(
            "\n[yellow]Backend unreachable — running degraded.[/yellow] Driver containers "
            "already on this edge keep running"
            + (f" ({len(resumed)} restarted after the last shutdown)" if resumed else "")
            + " and stay supervised (logs, flap detection, cleanup); new or changed drivers, "
            "twin sync, workflows and remote commands wait until the backend answers, when "
            "the rest of startup completes on its own.\n"
        )
        return True

    # 5 — linked environment
    _t0 = time.perf_counter()
    environment_uuid = load_environment_uuid(retries=5, retry_delay_seconds=0.2)
    if environment_uuid:
        _elapsed = time.perf_counter() - _t0
        console.print(
            f"  [green]✓[/green] Environment [dim]({environment_uuid}, {_elapsed:.3f}s)[/dim]"
        )
    else:
        had_warnings = True
        console.print(
            f"  [yellow]⚠[/yellow] Environment [dim]({time.perf_counter() - _t0:.3f}s)[/dim]"
        )
        console.print(f"  [yellow]No linked environment found in {ENVIRONMENT_FILE}[/yellow]")
        console.print("  [dim]Expected format: {'uuid': 'unique-uuid-of-the-environment'}[/dim]")

    # 6 — fetch twins, match by fingerprint, write JSON file, run drivers
    if environment_uuid:
        fingerprint = get_or_create_fingerprint()
        if not fingerprint:
            had_warnings = True
            console.print("  [red]✗[/red] Edge fingerprint")
            console.print("  [red]Could not determine edge fingerprint.[/red]")
        else:
            _t0 = time.perf_counter()
            heartbeat_ok = False
            linked_twin_uuids: list[str] = []
            try:
                linked_twin_uuids = _list_linked_twin_uuids_for_fingerprint(
                    token, environment_uuid, fingerprint
                )
                heartbeat_ok = _start_bootstrap_edge_health_publisher(
                    token,
                    linked_twin_uuids,
                    edge_id=fingerprint,
                    resource_monitor=resource_monitor,
                    watchdog=watchdog,
                )
            except Exception as exc:
                logger.warning("Early edge heartbeat bootstrap failed: %s", exc)

            elapsed = time.perf_counter() - _t0
            if heartbeat_ok:
                console.print(
                    (
                        "  [green]✓[/green] Edge heartbeat "
                        f"[dim]({len(linked_twin_uuids)} twin(s), {elapsed:.3f}s)[/dim]"
                    )
                )
            else:
                had_warnings = True
                console.print(f"  [yellow]⚠[/yellow] Edge heartbeat [dim]({elapsed:.3f}s)[/dim]")
                console.print(
                    "  [dim]Could not start early edge heartbeat; continuing startup.[/dim]"
                )

            # 6b — Zenoh infrastructure diagnostics
            zenoh_cfg = _get_zenoh_config()
            zenoh_diag = log_zenoh_diagnostics(zenoh_cfg)
            zenoh_icon = "[green]✓[/green]" if zenoh_cfg.is_zenoh else "[yellow]⚠[/yellow]"
            console.print(f"  {zenoh_icon} Zenoh [dim]({zenoh_diag.mode})[/dim]")
            for w in zenoh_diag.warnings:
                had_warnings = True
                console.print(f"  [yellow]  ↳ {w}[/yellow]")

            # 6c — optional Zenoh router container (must start before drivers)
            if zenoh_cfg.router_enabled:
                _t0 = time.perf_counter()
                router_ok = start_zenoh_router(zenoh_cfg, environment_uuid)
                elapsed = time.perf_counter() - _t0
                if router_ok:
                    container_name = zenoh_cfg.router_container_name(environment_uuid)
                    console.print(
                        f"  [green]✓[/green] Zenoh router "
                        f"[dim]({container_name}, {elapsed:.3f}s)[/dim]"
                    )
                else:
                    had_warnings = True
                    console.print(
                        f"  [yellow]⚠[/yellow] Zenoh router "
                        f"[dim](failed to start, {elapsed:.3f}s)[/dim]"
                    )
                    console.print(
                        "  [dim]Driver containers will still start; "
                        "peer-to-peer discovery will be used as fallback.[/dim]"
                    )

            _t0 = time.perf_counter()
            try:
                results = fetch_and_run_twin_drivers(
                    token, environment_uuid, fingerprint, watchdog=watchdog
                )
                # The backend now decides which drivers run.
                _forget_drivers_stopped_at_shutdown()
            except Exception as exc:
                had_warnings = True
                logger.exception("Twin driver startup failed")
                console.print(
                    f"  [yellow]⚠[/yellow] Twin drivers "
                    f"[dim]({time.perf_counter() - _t0:.3f}s)[/dim]"
                )
                console.print(
                    f"  [yellow]Driver startup failed: {exc}[/yellow]"
                )
                results = []
            if shutdown_event.is_set():
                return False
            _elapsed = time.perf_counter() - _t0
            if not results:
                had_warnings = True
                console.print(
                    f"  [yellow]⚠[/yellow] Twin drivers [dim]({_elapsed:.3f}s)[/dim]"
                )
                console.print("  [dim]No twins with driver images matched this edge.[/dim]")
            else:
                started = sum(1 for r in results if r["success"])
                if started < len(results):
                    had_warnings = True
                console.print(
                    f"  [green]✓[/green] Twin drivers "
                    f"[dim]({started}/{len(results)}, {_elapsed:.3f}s)[/dim]"
                )
                for r in results:
                    status = "[green]✓[/green]" if r["success"] else "[red]✗[/red]"
                    console.print(f"    {r['twin_name']} → {r['driver_image']} {status}")

                if started > 0:
                    _stop_bootstrap_edge_health_publisher()

            # 7 — workflow worker sync (pull generated wf_*.py files from backend)
            #
            # Scope here is the operator-selected twin list from
            # ``environment.json``, not the fingerprint-discovered set used
            # for drivers/health.  The two can legitimately diverge (e.g.
            # stale ``metadata.edge_fingerprint`` from a previous install),
            # and we want the edge to pull workers strictly for the twins
            # the user picked in ``cyberwave edge install``.
            sync_twin_uuids = _resolve_worker_sync_twin_uuids(
                token, environment_uuid, fingerprint
            )
            if sync_twin_uuids:
                _t0 = time.perf_counter()
                base_url = get_runtime_env_var("CYBERWAVE_BASE_URL", DEFAULT_API_URL) or DEFAULT_API_URL
                sync_summary = _sync_workers_for_twins(
                    token=token,
                    twin_uuids=sync_twin_uuids,
                    base_url=base_url,
                )
                total_written = sum(r["written"] for r in sync_summary.values())
                total_removed = sum(r["removed"] for r in sync_summary.values())
                total_errors = sum(r["errors"] for r in sync_summary.values())
                elapsed = time.perf_counter() - _t0
                if total_errors:
                    had_warnings = True
                    console.print(
                        f"  [yellow]⚠[/yellow] Worker sync "
                        f"[dim](written={total_written}, removed={total_removed}, errors={total_errors}, {elapsed:.3f}s)[/dim]"
                    )
                else:
                    console.print(
                        f"  [green]✓[/green] Worker sync "
                        f"[dim](written={total_written}, removed={total_removed}, {elapsed:.3f}s)[/dim]"
                    )

                # 8 — start the worker container only if active workflows exist.
                #
                # We base this on the actual on-disk state of ``workers/``
                # rather than the sync counts, so that pre-existing files
                # from a previous boot still trigger a worker start when
                # this boot's sync errored. ``WorkerManager.start()`` is
                # itself a no-op when ``workers/*.py`` is empty (and
                # therefore skips the ``cyberwaveos/edge-ml-worker`` image
                # pull — CYB-1766), so we only need the gate here for the
                # operator-friendly log.
                workers_dir = CONFIG_DIR / "workers"
                has_active_workers = workers_dir.is_dir() and any(
                    workers_dir.glob("*.py")
                )
                if has_active_workers:
                    _start_worker_after_drivers(
                        token=token,
                        environment_uuid=environment_uuid,
                        twin_uuids=sync_twin_uuids,
                        watchdog=watchdog,
                    )
                elif total_errors:
                    had_warnings = True
                    logger.warning(
                        "Could not determine active workflows due to %d sync "
                        "error(s); worker container not started. Will retry on "
                        "the next reconcile cycle.",
                        total_errors,
                    )
                    console.print(
                        "  [yellow]⚠[/yellow] Sync errors prevented worker "
                        "startup; will retry."
                    )
                else:
                    from .worker_manager import (
                        resolve_worker_image as _resolve_worker_image,  # noqa: PLC0415
                    )

                    logger.info(
                        "No active workflows for any of the %d connected twin(s); "
                        "skipping worker container start (no '%s' image pull).",
                        len(sync_twin_uuids),
                        _resolve_worker_image(),
                    )
                    console.print(
                        "  [dim]No active workflows for connected twins; "
                        "worker container not started.[/dim]"
                    )

    if had_warnings:
        console.print(
            "\n[yellow]Startup checks completed with warnings.[/yellow]\n"
        )
    else:
        console.print("\n[green]All startup checks passed.[/green]\n")
    return True


# Persistent two-strikes state for worker cleanup. Owned by the
# ``EdgeSyncClient`` instances that ``_sync_workers_for_twins``
# constructs, but stored at module scope so the strike count survives
# across the periodic-sync cycle (each cycle creates a fresh client).
# A worker file disappearing from one sync response is recorded here;
# only on a second consecutive miss is the file actually removed.
# Cleared on edge-core process restart, which gives every existing
# ``wf_*.py`` one strike of grace after a cold start.
_WORKER_SYNC_PREVIOUSLY_MISSING: set[str] = set()


def _sync_workers_for_twins(
    *,
    token: str,
    twin_uuids: list[str],
    base_url: str,
) -> dict[str, dict[str, int]]:
    """Pull generated wf_*.py files from the backend for each linked twin.

    Uses ``sync_all`` so that stale-file cleanup happens only after every
    twin's payload has been fetched — preventing twin A's sync from
    deleting twin B's workers.

    Returns a dict mapping twin_uuid → {written, removed, unchanged, errors}.
    """
    from cyberwave_edge_core.edge_sync_client import EdgeSyncClient

    workers_dir = CONFIG_DIR / "workers"
    client = EdgeSyncClient(
        workers_dir=workers_dir,
        base_url=base_url,
        token=token,
        previously_missing=_WORKER_SYNC_PREVIOUSLY_MISSING,
    )

    summary: dict[str, dict[str, int]] = {}
    try:
        results = client.sync_all(twin_uuids)
        for result in results:
            summary[result.twin_uuid] = {
                "written": len(result.written),
                "removed": len(result.removed),
                "unchanged": len(result.unchanged),
                "errors": len(result.errors),
            }
            # Alert per twin whose worker couldn't be downloaded/written;
            # skip the synthetic ``__cleanup__`` sweep result.
            if result.errors and not result.twin_uuid.startswith("__"):
                _send_worker_sync_failure_alert(result.twin_uuid, result.errors)
    except Exception:
        logger.exception("Worker sync_all failed for twins %s", twin_uuids)
        for twin_uuid in twin_uuids:
            summary[twin_uuid] = {
                "written": 0,
                "removed": 0,
                "unchanged": 0,
                "errors": 1,
            }
            _send_worker_sync_failure_alert(
                twin_uuid, ["worker sync failed before any workflow was fetched"]
            )
    return summary


def _send_worker_sync_failure_alert(twin_uuid: str, errors: list[str]) -> None:
    """Best-effort twin alert when workflow workers fail to sync. Stable
    title/description (specifics go to the log) so the backend dedupes a
    persistent outage into a single row.
    """
    logger.warning(
        "Worker sync for twin %s had %d error(s): %s",
        twin_uuid,
        len(errors),
        "; ".join(errors),
    )
    try:
        _send_alert_for_twin(
            twin_uuid,
            "Workflow download failed",
            (
                "The edge could not download one or more workflow workers "
                "from the cloud. Affected workflows will not run on this "
                "twin until the next successful sync."
            ),
            "workflow_sync_failure",
            severity="error",
        )
    except Exception:
        logger.warning(
            "Failed to send workflow-sync-failure alert for twin %s",
            twin_uuid,
            exc_info=True,
        )


def reconcile_worker_sync() -> dict[str, int]:
    """Periodic reconciliation: pull updated wf_*.py files for all linked twins.

    Called from the runtime loop alongside other reconcile functions.
    Returns a summary dict: {written, removed, unchanged, errors}.
    """
    token = load_token()
    if not token:
        return {"written": 0, "removed": 0, "unchanged": 0, "errors": 0}

    environment_uuid = load_environment_uuid()
    if not environment_uuid:
        return {"written": 0, "removed": 0, "unchanged": 0, "errors": 0}

    fingerprint = get_or_create_fingerprint()
    if not fingerprint:
        return {"written": 0, "removed": 0, "unchanged": 0, "errors": 0}

    try:
        twin_uuids = _resolve_worker_sync_twin_uuids(
            token, environment_uuid, fingerprint
        )
    except Exception:
        logger.exception("Could not list linked twins for worker sync reconcile")
        return {"written": 0, "removed": 0, "unchanged": 0, "errors": 1}

    base_url = get_runtime_env_var("CYBERWAVE_BASE_URL", DEFAULT_API_URL) or DEFAULT_API_URL
    if not twin_uuids:
        if not load_selected_twin_uuids():
            return {"written": 0, "removed": 0, "unchanged": 0, "errors": 0}
        # Every selected twin is deleted, so no sync claims the workers left
        # behind: sweep them with nothing expected (two strikes still apply).
        from cyberwave_edge_core.edge_sync_client import EdgeSyncClient

        removed = EdgeSyncClient(
            workers_dir=CONFIG_DIR / "workers",
            base_url=base_url,
            token=token,
            previously_missing=_WORKER_SYNC_PREVIOUSLY_MISSING,
        ).cleanup_stale(set())
        return {"written": 0, "removed": len(removed), "unchanged": 0, "errors": 0}

    per_twin = _sync_workers_for_twins(
        token=token,
        twin_uuids=twin_uuids,
        base_url=base_url,
    )

    totals: dict[str, int] = {"written": 0, "removed": 0, "unchanged": 0, "errors": 0}
    for stats in per_twin.values():
        for key in totals:
            totals[key] += stats.get(key, 0)
    return totals


def reconcile_worker_lifecycle(sync_summary: dict[str, int]) -> None:
    """Start the worker if active workflows produced files; stop it otherwise.

    Called from the runtime loop right after :func:`reconcile_worker_sync`
    so that mid-run activations/deactivations are picked up promptly:

    * Files appeared (workflow activated) → ``WorkerManager.start()`` brings
      the container up and pulls ``cyberwaveos/edge-ml-worker`` on first
      activation.
    * Files disappeared (workflow deactivated) → ``WorkerManager.stop()``
      gracefully stops the container (it is left in ``exited`` state for
      diagnostics; the next start re-creates it cleanly).

    Both ``start`` and ``stop`` are idempotent in their respective steady
    states (already running / already stopped), so the periodic call is
    cheap. We bail out early when sync reported any errors to avoid
    churning the worker on transient API failures (CYB-1766).

    Reuses the watcher's monitored ``WorkerManager`` when the watcher has
    booted (the steady-state case). ``.stop()`` then routes through
    ``record_stop()`` on the shared health monitor so the next watcher
    tick doesn't false-positive on the deliberate ``running → exited``
    transition. Falls back to a fresh, monitor-less manager on cold-boot
    MQTT-driven calls; the ``expected_running_probe`` covers that leg.
    """
    if sync_summary.get("errors"):
        return

    token = load_token()
    if not token:
        return

    environment_uuid = load_environment_uuid()
    if not environment_uuid:
        return

    fingerprint = get_or_create_fingerprint()
    if not fingerprint:
        return

    try:
        twin_uuids = _resolve_worker_sync_twin_uuids(
            token, environment_uuid, fingerprint
        )
    except Exception:
        logger.exception("Could not resolve twins for worker lifecycle reconcile")
        return

    workers_dir = CONFIG_DIR / "workers"
    has_files = workers_dir.is_dir() and any(workers_dir.glob("*.py"))

    worker_manager = _get_monitored_worker_manager()
    if worker_manager is None:
        from .worker_manager import WorkerManager, resolve_worker_image  # noqa: PLC0415

        worker_manager = WorkerManager(
            config_dir=CONFIG_DIR,
            environment_uuid=environment_uuid,
            token=token,
            twin_uuids=twin_uuids,
            image=resolve_worker_image(),
            resource_limits=load_worker_resource_limits(),
        )

    if has_files:
        worker_manager.start()
    else:
        worker_manager.stop(reason="workers-dir-empty")


# Interval at which worker sync reconciliation runs (every N runtime loops).
# At 15 s per loop this defaults to ~5 minutes.
_WORKER_SYNC_INTERVAL_LOOPS = int(
    os.getenv("CYBERWAVE_WORKER_SYNC_INTERVAL_LOOPS", "20")
)
_worker_sync_loop_counter = 0

# Edge JSON sync: refresh edge record from backend every ~5 minutes (same cadence).
_EDGE_JSON_SYNC_INTERVAL_LOOPS = int(
    os.getenv("CYBERWAVE_EDGE_JSON_SYNC_INTERVAL_LOOPS", "20")
)
_edge_json_sync_loop_counter = 0

_last_container_prune_time: float = time.monotonic()
_last_image_prune_time: float = time.monotonic()
_last_volume_prune_time: float = time.monotonic()
_docker_cleanup_disabled: bool | None = None
_root_is_sd_card: bool | None = None
# Edge-triggered so the over-threshold warning logs once per crossing.
_sd_card_pressure_logged: bool = False


def reconcile_edge_json_file_sync() -> bool:
    """Fetch the current edge record from the backend and refresh ``edge.json``.

    Uses the UUID already stored in ``edge.json`` for a direct lookup when
    available; falls back to scanning all edges by fingerprint on first run.

    Only writes the file when ``metadata.cameras`` has changed, to avoid
    spurious mtime updates that would trigger unnecessary drift checks.

    Returns True when the file was written.
    """
    token = load_token()
    if not token:
        return False
    fingerprint = get_or_create_fingerprint()
    if not fingerprint:
        return False
    base_url = get_runtime_env_var("CYBERWAVE_BASE_URL", DEFAULT_API_URL) or DEFAULT_API_URL
    try:
        client = Cyberwave(base_url=base_url, api_key=token)
        existing = _read_edge_json() or {}
        edge_uuid = existing.get("uuid", "")
        edge = None
        if edge_uuid:
            try:
                edge = client.edges.get(edge_uuid)
            except Exception:
                edge = None
        if edge is None:
            for e in client.edges.list():
                if getattr(e, "fingerprint", None) == fingerprint:
                    edge = e
                    break
        if edge is None:
            return False
        edge_dict = json.loads(edge.to_json()) if hasattr(edge, "to_json") else dict(edge)
        new_cameras = (edge_dict.get("metadata") or {}).get("cameras")
        old_cameras = (existing.get("metadata") or {}).get("cameras")
        if new_cameras == old_cameras:
            return False
        return write_or_update_edge_json_file(edge_dict)
    except Exception as exc:
        logger.debug("Edge JSON sync failed: %s", exc)
    return False


def _docker_disk_usage_percent() -> float | None:
    """Percent used of the filesystem holding Docker's data root, or None."""
    from .resource_monitor import read_disk_percent

    return read_disk_percent()


def _is_periodic_docker_cleanup_disabled() -> bool:
    """Return True when periodic Docker cleanup should be skipped this tick.

    ``CYBERWAVE_SKIP_PERIODIC_DOCKER_CLEANUP=1`` disables cleanup outright. A
    Docker data root on an SD card only *defers* it, to limit flash wear;
    pruning resumes once that filesystem crosses
    ``CYBERWAVE_SD_CARD_CLEANUP_USAGE_PERCENT`` (default 80%).

    That deferral used to be unconditional: a Pi both trips the SD-card check
    and has the least headroom, so images and stopped containers accumulated
    forever on the devices least able to absorb them. The wear argument also
    inverts near a full disk — pruning is mostly unlinks, while a filesystem at
    95% drives far worse write amplification.

    Both checks target the data root, not ``/``: they coincide on a stock Pi but
    diverge when ``/var/lib/docker`` lives on a separate disk.
    """
    global _docker_cleanup_disabled, _root_is_sd_card, _sd_card_pressure_logged

    if _docker_cleanup_disabled is None:
        env_val = os.getenv("CYBERWAVE_SKIP_PERIODIC_DOCKER_CLEANUP", "").strip()
        _docker_cleanup_disabled = env_val in {"1", "true", "yes"}
        if _docker_cleanup_disabled:
            logger.info(
                "Periodic Docker cleanup disabled via CYBERWAVE_SKIP_PERIODIC_DOCKER_CLEANUP"
            )

    if _docker_cleanup_disabled:
        return True

    if _root_is_sd_card is None:
        from .docker_helpers import docker_data_root, is_sd_card_path

        # Cached: reads /proc/mounts, and neither value moves at runtime.
        _root_is_sd_card = is_sd_card_path(docker_data_root())

    if not _root_is_sd_card:
        return False

    usage_percent = _docker_disk_usage_percent()
    if usage_percent is None:
        # Can't measure pressure; keep the historical wear-sparing behaviour.
        return True
    if usage_percent < SD_CARD_CLEANUP_USAGE_PERCENT:
        # Recovered below the threshold — re-arm the log for the next crossing.
        _sd_card_pressure_logged = False
        return True

    # Once per crossing, not per tick — this runs every ~15 s.
    if not _sd_card_pressure_logged:
        _sd_card_pressure_logged = True
        logger.warning(
            "Root filesystem on SD card is %.1f%% full (>= %.1f%%); running Docker "
            "cleanup despite the flash-wear deferral",
            usage_percent,
            SD_CARD_CLEANUP_USAGE_PERCENT,
        )
    return False


def _run_periodic_docker_cleanup() -> None:
    """Prune stopped containers, unused images and dangling volumes on a schedule.

    Containers every ``CONTAINER_PRUNE_INTERVAL_SECONDS`` (default 30 min);
    images and anonymous volumes every ``IMAGE_PRUNE_INTERVAL_SECONDS`` /
    ``VOLUME_PRUNE_INTERVAL_SECONDS`` (default 3 h each). All are no-ops when
    Docker is unavailable, when cleanup is disabled outright, or on an SD-card
    root below the usage threshold — see
    :func:`_is_periodic_docker_cleanup_disabled`.
    """
    if _is_periodic_docker_cleanup_disabled():
        return

    global _last_container_prune_time, _last_image_prune_time, _last_volume_prune_time

    from .docker_helpers import (
        MIN_RESTART_INTERVAL_LABEL,
        docker_prune_dangling_volumes,
        docker_prune_navigation_bundle_volumes,
        docker_prune_stopped_cyberwave_containers,
        docker_prune_unused_images,
    )

    now = time.monotonic()

    if now - _last_container_prune_time >= CONTAINER_PRUNE_INTERVAL_SECONDS:
        try:
            # A flap-stopped driver is relaunched later from the image on disk;
            # pruning its container would leave that image to image GC.
            docker_prune_stopped_cyberwave_containers(
                keep_label=MIN_RESTART_INTERVAL_LABEL, keep_names=set(_FLAP_STOPPED)
            )
        except Exception:
            logger.exception("Unexpected error during stopped-container prune")
        _last_container_prune_time = now

    if now - _last_image_prune_time >= IMAGE_PRUNE_INTERVAL_SECONDS:
        try:
            docker_prune_unused_images(keep=_flap_stopped_images())
        except Exception:
            logger.exception("Unexpected error during unused-image prune")
        _last_image_prune_time = now

    if now - _last_volume_prune_time >= VOLUME_PRUNE_INTERVAL_SECONDS:
        try:
            from .driver_selection import navigation_bundle_cache_volumes

            docker_prune_dangling_volumes()
            docker_prune_navigation_bundle_volumes(
                protected_volumes=navigation_bundle_cache_volumes()
            )
        except Exception:
            logger.exception("Unexpected error during volume prune")
        _last_volume_prune_time = now


_SATURATION_SNAPSHOTS_TO_FLIP = 2
_SATURATION_LOG_INTERVAL_SECONDS = 60.0
_SATURATION_LABELS = {"cpu": "CPU", "memory": "memory", "disk": "disk"}


@dataclass
class _Saturation:
    onset: float
    logged_at: float
    top: str
    twins: set[str]
    # Fixed at the crossing so retried alerts stay identical for the backend's dedupe.
    name: str
    description: str
    metadata: dict[str, Any]
    undelivered: set[str]


_SATURATED: dict[str, _Saturation] = {}
_SATURATION_STREAKS: dict[str, tuple[int, float]] = {}
_SATURATION_UNRESOLVED: dict[str, set[str]] = {}
_SATURATION_LEFT_OPEN: set[str] = set()
_LAST_SATURATION_SNAPSHOT: Optional[Any] = None


def adopt_saturation_alerts_left_open() -> None:
    """Treat every resource as alerted by an earlier Edge Core process, which this one cannot see.

    Its alerts are resolved on the resource's first reading below the clear level; a resource that
    saturates first raises again, which the backend folds into the alert still active.
    """
    _SATURATION_LEFT_OPEN.update(_SATURATION_LABELS)


def _top_containers(resource: str) -> str:
    column = {"cpu": 1, "memory": 2}.get(resource)
    if column is None or not shutil.which("docker"):
        return ""
    try:
        result = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{.Name}}\t{{.CPUPerc}}\t{{.MemPerc}}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (subprocess.SubprocessError, OSError):
        return ""
    usage: list[tuple[float, str]] = []
    for line in result.stdout.splitlines():
        fields = line.split("\t")
        try:
            usage.append((float(fields[column].strip().rstrip("%")), fields[0]))
        except (IndexError, ValueError):
            continue
    usage.sort(reverse=True)
    return ", ".join(f"{name} {percent:.0f}%" for percent, name in usage[:3])


def _log_saturation(resource: str, percent: float, threshold: float, now: float) -> None:
    saturation = _SATURATED[resource]
    saturation.logged_at = now
    logger.warning(
        "Edge %s saturated: %.0f%% (threshold %.0f%%) for %.0f s%s",
        _SATURATION_LABELS[resource],
        percent,
        threshold,
        now - saturation.onset,
        f"; top: {saturation.top}" if saturation.top else "",
    )


def _raise_saturation(
    resource: str, percent: float, threshold: float, onset: float, now: float
) -> None:
    label = _SATURATION_LABELS[resource]
    top = _top_containers(resource)
    twins = set(_CONTAINER_TWIN_MAP.values())
    description = (
        f"{label[:1].upper()}{label[1:]} usage on edge {socket.gethostname()} is "
        f"{percent:.0f}% (threshold {threshold:.0f}%)."
    )
    if top:
        description += f" Top containers: {top}."
    _SATURATED[resource] = _Saturation(
        onset=onset,
        logged_at=now,
        top=top,
        twins=twins,
        name=f"Edge {label} saturated",
        description=description,
        metadata={"resource": resource, "percent": round(percent, 1), "threshold": threshold},
        undelivered=set(twins),
    )
    _log_saturation(resource, percent, threshold, now)
    _deliver_saturation_alerts(resource)


def _deliver_saturation_alerts(resource: str) -> None:
    saturation = _SATURATED[resource]
    for twin_uuid in sorted(saturation.undelivered):
        # Kept for a later reading while the backend is unreachable.
        if cloud_reconciliation_paused():
            return
        try:
            _send_alert_for_twin(
                twin_uuid,
                saturation.name,
                saturation.description,
                f"edge_{resource}_saturation",
                severity="warning",
                metadata=saturation.metadata,
            )
        except Exception as exc:
            note_twin_call_failure(exc)
            logger.warning(
                "Could not raise edge_%s_saturation for twin %s; retrying", resource, twin_uuid
            )
            continue
        saturation.undelivered.discard(twin_uuid)


def _resolve_saturation_alerts(resource: str) -> None:
    twins = _SATURATION_UNRESOLVED.get(resource, set())
    alerted = _SATURATED[resource].twins if resource in _SATURATED else set()
    for twin_uuid in sorted(twins - alerted):
        # Kept for a later reading while the backend is unreachable.
        if cloud_reconciliation_paused():
            return
        try:
            resolve_active_alerts_for_twin(twin_uuid, f"edge_{resource}_saturation", strict=True)
        except Exception as exc:
            note_twin_call_failure(exc)
            logger.warning(
                "Could not resolve edge_%s_saturation for twin %s; retrying", resource, twin_uuid
            )
            continue
        twins.discard(twin_uuid)
    if not twins:
        _SATURATION_UNRESOLVED.pop(resource, None)


def reconcile_resource_saturation(resource_monitor: Any) -> None:
    """Alert every managed twin while host CPU, memory or disk usage stays saturated.

    Two new snapshots in a row at the threshold raise; two below the clear level resolve.
    """
    global _LAST_SATURATION_SNAPSHOT
    snapshot = getattr(resource_monitor, "last_snapshot", None)
    if snapshot is None or snapshot is _LAST_SATURATION_SNAPSHOT:
        return
    _LAST_SATURATION_SNAPSHOT = snapshot
    threshold = resource_monitor.saturation_percent
    clear = resource_monitor.saturation_clear_percent
    now = snapshot.timestamp
    readings = {
        "cpu": snapshot.cpu_percent,
        "memory": snapshot.memory.used_percent if snapshot.memory else None,
        "disk": snapshot.disk_percent,
    }
    for resource, percent in readings.items():
        if resource in _SATURATION_LEFT_OPEN and percent is not None and percent < clear:
            _SATURATION_LEFT_OPEN.discard(resource)
            _SATURATION_UNRESOLVED.setdefault(resource, set()).update(_CONTAINER_TWIN_MAP.values())
        _resolve_saturation_alerts(resource)
        saturated = resource in _SATURATED
        if percent is None or (percent >= clear if saturated else percent < threshold):
            _SATURATION_STREAKS.pop(resource, None)
            if saturated:
                _deliver_saturation_alerts(resource)
            if saturated and percent is not None:
                if now - _SATURATED[resource].logged_at >= _SATURATION_LOG_INTERVAL_SECONDS:
                    _log_saturation(resource, percent, threshold, now)
            continue
        count, since = _SATURATION_STREAKS.get(resource, (0, now))
        if count + 1 < _SATURATION_SNAPSHOTS_TO_FLIP:
            _SATURATION_STREAKS[resource] = (count + 1, since)
            if saturated:
                _deliver_saturation_alerts(resource)
            continue
        _SATURATION_STREAKS.pop(resource, None)
        if saturated:
            label = _SATURATION_LABELS[resource]
            logger.info("Edge %s no longer saturated: %.0f%%", label, percent)
            _SATURATION_UNRESOLVED.setdefault(resource, set()).update(
                _SATURATED.pop(resource).twins
            )
            _resolve_saturation_alerts(resource)
        else:
            _SATURATION_LEFT_OPEN.discard(resource)
            _raise_saturation(resource, percent, threshold, since, now)


def _ping_watchdog(watchdog: Optional[Any]) -> None:
    """Feed *watchdog* between runtime-loop steps.

    A tick adds up many bounded network calls and Docker commands, so pinging
    only once per tick made ``WatchdogSec`` a bound on their sum. Pinging
    between steps bounds each step instead. It stays on the loop thread on
    purpose: a step that hangs stops the pings, and the watchdog fires.
    """
    if watchdog is None:
        return
    try:
        watchdog.ping()
    except Exception:
        logger.debug("Watchdog ping failed", exc_info=True)


def run_runtime_loop(
    *,
    watchdog: Optional[Any] = None,
    resource_monitor: Optional[Any] = None,
) -> None:
    """Keep edge-core alive and continuously reconcile driver log forwarding.

    Parameters
    ----------
    watchdog:
        Optional :class:`~cyberwave_edge_core.watchdog.ProcessWatchdog`
        to ping each reconcile cycle so systemd and/or the hardware
        watchdog know the process is alive.
    resource_monitor:
        Optional :class:`~cyberwave_edge_core.resource_monitor.SystemResourceMonitor`
        to check host resources each cycle, log warnings when they are
        critically low and alert managed twins when they saturate.
    """
    global _worker_sync_loop_counter, _edge_json_sync_loop_counter

    logger.info(
        "Entering edge-core runtime loop (interval=%.1fs)",
        LOG_FOLLOWER_RECONCILE_INTERVAL_SECONDS,
    )

    worker_watcher: Optional[Any] = None

    # -- Edge local portal (opt-in, CYBERWAVE_EDGE_LOCAL_PORTAL=on) ----------
    # Read-only LAN index of the pages drivers declare under `local_http`.
    # A no-op unless enabled; serves from its own daemon threads and never
    # raises, so it cannot stall or break this loop.
    from . import local_portal

    local_portal.start_from_env(config_dir=CONFIG_DIR)

    if resource_monitor is not None:
        adopt_saturation_alerts_left_open()

    while not shutdown_event.is_set():
        # Every step below is guarded: one that raises must not end the loop,
        # since nothing would then supervise the drivers or feed the watchdog.
        # The watchdog is fed between steps on this thread, so a slow tick is
        # not mistaken for a hang while a step that really hangs still is.
        try:
            attached = reconcile_driver_log_streams()
            logger.debug(
                "Driver log follower reconcile complete (active_streams=%d, tracked=%d)",
                attached,
                len(_CONTAINER_LOG_THREADS),
            )
        except Exception:
            logger.exception("Unexpected error in driver log stream reconciliation")

        restart_summary = {"inspected": 0, "flapping": 0, "stopped": 0, "alerts_sent": 0}
        try:
            restart_summary = reconcile_driver_restart_failures()
            logger.debug(
                (
                    "Driver restart reconcile complete "
                    "(inspected=%d, flapping=%d, stopped=%d, alerts_sent=%d)"
                ),
                restart_summary["inspected"],
                restart_summary["flapping"],
                restart_summary["stopped"],
                restart_summary["alerts_sent"],
            )
        except Exception:
            logger.exception("Unexpected error in driver restart reconciliation")
        _ping_watchdog(watchdog)

        try:
            driver_health = reconcile_driver_health_for_worker()
            unhealthy_drivers = [
                f"{n}={s}" for n, s in driver_health.items() if s != "running"
            ]
            if unhealthy_drivers:
                logger.debug(
                    "Driver health: %d not running (%s)",
                    len(unhealthy_drivers),
                    ", ".join(unhealthy_drivers),
                )
        except Exception:
            logger.exception("Unexpected error in driver health reconciliation")

        # Cloud steps from here on are skipped while the breaker is open
        # (see note_cloud_failure): each would wait out its timeouts.
        _end_cloud_pause_on_mqtt_reconnect()
        if not cloud_reconciliation_paused():
            try:
                blocks.report_health()
            except Exception:
                logger.exception("Unexpected error reporting block health")
        deferred_done = False
        if cloud_reconciliation_paused():
            logger.debug("Backend unreachable; skipping cloud reconciliation this tick")
        else:
            try:
                deferred_done = retry_degraded_startup(
                    resource_monitor=resource_monitor, watchdog=watchdog
                )
            except Exception as exc:
                if not note_cloud_failure(exc):
                    logger.exception("Unexpected error completing the degraded startup")
            _ping_watchdog(watchdog)

        try:
            # Skip revival in the same tick the flap detector stopped a
            # driver — otherwise we'd immediately undo its decision and
            # start a tug-of-war.  Debounce inside reconcile_driver_revival
            # handles the steady-state "always-down" twin case.  Skip it as
            # well when the deferred startup just launched the drivers: the
            # health snapshot predates that launch, so revival would launch
            # a driver it shows down a second time.
            revival_summary = reconcile_driver_revival(
                skip_revival=restart_summary["stopped"] > 0 or deferred_done,
                watchdog=watchdog,
            )
            if revival_summary["revived_attempted"]:
                logger.info(
                    "Driver revival reconcile (down=%d, revival_requested=%d)",
                    revival_summary["down"],
                    revival_summary["revived_attempted"],
                )
            elif revival_summary["down"] or revival_summary["skipped_orphan"]:
                logger.debug(
                    "Driver revival reconcile skipped "
                    "(down=%d, orphans=%d, restart_no=%d, restart_floor=%d, "
                    "flap_protected=%d, flap_backoff=%d, debounced=%d, no_credentials=%d, "
                    "backend_unreachable=%d)",
                    revival_summary["down"],
                    revival_summary["skipped_orphan"],
                    revival_summary["skipped_restart_no"],
                    revival_summary["skipped_restart_floor"],
                    revival_summary["skipped_flap_protection"],
                    revival_summary["skipped_flap_backoff"],
                    revival_summary["skipped_debounce"],
                    revival_summary["skipped_no_credentials"],
                    revival_summary["skipped_backend_unreachable"],
                )
        except Exception:
            logger.exception("Unexpected error in driver revival reconciliation")
        _ping_watchdog(watchdog)

        twin_sync_summary: dict[str, Any] = {}
        try:
            twin_sync_summary = reconcile_twin_json_file_sync()
            logger.debug(
                "Twin JSON sync reconcile complete "
                "(tracked=%d, changed=%d, synced=%d, pulled=%d)",
                twin_sync_summary["tracked"],
                twin_sync_summary["changed"],
                twin_sync_summary["synced"],
                twin_sync_summary.get("pulled", 0),
            )
        except Exception as exc:
            if not note_cloud_failure(exc):
                logger.exception("Unexpected error in twin JSON sync reconciliation")
        _ping_watchdog(watchdog)

        try:
            reconcile_driver_metadata_restarts(
                twin_sync_summary.get("metadata_changes", {}), watchdog=watchdog
            )
        except Exception:
            logger.exception("Unexpected error in driver metadata restart reconciliation")

        try:
            reconcile_camera_config_drift()
        except Exception:
            logger.exception("Unexpected error in camera config drift reconciliation")

        try:
            reconcile_sensor_device_presence()
        except Exception:
            logger.exception("Unexpected error in sensor device presence reconciliation")

        # Reconcile worker file changes and health probes each cycle.
        try:
            worker_watcher = _reconcile_worker_watcher(worker_watcher)
        except Exception:
            logger.exception("Unexpected error in worker file reconciliation")

        _ping_watchdog(watchdog)

        if not cloud_reconciliation_paused():
            try:
                ensure_edge_command_subscription()
            except Exception as exc:
                if not note_cloud_failure(exc):
                    logger.exception("Unexpected error while ensuring edge command subscription")

        if not cloud_reconciliation_paused():
            try:
                ensure_twin_command_subscriptions()
            except Exception as exc:
                if not note_cloud_failure(exc):
                    logger.exception("Unexpected error while ensuring twin command subscriptions")
        _ping_watchdog(watchdog)

        # Keep the leases of running drivers' twin-scoped tokens alive
        # (throttled internally; CYB-4275 G5). A lease that runs out while the
        # backend is unreachable could not have been renewed anyway.
        if not cloud_reconciliation_paused():
            try:
                from . import driver_credentials as _driver_credentials

                _driver_credentials.maybe_renew_driver_tokens(
                    twin_uuids=lambda: set(_CONTAINER_TWIN_MAP.values()),
                    edge_token=load_token,
                    base_url=lambda: (
                        get_runtime_env_var("CYBERWAVE_BASE_URL", DEFAULT_API_URL)
                        or DEFAULT_API_URL
                    ),
                    config_dir=CONFIG_DIR,
                )
            except Exception as exc:
                if not note_cloud_failure(exc):
                    logger.exception("Unexpected error while renewing driver tokens")
            _ping_watchdog(watchdog)

        # Periodically refresh edge.json from the backend. A sync that comes
        # due while the breaker is open runs on the first tick after it.
        _edge_json_sync_loop_counter += 1
        if (
            _edge_json_sync_loop_counter >= _EDGE_JSON_SYNC_INTERVAL_LOOPS
            and not cloud_reconciliation_paused()
        ):
            _edge_json_sync_loop_counter = 0
            try:
                reconcile_edge_json_file_sync()
            except Exception as exc:
                if not note_cloud_failure(exc):
                    logger.exception("Unexpected error during edge JSON sync")
            _ping_watchdog(watchdog)

        # Periodically pull updated generated worker files from the backend.
        _worker_sync_loop_counter += 1
        if (
            _worker_sync_loop_counter >= _WORKER_SYNC_INTERVAL_LOOPS
            and not cloud_reconciliation_paused()
        ):
            _worker_sync_loop_counter = 0
            try:
                worker_sync_summary = reconcile_worker_sync()
                if worker_sync_summary.get("written") or worker_sync_summary.get("removed"):
                    logger.info(
                        "Worker sync reconcile: written=%d removed=%d unchanged=%d errors=%d",
                        worker_sync_summary["written"],
                        worker_sync_summary["removed"],
                        worker_sync_summary["unchanged"],
                        worker_sync_summary["errors"],
                    )
                else:
                    logger.debug(
                        "Worker sync reconcile: no changes (unchanged=%d, errors=%d)",
                        worker_sync_summary["unchanged"],
                        worker_sync_summary["errors"],
                    )
                # Start/stop the worker container based on whether any
                # active-workflow files exist after the sync. Idempotent —
                # both start() and stop() are no-ops in their respective
                # steady states (CYB-1766).
                try:
                    reconcile_worker_lifecycle(worker_sync_summary)
                except Exception:
                    logger.exception(
                        "Unexpected error during worker lifecycle reconcile"
                    )
            except Exception as exc:
                if not note_cloud_failure(exc):
                    logger.exception("Unexpected error during worker sync reconcile")
            _ping_watchdog(watchdog)

        # -- Periodic Docker cleanup (CYB-1996) ------------------------------
        try:
            _run_periodic_docker_cleanup()
        except Exception:
            logger.exception("Unexpected error during periodic Docker cleanup")

        # -- Watchdog and resource monitoring at end of each cycle -----------
        _ping_watchdog(watchdog)

        if resource_monitor is not None:
            try:
                resource_monitor.check()
            except Exception:
                logger.debug("Resource monitor check failed", exc_info=True)
            try:
                reconcile_resource_saturation(resource_monitor)
            except Exception:
                logger.exception("Unexpected error in resource saturation reconciliation")
            _ping_watchdog(watchdog)

        shutdown_event.wait(LOG_FOLLOWER_RECONCILE_INTERVAL_SECONDS)

    # -- Ordered shutdown: worker container first, then driver containers -----
    _graceful_shutdown(worker_watcher)


def _graceful_shutdown(worker_watcher: Optional[Any]) -> None:
    """Ordered shutdown: stop worker container, then driver containers."""
    logger.info("Graceful shutdown initiated — stopping managed containers")

    try:
        remote_access.shutdown()
    except Exception:
        logger.exception("Error stopping remote access tunnel during shutdown")

    # Edge local portal: a no-op when it was never started.
    from . import local_portal

    local_portal.shutdown()

    # 1. Stop worker container via WorkerManager (sends SIGTERM to container).
    if worker_watcher is not None:
        try:
            wm = worker_watcher.worker_manager
            logger.info("Stopping worker container: %s", wm.container_name)
            wm.stop()
            logger.info("Worker container stopped")
        except Exception:
            logger.exception("Error stopping worker container during shutdown")

    # 2. Stop driver containers (they have --stop-timeout already).
    driver_containers = list(_CONTAINER_TWIN_MAP.keys())
    _remember_drivers_stopped_at_shutdown(dict(_CONTAINER_TWIN_MAP))
    if driver_containers:
        import subprocess as _sp

        for name in driver_containers:
            try:
                logger.info("Stopping driver container: %s", name)
                result = _sp.run(
                    ["docker", "stop", name],
                    timeout=15,
                    capture_output=True,
                    text=True,
                )
                if result.returncode != 0:
                    logger.debug(
                        "docker stop %s exited with %d: %s",
                        name,
                        result.returncode,
                        result.stderr.strip(),
                    )
            except Exception:
                logger.debug("Error stopping driver container %s", name, exc_info=True)

    logger.info("Graceful shutdown complete")


def _reconcile_worker_watcher(
    existing_watcher: Optional[Any],
) -> Optional[Any]:
    """Lazily create and run the worker file watcher + health monitor each reconcile cycle."""
    from .model_manager import ModelManager
    from .worker_health import WorkerHealthMonitor
    from .worker_manager import WorkerManager, resolve_worker_image
    from .worker_watcher import WorkerWatcher

    environment_uuid = load_environment_uuid()
    if not environment_uuid:
        return existing_watcher

    token = load_token()
    if not token:
        return existing_watcher

    workers_dir = CONFIG_DIR / "workers"

    if existing_watcher is None:
        twin_uuids: list[str] = []
        try:
            fingerprint = get_or_create_fingerprint()
            if fingerprint:
                twin_uuids = _resolve_worker_sync_twin_uuids(
                    token, environment_uuid, fingerprint
                )
        except Exception:
            logger.debug("Could not resolve twin_uuids for worker watcher")

        worker_manager = WorkerManager(
            config_dir=CONFIG_DIR,
            environment_uuid=environment_uuid,
            token=token,
            twin_uuids=twin_uuids,
            image=resolve_worker_image(),
            resource_limits=load_worker_resource_limits(),
        )
        # Attach health monitor so that restarts are accounted and rate-limited.
        # The probe is the cross-instance suppression channel for deliberate
        # stops driven through a *different* ``WorkerManager``:
        #
        #   * Edge-core restart (``_stop_worker_container_for_restart``)
        #     uses a fresh, monitor-less manager — probe leg:
        #     ``_edge_core_restart_in_progress()``.
        #   * Pre-boot MQTT command handlers (``_run_remove_workflow_worker``,
        #     ``_run_immediate_worker_sync``) that fire before the runtime
        #     loop has ticked once — probe leg: workers dir is empty.
        #
        # The dominant steady-state deactivation path
        # (``reconcile_worker_lifecycle`` from the runtime loop) reuses
        # *this* manager via the shared handle below, so it pre-empts the
        # detector with ``record_stop`` directly.
        health_monitor = WorkerHealthMonitor(
            container_name=worker_manager.container_name,
            expected_running_probe=lambda: (
                workers_dir.is_dir()
                and any(workers_dir.glob("*.py"))
                and not _edge_core_restart_in_progress()
            ),
            # A container in ``running`` state whose worker is still loading
            # models is healthy but not usable. The worker publishes its own
            # milestones (see ``worker_readiness``), so ``worker status`` can
            # finally tell the two apart; a single file stat per probe.
            readiness_probe=worker_manager.is_worker_ready,
        )
        worker_manager.set_health_monitor(health_monitor)
        _set_monitored_worker_manager(worker_manager)

        model_manager = ModelManager(
            cache_dir=CONFIG_DIR / "models",
            api_token=token,
            base_url=get_runtime_env_var("CYBERWAVE_BASE_URL", DEFAULT_API_URL) or DEFAULT_API_URL,
            # See _start_worker_container_after_drivers for rationale: keeps
            # systemd-root-written cache entries readable by the worker
            # container (which runs as the invoking user via ``--user``).
            owner_uid_gid=resolve_config_owner_uid_gid(),
        )
        mqtt_publish: Optional[Any] = None
        mqtt_health_topic: Optional[str] = None
        # Health is published on a twin topic; without a twin the broker ACL
        # denies every publish, so an edge with none publishes nothing.
        if twin_uuids:
            try:
                cw_mqtt = _get_shared_mqtt_client(token)
                if cw_mqtt and getattr(cw_mqtt, "mqtt", None):
                    prefix = cw_mqtt.mqtt.topic_prefix
                    mqtt_health_topic = _worker_health_topic(prefix, twin_uuids[0])
                    mqtt_publish = _publish_health_on_first_live_twin(
                        token, twin_uuids, prefix, cw_mqtt.mqtt.publish
                    )
            except Exception:
                logger.debug("Could not set up MQTT for worker health publishing")

        existing_watcher = WorkerWatcher(
            workers_dir=workers_dir,
            worker_manager=worker_manager,
            model_manager=model_manager,
            mqtt_publish=mqtt_publish,
            mqtt_health_topic=mqtt_health_topic,
        )
        _set_active_worker_watcher(existing_watcher)
        logger.debug("Worker file watcher + health monitor initialised for %s", workers_dir)

    # Run health probe each cycle to detect spontaneous exits / crash loops.
    existing_watcher.check_health()

    # Advance any open ``worker_starting`` card. A running container is not a
    # usable worker — the process inside is still loading and warming up
    # models — so the card is closed here, on the worker's own milestones,
    # rather than when ``docker run`` returns.
    try:
        existing_watcher.worker_manager.poll_startup_readiness()
    except Exception:
        logger.exception("Unexpected error polling worker startup readiness")

    existing_watcher.reconcile_worker_files()
    return existing_watcher
