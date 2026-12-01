"""Driver container launch helpers."""

from __future__ import annotations

import json
import logging
import math
import os
import platform
import shlex
import shutil
import subprocess
import time
from typing import Any, List, Optional

# Module-level is safe: container_spec and docker_args are stdlib-only, so this
# cannot reintroduce the cycle the lazy ``_startup()`` accessor below exists to break.
from . import driver_credentials
from .container_spec import DockerRunSpec
from .docker_args import build_log_args
from .docker_helpers import (
    MIN_RESTART_INTERVAL_LABEL,
    container_env_of,
    container_status_of,
    docker_image_id,
    driver_container_name,
    parse_docker_timestamp_ns,
)

logger = logging.getLogger(__name__)


# NVIDIA_VISIBLE_DEVICES is what the NVIDIA container runtime keys on: CUDA and
# L4T base images bake it in, and a driver can declare it in its compose service.
# Without it the runtime hook injects nothing, so selecting the runtime only adds
# a way to fail on a host whose toolkit is installed but broken.
_NVIDIA_VISIBLE_DEVICES_OFF = frozenset({"", "void"})


def container_requests_nvidia_gpu(env: dict[str, str]) -> bool:
    """True when the container's environment opts in to the NVIDIA runtime hook."""
    value = env.get("NVIDIA_VISIBLE_DEVICES")
    return value is not None and value.strip().lower() not in _NVIDIA_VISIBLE_DEVICES_OFF


def driver_gpu_args(
    *,
    runtime_available: bool,
    default_runtime: bool,
    gpu_capable: bool,
    gpu_spec: Optional[str] = None,
) -> list[str]:
    """Docker args giving a ``prefer_gpu`` driver the NVIDIA runtime.

    * nvidia is the daemon default: request the GPU as before.
    * runc is the default: select the runtime explicitly, but only for a
      container that is GPU-capable (see :func:`container_requests_nvidia_gpu`).
      The implicit ``"all"`` spec is left to the runtime hook, which Jetson's CSV
      mode needs; only an explicit device selection becomes ``--gpus``.
    """
    if not runtime_available:
        return []
    if default_runtime:
        return ["--runtime", "nvidia", "--gpus", gpu_spec or "all"]
    if not gpu_capable:
        return []
    args = ["--runtime", "nvidia"]
    if gpu_spec and gpu_spec != "all":
        args += ["--gpus", gpu_spec]
    return args


def _startup():
    from . import startup as _startup_mod

    return _startup_mod


def _resolve_driver_credential(
    *,
    twin_uuid: str,
    token: str,
    child_camera_twin_uuids: Optional[list[str]],
    image: str,
) -> Optional[driver_credentials.DriverCredential]:
    """The credential the driver container for *twin_uuid* runs with."""
    s = _startup()
    configured = driver_credentials.resolve_mode()
    if configured == driver_credentials.MODE_LEGACY:
        return driver_credentials.DriverCredential(api_key=token, scoped=False)
    mode = driver_credentials.effective_mode(
        mode=configured,
        image_opts_in=configured == driver_credentials.MODE_AUTO
        and _image_has_capability_label(image, driver_credentials.SCOPED_TOKEN_LABEL),
    )
    if mode == driver_credentials.MODE_LEGACY:
        return driver_credentials.DriverCredential(api_key=token, scoped=False)
    base_url = s.get_runtime_env_var("CYBERWAVE_BASE_URL", s.DEFAULT_API_URL) or s.DEFAULT_API_URL
    try:
        fingerprint = s.get_or_create_fingerprint()
    except Exception:  # noqa: BLE001 -- the rotation key is best effort
        fingerprint = None
    return driver_credentials.resolve_driver_credential(
        twin_uuid=twin_uuid,
        edge_token=token,
        base_url=base_url,
        config_dir=s.CONFIG_DIR,
        child_twin_uuids=child_camera_twin_uuids or (),
        edge_fingerprint=fingerprint,
        mode=mode,
    )


def control_plane_base_url() -> str:
    """The control-plane URL a container on this edge must use (same as Edge Core's)."""
    s = _startup()
    base_url = s.get_runtime_env_var("CYBERWAVE_BASE_URL", s.DEFAULT_API_URL) or s.DEFAULT_API_URL
    return s._rewrite_macos_container_base_url(base_url)


def runtime_environment() -> str:
    """Resolve the deployment environment for block and driver containers."""
    s = _startup()
    return (
        s.get_runtime_env_var("CYBERWAVE_ENVIRONMENT", s.DEFAULT_ENVIRONMENT)
        or s.DEFAULT_ENVIRONMENT
    ).lower()


def control_plane_env(runtime_environment: str) -> dict[str, str]:
    """MQTT, log level, environment and forwarded ``CYBERWAVE_*`` env for a container.

    Shared by driver and block containers. Callers merge it with ``setdefault`` so
    values they set first (twin uuid, API key) win.
    """
    s = _startup()
    container_env: dict[str, str] = {}
    mqtt_host = s.get_runtime_env_var("CYBERWAVE_MQTT_HOST")
    if mqtt_host:
        container_env["CYBERWAVE_MQTT_HOST"] = s._rewrite_macos_container_hostname(mqtt_host)
    mqtt_port = s.get_runtime_env_var("CYBERWAVE_MQTT_PORT")
    if mqtt_port:
        container_env["CYBERWAVE_MQTT_PORT"] = mqtt_port.strip()
    else:
        mqtt_kwargs = s._resolve_mqtt_kwargs()
        inferred_port = mqtt_kwargs.get("mqtt_port")
        if inferred_port is not None:
            container_env.setdefault("CYBERWAVE_MQTT_PORT", str(inferred_port))
        if not container_env.get("CYBERWAVE_MQTT_HOST"):
            inferred_host = mqtt_kwargs.get("mqtt_host")
            if inferred_host:
                container_env["CYBERWAVE_MQTT_HOST"] = s._rewrite_macos_container_hostname(
                    str(inferred_host)
                )
    edge_log_level = s.get_runtime_env_var("CYBERWAVE_EDGE_LOG_LEVEL")
    if edge_log_level:
        container_env.setdefault("CYBERWAVE_EDGE_LOG_LEVEL", edge_log_level.strip())
    if runtime_environment != "production":
        container_env["CYBERWAVE_ENVIRONMENT"] = runtime_environment

    # Forward additional CYBERWAVE_* env vars persisted by the CLI (the values
    # an operator passes to ``cyberwave edge install``). These operator-supplied
    # values MUST be able to OVERRIDE an asset's baked ``driver_docker_params``
    # — e.g. a driver whose params hardcode the prod broker
    # (CYBERWAVE_BASE_URL / CYBERWAVE_MQTT_HOST / CYBERWAVE_MQTT_PORT) must still
    # honor a local CYBERWAVE_MQTT_PORT=1883 the operator configured. Because
    # container_env is merged OVER the asset params below (edge-injected wins),
    # we deliberately do NOT skip keys that also appear in the asset params;
    # skipping them let a stale baked value shadow the operator's config.
    for key, value in s.load_credentials_envs().items():
        if key.startswith("CYBERWAVE_"):
            container_env.setdefault(key, value)

    # Forward CYBERWAVE_* from the edge core process environment so that
    # host-set vars (e.g. systemd Environment=, /etc/environment, and vars an
    # operator exports before running the installer) reach the driver container
    # and likewise override asset-baked params. E.g. CYBERWAVE_GO2_IP_ADDR for
    # the Go2 driver. setdefault preserves the environment-correct values the
    # explicit block above already resolved (host/port/base_url/environment).
    for key, value in os.environ.items():
        if key.startswith("CYBERWAVE_") and isinstance(value, str) and value.strip():
            container_env.setdefault(key, value.strip())
    return container_env


def infer_mqtt_tls(
    env: dict[str, str], explicit_params_env: Optional[dict[str, str]] = None
) -> None:
    """Infer TLS on port 8883 unless the container or Docker params set the flag.

    C++ clients need this explicit flag; the Python SDK infers it itself.
    Keep explicit false and empty values intact, including ``-e`` driver params
    that have not yet been merged into the final container environment.
    """
    if (
        "CYBERWAVE_MQTT_USE_TLS" not in env
        and "CYBERWAVE_MQTT_USE_TLS" not in (explicit_params_env or {})
        and env.get("CYBERWAVE_MQTT_PORT") == "8883"
    ):
        env["CYBERWAVE_MQTT_USE_TLS"] = "true"


# Entrypoint flag that makes a driver image attach USB/IP devices into the
# Docker VM and exit, printing one ``USBIP_DEVICE=<path>`` line per ready node.
_USBIP_ATTACH_ONLY_FLAG = "--usbip-attach-only"
# Images opt in by declaring this label; see the so101 Dockerfile.
_USBIP_ATTACH_ONLY_LABEL = "com.cyberwave.usbip.attach-only"
_SERIAL_BRIDGE_LABEL = "com.cyberwave.serial-bridge"
# Operator-facing USB/IP knobs. The helper performs the attach, so it has to see
# the same configuration the driver container would.
_USBIP_ENV_PREFIX = "CYBERWAVE_USBIP_"


def _image_has_capability_label(image: str, label: str) -> bool:
    """Return whether *image* opts into a Cyberwave launcher capability."""
    try:
        proc = subprocess.run(
            [
                "docker",
                "image",
                "inspect",
                "--format",
                f'{{{{index .Config.Labels "{label}"}}}}',
                image,
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if proc.returncode != 0:
        return False
    return (proc.stdout or "").strip() in {"1", "true", "yes"}


def _image_supports_usbip_attach_only(image: str) -> bool:
    """True when *image* declares it understands ``--usbip-attach-only``.

    ``_run_docker_image`` launches every driver, so the flag must never be sent
    to an image that would forward it to its own entrypoint — that would start a
    second privileged ``--pid=host`` copy of that driver with no environment.
    A label keeps this opt-in and driver-agnostic.
    """
    return _image_has_capability_label(image, _USBIP_ATTACH_ONLY_LABEL)


def _image_supports_serial_bridge(image: str) -> bool:
    """True when *image* can rebuild host TCP serial bridges as local PTYs."""
    return _image_has_capability_label(image, _SERIAL_BRIDGE_LABEL)


def _usbip_preattach_serial_devices(
    *, image: str, env: Optional[dict[str, str]] = None, timeout: int = 90
) -> list[str]:
    """Attach USB/IP serial buses into Docker's Linux VM *before* the driver runs.

    Docker populates a privileged container's private tmpfs ``/dev`` by
    snapshotting the VM's device list at container-*creation* time. A container
    that attaches USB/IP devices from its own entrypoint therefore can never see
    the resulting ``/dev/ttyACM*`` nodes: they appear in the VM's devtmpfs after
    the snapshot was already taken. Attaching from a short-lived helper first
    means the nodes exist by the time the driver container is created, so they
    are both snapshotted and mappable via explicit ``--device`` flags.

    Best effort by design: on any failure this returns ``[]`` and the driver
    still starts, because the entrypoint mirrors the nodes as a second layer.
    """
    if not _image_supports_usbip_attach_only(image):
        logger.debug(
            "Image %s does not support %s; skipping pre-attach",
            image,
            _USBIP_ATTACH_ONLY_FLAG,
        )
        return []

    env_flags: list[str] = []
    for key, value in sorted((env or {}).items()):
        if key.startswith(_USBIP_ENV_PREFIX):
            env_flags += ["-e", f"{key}={value}"]

    cmd = [
        "docker",
        "run",
        "--rm",
        "--privileged",
        # nsenter -t 1 targets the VM's init only when the host PID namespace
        # is shared; without this the helper would enter its own namespace.
        "--pid=host",
        *env_flags,
        image,
        _USBIP_ATTACH_ONLY_FLAG,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("USB/IP pre-attach helper could not run: %s", exc)
        return []

    if proc.returncode != 0:
        logger.warning(
            "USB/IP pre-attach helper exited %s; falling back to in-container attach. stderr=%s",
            proc.returncode,
            (proc.stderr or "").strip()[:500],
        )
        return []

    devices: list[str] = []
    for line in (proc.stdout or "").splitlines():
        stripped = line.strip()
        if not stripped.startswith("USBIP_DEVICE="):
            continue
        path = stripped.split("=", 1)[1].strip()
        if path and path not in devices:
            devices.append(path)
    return devices


def _run_macos_device_bridge_commands(
    *,
    params: list[str],
    twin_uuid: str,
    container_name: str,
    additional_device_mappings: Optional[list[tuple[str, str]]] = None,
    usbip_active: bool = False,
) -> tuple[bool, dict[str, str]]:
    """Best-effort macOS host-bridge hook for linux-only ``--device`` mappings.

    If ``CYBERWAVE_MACOS_DEVICE_BRIDGE_COMMAND`` is set, each extracted device
    mapping triggers one command execution. Supported template variables:
      - ``{host_device}``
      - ``{container_device}``
      - ``{twin_uuid}``
      - ``{container_name}``
      - ``{config_dir}``

    When *usbip_active* is True, ``/dev/video*`` mappings are skipped because
    USB/IP handles them transparently via the container entrypoint.
    """
    s = _startup()
    if platform.system() != "Darwin":
        return True, {}

    explicit_device_mappings = s._extract_docker_device_mappings(params)
    device_mappings: list[tuple[str, str]] = []
    usbip_handled_video_devices: dict[str, str] = {}
    seen_mappings: set[tuple[str, str]] = set()
    for mapping in explicit_device_mappings + (additional_device_mappings or []):
        if mapping in seen_mappings:
            continue
        seen_mappings.add(mapping)
        host_device, container_device = mapping
        if usbip_active and (
            s._is_video_device_path(host_device) or s._is_video_device_path(container_device)
        ):
            logger.info(
                "USB/IP active — skipping bridge command for video device %s:%s "
                "(will be attached via USB/IP in container entrypoint)",
                host_device,
                container_device,
            )
            usbip_handled_video_devices[container_device] = container_device
            continue
        device_mappings.append(mapping)
    if not device_mappings:
        return True, usbip_handled_video_devices

    bridge_command_template = (
        s.get_runtime_env_var("CYBERWAVE_MACOS_DEVICE_BRIDGE_COMMAND", "") or ""
    ).strip()
    if not bridge_command_template:
        logger.warning(
            "Driver uses --device mappings on macOS but CYBERWAVE_MACOS_DEVICE_BRIDGE_COMMAND "
            "is not configured; hardware access will likely fail"
        )
        resolved = {container: container for _, container in device_mappings}
        resolved.update(usbip_handled_video_devices)
        return True, resolved

    resolved_device_map: dict[str, str] = dict(usbip_handled_video_devices)

    for host_device, container_device in device_mappings:
        try:
            rendered_command = bridge_command_template.format(
                host_device=host_device,
                container_device=container_device,
                twin_uuid=twin_uuid,
                container_name=container_name,
                config_dir=str(s.CONFIG_DIR),
            )
        except Exception as exc:
            logger.error(
                "Invalid CYBERWAVE_MACOS_DEVICE_BRIDGE_COMMAND template %r: %s",
                bridge_command_template,
                exc,
            )
            return False, {}

        try:
            command_parts = shlex.split(rendered_command)
            if not command_parts:
                logger.error("CYBERWAVE_MACOS_DEVICE_BRIDGE_COMMAND rendered to an empty command")
                return False, {}
            result = subprocess.run(
                command_parts,
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
            resolved_device_map[container_device] = s._parse_bridge_resolved_device(
                result.stdout or "",
                fallback=container_device,
            )
        except (
            ValueError,
            OSError,
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
        ) as exc:
            logger.error(
                "Failed to run macOS hardware bridge command for device %s (%s): %s",
                host_device,
                container_device,
                exc,
            )
            return False, {}
    return True, resolved_device_map


# A container in one of these is holding whatever the driver drives.
_LIVE_CONTAINER_STATES = frozenset({"running", "restarting", "paused"})


def _restart_floor_decision(
    inspect: Optional[dict[str, Any]],
    *,
    min_restart_interval_s: int,
    now_ns: int | None = None,
) -> tuple[str, dict[str, Any]]:
    """Whether a service with a restart floor may be (re)created right now.

    Returns ``("proceed", {})``, ``("adopt", {})`` or
    ``("refuse", {"reason", "error", "retry_after_s"})``.

    A live container is adopted, never replaced: stop-then-start is exactly
    what the floor forbids (Kortex rejects a new session ~60 s after the last).
    An exited one is measured from ``State.FinishedAt``; a never-run one has no floor.
    """
    status = container_status_of(inspect)
    if inspect is None or status == "none":
        return "proceed", {}
    if status in _LIVE_CONTAINER_STATES:
        return "adopt", {}

    state = inspect.get("State") if isinstance(inspect.get("State"), dict) else {}
    finished_ns = parse_docker_timestamp_ns(str(state.get("FinishedAt") or ""))
    if finished_ns is None or min_restart_interval_s <= 0:
        return "proceed", {}
    now_ns = time.time_ns() if now_ns is None else now_ns
    # A FinishedAt in the future (host clock stepped back) counts as "just now".
    elapsed_s = max(0, now_ns - finished_ns) / 1e9
    if elapsed_s >= min_restart_interval_s:
        return "proceed", {}
    retry_after_s = max(1, math.ceil(min_restart_interval_s - elapsed_s))
    return "refuse", {
        "reason": "restart_too_soon",
        "error": (
            f"The previous driver container finished {elapsed_s:.0f} s ago; this service "
            f"needs {min_restart_interval_s} s between runs."
        ),
        "retry_after_s": retry_after_s,
    }


def _read_docker_env_file(path: Any) -> dict[str, str]:
    """``KEY=value`` pairs of a ``docker run --env-file``, read as docker reads it.

    Comments and blank lines are skipped, values are taken verbatim (no quote
    stripping), and a bare ``KEY`` takes edge-core's own value, if it has one.
    """
    env: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.lstrip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep:
            env[key] = value
        elif key in os.environ:
            env[key] = os.environ[key]
    return env


def _robot_driver_conflict(
    *,
    twin_uuid: str,
    image: str,
    declared_env: dict[str, str],
    running: list[dict[str, Any]],
) -> Optional[str]:
    """Why a driver for *twin_uuid* started now would be a second driver of its robot, or None.

    A live container that is not one of this twin's own conflicts when it has
    the same non-empty ``ROBOT_IP``. A shared ``ROS_DOMAIN_ID`` is not counted:
    every robot declaration pins domain 42, so it cannot tell a second driver
    of this robot from another robot or a camera on the same graph.
    *declared_env* overlays the image ENV.
    """
    from .docker_helpers import docker_image_env

    own_prefix = driver_container_name(twin_uuid)
    # Read lazily: the image ENV is only needed once a live container names a robot.
    own_ip: Optional[str] = None
    for inspect in running:
        name = str(inspect.get("Name") or "").lstrip("/")
        if name == own_prefix or name.startswith(f"{own_prefix}-"):
            continue
        if container_status_of(inspect) not in _LIVE_CONTAINER_STATES:
            continue
        other_ip = (container_env_of(inspect).get("ROBOT_IP") or "").strip()
        if not other_ip:
            continue
        if own_ip is None:
            own_ip = ({**docker_image_env(image), **declared_env}.get("ROBOT_IP") or "").strip()
        if own_ip != other_ip:
            continue
        return (
            f"Another container ({name}) is already driving this robot "
            f"(same ROBOT_IP {other_ip}). Stop it on the edge before running from Cyberwave."
        )
    return None


def _run_docker_image(
    image: str,
    params: list[str],
    *,
    twin_uuid: str,
    token: str,
    child_camera_twin_uuids: Optional[list[str]] = None,
    macos_bridge_device_candidates: Optional[list[str]] = None,
    skip_pull: bool = False,
    prefer_gpu: bool = False,
    gpu_spec: str = "all",
    service_name: str | None = None,
    command: list[str] | None = None,
    service_env: dict[str, str] | None = None,
    extra_networks: Optional[list[str]] = None,
    driver_alert_ctx: Optional[Any] = None,
    restart: str = "unless-stopped",
    stop_timeout_s: int = 5,
    privileged: bool = True,
    min_restart_interval_s: int | None = None,
    host_env_file: str | None = None,
) -> bool:
    """Run a driver Docker container for a twin.

    When *skip_pull* is False (the default) the image is pulled first.
    Set *skip_pull* to True when images have already been fetched by an
    earlier parallel-pull phase.

    *driver_alert_ctx*, when provided, reuses an alert that was already
    created during the parallel-pull phase so the user sees a continuous
    ``driver_starting`` lifecycle.  When ``None`` a fresh alert is
    created (backwards-compatible with callers that skip the bulk pull).

    The container is started in detached mode, by default with ``--restart
    unless-stopped`` so it persists across reboots.  Environment variables are
    passed so the driver can authenticate with the Cyberwave backend and know
    which twin it controls. The lifecycle keyword defaults reproduce the
    historical ``docker run`` flags (see ``_ServiceSpec``).

    The launch is refused before anything is removed or pulled when another
    live container already drives the same robot (:func:`_robot_driver_conflict`).

    Returns ``True`` if the container was started successfully (or, for a
    service with *min_restart_interval_s*, a running one was adopted).
    """
    s = _startup()
    if not shutil.which("docker"):
        logger.error("Docker is not installed or not in PATH")
        return False

    container_name = driver_container_name(twin_uuid, service_name)
    s._CONTAINER_RESTART_POLICY[container_name] = restart
    image = s._resolve_driver_image_tag(image)
    params = s._ensure_linux_microphone_docker_params(image, params)
    environment = runtime_environment()

    if driver_alert_ctx is None:
        driver_alert_ctx = s.DriverStartingAlertContext(
            twin_uuid=twin_uuid,
            image=image,
            service_name=service_name,
        )
        driver_alert_ctx.create()

    def _refuse(reason: str, description: str) -> bool:
        logger.error("Not starting %s (%s): %s", container_name, reason, description)
        driver_alert_ctx.mark_failed_and_resolve(description, phase=reason)
        return False

    if min_restart_interval_s:
        from .docker_helpers import docker_inspect

        floor_inspect = docker_inspect(container_name)
        decision, detail = _restart_floor_decision(
            floor_inspect,
            min_restart_interval_s=min_restart_interval_s,
        )
        if decision == "refuse":
            # Keep it mapped so revival restarts it after the floor, not as an
            # orphan, and marked so a restart=no one is restarted too.
            s._CONTAINER_TWIN_MAP[container_name] = twin_uuid
            s._RESTART_FLOOR_DEFERRED.add(container_name)
            return _refuse(
                detail["reason"],
                f"{detail['error']} Retry in {detail['retry_after_s']} s.",
            )
        s._RESTART_FLOOR_DEFERRED.discard(container_name)
        if decision == "adopt":
            logger.info(
                "Keeping running %s: it declares a %d s restart floor",
                container_name,
                min_restart_interval_s,
            )
            running_image = str(((floor_inspect or {}).get("Config") or {}).get("Image") or "")
            if running_image and running_image != image:
                # Applying it needs the stop-then-start the floor forbids.
                logger.warning(
                    "Adopted %s runs %s, not the requested %s; the requested image "
                    "applies only once the container exits",
                    container_name,
                    running_image,
                    image,
                )
            s._CONTAINER_TWIN_MAP[container_name] = twin_uuid
            s._stream_container_logs(container_name, twin_uuid=twin_uuid, token=token)
            driver_alert_ctx.update_metadata({"phase": "container_running"}, force=True)
            driver_alert_ctx.resolve()
            return True

    # Declared-but-missing refuses: the driver cannot run without its robot
    # address and credentials.
    env_file_args: list[str] = []
    host_env: dict[str, str] = {}
    if host_env_file:
        env_file_path = s.CONFIG_DIR / host_env_file
        if not env_file_path.is_file():
            return _refuse(
                "host_env_file_missing",
                f"Driver host env file {env_file_path} does not exist on this edge.",
            )
        env_file_args = ["--env-file", str(env_file_path)]
        host_env = _read_docker_env_file(env_file_path)

    from .docker_helpers import docker_inspect_running_containers

    running = docker_inspect_running_containers()
    if running is None:
        return _refuse(
            "docker_error",
            "Could not list the running containers to check that no other container "
            "is driving this robot.",
        )
    conflict = _robot_driver_conflict(
        twin_uuid=twin_uuid,
        image=image,
        # Docker's precedence: --env-file < -e (service_env is merged over params).
        declared_env={
            **host_env,
            **s._extract_docker_env_map(params),
            **(service_env or {}),
        },
        running=running,
    )
    if conflict is not None:
        return _refuse("driver_conflict", conflict)

    # Remove any existing container with the same name (idempotent re-runs).
    from .docker_launch import remove_existing_container

    if not remove_existing_container(
        container_name,
        get_runtime_env_var=s.get_runtime_env_var,
        min_timeout=stop_timeout_s + 15,
    ):
        driver_alert_ctx.mark_failed_and_resolve(
            f"Could not remove existing container {container_name} before starting the driver.",
            phase="container_remove_failed",
        )
        return False

    if skip_pull:
        if not s._docker_image_exists_locally(image):
            logger.error("Image %s not available locally (skip_pull=True)", image)
            driver_alert_ctx.mark_failed_and_resolve(
                f"Driver image {image} not available locally after pull phase.",
                phase="image_missing",
            )
            return False
        driver_alert_ctx.update_metadata({"phase": "pull_skipped"}, force=True)
    elif s._use_local_build(image):
        logger.info("Using the local build of %s; local-only tags are not pulled", image)
        driver_alert_ctx.update_metadata({"phase": "pull_skipped"}, force=True)
    else:
        try:
            s._pull_docker_image_with_progress(
                image,
                container_name=container_name,
                twin_uuid=twin_uuid,
                token=token,
                driver_alert_ctx=driver_alert_ctx,
            )
        except subprocess.CalledProcessError as exc:
            err_tail = (exc.stderr or "").strip() or "unknown error"
            if s._docker_image_exists_locally(image):
                logger.warning(
                    "Failed to pull docker image %s (%s); using local image copy",
                    image,
                    err_tail,
                )
                driver_alert_ctx.update_metadata(
                    {
                        "phase": "pull_failed_using_local",
                        "last_error": err_tail[:500],
                    },
                    force=True,
                )
            else:
                logger.error("Failed to pull docker image %s: %s", image, exc.stderr)
                driver_alert_ctx.mark_failed_and_resolve(
                    f"Failed to pull driver image {image}. {err_tail[:300]}",
                    phase="pull_failed",
                )
                return False
        except subprocess.TimeoutExpired:
            if s._docker_image_exists_locally(image):
                logger.warning(
                    "Docker pull timed out for image %s; using local image copy",
                    image,
                )
                driver_alert_ctx.update_metadata({"phase": "pull_timeout_using_local"}, force=True)
            else:
                logger.error("Docker pull timed out for image: %s", image)
                driver_alert_ctx.mark_failed_and_resolve(
                    f"Timed out pulling driver image {image}.",
                    phase="pull_timeout",
                )
                return False
        except OSError as exc:
            if s._docker_image_exists_locally(image):
                logger.warning(
                    "Docker pull OS error for image %s; using local image copy: %s",
                    image,
                    exc,
                )
                driver_alert_ctx.update_metadata(
                    {"phase": "pull_oserror_using_local", "last_error": str(exc)[:500]},
                    force=True,
                )
            else:
                logger.error("Docker pull failed for image %s: %s", image, exc)
                driver_alert_ctx.mark_failed_and_resolve(
                    f"Could not pull driver image {image}: {exc}",
                    phase="pull_oserror",
                )
                return False
        except Exception as exc:
            # Catch-all so an unexpected error doesn't leave the alert active forever.
            logger.exception("Unexpected error pulling driver image %s", image)
            driver_alert_ctx.mark_failed_and_resolve(
                f"Unexpected error pulling driver image {image}: {exc}",
                phase="pull_unexpected",
            )
            return False
        else:
            # NOTE: deliberately not "pull_complete" — the frontend treats that
            # as a terminal phase and would briefly drop the spinner between
            # pull-finished and container-running.  ``starting_container`` keeps
            # the spinner on through the docker-run + health-probe window.
            driver_alert_ctx.update_metadata({"phase": "starting_container"}, force=True)

    # Least privilege (CYB-4275 G5): the driver gets a token scoped to its own
    # twin(s) rather than the edge's full credential; see driver_credentials.
    driver_credential = _resolve_driver_credential(
        twin_uuid=twin_uuid,
        token=token,
        child_camera_twin_uuids=child_camera_twin_uuids,
        image=image,
    )
    if driver_credential is None:
        return _refuse(
            "driver_token_unavailable",
            "Could not obtain a twin-scoped driver token and "
            f"{driver_credentials.MODE_ENV}=strict forbids the edge token fallback.",
        )

    # Build env vars for the container
    container_env: dict[str, str] = {
        "CYBERWAVE_TWIN_UUID": twin_uuid,
        "CYBERWAVE_API_KEY": driver_credential.api_key,
        "CYBERWAVE_EDGE_HOST_PLATFORM": platform.system().lower(),
    }
    normalized_child_uuids: list[str] = []
    if child_camera_twin_uuids:
        normalized_child_uuids = [str(child_uuid).strip() for child_uuid in child_camera_twin_uuids]
        normalized_child_uuids = [child_uuid for child_uuid in normalized_child_uuids if child_uuid]
        if normalized_child_uuids:
            child_uuids_csv = ",".join(dict.fromkeys(normalized_child_uuids))
            container_env["CYBERWAVE_CHILD_TWIN_UUIDS"] = child_uuids_csv

    explicit_params_env = s._extract_docker_env_map(params)

    # On Linux, read the selected camera device from cameras.json so camera
    # drivers open the correct /dev/video* instead of defaulting to index 0.
    if (
        platform.system() == "Linux"
        and "CYBERWAVE_METADATA_VIDEO_DEVICE" not in explicit_params_env
        and not s._is_linux_alsa_audio_driver_image(image)
    ):
        selected_video_device = s._load_selected_camera_device(twin_uuid)
        if selected_video_device is not None:
            container_env.setdefault("CYBERWAVE_METADATA_VIDEO_DEVICE", selected_video_device)

    macos_bridge_mappings = s._normalize_macos_bridge_candidates(macos_bridge_device_candidates)

    # Determine USB/IP state early so the bridge function can skip video
    # devices that USB/IP will handle transparently inside the container.
    # macOS serial bridge: when the CLI has published devices as TCP listeners,
    # the container rebuilds them as PTYs and skips the USB/IP block outright.
    # USB/IP is then not in play at all, so anything premised on an attach
    # happening — --pid=host, the /dev/video* readiness wait, suppressing the
    # "camera not configured" warning — would be premised on nothing.
    serial_bridge_ports: list[int] = []
    if platform.system() == "Darwin":
        configured_serial_bridge_ports = s._load_serial_bridge_ports()
        if configured_serial_bridge_ports and _image_supports_serial_bridge(image):
            serial_bridge_ports = configured_serial_bridge_ports
        elif configured_serial_bridge_ports:
            logger.info(
                "Image %s does not declare %s; retaining USB/IP passthrough",
                image,
                _SERIAL_BRIDGE_LABEL,
            )
    usbip_active = (
        platform.system() == "Darwin" and not serial_bridge_ports and s._is_usbip_server_running()
    )

    # Check for an explicit MJPEG camera stream URL early.  When the user has
    # configured one, video device bridge resolution is pointless because the
    # driver will consume the HTTP stream instead of /dev/video*.
    #
    # Resolution order (most-specific wins):
    #   1) ``camera_streams.json['twin_to_stream_url'][twin_uuid]`` — set by
    #      the CLI installer when the user mapped multiple camera twins to
    #      distinct AVFoundation cameras.
    #   2) ``CYBERWAVE_MACOS_CAMERA_STREAM_URL`` runtime env var — legacy
    #      single-camera fallback.
    _macos_camera_stream_url: Optional[str] = None
    _macos_audio_stream_url: Optional[str] = None
    _macos_audio_playback_url: Optional[str] = None
    if platform.system() == "Darwin":
        child_stream_urls = s._load_camera_stream_urls_for_twins(normalized_child_uuids)
        if child_stream_urls:
            container_env["CYBERWAVE_CHILD_CAMERA_STREAM_URLS"] = json.dumps(
                child_stream_urls,
                separators=(",", ":"),
            )

        _per_twin = s._load_camera_stream_url_for_twin(twin_uuid)
        if _per_twin:
            _macos_camera_stream_url = _per_twin
        else:
            _raw = s.get_runtime_env_var("CYBERWAVE_MACOS_CAMERA_STREAM_URL")
            if _raw and _raw.strip():
                _macos_camera_stream_url = _raw.strip()

        _per_twin_audio = s._load_audio_stream_url_for_twin(twin_uuid)
        if _per_twin_audio:
            _macos_audio_stream_url = _per_twin_audio
        else:
            _raw_audio = s.get_runtime_env_var("CYBERWAVE_MACOS_AUDIO_STREAM_URL")
            if _raw_audio and _raw_audio.strip():
                _macos_audio_stream_url = _raw_audio.strip()
            else:
                _macos_audio_stream_url = s._probe_macos_capture_bridge_url()

        _per_twin_playback = s._load_audio_playback_url_for_twin(twin_uuid)
        if _per_twin_playback:
            _macos_audio_playback_url = _per_twin_playback
        else:
            _raw_playback = s.get_runtime_env_var("CYBERWAVE_MACOS_AUDIO_PLAYBACK_URL")
            if _raw_playback and _raw_playback.strip():
                _macos_audio_playback_url = _raw_playback.strip()
            else:
                _macos_audio_playback_url = s._probe_macos_playback_bridge_url()

    macos_bridge_ok, macos_resolved_devices = _run_macos_device_bridge_commands(
        params=params,
        twin_uuid=twin_uuid,
        container_name=container_name,
        additional_device_mappings=macos_bridge_mappings,
        usbip_active=usbip_active,
    )
    if not macos_bridge_ok:
        driver_alert_ctx.mark_failed_and_resolve(
            f"macOS device bridge setup failed for image {image}.",
            phase="macos_bridge_failed",
        )
        return False

    if platform.system() == "Darwin" and not _macos_camera_stream_url:
        video_device_map = {
            container_device: resolved_device
            for container_device, resolved_device in macos_resolved_devices.items()
            if s._is_video_device_path(container_device)
        }
        if video_device_map:
            container_env.setdefault(
                "CYBERWAVE_EDGE_VIDEO_DEVICE_MAP",
                json.dumps(video_device_map, separators=(",", ":")),
            )
            first_resolved_video_device = next(iter(video_device_map.values()))
            if "CYBERWAVE_METADATA_VIDEO_DEVICE" not in explicit_params_env:
                container_env.setdefault(
                    "CYBERWAVE_METADATA_VIDEO_DEVICE",
                    first_resolved_video_device,
                )

            # When USB/IP handles video devices, the container will see
            # /dev/video* natively after entrypoint attachment — don't strip
            # --device params and don't rewrite paths to RTSP URLs.
            if not usbip_active:
                should_strip_video_devices = s._resolve_bool_env_var(
                    "CYBERWAVE_MACOS_STRIP_VIDEO_DEVICE_PARAMS",
                    default=True,
                )
                if should_strip_video_devices and any(
                    resolved != container_device
                    for container_device, resolved in video_device_map.items()
                ):
                    params = s._strip_video_device_mappings(params)

    # Driver services must use the same control-plane endpoint as Edge Core.
    # ``get_runtime_env_var`` preserves the operator-configured process-env ->
    # credentials precedence for staging, dev and local URLs; production is the
    # only implicit fallback, matching every Edge Core API client.
    control_plane_url = control_plane_base_url()
    for key, value in control_plane_env(environment).items():
        container_env.setdefault(key, value)

    infer_mqtt_tls(container_env, explicit_params_env)

    container_env["CYBERWAVE_EDGE_CONFIG_DIR"] = "/app/.cyberwave"

    # Inject Zenoh transport configuration so drivers that use cw.data.publish()
    # automatically pick up the correct backend and router settings.  Drivers
    # that do not use the SDK data layer simply ignore these variables.
    # Use setdefault so that any per-driver override in explicit_params_env takes
    # precedence (driver metadata can always override with -e KEY=val in params).
    zenoh_env = s.build_zenoh_env_vars(s._get_zenoh_config())
    for key, value in zenoh_env.items():
        if key not in explicit_params_env:
            container_env.setdefault(key, value)

    # On macOS, enable USB/IP passthrough when the host server is running.
    # --pid=host lets the container use nsenter to access Docker Desktop's
    # pre-installed usbip tools; CYBERWAVE_USBIP_ENABLED tells the entrypoint
    # to auto-attach devices (serial + video).
    if serial_bridge_ports:
        container_env["CYBERWAVE_SERIAL_BRIDGE_PORTS"] = ",".join(
            str(p) for p in serial_bridge_ports
        )
        logger.info(
            "macOS serial bridge for %s: %s",
            twin_uuid[:8],
            container_env["CYBERWAVE_SERIAL_BRIDGE_PORTS"],
        )

    pid_args: list[str] = []
    usbip_device_args: list[str] = []
    if usbip_active:
        pid_args = ["--pid=host"]
        container_env.setdefault("CYBERWAVE_USBIP_ENABLED", "1")
        # Attach the arm buses into the VM *before* this container is created,
        # then map the resulting nodes explicitly. Without this the nodes only
        # come into existence after Docker has already snapshotted the VM's
        # device list, so the container starts blind to its own arms. The
        # entrypoint still attaches and mirrors nodes as a second layer.
        # usbip_active is already False when a bridge is configured.
        for vm_device in _usbip_preattach_serial_devices(image=image, env=container_env):
            usbip_device_args += ["--device", f"{vm_device}:{vm_device}"]
        if usbip_device_args:
            # Tells the entrypoint to keep these imports rather than detaching
            # them as "stale" and re-attaching duplicates.
            container_env["CYBERWAVE_USBIP_PREATTACHED"] = "1"
            logger.info(
                "USB/IP pre-attached %d serial device(s) for %s: %s",
                len(usbip_device_args) // 2,
                twin_uuid[:8],
                ", ".join(usbip_device_args[1::2]),
            )
        has_video_devices = any(s._is_video_device_path(d) for d in macos_resolved_devices)
        if has_video_devices and not _macos_camera_stream_url:
            container_env.setdefault("CYBERWAVE_USBIP_VIDEO_TIMEOUT_SECS", "8")

    # When the user has configured a macOS MJPEG camera stream URL, force
    # it as the video device.  This takes priority over bridge-resolved
    # /dev/video* paths and USB/IP video passthrough (which is often
    # unreliable for high-bandwidth video).
    if _macos_camera_stream_url:
        container_env["CYBERWAVE_METADATA_VIDEO_DEVICE"] = _macos_camera_stream_url
        logger.info(
            "macOS camera stream URL override: %s (usbip_active=%s)",
            _macos_camera_stream_url,
            usbip_active,
        )
    elif platform.system() == "Darwin" and macos_bridge_mappings and not usbip_active:
        logger.warning(
            "macOS camera twin %s has no MJPEG stream URL configured. "
            "The driver container will likely fail to open /dev/video* "
            "because Docker Desktop does not expose host cameras. "
            "Run: cyberwave edge install --reconfigure-camera",
            twin_uuid[:8],
        )
        try:
            s._send_alert_for_twin(
                twin_uuid,
                "Camera not configured for macOS",
                "This camera twin has no MJPEG stream URL configured. Docker "
                "Desktop on macOS cannot pass /dev/video* devices to containers. "
                "Run 'cyberwave edge install --reconfigure-camera' to set up "
                "camera streaming.",
                "macos_camera_not_configured",
                severity="warning",
            )
        except Exception as exc:
            logger.debug("Could not send macos_camera_not_configured alert: %s", exc)

    if s._is_generic_speaker_driver_image(image):
        if _macos_audio_playback_url:
            container_env["CYBERWAVE_METADATA_AUDIO_DEVICE"] = _macos_audio_playback_url
            logger.info(
                "macOS audio playback URL override: %s",
                _macos_audio_playback_url,
            )
            playback_rate, playback_channels = s._load_audio_playback_settings()
            if (
                playback_rate is not None
                and "CYBERWAVE_METADATA_AUDIO_SAMPLE_RATE" not in explicit_params_env
            ):
                container_env.setdefault("CYBERWAVE_METADATA_AUDIO_SAMPLE_RATE", str(playback_rate))
            if (
                playback_channels is not None
                and "CYBERWAVE_METADATA_AUDIO_CHANNELS" not in explicit_params_env
            ):
                container_env.setdefault(
                    "CYBERWAVE_METADATA_AUDIO_CHANNELS", str(playback_channels)
                )
        elif (
            platform.system() == "Darwin"
            and "CYBERWAVE_METADATA_AUDIO_DEVICE" not in explicit_params_env
        ):
            logger.warning(
                "macOS speaker twin %s has no host playback sink URL configured. "
                "Docker Desktop cannot pass CoreAudio into Linux containers. "
                "Run: cyberwave edge install --reconfigure-speaker",
                twin_uuid[:8],
            )
            try:
                s._send_alert_for_twin(
                    twin_uuid,
                    "Speaker not configured for macOS",
                    "This speaker twin has no host PCM playback URL. On macOS, "
                    "run 'cyberwave edge install --reconfigure-speaker' to start "
                    "the HTTP playback sink, then restart edge-core.",
                    "macos_speaker_not_configured",
                    severity="warning",
                )
            except Exception as exc:
                logger.debug("Could not send macos_speaker_not_configured alert: %s", exc)
    elif _macos_audio_stream_url:
        container_env["CYBERWAVE_METADATA_AUDIO_DEVICE"] = _macos_audio_stream_url
        logger.info(
            "macOS audio stream URL override: %s",
            _macos_audio_stream_url,
        )
        bridge_rate, bridge_channels = s._load_audio_stream_capture_settings()
        if (
            bridge_rate is not None
            and "CYBERWAVE_METADATA_AUDIO_SAMPLE_RATE" not in explicit_params_env
        ):
            container_env.setdefault("CYBERWAVE_METADATA_AUDIO_SAMPLE_RATE", str(bridge_rate))
        if (
            bridge_channels is not None
            and "CYBERWAVE_METADATA_AUDIO_CHANNELS" not in explicit_params_env
        ):
            container_env.setdefault("CYBERWAVE_METADATA_AUDIO_CHANNELS", str(bridge_channels))
    elif (
        platform.system() == "Darwin"
        and s._is_generic_microphone_driver_image(image)
        and "CYBERWAVE_METADATA_AUDIO_DEVICE" not in explicit_params_env
    ):
        logger.warning(
            "macOS microphone twin %s has no host audio bridge URL configured. "
            "Docker Desktop cannot pass CoreAudio into Linux containers. "
            "Run: cyberwave edge install --reconfigure-microphone",
            twin_uuid[:8],
        )
        try:
            s._send_alert_for_twin(
                twin_uuid,
                "Microphone not configured for macOS",
                "This microphone twin has no host PCM stream URL. On macOS, "
                "run 'cyberwave edge install --reconfigure-microphone' to start "
                "the ffmpeg audio bridge, then restart edge-core.",
                "macos_microphone_not_configured",
                severity="warning",
            )
        except Exception as exc:
            logger.debug("Could not send macos_microphone_not_configured alert: %s", exc)

    if service_env:
        container_env.update(service_env)

    # Last word on credentials: nothing merged above may carry the edge token
    # into a container that runs on a scoped one.
    driver_credentials.apply_to_container(container_env, driver_credential, token)

    # Control-plane routing is owned by Edge Core, not by asset metadata.  In
    # particular, old multi-service metadata can contain a production URL; it
    # must not redirect a staging/dev/local Edge Core back to production.  Keep
    # the legacy alias in sync for services that have not migrated to BASE_URL.
    container_env["CYBERWAVE_BASE_URL"] = control_plane_url
    container_env["CYBERWAVE_API_URL"] = control_plane_url

    params = s._ensure_linux_camera_docker_params(
        image,
        params,
        {**host_env, **explicit_params_env, **container_env}.get("CYBERWAVE_METADATA_VIDEO_DEVICE"),
    )

    env_vars: List[str] = []
    for key, value in container_env.items():
        env_vars += ["-e", f"{key}={value}"]

    twin_json_file = s.CONFIG_DIR / f"{twin_uuid}.json"
    if twin_json_file.is_file():
        env_vars += ["-v", f"{twin_json_file}:/app/{twin_uuid}.json"]
        env_vars += ["-e", f"CYBERWAVE_TWIN_JSON_FILE=/app/{twin_uuid}.json"]
    # Mount the edge config directory read-only so driver containers cannot
    # tamper with credentials.json or other sensitive config files.
    env_vars += ["-v", f"{s.CONFIG_DIR}:/app/.cyberwave:ro"]
    if driver_credential.scoped:
        # The read-only mount above would otherwise still expose the edge
        # token (credentials.json) and every twin's cached driver token.
        try:
            env_vars += driver_credentials.mask_mount_args(s.CONFIG_DIR)
        except OSError as exc:
            # Fail closed: this driver runs scoped (it opted in, or the operator
            # asked for scoped tokens), and a scoped container that can still
            # read the edge token is not least privilege. Legacy drivers never
            # reach this branch.
            return _refuse(
                "driver_token_mask_failed",
                f"Could not hide the edge credentials from the driver: {exc}",
            )
    # SO101 drivers need write access to so101_lib/ for calibrations and URDF
    # downloads.  Mount that subdirectory read-write as an overlay.
    so101_lib_dir = s.CONFIG_DIR / "so101_lib"
    if so101_lib_dir.is_dir() or "so101" in image.lower():
        so101_lib_dir.mkdir(parents=True, exist_ok=True)
        env_vars += ["-v", f"{so101_lib_dir}:/app/.cyberwave/so101_lib"]

    network_args = s._build_driver_network_args(params)

    gpu_args: list[str] = []
    if prefer_gpu and platform.system() == "Linux":
        from .docker_helpers import (
            docker_has_nvidia_default_runtime,
            docker_has_nvidia_runtime,
            docker_image_env,
        )

        runtime_available = docker_has_nvidia_runtime()
        default_runtime = runtime_available and docker_has_nvidia_default_runtime()
        # Only a runc-default host needs the image ENV; skip the inspect otherwise.
        gpu_capable = (
            runtime_available
            and not default_runtime
            and container_requests_nvidia_gpu(
                {
                    **docker_image_env(image),
                    **host_env,
                    **explicit_params_env,
                    **container_env,
                }
            )
        )
        gpu_args = driver_gpu_args(
            runtime_available=runtime_available,
            default_runtime=default_runtime,
            gpu_capable=gpu_capable,
            gpu_spec=gpu_spec,
        )
        if gpu_args:
            logger.info("NVIDIA runtime enabled for %s (%s)", container_name, " ".join(gpu_args))
        elif runtime_available:
            logger.info(
                "NVIDIA runtime is available but not the Docker default and %s does not "
                "set NVIDIA_VISIBLE_DEVICES; starting it on the default runtime",
                container_name,
            )
        else:
            logger.warning("prefer_gpu is set for %s but no NVIDIA runtime found", container_name)

    # De-duplicate environment variables across driver-metadata ``params`` and
    # edge-injected ``env_vars``. Driver metadata sometimes hardcodes connection
    # vars (e.g. CYBERWAVE_BASE_URL / CYBERWAVE_MQTT_HOST / CYBERWAVE_MQTT_PORT)
    # that edge-core already sets with the environment-correct values. Emitting
    # both leaves two ``-e`` for the same key: docker uses the last (edge-injected)
    # value, but the duplicate is confusing and a driver's startup banner can read
    # the stale one. Collapse to exactly one ``-e`` per key, edge-injected wins
    # (identical to docker's existing last-wins behavior — no runtime change).
    def _split_env(tokens: list[str]) -> tuple[list[str], dict[str, str]]:
        passthrough: list[str] = []
        env: dict[str, str] = {}
        i = 0
        while i < len(tokens):
            if tokens[i] == "-e" and i + 1 < len(tokens):
                env[tokens[i + 1].split("=", 1)[0]] = tokens[i + 1]
                i += 2
            else:
                passthrough.append(tokens[i])
                i += 1
        return passthrough, env

    params_pass, params_env = _split_env(params)
    envvars_pass, injected_env = _split_env(env_vars)
    merged_env = {**params_env, **injected_env}  # edge-injected value wins
    env_flags: list[str] = []
    for kv in merged_env.values():
        env_flags += ["-e", kv]

    # build_log_args defers to anything the driver's own params already pin.
    log_args = build_log_args(params_pass)

    label_args: list[str] = []
    if min_restart_interval_s:
        label_args = ["--label", f"{MIN_RESTART_INTERVAL_LABEL}={min_restart_interval_s}"]

    # The argv and the spec-hash label come from this one spec, so every flag
    # passed to Docker is covered by the hash (see container_spec).
    run_spec = DockerRunSpec(
        options=(
            "--detach",
            "--init",
            "--stop-timeout",
            str(stop_timeout_s),
            "--restart",
            restart,
            *(["--privileged"] if privileged else []),
            *log_args,
            *gpu_args,
            *pid_args,
            *usbip_device_args,
            *network_args,
            *label_args,
            *env_file_args,
            "--name",
            container_name,
            *params_pass,
            *envvars_pass,
            *env_flags,
        ),
        image=image,
        command=tuple(command or ()),
        extra_networks=tuple(extra_networks or ()),
        image_id=docker_image_id(image),
    )
    cmd = run_spec.run_argv(twin_uuid=twin_uuid, service=service_name)
    if logger.isEnabledFor(logging.DEBUG):
        debug_env_vars: list[str] = []
        for index, item in enumerate(env_vars):
            if item != "-e" or index + 1 >= len(env_vars):
                continue
            key, sep, value = env_vars[index + 1].partition("=")
            if sep and key == "CYBERWAVE_API_KEY":
                value = f"{value[:6]}…{value[-4:]}" if len(value) > 12 else "***"
            debug_env_vars.append(f"{key}{sep}{value}" if sep else env_vars[index + 1])

        debug_cmd = [
            (
                f"CYBERWAVE_API_KEY={arg.split('=', 1)[1][:6]}…{arg.split('=', 1)[1][-4:]}"
                if arg.startswith("CYBERWAVE_API_KEY=") and len(arg.split("=", 1)[1]) > 12
                else "CYBERWAVE_API_KEY=***"
                if arg.startswith("CYBERWAVE_API_KEY=")
                else arg
            )
            for arg in cmd
        ]
        logger.debug(
            "Docker run debug inputs for %s: image=%s params=%s env_vars=%s",
            container_name,
            image,
            params,
            debug_env_vars,
        )
        logger.debug("Docker run command args for %s: %s", container_name, debug_cmd)
    logger.info("Starting docker container %s from image %s", container_name, image)

    from .docker_launch import launch_detached_container

    def _on_container_created() -> None:
        s._CONTAINER_TWIN_MAP[container_name] = twin_uuid
        driver_alert_ctx.update_metadata({"phase": "container_created"}, force=True)

    def _on_running() -> None:
        driver_alert_ctx.update_metadata({"phase": "container_running"}, force=True)
        driver_alert_ctx.resolve()

    def _on_failure(description: str, phase: str) -> None:
        driver_alert_ctx.mark_failed_and_resolve(description, phase=phase)

    def _on_removed() -> None:
        # The container was force-removed; drop the map entry registered in
        # _on_container_created so no stale name lingers for reconcile/shutdown.
        s._CONTAINER_TWIN_MAP.pop(container_name, None)

    def _stream_logs() -> None:
        s._stream_container_logs(container_name, twin_uuid=twin_uuid, token=token)

    return launch_detached_container(
        container_name=container_name,
        run_argv=cmd,
        get_runtime_env_var=s.get_runtime_env_var,
        on_container_created=_on_container_created,
        extra_networks=run_spec.extra_networks,
        on_running=_on_running,
        on_failure=_on_failure,
        stream_logs=_stream_logs,
        on_removed=_on_removed,
    )
