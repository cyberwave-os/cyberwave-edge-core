"""Internal Docker CLI helpers shared between driver and worker container management.

These functions are implementation plumbing — not user-facing. They wrap raw
``subprocess.run(["docker", ...])`` calls so that startup.py and worker_manager.py
don't duplicate Docker subprocess logic.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import shutil
import subprocess
import time
from collections.abc import Collection
from datetime import datetime
from typing import Any, Optional

from .container_spec import CLOUD_NODE_LABEL, WORKLOAD_LABEL

logger = logging.getLogger(__name__)

# Every driver container Edge Core creates is named from this prefix plus the
# twin's first 8 uuid characters, and a service suffix for a multi-service
# driver. It lives here, at the bottom of the dependency graph, because it is
# not one module's private convention: driver_launcher MINTS these names,
# utils.DriverStartingAlertContext reports on them, startup's reconcilers
# enumerate them, and `_wait_for_dependency_health` FINDS a container another
# module created by rebuilding its name. That last one is why a shared builder
# matters rather than being tidiness: when the health gate's name and the
# launcher's name disagree, `docker inspect` simply misses, the gate reports
# "not inspectable" and returns True, and `depends_on: service_healthy`
# degrades to no gating at all -- silently, which is the CYB-3442 failure mode
# it exists to prevent. Four hand-written copies of one f-string had to agree
# for that not to happen.
DRIVER_CONTAINER_PREFIX = "cyberwave-driver-"

# Marks a driver with a restart floor: its exited container holds the
# ``State.FinishedAt`` the floor is measured from, so it is never pruned or
# ``rm -f``'d.
MIN_RESTART_INTERVAL_LABEL = "cyberwave.min_restart_interval_s"


def driver_container_name(twin_uuid: str, service_name: str | None = None) -> str:
    """Container name for a twin's driver, or for one service of a multi-service driver."""
    base = f"{DRIVER_CONTAINER_PREFIX}{twin_uuid[:8]}"
    return f"{base}-{service_name}" if service_name else base


def build_user_args() -> list[str]:
    """Return ``--user uid:gid`` flags on Linux so container writes match the host user.

    On macOS, Docker Desktop transparently maps UIDs, so no flags are needed.
    """
    if platform.system() != "Linux":
        return []
    return ["--user", f"{os.getuid()}:{os.getgid()}"]


def docker_available() -> bool:
    """Return True when the ``docker`` binary is in PATH."""
    return shutil.which("docker") is not None


def docker_rm(container_name: str, *, timeout: int = 30) -> bool:
    """Force-remove a container and its anonymous volumes.

    ``-v`` only reaps volumes Docker created implicitly from an image's
    ``VOLUME`` directive — never named volumes or bind mounts. Without it,
    recreating such a container orphans a directory no prune reclaims. Our own
    images declare none, but third-party ones (eclipse/zenoh, worker) may.

    No state is lost: a recreate is ``rm`` + ``create``, and ``create`` mints a
    fresh anonymous volume rather than reattaching the old one, so the previous
    behaviour leaked the directory rather than preserving it.

    Returns True on success (including not-found).
    """
    if not docker_available():
        return False
    try:
        subprocess.run(
            ["docker", "rm", "-f", "-v", container_name],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return True
    except subprocess.CalledProcessError:
        return True
    except (subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("Failed to remove container %s: %s", container_name, exc)
        return False


def docker_stop(container_name: str, *, timeout: int = 30) -> bool:
    """Stop a container gracefully. Allow two seconds to confirm a timed-out stop."""
    if not docker_available():
        return False
    try:
        subprocess.run(
            ["docker", "stop", container_name],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return True
    except subprocess.CalledProcessError:
        return True
    except subprocess.TimeoutExpired:
        # Docker can finish the stop after its CLI has lost the reply. Wait for
        # the daemon to confirm exit before the worker records a deliberate stop.
        try:
            result = subprocess.run(
                ["docker", "wait", container_name],
                check=True,
                capture_output=True,
                text=True,
                timeout=2,
            )
        except (subprocess.SubprocessError, OSError) as exc:
            logger.warning("Could not confirm stop of container %s: %s", container_name, exc)
            return False
        return result.stdout.strip().isdigit()
    except OSError as exc:
        logger.warning("Failed to stop container %s: %s", container_name, exc)
        return False


def docker_inspect(container_name: str) -> Optional[dict[str, Any]]:
    """Return the first element of ``docker inspect`` output, or None."""
    if not docker_available():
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
    data = payload[0]
    return data if isinstance(data, dict) else None


def docker_inspect_containers(
    container_names: Collection[str],
) -> Optional[dict[str, dict[str, Any]]]:
    """Best-effort snapshots by name, including stopped containers, in one call.

    Keep partial output when a listed container vanishes during the inspect.
    Omitted names are not proof of absence; this helper is for health reporting.
    """
    names = set(container_names)
    if not names:
        return {}
    if not docker_available():
        return None
    try:
        result = subprocess.run(
            ["docker", "inspect", *sorted(names)],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        payload = json.loads(result.stdout or "[]")
    except (subprocess.SubprocessError, OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to inspect %d containers: %s", len(names), exc)
        return None
    if not isinstance(payload, list):
        return None
    snapshots = {}
    for entry in payload:
        if not isinstance(entry, dict) or not isinstance(entry.get("Name"), str):
            continue
        name = entry["Name"].removeprefix("/")
        if name in names:
            snapshots[name] = entry
    return snapshots if snapshots or result.returncode == 0 else None


def docker_container_exists(container_name: str) -> Optional[bool]:
    """Whether an exact container name exists in any state; None on Docker errors.

    Unlike ``docker_inspect``, a successful empty list proves absence. Filtering
    by name also finds legacy containers without Cyberwave labels.
    """
    if not docker_available():
        return None
    try:
        result = subprocess.run(
            [
                "docker",
                "ps",
                "-a",
                "--format",
                "{{.Names}}",
                "--filter",
                f"name=^/{re.escape(container_name)}$",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("Could not check existence of container %s: %s", container_name, exc)
        return None
    return container_name in {line.strip() for line in result.stdout.splitlines() if line.strip()}


def docker_image_exists_locally(image: str) -> bool:
    """Return True when Docker has *image* cached locally."""
    if not docker_available():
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


def docker_image_id(image: str, *, timeout: int = 10) -> Optional[str]:
    """Return the local image ID (``sha256:...``) of *image*, or None when unknown.

    Best effort and never raises: it only feeds the container spec-hash label,
    so a failed lookup must not block a launch.
    """
    if not docker_available():
        return None
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    stdout = proc.stdout
    if proc.returncode != 0 or not isinstance(stdout, str):
        return None
    image_id = stdout.strip()
    return image_id if image_id.startswith("sha256:") else None


def docker_image_env(image: str) -> dict[str, str]:
    """The ``ENV`` baked into the local *image*; empty when it is not local or unreadable."""
    if not docker_available():
        return {}
    try:
        result = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{json .Config.Env}}", image],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        entries = json.loads(result.stdout or "null")
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        OSError,
        json.JSONDecodeError,
    ):
        return {}
    return container_env_of({"Config": {"Env": entries}})


def docker_inspect_running_containers() -> Optional[list[dict[str, Any]]]:
    """``docker inspect`` of every running container; None (not []) if docker could not say."""
    if not docker_available():
        return None
    try:
        listed = subprocess.run(
            ["docker", "ps", "--quiet", "--no-trunc"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("Failed to list running containers: %s", exc)
        return None
    ids = listed.stdout.split()
    if not ids:
        return []
    try:
        # No check=True: an ID that vanished makes ``docker inspect`` exit 1
        # while it still prints the rest.
        result = subprocess.run(
            ["docker", "inspect", *ids],
            capture_output=True,
            text=True,
            timeout=20,
        )
        payload = json.loads(result.stdout or "[]")
    except (subprocess.TimeoutExpired, OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to inspect running containers: %s", exc)
        return None
    if not isinstance(payload, list):
        return None
    return [entry for entry in payload if isinstance(entry, dict)]


def container_env_of(inspect: Optional[dict[str, Any]]) -> dict[str, str]:
    """``Config.Env`` of a ``docker inspect`` payload as a dict (last entry wins, as in docker)."""
    config = inspect.get("Config") if isinstance(inspect, dict) else None
    entries = config.get("Env") if isinstance(config, dict) else None
    env: dict[str, str] = {}
    for entry in entries if isinstance(entries, list) else ():
        if isinstance(entry, str):
            key, sep, value = entry.partition("=")
            if sep and key:
                env[key] = value
    return env


def container_status_of(inspect: Optional[dict[str, Any]]) -> str:
    """Read the status out of an already-fetched ``docker inspect`` payload.

    Split out of :func:`docker_container_status` so a caller that needs more
    than one ``State`` field can inspect once and share the result rather than
    paying a second subprocess for it.
    """
    if inspect is None:
        return "none"
    state = inspect.get("State")
    if not isinstance(state, dict):
        return "unknown"
    return str(state.get("Status", "unknown")).lower()


def docker_container_status(container_name: str) -> str:
    """Return the container status string (e.g. 'running', 'exited', 'none')."""
    return container_status_of(docker_inspect(container_name))


# Docker renders timestamps as RFC 3339 with nine fractional digits, e.g.
# ``2026-09-08T14:22:44.233126554Z``.
_DOCKER_TIMESTAMP = re.compile(
    r"^(?P<stamp>\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}:\d{2})"
    r"(?:\.(?P<frac>\d+))?"
    r"(?P<offset>[Zz]|[+-]\d{2}:?\d{2})$"
)


def parse_docker_timestamp_ns(raw: str) -> Optional[int]:
    """Parse a ``docker inspect`` timestamp into integer nanoseconds.

    Integer nanoseconds rather than a ``datetime`` or a float because callers
    compare the result against filesystem ``st_mtime_ns``, and both
    alternatives lose precision in the one direction that matters: a float has
    no bits left for nanoseconds at epoch magnitude, and ``datetime``
    truncates to microseconds. Either can make one side of that comparison
    look older than it really is.

    Returns None for anything not confidently parseable, which includes
    docker's ``0001-01-01T00:00:00Z`` placeholder for a container that has
    never run. Callers are expected to treat None as "unknown", not as zero.
    """
    if not raw or raw.startswith("0001-01-01"):
        return None
    match = _DOCKER_TIMESTAMP.match(raw.strip())
    if match is None:
        return None
    offset = match.group("offset")
    if offset in ("Z", "z"):
        offset = "+00:00"
    elif ":" not in offset:
        # ``fromisoformat`` wants ``+01:00``, not ``+0100``, on 3.10.
        offset = f"{offset[:3]}:{offset[3:]}"
    try:
        whole = datetime.fromisoformat(f"{match.group('stamp')}{offset}")
    except ValueError:
        return None
    frac = (match.group("frac") or "")[:9].ljust(9, "0")
    return int(whole.timestamp()) * 1_000_000_000 + int(frac)


def docker_ps_by_prefix(
    prefix: str, *, include_stopped: bool = False, fmt: str = "{{.Names}}"
) -> list[str]:
    """Return one ``docker ps`` line per container whose name starts with *prefix*.

    Each line is *fmt* rendered for that container (``--format``), stripped;
    the default yields container names. Use tab-separated columns to read
    more than one field, e.g. ``"{{.Names}}\t{{.Status}}"``; put a column that
    is never empty first, since stripping drops empty columns at either end.
    """
    if not docker_available():
        return []

    command = ["docker", "ps"]
    if include_stopped:
        command.append("-a")
    command.extend(
        [
            "--format",
            fmt,
            "--filter",
            f"name=^{prefix}",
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
        return [line.strip() for line in result.stdout.splitlines() if line.strip()]
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("Failed to list containers with prefix %r: %s", prefix, exc)
        return []


def group_gid(group_name: str) -> Optional[int]:
    """Return the numeric GID for *group_name* on the host, or None when absent.

    Used to derive the ``--group-add <gid>`` flag for ``docker run`` when a
    host hardware accelerator's device node is restricted to a specific Unix
    group (e.g. older HailoRT installs use ``hailo`` as the device group; v4.20+
    instead ships ``/dev/hailo0`` with 0666 permissions and no group, so the
    flag is unnecessary on those systems and this helper returns None).

    Linux-only. On other platforms — and when the ``grp`` module is unavailable
    (CPython on Windows builds) — this returns None so callers can skip the
    group-add step unconditionally.
    """
    if platform.system() != "Linux":
        return None
    try:
        import grp  # noqa: PLC0415
    except ImportError:
        return None
    try:
        return int(grp.getgrnam(group_name).gr_gid)
    except KeyError:
        return None


def docker_has_nvidia_runtime() -> bool:
    """Return True when the NVIDIA container runtime is available on this host."""
    if not docker_available():
        return False
    try:
        result = subprocess.run(
            ["docker", "info", "--format", "{{json .Runtimes}}"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        runtimes_json = result.stdout.strip()
        if not runtimes_json:
            return False
        runtimes = json.loads(runtimes_json)
        return isinstance(runtimes, dict) and "nvidia" in runtimes
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        OSError,
        json.JSONDecodeError,
    ):
        return False


def docker_has_nvidia_default_runtime() -> bool:
    """Return True when ``/etc/docker/daemon.json`` uses nvidia as the default runtime.

    Even if NVIDIA runtime is available (``docker_has_nvidia_runtime()``),
    ``--gpus all`` is only reliable when nvidia is the *default* runtime
    configured in the Docker daemon.
    """
    if platform.system() != "Linux":
        return False
    try:
        with open("/etc/docker/daemon.json", encoding="utf-8") as fh:
            daemon_cfg = json.load(fh)
        return daemon_cfg.get("default-runtime") == "nvidia"
    except (OSError, json.JSONDecodeError, TypeError):
        return False


def docker_names_with_label(label: str) -> Optional[set[str]]:
    """Names of all containers (any state) carrying *label*; None (not empty) on error."""
    if not docker_available():
        return None
    try:
        result = subprocess.run(
            ["docker", "ps", "-a", "--format", "{{.Names}}", "--filter", f"label={label}"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("Failed to list containers labelled %r: %s", label, exc)
        return None
    return {line.strip() for line in result.stdout.splitlines() if line.strip()}


def docker_prune_stopped_cyberwave_containers(
    prefix: str = "cyberwave",
    *,
    keep_label: str | None = None,
    keep_names: Collection[str] = (),
) -> int:
    """Remove all stopped containers whose name starts with *prefix*.

    Containers carrying *keep_label* are kept; if they cannot be listed, nothing is pruned.
    Containers named in *keep_names* are kept too.

    Returns the number of containers successfully removed.
    """
    if not docker_available():
        return 0

    stopped = docker_ps_by_prefix(prefix, include_stopped=True)
    running = set(docker_ps_by_prefix(prefix, include_stopped=False))
    to_remove = [name for name in stopped if name not in running and name not in keep_names]
    if keep_label and to_remove:
        kept = docker_names_with_label(keep_label)
        if kept is None:
            return 0
        to_remove = [name for name in to_remove if name not in kept]

    if not to_remove:
        logger.debug("No stopped cyberwave containers to prune")
        return 0

    removed = 0
    for name in to_remove:
        if docker_rm(name):
            removed += 1
            logger.debug("Pruned stopped container: %s", name)
        else:
            logger.warning("Failed to prune stopped container: %s", name)

    logger.info("Pruned %d/%d stopped cyberwave container(s)", removed, len(to_remove))
    return removed


def docker_reap_workload_containers(
    cloud_node_id: str, live_workloads: Collection[str], *, grace_s: int = 15
) -> list[str]:
    """Stop and remove *cloud_node_id*'s containers whose workload is not live.

    Only containers carrying both :func:`container_spec.workload_labels` are
    candidates. Returns the names removed; a Docker error is logged and leaves
    the containers in place.
    """
    if not cloud_node_id or not docker_available():
        return []
    try:
        result = subprocess.run(
            [
                "docker",
                "ps",
                "-a",
                "--filter",
                f"label={CLOUD_NODE_LABEL}={cloud_node_id}",
                "--format",
                f'{{{{.Names}}}}\t{{{{.Label "{WORKLOAD_LABEL}"}}}}',
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("Failed to list workload containers of node %s: %s", cloud_node_id, exc)
        return []

    live = set(live_workloads)
    orphans: list[str] = []
    for line in result.stdout.splitlines():
        name, _, workload = line.strip().partition("\t")
        if name and workload and workload not in live:
            orphans.append(name)
    if not orphans:
        return []

    logger.warning("Reaping containers of finished workloads: %s", " ".join(orphans))
    try:
        subprocess.run(
            ["docker", "stop", "--time", str(grace_s), *orphans],
            capture_output=True,
            text=True,
            timeout=grace_s + 30,
        )
        # A --rm container is gone, or going, once stopped.
        removed = subprocess.run(
            ["docker", "rm", "-f", "-v", *orphans],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("Failed to reap workload containers %s: %s", " ".join(orphans), exc)
        return []
    errors = [
        line
        for line in removed.stderr.splitlines()
        if "No such container" not in line and "already in progress" not in line
    ]
    if removed.returncode != 0 and errors:
        logger.warning("Failed to reap workload containers %s: %s", " ".join(orphans), errors)
        return []
    return orphans


def docker_prune_unused_images(*, keep: Collection[str] = ()) -> bool:
    """Remove the Docker images nothing needs; True when the cleanup could run.

    Images named in *keep* (an image ID or reference) are kept as well.

    Images a staged driver update will start, images pulled in the last two hours,
    images any container uses and images created in the last two hours are kept. That is
    never more than ``docker image prune --all --filter until=2h`` removed, but unlike
    it, an image that was pulled long after it was built is not removed from under a
    staged update. See :mod:`image_gc`.
    """
    if not docker_available():
        return False
    from .image_gc import gc_driver_images

    return gc_driver_images(keep=keep)


# Docker 23.0 narrowed bare ``docker volume prune`` to anonymous volumes and
# moved the sweep-everything behaviour behind ``--all``.
ANONYMOUS_ONLY_VOLUME_PRUNE_MIN_VERSION = (23, 0)

# Cached on success only. Edge Core can come up before dockerd, and caching
# that miss would disable volume pruning for the whole process lifetime.
_docker_server_version: Optional[tuple[int, int]] = None


def docker_server_version() -> Optional[tuple[int, int]]:
    """Return the daemon's ``(major, minor)`` version, or None if unknown.

    None covers daemon-down and unparseable output alike; callers must read it
    as "assume the older, more destructive semantics".
    """
    global _docker_server_version
    if _docker_server_version is not None:
        return _docker_server_version

    resolved: Optional[tuple[int, int]] = None
    if docker_available():
        try:
            result = subprocess.run(
                ["docker", "version", "--format", "{{.Server.Version}}"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            raw = result.stdout.strip()
            if result.returncode == 0 and raw:
                parts = raw.split("-", 1)[0].split(".")
                resolved = (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)
        except (subprocess.TimeoutExpired, OSError, ValueError, IndexError) as exc:
            logger.debug("Could not determine Docker server version: %s", exc)

    if resolved is not None:
        _docker_server_version = resolved
    return resolved


def volume_prune_is_anonymous_only() -> bool:
    """Return True when bare ``docker volume prune`` spares named volumes.

    Older daemons remove *every* unused volume on the host, including other
    workloads' named ones — too high a price for reclaiming our own logs. The
    distro ``docker.io`` package still ships 20.10. Unknown counts as old.
    """
    version = docker_server_version()
    return version is not None and version >= ANONYMOUS_ONLY_VOLUME_PRUNE_MIN_VERSION


def docker_prune_dangling_volumes() -> bool:
    """Remove anonymous volumes no container references.

    Omitting ``--all`` keeps named volumes, but only on new enough daemons, so
    :func:`volume_prune_is_anonymous_only` gates the call. No ``until`` filter,
    unlike :func:`docker_prune_unused_images`: the daemon rejects it here, and
    ``docker create`` attaches volumes before start, so a mid-recreate
    container is never a candidate anyway.

    Returns True on success. A version-gated skip is not a failure.
    """
    if not docker_available():
        return False
    if not volume_prune_is_anonymous_only():
        logger.debug(
            "Skipping volume prune: Docker %s predates the anonymous-only default "
            "(>= %d.%d), so a bare prune would also delete named volumes",
            docker_server_version() or "version unknown",
            *ANONYMOUS_ONLY_VOLUME_PRUNE_MIN_VERSION,
        )
        return True
    try:
        subprocess.run(
            ["docker", "volume", "prune", "--force"],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        logger.info("Docker dangling volume prune completed")
        return True
    except subprocess.CalledProcessError as exc:
        logger.warning("Docker volume prune failed: %s", exc)
        return False
    except (subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("Docker volume prune error: %s", exc)
        return False


def docker_prune_navigation_bundle_volumes(
    *,
    protected_volumes: Collection[str] = (),
    min_age_seconds: float = 300.0,
) -> bool:
    """Best-effort removal of unused driver-owned navigation bundles.

    Bundle volumes are named, so the deliberately anonymous-only generic prune
    above cannot reclaim them. Docker refuses to remove volumes referenced by
    containers. The protection set preserves bundles cached for a restart,
    while the age floor closes the gap between materialization and container
    creation across independent Edge Core / simulator processes.
    """
    if not docker_available():
        return False
    try:
        listed = subprocess.run(
            [
                "docker",
                "volume",
                "ls",
                "-q",
                "--filter",
                "label=io.cyberwave.navigation.bundle=1",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        logger.warning("Failed to list navigation bundle volumes: %s", exc)
        return False

    protected = set(protected_volumes)
    for volume in listed.stdout.split():
        if volume in protected:
            logger.debug("Keeping cached navigation bundle volume %s", volume)
            continue

        try:
            inspected = subprocess.run(
                [
                    "docker",
                    "volume",
                    "inspect",
                    "--format",
                    '{{ index .Labels "io.cyberwave.navigation.created-at" }}',
                    volume,
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
            created_at = float(inspected.stdout.strip())
        except (ValueError, subprocess.CalledProcessError):
            created_at = 0.0
        except (subprocess.TimeoutExpired, OSError) as exc:
            logger.warning("Failed to inspect navigation bundle volume %s: %s", volume, exc)
            continue

        if created_at and time.time() - created_at < min_age_seconds:
            logger.debug("Keeping newly-created navigation bundle volume %s", volume)
            continue

        try:
            subprocess.run(
                ["docker", "volume", "rm", volume],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
            logger.info("Removed unused navigation bundle volume %s", volume)
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or "").strip()
            if "in use" in detail.lower():
                logger.debug("Keeping navigation bundle volume %s because it is in use", volume)
            else:
                logger.warning(
                    "Failed to remove navigation bundle volume %s: %s",
                    volume,
                    detail or exc,
                )
        except (subprocess.TimeoutExpired, OSError) as exc:
            logger.warning("Failed to remove navigation bundle volume %s: %s", volume, exc)
    return True


def backing_device_for(path: str) -> Optional[str]:
    """Return the block device backing *path*, via the longest mountpoint match.

    Matching on ``/`` alone misattributes any path on a separate mount — e.g. a
    Docker data root relocated to an external SSD.
    """
    if platform.system() != "Linux":
        return None
    target = os.path.realpath(path)
    best_device: Optional[str] = None
    best_len = -1
    try:
        with open("/proc/mounts", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 2:
                    continue
                device, mountpoint = parts[0], parts[1]
                if target == mountpoint or target.startswith(mountpoint.rstrip("/") + "/"):
                    if len(mountpoint) > best_len:
                        best_device, best_len = device, len(mountpoint)
    except OSError:
        return None
    return best_device


def is_sd_card_path(path: str) -> bool:
    """Return True when *path* lives on an SD card (``mmcblk`` device).

    Lets callers avoid disk I/O that accelerates flash wear.
    """
    device = backing_device_for(path)
    return device is not None and "mmcblk" in device


def is_sd_card_root() -> bool:
    """Return True when the root filesystem is on an SD card.

    Prefer :func:`is_sd_card_path` — wear and free space are per-filesystem.
    """
    return is_sd_card_path("/")


# Cached: the data root cannot move under a running dockerd, and callers hit
# this every reconcile cycle.
_docker_data_root: Optional[str] = None


def docker_data_root() -> str:
    """Return the directory Docker stores images, containers and volumes in.

    This — not ``/`` — is the filesystem that fills and that prune I/O wears.
    Resolved from ``docker info``, then ``data-root`` in
    ``/etc/docker/daemon.json``, then ``/var/lib/docker``, then ``/``.
    """
    global _docker_data_root
    if _docker_data_root is not None:
        return _docker_data_root

    resolved: Optional[str] = None
    if docker_available():
        try:
            result = subprocess.run(
                ["docker", "info", "--format", "{{.DockerRootDir}}"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            candidate = result.stdout.strip()
            if result.returncode == 0 and candidate:
                resolved = candidate
        except (subprocess.TimeoutExpired, OSError) as exc:
            logger.debug("Could not read Docker data root from `docker info`: %s", exc)

    if resolved is None:
        try:
            with open("/etc/docker/daemon.json", encoding="utf-8") as fh:
                candidate = json.load(fh).get("data-root")
            if isinstance(candidate, str) and candidate.strip():
                resolved = candidate.strip()
        except (OSError, json.JSONDecodeError, AttributeError):
            pass

    if resolved is None:
        resolved = "/var/lib/docker"
    if not os.path.isdir(resolved):
        resolved = "/"

    _docker_data_root = resolved
    logger.debug("Resolved Docker data root to %s", resolved)
    return resolved


def docker_logs_follow(container_name: str) -> Optional[subprocess.Popen]:  # type: ignore[type-arg]
    """Start a ``docker logs -f`` process and return its Popen handle."""
    if not docker_available():
        return None
    try:
        process = subprocess.Popen(
            ["docker", "logs", "-f", "--tail", "50", container_name],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return process
    except OSError as exc:
        logger.warning("Failed to start log streaming for %s: %s", container_name, exc)
        return None
