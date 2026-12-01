"""Driver image selection based on platform and child asset registry IDs.

Extracted from startup.py — picks the best driver image and docker params
from the asset metadata ``drivers`` dict, considering the current OS/arch
and any child-twin registry overrides.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import os
import platform
import re
import secrets
import shlex
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_NV_TEGRA_RELEASE = Path("/etc/nv_tegra_release")

# JetPack 7 (L4T r38) is the floor for our ``-jetson`` images: their torch
# wheels come from the Jetson AI Lab ``cu129`` bucket and need a CUDA driver
# newer than JetPack 6 (r36) ships.
MIN_JETSON_L4T_MAJOR = 38

# Header line, e.g. ``# R36 (release), REVISION: 4.7, GCID: 42132812, ...``
_L4T_RELEASE_RE = re.compile(r"R(\d+)\s*\(release\)", re.IGNORECASE)

_jetson_detected: Optional[bool] = None
_l4t_major: Optional[int] = None
_l4t_major_probed = False


def is_jetson() -> bool:
    """Detect NVIDIA Jetson hardware via ``/etc/nv_tegra_release``.

    Hardware only; :func:`jetson_accelerator_supported` answers whether the
    L4T release on it can run our GPU images.

    Also honours the ``CYBERWAVE_PLATFORM_VARIANT=jetson`` env override.
    """
    global _jetson_detected
    if _jetson_detected is not None:
        return _jetson_detected

    override = os.environ.get("CYBERWAVE_PLATFORM_VARIANT", "").strip().lower()
    if override == "jetson":
        _jetson_detected = True
        return True

    _jetson_detected = _NV_TEGRA_RELEASE.exists()
    return _jetson_detected


def jetson_l4t_major() -> Optional[int]:
    """Return the L4T major release: 36 for JetPack 6, 38/39 for JetPack 7.

    ``None`` when the file is absent or its header carries no release — that
    means "unknown", not "unsupported".
    """
    global _l4t_major, _l4t_major_probed
    if _l4t_major_probed:
        return _l4t_major

    _l4t_major_probed = True
    try:
        with _NV_TEGRA_RELEASE.open(encoding="utf-8", errors="replace") as handle:
            header = handle.readline()
    except OSError:
        return None

    match = _L4T_RELEASE_RE.search(header)
    if match is None:
        logger.debug("No L4T release in %s header %r", _NV_TEGRA_RELEASE, header.strip())
        return None

    _l4t_major = int(match.group(1))
    return _l4t_major


def jetson_accelerator_supported() -> bool:
    """Whether this Jetson's L4T release can run our ``-jetson`` worker image.

    ``False`` only for a release we positively read as older than
    :data:`MIN_JETSON_L4T_MAJOR`. ``CYBERWAVE_JETSON_ALLOW_UNSUPPORTED_L4T=1``
    forces ``True``.

    Scope is the ML worker image and nothing else. The ``jetson-`` *driver*
    images (``go2-ros2-driver:jetson-humble`` and siblings, selected by
    :func:`_platform_driver_keys` and the tag rewrite in ``startup.py``) build
    from the same ``ros2-base-sdk`` as their plain counterparts and differ only
    in a resource profile — smaller pointcloud budget, software H.264, capped
    publish rates. They link no CUDA and carry no L4T floor, so they stay on
    the hardware-only :func:`is_jetson`.
    """
    override = os.environ.get("CYBERWAVE_JETSON_ALLOW_UNSUPPORTED_L4T", "").strip().lower()
    if override in {"1", "true", "yes"}:
        return True

    major = jetson_l4t_major()
    return major is None or major >= MIN_JETSON_L4T_MAJOR


def _platform_driver_keys() -> list[str]:
    """Profile keys this host matches, most specific first.

    Module level so every resolver shares ONE answer to "which profile is this
    host". It used to be nested inside `_get_best_driver_image_and_params`, which
    was fine while that was the only caller; a second copy is the drift
    `select_driver_image` warns about -- a cloud node reading the Jetson variant
    of a profile is silent, because both variants look plausible.
    """
    system_name = platform.system().lower()
    machine_name = platform.machine().lower()

    platform_aliases: list[str]
    if system_name == "darwin":
        platform_aliases = ["darwin", "macos", "mac", "osx"]
    elif system_name == "linux":
        platform_aliases = ["linux"]
    elif system_name == "windows":
        platform_aliases = ["windows", "win32"]
    else:
        platform_aliases = [system_name]

    keys: list[str] = []

    if machine_name and system_name == "linux" and is_jetson():
        keys.append(f"linux-{machine_name}-jetson")

    if machine_name:
        keys.extend(f"{alias}-{machine_name}" for alias in platform_aliases)

    keys.extend(platform_aliases)
    return keys


def _matched_driver_profile(
    drivers: Dict[str, Dict[str, Any]],
    child_registry_ids: Optional[set[str]] = None,
) -> tuple[str, Dict[str, Any]]:
    """The profile in *drivers* this host resolves to, and the key it was found under.

    Resolution order, unchanged: a child-registry match, then the platform keys
    above, then ``default``. Returned rather than consumed so callers that want
    something other than the image -- ``select_driver_shared_env`` -- read the
    SAME profile the image came from instead of re-deriving it.
    """
    normalized_child_registry_ids = {
        registry_id.strip()
        for registry_id in (child_registry_ids or set())
        if isinstance(registry_id, str) and registry_id.strip()
    }
    if normalized_child_registry_ids and len(drivers) > 1:
        for driver_name, driver_config in drivers.items():
            if driver_name == "default":
                continue
            if driver_name not in normalized_child_registry_ids:
                continue
            return driver_name, driver_config

    for platform_key in _platform_driver_keys():
        if platform_key in drivers:
            return platform_key, drivers[platform_key]

    return "default", drivers.get("default")  # type: ignore[return-value]


def select_driver_shared_env(
    drivers: Dict[str, Dict[str, Any]],
    *,
    child_registry_ids: Optional[set[str]] = None,
) -> Dict[str, str]:
    """``shared_env`` the matched profile declares, or ``{}``.

    WHY THIS IS PUBLIC. A twin's ``drivers`` metadata could always carry
    ``shared_env``, and `_get_driver_services` applies it -- but only on the
    inline-``services`` form. The image-declared path returns
    ``(specs, {}, [])`` by construction, so a twin migrated from ``services`` to
    a bare ``docker_image`` had its ``shared_env`` SILENTLY dropped. That cost a
    day: the Go2's ``WAIT_FOR_START_MAPPING: "false"`` disappeared, the sim
    variant's ``${WAIT_FOR_START_MAPPING:-true}`` default took over, and SLAM sat
    behind a start gate that nothing opened while the map simply never appeared.

    Deliberately env ONLY, and deliberately not merged here. The image owns its
    graph -- that is the point of declaring it -- so this hands back values for a
    caller to layer UNDER the declaration, letting the compose file opt a
    parameter in with `${NAME:-default}` and keeping every other key the
    declaration's own. Returning the whole profile would invite injecting
    volumes or commands past the translator's allow-list.

    Values are stringified: compose placeholders are expanded by a shell, where
    everything is a string, and a JSON number would otherwise reach `--env` as
    `1.0` or `True` depending on the writer's language.
    """
    if not isinstance(drivers, dict) or not drivers:
        return {}
    try:
        _name, config = _matched_driver_profile(drivers, child_registry_ids)
    except Exception:
        return {}
    if not isinstance(config, dict):
        return {}
    raw = config.get("shared_env")
    if not isinstance(raw, dict):
        return {}
    return {
        str(key): ("true" if value is True else "false" if value is False else str(value))
        for key, value in raw.items()
        if value is not None
    }


def select_driver_service_image_overrides(
    drivers: Dict[str, Dict[str, Any]],
    *,
    child_registry_ids: Optional[set[str]] = None,
) -> Dict[str, str]:
    """Select explicit per-service image pins from the matched driver profile.

    This overlays only image references on an image-declared graph. In particular,
    the graph still supplies its commands, networks, volumes and dependencies.
    A temporary robot-specific mapper build can therefore be tested without
    replacing the complete topology with inline ``services`` metadata.
    """
    if not isinstance(drivers, dict) or not drivers:
        return {}
    _name, config = _matched_driver_profile(drivers, child_registry_ids)
    if not isinstance(config, dict):
        return {}
    raw = config.get("service_image_overrides")
    if raw is None:
        return {}
    if not isinstance(raw, dict) or any(
        not isinstance(name, str)
        or not name.strip()
        or not isinstance(image, str)
        or not image.strip()
        for name, image in raw.items()
    ):
        raise ValueError("service_image_overrides must map service names to image references")
    return {name: image for name, image in raw.items()}


def _get_best_driver_image_and_params(
    drivers: Dict[str, Dict[str, Any]],
    child_registry_ids: Optional[set[str]] = None,
) -> tuple[str, list[str], bool, str]:
    """Select the best driver image for this platform.

    Returns ``(docker_image, params, prefer_gpu, gpu_spec)`` where
    *prefer_gpu* is a hint that the driver benefits from ``--gpus``
    when an NVIDIA runtime is available, and *gpu_spec* controls which
    GPUs are exposed (``"all"`` by default, or a count/device selector
    like ``"1"`` or ``"device=0,1"``).

    "drivers": {
        "default": {
            "docker_image": "helloworld",
            "version": "0.1.0",
            "params": ["--param1", "--param2"],
            "prefer_gpu": true,
            "gpu": "all"
        },
        "linux-aarch64-jetson": {
            "docker_image": "helloworld:jetson-humble",
            "params": ["--param1", "--param2"],
            "prefer_gpu": true,
            "gpu": 1
        },
    },
    """

    def _extract(
        driver_name: str,
        driver_config: Any,
    ) -> tuple[str, list[str], bool, str]:
        if not isinstance(driver_config, dict):
            raise ValueError(f"Invalid config for driver '{driver_name}'")
        if not driver_config.get("docker_image") or not isinstance(
            driver_config["docker_image"], str
        ):
            raise ValueError(f"No docker_image specified for driver '{driver_name}'")
        raw_params = driver_config.get("params")
        if raw_params is None:
            params: list[str] = []
        elif isinstance(raw_params, list) and all(isinstance(param, str) for param in raw_params):
            params = raw_params
        else:
            raise ValueError(f"Invalid params for driver '{driver_name}'")
        prefer_gpu = bool(driver_config.get("prefer_gpu", False))
        gpu_spec = str(driver_config.get("gpu", "all"))
        return driver_config["docker_image"], params, prefer_gpu, gpu_spec

    # Selection lives in `_matched_driver_profile` so `select_driver_shared_env`
    # reads the same profile this image came from.
    driver_name, driver_config = _matched_driver_profile(drivers, child_registry_ids)
    return _extract(driver_name, driver_config)


# Parent drivers that open their docked camera children themselves and publish
# them under the child twin UUIDs listed in ``CYBERWAVE_CHILD_TWIN_UUIDS``.
# Anchored on the repository and closed by a tag, a digest or the end of the
# reference, so ``cyberwaveos/so101-driver-extra`` does not match.
_CAMERA_CHILD_MANAGING_DRIVER_IMAGE_RE = re.compile(
    r"^(?:docker\.io/)?cyberwaveos/(?:so101-driver|openarm-driver)(?::|@|$)"
)


def driver_image_manages_camera_children(image: Optional[str]) -> bool:
    """Whether the driver *image* manages its docked camera children.

    Only SO101 and OpenArm do. Every other parent driver ignores
    ``CYBERWAVE_CHILD_TWIN_UUIDS``, so a camera docked to it has to run its
    own image or it never streams (CYB-4171).
    """
    if not isinstance(image, str):
        return False
    return _CAMERA_CHILD_MANAGING_DRIVER_IMAGE_RE.match(image.strip()) is not None


# ---------------------------------------------------------------------------
# Multi-container service support
# ---------------------------------------------------------------------------


@dataclass
class _ServiceSpec:
    """Describes one service within a multi-container driver stack."""

    image: str
    name: str
    command: list[str] | None = None
    env: dict[str, str] = field(default_factory=dict)
    params: list[str] = field(default_factory=list)
    # The image as declared, before substitution: a `${...}` means a channel chose its tag.
    declared_image: str = ""
    prefer_gpu: bool = False
    gpu_spec: str = "all"
    # Networks beyond the first, attached after create. `docker create` honours
    # only one --network before Docker 25, and the simulation plant proxy has to
    # span two: the cyberwave-sim Zenoh network and the stack's own segment.
    extra_networks: list[str] = field(default_factory=list)
    # ``{dependency service name: compose condition}``. The launcher waits on
    # Docker's health state for ``service_healthy``; anything else is already
    # satisfied by starting in dependency order.
    depends_on: dict[str, str] = field(default_factory=dict)
    # Inline ``services`` lifecycle fields; the defaults are the historical
    # ``docker run`` flags, so an entry that sets none is unchanged.
    restart: str = "unless-stopped"
    stop_timeout_s: int = 5
    privileged: bool = True
    # Seconds after the previous container's ``State.FinishedAt`` before this
    # service may start again (Kortex rejects a new session for ~60 s). Held
    # only where edge-core (re)creates it: Docker restarting a crashed
    # ``unless-stopped``/``on-failure`` container does not wait for it.
    min_restart_interval_s: int | None = None
    # ``--env-file`` relative to CONFIG_DIR, for what must stay out of twin
    # metadata (robot IP, credentials).
    host_env_file: str | None = None
    block_package: str | None = None


_SERVICE_RESTART_POLICIES = frozenset({"no", "on-failure", "unless-stopped"})

#: `_ServiceSpec` fields forwarded to `_run_docker_image` as same-named kwargs.
_SERVICE_LIFECYCLE_FIELDS = (
    "restart",
    "stop_timeout_s",
    "privileged",
    "min_restart_interval_s",
    "host_env_file",
)


def _service_lifecycle_overrides(spec: Any) -> Dict[str, Any]:
    """The lifecycle fields *spec* sets away from the `_ServiceSpec` defaults (duck-typed)."""
    defaults = {
        f.name: f.default for f in fields(_ServiceSpec) if f.name in _SERVICE_LIFECYCLE_FIELDS
    }
    return {
        name: getattr(spec, name)
        for name, default in defaults.items()
        if getattr(spec, name, default) != default
    }


def _parse_service_lifecycle_fields(idx: int, svc: Dict[str, Any]) -> Dict[str, Any]:
    """The lifecycle fields ``services[idx]`` sets, validated; a wrong value raises."""
    out: Dict[str, Any] = {}

    if svc.get("restart") is not None:
        restart = svc["restart"]
        if not isinstance(restart, str) or restart not in _SERVICE_RESTART_POLICIES:
            raise ValueError(
                f"services[{idx}].restart must be one of {sorted(_SERVICE_RESTART_POLICIES)}"
            )
        out["restart"] = restart

    for key in ("stop_timeout_s", "min_restart_interval_s"):
        if svc.get(key) is None:
            continue
        value = svc[key]
        # bool is an int subclass; `true` is not a timeout.
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"services[{idx}].{key} must be a non-negative integer")
        out[key] = value

    if svc.get("privileged") is not None:
        if not isinstance(svc["privileged"], bool):
            raise ValueError(f"services[{idx}].privileged must be a boolean")
        out["privileged"] = svc["privileged"]

    if svc.get("host_env_file") is not None:
        value = svc["host_env_file"]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"services[{idx}].host_env_file must be a non-empty string")
        rel = value.strip()
        # Confined to CONFIG_DIR: backend-written metadata must not point
        # --env-file at arbitrary host files.
        if os.path.isabs(rel) or ".." in rel.replace("\\", "/").split("/"):
            raise ValueError(
                f"services[{idx}].host_env_file must be a path relative to the edge config dir"
            )
        out["host_env_file"] = rel

    return out


def _get_driver_services(
    drivers: Dict[str, Dict[str, Any]],
    child_registry_ids: Optional[set[str]] = None,
) -> tuple[list[_ServiceSpec], dict[str, str], list[str]] | None:
    """Extract multi-container service definitions from the drivers dict.

    Returns ``(services, shared_env, shared_params)`` when the matched
    platform config contains a ``services`` array, or ``None`` when the
    config uses the legacy single-image ``docker_image`` key.

    The platform resolution order is identical to
    :func:`_get_best_driver_image_and_params`.
    """

    def _resolve_platform_driver_keys() -> list[str]:
        system_name = platform.system().lower()
        machine_name = platform.machine().lower()

        platform_aliases: list[str]
        if system_name == "darwin":
            platform_aliases = ["darwin", "macos", "mac", "osx"]
        elif system_name == "linux":
            platform_aliases = ["linux"]
        elif system_name == "windows":
            platform_aliases = ["windows", "win32"]
        else:
            platform_aliases = [system_name]

        keys: list[str] = []

        if machine_name and system_name == "linux" and is_jetson():
            keys.append(f"linux-{machine_name}-jetson")

        if machine_name:
            keys.extend(f"{alias}-{machine_name}" for alias in platform_aliases)

        keys.extend(platform_aliases)
        return keys

    def _match_config() -> Dict[str, Any] | None:
        normalized_child_registry_ids = {
            rid.strip()
            for rid in (child_registry_ids or set())
            if isinstance(rid, str) and rid.strip()
        }
        if normalized_child_registry_ids and len(drivers) > 1:
            for driver_name, driver_config in drivers.items():
                if driver_name == "default":
                    continue
                if driver_name in normalized_child_registry_ids and isinstance(driver_config, dict):
                    return driver_config

        for platform_key in _resolve_platform_driver_keys():
            cfg = drivers.get(platform_key)
            if isinstance(cfg, dict):
                return cfg

        cfg = drivers.get("default")
        return cfg if isinstance(cfg, dict) else None

    config = _match_config()
    if config is None or "services" not in config:
        return None

    raw_services = config["services"]
    if not isinstance(raw_services, list) or not raw_services:
        return None

    specs: list[_ServiceSpec] = []
    for idx, svc in enumerate(raw_services):
        if not isinstance(svc, dict):
            raise ValueError(f"services[{idx}] is not a dict")
        image = svc.get("image")
        name = svc.get("name")
        if not image or not isinstance(image, str):
            raise ValueError(f"services[{idx}] missing required 'image' string")
        if not name or not isinstance(name, str):
            raise ValueError(f"services[{idx}] missing required 'name' string")

        raw_cmd = svc.get("command")
        command: list[str] | None = None
        if raw_cmd is not None:
            if isinstance(raw_cmd, list) and all(isinstance(c, str) for c in raw_cmd):
                command = raw_cmd
            else:
                raise ValueError(f"services[{idx}].command must be a list of strings")

        raw_env = svc.get("env")
        env: dict[str, str] = {}
        if raw_env is not None:
            if isinstance(raw_env, dict):
                env = {str(k): str(v) for k, v in raw_env.items()}
            else:
                raise ValueError(f"services[{idx}].env must be a dict")

        raw_params = svc.get("params")
        params: list[str] = []
        if raw_params is not None:
            if isinstance(raw_params, list) and all(isinstance(p, str) for p in raw_params):
                params = raw_params
            else:
                raise ValueError(f"services[{idx}].params must be a list of strings")

        specs.append(
            _ServiceSpec(
                image=image,
                name=name,
                command=command,
                env=env,
                params=params,
                prefer_gpu=bool(svc.get("prefer_gpu", False)),
                gpu_spec=str(svc.get("gpu", "all")),
                **_parse_service_lifecycle_fields(idx, svc),
            )
        )

    shared_env: dict[str, str] = {}
    raw_shared_env = config.get("shared_env")
    if isinstance(raw_shared_env, dict):
        shared_env = {str(k): str(v) for k, v in raw_shared_env.items()}

    shared_params: list[str] = []
    raw_shared_params = config.get("shared_params")
    if isinstance(raw_shared_params, list):
        shared_params = [str(p) for p in raw_shared_params]

    return specs, shared_env, shared_params


# ---------------------------------------------------------------------------
# Image-declared topology (Docker Compose labels)
# ---------------------------------------------------------------------------
#
# A driver image can declare its own service graph as rendered Compose JSON in a
# label, so twin metadata only has to name the image. CI renders each variant
# with `docker compose config --no-interpolate --format json`, which validates
# the file, expands YAML anchors and normalises `depends_on` — the edge needs no
# Compose CLI, only a base64 decode and a JSON parse.
#
# Metadata still wins: `_get_driver_services` is consulted first, so a twin that
# carries a `services` array behaves exactly as before and this path stays
# dormant until that array is removed. See CYB-3469.

_COMPOSE_LABEL_PREFIX = "io.cyberwave.driver.compose"
_COMPOSE_SCHEMA_LABEL = f"{_COMPOSE_LABEL_PREFIX}.schema"
_CHANNEL_TAG_LABEL = "io.cyberwave.image.channel-tag"
# `<distro>-X.Y.Z`, optionally `jetson-` led. PR, prerelease and moving tags do not match.
_RELEASE_IMAGE_TAG = re.compile(r"^(?:[a-z][a-z0-9]*-)+\d+\.\d+\.\d+$")
_NAVIGATION_CONFIG_PROFILE_LABEL = "io.cyberwave.navigation.config-profile"
_NAVIGATION_ROS_DISTRO_LABEL = "io.cyberwave.navigation.ros-distro"
# CANONICAL EXPLANATION -- the Dockerfile, the build workflow and the two test
# suites point here rather than restating it.
#
# Schema 2 carries the rendered graph base64-encoded, because
# `docker/build-push-action` parses `build-args` as CSV and strips the quotes off
# a field that is entirely a quoted token (`"-lc"` in a compose `command`), which
# truncated schema 1's raw JSON at the first such token. base64's alphabet has
# neither character, so the payload is inert to that parser and any other. The
# unencoded compose files ship at /opt/cyberwave/ for a human to read.
_SUPPORTED_COMPOSE_SCHEMA = 2
_SUPPORTED_NAVIGATION_BUNDLE_SCHEMA = 1
_NAVIGATION_BUNDLE_LOCK = threading.Lock()
_NAVIGATION_BUNDLE_CACHE: dict[str, tuple[str, str]] = {}
_NAVIGATION_BUNDLE_SESSION = secrets.token_hex(4)
_NAVIGATION_BUNDLE_SUBSTITUTION = "CW_NAVIGATION_BUNDLE"
_NAVIGATION_BUNDLE_MARKER = ".cyberwave-navigation-bundle.sha256"

# Plain ``${NAME}`` only. Compose's ``${NAME:-default}`` form is left alone so
# it reaches the container shell that is meant to expand it.
_PLAIN_PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

# Which Compose service keys this module actually acts on. A key outside both
# sets is NOT ignored -- it is refused, because ignoring it is the failure this
# exists to prevent: `docker compose config` in CI validates the file, so an
# author who writes `privileged: true` or `devices:` gets a green build, a green
# label, and a container on the robot that quietly does not have what it asked
# for. A container missing its USB device still reports healthy, so nothing
# downstream notices either.
#
# The primary gate is a build-time assertion over the checked-in files
# (`drivers/tests/unitree/test_go2_compose_topology.py`); this runtime check is
# the backstop for an image built before that assertion existed. Verified
# against the rendered output of `docker compose config --no-interpolate
# --format json` on both variants (Compose v5.1.1): it injects nothing at
# service level, so every key reaching this function was written by hand.
_TRANSLATED_SERVICE_KEYS = frozenset(
    {
        "image",
        "command",
        "environment",
        "networks",
        "network_mode",
        "runtime",
        "volumes",
        "healthcheck",
        "depends_on",
        "stop_signal",
        # Narrow, additive privilege grants -- see `_compose_privilege_params`
        # for why these two are translated while `privileged` and `devices`
        # stay refused.
        "cap_add",
        "ulimits",
        # RAM-backed mounts -- see `_compose_tmpfs_params`.
        "tmpfs",
        "x-cyberwave",
    }
)
# Declared in the file, deliberately overridden by Edge Core, and so safe to
# ignore rather than refuse -- the launcher sets its own restart policy, names
# its own containers and owns log rotation. Two owners for one setting is worse
# than one, and the launcher is the one that has to reconcile the result.
_EDGE_CORE_OWNED_SERVICE_KEYS = frozenset({"restart", "container_name", "logging"})

# The variant Edge Core resolves for a physical twin. Simulation callers pass
# their own; there is deliberately no auto-detection, because guessing wrong
# starts the wrong plant.
DEFAULT_COMPOSE_VARIANT = "robot"

# The variant is a property of the ORCHESTRATOR, not the twin: edge-core runs on
# a robot, simulation on a cloud node, and neither hosts the other. Deliberately
# never derived from twin metadata -- guessing wrong starts a sim proxy against a
# real robot, or a hardware driver reaching for a radio that is not there.
# Unknown values are not rejected here (a non-ROS stack may declare its own); a
# typo surfaces at the label lookup, which logs it and falls back to metadata.
COMPOSE_VARIANT_ENV = "CYBERWAVE_DRIVER_COMPOSE_VARIANT"

# Which release train the SIBLING images resolve to. `${CW_CHANNEL_TAG}` normally
# comes from the driver image's own `io.cyberwave.image.channel-tag` label, which
# is right in production but wrong for a test that pins ONE image: pinning
# `go2-ros2-driver:humble-pr-123-sha-abc` leaves the label saying `humble-dev`,
# so three of four images are not the ones under test and the run reports green
# for a graph it never assembled. Set this to pin the whole graph to a train.
CHANNEL_TAG_ENV = "CYBERWAVE_DRIVER_CHANNEL_TAG"

# The SECOND train, and the reason it needs one of its own.
#
# `${CW_CHANNEL_TAG}` names the driver stack: go2-ros2-driver, ros2-nav2 and
# ros2-slam are built together by edge-ros2-go2-driver-build-and-push.yml, whose
# tags carry a ROS distro (`humble-pr-<n>-sha-<sha12>`, `jetson-humble`, ...).
# ros2-sim-proxy is not in that stack. It is built by
# ros2-sim-proxy-build-and-push.yml, and its tags have no distro dimension at
# all -- `pr-<n>-<sha12>` on a PR, the moving
# `<branch>` tag on a push to dev/staging/production.
#
# So no rendering of CW_CHANNEL_TAG can ever name a tag ros2-sim-proxy
# publishes, and pointing the sim graph's `plant` at it asked for an image that
# by construction does not exist. That is not a config mistake to be worked
# around per environment -- it is one variable standing for two release trains.
SIM_PROXY_TAG_ENV = "CYBERWAVE_SIM_PROXY_TAG"

# Where the proxy tag comes from when nothing pins it: the deployment
# environment, because that is exactly what the proxy's branch pushes publish.
# The same set, for the same reason, as `declared_topology._resolve_image()` uses
# to pick the sim runtime image -- the other image on this train.
_PUBLISHED_PROXY_ENVIRONMENTS = frozenset({"dev", "staging", "production"})

# `dev` rather than `latest`, which is never published for this image.
_FALLBACK_PROXY_TAG = "dev"

# A THIRD train, for the same structural reason as the second, and it needs its
# own resolution because neither of the other two can name a tag it publishes.
#
# `ros2-moveit` is the arms' autonomy service the way ros2-nav2 and ros2-slam are
# the Go2's -- but unlike those, it is NOT built by the driver's workflow. It has
# its own (`edge-ros2-moveit-build-and-push.yml`), so:
#
#   * its tag grammar happens to MATCH the kinova driver's
#     (`{distro}[-dev|-staging]`), which is why the two agree on `dev` and hide
#     the problem, and diverge on a PR build where the driver is
#     `jazzy-pr-4001-sha-abc` and no such ros2-moveit tag exists at all;
#   * the piper driver's tags carry NO ros distro (`dev`, `staging`, `latest`,
#     `<sha>`), so `${CW_CHANNEL_TAG}` there is `dev` -- a tag ros2-moveit has
#     never published, and one no amount of string manipulation can repair,
#     because the distro simply is not in it.
#
# Hence a label the DRIVER's build writes, recording which MoveIt train that
# driver was built against. That is not the mistake `_resolve_sim_proxy_tag`
# warns about (reading the driver's OWN `io.cyberwave.image.channel-tag` for a
# different image): this label's whole subject is the other image, and only the
# driver build knows both its ros distro and its train.
MOVEIT_TAG_ENV = "CYBERWAVE_MOVEIT_TAG"
_MOVEIT_TAG_LABEL = "io.cyberwave.moveit.channel-tag"

# The substitution name, and the exact string searched for in the rendered
# document to decide whether a declaration needs this train at all. Spelled once:
# a graph that does not name ros2-moveit -- every existing one -- must not be
# refused for failing to resolve a tag it never references.
_MOVEIT_TAG_SUBSTITUTION = "CW_MOVEIT_TAG"
_MOVEIT_TAG_PLACEHOLDER = "${" + _MOVEIT_TAG_SUBSTITUTION + "}"

# The ros distros ros2-moveit publishes under. Used only to recognise a distro
# already present in the driver's channel tag -- never to guess one that is not.
_MOVEIT_ROS_DISTROS = ("jazzy", "humble")

# The suffix each deployment environment's ros2-moveit tag carries. `production`
# publishes the bare `{distro}` tag (plus a version), so it maps to no suffix --
# which is why this is a mapping rather than the proxy's flat frozenset.
_MOVEIT_ENVIRONMENT_SUFFIX = {"dev": "-dev", "staging": "-staging", "production": ""}


def _image_labels(image: str) -> Optional[Dict[str, str]]:
    """Every label on a *locally present* image, or None when it is not there.

    One ``docker image inspect`` for all three labels rather than one each: three
    CLI+daemon round-trips per twin per reconcile pass, each with its own 15s
    timeout, to pull three strings off one image. A dict lookup also returns
    "absent" on its own, where a Go template ``index`` renders the literal
    ``<no value>`` that every caller had to fold in by hand.

    None, not ``{}``, on a non-zero exit: "not on this host" and "here and
    carries no labels" are different answers, and only the second means the
    image genuinely declares nothing.
    """
    try:
        proc = subprocess.run(
            [
                "docker",
                "image",
                "inspect",
                "--format",
                "{{json .Config.Labels}}",
                image,
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    try:
        parsed = json.loads(proc.stdout or "null")
    except json.JSONDecodeError:
        logger.warning("Image %s returned unparseable labels", image)
        return None
    # `.Config.Labels` is JSON null for an image with no labels at all.
    if not isinstance(parsed, dict):
        return {}
    return {str(k): "" if v is None else str(v) for k, v in parsed.items()}


def _docker_capture(argv: list[str], *, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    """Run one Docker metadata/materialisation command without a shell."""

    try:
        return subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"docker command failed ({shlex.join(argv)}): {exc}") from exc


def _navigation_bundle_spec(doc: Dict[str, Any]) -> tuple[str, str, str] | None:
    """Return ``(image source, container target, relative profile)``.

    The bundle belongs to the driver image. The orchestration extension only
    describes how to expose it; robot-specific filenames and parameters never
    become Edge Core knowledge.
    """

    extension = doc.get("x-cyberwave") or {}
    if not isinstance(extension, dict):
        raise ValueError("x-cyberwave must be a mapping")
    raw = extension.get("navigation_bundle")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("x-cyberwave.navigation_bundle must be a mapping")
    if raw.get("schema") != _SUPPORTED_NAVIGATION_BUNDLE_SCHEMA:
        raise ValueError(
            "unsupported x-cyberwave.navigation_bundle schema "
            f"{raw.get('schema')!r}; expected {_SUPPORTED_NAVIGATION_BUNDLE_SCHEMA}"
        )

    source = str(raw.get("source") or "").strip()
    target = str(raw.get("target") or "").strip()
    profile = str(raw.get("profile") or "").strip()
    if not source.startswith("/") or not target.startswith("/"):
        raise ValueError("navigation bundle source and target must be absolute paths")
    profile_path = Path(profile)
    if not profile or profile_path.is_absolute() or ".." in profile_path.parts:
        raise ValueError("navigation bundle profile must be a safe relative path")
    return source, target, profile


def _navigation_bundle_identity(image_id: str, source: str, profile: str) -> str:
    return hashlib.sha256(f"{image_id}\0{source}\0{profile}".encode()).hexdigest()


def _navigation_bundle_prefix(identity: str) -> str:
    """Volume name up to, and excluding, the materializing process's session."""

    return f"cyberwave-navigation-{identity[:16]}-"


def _adopt_navigation_bundle(
    image_id: str,
    prefix: str,
    probe_bundle: Callable[[str], str],
) -> tuple[str, str] | None:
    """Return a complete bundle volume an earlier process left mounted, if any.

    The volume name carries the materializing process's session, so without
    this every edge-core restart creates a new volume, which changes the ``-v``
    mount and so the spec-hash of every container that mounts it.

    Reuse never writes: the fill step only ever runs on a volume named with
    this process's own session. A candidate must carry this image's labels and
    identity prefix, be mounted by a running container (Docker will not remove
    a volume in use) and still hold the completion marker. Caller holds
    ``_NAVIGATION_BUNDLE_LOCK``.

    Safe only for a caller that keeps those containers running. One that
    removes and recreates them leaves the volume unmounted and older than the
    prune age floor, so another process's unprotected
    :func:`~cyberwave_edge_core.docker_helpers.docker_prune_navigation_bundle_volumes`
    could delete it, and the next ``-v`` mount would silently recreate it empty.
    """

    listed = _docker_capture(
        [
            "docker",
            "volume",
            "ls",
            "-q",
            "--filter",
            "label=io.cyberwave.navigation.bundle=1",
            "--filter",
            f"label=io.cyberwave.navigation.image={image_id}",
            "--filter",
            f"name={prefix}",
        ],
        timeout=30,
    )
    if listed.returncode != 0:
        return None
    # Docker's name filter is a substring match, not a prefix match.
    for candidate in sorted(v for v in listed.stdout.split() if v.startswith(prefix)):
        in_use = _docker_capture(
            ["docker", "ps", "-q", "--filter", f"volume={candidate}"], timeout=30
        )
        if in_use.returncode != 0 or not in_use.stdout.strip():
            continue
        digest = probe_bundle(candidate)
        if digest:
            return candidate, digest
    return None


def _materialize_navigation_bundle(
    image: str,
    spec: tuple[str, str, str],
    *,
    adopt_existing: bool = False,
) -> tuple[str, str]:
    """Copy an image-owned bundle into an immutable Docker volume.

    A named volume works on both a physical edge host and cyberwave-sim's
    Docker-out-of-Docker supervisor. A host bind path would point at the
    supervisor container's filesystem in the latter case and be invisible to
    the Docker daemon that launches its siblings.

    With *adopt_existing*, reuse a complete volume a running container still
    mounts, so its spec-hash survives an edge-core restart; only for callers
    that keep those containers running (see :func:`_adopt_navigation_bundle`).

    Returns ``(volume name, bundle digest)``. Any declared-but-unusable bundle
    raises so startup cannot silently fall back to intelligence defaults.
    """

    source, _target, profile = spec
    inspected = _docker_capture(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image], timeout=15
    )
    image_id = inspected.stdout.strip()
    if inspected.returncode != 0 or not image_id:
        raise ValueError(
            f"cannot inspect driver image {image!r} for navigation bundle: "
            f"{inspected.stderr.strip() or inspected.stdout.strip()}"
        )
    identity = _navigation_bundle_identity(image_id, source, profile)
    # Different Edge Core / simulator processes share one Docker daemon but not
    # Python locks. Give each process its own immutable volume so one process can
    # never clear another process's bundle while its containers are using it.
    prefix = _navigation_bundle_prefix(identity)
    volume = prefix + _NAVIGATION_BUNDLE_SESSION

    probe_script = (
        'test -s "/bundle/' + _NAVIGATION_BUNDLE_MARKER + '" && '
        'test -f "/bundle/$1" && cat "/bundle/' + _NAVIGATION_BUNDLE_MARKER + '"'
    )

    def probe_bundle(candidate: str) -> str:
        probe = _docker_capture(
            [
                "docker",
                "run",
                "--rm",
                "--entrypoint",
                "/bin/sh",
                "-v",
                f"{candidate}:/bundle:ro",
                image,
                "-c",
                probe_script,
                "--",
                profile,
            ],
            timeout=30,
        )
        return (
            probe.stdout.strip().splitlines()[-1]
            if (probe.returncode == 0 and probe.stdout.strip())
            else ""
        )

    # Serialize at the mutation boundary rather than relying on every startup
    # entry point to stay sequential. Re-probe the marker instead of trusting
    # volume existence: an out-of-band delete followed by a `-v` mount can
    # silently recreate the same named volume empty.
    with _NAVIGATION_BUNDLE_LOCK:
        cached = _NAVIGATION_BUNDLE_CACHE.get(identity)
        if cached is not None:
            cached_digest = probe_bundle(cached[0])
            if cached_digest:
                result = (cached[0], cached_digest)
                _NAVIGATION_BUNDLE_CACHE[identity] = result
                return result
            _NAVIGATION_BUNDLE_CACHE.pop(identity, None)

        if adopt_existing:
            adopted = _adopt_navigation_bundle(image_id, prefix, probe_bundle)
            if adopted is not None:
                # Cached so this process's own prune protects it.
                _NAVIGATION_BUNDLE_CACHE[identity] = adopted
                return adopted

        created = _docker_capture(
            [
                "docker",
                "volume",
                "create",
                "--label",
                "io.cyberwave.navigation.bundle=1",
                "--label",
                f"io.cyberwave.navigation.image={image_id}",
                "--label",
                f"io.cyberwave.navigation.created-at={int(time.time())}",
                volume,
            ],
            timeout=30,
        )
        if created.returncode != 0:
            raise ValueError(
                f"cannot create navigation bundle volume {volume!r}: "
                f"{created.stderr.strip() or created.stdout.strip()}"
            )

        existing_digest = probe_bundle(volume)
        if existing_digest:
            result = (volume, existing_digest)
            _NAVIGATION_BUNDLE_CACHE[identity] = result
            return result

        # The completion marker is absent throughout mutation and written last.
        # An interrupted copy is therefore rejected on the next pass, while
        # clearing this dedicated volume prevents removed files surviving a retry.
        populate_script = (
            'test -d "$1"; test -s "$1/' + _NAVIGATION_BUNDLE_MARKER + '"; '
            'test -f "$1/$2"; '
            'rm -f "/bundle/' + _NAVIGATION_BUNDLE_MARKER + '"; '
            "find /bundle -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +; "
            'find "$1" -mindepth 1 -maxdepth 1 ! -name "'
            + _NAVIGATION_BUNDLE_MARKER
            + '" -exec cp -a -- {} /bundle/ \\;; '
            'test -f "/bundle/$2"; '
            'cp "$1/'
            + _NAVIGATION_BUNDLE_MARKER
            + '" "/bundle/'
            + _NAVIGATION_BUNDLE_MARKER
            + '"; cat "/bundle/'
            + _NAVIGATION_BUNDLE_MARKER
            + '"'
        )
        populated = _docker_capture(
            [
                "docker",
                "run",
                "--rm",
                "--entrypoint",
                "/bin/sh",
                "-v",
                f"{volume}:/bundle",
                image,
                "-ceu",
                populate_script,
                "--",
                source,
                profile,
            ],
            timeout=120,
        )
        digest = populated.stdout.strip().splitlines()[-1] if populated.stdout.strip() else ""
        if populated.returncode != 0 or not digest:
            raise ValueError(
                f"driver image {image!r} could not materialize navigation bundle "
                f"{source!r}: {populated.stderr.strip() or populated.stdout.strip()}"
            )
        result = (volume, digest)
        _NAVIGATION_BUNDLE_CACHE[identity] = result
        return result


def navigation_bundle_cache_volumes() -> set[str]:
    """Return volumes this process may reuse during its next reconciliation."""

    with _NAVIGATION_BUNDLE_LOCK:
        return {volume for volume, _digest in _NAVIGATION_BUNDLE_CACHE.values()}


def _substitute(value: str, subs: Dict[str, str]) -> str:
    """Expand ``${NAME}`` placeholders and collapse Compose's ``$$`` escape.

    Only the names in *subs* are expanded. Anything else — ``${ENABLE_RVIZ2:-false}``
    inside a service command, for instance — must survive untouched so the
    container's own shell expands it at runtime.

    Names not in *subs* fall back to Edge Core's own environment, because that
    is what Compose would have done at ``up`` time and we deferred interpolation
    to here — ``${CYBERWAVE_SIM_DOCKER_NETWORK}`` in a network name has to become
    a real network. The pattern deliberately does not match Compose's
    default syntax, so ``${ENABLE_RVIZ2:-false}`` inside a service command
    survives for the container's own shell to expand.

    An unset name is left as the literal ``${NAME}`` rather than blanked the way
    Compose would: an obviously wrong ``--network ${...}`` is far easier to
    diagnose in a docker error than an empty argument.

    ``$$`` is Compose's escape for a literal ``$``; Compose collapses it when it
    starts a container, so a launcher that skips Compose has to do it or a
    healthcheck reaches the container with a literal double dollar.
    """
    for name, replacement in subs.items():
        value = value.replace(f"${{{name}}}", replacement)

    def _from_env(match: "re.Match[str]") -> str:
        name = match.group(1)
        resolved = os.environ.get(name)
        if resolved is None:
            logger.warning(
                "Compose placeholder ${%s} is unset in edge-core's environment; leaving it literal",
                name,
            )
            return match.group(0)
        return resolved

    value = _PLAIN_PLACEHOLDER.sub(_from_env, value)
    return value.replace("$$", "$")


def _compose_env(raw: Any) -> Dict[str, str]:
    """Normalise a Compose ``environment`` block.

    ``docker compose config`` emits a mapping when no override touched the key
    and a ``["K=v"]`` list when one did, so both shapes arrive from the same
    file depending on which variant was layered on.
    """
    if isinstance(raw, dict):
        return {str(k): "" if v is None else str(v) for k, v in raw.items()}
    out: Dict[str, str] = {}
    for item in raw or []:
        key, _, value = str(item).partition("=")
        if key:
            out[key] = value
    return out


def _compose_healthcheck_params(
    healthcheck: Any,
    subs: Dict[str, str],
) -> list[str]:
    """Translate a Compose ``healthcheck`` into ``docker create --health-*`` flags.

    Without this the healthchecks a Compose file declares are inert on the edge:
    Docker reports no health state, so ``depends_on: {condition:
    service_healthy}`` has nothing to wait on and every dependent starts as soon
    as its dependency is *created*.

    ``config`` normalises durations to strings like ``"5s"``, which the CLI
    accepts verbatim. ``test`` arrives as a list whose first element is the kind:

      ``NONE``       -> disable any healthcheck baked into the image
      ``CMD-SHELL``  -> one shell string, exactly what ``--health-cmd`` runs
      ``CMD``        -> exec form, which the CLI cannot express; joined into a
                        shell string, which differs only for arguments that need
                        quoting. Compose files here use CMD-SHELL.
    """
    if not isinstance(healthcheck, dict) or not healthcheck:
        return []
    if healthcheck.get("disable"):
        return ["--no-healthcheck"]

    raw_test = healthcheck.get("test")
    if isinstance(raw_test, str):
        test = ["CMD-SHELL", raw_test]
    elif isinstance(raw_test, list):
        test = [str(part) for part in raw_test]
    else:
        return []
    if not test:
        return []

    kind, rest = test[0], test[1:]
    if kind == "NONE":
        return ["--no-healthcheck"]
    if kind in {"CMD-SHELL", "CMD"}:
        if not rest:
            return []
        command = rest[0] if kind == "CMD-SHELL" and len(rest) == 1 else shlex.join(rest)
    else:
        # No kind prefix at all: Compose treats the whole list as a shell string.
        command = shlex.join(test)

    params = ["--health-cmd", _substitute(command, subs)]
    for key, flag in (
        ("interval", "--health-interval"),
        ("timeout", "--health-timeout"),
        ("start_period", "--health-start-period"),
        ("start_interval", "--health-start-interval"),
    ):
        value = healthcheck.get(key)
        if value:
            params += [flag, _substitute(str(value), subs)]
    retries = healthcheck.get("retries")
    if retries is not None:
        params += ["--health-retries", str(int(retries))]
    return params


def _compose_ulimit_value(value: Any) -> str | None:
    """``99`` -> ``"99"``; ``{"soft": 1024, "hard": 2048}`` -> ``"1024:2048"``.

    Both shapes come back from `docker compose config --format json` (v5.1.1,
    verified): a scalar stays scalar and a soft/hard pair renders as a nested
    mapping. Docker's CLI spells the pair ``soft:hard`` and reads a bare value
    as both halves.

    ``bool`` is excluded before ``int`` on purpose -- it is an ``int`` subclass
    in Python, so ``rtprio: true`` would otherwise reach Docker as
    ``rtprio=1``: a real limit, one below the lowest useful RT priority, which
    is a worse outcome than refusing to emit the flag at all.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, dict):
        soft = value.get("soft")
        hard = value.get("hard")
        soft_ok = isinstance(soft, int) and not isinstance(soft, bool)
        hard_ok = isinstance(hard, int) and not isinstance(hard, bool)
        if soft_ok and hard_ok:
            return f"{soft}:{hard}"
        if soft_ok:
            return str(soft)
        if hard_ok:
            return str(hard)
    return None


def _compose_privilege_params(
    service: Dict[str, Any],
    subs: Dict[str, str],
) -> list[str]:
    """Translate ``cap_add`` and ``ulimits`` into ``docker create`` flags.

    WHY THESE TWO AND NOT THE REST. One declaration is read by three executors
    -- `docker compose` on a dev box, Edge Core on a robot, cyberwave-sim on a
    cloud node -- and a service that needs `SCHED_FIFO` could not say so in a
    way all three honoured: the key reached the label and the whole graph was
    refused. `cap_add` and `ulimits` are additive, narrow, and already honoured
    natively by Compose, so translating them closes that gap without inventing
    a Cyberwave-specific spelling for something Compose can already say.

    REDUNDANT ON A ROBOT TODAY, AND DELIBERATELY SO. `_run_docker_image` passes
    `--privileged` unconditionally, which grants every capability and, through
    CAP_SYS_NICE, bypasses the RLIMIT_RTPRIO check a raised `rtprio` would
    otherwise be needed for. So on hardware these flags change nothing now.
    They are what keeps the other two executors in step, and what stays correct
    if that blanket grant is ever narrowed to scoped capabilities.

    STILL REFUSED: `privileged` and `devices`. Both are the cases whose silent
    loss is unexplainable robot behaviour rather than a visible error, which is
    the whole reason the refusal exists -- and `privileged` in particular would
    let a declaration claim a blanket grant that reads as deliberate while
    being indistinguishable from the one Edge Core already applies. `cap_drop`
    is simply out of scope: nothing declares it yet, and next to the blanket
    grant it would not do what its author expected.
    """
    params: list[str] = []

    # `isinstance(list)` before iterating, not just truthiness: a bare string
    # here iterates character by character and would emit one `--cap-add S`,
    # `--cap-add Y`, ... per letter -- a container silently granted nothing it
    # asked for, which is the failure mode the refusal above exists to avoid.
    # `config` always renders a list; this is for a hand-written label.
    raw_cap_add = service.get("cap_add")
    if isinstance(raw_cap_add, list):
        for capability in raw_cap_add:
            if not isinstance(capability, str) or not capability.strip():
                continue
            params += ["--cap-add", _substitute(capability.strip(), subs)]

    raw_ulimits = service.get("ulimits")
    if isinstance(raw_ulimits, dict):
        # Sorted, so one declaration renders one argv. `config` emits a mapping
        # and Python preserves its insertion order, which would otherwise leak
        # the author's line order into a flag sequence that is compared
        # byte-for-byte by the render check in CI.
        for name, value in sorted(raw_ulimits.items()):
            limit = _compose_ulimit_value(value)
            if limit is None:
                continue
            params += ["--ulimit", f"{name}={limit}"]

    return params


def _compose_tmpfs_params(service: Dict[str, Any], subs: Dict[str, str]) -> list[str]:
    """Translate the service-level ``tmpfs`` key into ``docker create --tmpfs`` flags.

    WHY IT IS TRANSLATED. The Spot plant's entrypoint writes the robot
    credentials to ``/run/cyberwave/spot.json``, because the upstream driver only
    reads them from a ROS parameter file, and the declaration mounts a tmpfs
    there so the plaintext password lives in RAM and never on the device disk.
    Dropping the key would land that file in the container's overlay layer on
    disk while the container still reports healthy.

    SHAPES. `docker compose config --format json` (v5.1.1, verified) does NOT
    normalise this key: ``tmpfs: /run/x:size=1m`` stays a bare string and a list
    stays a list, so both arrive. Each entry is ``PATH[:OPTIONS]`` and is passed
    through verbatim -- ``--tmpfs`` takes exactly that syntax, and ``mode=0700``
    must reach Docker as the author wrote it, not reinterpreted here.

    Anything else is refused rather than skipped. `config` itself rejects a
    non-string scalar ("services.x.tmpfs must be a string"), so a malformed
    value can only come from a hand-written label -- and for this key, emitting
    nothing is the one outcome indistinguishable from success.
    """
    raw = service.get("tmpfs")
    if raw is None:
        return []
    entries = [raw] if isinstance(raw, str) else raw
    if not isinstance(entries, list):
        raise ValueError(f"compose tmpfs must be a string or a list of strings, got {raw!r}")

    params: list[str] = []
    for entry in entries:
        if not isinstance(entry, str):
            raise ValueError(f"compose tmpfs entry must be a string, got {entry!r}")
        resolved = _substitute(entry.strip(), subs)
        # Checked after substitution so `${DIR}/x` is judged by what reaches
        # Docker. Also rejects an empty entry.
        if not resolved.startswith("/"):
            raise ValueError(f"compose tmpfs entry {entry!r} is not an absolute PATH[:OPTIONS]")
        params += ["--tmpfs", resolved]
    return params


# What `config` renders for a `type: tmpfs` volume (v5.1.1, verified); anything
# else would be dropped by the translation, so it is refused.
_TMPFS_VOLUME_KEYS = frozenset({"type", "target", "read_only", "tmpfs"})
_TMPFS_VOLUME_OPTION_KEYS = frozenset({"size", "mode"})


def _compose_tmpfs_volume_params(volume: Dict[str, Any], subs: Dict[str, str]) -> list[str]:
    """Translate a long-form ``volumes: - type: tmpfs`` entry into ``--mount``.

    Such an entry has no ``source``, so the bind-mount loop would skip it and the
    container would start with the path on disk instead of in RAM.

    ``--mount type=tmpfs`` rather than ``--tmpfs`` because that is what Compose
    itself does with the long form (a tmpfs *mount*, as opposed to the
    service-level key's HostConfig tmpfs), and because its options are
    structured instead of a kernel option string:

      ``size``  int bytes or a string like ``"1m"``; Docker's ``tmpfs-size``
                parses both.
      ``mode``  `config` renders ``mode: 0700`` as the DECIMAL int ``448``, and
                ``tmpfs-mode`` is parsed as OCTAL -- passing it through would
                mount the directory ``0700`` as ``0448``. Hence the conversion.
    """
    unknown = sorted(set(volume) - _TMPFS_VOLUME_KEYS)
    if unknown:
        raise ValueError(f"compose tmpfs volume keys {unknown} are not translated by Edge Core")
    target = volume.get("target")
    if not isinstance(target, str) or not target.strip():
        raise ValueError(f"compose tmpfs volume has no target: {volume!r}")

    fields = ["type=tmpfs", f"destination={_substitute(target.strip(), subs)}"]
    options = volume.get("tmpfs") or {}
    if not isinstance(options, dict):
        raise ValueError(f"compose tmpfs volume options must be a mapping, got {options!r}")
    unknown = sorted(set(options) - _TMPFS_VOLUME_OPTION_KEYS)
    if unknown:
        raise ValueError(f"compose tmpfs volume options {unknown} are not translated by Edge Core")

    size = options.get("size")
    if size is not None:
        # `bool` first: it is an `int`, and `size: true` would mount one byte.
        if isinstance(size, bool) or not isinstance(size, (int, str)) or not str(size).strip():
            raise ValueError(f"compose tmpfs volume size must be bytes or a string, got {size!r}")
        fields.append(f"tmpfs-size={_substitute(str(size).strip(), subs)}")
    mode = options.get("mode")
    if mode is not None:
        if isinstance(mode, bool) or not isinstance(mode, int) or mode < 0:
            raise ValueError(f"compose tmpfs volume mode must be an integer, got {mode!r}")
        fields.append(f"tmpfs-mode={mode:o}")
    if volume.get("read_only"):
        fields.append("readonly")
    return ["--mount", ",".join(fields)]


def _compose_dependency_conditions(service: Dict[str, Any]) -> dict[str, str]:
    """Map ``depends_on`` to ``{dependency: condition}``.

    ``config`` always renders the long form, but the short list form is still
    valid input, and a bare list means ``service_started`` — which is what the
    launcher does anyway, so it needs no wait.
    """
    raw = service.get("depends_on")
    if isinstance(raw, list):
        return {str(name): "service_started" for name in raw}
    if not isinstance(raw, dict):
        return {}
    conditions: dict[str, str] = {}
    for name, spec in raw.items():
        if isinstance(spec, dict):
            conditions[str(name)] = str(spec.get("condition") or "service_started")
        else:
            conditions[str(name)] = "service_started"
    return conditions


def _compose_service_params(
    service: Dict[str, Any],
    networks: Dict[str, Any],
    volumes: Dict[str, Any],
    subs: Dict[str, str],
) -> tuple[list[str], list[str]]:
    """Translate the Compose fields Edge Core's launcher understands.

    Returns ``(docker flags, networks to attach after create)``. Networking, bind
    and tmpfs mounts (`_compose_tmpfs_params`), the additive privilege grants
    (`_compose_privilege_params`) and the healthcheck are read: everything else
    about the container (restart policy, log rotation, naming) is Edge Core's to
    decide, and letting the Compose file override those would give two owners
    for one setting.
    """
    params: list[str] = []
    extra_networks: list[str] = []

    if "runtime" in service:
        if service["runtime"] != "nvidia":
            raise ValueError(f"unsupported Compose runtime {service['runtime']!r}")
        params += ["--runtime", "nvidia"]

    network_mode = service.get("network_mode")
    if isinstance(network_mode, str) and network_mode:
        params += ["--network", _substitute(network_mode, subs)]
    else:
        # `networks: [simnet]` renders as {"simnet": None}; the real Docker
        # network name lives on the top-level networks block, which is where an
        # `external: true` name has to be looked up.
        # The first network is the one `docker create` takes; the rest are
        # connected between create and start, because the simulation plant proxy
        # deliberately spans two (Zenoh out to the cyberwave-sim plant, DDS in to
        # the ROS graph) so physics and the ROS graph never share a segment.
        #
        # "First" here is NOT the author's choice, and must not be read as one.
        # `docker compose config` renders `networks:` as a mapping sorted
        # ALPHABETICALLY, not in file order -- v5.1.1 renders
        # `networks: [zzz_first, aaa_second]` as `{"aaa_second": ..., "zzz_first":
        # ...}`. This loop's `index == 0` therefore only means "the one network
        # `docker create` can take before Docker 25", which is an artefact of the
        # CLI, not a declaration.
        #
        # Nothing in the Go2 graph depends on which of a service's networks
        # becomes eth0: both are NAT'd bridges, so egress works either way, and
        # Zenoh and DDS each discover on their own segment. `plant` resolves
        # simnet first only because `simnet` sorts before `stacknet` -- a
        # coincidence, which `test_the_plant_declares_simnet_first` in
        # drivers/tests/unitree/test_go2_compose_topology.py pins so a rename
        # that flips it fails the build instead of silently swapping eth0.
        #
        # If a stack ever genuinely needs to choose its default route, the
        # control is `--network name=x,gw-priority=N` (Docker 28+), not the order
        # of this loop.
        for index, alias in enumerate(service.get("networks") or {}):
            declared = networks.get(alias) or {}
            name = declared.get("name") if isinstance(declared, dict) else None
            resolved = _substitute(str(name or alias), subs)
            if index == 0:
                params += ["--network", resolved]
            else:
                extra_networks.append(resolved)

    for volume in service.get("volumes") or []:
        if not isinstance(volume, dict):
            continue
        if volume.get("type") == "tmpfs":
            params += _compose_tmpfs_volume_params(volume, subs)
            continue
        source = volume.get("source")
        target = volume.get("target")
        if not source or not target:
            continue
        declared_volume = volumes.get(source) or {}
        volume_name = declared_volume.get("name") if isinstance(declared_volume, dict) else None
        resolved_source = _substitute(str(volume_name or source), subs)
        mount = f"{resolved_source}:{_substitute(str(target), subs)}"
        if volume.get("read_only"):
            mount += ":ro"
        params += ["-v", mount]

    params += _compose_tmpfs_params(service, subs)

    params += _compose_privilege_params(service, subs)

    params += _compose_healthcheck_params(service.get("healthcheck"), subs)

    # WHY A DECLARATION NEEDS THIS. Docker's default stop signal is SIGTERM, and
    # the ROS 2 launcher does not act on it: measured on the Go2 sim graph, PID 1
    # `ros2 launch` ignores SIGTERM and is SIGKILLed when `docker stop` gives up
    # (21s), while the same process on SIGINT shuts its node tree down in ~1s and
    # exits 0. Every service in that graph paid the full timeout, so a teardown
    # took 95 seconds and each node died abruptly rather than shutting down --
    # which for `slam` means a map database killed mid-flush.
    #
    # Declared per service rather than baked into the images because it is a
    # property of what PID 1 is, and that is what the `command` here decides.
    stop_signal = service.get("stop_signal")
    if stop_signal:
        params += ["--stop-signal", _substitute(str(stop_signal), subs)]

    return params, extra_networks


def _order_by_dependencies(
    services: Dict[str, Dict[str, Any]],
) -> list[str]:
    """Service names in an order that starts every dependency first.

    Required, not a nicety: ``docker compose config`` emits services
    alphabetically, so following document order would start ``bridges`` before
    ``plant``. Health *gating* is a separate follow-up — this only fixes the
    sequence.

    A dependency that is not part of this variant is ignored rather than fatal:
    the assertions in the driver tests already reject that, and refusing to boot
    a robot over it would be a worse failure than starting in a slightly wrong
    order. A cycle raises, because there is no defensible order for one.
    """
    ordered: list[str] = []
    visiting: set[str] = set()

    def visit(name: str) -> None:
        if name in ordered or name not in services:
            return
        if name in visiting:
            raise ValueError(f"depends_on cycle through service {name!r}")
        visiting.add(name)
        for dependency in services[name].get("depends_on") or {}:
            visit(dependency)
        visiting.discard(name)
        ordered.append(name)

    for name in services:
        visit(name)
    return ordered


# A driver image built by CI pins every sibling to an immutable tag and records,
# per service, which placeholder that tag replaced: `x-cyberwave.pinned_from`.
# The marker lives inside the per-service `x-cyberwave` mapping because Edge Core
# refuses a graph that declares any other key it does not translate (see
# `_TRANSLATED_SERVICE_KEYS`), so a new top-level service key would stop every
# deployed Edge Core from starting a pinned image. Inside `x-cyberwave`, an Edge
# Core that predates this reads only `prefer_gpu` / `gpu` and ignores the rest.
_PINNED_FROM_KEY = "pinned_from"


def _explicit_pin_overrides(
    channel_tag: Optional[str],
    moveit_tag: Optional[str],
    sim_proxy_tag: Optional[str] = None,
) -> Dict[str, str]:
    """Placeholder values a caller or operator set EXPLICITLY, by placeholder name.

    Only an argument or an environment variable counts. The image's own label,
    the tag in its reference and the deployment-environment default do not: those
    are what a pinned graph already replaces, and treating them as overrides would
    un-pin every graph on every start.

    This is the same argument-then-environment order `_resolve_channel_tag`,
    `_resolve_moveit_tag` and `_resolve_sim_proxy_tag` use, so a graph pinned with
    `CYBERWAVE_DRIVER_CHANNEL_TAG` or `CYBERWAVE_SIM_PROXY_TAG` (the sim E2E
    harness does exactly that) is repointed the same way whether the image names
    its siblings by placeholder or by pinned tag.
    """
    candidates = {
        "CW_CHANNEL_TAG": (channel_tag, CHANNEL_TAG_ENV),
        _MOVEIT_TAG_SUBSTITUTION: (moveit_tag, MOVEIT_TAG_ENV),
        "CW_SIM_PROXY_TAG": (sim_proxy_tag, SIM_PROXY_TAG_ENV),
    }
    overrides: Dict[str, str] = {}
    for placeholder, (argument, env_name) in candidates.items():
        value = (argument or "").strip() or os.environ.get(env_name, "").strip()
        if value:
            overrides[placeholder] = value
    return overrides


def _retag(image: str, tag: str) -> str:
    """*image* with its tag replaced by *tag*.

    The tag is whatever follows the last ``:`` that comes after the last ``/``,
    so a registry port (``registry:5000/repo``) is not mistaken for one. A digest
    reference has no tag to replace and is returned unchanged.
    """
    if "@" in image:
        return image
    head, slash, tail = image.rpartition("/")
    repo = tail.rsplit(":", 1)[0]
    return f"{head}{slash}{repo}:{tag}"


#: A graph opts in to its twin's own DDS domain with ``x-cyberwave.ros_domain``.
#: The value is ``per_twin``: every service that declares ``ROS_DOMAIN_ID`` gets
#: :func:`ros_domain_id_for_twin`. The compose file keeps its legacy literal
#: ``ROS_DOMAIN_ID``, so an Edge Core that predates this key ignores it and
#: starts the graph exactly as before, instead of passing an unknown
#: ``${CW_ROS_DOMAIN_ID}`` through to the containers.
_ROS_DOMAIN_EXTENSION_KEY = "ros_domain"
_PER_TWIN_ROS_DOMAIN = "per_twin"


def _service_env(
    service: Dict[str, Any], subs: Dict[str, str], ros_domain: str | None
) -> Dict[str, str]:
    """A service's rendered environment, on the graph's own DDS domain if it has one.

    Only a service that already declares ``ROS_DOMAIN_ID`` is moved: one that
    does not speak DDS has no domain to change.
    """
    env = {
        key: _substitute(value, subs)
        for key, value in _compose_env(service.get("environment")).items()
    }
    if ros_domain is not None and "ROS_DOMAIN_ID" in env:
        env["ROS_DOMAIN_ID"] = ros_domain
    return env


def _graph_ros_domain(doc: Dict[str, Any], twin_uuid: str) -> str | None:
    """The ``ROS_DOMAIN_ID`` this graph's services get, or None to keep theirs.

    Derived here, only for a graph that opted in, so a malformed
    ``CYBERWAVE_ROS_DOMAIN_ID`` fails the graphs that would use it and no other.
    """
    extension = doc.get("x-cyberwave") or {}
    if not isinstance(extension, dict):
        return None
    requested = extension.get(_ROS_DOMAIN_EXTENSION_KEY)
    if requested is None:
        return None
    if requested != _PER_TWIN_ROS_DOMAIN:
        raise ValueError(
            f"unsupported x-cyberwave.{_ROS_DOMAIN_EXTENSION_KEY} {requested!r}; "
            f"expected {_PER_TWIN_ROS_DOMAIN!r}"
        )
    # No twin (a preflight render, a sim harness without one): keep the file's.
    if not twin_uuid:
        return None
    return str(ros_domain_id_for_twin(twin_uuid))


def _specs_from_compose(
    doc: Dict[str, Any],
    subs: Dict[str, str],
    pin_overrides: Optional[Dict[str, str]] = None,
    twin_uuid: str = "",
) -> tuple[list[_ServiceSpec], dict[str, str], list[str]] | None:
    """Map a rendered Compose document onto ``_ServiceSpec`` objects.

    Returns the same ``(services, shared_env, shared_params)`` triple as
    :func:`_get_driver_services` so the launch path downstream is identical. The
    Compose document carries no shared env or params of its own — anchors are
    already expanded into each service by ``config`` — so both are empty and
    every value is per-service.

    *pin_overrides* maps a placeholder name to an explicitly requested tag (see
    :func:`_explicit_pin_overrides`). A service whose image CI pinned to an
    immutable tag and marked ``x-cyberwave.pinned_from`` is retagged when its
    placeholder has an override, so pinning a graph keeps working after CI has
    replaced the placeholders with literal tags. Unmarked images are untouched.
    """
    raw_services = doc.get("services")
    if not isinstance(raw_services, dict) or not raw_services:
        return None
    networks = doc.get("networks") if isinstance(doc.get("networks"), dict) else {}
    volumes = doc.get("volumes") if isinstance(doc.get("volumes"), dict) else {}

    ros_domain = _graph_ros_domain(doc, twin_uuid)

    specs: list[_ServiceSpec] = []
    for name in _order_by_dependencies(raw_services):
        service = raw_services[name]
        if not isinstance(service, dict):
            raise ValueError(f"compose service {name!r} is not a mapping")
        unsupported = sorted(
            set(service) - _TRANSLATED_SERVICE_KEYS - _EDGE_CORE_OWNED_SERVICE_KEYS
        )
        if unsupported:
            raise ValueError(
                f"compose service {name!r} declares {unsupported}, which Edge Core "
                "does not translate. Refusing the whole graph rather than starting "
                "it without them: a container that silently lacks a device, a "
                "capability or a privilege still reports healthy, so the loss "
                "would surface as unexplained robot behaviour instead of an error."
            )

        image = service.get("image")
        if not image or not isinstance(image, str):
            raise ValueError(f"compose service {name!r} has no image")

        raw_command = service.get("command")
        command: list[str] | None = None
        if isinstance(raw_command, list):
            command = [_substitute(str(part), subs) for part in raw_command]
        elif isinstance(raw_command, str) and raw_command:
            # Compose allows a bare string; Edge Core always execs a list.
            command = ["/bin/sh", "-c", _substitute(raw_command, subs)]

        extension = service.get("x-cyberwave") or {}
        if not isinstance(extension, dict):
            extension = {}

        # Older hosts accept the extension and retain their prefer_gpu behavior.
        # Normalise it here so both declarations use the same runtime validation.
        if "runtime" in extension:
            if "runtime" in service and service["runtime"] != extension["runtime"]:
                raise ValueError(f"compose service {name!r} declares conflicting runtimes")
            service = {**service, "runtime": extension["runtime"]}

        try:
            params, extra_networks = _compose_service_params(service, networks, volumes, subs)
        except ValueError as exc:
            # The translators refuse a malformed value without knowing which
            # service carried it; the log line has to say.
            raise ValueError(f"compose service {name!r}: {exc}") from exc

        resolved_image = _substitute(image, subs)
        pinned_from = extension.get(_PINNED_FROM_KEY)
        if pin_overrides and isinstance(pinned_from, str) and pinned_from in pin_overrides:
            overridden = _retag(resolved_image, pin_overrides[pinned_from])
            if overridden != resolved_image:
                logger.info(
                    "compose service %r: %s pinned by the image, overridden to %s (explicit %s)",
                    name,
                    resolved_image,
                    overridden,
                    pinned_from,
                )
            resolved_image = overridden

        specs.append(
            _ServiceSpec(
                image=resolved_image,
                name=name,
                command=command,
                env=_service_env(service, subs, ros_domain),
                params=params,
                declared_image=image,
                block_package=extension.get("block")
                if isinstance(extension.get("block"), str)
                else None,
                prefer_gpu="runtime" not in service and bool(extension.get("prefer_gpu", False)),
                gpu_spec=str(extension.get("gpu", "all")),
                extra_networks=extra_networks,
                depends_on=_compose_dependency_conditions(service),
            )
        )

    return specs, {}, []


def services_for_twin_blocks(
    twin_uuid: str, specs: list[_ServiceSpec], shared_env: dict[str, str]
) -> list[_ServiceSpec]:
    """Publish the active graph's resolved slots and omit defaults claimed on this edge."""
    from . import blocks

    slots = {
        spec.block_package: replace(spec, env={**shared_env, **spec.env})
        for spec in specs
        if spec.block_package
    }
    skipped = blocks.set_twin_slots(twin_uuid, slots)
    if not skipped:
        return specs
    return [
        replace(spec, depends_on={k: v for k, v in spec.depends_on.items() if k not in skipped})
        for spec in specs
        if spec.name not in skipped
    ]


def select_driver_image(
    drivers: Dict[str, Dict[str, Any]],
    *,
    child_registry_ids: Optional[set[str]] = None,
) -> str:
    """The driver image a twin's ``drivers`` metadata names for THIS host.

    The public entry point for orchestrators outside Edge Core that resolve the
    same twin metadata. cyberwave-sim needs it: the graph it starts is declared
    by the driver image's Compose labels, so it has to name the image before it
    can read them, and it must pick the same one the robot would rather than
    reimplement the platform matching (the drift that would cause — a cloud node
    reading labels off the Jetson variant of an image — is silent, because both
    variants declare a plausible graph).

    Same resolution order as the robot path: a child-registry match, then
    platform-specific keys (``linux-aarch64-jetson``, ``linux-x86_64``,
    ``linux``), then ``default``.

    Raises ``ValueError`` when the matched profile names no single
    ``docker_image`` — which includes a profile written in the multi-service
    ``services`` form, whose flat list of containers has no variants and so
    cannot answer "which image declares this graph".
    """
    image, _params, _prefer_gpu, _gpu = _get_best_driver_image_and_params(
        drivers, child_registry_ids=child_registry_ids
    )
    return image


def _resolve_compose_variant(variant: Optional[str]) -> tuple[str, str]:
    """Return ``(variant name, where it came from)``.

    Precedence: an explicit argument, then ``CYBERWAVE_DRIVER_COMPOSE_VARIANT``,
    then :data:`DEFAULT_COMPOSE_VARIANT`. The source is returned so the caller
    can log it — when a twin comes up with the wrong set of containers, "which
    variant did this process pick, and why" is the first question.
    """
    if variant:
        return variant, "argument"
    from_env = os.environ.get(COMPOSE_VARIANT_ENV, "").strip()
    if from_env:
        return from_env, COMPOSE_VARIANT_ENV
    return DEFAULT_COMPOSE_VARIANT, "default"


def _label_forensics(payload: str, *, edge: int = 60) -> str:
    """Length, digest and both ends of a label that failed to parse.

    Only ever called on a failure path. A healthy run must not print this: the
    decoded graph is kilobytes, and the CI step that surfaces these logs is
    size-capped -- burying a real verdict under a base64 dump is the exact
    failure mode that cost this suite two diagnostic rounds already.

    Length is the primary signal. Truncation and quote-stripping both show up as
    a payload that is *nearly* right, and comparing the number against what CI
    rendered settles in one read what a JSONDecodeError offset only hints at. The
    digest lets two sides be compared without shipping the payload itself.
    """
    digest = hashlib.sha256(payload.encode("utf-8", "replace")).hexdigest()[:12]
    if len(payload) <= edge * 2:
        return f"len={len(payload)} sha256={digest} body={payload!r}"
    return f"len={len(payload)} sha256={digest} head={payload[:edge]!r} tail={payload[-edge:]!r}"


def _resolve_channel_tag(
    image: str,
    labels: Dict[str, str],
    channel_tag: Optional[str] = None,
) -> tuple[str, str]:
    """Return ``(channel tag, where it came from)``.

    Precedence: an explicit argument, then :data:`CHANNEL_TAG_ENV`, then a release
    tag in the image reference (:data:`_RELEASE_IMAGE_TAG`), then the image's
    ``io.cyberwave.image.channel-tag`` label, then any other tag in the reference.
    The source is returned so the caller can log it.

    A release tag is the version the user chose, so it outranks the label, which
    records only the train the image was BUILT in. Any other tag is a last resort:
    a re-tagged PR build (`humble-pr-123-sha-abc`) still carries
    `channel-tag=humble-dev`, and there the label is the truthful one.
    """
    if channel_tag:
        return channel_tag, "argument"
    from_env = os.environ.get(CHANNEL_TAG_ENV, "").strip()
    if from_env:
        return from_env, CHANNEL_TAG_ENV
    ref_tag = image.rsplit(":", 1)[1] if ":" in image else ""
    if ref_tag and _RELEASE_IMAGE_TAG.match(ref_tag):
        return ref_tag, "image reference (release tag)"
    from_label = labels.get(_CHANNEL_TAG_LABEL, "")
    if from_label:
        return from_label, _CHANNEL_TAG_LABEL
    if ref_tag:
        return ref_tag, "image reference"
    return "", "unset"


#: Edge Core's environment variable that pins every declared graph on this host
#: to one ROS domain, overriding the per-twin domain below.
ROS_DOMAIN_ID_ENV = "CYBERWAVE_ROS_DOMAIN_ID"

#: The domain every graph shared before it was derived per twin. Excluded from
#: the derived range so a new graph never lands beside an older image still on it.
LEGACY_ROS_DOMAIN_ID = 42

#: Derived domains are 1..101: ROS 2's recommended range on Linux (higher ids'
#: ports fall into the ephemeral range), without the default 0.
_ROS_DOMAIN_ID_MIN = 1
_ROS_DOMAIN_ID_MAX = 101


def ros_domain_id_for_twin(twin_uuid: str) -> int:
    """The ROS domain a twin's declared graph runs on.

    Every service of the graph is host-networked (or on the twin's own bridge
    network) and must share one domain; graphs of OTHER twins, on this host or
    anywhere on the LAN, must not, or their discovery traffic and identically
    named frames (`link1` on every Piper) leak into each other's DDS graph.
    So the domain is spread over the range from the twin's UUID: random across
    twins, stable across restarts. It is not collision-free -- two twins can
    hash to the same domain -- which is what an explicit
    ``CYBERWAVE_ROS_DOMAIN_ID`` is for until domains are negotiated on the LAN.
    """
    pinned = os.environ.get(ROS_DOMAIN_ID_ENV, "").strip()
    if pinned:
        try:
            domain = int(pinned)
        except ValueError:
            raise ValueError(
                f"{ROS_DOMAIN_ID_ENV}={pinned!r} is not an integer DDS domain"
            ) from None
        if not 0 <= domain <= 232:
            raise ValueError(f"{ROS_DOMAIN_ID_ENV}={pinned!r} is outside DDS domains 0..232")
        return domain
    span = _ROS_DOMAIN_ID_MAX - _ROS_DOMAIN_ID_MIN  # one slot fewer: 42 is skipped
    digest = hashlib.sha256(twin_uuid.strip().lower().encode()).digest()
    domain = _ROS_DOMAIN_ID_MIN + int.from_bytes(digest[:8], "big") % span
    return domain + 1 if domain >= LEGACY_ROS_DOMAIN_ID else domain


def _resolve_sim_proxy_tag(sim_proxy_tag: Optional[str] = None) -> tuple[str, str]:
    """Return ``(sim-proxy tag, where it came from)``.

    Precedence mirrors :func:`_resolve_channel_tag` -- explicit argument, then
    the env var, then a default -- so the two trains are resolved and logged the
    same way. The source is returned for the same reason: when a graph comes up
    on the wrong images, "which train, and why" is the question, and every
    sibling is a plausible image that pulls and runs.

    NO IMAGE LABEL in the chain, unlike the channel tag. The label
    ``io.cyberwave.image.channel-tag`` belongs to the driver image whose graph is
    being read, and it records the DRIVER's train; ros2-sim-proxy is a different
    image from a different workflow, so that label can say nothing about it.
    Reading it here is precisely the bug this function exists to fix.

    The default is the deployment environment because that is what the proxy's
    branch pushes publish. An unknown or unset environment falls back to ``dev``
    rather than ``latest``, which is never published -- the same trade
    ``declared_topology._resolve_image()`` makes for the sim runtime image.
    """
    if sim_proxy_tag:
        return sim_proxy_tag, "argument"
    from_env = os.environ.get(SIM_PROXY_TAG_ENV, "").strip()
    if from_env:
        return from_env, SIM_PROXY_TAG_ENV
    environment = (
        (os.environ.get("CYBERWAVE_ENVIRONMENT") or os.environ.get("ENVIRONMENT") or "")
        .strip()
        .lower()
    )
    if environment in _PUBLISHED_PROXY_ENVIRONMENTS:
        return environment, "CYBERWAVE_ENVIRONMENT"
    return _FALLBACK_PROXY_TAG, "default"


def _resolve_moveit_tag(
    labels: Dict[str, str],
    channel_tag: str,
    moveit_tag: Optional[str] = None,
) -> tuple[str, str]:
    """Return ``(ros2-moveit tag, where it came from)``, or ``("", reason)``.

    Precedence: explicit argument, then :data:`MOVEIT_TAG_ENV`, then the driver
    image's :data:`_MOVEIT_TAG_LABEL`, then a tag derived from the driver's own
    channel tag plus the deployment environment.

    The derivation is deliberately narrow: it reads a ros distro that is ALREADY
    in *channel_tag* and pairs it with this environment's suffix. It never
    invents one. A piper driver's channel tag is `dev` -- no distro anywhere in
    it -- so this returns ``""`` and the caller must refuse rather than render
    `ros2-moveit:dev`, an image that has never been published.

    Returning empty rather than a plausible-looking guess is the whole point. An
    unresolved or wrong image tag is SILENT: `docker create` accepts it and the
    failure surfaces at `docker start`, several phases and one health-gate budget
    later, as a graph that will not come up. That is exactly how the Go2's sim
    plant was unpullable on every run before `CW_SIM_PROXY_TAG` existed.
    """
    if moveit_tag:
        return moveit_tag, "argument"
    from_env = os.environ.get(MOVEIT_TAG_ENV, "").strip()
    if from_env:
        return from_env, MOVEIT_TAG_ENV
    from_label = labels.get(_MOVEIT_TAG_LABEL, "").strip()
    if from_label:
        return from_label, _MOVEIT_TAG_LABEL

    # `startswith`, not a substring test: `humble` must come from the front of
    # `humble-pr-4001-sha-abc`, not from a sha that happens to spell a distro.
    distro = next(
        (d for d in _MOVEIT_ROS_DISTROS if channel_tag.startswith(d)),
        "",
    )
    if not distro:
        return "", (
            f"unresolved: driver channel tag {channel_tag!r} carries no ros distro "
            f"and the image declares no {_MOVEIT_TAG_LABEL}"
        )
    environment = (
        (os.environ.get("CYBERWAVE_ENVIRONMENT") or os.environ.get("ENVIRONMENT") or "")
        .strip()
        .lower()
    )
    if environment not in _MOVEIT_ENVIRONMENT_SUFFIX:
        return "", (
            f"unresolved: no {_MOVEIT_TAG_LABEL} on the image and environment "
            f"{environment!r} is not one ros2-moveit publishes for"
        )
    return f"{distro}{_MOVEIT_ENVIRONMENT_SUFFIX[environment]}", "CYBERWAVE_ENVIRONMENT"


def compose_substitutions(
    *,
    channel_tag: str,
    twin_uuid: str = "",
    sim_proxy_tag: Optional[str] = None,
    moveit_tag: Optional[str] = None,
    navigation_bundle: Optional[str] = None,
    navigation_config_profile: Optional[str] = None,
    navigation_ros_distro: Optional[str] = None,
    navigation_profile: Optional[str] = None,
) -> Dict[str, str]:
    """Every ``${NAME}`` a rendered declaration may carry, and what it becomes.

    One function because there are two callers, and when they were two literals
    they drifted: the sim-scenario harness resolves the same declaration to
    start the plant itself, and a key added here but not there reached a
    container as the LITERAL ``${CW_TWIN_NS}``. Nothing rejected it -- it became
    a ROS namespace of that name, and the first thing to notice was a topic
    probe failing on ``//odom``.

    ``CW_SIM_PROXY_TAG`` is the sim plant's image tag. It is NOT
    ``CW_CHANNEL_TAG``: ros2-sim-proxy is built by a different workflow, with a
    tag grammar that carries no ROS distro, so the driver stack's channel never
    names a tag it publishes. See :func:`_resolve_sim_proxy_tag`.


    ``CW_TWIN_NS`` is the ROS namespace every service in a twin's graph shares,
    built by exactly the transformation the driver images' ``docker-entrypoint``
    applies to CYBERWAVE_TWIN_UUID -- lowercase, dashes to underscores, ``twin_``
    prefix. A service whose image has that entrypoint needs nothing; one whose
    image does not (the sim plant runs ros2-sim-proxy) sets ROS_NAMESPACE from
    this.

    ``CW_MOVEIT_TAG`` is the arms' autonomy service, and a THIRD train for the
    same structural reason as the second -- see :func:`_resolve_moveit_tag`.
    Unlike the other two it is set only when it RESOLVES: it is the one tag that
    cannot always be derived (a piper driver's channel tag carries no ros
    distro), and callers refuse a declaration that needs an unresolvable one
    rather than render an image reference that has never been published.
    """
    substitutions = {
        "CW_CHANNEL_TAG": channel_tag,
        # Optional, but it must still be substituted when absent. Leaving the
        # plain Compose placeholder intact would pass the literal
        # ``${ZENOH_CONNECT}`` to the container. An empty value preserves the
        # normal peer-to-peer scouting topology; a configured value pins every
        # participant to the same router and avoids multicast discovery races
        # during a cold restart.
        "ZENOH_CONNECT": os.environ.get("ZENOH_CONNECT", ""),
        "ZENOH_MODE": os.environ.get("ZENOH_MODE", ""),
    }
    # A SECOND train, resolved separately -- see `_resolve_sim_proxy_tag`. Always
    # present rather than conditional: an unrendered `${CW_SIM_PROXY_TAG}` would
    # reach docker as a literal image tag, which is the same class of failure as
    # the `${CW_TWIN_NS}` namespace above, and just as quiet.
    substitutions["CW_SIM_PROXY_TAG"] = _resolve_sim_proxy_tag(sim_proxy_tag)[0]
    # Absent when unresolved, deliberately. Every other key here is always
    # present because it can always be computed; this one cannot, and a key
    # mapped to "" would render `ros2-moveit:` -- which docker parses, accepts at
    # `create`, and fails at `start`. Left ABSENT, `_substitute` leaves the
    # literal `${CW_MOVEIT_TAG}` in place and logs it -- and
    # `get_image_declared_services` refuses the declaration before it gets that
    # far, so no caller has to notice the difference.
    if moveit_tag:
        substitutions[_MOVEIT_TAG_SUBSTITUTION] = moveit_tag
    navigation_values = {
        _NAVIGATION_BUNDLE_SUBSTITUTION: navigation_bundle,
        "CW_CONFIG_PROFILE": navigation_config_profile,
        "CW_ROS_DISTRO": navigation_ros_distro,
        "CW_NAVIGATION_PROFILE": navigation_profile,
    }
    substitutions.update({name: value for name, value in navigation_values.items() if value})
    if twin_uuid:
        substitutions["CW_TWIN8"] = twin_uuid[:8]
        substitutions["CW_TWIN_NS"] = "twin_" + twin_uuid.lower().replace("-", "_")
    return substitutions


def get_image_declared_services(
    image: str,
    *,
    variant: Optional[str] = None,
    twin_uuid: str = "",
    channel_tag: Optional[str] = None,
    moveit_tag: Optional[str] = None,
    materialize_navigation_bundle: bool = True,
    adopt_navigation_bundle: bool = False,
) -> tuple[list[_ServiceSpec], dict[str, str], list[str]] | None:
    """Service graph *image* declares for *variant*, or None when it declares none.

    *image* must already be pulled — the labels are read with
    ``docker image inspect``, so this runs after the driver image is on disk and
    before the sibling images it names are pulled.

    *twin_uuid* resolves ``${CW_TWIN8}``, which the simulation variant uses to
    name its per-twin ROS network. Same 8-character prefix Edge Core already uses
    for container names, so the two stay legible side by side in ``docker ps``.
    It also resolves ``${CW_TWIN_NS}`` -- ``twin_<uuid with underscores>``, the
    ROS namespace the graph shares.

    *channel_tag* resolves ``${CW_CHANNEL_TAG}``, the train the sibling images
    come from. Normally left to the image's own label; pass it (or set
    :data:`CHANNEL_TAG_ENV`) to pin a whole graph to one train, which a test that
    pins a single image must do or it silently tests one image out of four.

    A graph CI has pinned names literal immutable tags instead of those
    placeholders and marks each such service ``x-cyberwave.pinned_from``. An
    explicit *channel_tag* / *moveit_tag* argument, or :data:`CHANNEL_TAG_ENV`,
    :data:`MOVEIT_TAG_ENV` and :data:`SIM_PROXY_TAG_ENV`, still repoints the
    services that placeholder stood for (see :func:`_explicit_pin_overrides`);
    without one the pinned tags run as written.

    *moveit_tag* resolves ``${CW_MOVEIT_TAG}`` for the arm graphs, whose autonomy
    service (``ros2-moveit``) is on a third train -- see
    :func:`_resolve_moveit_tag`. A declaration that names it and cannot resolve
    it is REFUSED here rather than rendered, which is the one case where this
    function returns None for something that is a genuine misconfiguration rather
    than an older image. A graph that never mentions the placeholder -- the Go2's,
    and every metadata-driven twin -- is unaffected.

    When the graph declares ``x-cyberwave.navigation_bundle``, resolution also
    materializes that driver-owned directory into a content-addressed Docker
    volume and substitutes its name into the graph. This is intentionally fatal
    on error: an explicitly declared robot profile must never degrade to an
    intelligence image's implicit defaults.

    Diagnostic callers may pass ``materialize_navigation_bundle=False`` to
    inspect the declared service graph without creating volumes or containers.
    ``adopt_navigation_bundle=True`` reuses a bundle volume a running container
    already mounts; see :func:`_materialize_navigation_bundle` for when that is
    safe.

    None rather than an exception for every "this image says nothing" case: an
    image built before these labels existed is not an error, it simply falls
    through to the twin-metadata path.
    """
    labels = _image_labels(image)
    if labels is None:
        return None
    schema_raw = labels.get(_COMPOSE_SCHEMA_LABEL, "")
    if not schema_raw:
        return None
    try:
        schema = int(schema_raw)
    except ValueError:
        schema = 0
    if schema != _SUPPORTED_COMPOSE_SCHEMA:
        # Refuse rather than guess. A newer image may use x-cyberwave keys this
        # edge-core would silently drop, and starting a partial graph is worse
        # than falling back to metadata.
        logger.error(
            "Image %s declares compose schema %r; this edge-core supports %d. "
            "Falling back to twin metadata.",
            image,
            schema_raw,
            _SUPPORTED_COMPOSE_SCHEMA,
        )
        return None

    name, source = _resolve_compose_variant(variant)
    encoded = labels.get(f"{_COMPOSE_LABEL_PREFIX}.{name}", "")
    raw = ""
    if encoded:
        try:
            raw = base64.b64decode(encoded, validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            logger.exception(
                "Image %s has a compose label for variant %r that is not base64 (%s)",
                image,
                name,
                _label_forensics(encoded),
            )
            return None
    if not raw or raw == "{}":
        # Naming the source tells the two very different causes apart: an image
        # that genuinely ships only one variant, versus a typo in
        # CYBERWAVE_DRIVER_COMPOSE_VARIANT on this host.
        logger.error(
            "Image %s declares compose schema %d but no variant %r (from %s)",
            image,
            schema,
            name,
            source,
        )
        return None

    try:
        doc = json.loads(raw)
    except json.JSONDecodeError:
        # The traceback carries the character offset; on its own that says where
        # the reader gave up and nothing about why. This label reached a consumer
        # 88 characters short -- `docker/build-push-action` CSV-parses build-args,
        # and a comma-delimited field that is ENTIRELY one quoted token loses its
        # quotes, so 44 quote pairs vanished and the JSON failed at exactly the
        # first stripped pair. Length plus the two ends make that shape visible
        # here instead of requiring the image config blob to be pulled by hand,
        # and the digest lets a reader compare against what CI rendered.
        logger.exception(
            "Image %s has a malformed compose label for variant %r (%s)",
            image,
            name,
            _label_forensics(raw),
        )
        return None
    if not isinstance(doc, dict):
        logger.error("Image %s compose label for %r is not an object", image, name)
        return None

    # Taken before the arguments are rebound below: an explicit value is the only
    # thing that may repoint a graph CI has already pinned to literal tags.
    pin_overrides = _explicit_pin_overrides(channel_tag, moveit_tag)
    channel_tag, channel_source = _resolve_channel_tag(image, labels, channel_tag)
    proxy_tag, proxy_source = _resolve_sim_proxy_tag()
    moveit_tag, moveit_source = _resolve_moveit_tag(labels, channel_tag, moveit_tag)
    # Reject unresolved graph-wide prerequisites before navigation bundle
    # materialization, the most expensive and only mutating resolution step.
    if not moveit_tag and _MOVEIT_TAG_PLACEHOLDER in raw:
        logger.error(
            "Image %s declares a %r graph that needs ${%s}, which did not resolve "
            "(%s). Refusing rather than starting `ros2-moveit:${%s}` literally: "
            "docker accepts that at create and fails it at start, one health-gate "
            "budget later. Pin it with %s, or rebuild the driver image so it "
            "carries the %s label.",
            image,
            name,
            _MOVEIT_TAG_SUBSTITUTION,
            moveit_source,
            _MOVEIT_TAG_SUBSTITUTION,
            MOVEIT_TAG_ENV,
            _MOVEIT_TAG_LABEL,
        )
        return None

    try:
        navigation_bundle = _navigation_bundle_spec(doc)
        bundle_volume = ""
        config_profile = ""
        navigation_ros_distro = ""
        if navigation_bundle is not None:
            config_profile = labels.get(_NAVIGATION_CONFIG_PROFILE_LABEL, "").strip()
            if not config_profile:
                raise ValueError(f"image is missing {_NAVIGATION_CONFIG_PROFILE_LABEL}")
            navigation_ros_distro = labels.get(_NAVIGATION_ROS_DISTRO_LABEL, "").strip()
            if not navigation_ros_distro:
                raise ValueError(f"image is missing {_NAVIGATION_ROS_DISTRO_LABEL}")
            if config_profile != navigation_ros_distro and not (
                config_profile == "jetson" and navigation_ros_distro == "humble"
            ):
                raise ValueError(
                    "navigation config profile "
                    f"{config_profile!r} does not match ROS distro "
                    f"{navigation_ros_distro!r}"
                )
    except ValueError as exc:
        raise RuntimeError(f"invalid navigation bundle in {image!r}: {exc}") from exc

    navigation_profile = ""
    if navigation_bundle is not None:
        navigation_profile = f"{navigation_bundle[1].rstrip('/')}/{navigation_bundle[2]}"

    # Validate/render the full graph before copying a potentially multi-GB
    # image-owned bundle. A declaration rejected below must have no Docker
    # volume side effects.
    preflight_substitutions = compose_substitutions(
        channel_tag=channel_tag,
        twin_uuid=twin_uuid,
        sim_proxy_tag=proxy_tag,
        moveit_tag=moveit_tag,
        navigation_bundle="cyberwave-navigation-preflight" if navigation_bundle else None,
        navigation_config_profile=config_profile or None,
        navigation_ros_distro=navigation_ros_distro or None,
        navigation_profile=navigation_profile or None,
    )
    try:
        resolved = _specs_from_compose(
            doc, preflight_substitutions, pin_overrides, twin_uuid=twin_uuid
        )
    except ValueError:
        logger.exception("Image %s declares an unusable compose graph for %r", image, name)
        return None

    if navigation_bundle is not None and materialize_navigation_bundle:
        try:
            bundle_volume, bundle_digest = _materialize_navigation_bundle(
                image, navigation_bundle, adopt_existing=adopt_navigation_bundle
            )
        except ValueError as exc:
            raise RuntimeError(f"invalid navigation bundle in {image!r}: {exc}") from exc
        logger.info(
            "navigation-bundle image=%s variant=%s schema=%d volume=%s "
            "digest=%s profile=%s target=%s",
            image,
            name,
            _SUPPORTED_NAVIGATION_BUNDLE_SCHEMA,
            bundle_volume,
            bundle_digest,
            navigation_bundle[2],
            navigation_bundle[1],
        )
        substitutions = compose_substitutions(
            channel_tag=channel_tag,
            twin_uuid=twin_uuid,
            sim_proxy_tag=proxy_tag,
            moveit_tag=moveit_tag,
            navigation_bundle=bundle_volume,
            navigation_config_profile=config_profile,
            navigation_ros_distro=navigation_ros_distro,
            navigation_profile=navigation_profile,
        )
        # Preflight already proved the graph shape; this pass only replaces the
        # placeholder volume with the materialized one.
        resolved = _specs_from_compose(doc, substitutions, pin_overrides, twin_uuid=twin_uuid)

    if resolved is not None:
        logger.info(
            "Using image-declared topology from %s (variant=%s from %s, channel=%s "
            "from %s, sim-proxy=%s from %s, moveit=%s from %s): %s",
            image,
            name,
            source,
            channel_tag or "<unset>",
            channel_source,
            proxy_tag,
            proxy_source,
            moveit_tag or "<unused>",
            moveit_source,
            ", ".join(spec.name for spec in resolved[0]),
        )
    return resolved
