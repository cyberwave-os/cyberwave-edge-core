"""Blocks on the edge: parsing, reconcile, env, wiring, and the cloud ``run`` entry point."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import types
from collections import deque
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from cyberwave_edge_core import (
    blocks,
    container_spec,
    driver_credentials,
    driver_launcher,
    driver_selection,
    startup,
)

ENV_UUID = "env-1"
TWIN_UUID = "twin-1"
PINNED_IMAGE = "registry.example:5000/blocks/nav2@sha256:" + "a" * 64


def _raw(uuid: str = "b1", **overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "uuid": uuid,
        "package": "pinocchio",
        "version": "0.4.2",
        "image": "cyberwaveos/pinocchio:0.4.2",
        "params": {"map": "office"},
        "twin_uuid": TWIN_UUID,
        "environment_uuid": ENV_UUID,
    }
    entry.update(overrides)
    return entry


def _entry(uuid: str = "b1", **overrides: Any) -> blocks.BlockEntry:
    entry = blocks.parse_entry(_raw(uuid, **overrides))
    assert entry is not None
    return entry


def _argv_env(argv: list[str]) -> dict[str, str]:
    env = {}
    for flag, value in zip(argv, argv[1:]):
        if flag == "-e":
            key, _, val = value.partition("=")
            env[key] = val
    return env


def _argv_labels(argv: list[str]) -> dict[str, str]:
    labels = {}
    for flag, value in zip(argv, argv[1:]):
        if flag == "--label":
            key, _, val = value.partition("=")
            labels[key] = val
    return labels


# --------------------------------------------------------------------------- parsing


class TestParsing:
    @pytest.mark.parametrize("value", ["true", "false", 1, 0, None, [], {}])
    def test_requires_driver_slot_rejects_non_boolean_values(self, value):
        assert blocks.parse_entry(_raw(requires_driver_slot=value)) is None

    def test_requires_driver_slot_is_explicit_release_metadata(self):
        assert _entry().requires_driver_slot is False
        assert _entry(requires_driver_slot=False).requires_driver_slot is False
        assert _entry(requires_driver_slot=True).requires_driver_slot is True

    def test_twin_block(self):
        entry = _entry()
        assert entry.uuid == "b1"
        assert entry.twin_uuid == TWIN_UUID
        assert entry.params == {"map": "office"}
        assert entry.container_name == "cyberwave-block-b1"

    def test_environment_block_has_no_twin(self):
        assert _entry(twin_uuid=None).twin_uuid is None

    def test_missing_params_is_empty(self):
        raw = _raw()
        del raw["params"]
        assert blocks.parse_entry(raw).params == {}

    @pytest.mark.parametrize(
        "raw",
        [
            "not-a-dict",
            None,
            _raw(uuid=""),
            _raw(image=None),
            _raw(environment_uuid=" "),
            _raw(params=["x"]),
            _raw(twin_uuid=7),
            _raw(twin_uuid=""),
        ],
    )
    def test_malformed_entries_are_skipped(self, raw):
        assert blocks.parse_entry(raw) is None

    def test_parse_entries_skips_bad_and_duplicate(self):
        entries = blocks.parse_entries([_raw("a"), {"uuid": "bad"}, _raw("a"), _raw("b")])
        assert [entry.uuid for entry in entries] == ["a", "b"]

    def test_parse_entries_of_non_list(self):
        assert blocks.parse_entries(None) == []


# ------------------------------------------------------------------------- spec hash


class TestSpecHash:
    def test_requiring_a_driver_slot_changes_the_hash_without_restarting_legacy_entries(self):
        legacy = _entry()
        assert blocks.spec_hash(legacy) == "2bdd43c6193c5c0e"
        assert blocks.spec_hash(legacy) == blocks.spec_hash(_entry(requires_driver_slot=False))
        assert blocks.spec_hash(legacy) != blocks.spec_hash(_entry(requires_driver_slot=True))

    def test_stable_across_key_order(self):
        a = _entry(params={"x": 1, "y": {"b": 2, "a": 1}})
        b = _entry(params={"y": {"a": 1, "b": 2}, "x": 1})
        env = {"CYBERWAVE_MQTT_HOST": "h", "CYBERWAVE_BASE_URL": "u"}
        assert blocks.spec_hash(a, env) == blocks.spec_hash(b, dict(reversed(env.items())))

    @pytest.mark.parametrize(
        "change",
        [
            {"image": "cyberwaveos/ros2-nav2:humble-0.4.3"},
            {"params": {"map": "lab"}},
            {"twin_uuid": "twin-2"},
            {"twin_uuid": None},
        ],
    )
    def test_spec_changes_change_hash(self, change):
        assert blocks.spec_hash(_entry()) != blocks.spec_hash(_entry(**change))

    def test_non_secret_env_changes_hash(self):
        entry = _entry()
        assert blocks.spec_hash(entry, {"CYBERWAVE_MQTT_HOST": "a"}) != blocks.spec_hash(
            entry, {"CYBERWAVE_MQTT_HOST": "b"}
        )

    def test_rotated_secrets_do_not_change_hash(self):
        entry = _entry()
        assert blocks.spec_hash(
            entry, {"CYBERWAVE_API_KEY": "a", "CYBERWAVE_MQTT_PASSWORD": "a"}
        ) == blocks.spec_hash(entry, {"CYBERWAVE_API_KEY": "b", "CYBERWAVE_MQTT_PASSWORD": "b"})


# ----------------------------------------------------------------------- container env


@pytest.fixture
def control_plane(monkeypatch):
    monkeypatch.setattr(
        driver_launcher,
        "control_plane_env",
        lambda runtime_environment: {
            "CYBERWAVE_MQTT_HOST": "mqtt.example",
            "CYBERWAVE_MQTT_PORT": "8883",
            "CYBERWAVE_ENVIRONMENT": runtime_environment,
            "CYBERWAVE_API_KEY": "edge-token-from-env",
            "CYBERWAVE_TWIN_UUID": "forwarded-should-not-win",
        },
    )
    monkeypatch.setattr(driver_launcher, "control_plane_base_url", lambda: "https://api.example")
    monkeypatch.setattr(
        startup,
        "get_runtime_env_var",
        lambda name, default=None: "dev" if name == "CYBERWAVE_ENVIRONMENT" else default,
    )


class TestEnv:
    @pytest.mark.parametrize("twin_uuid", [TWIN_UUID, None])
    def test_cloud_forwards_only_supported_control_plane_settings(self, twin_uuid):
        transport = {
            "CYBERWAVE_API_KEY": "workload-token",
            "CYBERWAVE_API_URL": "https://api.example/api/v1",
            "CYBERWAVE_BASE_URL": "https://api.example",
            "CYBERWAVE_API_TIMEOUT": "15",
            "CYBERWAVE_ENVIRONMENT": "dev",
            "CYBERWAVE_MQTT_HOST": "mqtt.example",
            "CYBERWAVE_MQTT_PORT": "8883",
            "CYBERWAVE_MQTT_USERNAME": "workload-user",
            "CYBERWAVE_MQTT_PASSWORD": "workload-password",
            "CYBERWAVE_MQTT_USE_TLS": "false",
            "CYBERWAVE_MQTT_TLS_CA_CERT": "/certs/ca.pem",
            "CYBERWAVE_MQTT_PROTOCOL": "5",
            "CYBERWAVE_MQTT_TOPIC_PREFIX": "dev/",
            "CYBERWAVE_TOPIC_PREFIX": "fallback/",
            "CYBERWAVE_MQTT_CONNECT_TIMEOUT": "10",
            "CYBERWAVE_MQTT_CONNECT_ATTEMPTS": "3",
        }
        supervisor = {
            "CYBERWAVE_AUTH_TOKEN": "supervisor-token",
            "CYBERWAVE_NODE_SECRET": "node-secret",
            "CYBERWAVE_SIM_EDGE_CONFIG_DIR": "/host/credentials",
            "CYBERWAVE_SIM_RUNNER_BASE_URL": "http://127.0.0.1:8000",
            "CYBERWAVE_SDK_AUTO_ATTACH_CONTROLLER": "1",
            container_spec.CLOUD_NODE_ID_ENV: "node-1",
            container_spec.WORKLOAD_UUID_ENV: "wl-1",
            "CYBERWAVE_TWIN_UUID": "wrong-twin",
            "CYBERWAVE_ENVIRONMENT_UUID": "wrong-environment",
            "CYBERWAVE_BLOCK_PARAMS": "wrong-params",
            "CYBERWAVE_WORKSPACE_ID": "node-workspace",
        }
        entry = _entry(twin_uuid=twin_uuid)

        env = blocks.cloud_env(entry, {**transport, **supervisor})

        assert env == {**transport, **blocks.block_env(entry)}

    @pytest.mark.parametrize("placement", ["edge", "cloud"])
    @pytest.mark.parametrize(
        ("port", "flag", "expected"),
        [
            (None, None, None),
            ("1883", None, None),
            ("8883", None, "true"),
            ("8883", "false", "false"),
            ("8883", "", ""),
        ],
    )
    def test_tls_keeps_existing_port_and_flag_defaults(
        self, control_plane, monkeypatch, placement, port, flag, expected
    ):
        supplied = {}
        if port is not None:
            supplied["CYBERWAVE_MQTT_PORT"] = port
        if flag is not None:
            supplied["CYBERWAVE_MQTT_USE_TLS"] = flag
        if placement == "edge":
            monkeypatch.setattr(driver_launcher, "control_plane_env", lambda _env: supplied)
            env = blocks.edge_env(_entry())
        else:
            env = blocks.cloud_env(_entry(), supplied)
            # Cloud forwarding has always discarded blank environment values.
            if flag == "":
                expected = "true"
        assert env.get("CYBERWAVE_MQTT_USE_TLS") == expected
        assert env.get("CYBERWAVE_MQTT_PORT") == port

    def test_twin_block_env(self, control_plane):
        env = blocks.edge_env(_entry())
        assert env["CYBERWAVE_BLOCK_UUID"] == "b1"
        assert json.loads(env["CYBERWAVE_BLOCK_PARAMS"]) == {"map": "office"}
        assert env["CYBERWAVE_ENVIRONMENT_UUID"] == ENV_UUID
        assert env["CYBERWAVE_TWIN_UUID"] == TWIN_UUID
        assert env["CYBERWAVE_BASE_URL"] == env["CYBERWAVE_API_URL"] == "https://api.example"
        assert env["CYBERWAVE_MQTT_HOST"] == "mqtt.example"
        assert env["CYBERWAVE_MQTT_USE_TLS"] == "true"
        assert env["CYBERWAVE_ENVIRONMENT"] == "dev"
        assert "CYBERWAVE_API_KEY" not in env

    def test_a_block_learns_what_it_provides(self, control_plane):
        entry = _entry(provides=["navigate.pose.v1", "", 3, "localization.v1"])
        assert entry.provides == ("navigate.pose.v1", "localization.v1")
        env = blocks.edge_env(entry)
        assert env["CYBERWAVE_BLOCK_PROVIDES"] == "navigate.pose.v1,localization.v1"
        assert "CYBERWAVE_BLOCK_PROVIDES" not in blocks.edge_env(_entry())

    def test_environment_block_env_has_no_twin(self, control_plane, monkeypatch):
        monkeypatch.setattr(driver_launcher, "control_plane_env", lambda _env: {})
        env = blocks.edge_env(_entry(twin_uuid=None))
        assert "CYBERWAVE_TWIN_UUID" not in env
        assert env["CYBERWAVE_ENVIRONMENT_UUID"] == ENV_UUID

    def test_twin_block_gets_the_twin_scoped_credential(self, monkeypatch):
        seen: dict[str, Any] = {}

        def resolve(**kwargs):
            seen.update(kwargs)
            return SimpleNamespace(api_key="twin-scoped")

        monkeypatch.setattr(driver_launcher, "_resolve_driver_credential", resolve)
        assert blocks.resolve_api_key(_entry(), "edge-token") == "twin-scoped"
        assert seen["twin_uuid"] == TWIN_UUID
        assert seen["token"] == "edge-token"
        assert seen["image"] == _entry().image

    def test_twin_block_without_credential(self, monkeypatch):
        monkeypatch.setattr(driver_launcher, "_resolve_driver_credential", lambda **kw: None)
        assert blocks.resolve_api_key(_entry(), "edge-token") is None

    def test_environment_block_gets_the_edge_token(self, monkeypatch):
        def fail(**kwargs):
            raise AssertionError("an environment block has no twin credential")

        monkeypatch.setattr(driver_launcher, "_resolve_driver_credential", fail)
        assert blocks.resolve_api_key(_entry(twin_uuid=None), "edge-token") == "edge-token"


# ------------------------------------------------------------------------- reconcile


@pytest.fixture(autouse=True)
def reports(monkeypatch):
    """Every status report, as ``(block_uuid, status, message)``; none reach a backend."""
    sent: list[tuple[str, str, str]] = []

    def post(block_uuid, body):
        sent.append((block_uuid, body["status"], body["message"]))
        return blocks.SENT

    monkeypatch.setattr(blocks, "_post_status", post)
    monkeypatch.setattr(blocks, "REPORTER", blocks.StatusReporter())
    monkeypatch.setattr(blocks, "_slots", {})
    monkeypatch.setattr(blocks, "_claims", {})
    monkeypatch.setattr(blocks, "_latest", None)
    monkeypatch.setattr(blocks, "_pending", None)
    monkeypatch.setattr(blocks, "_reconcile_failures", {})
    return sent


class FakeDocker:
    """Containers by name: ``{"labels": {...}, "status": "running"}``."""

    def __init__(self, monkeypatch, containers: dict[str, dict[str, Any]] | None = None):
        self.containers = dict(containers or {})
        self.launched: list[list[str]] = []
        self.extra_networks: list[tuple[str, ...]] = []
        self.removed: list[str] = []
        self.pulled: list[str] = []
        self.launch_ok = True
        self.pull_ok = True
        monkeypatch.setattr(blocks.docker_helpers, "docker_available", lambda: True)
        monkeypatch.setattr(blocks.docker_helpers, "docker_names_with_label", self.names_with)
        monkeypatch.setattr(blocks.docker_helpers, "docker_inspect", self.inspect)
        monkeypatch.setattr(
            blocks.docker_helpers,
            "docker_inspect_containers",
            lambda names: {name: self.inspect(name) for name in names if name in self.containers},
        )
        monkeypatch.setattr(
            blocks.docker_helpers,
            "docker_container_exists",
            lambda name: name in self.containers,
        )
        monkeypatch.setattr(blocks, "_remove", self.remove)
        monkeypatch.setattr(blocks, "_uses_local_build", lambda image: False)
        monkeypatch.setattr(blocks, "ensure_image", self.pull)
        monkeypatch.setattr(blocks, "edge_env", lambda entry: blocks.block_env(entry))
        monkeypatch.setattr(
            blocks,
            "_resolve_edge_credential",
            lambda entry, token: driver_credentials.DriverCredential(
                api_key=f"key-for-{token}", scoped=False
            ),
        )
        import cyberwave_edge_core.docker_launch as docker_launch

        monkeypatch.setattr(docker_launch, "launch_detached_container", self.launch)

    def names_with(self, label):
        key, sep, value = label.partition("=")
        return {
            name
            for name, c in self.containers.items()
            if key in c["labels"] and (not sep or c["labels"][key] == value)
        }

    def inspect(self, name):
        c = self.containers.get(name)
        if c is None:
            return None
        return {"Config": {"Labels": c["labels"]}, "State": {"Status": c["status"]}}

    def remove(self, name):
        self.removed.append(name)
        self.containers.pop(name, None)
        return True

    def pull(self, image):
        self.pulled.append(image)
        return self.pull_ok

    def launch(self, *, container_name, run_argv, on_failure, **kwargs):
        self.launched.append(run_argv)
        self.extra_networks.append(tuple(kwargs.get("extra_networks", ())))
        if not self.launch_ok:
            on_failure("boom", "container_unhealthy")
            return False
        self.containers[container_name] = {"labels": _argv_labels(run_argv), "status": "running"}
        return True


def _running(entry: blocks.BlockEntry) -> dict[str, Any]:
    digest = blocks.spec_hash(entry, blocks.block_env(entry), edge_twin_credentials=True)
    return {"labels": blocks.block_labels(entry, digest), "status": "running"}


class TestReconcile:
    @pytest.mark.parametrize("image", [_raw()["image"], PINNED_IMAGE])
    def test_starts_a_new_block(self, monkeypatch, image):
        docker = FakeDocker(monkeypatch)
        entry = _entry(image=image)
        result = blocks.reconcile([entry], "edge-token")

        assert result.started == ["cyberwave-block-b1"]
        assert docker.pulled == [entry.image]
        (argv,) = docker.launched
        assert argv[:4] == ["docker", "run", "--detach", "--name"]
        assert argv[4] == "cyberwave-block-b1"
        assert argv[argv.index("--network") + 1] == "host"
        assert argv[argv.index("--restart") + 1] == "unless-stopped"
        assert argv[-1] == entry.image
        labels = _argv_labels(argv)
        assert labels[blocks.UUID_LABEL] == "b1"
        assert labels[blocks.TWIN_LABEL] == TWIN_UUID
        assert labels[blocks.SPEC_HASH_LABEL] == blocks.spec_hash(
            entry, blocks.block_env(entry), edge_twin_credentials=True
        )
        assert not any(key.startswith(container_spec.EDGE_LABEL_PREFIX) for key in labels)
        env = _argv_env(argv)
        assert env["CYBERWAVE_API_KEY"] == "key-for-edge-token"
        assert env["CYBERWAVE_TWIN_UUID"] == TWIN_UUID

    def test_environment_block_has_empty_twin_label(self, monkeypatch):
        docker = FakeDocker(monkeypatch)
        blocks.reconcile([_entry(twin_uuid=None)], "edge-token")
        assert _argv_labels(docker.launched[0])[blocks.TWIN_LABEL] == ""

    def test_keeps_an_unchanged_running_block(self, monkeypatch):
        entry = _entry()
        docker = FakeDocker(monkeypatch, {entry.container_name: _running(entry)})
        result = blocks.reconcile([entry], "edge-token")

        assert result.kept == ["cyberwave-block-b1"]
        assert docker.launched == [] and docker.removed == [] and docker.pulled == []

    def test_recreates_a_changed_block(self, monkeypatch):
        old = _entry(image="cyberwaveos/ros2-nav2:humble-0.4.1")
        docker = FakeDocker(monkeypatch, {old.container_name: _running(old)})
        new = _entry()
        result = blocks.reconcile([new], "edge-token")

        assert result.started == ["cyberwave-block-b1"]
        assert docker.removed == ["cyberwave-block-b1"]
        assert docker.launched[0][-1] == new.image

    def test_recreates_a_stopped_block_with_the_same_spec(self, monkeypatch):
        entry = _entry()
        stopped = {**_running(entry), "status": "exited"}
        docker = FakeDocker(monkeypatch, {entry.container_name: stopped})
        assert blocks.reconcile([entry], "edge-token").started == ["cyberwave-block-b1"]
        assert len(docker.launched) == 1

    def test_removes_blocks_no_longer_desired(self, monkeypatch):
        keep, gone = _entry("keep"), _entry("gone")
        docker = FakeDocker(
            monkeypatch,
            {
                keep.container_name: _running(keep),
                gone.container_name: _running(gone),
                "cyberwave-driver-x": {
                    "labels": {"io.cyberwave.edge.twin": "x"},
                    "status": "running",
                },
            },
        )
        result = blocks.reconcile([keep], "edge-token")

        assert result.removed == ["cyberwave-block-gone"]
        assert result.kept == ["cyberwave-block-keep"]
        assert "cyberwave-driver-x" in docker.containers

    def test_empty_list_removes_every_block(self, monkeypatch):
        a, b = _entry("a"), _entry("b")
        docker = FakeDocker(
            monkeypatch, {a.container_name: _running(a), b.container_name: _running(b)}
        )
        result = blocks.reconcile([], "edge-token")
        assert sorted(result.removed) == ["cyberwave-block-a", "cyberwave-block-b"]
        assert docker.containers == {}

    def test_unlisted_containers_are_not_removed(self, monkeypatch):
        gone = _entry("gone")
        docker = FakeDocker(monkeypatch, {gone.container_name: _running(gone)})
        monkeypatch.setattr(blocks.docker_helpers, "docker_names_with_label", lambda label: None)
        assert blocks.reconcile([], "edge-token").removed == []
        assert gone.container_name in docker.containers

    def test_failed_pull_does_not_launch(self, monkeypatch):
        docker = FakeDocker(monkeypatch)
        docker.pull_ok = False
        result = blocks.reconcile([_entry()], "edge-token")
        assert result.failed == ["cyberwave-block-b1"]
        assert docker.launched == []

    def test_local_build_is_not_pulled(self, monkeypatch):
        docker = FakeDocker(monkeypatch)
        monkeypatch.setattr(blocks, "_uses_local_build", lambda image: True)
        assert blocks.reconcile([_entry()], "edge-token").started == ["cyberwave-block-b1"]
        assert docker.pulled == []

    def test_missing_credential_does_not_launch(self, monkeypatch):
        docker = FakeDocker(monkeypatch)
        monkeypatch.setattr(blocks, "_resolve_edge_credential", lambda entry, token: None)
        assert blocks.reconcile([_entry()], "edge-token").failed == ["cyberwave-block-b1"]
        assert docker.launched == []

    def test_failed_launch_is_reported(self, monkeypatch):
        docker = FakeDocker(monkeypatch)
        docker.launch_ok = False
        assert blocks.reconcile([_entry()], "edge-token").failed == ["cyberwave-block-b1"]

    def test_one_failing_block_does_not_stop_the_others(self, monkeypatch):
        FakeDocker(monkeypatch)

        def env(entry):
            if entry.uuid == "bad":
                raise RuntimeError("boom")
            return blocks.block_env(entry)

        monkeypatch.setattr(blocks, "edge_env", env)
        result = blocks.reconcile([_entry("bad"), _entry("good")], "edge-token")
        assert result.failed == ["cyberwave-block-bad"]
        assert result.started == ["cyberwave-block-good"]

    def test_no_docker(self, monkeypatch):
        monkeypatch.setattr(blocks.docker_helpers, "docker_available", lambda: False)
        assert blocks.reconcile([_entry()], "edge-token").failed == ["cyberwave-block-b1"]


def _slot(**overrides):
    fields = {
        "name": "nav2",
        "image": "default-nav2:old",
        "params": ["--network", "stack-twin-1", "-v", "maps:/maps", "--health-cmd", "ready"],
        "env": {"ROS_DOMAIN_ID": "71", "CW_TWIN_NS": "twin_1"},
        "command": ["ros2", "launch", "navigation.py", "profile:=indoor"],
        "extra_networks": ["sim-twin-1"],
    }
    fields.update(overrides)
    return driver_selection._ServiceSpec(**fields)


def _slot_entry(package="ros2-nav2", **overrides):
    return _entry(
        package=package,
        **{
            "image": f"cyberwaveos/{package}:humble-0.4.2",
            "requires_driver_slot": True,
            **overrides,
        },
    )


class TestSlotLaunch:
    @pytest.mark.parametrize("image", ["cyberwaveos/ros2-nav2:humble-0.4.2", PINNED_IMAGE])
    def test_reconcile_runs_translated_compose_wiring_with_block_image(self, monkeypatch, image):
        docker = FakeDocker(monkeypatch)
        entry = _slot_entry(image=image, provides=["navigate.pose.v1"])
        default = blocks.docker_helpers.driver_container_name(TWIN_UUID, "nav2")
        docker.containers[default] = {
            "labels": {container_spec.TWIN_LABEL: TWIN_UUID},
            "status": "running",
        }
        doc = {
            "services": {
                "nav2": {
                    "image": "default:${CW_CHANNEL_TAG}",
                    "networks": {"stack": {}, "sim": {}},
                    "volumes": [{"source": "maps", "target": "/maps", "read_only": True}],
                    "environment": {
                        "ROS_DOMAIN_ID": "71",
                        "CW_TWIN_NS": "${CW_TWIN_NS}",
                        "BUNDLE": "${CW_NAVIGATION_BUNDLE}",
                        "CYBERWAVE_BLOCK_UUID": "forged",
                        "CYBERWAVE_TWIN_UUID": "forged",
                        "CYBERWAVE_ENVIRONMENT_UUID": "forged",
                        "CYBERWAVE_API_KEY": "wrong-driver-token",
                    },
                    "command": ["navigate", "${CW_NAVIGATION_PROFILE}", "${CW_CONFIG_PROFILE}"],
                    "healthcheck": {"test": ["CMD-SHELL", "ready ${CW_TWIN8}"]},
                    "x-cyberwave": {"block": "nav2"},
                }
            },
            "networks": {
                "stack": {"name": "stack-${CW_TWIN8}"},
                "sim": {"name": "sim-${CW_TWIN8}"},
            },
            "volumes": {"maps": {"name": "maps-${CW_TWIN8}"}},
        }
        specs, _, _ = driver_selection._specs_from_compose(
            doc,
            {
                "CW_CHANNEL_TAG": "humble-dev",
                "CW_TWIN8": "twin-1",
                "CW_TWIN_NS": "twin_1",
                "CW_NAVIGATION_BUNDLE": "office",
                "CW_NAVIGATION_PROFILE": "indoor",
                "CW_CONFIG_PROFILE": "robot",
            },
        )
        (slot,) = specs
        claims = []
        monkeypatch.setattr(blocks, "slot_for", lambda candidate: slot)
        monkeypatch.setattr(blocks, "remember_claim", lambda *args: claims.append(args))
        assert blocks.reconcile([entry], "edge-token").started == [entry.container_name]
        (argv,) = docker.launched
        assert argv[argv.index("--name") + 1] == entry.container_name
        assert argv[argv.index("--network") + 1] == "stack-twin-1"
        assert "--privileged" not in argv
        assert argv[argv.index("-v") + 1] == "maps-twin-1:/maps:ro"
        assert argv[argv.index("--health-cmd") + 1] == "ready twin-1"
        assert argv[-4:] == [entry.image, "navigate", "indoor", "robot"]
        assert docker.extra_networks == [("sim-twin-1",)]
        assert docker.removed == [default, entry.container_name]
        assert claims == [(entry,)]
        env = _argv_env(argv)
        assert env["ROS_DOMAIN_ID"] == "71"
        assert env["CW_TWIN_NS"] == "twin_1"
        assert env["BUNDLE"] == "office"
        assert env["CYBERWAVE_BLOCK_UUID"] == entry.uuid
        assert env["CYBERWAVE_TWIN_UUID"] == TWIN_UUID
        assert env["CYBERWAVE_ENVIRONMENT_UUID"] == ENV_UUID
        assert env["CYBERWAVE_BLOCK_PROVIDES"] == "navigate.pose.v1"
        assert env["CYBERWAVE_API_KEY"] == "key-for-edge-token"
        labels = _argv_labels(argv)
        assert labels == {
            **blocks.block_labels(
                entry,
                blocks.spec_hash(entry, blocks.block_env(entry), slot, edge_twin_credentials=True),
            ),
            blocks.SLOT_LABEL: f"{entry.twin_uuid}/{entry.package}",
        }

    def test_trusted_control_plane_wins_over_shared_slot_defaults(self, monkeypatch, control_plane):
        trusted_edge_env = blocks.edge_env
        docker = FakeDocker(monkeypatch)
        monkeypatch.setattr(blocks, "edge_env", trusted_edge_env)
        slot = _slot(
            env={
                "CYBERWAVE_BASE_URL": "https://stale.example",
                "CYBERWAVE_API_URL": "https://stale.example",
                "CYBERWAVE_MQTT_HOST": "stale.example",
                "CYBERWAVE_MQTT_PORT": "1883",
                "CYBERWAVE_MQTT_USE_TLS": "false",
                "CYBERWAVE_MQTT_PASSWORD": "stale-password",
                "CYBERWAVE_AUTH_URL": "https://stale.example/auth",
                "CYBERWAVE_ENVIRONMENT": "production",
                "CYBERWAVE_API_KEY": "stale-token",
                "CYBERWAVE_MAP_DIR": "/maps",
                "ROS_DOMAIN_ID": "71",
            }
        )
        monkeypatch.setattr(blocks, "slot_for", lambda candidate: slot)
        entry = _slot_entry()
        assert blocks.reconcile([entry], "t").started == [entry.container_name]
        env = _argv_env(docker.launched[0])
        assert env["CYBERWAVE_BASE_URL"] == env["CYBERWAVE_API_URL"] == "https://api.example"
        assert env["CYBERWAVE_MQTT_HOST"] == "mqtt.example"
        assert env["CYBERWAVE_MQTT_PORT"] == "8883"
        assert env["CYBERWAVE_MQTT_USE_TLS"] == "true"
        assert env["CYBERWAVE_ENVIRONMENT"] == "dev"
        assert env["CYBERWAVE_API_KEY"] == "key-for-t"
        assert "CYBERWAVE_MQTT_PASSWORD" not in env
        assert "CYBERWAVE_AUTH_URL" not in env
        assert env["CYBERWAVE_MAP_DIR"] == "/maps"
        assert env["ROS_DOMAIN_ID"] == "71"

    def test_kept_slotted_block_removes_default_and_clears_restart_tracking(self, monkeypatch):
        entry, slot = _slot_entry(), _slot()
        digest = blocks.spec_hash(entry, blocks.block_env(entry), slot, edge_twin_credentials=True)
        default = blocks.docker_helpers.driver_container_name(TWIN_UUID, slot.name)
        docker = FakeDocker(
            monkeypatch,
            {
                entry.container_name: {
                    "labels": blocks.block_labels(entry, digest),
                    "status": "running",
                },
                default: {"labels": {container_spec.TWIN_LABEL: TWIN_UUID}, "status": "running"},
            },
        )
        forgotten = []
        monkeypatch.setattr(startup, "_forget_driver_container", forgotten.append)
        monkeypatch.setattr(blocks, "slot_for", lambda candidate: slot)
        assert blocks.reconcile([entry], "t").kept == [entry.container_name]
        assert docker.removed == forgotten == [default]
        assert docker.launched == []

    @pytest.mark.parametrize("failure", ["pull", "credential"])
    def test_failed_preparation_keeps_the_default(self, monkeypatch, failure):
        entry, slot = _slot_entry(), _slot()
        default = blocks.docker_helpers.driver_container_name(TWIN_UUID, slot.name)
        docker = FakeDocker(
            monkeypatch,
            {default: {"labels": {container_spec.TWIN_LABEL: TWIN_UUID}, "status": "running"}},
        )
        monkeypatch.setattr(blocks, "slot_for", lambda candidate: slot)
        if failure == "pull":
            docker.pull_ok = False
        else:
            monkeypatch.setattr(blocks, "_resolve_edge_credential", lambda *args: None)
        assert blocks.reconcile([entry], "t").failed == [entry.container_name]
        assert default in docker.containers
        assert docker.removed == docker.launched == []

    def test_default_is_only_removed_after_image_resolution(self, monkeypatch):
        docker = FakeDocker(monkeypatch)
        entry, slot = _slot_entry(), _slot()
        default = blocks.docker_helpers.driver_container_name(TWIN_UUID, slot.name)
        docker.containers[default] = {
            "labels": {container_spec.TWIN_LABEL: TWIN_UUID},
            "status": "running",
        }
        monkeypatch.setattr(blocks, "slot_for", lambda candidate: slot)
        original_pull = docker.pull

        def pull(image):
            assert default in docker.containers
            return original_pull(image)

        monkeypatch.setattr(blocks, "ensure_image", pull)
        assert blocks.reconcile([entry], "t").started == [entry.container_name]
        assert default not in docker.containers

    def test_other_twins_colliding_default_is_not_removed(self, monkeypatch):
        docker = FakeDocker(monkeypatch)
        entry, slot = _slot_entry(), _slot()
        default = blocks.docker_helpers.driver_container_name(TWIN_UUID, slot.name)
        docker.containers[default] = {
            "labels": {container_spec.TWIN_LABEL: "another-twin"},
            "status": "running",
        }
        monkeypatch.setattr(blocks, "slot_for", lambda candidate: slot)
        assert blocks.reconcile([entry], "t").failed == [entry.container_name]
        assert docker.removed == docker.launched == []

    def test_default_removal_failure_does_not_launch(self, monkeypatch):
        docker = FakeDocker(monkeypatch)
        entry, slot = _slot_entry(), _slot()
        default = blocks.docker_helpers.driver_container_name(TWIN_UUID, slot.name)
        docker.containers[default] = {
            "labels": {container_spec.TWIN_LABEL: TWIN_UUID},
            "status": "running",
        }
        monkeypatch.setattr(blocks, "slot_for", lambda candidate: slot)
        monkeypatch.setattr(blocks, "_remove", lambda name: False)
        assert blocks.reconcile([entry], "t").failed == [entry.container_name]
        assert docker.launched == []

    @pytest.mark.parametrize(
        "override",
        [
            {"params": ["--network", "changed"]},
            {"command": ["navigate", "outdoors"]},
            {"env": {"ROS_DOMAIN_ID": "72"}},
            {"extra_networks": ["new-sim"]},
        ],
    )
    def test_hash_covers_all_effective_slot_wiring(self, override):
        entry = _entry()
        assert blocks.spec_hash(entry, {}, _slot()) != blocks.spec_hash(
            entry, {}, _slot(**override)
        )

    def test_hash_ignores_slot_image_and_rotated_secrets(self):
        entry = _entry()
        a = _slot(env={"ROS_DOMAIN_ID": "71", "CYBERWAVE_API_KEY": "a", "PASSWORD": "a"})
        b = _slot(
            image="other-default:tag",
            env={"ROS_DOMAIN_ID": "71", "CYBERWAVE_API_KEY": "b", "PASSWORD": "b"},
        )
        assert blocks.spec_hash(entry, {}, a) == blocks.spec_hash(entry, {}, b)

    def test_slot_cannot_advertise_capabilities_absent_from_block_release(self):
        entry = _entry()
        env = blocks._slot_env(entry, {}, _slot(env={"CYBERWAVE_BLOCK_PROVIDES": "forged.v1"}))
        assert "CYBERWAVE_BLOCK_PROVIDES" not in env

    def test_slot_uses_docker_default_network_when_none_declared(self):
        argv = blocks.run_argv(_entry(), {}, {}, slot=_slot(params=[], extra_networks=[]))
        assert "--network" not in argv


class TestRequiredSlots:
    @pytest.mark.parametrize("package", ["pinocchio", "ros2-nav2", "custom-ros"])
    def test_legacy_and_explicit_false_entries_can_run_without_a_slot(self, monkeypatch, package):
        docker = FakeDocker(monkeypatch)
        entry = _entry(package=package)
        assert blocks.reconcile([entry], "token").started == [entry.container_name]
        assert blocks.reconcile(
            [_entry(package=package, requires_driver_slot=False)], "token"
        ).kept == [entry.container_name]
        assert docker.pulled == [entry.image]

    def test_the_release_flag_also_requires_a_slot_for_other_packages(self, monkeypatch):
        docker = FakeDocker(monkeypatch)
        entry = _entry(package="custom-ros", requires_driver_slot=True)
        assert blocks.reconcile([entry], "token").failed == [entry.container_name]
        assert docker.pulled == docker.launched == []

    @pytest.mark.parametrize("package", ["ros2-nav2", "ros2-slam", "ros2-moveit"])
    @pytest.mark.parametrize("twin_uuid", [TWIN_UUID, None])
    def test_missing_or_other_twins_slot_refuses_before_preparation(
        self, monkeypatch, reports, package, twin_uuid
    ):
        docker = FakeDocker(monkeypatch)
        entry = _slot_entry(package=package, twin_uuid=twin_uuid)
        blocks._slots["another-twin"] = {package: _slot()}
        monkeypatch.setattr(blocks, "edge_env", lambda e: pytest.fail("prepared without a slot"))

        result = blocks.reconcile([entry], "token")

        assert result.failed == [entry.container_name]
        assert result.started == result.kept == []
        assert docker.pulled == docker.launched == []
        assert reports[-1][:2] == (entry.uuid, blocks.FAILED)
        assert "translated driver slot" in reports[-1][2]

    @pytest.mark.parametrize("package", ["ros2-nav2", "ros2-slam", "ros2-moveit"])
    @pytest.mark.parametrize("delivery", ["discover", "ensure"])
    def test_early_desired_list_retries_only_after_its_slot_arrives(
        self, monkeypatch, reports, package, delivery
    ):
        docker = FakeDocker(monkeypatch)
        entry = _slot_entry(package=package)
        raw = _raw(package=package, image=entry.image, requires_driver_slot=True)
        monkeypatch.setattr(blocks, "_schedule_locked", lambda: None)
        monkeypatch.setattr(startup, "load_token", lambda: "token")
        if delivery == "discover":
            blocks.on_discover([raw], "token")
        else:
            blocks.handle_ensure_blocks({"blocks": [raw]})
        blocks._drain()
        assert docker.launched == docker.pulled == []
        assert reports[-1][1] == blocks.FAILED

        slot = _slot(name=package.removeprefix("ros2-"))
        assert blocks.set_twin_slots(TWIN_UUID, {package: slot}) == {slot.name}
        blocks._drain()
        assert docker.pulled == [entry.image]
        assert len(docker.launched) == 1
        assert docker.launched[0][-len(slot.command) - 1] == entry.image
        assert _argv_labels(docker.launched[0])[blocks.SLOT_LABEL] == f"{TWIN_UUID}/{package}"
        assert reports[-1][1] == blocks.RUNNING
        assert entry.uuid not in blocks._reconcile_failures

    @pytest.mark.parametrize("package", ["ros2-nav2", "ros2-slam", "ros2-moveit"])
    @pytest.mark.parametrize("remove_ok", [True, False])
    def test_restart_does_not_keep_a_standalone_copy_or_report_it_running(
        self, monkeypatch, reports, package, remove_ok
    ):
        entry = _slot_entry(package=package)
        docker = FakeDocker(monkeypatch, {entry.container_name: _running(entry)})
        if not remove_ok:
            monkeypatch.setattr(blocks, "_remove", lambda name: False)

        result = blocks.reconcile([entry], "token")
        blocks.report_health()

        assert result.failed == [entry.container_name]
        assert result.kept == result.started == []
        assert docker.launched == docker.pulled == []
        assert (entry.container_name not in docker.containers) == remove_ok
        assert result.removed == ([entry.container_name] if remove_ok else [])
        assert all(status == blocks.FAILED for _, status, _ in reports)

    def test_missing_slot_waits_for_the_twins_activation_lock(self, monkeypatch):
        entry = _slot_entry()
        docker = FakeDocker(monkeypatch, {entry.container_name: _running(entry)})
        monkeypatch.setattr(startup, "begin_driver_activation", lambda twin: False)

        result = blocks.reconcile([entry], "token")

        assert result.started == result.kept == result.failed == []
        assert docker.removed == docker.pulled == docker.launched == []

    def test_refused_retarget_restores_the_previous_twins_default(self, monkeypatch):
        old = _slot_entry()
        docker = FakeDocker(monkeypatch, {old.container_name: _running(old)})
        blocks._slots[TWIN_UUID] = {old.package: _slot()}
        blocks._claims[(TWIN_UUID, old.package)] = old.container_name
        restored = []
        monkeypatch.setattr(startup, "load_saved_fingerprint", lambda: "edge")
        monkeypatch.setattr(startup, "load_environment_uuid", lambda: ENV_UUID)

        def restore(*args, **kwargs):
            restored.append(kwargs)
            return [{"success": True, "twin_uuid": TWIN_UUID, "service_name": "nav2"}]

        monkeypatch.setattr(startup, "fetch_and_run_twin_drivers", restore)
        result = blocks.reconcile([_slot_entry(twin_uuid=None)], "token")

        assert result.failed == result.removed == [old.container_name]
        assert restored[0]["only_twin_uuids"] == {TWIN_UUID}
        assert restored[0]["only_container_names"] == {
            blocks.docker_helpers.driver_container_name(TWIN_UUID, "nav2")
        }
        assert blocks._claims == {}
        assert docker.launched == []

    def test_failed_slot_reconcile_stays_failed_until_a_successful_retry(
        self, monkeypatch, reports
    ):
        entry, slot = _slot_entry(), _slot()
        existing = _running(entry)
        existing["labels"] = blocks.block_labels(
            entry,
            blocks.spec_hash(entry, blocks.block_env(entry), slot, edge_twin_credentials=True),
        )
        default = blocks.docker_helpers.driver_container_name(TWIN_UUID, slot.name)
        docker = FakeDocker(
            monkeypatch,
            {
                entry.container_name: existing,
                default: {"labels": {container_spec.TWIN_LABEL: TWIN_UUID}, "status": "running"},
            },
        )
        blocks._slots[TWIN_UUID] = {entry.package: slot}
        monkeypatch.setattr(blocks, "_remove", lambda name: False)

        assert blocks.reconcile([entry], "token").failed == [entry.container_name]
        blocks.report_health()
        assert all(status == blocks.FAILED for _, status, _ in reports)

        monkeypatch.setattr(blocks, "_remove", docker.remove)
        assert blocks.reconcile([entry], "token").kept == [entry.container_name]
        blocks.report_health()
        assert reports[-1][1] == blocks.RUNNING


class TestSlotExclusivity:
    @pytest.mark.parametrize("exists", [True, None])
    def test_refused_default_handoff_stays_failed_until_a_successful_retry(
        self, monkeypatch, reports, exists
    ):
        entry, slot = _slot_entry(), _slot()
        existing = _running(entry)
        existing["labels"] = blocks.block_labels(
            entry,
            blocks.spec_hash(entry, blocks.block_env(entry), slot, edge_twin_credentials=True),
        )
        docker = FakeDocker(monkeypatch, {entry.container_name: existing})
        blocks._slots[TWIN_UUID] = {entry.package: slot}
        default = blocks.docker_helpers.driver_container_name(TWIN_UUID, slot.name)
        monkeypatch.setattr(
            blocks.docker_helpers,
            "docker_container_exists",
            lambda name: exists if name == default else name in docker.containers,
        )

        assert blocks.reconcile([entry], "token").failed == [entry.container_name]
        blocks.report_health()
        assert all(status == blocks.FAILED for _, status, _ in reports)
        assert entry.uuid in blocks._reconcile_failures
        assert blocks._claims == {}

        monkeypatch.setattr(
            blocks.docker_helpers, "docker_container_exists", lambda name: name in docker.containers
        )
        assert blocks.reconcile([entry], "token").kept == [entry.container_name]
        blocks.report_health()
        assert reports[-1][1] == blocks.RUNNING
        assert entry.uuid not in blocks._reconcile_failures

    @pytest.mark.parametrize(
        "error",
        [
            subprocess.TimeoutExpired("docker inspect", 10),
            subprocess.CalledProcessError(1, "docker inspect", stderr="daemon unavailable"),
            OSError("docker socket unavailable"),
        ],
    )
    @pytest.mark.parametrize("already_running", [False, True])
    def test_ambiguous_inspect_cannot_hide_an_unlabelled_default(
        self, monkeypatch, error, already_running
    ):
        real_inspect = blocks.docker_helpers.docker_inspect
        entry, slot = _entry(), _slot()
        default = blocks.docker_helpers.driver_container_name(TWIN_UUID, slot.name)
        containers = {default: {"labels": {}, "status": "running"}}
        if already_running:
            digest = blocks.spec_hash(
                entry, blocks.block_env(entry), slot, edge_twin_credentials=True
            )
            containers[entry.container_name] = {
                "labels": blocks.block_labels(entry, digest),
                "status": "running",
            }
        docker = FakeDocker(monkeypatch, containers)
        monkeypatch.setattr(blocks, "slot_for", lambda candidate: slot)

        def inspect(name):
            return real_inspect(name) if name == default else docker.inspect(name)

        def unavailable(*args, **kwargs):
            raise error

        monkeypatch.setattr(blocks.docker_helpers, "docker_inspect", inspect)
        monkeypatch.setattr(blocks.docker_helpers.subprocess, "run", unavailable)
        forgotten = MagicMock()
        monkeypatch.setattr(startup, "_forget_driver_container", forgotten)
        result = blocks.reconcile([entry], "token")
        assert result.failed == [entry.container_name]
        assert result.started == result.kept == []
        assert docker.removed == docker.launched == []
        assert default in docker.containers
        assert blocks._claims == {}
        forgotten.assert_not_called()

    def test_default_removal_success_requires_final_absence(self, monkeypatch):
        entry, slot = _entry(), _slot()
        default = blocks.docker_helpers.driver_container_name(TWIN_UUID, slot.name)
        docker = FakeDocker(
            monkeypatch,
            {default: {"labels": {container_spec.TWIN_LABEL: TWIN_UUID}, "status": "running"}},
        )
        monkeypatch.setattr(blocks, "slot_for", lambda candidate: slot)
        monkeypatch.setattr(blocks, "_remove", lambda name: True)
        result = blocks.reconcile([entry], "token")
        assert result.failed == [entry.container_name]
        assert not result.started
        assert docker.launched == []
        assert default in docker.containers
        assert blocks._claims == {}

    @pytest.mark.parametrize("exists", [True, None])
    def test_unknown_or_present_default_cannot_be_claimed(self, monkeypatch, exists):
        docker = FakeDocker(monkeypatch)
        entry, slot = _entry(), _slot()
        monkeypatch.setattr(blocks, "slot_for", lambda candidate: slot)
        monkeypatch.setattr(blocks.docker_helpers, "docker_container_exists", lambda name: exists)
        result = blocks.reconcile([entry], "token")
        assert result.failed == [entry.container_name]
        assert result.started == []
        assert docker.launched == []
        assert blocks._claims == {}

    @pytest.mark.parametrize("remaining", [True, None])
    def test_restoration_requires_definitive_block_absence(self, monkeypatch, remaining):
        entry, slot = _entry(), _slot()
        containers = {entry.container_name: _running(entry)} if remaining else {}
        docker = FakeDocker(monkeypatch, containers)
        blocks._slots[TWIN_UUID] = {entry.package: slot}
        blocks._claims[(TWIN_UUID, entry.package)] = entry.container_name
        monkeypatch.setattr(startup, "load_saved_fingerprint", lambda: "fingerprint")
        monkeypatch.setattr(startup, "load_environment_uuid", lambda: ENV_UUID)
        restore = MagicMock(
            return_value=[{"twin_uuid": TWIN_UUID, "service_name": slot.name, "success": True}]
        )
        monkeypatch.setattr(startup, "fetch_and_run_twin_drivers", restore)
        # The removal wrapper can report success when its own inspect timed out.
        monkeypatch.setattr(blocks, "_remove", lambda name: True)
        monkeypatch.setattr(
            blocks.docker_helpers, "docker_container_exists", lambda name: remaining
        )
        blocks.reconcile([], "token")
        restore.assert_not_called()
        assert blocks._claims[(TWIN_UUID, entry.package)] == entry.container_name
        # A later definitive absence check retries the same released default.
        docker.containers.clear()
        monkeypatch.setattr(blocks.docker_helpers, "docker_container_exists", lambda name: False)
        blocks.reconcile([], "token")
        restore.assert_called_once()
        assert blocks._claims == {}


class TestRequestReconcile:
    def test_latest_desired_list_wins(self, monkeypatch):
        gate = threading.Event()
        started = threading.Event()
        calls: list[list[str]] = []

        def fake_reconcile(entries, token):
            calls.append([entry.uuid for entry in entries])
            started.set()
            gate.wait(timeout=5)

        monkeypatch.setattr(blocks, "reconcile", fake_reconcile)
        blocks.request_reconcile([_entry("first")], "t")
        assert started.wait(timeout=5)
        blocks.request_reconcile([_entry("second")], "t")
        blocks.request_reconcile([_entry("third")], "t")
        gate.set()
        worker = blocks._worker
        if worker is not None:
            worker.join(timeout=5)

        assert calls == [["first"], ["third"]]
        assert blocks._worker is None


# ---------------------------------------------------------------- handler and discover


@pytest.fixture
def captured(monkeypatch):
    calls: list[tuple[list[str], str]] = []
    monkeypatch.setattr(
        blocks,
        "request_reconcile",
        lambda entries, token: calls.append(([entry.uuid for entry in entries], token)),
    )
    return calls


class TestHandler:
    def test_registered_as_builtin_edge_command(self):
        assert startup._EDGE_COMMAND_HANDLERS[blocks.ENSURE_COMMAND] is blocks.handle_ensure_blocks

    def test_ensure_blocks_reconciles_with_the_edge_token(self, monkeypatch, captured):
        monkeypatch.setattr(startup, "_EDGE_COMMAND_HANDLERS", dict(startup._EDGE_COMMAND_HANDLERS))
        monkeypatch.setattr(startup, "_HANDLED_EDGE_COMMAND_REQUEST_IDS", deque(maxlen=1024))
        monkeypatch.setattr(startup, "load_token", lambda: "edge-token")
        payload = {"command": "ensure_blocks", "request_id": "r1", "blocks": [_raw("a"), "bad"]}

        assert startup.handle_edge_command(payload) is True
        assert startup.handle_edge_command(payload) is False  # deduped by request_id
        assert captured == [(["a"], "edge-token")]

    def test_null_blocks_leave_containers_alone(self, monkeypatch, captured):
        monkeypatch.setattr(startup, "load_token", lambda: "edge-token")
        blocks.handle_ensure_blocks({"command": "ensure_blocks", "blocks": None})
        assert captured == []

    def test_no_token(self, monkeypatch, captured):
        monkeypatch.setattr(startup, "load_token", lambda: None)
        blocks.handle_ensure_blocks({"blocks": [_raw()]})
        assert captured == []


def _discover(monkeypatch, response: dict) -> dict:
    sent: dict = {}
    host_metrics = types.ModuleType("cyberwave.edge.host_metrics")
    host_metrics.read_host_facts = lambda: types.SimpleNamespace(to_dict=dict)
    monkeypatch.setitem(sys.modules, "cyberwave.edge.host_metrics", host_metrics)
    monkeypatch.setattr(startup, "get_or_create_fingerprint", lambda: "fp-test")

    def discover(**kwargs):
        sent.update(kwargs)
        return response

    client = types.SimpleNamespace(edges=types.SimpleNamespace(discover=discover))
    monkeypatch.setattr(startup, "Cyberwave", lambda *args, **kwargs: client)
    assert startup._post_host_facts_once("test-token") is True
    return sent["host_facts"]


class TestDiscover:
    def test_advertises_the_capability(self, monkeypatch, captured):
        facts = _discover(monkeypatch, {"twins": []})
        assert blocks.CAPABILITY in facts["capabilities"]
        assert blocks.CAPABILITY == "blocks"

    def test_missing_key_does_nothing(self, monkeypatch, captured):
        _discover(monkeypatch, {"twins": []})
        assert captured == []

    def test_null_does_nothing(self, monkeypatch, captured):
        _discover(monkeypatch, {"twins": [], "blocks": None})
        assert captured == []

    def test_empty_list_reconciles_to_nothing(self, monkeypatch, captured):
        _discover(monkeypatch, {"twins": [], "blocks": []})
        assert captured == [([], "test-token")]

    def test_list_reconciles(self, monkeypatch, captured):
        _discover(monkeypatch, {"twins": [], "blocks": [_raw("a"), _raw("b", twin_uuid=None)]})
        assert captured == [(["a", "b"], "test-token")]

    def test_a_failing_hook_does_not_fail_the_upload(self, monkeypatch):
        def boom(blocks_value, token):
            raise RuntimeError("boom")

        monkeypatch.setattr(blocks, "on_discover", boom)
        _discover(monkeypatch, {"twins": [], "blocks": []})


# ------------------------------------------------------------------- cloud entry point


class FakeCloudDocker:
    def __init__(self, monkeypatch, exit_code: str = "3\n"):
        self.calls: list[list[str]] = []
        self.exit_code = exit_code
        self.stopped: list[str] = []
        self.removed: list[str] = []
        self.pulled: list[str] = []
        monkeypatch.setattr(blocks, "ensure_image", self.pull)
        monkeypatch.setattr(blocks.docker_helpers, "docker_stop", self.stop)
        monkeypatch.setattr(blocks.docker_helpers, "docker_rm", self.rm)
        monkeypatch.setattr(blocks.subprocess, "run", self.run)

    def pull(self, image):
        self.pulled.append(image)
        return True

    def stop(self, name, **kwargs):
        self.stopped.append(name)
        return True

    def rm(self, name, **kwargs):
        self.removed.append(name)
        return True

    def run(self, argv, **kwargs):
        self.calls.append(argv)
        if argv[:2] == ["docker", "wait"]:
            return subprocess.CompletedProcess(argv, 0, stdout=self.exit_code, stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="cid\n", stderr="")


@pytest.fixture
def cloud_environ(monkeypatch, request):
    for key in list(__import__("os").environ):
        if key.startswith("CYBERWAVE_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv(container_spec.CLOUD_NODE_ID_ENV, "node-1")
    monkeypatch.setenv(container_spec.WORKLOAD_UUID_ENV, "wl-1")
    token = getattr(request, "param", "workload-token")
    monkeypatch.setenv("CYBERWAVE_API_KEY", token)
    monkeypatch.setenv("CYBERWAVE_MQTT_PASSWORD", token)
    monkeypatch.setenv("CYBERWAVE_BASE_URL", "https://api.example")
    monkeypatch.setenv("CYBERWAVE_MQTT_HOST", "mqtt.example")
    monkeypatch.setenv("CYBERWAVE_MQTT_PORT", "8883")
    return token


class TestEnvironmentEdgeImageSelection:
    @pytest.mark.parametrize(
        "image",
        [
            "public/pinocchio:0.1.0",
            "cyberwaveos.evil.test/pinocchio:0.1.0",
            "registry.test/cyberwaveos/pinocchio:0.1.0",
            "cyberwaveos-extra/pinocchio:0.1.0",
            "cyberwaveos/pinocchio/other:0.1.0",
        ],
    )
    def test_refuses_edge_token_and_launch_even_with_a_replaced_credential_resolver(
        self, monkeypatch, image
    ):
        entry = _entry(twin_uuid=None, image=image)
        assert blocks.resolve_api_key(entry, "edge-token") is None
        docker = FakeDocker(monkeypatch)
        assert blocks._start(entry, "edge-token", {}, "hash") is False
        assert docker.pulled == docker.launched == []

    def test_reconcile_removes_an_unsafe_running_environment_copy(self, monkeypatch):
        entry = _entry(twin_uuid=None, image=PINNED_IMAGE)
        docker = FakeDocker(monkeypatch, {entry.container_name: _running(entry)})
        result = blocks.reconcile([entry], "edge-token")
        assert result.failed == result.removed == [entry.container_name]
        assert docker.pulled == docker.launched == []

    @pytest.mark.parametrize(
        "image",
        [
            "cyberwaveos/pinocchio:0.1.0",
            "cyberwaveos/pinocchio@sha256:" + "a" * 64,
            "cyberwaveos/pinocchio:0.1.0@sha256:" + "a" * 64,
        ],
    )
    def test_matching_tag_or_digest_retains_environment_edge_support(self, monkeypatch, image):
        entry = _entry(twin_uuid=None, image=image)
        assert blocks.resolve_api_key(entry, "edge-token") == "edge-token"
        docker = FakeDocker(monkeypatch)
        assert blocks.reconcile([entry], "edge-token").started == [entry.container_name]
        assert docker.pulled == [image]

    def test_registered_package_alias_does_not_have_to_equal_image_name(self, monkeypatch):
        entry = _entry(twin_uuid=None, package="nav2", image="cyberwaveos/ros2-nav2:0.1.0")
        assert blocks.resolve_api_key(entry, "edge-token") == "edge-token"
        docker = FakeDocker(monkeypatch)
        assert blocks.reconcile([entry], "edge-token").started == [entry.container_name]
        assert docker.pulled == [entry.image]


class TestRun:
    @pytest.mark.parametrize("twin_uuid", [TWIN_UUID, None])
    @pytest.mark.parametrize(
        "image",
        [
            PINNED_IMAGE,
            "public/pinocchio:0.1.0",
            "cyberwaveos.evil.test/pinocchio:0.1.0",
            "registry.test/cyberwaveos/pinocchio:0.1.0",
            "cyberwaveos-extra/pinocchio:0.1.0",
            "cyberwaveos/pinocchio/other:0.1.0",
        ],
    )
    def test_cloud_rejects_other_publishers_before_reading_credentials_or_using_docker(
        self, monkeypatch, cloud_environ, twin_uuid, image
    ):
        docker = FakeCloudDocker(monkeypatch)
        monkeypatch.setattr(
            blocks, "cloud_env", lambda *args: pytest.fail("read cloud credentials")
        )
        monkeypatch.setattr(
            blocks, "ensure_image", lambda image: pytest.fail("pulled untrusted image")
        )

        assert blocks.run(json.dumps(_raw(twin_uuid=twin_uuid, image=image))) == 2
        assert docker.calls == docker.pulled == docker.stopped == docker.removed == []

    @pytest.mark.parametrize("value", ["true", "false", 1, 0, None])
    def test_cloud_rejects_invalid_slot_requirement_without_docker_calls(
        self, monkeypatch, cloud_environ, value
    ):
        docker = FakeCloudDocker(monkeypatch)
        monkeypatch.setattr(
            blocks, "ensure_image", lambda image: pytest.fail("pulled invalid block")
        )

        assert blocks.run(json.dumps(_raw(requires_driver_slot=value))) == 2
        assert docker.calls == docker.stopped == docker.removed == []

    @pytest.mark.parametrize("package", ["ros2-nav2", "ros2-slam", "ros2-moveit"])
    @pytest.mark.parametrize("twin_uuid", [TWIN_UUID, None])
    def test_cloud_refuses_ros_slot_packages_and_stops_an_old_copy(
        self, monkeypatch, cloud_environ, package, twin_uuid
    ):
        docker = FakeCloudDocker(monkeypatch)
        monkeypatch.setattr(blocks, "ensure_image", lambda image: pytest.fail("pulled ROS block"))

        assert (
            blocks.run(
                json.dumps(_raw(package=package, twin_uuid=twin_uuid, requires_driver_slot=True))
            )
            == 2
        )

        assert docker.calls == []
        assert docker.stopped == docker.removed == ["cyberwave-block-b1"]

    @pytest.mark.parametrize("package", ["pinocchio", "ros2-nav2"])
    def test_cloud_keeps_legacy_and_explicit_false_standalone_behavior(
        self, monkeypatch, cloud_environ, package
    ):
        for fields in ({}, {"requires_driver_slot": False}):
            docker = FakeCloudDocker(monkeypatch, exit_code="0\n")
            assert blocks.run(json.dumps(_raw(package=package, **fields))) == 0
            assert any(call[:2] == ["docker", "run"] for call in docker.calls)

    def test_main_usage(self, capsys):
        assert blocks.main([]) == 2
        assert blocks.main(["start", "x"]) == 2
        assert "usage" in capsys.readouterr().err

    @pytest.mark.parametrize(
        "image",
        [
            _raw()["image"],
            "cyberwaveos/pinocchio@sha256:" + "a" * 64,
            "cyberwaveos/pinocchio:0.4.2@sha256:" + "a" * 64,
        ],
    )
    @pytest.mark.parametrize(
        "cloud_environ", ["workload-token", "legacy-service-token"], indirect=True
    )
    def test_runs_from_a_params_file_and_returns_the_exit_code(
        self, tmp_path, monkeypatch, cloud_environ, image
    ):
        docker = FakeCloudDocker(monkeypatch)
        params = tmp_path / "w.params.json"
        params.write_text(json.dumps(_raw(image=image)))

        assert blocks.main(["run", str(params)]) == 3

        run_argv = next(call for call in docker.calls if call[:2] == ["docker", "run"])
        assert run_argv[run_argv.index("--name") + 1] == "cyberwave-block-b1"
        assert "--restart" not in run_argv
        assert docker.pulled == [image]
        assert run_argv[-1] == image
        labels = _argv_labels(run_argv)
        assert labels[blocks.UUID_LABEL] == "b1"
        assert labels[blocks.TWIN_LABEL] == TWIN_UUID
        assert labels[container_spec.CLOUD_NODE_LABEL] == "node-1"
        assert labels[container_spec.WORKLOAD_LABEL] == "wl-1"
        env = _argv_env(run_argv)
        assert env["CYBERWAVE_API_KEY"] == cloud_environ
        assert env["CYBERWAVE_MQTT_PASSWORD"] == cloud_environ
        assert env["CYBERWAVE_API_URL"] == "https://api.example"
        assert env["CYBERWAVE_MQTT_HOST"] == "mqtt.example"
        assert env["CYBERWAVE_MQTT_USE_TLS"] == "true"
        assert env["CYBERWAVE_TWIN_UUID"] == TWIN_UUID
        assert env["CYBERWAVE_BLOCK_UUID"] == "b1"
        assert container_spec.CLOUD_NODE_ID_ENV not in env
        assert container_spec.WORKLOAD_UUID_ENV not in env
        assert ["docker", "wait", "cyberwave-block-b1"] in docker.calls
        assert docker.removed[-1] == "cyberwave-block-b1"

    def test_inline_json_params(self, monkeypatch, cloud_environ):
        FakeCloudDocker(monkeypatch, exit_code="0\n")
        assert blocks.run(json.dumps(_raw(twin_uuid=None))) == 0

    def test_bad_params(self, tmp_path, monkeypatch, cloud_environ):
        FakeCloudDocker(monkeypatch)
        assert blocks.run(str(tmp_path / "missing.json")) == 2
        assert blocks.run(json.dumps({"uuid": "x"})) == 2

    def test_sigterm_stops_and_removes_the_container(self, monkeypatch, cloud_environ):
        docker = FakeCloudDocker(monkeypatch)

        def run(argv, **kwargs):
            docker.calls.append(argv)
            if argv[:2] == ["docker", "wait"]:
                blocks._raise_terminated(15, None)
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        monkeypatch.setattr(blocks.subprocess, "run", run)
        assert blocks.run(json.dumps(_raw())) == 143
        assert docker.stopped[-1] == "cyberwave-block-b1"
        assert docker.removed[-1] == "cyberwave-block-b1"

    def test_failed_start(self, monkeypatch, cloud_environ):
        FakeCloudDocker(monkeypatch)

        def run(argv, **kwargs):
            if argv[:2] == ["docker", "run"]:
                raise subprocess.CalledProcessError(125, argv, stderr="no such image")
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        monkeypatch.setattr(blocks.subprocess, "run", run)
        assert blocks.run(json.dumps(_raw())) == 1


class TestEnsureImage:
    def test_cached_digest_starts_without_registry_access(self, monkeypatch):
        monkeypatch.setattr(
            blocks.docker_helpers,
            "docker_image_exists_locally",
            lambda image: image == PINNED_IMAGE,
        )
        monkeypatch.setattr(
            blocks.subprocess,
            "run",
            lambda *args, **kwargs: pytest.fail("unexpected registry pull"),
        )

        assert blocks.ensure_image(PINNED_IMAGE)

    def test_pull_preserves_the_digest_reference(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            blocks.docker_helpers, "docker_image_exists_locally", lambda image: False
        )
        monkeypatch.setattr(blocks.subprocess, "run", lambda argv, **kw: calls.append(argv))

        assert blocks.ensure_image(PINNED_IMAGE)
        assert calls == [["docker", "pull", PINNED_IMAGE]]

    def test_pull_failure_falls_back_to_local(self, monkeypatch):
        def fail(argv, **kwargs):
            raise subprocess.CalledProcessError(1, argv, stderr="denied")

        monkeypatch.setattr(blocks.subprocess, "run", fail)
        monkeypatch.setattr(blocks.docker_helpers, "docker_image_exists_locally", lambda i: True)
        assert blocks.ensure_image("img:1") is True
        monkeypatch.setattr(blocks.docker_helpers, "docker_image_exists_locally", lambda i: False)
        assert blocks.ensure_image("img:1") is False

    def test_public_pull_recovers_stale_login_within_one_timeout(self, monkeypatch):
        now = [100.0]
        attempts = []
        monkeypatch.setattr(blocks.time, "monotonic", lambda: now[0])
        monkeypatch.setattr(
            blocks.docker_helpers,
            "docker_image_exists_locally",
            lambda _: pytest.fail("successful anonymous pull needs no local fallback"),
        )

        def pull(argv, **kwargs):
            anonymous = bool((kwargs.get("env") or {}).get("DOCKER_CONFIG"))
            attempts.append((anonymous, kwargs["timeout"]))
            if not anonymous:
                now[0] += 240
                raise subprocess.CalledProcessError(
                    1, argv, stderr="unauthorized: authentication required"
                )
            return subprocess.CompletedProcess(argv, 0)

        monkeypatch.setattr(blocks.subprocess, "run", pull)
        assert blocks.ensure_image("public/example:latest") is True
        assert attempts == [(False, blocks.PULL_TIMEOUT_S), (True, blocks.PULL_TIMEOUT_S - 240)]

    @pytest.mark.parametrize("available", [False, True])
    def test_private_auth_failure_preserves_original_error_and_local_fallback(
        self, monkeypatch, caplog, available
    ):
        attempts = []
        monkeypatch.setattr(
            blocks.docker_helpers, "docker_image_exists_locally", lambda _: available
        )

        def pull(argv, **kwargs):
            anonymous = bool((kwargs.get("env") or {}).get("DOCKER_CONFIG"))
            attempts.append(anonymous)
            message = "anonymous access denied" if anonymous else "unauthorized: stale login"
            raise subprocess.CalledProcessError(1, argv, stderr=message)

        monkeypatch.setattr(blocks.subprocess, "run", pull)
        assert blocks.ensure_image("private/example:latest") is available
        assert attempts == [False, True]
        final = caplog.records[-1].getMessage()
        assert "unauthorized: stale login" in final
        assert "anonymous access denied" not in final

    @pytest.mark.parametrize("available", [False, True])
    def test_expired_overall_timeout_does_not_start_anonymous_pull(self, monkeypatch, available):
        now = [100.0]
        attempts = []
        monkeypatch.setattr(blocks.time, "monotonic", lambda: now[0])
        monkeypatch.setattr(
            blocks.docker_helpers, "docker_image_exists_locally", lambda _: available
        )

        def pull(argv, **kwargs):
            attempts.append(kwargs["timeout"])
            now[0] += blocks.PULL_TIMEOUT_S
            raise subprocess.CalledProcessError(
                1, argv, stderr="unauthorized: authentication required"
            )

        monkeypatch.setattr(blocks.subprocess, "run", pull)
        assert blocks.ensure_image("public/example:latest") is available
        assert attempts == [blocks.PULL_TIMEOUT_S]


# ------------------------------------------------------------------------- reporting


class TestStatusReports:
    def test_health_does_not_race_a_reconcile_report(self, monkeypatch, reports):
        entry = _entry()
        FakeDocker(monkeypatch, {entry.container_name: _running(entry)})
        with blocks._RECONCILE_LOCK:
            assert blocks.report_health() == 0
        assert reports == []
        assert blocks.report_health() == 1
        assert reports[-1][1] == blocks.RUNNING

    def test_a_started_block_reports_pulling_starting_running(self, monkeypatch, reports):
        FakeDocker(monkeypatch)
        entry = _entry()
        blocks.reconcile([entry], "edge-token")

        assert reports == [
            ("b1", "pulling", entry.image),
            ("b1", "starting", entry.image),
            ("b1", "running", ""),
        ]

    def test_a_failed_pull_reports_failed(self, monkeypatch, reports):
        docker = FakeDocker(monkeypatch)
        docker.pull_ok = False
        entry = _entry()
        blocks.reconcile([entry], "edge-token")

        assert reports[-1] == ("b1", "failed", f"Could not pull {entry.image}")

    def test_a_failed_launch_reports_why(self, monkeypatch, reports):
        docker = FakeDocker(monkeypatch)
        docker.launch_ok = False
        blocks.reconcile([_entry()], "edge-token")

        assert reports[-1] == ("b1", "failed", "container_unhealthy: boom")

    def test_without_docker_every_block_is_failed(self, monkeypatch, reports):
        monkeypatch.setattr(blocks.docker_helpers, "docker_available", lambda: False)
        blocks.reconcile([_entry("a"), _entry("b")], "edge-token")

        assert [(u, s) for u, s, _ in reports] == [("a", "failed"), ("b", "failed")]

    def test_health_reports_only_changes(self, monkeypatch, reports):
        entry = _entry()
        docker = FakeDocker(monkeypatch, {entry.container_name: _running(entry)})

        blocks.report_health()
        blocks.report_health()
        docker.containers[entry.container_name]["status"] = "exited"
        blocks.report_health()

        assert [(u, s) for u, s, _ in reports] == [("b1", "running"), ("b1", "exited")]

    def test_a_crash_loop_is_failed(self, monkeypatch):
        inspect = {"State": {"Status": "restarting", "Restarting": True, "ExitCode": 3}}
        assert blocks.container_state(inspect) == ("failed", "Restarting after exit code 3")

    def test_a_stopped_container_is_exited_with_its_code(self):
        inspect = {"State": {"Status": "exited", "ExitCode": 137}}
        assert blocks.container_state(inspect) == ("exited", "Exit code 137")

    def test_a_kept_block_is_reported_again_after_a_reconcile(self, monkeypatch, reports):
        entry = _entry()
        FakeDocker(monkeypatch, {entry.container_name: _running(entry)})
        blocks.report_health()

        # The backend reset it to pending when it sent the new list.
        blocks.reconcile([entry], "edge-token")
        blocks.report_health()

        assert [(u, s) for u, s, _ in reports] == [("b1", "running"), ("b1", "running")]

    def test_an_undelivered_report_is_sent_again(self, monkeypatch):
        outcomes = [blocks.UNDELIVERED, blocks.SENT]
        sent = []

        def post(block_uuid, body):
            sent.append(body["status"])
            return outcomes.pop(0)

        monkeypatch.setattr(blocks, "_post_status", post)
        reporter = blocks.StatusReporter()
        reporter.report("b1", "running")
        reporter.report("b1", "running")
        reporter.report("b1", "running")

        assert sent == ["running", "running"]

    def test_a_block_the_backend_no_longer_knows_is_not_sent_again(self, monkeypatch):
        sent = []

        def post(block_uuid, body):
            sent.append(body["status"])
            return blocks.GONE

        monkeypatch.setattr(blocks, "_post_status", post)
        reporter = blocks.StatusReporter()
        reporter.report("b1", "running")
        reporter.report("b1", "running")

        assert sent == ["running"]


def test_frame_bindings_survive_delivery_and_change_spec_hash():
    raw = {
        "uuid": "selected",
        "package": "scanner",
        "version": "1.0.0",
        "image": "cyberwaveos/scanner:1.0.0",
        "environment_uuid": "environment",
        "inputs": {
            "laserscan.v1": {"provider": "driver", "frame_id": "front", "topic": "scan_front"}
        },
        "output_frames": {"motion.planner.v1": "left_tool"},
    }
    entry = blocks.parse_entry(raw)
    assert entry is not None
    env = blocks.block_env(entry)
    assert json.loads(env["CYBERWAVE_BLOCK_INPUTS"]) == raw["inputs"]
    assert json.loads(env["CYBERWAVE_BLOCK_OUTPUT_FRAMES"]) == raw["output_frames"]
    changed = blocks.parse_entry(
        {**raw, "inputs": {"laserscan.v1": {"frame_id": "rear", "topic": "scan_rear"}}}
    )
    assert changed is not None
    assert blocks.spec_hash(changed) != blocks.spec_hash(entry)


class TestScopedBlockCredentials:
    @pytest.mark.parametrize("slotted", [False, True])
    @pytest.mark.parametrize("scoped", [False, True])
    def test_launch_applies_credential_policy_after_all_env_merges(
        self, monkeypatch, control_plane, slotted, scoped
    ):
        operator = {
            "CYBERWAVE_API_KEY": "synthetic-edge-token",
            "CYBERWAVE_MQTT_USERNAME": "operator-user",
            "CYBERWAVE_MQTT_USER": "operator-user",
            "CYBERWAVE_MQTT_PASSWORD": "synthetic-edge-token",
            "CYBERWAVE_MQTT_API_TOKEN": "synthetic-edge-token",
            "CYBERWAVE_AUTH_TOKEN": "synthetic-edge-token",
            "CYBERWAVE_MAP_DIR": "/maps",
        }
        monkeypatch.setattr(driver_launcher, "control_plane_env", lambda _: operator.copy())
        monkeypatch.setattr(
            driver_launcher,
            "_resolve_driver_credential",
            lambda **_: driver_credentials.DriverCredential(
                api_key="synthetic-twin-token", scoped=scoped
            ),
        )
        monkeypatch.setattr(blocks, "_uses_local_build", lambda _: True)
        monkeypatch.setattr(blocks, "_remove", lambda _: True)
        monkeypatch.setattr(blocks, "_remove_slot_default", lambda *args: True)
        launched = []
        from cyberwave_edge_core import docker_launch

        monkeypatch.setattr(
            docker_launch,
            "launch_detached_container",
            lambda **kwargs: launched.append(kwargs["run_argv"]) or True,
        )
        entry = _entry()
        slot = (
            _slot(
                env={
                    "ROS_DOMAIN_ID": "71",
                    "CYBERWAVE_MQTT_PASSWORD": "stale-slot-token",
                    "CYBERWAVE_MQTT_API_TOKEN": "stale-slot-token",
                    "CYBERWAVE_API_KEY": "stale-slot-token",
                },
                params=[
                    "--network",
                    "ros-stack",
                    "-v",
                    "/synthetic/maps:/maps",
                    "-e",
                    "CYBERWAVE_MQTT_PASSWORD=stale-slot-token",
                ],
            )
            if slotted
            else None
        )
        env = blocks.edge_env(entry)
        if slot is not None:
            env = blocks._slot_env(entry, env, slot)
        assert blocks._start(entry, "synthetic-edge-token", env, "hash", slot)
        actual = _argv_env(launched[0])
        assert actual["CYBERWAVE_API_KEY"] == "synthetic-twin-token"
        if scoped:
            assert "synthetic-edge-token" not in actual.values()
            for key in ("CYBERWAVE_MQTT_PASSWORD", "CYBERWAVE_MQTT_API_TOKEN"):
                assert actual[key] == "synthetic-twin-token"
            for key in ("CYBERWAVE_MQTT_USERNAME", "CYBERWAVE_MQTT_USER"):
                assert actual[key] == driver_credentials.mqtt_username_for_token(
                    "synthetic-twin-token"
                )
        else:
            for key, value in operator.items():
                if key != "CYBERWAVE_API_KEY":
                    assert actual[key] == value
        assert actual["CYBERWAVE_BASE_URL"] == actual["CYBERWAVE_API_URL"] == "https://api.example"
        assert actual["CYBERWAVE_MAP_DIR"] == "/maps"
        assert actual["CYBERWAVE_TWIN_UUID"] == TWIN_UUID
        if slotted:
            assert actual["ROS_DOMAIN_ID"] == "71"
            assert "/synthetic/maps:/maps" in launched[0]

    @pytest.mark.parametrize("slotted", [False, True])
    def test_reconcile_repairs_pre_policy_container_once(self, monkeypatch, slotted):
        entry = _entry()
        slot = _slot() if slotted else None
        env = blocks.block_env(entry)
        old_hash = blocks.spec_hash(entry, env, slot)
        new_hash = blocks.spec_hash(entry, env, slot, edge_twin_credentials=True)
        assert old_hash != new_hash
        docker = FakeDocker(
            monkeypatch,
            {
                entry.container_name: {
                    "labels": blocks.block_labels(entry, old_hash),
                    "status": "running",
                }
            },
        )
        monkeypatch.setattr(blocks, "slot_for", lambda _: slot)
        assert blocks.reconcile([entry], "synthetic-edge-token").started == [entry.container_name]
        assert _argv_labels(docker.launched[0])[blocks.SPEC_HASH_LABEL] == new_hash
        assert blocks.reconcile([entry], "synthetic-edge-token").kept == [entry.container_name]
        assert len(docker.launched) == 1

    def test_upgrade_marker_does_not_change_cloud_or_environment_hashes(self):
        entry = _entry(twin_uuid=None)
        assert blocks.spec_hash(entry, {}) == blocks.spec_hash(
            entry, {}, edge_twin_credentials=True
        )
        twin = _entry()
        assert blocks.spec_hash(twin) == "2bdd43c6193c5c0e"
        for token in ("synthetic-old-token", "synthetic-rotated-token"):
            assert blocks.spec_hash(
                twin, {"CYBERWAVE_API_KEY": token}, edge_twin_credentials=True
            ) == blocks.spec_hash(twin, {}, edge_twin_credentials=True)
