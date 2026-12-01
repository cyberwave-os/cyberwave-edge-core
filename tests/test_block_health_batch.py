"""A health tick's Docker work is bounded independently of the block count."""

from __future__ import annotations

import json
import subprocess

import pytest

from cyberwave_edge_core import blocks, docker_helpers


@pytest.fixture
def reported(monkeypatch):
    sent = []

    def post(uuid, body):
        sent.append((uuid, body["status"], body["message"]))
        return blocks.SENT

    monkeypatch.setattr(blocks, "_post_status", post)
    monkeypatch.setattr(blocks, "REPORTER", blocks.StatusReporter())
    monkeypatch.setattr(blocks, "_reconcile_failures", {})
    return sent


def _inspect(name, status="running", **state):
    return {
        "Name": "/" + name,
        "Config": {"Labels": {blocks.UUID_LABEL: name.removeprefix("cyberwave-block-")}},
        "State": {"Status": status, **state},
    }


def _docker(monkeypatch, names, snapshots):
    calls = []
    monkeypatch.setattr(docker_helpers, "docker_available", lambda: True)

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        if argv[1] == "ps":
            return subprocess.CompletedProcess(argv, 0, "\n".join(names), "")
        assert argv[:2] == ["docker", "inspect"]
        selected = [snapshots[name] for name in argv[2:] if name in snapshots]
        code = int(len(selected) != len(argv[2:]))
        if code and kwargs.get("check"):
            raise subprocess.CalledProcessError(code, argv, json.dumps(selected))
        return subprocess.CompletedProcess(argv, code, json.dumps(selected), "")

    monkeypatch.setattr(docker_helpers.subprocess, "run", run)
    return calls


@pytest.mark.parametrize("count", [0, 1, 8, 64])
def test_health_tick_uses_at_most_two_docker_calls(monkeypatch, reported, count):
    names = [f"cyberwave-block-{number}" for number in range(count)]
    calls = _docker(monkeypatch, names, {name: _inspect(name) for name in names})

    assert blocks.report_health() == count
    assert len(reported) == count
    assert len(calls) == (2 if count else 1)
    assert all(kwargs["timeout"] == 10 for _, kwargs in calls)
    if count:
        assert set(calls[1][0][2:]) == set(names)


def test_vanished_container_does_not_discard_surviving_states(monkeypatch, reported):
    names = ["cyberwave-block-dead", "cyberwave-block-live", "cyberwave-block-vanished"]
    snapshots = {
        names[0]: _inspect(names[0], "exited", ExitCode=137),
        names[1]: _inspect(names[1]),
    }
    calls = _docker(monkeypatch, names, snapshots)
    assert blocks.report_health() == 3  # Existing return contract counts listed names.
    assert reported == [("dead", "exited", "Exit code 137"), ("live", "running", "")]
    assert len(calls) == 2


def test_per_container_states_and_reconcile_failure_are_preserved(monkeypatch, reported):
    snapshots = {
        "cyberwave-block-restarting": _inspect(
            "cyberwave-block-restarting", "restarting", ExitCode=3
        ),
        "cyberwave-block-running": _inspect(
            "cyberwave-block-running", Health={"Status": "healthy"}
        ),
        "cyberwave-block-refused": _inspect("cyberwave-block-refused"),
        "cyberwave-block-starting": _inspect("cyberwave-block-starting", "created"),
        "cyberwave-block-unhealthy": _inspect(
            "cyberwave-block-unhealthy", Health={"Status": "unhealthy"}
        ),
    }
    _docker(monkeypatch, snapshots, snapshots)
    blocks._reconcile_failures["refused"] = "Slot handoff refused"
    assert blocks.report_health() == 5
    assert reported == [
        ("refused", "failed", "Slot handoff refused"),
        ("restarting", "failed", "Restarting after exit code 3"),
        ("running", "running", ""),
        ("unhealthy", "running", ""),  # Preserve existing container_state semantics.
    ]


@pytest.mark.parametrize(
    "failure", [subprocess.TimeoutExpired("docker", 10), OSError("unavailable")]
)
def test_failed_batch_does_not_report_stale_health(monkeypatch, reported, failure):
    calls = _docker(monkeypatch, ["cyberwave-block-live"], {})
    listing = docker_helpers.subprocess.run

    def run(argv, **kwargs):
        if argv[1] == "inspect":
            calls.append((argv, kwargs))
            raise failure
        return listing(argv, **kwargs)

    monkeypatch.setattr(docker_helpers.subprocess, "run", run)
    assert blocks.report_health() == 1
    assert reported == []
    assert len(calls) == 2
