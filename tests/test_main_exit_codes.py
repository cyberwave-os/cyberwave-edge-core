"""CYB-5279: a 403 at registration exits 78, any other failed startup exits 1."""

from __future__ import annotations

import threading
from typing import Any
from unittest.mock import Mock

import pytest
from click.testing import CliRunner, Result

import cyberwave_edge_core.startup as startup
import cyberwave_edge_core.watchdog as wd_mod
from cyberwave_edge_core import main, resource_monitor


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Mock the process plumbing; ``run_startup_checks`` runs for real."""
    process_watchdog = Mock()
    monkeypatch.setattr(wd_mod, "ProcessWatchdog", lambda: process_watchdog)
    monkeypatch.setattr(wd_mod, "protect_edge_core_oom", lambda: None)
    monkeypatch.setattr(resource_monitor, "SystemResourceMonitor", Mock())
    monkeypatch.setattr(main.signal, "signal", lambda signum, handler: None)
    monkeypatch.setattr(main, "bound_sdk_request_timeouts", lambda: None)
    monkeypatch.setattr(main, "run_runtime_loop", Mock())
    event = threading.Event()
    monkeypatch.setattr(main, "shutdown_event", event)
    monkeypatch.setattr(startup, "shutdown_event", event)
    monkeypatch.setattr(startup, "_fix_config_dir_ownership", lambda: None)
    monkeypatch.setattr(startup, "_ensure_config_subdirs", lambda: None)
    monkeypatch.setattr(startup, "load_token", lambda: "tok")
    monkeypatch.setattr(startup, "check_token", lambda token: startup.TOKEN_VALID)
    monkeypatch.setattr(startup, "check_mqtt_connection", lambda token: True)
    monkeypatch.setattr(startup.console, "print", lambda *_args, **_kwargs: None)
    return process_watchdog


def _run_service() -> Result:
    return CliRunner().invoke(main.cli, [])


def _registration(monkeypatch: pytest.MonkeyPatch, outcome: str) -> None:
    monkeypatch.setattr(startup, "register_edge_outcome", lambda token: getattr(startup, outcome))


def test_a_forbidden_registration_at_boot_exits_78(monkeypatch, service):
    _registration(monkeypatch, "EDGE_REGISTRATION_FORBIDDEN")

    result = _run_service()

    assert isinstance(result.exception, SystemExit), result.output
    assert result.exit_code == 78
    service.stop.assert_called_once_with()
    main.run_runtime_loop.assert_not_called()


@pytest.mark.parametrize("failure", ["registration", "token"])
def test_any_other_failed_startup_exits_1(monkeypatch, service, failure):
    if failure == "registration":
        _registration(monkeypatch, "EDGE_REGISTRATION_FAILED")
    else:
        monkeypatch.setattr(startup, "check_token", lambda token: startup.TOKEN_REJECTED)

    result = _run_service()

    assert isinstance(result.exception, SystemExit), result.output
    assert result.exit_code == 1
    service.stop.assert_called_once_with()
    main.run_runtime_loop.assert_not_called()


def test_a_forbidden_registration_in_the_deferred_startup_keeps_running(monkeypatch, service):
    """Boot degraded (backend unreachable), then the retry gets the 403: the drivers the
    degraded boot kept running stay up, as for a rejected token."""
    monkeypatch.setattr(startup, "check_token", lambda token: startup.CLOUD_UNREACHABLE)
    monkeypatch.setattr(startup, "_upload_host_facts_on_startup", lambda token, watchdog=None: True)
    monkeypatch.setattr(startup, "_resume_drivers_stopped_at_shutdown", lambda: [])
    _registration(monkeypatch, "EDGE_REGISTRATION_FORBIDDEN")

    def runtime_loop(*, watchdog: Any, resource_monitor: Any) -> None:
        monkeypatch.setattr(startup, "check_token", lambda token: startup.TOKEN_VALID)
        monkeypatch.setattr(startup, "_last_degraded_retry_at", None)
        assert startup.retry_degraded_startup(watchdog=watchdog) is False
        assert not startup.shutdown_event.is_set()
        assert startup.degraded_startup_pending()

    monkeypatch.setattr(main, "run_runtime_loop", runtime_loop)

    result = _run_service()

    assert result.exit_code == 0, result.output
    assert startup.requested_exit_code() is None
    service.mark_ready.assert_called_once_with()
