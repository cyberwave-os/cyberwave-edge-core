"""Cyberwave Edge Core CLI entry point."""

import logging
import os
import signal
import socket
import ssl
import sys
import time

import click
from rich.console import Console

from . import __version__
from .startup import (
    CONFIG_DIR,
    DEFAULT_API_URL,
    bound_sdk_request_timeouts,
    check_mqtt_connection,
    get_runtime_env_var,
    load_environment_uuid,
    load_token,
    requested_exit_code,
    run_runtime_loop,
    run_startup_checks,
    shutdown_event,
    validate_token,
)

console = Console()
LOG_LEVEL_ENV_VAR = "CYBERWAVE_EDGE_LOG_LEVEL"


def _resolve_log_level() -> int:
    """Resolve logger level from env var with INFO fallback."""
    raw_level = os.getenv(LOG_LEVEL_ENV_VAR, "INFO").upper()
    return getattr(logging, raw_level, logging.INFO)


# Configure logging so info/warning/error messages appear in journald / log files.
# Include timestamps so macOS LaunchAgent log files are readable; on Linux
# journalctl adds its own but the ISO prefix is still harmless.
#
# Timestamps are emitted in UTC (``time.gmtime``) so that edge-core's own log
# lines and the driver-container lines forwarded into the same stream share a
# single clock. Driver containers default to UTC (no host timezone is mounted),
# so without this the host-local edge-core lines drifted an hour ahead of the
# forwarded container lines in ``cyberwave edge logs``.
logging.basicConfig(
    level=_resolve_log_level(),
    format="%(asctime)s.%(msecs)03d [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S UTC",
    stream=sys.stderr,
)
logging.Formatter.converter = time.gmtime

logger = logging.getLogger(__name__)


def _sigterm_handler(signum: int, frame: object) -> None:
    logger.info("Received SIGTERM — initiating graceful shutdown")
    shutdown_event.set()


def _load_sdk_default_api():
    """Import and return the generated SDK DefaultApi type."""
    from cyberwave.rest import DefaultApi

    return DefaultApi


def run_sdk_selfcheck() -> int:
    """Verify the packaged runtime contains the generated REST SDK."""
    try:
        default_api = _load_sdk_default_api()
    except Exception as exc:
        click.echo(f"sdk-rest-missing: {exc}", err=True)
        return 1

    if default_api is None:
        click.echo("sdk-rest-missing: DefaultApi unavailable", err=True)
        return 1

    click.echo("sdk-rest-ok")
    return 0


def run_tls_selfcheck(host: str) -> int:
    """Verify ``host``:443 against the default CA store, which MQTT's TLS uses too."""
    try:
        with socket.create_connection((host, 443), timeout=10) as sock:
            with ssl.create_default_context().wrap_socket(sock, server_hostname=host) as tls:
                click.echo(f"tls-ok: {host} ({tls.version()})")
    except OSError as exc:
        click.echo(f"tls-failed: {host}: {exc} ({ssl.get_default_verify_paths()})", err=True)
        return 1
    return 0


@click.group(invoke_without_command=True)
@click.version_option(version=__version__, prog_name="cyberwave-edge-core")
@click.pass_context
def cli(ctx: click.Context) -> None:
    """Cyberwave Edge Core — orchestrator for edge components."""
    if ctx.invoked_subcommand is None:
        from .resource_monitor import SystemResourceMonitor
        from .startup import LOG_FOLLOWER_RECONCILE_INTERVAL_SECONDS
        from .watchdog import ProcessWatchdog, protect_edge_core_oom

        protect_edge_core_oom()
        watchdog = ProcessWatchdog()

        def request_shutdown(signum: int, frame: object) -> None:
            _sigterm_handler(signum, frame)
            watchdog.begin_shutdown()
            # The ordered shutdown stops every container without pinging, so
            # an armed hardware timer could reset the board mid-stop.
            watchdog.hardware.close()

        signal.signal(signal.SIGTERM, request_shutdown)
        watchdog.install_disarm_handlers()
        # Rebind systemd's ``MainPID`` to this process *before any other
        # notify-socket traffic*. Under PyInstaller ``--onefile`` the
        # bootloader holds the original ``MainPID`` / ``$WATCHDOG_PID``
        # while we run in a forked child; without this rebind every
        # subsequent PID-restricted notification (``WATCHDOG=`` /
        # ``STOPPING=``) from this process is silently dropped by
        # ``_sd_notify``'s own guard, the watchdog times out at
        # ``WatchdogSec``, and systemd ``SIGABRT``s us every minute
        # (the regression first observed on 0.1.4.1463). Doing this
        # *before* ``run_startup_checks`` also means a future change
        # that wants to ping the watchdog during boot (e.g. on slow
        # Docker pulls > ``WatchdogSec``) can do so without further
        # plumbing. Requires ``NotifyAccess=all`` on the unit; the
        # default ``main`` would reject the ``MAINPID=`` rebind.
        # ``READY=1`` is unaffected by this — it is never
        # PID-restricted — and is emitted by ``mark_ready`` below
        # only after the blocking boot work finishes.
        watchdog.claim_main_pid()
        # A previous instance that was SIGKILL-ed left the hardware timer
        # counting; /dev/watchdog is only opened again after startup, so an
        # offline or slow boot would otherwise be cut short by a board reset.
        watchdog.hardware.disarm_stale()
        resource_monitor = SystemResourceMonitor()

        # Prime the monitor so the bootstrap edge_health publisher started
        # inside run_startup_checks() can ship host pressure on its very
        # first heartbeat instead of "metric absent" for ~30 s.
        resource_monitor.check()

        # Before the boot checks: an unbounded SDK call against a dead uplink
        # (urllib3's default timeout and Retry(3)) held startup for minutes
        # per call. Only calls without their own timeout are bounded; the
        # long transfers (models, driver credentials) go through httpx.
        bound_sdk_request_timeouts()
        startup_ok = run_startup_checks(resource_monitor=resource_monitor, watchdog=watchdog)
        if shutdown_event.is_set():
            from .startup import _graceful_shutdown, _stop_worker_container_for_restart

            try:
                _stop_worker_container_for_restart()
                _graceful_shutdown(None)
            finally:
                watchdog.stop()
            return
        if not startup_ok:
            watchdog.stop()
            # 78 after a refused registration: the unit does not restart it.
            sys.exit(requested_exit_code() or 1)

        if shutdown_event.is_set():
            from .startup import _graceful_shutdown

            _graceful_shutdown(None)
            watchdog.stop()
            return

        # Send READY=1 immediately after the blocking boot work (driver
        # images pulled, MQTT connected, twin sync reconciled) so
        # systemd transitions the unit to ``active`` well within
        # ``TimeoutStartSec``, then open ``/dev/watchdog`` and emit
        # the first ``WATCHDOG=1`` ping; the runtime loop pings every
        # reconcile cycle thereafter.
        watchdog.mark_ready()
        watchdog.start_pinging(ping_interval_seconds=LOG_FOLLOWER_RECONCILE_INTERVAL_SECONDS)
        try:
            run_runtime_loop(
                watchdog=watchdog,
                resource_monitor=resource_monitor,
            )
        except KeyboardInterrupt:
            logger.info("Received KeyboardInterrupt, shutting down edge-core")
            shutdown_event.set()
        finally:
            watchdog.stop()


@cli.command(name="__selfcheck_sdk", hidden=True)
def selfcheck_sdk() -> None:
    """Hidden packaged-runtime check for generated SDK imports."""
    raise click.exceptions.Exit(run_sdk_selfcheck())


@cli.command(name="__selfcheck_tls", hidden=True)
@click.argument("host", default="github.com")
def selfcheck_tls(host: str) -> None:
    """Hidden packaged-runtime check that TLS verification finds CA certificates."""
    raise click.exceptions.Exit(run_tls_selfcheck(host))


@cli.command(name="__ensure-systemd-unit", hidden=True)
@click.option(
    "--install",
    is_flag=True,
    default=False,
    help="Create the unit even when none exists yet (used by 'cyberwave edge install').",
)
@click.option(
    "--binary-path",
    default=None,
    help="ExecStart command. Defaults to the existing unit's, else /usr/bin/cyberwave-edge-core.",
)
@click.option(
    "--config-dir",
    default=None,
    help="CYBERWAVE_EDGE_CONFIG_DIR for the unit. Defaults to the existing unit's value.",
)
def ensure_systemd_unit_command(
    install: bool, binary_path: str | None, config_dir: str | None
) -> None:
    """Hidden: write the systemd unit if it changed, then daemon-reload. Never restarts."""
    from .systemd_unit import EnsureOutcome, ensure_systemd_unit

    try:
        result = ensure_systemd_unit(
            install=install, binary_path=binary_path, config_dir=config_dir
        )
    except OSError as exc:
        click.echo(f"ensure-systemd-unit: cannot write unit: {exc}", err=True)
        raise click.exceptions.Exit(1)

    if result.outcome is EnsureOutcome.SKIPPED_NO_UNIT:
        click.echo(f"ensure-systemd-unit: {result.unit_path} not present, nothing to do")
    elif result.outcome is EnsureOutcome.UNCHANGED:
        click.echo(f"ensure-systemd-unit: {result.unit_path} up to date")
    else:
        click.echo(f"ensure-systemd-unit: wrote {result.unit_path}")
        if result.daemon_reload_error:
            click.echo(
                f"ensure-systemd-unit: systemctl daemon-reload failed: "
                f"{result.daemon_reload_error}",
                err=True,
            )
        elif result.daemon_reloaded:
            click.echo("ensure-systemd-unit: systemd reloaded (service not restarted)")


@cli.command()
def status() -> None:
    """Show current credential, token, and MQTT status."""
    console.print("\n[bold]Cyberwave Edge Core — Status[/bold]\n")

    _t0 = time.perf_counter()
    token = load_token()
    if not token:
        console.print(f"  [red]✗[/red] Credentials [dim]({(time.perf_counter() - _t0):.3f}s)[/dim]")
        console.print("  [dim]—[/dim] Token")
        console.print("  [dim]—[/dim] MQTT broker")
        console.print()
        return

    console.print(f"  [green]✓[/green] Credentials [dim]({(time.perf_counter() - _t0):.3f}s)[/dim]")

    _t0 = time.perf_counter()
    token_ok = validate_token(token)
    if token_ok:
        console.print(f"  [green]✓[/green] Token [dim]({(time.perf_counter() - _t0):.3f}s)[/dim]")
    else:
        console.print(f"  [red]✗[/red] Token [dim]({(time.perf_counter() - _t0):.3f}s)[/dim]")
        console.print("  [dim]—[/dim] MQTT broker")
        console.print()
        return

    _t0 = time.perf_counter()
    mqtt_ok = check_mqtt_connection(token)
    elapsed = time.perf_counter() - _t0
    if mqtt_ok:
        console.print(f"  [green]✓[/green] MQTT broker [dim]({elapsed:.3f}s)[/dim]")
    else:
        console.print(f"  [red]✗[/red] MQTT broker [dim]({elapsed:.3f}s)[/dim]")

    console.print()


# ---------------------------------------------------------------------------
# Worker subcommand group
# ---------------------------------------------------------------------------


@cli.group()
def worker() -> None:
    """Manage the edge worker container."""


def _get_worker_manager() -> "WorkerManager":  # type: ignore[name-defined]  # noqa: F821
    """Build a WorkerManager from the current edge configuration."""
    from .startup import _list_linked_twin_uuids_for_fingerprint, get_or_create_fingerprint
    from .worker_manager import WorkerManager, resolve_worker_image

    token = load_token()
    if not token:
        console.print("[red]No credentials found. Run 'cyberwave login' first.[/red]")
        sys.exit(1)

    environment_uuid = load_environment_uuid()
    if not environment_uuid:
        console.print(
            "[red]No linked environment found. "
            "Run 'cyberwave link' to associate this edge with an environment.[/red]"
        )
        sys.exit(1)

    twin_uuids: list[str] = []
    if environment_uuid:
        try:
            fingerprint = get_or_create_fingerprint()
            if fingerprint:
                twin_uuids = _list_linked_twin_uuids_for_fingerprint(
                    token, environment_uuid, fingerprint
                )
        except Exception:
            logger.debug("Failed to resolve twin UUIDs for environment", exc_info=True)

    return WorkerManager(
        config_dir=CONFIG_DIR,
        environment_uuid=environment_uuid,
        token=token,
        twin_uuids=twin_uuids,
        image=resolve_worker_image(),
    )


@worker.command(name="start")
def worker_start() -> None:
    """Start the worker container (ensures models are cached first)."""
    wm = _get_worker_manager()
    ok = wm.start()
    if ok:
        console.print(
            f"[green]✓[/green] Worker container [bold]{wm._container_name}[/bold] started"
        )
    else:
        console.print(
            f"[red]✗[/red] Failed to start worker container [bold]{wm._container_name}[/bold]"
        )
        sys.exit(1)


@worker.command(name="stop")
def worker_stop() -> None:
    """Stop the worker container."""
    wm = _get_worker_manager()
    ok = wm.stop()
    if ok:
        console.print(
            f"[green]✓[/green] Worker container [bold]{wm._container_name}[/bold] stopped"
        )
    else:
        console.print("[red]✗[/red] Failed to stop worker container")
        sys.exit(1)


@worker.command(name="restart")
def worker_restart() -> None:
    """Restart the worker container (re-scans workers, re-ensures models)."""
    wm = _get_worker_manager()
    ok = wm.restart()
    if ok:
        console.print(
            f"[green]✓[/green] Worker container [bold]{wm._container_name}[/bold] restarted"
        )
    else:
        console.print("[red]✗[/red] Failed to restart worker container")
        sys.exit(1)


@worker.command(name="status")
def worker_status() -> None:
    """Show worker container state, loaded workers, cached models, and health."""
    from .model_manager import ModelManager
    from .worker_health import WorkerHealthMonitor

    wm = _get_worker_manager()
    # Attach a health monitor so status() includes restart / health data.
    health_monitor = WorkerHealthMonitor(container_name=wm._container_name)
    wm.set_health_monitor(health_monitor)
    ws = wm.status()

    status_color = (
        "green"
        if ws.status == "running"
        else ("yellow" if ws.status in {"restarting", "created"} else "red")
    )
    cb_suffix = (
        " [bold red][circuit-breaker tripped][/bold red]" if ws.circuit_breaker_tripped else ""
    )
    console.print(
        f"\n[bold]Worker container:[/bold] {ws.container_name} "
        f"([{status_color}]{ws.status}[/{status_color}]){cb_suffix}\n"
    )

    if ws.worker_files:
        console.print("[bold]  Workers:[/bold]")
        for wf in ws.worker_files:
            console.print(f"    {wf}")
    else:
        console.print("  [dim]No worker files found in workers directory[/dim]")

    models_dir = wm._models_dir()
    mm = ModelManager(
        cache_dir=models_dir,
        api_token=load_token() or "",
        base_url=get_runtime_env_var("CYBERWAVE_BASE_URL", DEFAULT_API_URL) or DEFAULT_API_URL,
    )
    cached = mm.list_cached_models()
    if cached:
        console.print("\n[bold]  Models:[/bold]")
        for model in cached:
            console.print(f"    {model.model_id:<30} {model.size_bytes / 1_000_000:.1f} MB")
    else:
        console.print("\n  [dim]No cached models[/dim]")

    gpu_label = "[green]enabled[/green]" if ws.gpu_enabled else "[dim]not detected[/dim]"
    console.print(f"\n  GPU: {gpu_label}")
    console.print(f"  Workers dir: {ws.workers_dir}")
    console.print(f"  Models dir:  {ws.models_dir}")

    # Health / restart summary.
    console.print("\n[bold]  Health:[/bold]")
    console.print(f"    Total restarts:  {ws.restart_count}")
    console.print(f"    Recent restarts: {ws.recent_restarts} (5-min window)")
    if ws.circuit_breaker_tripped:
        console.print("    [red]Circuit-breaker: TRIPPED — automatic restarts suppressed[/red]")
    else:
        console.print("    Circuit-breaker: [green]closed[/green]")
    if ws.health_state and ws.health_state.uptime_seconds is not None:
        uptime = ws.health_state.uptime_seconds
        console.print(f"    Uptime:          {uptime:.0f}s")
    console.print()


@worker.command(name="health")
def worker_health() -> None:
    """Show detailed worker health: restart history and circuit-breaker state."""
    from .worker_health import WorkerHealthMonitor

    wm = _get_worker_manager()
    health_monitor = WorkerHealthMonitor(container_name=wm._container_name)
    wm.set_health_monitor(health_monitor)
    ws = wm.status()
    hs = ws.health_state

    console.print(f"\n[bold]Worker Health — {wm._container_name}[/bold]\n")

    status_color = (
        "green"
        if ws.status == "running"
        else ("yellow" if ws.status in {"restarting", "created"} else "red")
    )
    console.print(f"  Container status: [{status_color}]{ws.status}[/{status_color}]")

    if hs is not None:
        healthy_label = "[green]healthy[/green]" if hs.is_healthy else "[red]unhealthy[/red]"
        ready_label = "[green]ready[/green]" if hs.is_ready else "[yellow]not ready[/yellow]"
        console.print(f"  Health:           {healthy_label}")
        console.print(f"  Readiness:        {ready_label}")

        if hs.uptime_seconds is not None:
            console.print(f"  Uptime:           {hs.uptime_seconds:.0f}s")

        console.print("\n  [bold]Restart accounting:[/bold]")
        console.print(f"    Total:    {hs.restart_count}")
        console.print(f"    Recent:   {hs.recent_restarts} (5-min window)")

        if hs.circuit_breaker_tripped:
            import datetime

            tripped_ts = (
                datetime.datetime.fromtimestamp(hs.circuit_breaker_tripped_at).isoformat()
                if hs.circuit_breaker_tripped_at
                else "unknown"
            )
            console.print(f"\n  [bold red]Circuit-breaker: TRIPPED[/bold red] at {tripped_ts}")
            console.print("  Automatic restarts are suppressed until the 5-minute window clears.")
        else:
            console.print("\n  Circuit-breaker: [green]closed[/green]")

        if hs.restart_records:
            console.print(f"\n  [bold]Restart history ({len(hs.restart_records)} events):[/bold]")
            import datetime

            for rec in hs.restart_records[-10:]:
                ts = datetime.datetime.fromtimestamp(rec.timestamp).strftime("%H:%M:%S")
                ok_label = "[green]ok[/green]" if rec.success else "[red]failed[/red]"
                console.print(f"    {ts}  {rec.reason:<30} {ok_label}")
        else:
            console.print("\n  [dim]No restarts recorded in this session[/dim]")
    else:
        console.print("\n  [dim]Health monitor not available[/dim]")

    console.print()


@worker.command(name="logs")
@click.option("--no-follow", is_flag=True, default=False, help="Print logs without following.")
def worker_logs(no_follow: bool) -> None:
    """Stream worker container logs."""
    wm = _get_worker_manager()
    wm.logs(follow=not no_follow)


def main() -> None:
    """Entry point for PyInstaller binary."""
    cli()


if __name__ == "__main__":
    main()
