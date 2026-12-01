"""Block slot selection through startup, without Docker or control-plane requests."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from cyberwave_edge_core import blocks, startup
from cyberwave_edge_core import driver_selection as selection
from cyberwave_edge_core.docker_helpers import driver_container_name

TWIN = "12345678-1111-1111-1111-111111111111"
OTHER = "12345678-2222-2222-2222-222222222222"


def _raw(**overrides):
    return {
        "uuid": "block-nav",
        "package": "ros2-nav2",
        "version": "1.2.3",
        "image": "custom/nav:1.2.3",
        "params": {},
        "twin_uuid": TWIN,
        "environment_uuid": "env",
        **overrides,
    }


@pytest.fixture(autouse=True)
def isolated_blocks(monkeypatch):
    for name, value in (
        ("_latest", None),
        ("_pending", None),
        ("_worker", None),
        ("_slots", {}),
        ("_claims", {}),
        ("_driver_starts", 0),
    ):
        monkeypatch.setattr(blocks, name, value)
    monkeypatch.setattr(blocks, "_slot_occupants", lambda twin, package: set())
    monkeypatch.setattr(blocks.docker_helpers, "docker_container_exists", lambda name: False)
    threads = []

    class QueuedThread:
        def __init__(self, *, target, **kwargs):
            self.target = target

        def start(self):
            threads.append(self)

    monkeypatch.setattr(blocks.threading, "Thread", QueuedThread)
    monkeypatch.setattr(startup, "load_token", lambda: "token")
    monkeypatch.setattr(startup, "load_driver_overrides", dict)
    monkeypatch.setattr(startup, "_resolve_driver_image_tag", lambda image: image)
    monkeypatch.setattr(startup, "_maybe_rewrite_jetson_tag", lambda image, name: image)
    return threads


@pytest.fixture
def graph():
    doc = {
        "services": {
            "plant": {"image": "driver:1", "network_mode": "host"},
            "nav2": {
                "image": "default/nav:1",
                "network_mode": "host",
                "x-cyberwave": {"block": "ros2-nav2"},
                "environment": {"ROS_DOMAIN_ID": "42", "SERVICE": "specific"},
                "depends_on": {"plant": {"condition": "service_healthy"}},
            },
            "slam": {
                "image": "default/slam:1",
                "network_mode": "host",
                "x-cyberwave": {"block": "ros2-slam"},
            },
            "nav-bridge": {
                "image": "default/nav:1",
                "network_mode": "host",
                "depends_on": {
                    "nav2": {"condition": "service_started"},
                    "plant": {"condition": "service_healthy"},
                },
            },
        }
    }
    specs, _, _ = selection._specs_from_compose(doc, {}, twin_uuid=TWIN)
    return specs, {"SHARED": "kept", "SERVICE": "shared"}, []


def _resolve(monkeypatch, graph, drivers=None, *, twin_uuid=TWIN):
    monkeypatch.setattr(startup, "_image_declared_services_for_twin", lambda *a, **k: graph)
    return startup.resolve_twin_driver_specs(
        SimpleNamespace(name="robot"),
        twin_uuid,
        drivers or {"default": {"docker_image": "driver:1"}},
        child_registry_ids=set(),
        child_camera_twin_uuids=[],
        macos_bridge_candidates=[],
        token="token",
        refresh=False,
    )


@pytest.mark.parametrize(
    "entry, skipped",
    [
        (_raw(), {"nav2"}),
        (_raw(twin_uuid=OTHER), set()),
        (_raw(twin_uuid=None), set()),
        (_raw(package="nav2"), set()),
        (_raw(package="ROS2-NAV2"), set()),
        (_raw(package="ros2-nav2-extra"), set()),
        (_raw(package="ros2-slam"), {"slam"}),
    ],
)
def test_startup_claims_only_the_exact_twins_exact_package(monkeypatch, graph, entry, skipped):
    blocks.on_discover([entry], "token")

    resolved = _resolve(monkeypatch, graph)

    assert {spec.service_name for spec in resolved} == {
        "plant",
        "nav2",
        "slam",
        "nav-bridge",
    } - skipped
    bridge = next(spec for spec in resolved if spec.service_name == "nav-bridge")
    assert bridge.depends_on == {
        name: condition
        for name, condition in {"nav2": "service_started", "plant": "service_healthy"}.items()
        if name not in skipped
    }
    # Selection must not mutate the reusable image graph, including its edges.
    source_bridge = next(spec for spec in graph[0] if spec.name == "nav-bridge")
    assert source_bridge.depends_on == {"nav2": "service_started", "plant": "service_healthy"}
    slot = blocks._slots[TWIN]["ros2-nav2"]
    assert slot.env == {"SHARED": "kept", "SERVICE": "specific", "ROS_DOMAIN_ID": "42"}
    assert slot.depends_on == {"plant": "service_healthy"}


@pytest.mark.parametrize("delivery", ["discover", "ensure"])
@pytest.mark.parametrize("blocks_first", [True, False])
def test_both_arrival_orders_reconcile_with_the_translated_slot(
    monkeypatch, graph, delivery, blocks_first
):
    reconciled = []
    monkeypatch.setattr(
        blocks,
        "reconcile",
        lambda entries, token: reconciled.append([blocks.slot_for(entry) for entry in entries]),
    )

    def deliver():
        if delivery == "discover":
            assert blocks.on_discover([_raw()], "token")
        else:
            blocks.handle_ensure_blocks({"blocks": [_raw()]})

    if blocks_first:
        deliver()
        blocks._drain()
        assert reconciled == [[None]]
        assert blocks._pending is None
    resolved = _resolve(monkeypatch, graph)
    if not blocks_first:
        assert {spec.service_name for spec in resolved} >= {"nav2"}
        deliver()
    else:
        assert "nav2" not in {spec.service_name for spec in resolved}
    blocks._drain()

    assert reconciled[-1] == [blocks._slots[TWIN]["ros2-nav2"]]
    assert reconciled[-1][0].image == "default/nav:1"


@pytest.mark.parametrize("fallback", ["inline", "single"])
def test_fallback_clears_previous_slots_and_claims(monkeypatch, graph, fallback):
    blocks.on_discover([_raw()], "token")
    _resolve(monkeypatch, graph)
    assert (TWIN, "ros2-nav2") in blocks._claims
    if fallback == "inline":
        drivers = {"default": {"services": [{"name": "ordinary", "image": "inline:1"}]}}
    else:
        drivers = {"default": {"docker_image": "single:1"}}

    resolved = _resolve(monkeypatch, None, drivers)

    assert TWIN not in blocks._slots
    assert (TWIN, "ros2-nav2") not in blocks._claims
    assert blocks.slot_for(blocks.parse_entry(_raw())) is None
    assert [spec.driver_image for spec in resolved] == [f"{fallback}:1"]


def test_removing_the_block_restores_the_default_and_retries_a_failed_launch(monkeypatch, graph):
    blocks.on_discover([_raw()], "token")
    _resolve(monkeypatch, graph)
    name = driver_container_name(TWIN, "nav2")
    monkeypatch.setattr(startup, "load_saved_fingerprint", lambda: "fingerprint")
    monkeypatch.setattr(startup, "load_environment_uuid", lambda: "env")
    relaunch = MagicMock(
        side_effect=[
            [{"twin_uuid": TWIN, "service_name": "nav2", "success": False}],
            [{"twin_uuid": TWIN, "service_name": "nav2", "success": True}],
        ]
    )
    monkeypatch.setattr(startup, "fetch_and_run_twin_drivers", relaunch)
    monkeypatch.setattr(blocks.docker_helpers, "docker_available", lambda: True)
    monkeypatch.setattr(blocks.REPORTER, "forget", lambda *args: None)
    monkeypatch.setattr(blocks.REPORTER, "known", set)
    existing = {"cyberwave-block-block-nav"}
    monkeypatch.setattr(
        blocks.docker_helpers, "docker_names_with_label", lambda label: set(existing)
    )
    remove = MagicMock(return_value=False)
    monkeypatch.setattr(blocks, "_remove", remove)
    monkeypatch.setattr(startup, "begin_driver_activation", lambda twin: False)
    monkeypatch.setattr(startup, "end_driver_activation", lambda twin: None)
    blocks.on_discover([], "token")

    # Never launch a default alongside a block whose removal failed, or while
    # another activation holds this twin.
    blocks.reconcile([], "token")
    remove.assert_not_called()
    monkeypatch.setattr(startup, "begin_driver_activation", lambda twin: True)
    assert blocks.reconcile([], "token").failed == ["cyberwave-block-block-nav"]
    relaunch.assert_not_called()
    remove.return_value = True
    assert blocks.reconcile([], "token").removed == ["cyberwave-block-block-nav"]
    assert (TWIN, "ros2-nav2") in blocks._claims
    existing.clear()
    blocks.reconcile([], "token")
    assert (TWIN, "ros2-nav2") not in blocks._claims
    blocks.reconcile([], "token")
    assert relaunch.call_count == 2
    relaunch.assert_called_with(
        "token",
        "env",
        "fingerprint",
        only_container_names={name},
        only_twin_uuids={TWIN},
        pull_images=False,
    )


@pytest.mark.parametrize("raises", [False, True])
def test_driver_fetch_defers_discovered_blocks_until_it_returns(
    monkeypatch, isolated_blocks, raises
):
    def list_twins(**kwargs):
        blocks.on_discover([_raw()], "token")
        assert blocks._driver_starts > 0
        assert isolated_blocks == []
        if raises:
            raise RuntimeError("offline")
        return []

    client = SimpleNamespace(twins=SimpleNamespace(list=list_twins))
    monkeypatch.setattr(startup, "Cyberwave", lambda **kwargs: client)
    if raises:
        with pytest.raises(RuntimeError, match="offline"):
            startup.fetch_and_run_twin_drivers("token", "env", "fingerprint")
    else:
        assert startup.fetch_and_run_twin_drivers("token", "env", "fingerprint") == []
    assert blocks._driver_starts == 0
    assert len(isolated_blocks) == 1


def test_normal_startup_defers_discover_even_before_the_driver_fetch(monkeypatch, isolated_blocks):
    monkeypatch.setattr(startup, "_fix_config_dir_ownership", lambda: None)
    monkeypatch.setattr(startup, "_ensure_config_subdirs", lambda: None)
    monkeypatch.setattr(startup.console, "print", lambda *args, **kwargs: None)

    def rejected_token(token):
        blocks.on_discover([_raw()], token)
        assert blocks._driver_starts > 0
        assert isolated_blocks == []
        return startup.TOKEN_REJECTED

    monkeypatch.setattr(startup, "check_token", rejected_token)
    assert startup.run_startup_checks() is False
    assert blocks._driver_starts == 0
    assert len(isolated_blocks) == 1


def test_boot_waits_for_previous_slot_container_to_be_reaped(monkeypatch, graph):
    def occupants(twin, package):
        return {"cyberwave-block-old"} if package == "ros2-nav2" else set()

    monkeypatch.setattr(blocks, "_slot_occupants", occupants)
    blocks.on_discover([], "token")
    specs = _resolve(monkeypatch, graph)
    assert "nav2" not in {spec.service_name for spec in specs}
    assert blocks._claims[(TWIN, "ros2-nav2")] == "cyberwave-block-old"

    monkeypatch.setattr(blocks, "_slot_occupants", lambda twin, package: set())
    assert "nav2" in {spec.service_name for spec in _resolve(monkeypatch, graph)}


@pytest.mark.parametrize("failed_package", ["ros2-nav2", "ros2-slam"])
@pytest.mark.parametrize("occupied", [False, True])
def test_unknown_slot_occupancy_preserves_caches_and_recovers_per_twin(
    monkeypatch, graph, isolated_blocks, failed_package, occupied
):
    old_slot = selection._ServiceSpec(image="old/nav:1", name="old-nav")
    previous_slots = {"ros2-nav2": old_slot, "retired": old_slot}
    previous_claims = {
        (TWIN, "ros2-nav2"): "cyberwave-block-old",
        (TWIN, "retired"): "cyberwave-block-retired",
    }
    blocks._slots[TWIN] = previous_slots
    blocks._claims.update(previous_claims)
    blocks._latest = ([], "token")
    pending = blocks._pending = ([], "previous-token")

    def lookup(twin, package):
        if twin == TWIN and package == failed_package:
            return None
        return set()

    monkeypatch.setattr(blocks, "_slot_occupants", lookup)
    slots = {spec.block_package: spec for spec in graph[0] if spec.block_package}
    with pytest.raises(RuntimeError, match="Check Docker daemon access") as failed:
        blocks.set_twin_slots(TWIN, slots)
    assert TWIN in str(failed.value)
    assert failed_package in str(failed.value)
    assert blocks._slots == {TWIN: previous_slots}
    assert blocks._slots[TWIN] is previous_slots
    assert blocks._claims == previous_claims
    assert blocks._pending is pending
    assert isolated_blocks == []

    # Normal startup handles this as a per-twin resolution error, so another
    # twin can still resolve and start its known-empty default services.
    with pytest.raises(startup.DriverResolutionError) as rejected:
        _resolve(monkeypatch, graph)
    assert rejected.value.kind == startup.DriverResolutionError.UNUSABLE_TOPOLOGY
    assert isinstance(rejected.value.__cause__, RuntimeError)
    assert blocks._slots[TWIN] is previous_slots
    assert blocks._claims == previous_claims
    other_specs = _resolve(monkeypatch, graph, twin_uuid=OTHER)
    assert {spec.service_name for spec in other_specs} == {"plant", "nav2", "slam", "nav-bridge"}
    assert blocks._slots[TWIN] is previous_slots
    assert blocks._claims == previous_claims

    def recovered_lookup(twin, package):
        if occupied and twin == TWIN and package == "ros2-nav2":
            return {"cyberwave-block-old"}
        return set()

    monkeypatch.setattr(blocks, "_slot_occupants", recovered_lookup)
    recovered = _resolve(monkeypatch, graph)
    expected = {"plant", "nav2", "slam", "nav-bridge"}
    if occupied:
        expected.remove("nav2")
    assert {spec.service_name for spec in recovered} == expected
    assert set(blocks._slots[TWIN]) == {"ros2-nav2", "ros2-slam"}
    assert blocks._slots[TWIN] is not previous_slots
    assert (TWIN, "retired") not in blocks._claims
