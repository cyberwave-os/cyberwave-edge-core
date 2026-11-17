from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

import cyberwave_edge_core.startup as startup
from cyberwave_edge_core.docker_helpers import driver_container_name


class FakeTwin:
    def __init__(
        self,
        *,
        uuid: str,
        name: str,
        metadata: dict,
        asset_uuid: str,
        attach_to_twin_uuid: str | None = None,
    ) -> None:
        self.uuid = uuid
        self.name = name
        self.metadata = metadata
        self.asset_uuid = asset_uuid
        self.asset_id = asset_uuid
        self.attach_to_twin_uuid = attach_to_twin_uuid

    def to_dict(self) -> dict:
        payload = {
            "uuid": self.uuid,
            "name": self.name,
            "metadata": self.metadata,
        }
        if self.attach_to_twin_uuid:
            payload["attach_to_twin_uuid"] = self.attach_to_twin_uuid
        return payload


class FakeAsset:
    def __init__(self, *, metadata: dict, registry_id: str = "") -> None:
        self.metadata = metadata
        self.registry_id = registry_id

    def to_dict(self) -> dict:
        return {
            "metadata": self.metadata,
            "registry_id": self.registry_id,
        }


class FakeTwinsAPI:
    def __init__(self, twins: list[FakeTwin]) -> None:
        self._twins = twins
        self._by_uuid = {twin.uuid: twin for twin in twins}

    def list(self, environment_id: str) -> list[FakeTwin]:
        return self._twins

    def get_raw(self, twin_uuid: str) -> dict:
        twin = self._by_uuid[twin_uuid]
        return {"attach_to_twin_uuid": twin.attach_to_twin_uuid}


class FakeAssetsAPI:
    def __init__(self, assets: dict[str, FakeAsset]) -> None:
        self._assets = assets

    def get(self, asset_uuid: str) -> FakeAsset:
        return self._assets[asset_uuid]


def _stub_client(twins: list[FakeTwin], assets: dict[str, FakeAsset]) -> SimpleNamespace:
    return SimpleNamespace(
        twins=FakeTwinsAPI(twins),
        assets=FakeAssetsAPI(assets),
    )


def test_camera_child_twin_driver_is_skipped_and_passed_to_parent(monkeypatch) -> None:
    fingerprint = "edge-fingerprint"
    parent_uuid = "11111111-1111-1111-1111-111111111111"
    child_uuid = "22222222-2222-2222-2222-222222222222"

    parent_asset_uuid = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    child_asset_uuid = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"

    parent_twin = FakeTwin(
        uuid=parent_uuid,
        name="SO101 parent",
        asset_uuid=parent_asset_uuid,
        metadata={
            "edge_fingerprint": fingerprint,
            "drivers": {"default": {"docker_image": "cyberwaveos/so101-driver"}},
        },
    )
    child_camera_twin = FakeTwin(
        uuid=child_uuid,
        name="Wrist camera child",
        asset_uuid=child_asset_uuid,
        attach_to_twin_uuid=parent_uuid,
        metadata={
            "edge_fingerprint": fingerprint,
            "drivers": {"default": {"docker_image": "cyberwaveos/camera-driver"}},
        },
    )

    assets = {
        parent_asset_uuid: FakeAsset(
            metadata={},
            registry_id="the-robot-studio/so101",
        ),
        child_asset_uuid: FakeAsset(
            metadata={
                "universal_schema": {
                    "sensors": [
                        {"id": "camera", "type": "camera"},
                    ]
                }
            },
            registry_id="cyberwave/standard-cam",
        ),
    }
    fake_client = _stub_client([parent_twin, child_camera_twin], assets)

    monkeypatch.setattr(startup, "Cyberwave", lambda base_url, api_key: fake_client)
    monkeypatch.setattr(startup, "_check_and_alert_sensors_devices", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        startup,
        "_pull_driver_images_parallel",
        lambda images, **kw: {img: True for img in images},
    )

    written_twins: list[str] = []

    def _fake_write(twin_uuid: str, twin_data: dict, asset_data: dict) -> bool:
        written_twins.append(twin_uuid)
        return True

    monkeypatch.setattr(startup, "write_or_update_twin_json_file", _fake_write)

    run_calls: list[dict] = []

    def _fake_run(
        image: str,
        params: list[str],
        *,
        twin_uuid: str,
        token: str,
        child_camera_twin_uuids: list[str] | None = None,
        macos_bridge_device_candidates: list[str] | None = None,
        skip_pull: bool = False,
        prefer_gpu: bool = False,
        gpu_spec: str = "all",
        service_name: str | None = None,
        command: list[str] | None = None,
        service_env: dict[str, str] | None = None,
        extra_networks: list[str] | None = None,
        driver_alert_ctx: object = None,
    ) -> bool:
        run_calls.append(
            {
                "image": image,
                "twin_uuid": twin_uuid,
                "child_camera_twin_uuids": child_camera_twin_uuids or [],
            }
        )
        return True

    monkeypatch.setattr(startup, "_run_docker_image", _fake_run)

    results = startup.fetch_and_run_twin_drivers("test-token", "env-uuid", fingerprint)

    assert [result["twin_uuid"] for result in results] == [parent_uuid]
    assert len(run_calls) == 1
    assert run_calls[0]["twin_uuid"] == parent_uuid
    assert run_calls[0]["child_camera_twin_uuids"] == [child_uuid]
    assert set(written_twins) == {parent_uuid, child_uuid}


def test_non_camera_child_twin_is_not_skipped(monkeypatch) -> None:
    fingerprint = "edge-fingerprint"
    parent_uuid = "33333333-3333-3333-3333-333333333333"
    child_uuid = "44444444-4444-4444-4444-444444444444"

    parent_asset_uuid = "cccccccc-cccc-cccc-cccc-cccccccccccc"
    child_asset_uuid = "dddddddd-dddd-dddd-dddd-dddddddddddd"

    parent_twin = FakeTwin(
        uuid=parent_uuid,
        name="Robot parent",
        asset_uuid=parent_asset_uuid,
        metadata={
            "edge_fingerprint": fingerprint,
            "drivers": {"default": {"docker_image": "cyberwaveos/robot-driver"}},
        },
    )
    child_non_camera_twin = FakeTwin(
        uuid=child_uuid,
        name="Auxiliary child",
        asset_uuid=child_asset_uuid,
        attach_to_twin_uuid=parent_uuid,
        metadata={
            "edge_fingerprint": fingerprint,
            "drivers": {"default": {"docker_image": "cyberwaveos/aux-driver"}},
        },
    )

    assets = {
        parent_asset_uuid: FakeAsset(
            metadata={},
            registry_id="the-robot-studio/so101",
        ),
        child_asset_uuid: FakeAsset(
            metadata={
                "universal_schema": {
                    "sensors": [
                        {"id": "laser", "type": "lidar"},
                    ]
                }
            },
            registry_id="cyberwave/lidar",
        ),
    }
    fake_client = _stub_client([parent_twin, child_non_camera_twin], assets)

    monkeypatch.setattr(startup, "Cyberwave", lambda base_url, api_key: fake_client)
    monkeypatch.setattr(startup, "_check_and_alert_sensors_devices", lambda *args, **kwargs: None)
    monkeypatch.setattr(startup, "write_or_update_twin_json_file", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        startup,
        "_pull_driver_images_parallel",
        lambda images, **kw: {img: True for img in images},
    )

    run_calls: list[dict] = []

    def _fake_run(
        image: str,
        params: list[str],
        *,
        twin_uuid: str,
        token: str,
        child_camera_twin_uuids: list[str] | None = None,
        macos_bridge_device_candidates: list[str] | None = None,
        skip_pull: bool = False,
        prefer_gpu: bool = False,
        gpu_spec: str = "all",
        service_name: str | None = None,
        command: list[str] | None = None,
        service_env: dict[str, str] | None = None,
        extra_networks: list[str] | None = None,
        driver_alert_ctx: object = None,
    ) -> bool:
        run_calls.append(
            {
                "image": image,
                "twin_uuid": twin_uuid,
                "child_camera_twin_uuids": child_camera_twin_uuids or [],
            }
        )
        return True

    monkeypatch.setattr(startup, "_run_docker_image", _fake_run)

    results = startup.fetch_and_run_twin_drivers("test-token", "env-uuid", fingerprint)

    assert len(results) == 2
    assert {result["twin_uuid"] for result in results} == {parent_uuid, child_uuid}
    assert len(run_calls) == 2
    by_twin = {call["twin_uuid"]: call for call in run_calls}
    assert by_twin[parent_uuid]["child_camera_twin_uuids"] == []
    assert by_twin[child_uuid]["child_camera_twin_uuids"] == []


def test_parent_driver_variant_selected_from_child_registry_id(monkeypatch) -> None:
    fingerprint = "edge-fingerprint"
    parent_uuid = "55555555-5555-5555-5555-555555555555"
    child_uuid = "66666666-6666-6666-6666-666666666666"

    parent_asset_uuid = "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee"
    child_asset_uuid = "ffffffff-ffff-ffff-ffff-ffffffffffff"

    parent_twin = FakeTwin(
        uuid=parent_uuid,
        name="SO101 parent",
        asset_uuid=parent_asset_uuid,
        metadata={
            "edge_fingerprint": fingerprint,
            "drivers": {
                "default": {"docker_image": "cyberwaveos/so101-driver"},
                "intel/realsensed455": {
                    "docker_image": "cyberwaveos/so101-driver:latest-realsense"
                },
            },
        },
    )
    child_camera_twin = FakeTwin(
        uuid=child_uuid,
        name="Realsense child",
        asset_uuid=child_asset_uuid,
        attach_to_twin_uuid=parent_uuid,
        metadata={
            "edge_fingerprint": fingerprint,
            "drivers": {"default": {"docker_image": "cyberwaveos/camera-driver"}},
        },
    )

    assets = {
        parent_asset_uuid: FakeAsset(
            metadata={},
            registry_id="the-robot-studio/so101",
        ),
        child_asset_uuid: FakeAsset(
            metadata={},
            registry_id="intel/realsensed455",
        ),
    }
    fake_client = _stub_client([parent_twin, child_camera_twin], assets)

    monkeypatch.setattr(startup, "Cyberwave", lambda base_url, api_key: fake_client)
    monkeypatch.setattr(startup, "_check_and_alert_sensors_devices", lambda *args, **kwargs: None)
    monkeypatch.setattr(startup, "write_or_update_twin_json_file", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        startup,
        "_pull_driver_images_parallel",
        lambda images, **kw: {img: True for img in images},
    )

    run_calls: list[dict] = []

    def _fake_run(
        image: str,
        params: list[str],
        *,
        twin_uuid: str,
        token: str,
        child_camera_twin_uuids: list[str] | None = None,
        macos_bridge_device_candidates: list[str] | None = None,
        skip_pull: bool = False,
        prefer_gpu: bool = False,
        gpu_spec: str = "all",
        service_name: str | None = None,
        command: list[str] | None = None,
        service_env: dict[str, str] | None = None,
        extra_networks: list[str] | None = None,
        driver_alert_ctx: object = None,
    ) -> bool:
        run_calls.append(
            {
                "image": image,
                "twin_uuid": twin_uuid,
                "child_camera_twin_uuids": child_camera_twin_uuids or [],
            }
        )
        return True

    monkeypatch.setattr(startup, "_run_docker_image", _fake_run)

    results = startup.fetch_and_run_twin_drivers("test-token", "env-uuid", fingerprint)

    assert [result["twin_uuid"] for result in results] == [parent_uuid]
    assert len(run_calls) == 1
    assert run_calls[0]["twin_uuid"] == parent_uuid
    assert run_calls[0]["image"] == "cyberwaveos/so101-driver:latest-realsense"
    assert run_calls[0]["child_camera_twin_uuids"] == [child_uuid]


def test_non_camera_child_with_unmatched_registry_id_runs_independently(monkeypatch) -> None:
    fingerprint = "edge-fingerprint"
    parent_uuid = "77777777-7777-7777-7777-777777777777"
    child_uuid = "88888888-8888-8888-8888-888888888888"

    parent_asset_uuid = "99999999-9999-9999-9999-999999999999"
    child_asset_uuid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"

    parent_twin = FakeTwin(
        uuid=parent_uuid,
        name="SO101 parent",
        asset_uuid=parent_asset_uuid,
        metadata={
            "edge_fingerprint": fingerprint,
            "drivers": {
                "default": {"docker_image": "cyberwaveos/so101-driver"},
                "intel/realsensed455": {
                    "docker_image": "cyberwaveos/so101-driver:latest-realsense"
                },
            },
        },
    )
    child_twin = FakeTwin(
        uuid=child_uuid,
        name="Different child",
        asset_uuid=child_asset_uuid,
        attach_to_twin_uuid=parent_uuid,
        metadata={
            "edge_fingerprint": fingerprint,
            "drivers": {"default": {"docker_image": "cyberwaveos/aux-driver"}},
        },
    )

    assets = {
        parent_asset_uuid: FakeAsset(
            metadata={},
            registry_id="the-robot-studio/so101",
        ),
        child_asset_uuid: FakeAsset(
            metadata={},
            registry_id="intel/d435",
        ),
    }
    fake_client = _stub_client([parent_twin, child_twin], assets)

    monkeypatch.setattr(startup, "Cyberwave", lambda base_url, api_key: fake_client)
    monkeypatch.setattr(startup, "_check_and_alert_sensors_devices", lambda *args, **kwargs: None)
    monkeypatch.setattr(startup, "write_or_update_twin_json_file", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        startup,
        "_pull_driver_images_parallel",
        lambda images, **kw: {img: True for img in images},
    )

    run_calls: list[dict] = []

    def _fake_run(
        image: str,
        params: list[str],
        *,
        twin_uuid: str,
        token: str,
        child_camera_twin_uuids: list[str] | None = None,
        macos_bridge_device_candidates: list[str] | None = None,
        skip_pull: bool = False,
        prefer_gpu: bool = False,
        gpu_spec: str = "all",
        service_name: str | None = None,
        command: list[str] | None = None,
        service_env: dict[str, str] | None = None,
        extra_networks: list[str] | None = None,
        driver_alert_ctx: object = None,
    ) -> bool:
        run_calls.append(
            {
                "image": image,
                "twin_uuid": twin_uuid,
                "child_camera_twin_uuids": child_camera_twin_uuids or [],
            }
        )
        return True

    monkeypatch.setattr(startup, "_run_docker_image", _fake_run)

    results = startup.fetch_and_run_twin_drivers("test-token", "env-uuid", fingerprint)

    assert len(results) == 2
    by_twin_result = {result["twin_uuid"]: result for result in results}
    assert by_twin_result[parent_uuid]["driver_image"] == "cyberwaveos/so101-driver"
    assert by_twin_result[child_uuid]["driver_image"] == "cyberwaveos/aux-driver"


# --------------------------------------------------------------------------- #
# CYB-4171: only SO101/OpenArm parent images manage docked camera children
# --------------------------------------------------------------------------- #

FINGERPRINT = "edge-fingerprint"
PARENT_UUID = "c1c1c1c1-0000-0000-0000-000000000001"
# Distinct 8-char prefixes: driver_container_name keys on uuid[:8].
CAMERA_UUID = "c2c2c2c2-0000-0000-0000-000000000002"
PARENT_ASSET_UUID = "a1a1a1a1-0000-0000-0000-000000000001"
CAMERA_ASSET_UUID = "a1a1a1a1-0000-0000-0000-000000000002"
CAMERA_IMAGE = "cyberwaveos/camera-driver"


@pytest.mark.parametrize(
    "image",
    [
        "cyberwaveos/so101-driver",
        "cyberwaveos/so101-driver:latest-realsense",
        "cyberwaveos/so101-driver:jetson-0.3.1",
        "cyberwaveos/so101-driver@sha256:" + "a" * 64,
        "docker.io/cyberwaveos/so101-driver:dev",
        "cyberwaveos/openarm-driver",
        "cyberwaveos/openarm-driver:humble",
        "cyberwaveos/openarm-driver@sha256:" + "b" * 64,
        "docker.io/cyberwaveos/openarm-driver",
        "  cyberwaveos/so101-driver:dev  ",
    ],
)
def test_so101_and_openarm_images_manage_camera_children(image: str) -> None:
    assert startup.driver_image_manages_camera_children(image)


@pytest.mark.parametrize(
    "image",
    [
        "cyberwaveos/so101-driver-extra",
        "cyberwaveos/so101-driver-extra:dev",
        "cyberwaveos/openarm-driver2",
        "cyberwaveos/so101",
        "acme/so101-driver",
        "acme/cyberwaveos/so101-driver",
        "ghcr.io/cyberwaveos/so101-driver",
        "cyberwave-openarm-driver:latest",
        "cyberwaveos/g1-driver:humble",
        "cyberwaveos/camera-driver",
        "",
        None,
    ],
)
def test_other_images_do_not_manage_camera_children(image: str | None) -> None:
    assert not startup.driver_image_manages_camera_children(image)


def _parent_twin(drivers: dict, *, fingerprint: str = FINGERPRINT) -> FakeTwin:
    return FakeTwin(
        uuid=PARENT_UUID,
        name="Parent robot",
        asset_uuid=PARENT_ASSET_UUID,
        metadata={"edge_fingerprint": fingerprint, "drivers": drivers},
    )


def _camera_twin() -> FakeTwin:
    return FakeTwin(
        uuid=CAMERA_UUID,
        name="Docked C920",
        asset_uuid=CAMERA_ASSET_UUID,
        attach_to_twin_uuid=PARENT_UUID,
        metadata={
            "edge_fingerprint": FINGERPRINT,
            "drivers": {"default": {"docker_image": CAMERA_IMAGE}},
        },
    )


def _assets(parent_registry_id: str = "unitree/g1") -> dict[str, FakeAsset]:
    return {
        PARENT_ASSET_UUID: FakeAsset(metadata={}, registry_id=parent_registry_id),
        CAMERA_ASSET_UUID: FakeAsset(
            metadata={"universal_schema": {"sensors": [{"id": "camera", "type": "camera"}]}},
            registry_id="logitech/c920",
        ),
    }


def _fetch(
    monkeypatch,
    twins: list[FakeTwin],
    assets: dict[str, FakeAsset],
    *,
    driver_overrides: dict[str, str] | None = None,
    only_container_names: set[str] | None = None,
    pulled: list[str] | None = None,
    alerted_twins: list[str] | None = None,
) -> tuple[list[dict], dict[str, dict], list[str]]:
    """Run ``fetch_and_run_twin_drivers``; return results, launches by twin, JSON writes.

    *pulled* and *alerted_twins*, when given, collect every image pulled and every
    twin a ``driver_starting`` alert was created for.
    """
    pulls = pulled if pulled is not None else []
    alerts = alerted_twins if alerted_twins is not None else []

    class _Alert:
        def __init__(self, **kwargs) -> None:
            self.twin_uuid = kwargs.get("twin_uuid")

        def create(self) -> None:
            alerts.append(self.twin_uuid)

        def update_metadata(self, *a, **kw) -> None:
            pass

        def resolve(self) -> None:
            pass

        def mark_failed_and_resolve(self, *a, **kw) -> None:
            pass

    monkeypatch.setattr(startup, "DriverStartingAlertContext", _Alert)
    monkeypatch.setattr(startup, "_clear_stale_driver_starting_alerts", lambda *a, **kw: 0)
    monkeypatch.setattr(startup, "Cyberwave", lambda base_url, api_key: _stub_client(twins, assets))
    monkeypatch.setattr(startup, "_check_and_alert_sensors_devices", lambda *a, **kw: None)
    monkeypatch.setattr(startup, "load_driver_overrides", lambda: dict(driver_overrides or {}))
    monkeypatch.setattr(
        startup,
        "_pull_driver_images_parallel",
        lambda images, **kw: pulls.extend(images) or {img: True for img in images},
    )
    written: list[str] = []
    monkeypatch.setattr(
        startup,
        "write_or_update_twin_json_file",
        lambda twin_uuid, *a, **kw: written.append(twin_uuid) or True,
    )
    launched: dict[str, dict] = {}

    def _fake_run(image: str, params: list[str], **kwargs) -> bool:
        launched[kwargs["twin_uuid"]] = {
            "image": image,
            "child_camera_twin_uuids": kwargs.get("child_camera_twin_uuids") or [],
        }
        return True

    monkeypatch.setattr(startup, "_run_docker_image", _fake_run)
    results = startup.fetch_and_run_twin_drivers(
        "test-token", "env-uuid", FINGERPRINT, only_container_names=only_container_names
    )
    return results, launched, written


@pytest.mark.parametrize("camera_first", [False, True])
def test_camera_docked_to_g1_launches_its_own_image(monkeypatch, caplog, camera_first) -> None:
    """The G1/C920 case: the G1 driver ignores CYBERWAVE_CHILD_TWIN_UUIDS."""
    twins = [_parent_twin({"default": {"docker_image": "cyberwaveos/g1-driver:humble"}})]
    twins.insert(0 if camera_first else 1, _camera_twin())
    caplog.set_level(logging.INFO, logger=startup.logger.name)

    results, launched, written = _fetch(monkeypatch, twins, _assets())

    assert {result["twin_uuid"] for result in results} == {PARENT_UUID, CAMERA_UUID}
    assert launched[PARENT_UUID] == {
        "image": "cyberwaveos/g1-driver:humble",
        "child_camera_twin_uuids": [],
    }
    assert launched[CAMERA_UUID] == {"image": CAMERA_IMAGE, "child_camera_twin_uuids": []}
    assert set(written) == {PARENT_UUID, CAMERA_UUID}
    assert "does not manage camera children" in caplog.text
    assert "launching its own driver independently" in caplog.text
    assert "skipping dedicated driver startup" not in caplog.text


@pytest.mark.parametrize(
    "parent_image",
    [
        "cyberwaveos/so101-driver:0.4.2",
        "cyberwaveos/so101-driver@sha256:" + "c" * 64,
        "cyberwaveos/openarm-driver:humble",
        "docker.io/cyberwaveos/openarm-driver@sha256:" + "d" * 64,
    ],
)
def test_pinned_so101_and_openarm_parents_manage_the_docked_camera(
    monkeypatch, caplog, parent_image: str
) -> None:
    twins = [_camera_twin(), _parent_twin({"default": {"docker_image": parent_image}})]
    caplog.set_level(logging.INFO, logger=startup.logger.name)

    results, launched, written = _fetch(monkeypatch, twins, _assets("the-robot-studio/so101"))

    assert [result["twin_uuid"] for result in results] == [PARENT_UUID]
    assert launched == {
        PARENT_UUID: {"image": parent_image, "child_camera_twin_uuids": [CAMERA_UUID]}
    }
    assert set(written) == {PARENT_UUID, CAMERA_UUID}
    assert "managed by parent twin" in caplog.text


def test_near_match_parent_image_does_not_manage_the_docked_camera(monkeypatch) -> None:
    twins = [
        _parent_twin({"default": {"docker_image": "cyberwaveos/so101-driver-extra:dev"}}),
        _camera_twin(),
    ]

    _results, launched, _written = _fetch(monkeypatch, twins, _assets("the-robot-studio/so101"))

    assert launched[PARENT_UUID]["child_camera_twin_uuids"] == []
    assert launched[CAMERA_UUID]["image"] == CAMERA_IMAGE


def test_ownership_follows_the_profile_selected_by_child_registry_id(monkeypatch) -> None:
    """The child's registry ID still picks the parent's variant, and that image decides."""
    drivers = {
        "default": {"docker_image": "cyberwaveos/g1-driver:humble"},
        "logitech/c920": {"docker_image": "cyberwaveos/so101-driver:latest-realsense"},
    }
    twins = [_parent_twin(drivers), _camera_twin()]

    _results, launched, _written = _fetch(monkeypatch, twins, _assets())

    assert launched == {
        PARENT_UUID: {
            "image": "cyberwaveos/so101-driver:latest-realsense",
            "child_camera_twin_uuids": [CAMERA_UUID],
        }
    }


def test_ownership_follows_a_local_driver_override(monkeypatch) -> None:
    twins = [_parent_twin({"default": {"docker_image": "cyberwaveos/g1-driver:humble"}})]
    twins.append(_camera_twin())

    _results, launched, _written = _fetch(
        monkeypatch,
        twins,
        _assets(),
        driver_overrides={PARENT_UUID: "cyberwaveos/so101-driver:local"},
    )

    assert launched == {
        PARENT_UUID: {
            "image": "cyberwaveos/so101-driver:local",
            "child_camera_twin_uuids": [CAMERA_UUID],
        }
    }


def test_camera_whose_parent_is_not_linked_runs_independently(monkeypatch) -> None:
    twins = [
        _parent_twin(
            {"default": {"docker_image": "cyberwaveos/so101-driver"}},
            fingerprint="another-edge",
        ),
        _camera_twin(),
    ]

    results, launched, written = _fetch(monkeypatch, twins, _assets("the-robot-studio/so101"))

    assert [result["twin_uuid"] for result in results] == [CAMERA_UUID]
    assert launched == {CAMERA_UUID: {"image": CAMERA_IMAGE, "child_camera_twin_uuids": []}}
    assert written == [CAMERA_UUID]


def test_reviving_the_parent_leaves_its_independent_camera_alone(monkeypatch) -> None:
    """The camera's JSON is refreshed, but its image is not pulled, alerted or relaunched."""
    twins = [
        _parent_twin({"default": {"docker_image": "cyberwaveos/g1-driver:humble"}}),
        _camera_twin(),
    ]
    pulled: list[str] = []
    alerted: list[str] = []

    _results, launched, written = _fetch(
        monkeypatch,
        twins,
        _assets(),
        only_container_names={driver_container_name(PARENT_UUID)},
        pulled=pulled,
        alerted_twins=alerted,
    )

    assert list(launched) == [PARENT_UUID]
    assert CAMERA_IMAGE not in pulled
    assert CAMERA_UUID not in alerted
    assert CAMERA_UUID in written


def test_reviving_the_independent_camera_relaunches_only_the_camera(monkeypatch) -> None:
    twins = [
        _parent_twin({"default": {"docker_image": "cyberwaveos/g1-driver:humble"}}),
        _camera_twin(),
    ]

    _results, launched, _written = _fetch(
        monkeypatch,
        twins,
        _assets(),
        only_container_names={driver_container_name(CAMERA_UUID)},
    )

    assert launched == {CAMERA_UUID: {"image": CAMERA_IMAGE, "child_camera_twin_uuids": []}}


def _driverless_camera_twin() -> FakeTwin:
    camera = _camera_twin()
    camera.metadata = {"edge_fingerprint": FINGERPRINT}
    return camera


@pytest.mark.parametrize("revive_parent", [False, True])
def test_driverless_camera_under_a_non_managing_parent_is_reported(
    monkeypatch, revive_parent: bool
) -> None:
    """Nothing would read its JSON, so the full pass raises the usual no-drivers alert."""
    twins = [
        _parent_twin({"default": {"docker_image": "cyberwaveos/g1-driver:humble"}}),
        _driverless_camera_twin(),
    ]
    alerts: list[tuple[str, str]] = []
    monkeypatch.setattr(
        startup,
        "_send_alert_for_twin",
        lambda twin_uuid, name, *a, **kw: alerts.append((twin_uuid, name)),
    )

    _results, launched, written = _fetch(
        monkeypatch,
        twins,
        _assets(),
        only_container_names={driver_container_name(PARENT_UUID)} if revive_parent else None,
    )

    assert list(launched) == [PARENT_UUID]
    assert launched[PARENT_UUID]["child_camera_twin_uuids"] == []
    assert CAMERA_UUID in written
    camera_alerts = [name for twin_uuid, name in alerts if twin_uuid == CAMERA_UUID]
    # A parent revival does not repeat the alert the full pass raised.
    assert camera_alerts == ([] if revive_parent else ["No drivers specified"])
