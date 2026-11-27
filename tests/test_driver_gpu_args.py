"""NVIDIA runtime selection for ``prefer_gpu`` drivers (``driver_gpu_args``)."""

from __future__ import annotations

import pytest

from cyberwave_edge_core.driver_launcher import container_requests_nvidia_gpu, driver_gpu_args


def _args(available: bool, default: bool, capable: bool, spec: str | None = "all") -> list[str]:
    return driver_gpu_args(
        runtime_available=available,
        default_runtime=default,
        gpu_capable=capable,
        gpu_spec=spec,
    )


def test_runc_default_selects_runtime_for_gpu_capable_container() -> None:
    # Callers pass the implicit "all"; Jetson CSV mode is left to the runtime hook.
    assert _args(True, False, True) == ["--runtime", "nvidia"]


def test_runc_default_keeps_non_gpu_container_on_default_runtime() -> None:
    assert _args(True, False, False) == []


def test_runc_default_preserves_explicit_device() -> None:
    assert _args(True, False, True, "device=0") == ["--runtime", "nvidia", "--gpus", "device=0"]


def test_default_nvidia_retains_gpu_request_whatever_the_image() -> None:
    assert _args(True, True, False) == ["--runtime", "nvidia", "--gpus", "all"]
    assert _args(True, True, False, None) == ["--runtime", "nvidia", "--gpus", "all"]


def test_no_runtime_does_not_request_unavailable_runtime() -> None:
    assert _args(False, False, True) == []
    assert _args(False, True, True) == []


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, False),
        ({"NVIDIA_VISIBLE_DEVICES": ""}, False),
        ({"NVIDIA_VISIBLE_DEVICES": "void"}, False),
        ({"NVIDIA_VISIBLE_DEVICES": "all"}, True),
        ({"NVIDIA_VISIBLE_DEVICES": "0,1"}, True),
        # "none" still asks the hook for driver libraries, without devices.
        ({"NVIDIA_VISIBLE_DEVICES": "none"}, True),
    ],
)
def test_container_requests_nvidia_gpu(env: dict[str, str], expected: bool) -> None:
    assert container_requests_nvidia_gpu(env) is expected


# ---------------------------------------------------------------------------
# _run_docker_image: the container's env decides on a runc-default host
# ---------------------------------------------------------------------------

TWIN_UUID = "aabbccdd-1234-5678-9012-abcdef012345"
IMAGE = "cyberwaveos/example-driver@sha256:" + "a" * 64


class TestLauncherRuntimeSelection:
    @pytest.fixture(autouse=True)
    def _seams(self, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
        import cyberwave_edge_core.docker_helpers as docker_helpers
        import cyberwave_edge_core.startup as startup
        from tests.test_multi_service_driver import _patch_driver_container_launch

        self.startup = startup
        self.captured: list[list[str]] = []
        self.image_env: dict[str, str] = {}
        self.default_runtime = False
        _patch_driver_container_launch(monkeypatch, self.captured)
        monkeypatch.setattr(startup, "CONFIG_DIR", tmp_path)
        monkeypatch.setattr(docker_helpers, "docker_image_env", lambda _image: dict(self.image_env))
        monkeypatch.setattr(docker_helpers, "docker_has_nvidia_runtime", lambda: True)
        monkeypatch.setattr(
            docker_helpers, "docker_has_nvidia_default_runtime", lambda: self.default_runtime
        )

    def _create_args(self, **kwargs) -> list[str]:
        assert self.startup._run_docker_image(
            IMAGE,
            [],
            twin_uuid=TWIN_UUID,
            token="test-token",
            skip_pull=True,
            service_name="driver",
            prefer_gpu=True,
            gpu_spec="all",
            **kwargs,
        )
        return next(c for c in self.captured if c[:2] == ["docker", "create"])

    def test_cpu_image_stays_on_runc(self) -> None:
        create = self._create_args()
        assert "--runtime" not in create and "--gpus" not in create

    def test_cuda_image_env_selects_runtime_without_gpus_all(self) -> None:
        self.image_env["NVIDIA_VISIBLE_DEVICES"] = "all"
        create = self._create_args()
        assert create[create.index("--runtime") + 1] == "nvidia"
        assert "--gpus" not in create

    def test_service_env_opts_in(self) -> None:
        create = self._create_args(service_env={"NVIDIA_VISIBLE_DEVICES": "all"})
        assert create[create.index("--runtime") + 1] == "nvidia"

    def test_service_env_void_opts_out_of_image_default(self) -> None:
        self.image_env["NVIDIA_VISIBLE_DEVICES"] = "all"
        create = self._create_args(service_env={"NVIDIA_VISIBLE_DEVICES": "void"})
        assert "--runtime" not in create

    def test_nvidia_default_runtime_requests_gpu_for_any_image(self) -> None:
        self.default_runtime = True
        create = self._create_args()
        assert create[create.index("--gpus") + 1] == "all"

    @pytest.mark.parametrize("nested", [False, True])
    def test_required_compose_runtime_reaches_docker_create(self, monkeypatch, nested) -> None:
        from cyberwave_edge_core import docker_helpers
        from cyberwave_edge_core.driver_selection import _specs_from_compose

        monkeypatch.setattr(docker_helpers, "docker_has_nvidia_runtime", lambda: False)
        service = {"image": IMAGE, "x-cyberwave": {"prefer_gpu": True}}
        (service["x-cyberwave"] if nested else service)["runtime"] = "nvidia"
        specs, _, _ = _specs_from_compose({"services": {"camera-bridge": service}}, {})
        spec = specs[0]
        assert self.startup._run_docker_image(
            IMAGE,
            spec.params,
            twin_uuid=TWIN_UUID,
            token="test-token",
            skip_pull=True,
            service_name=spec.name,
            prefer_gpu=spec.prefer_gpu,
        )
        create = next(c for c in self.captured if c[:2] == ["docker", "create"])
        assert create.count("--runtime") == 1
        assert create[create.index("--runtime") + 1] == "nvidia"
        assert "--gpus" not in create


def test_unknown_compose_runtime_is_rejected() -> None:
    from cyberwave_edge_core.driver_selection import _specs_from_compose

    service = {"image": IMAGE, "runtime": "typo"}
    with pytest.raises(ValueError, match="camera-bridge.*unsupported Compose runtime"):
        _specs_from_compose({"services": {"camera-bridge": service}}, {})
