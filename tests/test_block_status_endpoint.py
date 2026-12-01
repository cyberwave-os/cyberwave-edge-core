"""Block status reassertions share identity discovery without caching failures."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from cyberwave_edge_core import blocks, driver_updates, edge_status, startup


class RejectedError(Exception):
    def __init__(self, status):
        self.status = status
        super().__init__(f"HTTP {status}")


@pytest.fixture
def endpoint(monkeypatch):
    context = {
        "token": "test-token",
        "fingerprint": "test-fingerprint",
        "base_url": "https://test.invalid",
        "edge_uuid": "test-edge",
    }
    api = MagicMock()
    api.param_serialize.side_effect = lambda **kwargs: (kwargs,)
    edges = SimpleNamespace(
        list=MagicMock(
            side_effect=lambda: [
                SimpleNamespace(fingerprint=context["fingerprint"], uuid=context["edge_uuid"])
            ]
        ),
        create=MagicMock(return_value=None),
    )
    client = SimpleNamespace(edges=edges, api=SimpleNamespace(api_client=api))
    monkeypatch.setattr(edge_status, "_EDGE_UUID_CACHE", None)
    monkeypatch.setattr(startup, "load_token", lambda: context["token"])
    monkeypatch.setattr(startup, "get_or_create_fingerprint", lambda: context["fingerprint"])
    monkeypatch.setattr(
        startup,
        "get_runtime_env_var",
        lambda key, default=None: context["base_url"] if key == "CYBERWAVE_BASE_URL" else default,
    )
    monkeypatch.setattr(startup, "_build_cyberwave_client", lambda token: client)
    return context, edges, api


def test_discovery_reassertions_keep_status_delivery_but_share_one_edge_list(endpoint):
    _, edges, api = endpoint
    reporter = blocks.StatusReporter()
    for status in (blocks.PULLING, blocks.STARTING, blocks.RUNNING):
        reporter.report("block-a", status)
    reporter.report("block-a", blocks.RUNNING)
    reporter.report("block-b", blocks.RUNNING)
    # This is the deliberate backend-pending reset in each desired-list reconcile.
    for _ in range(3):
        reporter.forget(reporter.known())
        reporter.report("block-a", blocks.RUNNING)
        reporter.report("block-b", blocks.RUNNING)
    assert api.call_api.call_count == 10
    edges.list.assert_called_once_with()
    requests = [call.args[0] for call in api.call_api.call_args_list]
    assert {request["path_params"]["uuid"] for request in requests} == {"test-edge"}
    assert {request["path_params"]["block_uuid"] for request in requests} == {
        "block-a",
        "block-b",
    }
    assert [request["body"]["status"] for request in requests[:3]] == [
        blocks.PULLING,
        blocks.STARTING,
        blocks.RUNNING,
    ]


@pytest.mark.parametrize("key", ["token", "fingerprint", "base_url"])
def test_identity_changes_resolve_again(endpoint, key):
    context, edges, api = endpoint
    assert blocks._post_status("block-a", {"status": blocks.RUNNING}) == blocks.SENT
    context[key] = f"changed-{key}"
    context["edge_uuid"] = "changed-edge"
    assert blocks._post_status("block-b", {"status": blocks.RUNNING}) == blocks.SENT
    assert edges.list.call_count == 2
    assert api.call_api.call_args.args[0]["path_params"]["uuid"] == "changed-edge"


def test_missing_credentials_and_lookup_failures_remain_retryable(endpoint, caplog):
    context, edges, api = endpoint
    context["token"] = None
    assert blocks._post_status("block-a", {}) == blocks.UNDELIVERED
    edges.list.assert_not_called()
    context["token"] = "restored-token"
    edges.list.side_effect = RuntimeError("lookup unavailable")
    assert blocks._post_status("block-a", {}) == blocks.UNDELIVERED
    assert edge_status._EDGE_UUID_CACHE is None
    assert "lookup unavailable" in caplog.text
    edges.list.side_effect = None
    edges.list.return_value = [SimpleNamespace(fingerprint=context["fingerprint"], uuid="edge")]
    assert blocks._post_status("block-a", {}) == blocks.SENT
    assert edges.list.call_count == 2
    api.call_api.assert_called_once()


def test_failed_delivery_retries_without_repeating_successful_lookup(endpoint, caplog):
    _, edges, api = endpoint
    api.call_api.side_effect = [RuntimeError("delivery unavailable"), MagicMock()]
    reporter = blocks.StatusReporter()
    reporter.report("block-a", blocks.RUNNING)
    reporter.report("block-a", blocks.RUNNING)
    reporter.report("block-a", blocks.RUNNING)
    assert api.call_api.call_count == 2
    edges.list.assert_called_once_with()
    assert "delivery unavailable" in caplog.text


@pytest.mark.parametrize("status", [401, 403, 404])
def test_rejected_identity_is_resolved_again(endpoint, status):
    context, edges, api = endpoint
    api.call_api.side_effect = [RejectedError(status), MagicMock()]
    expected = blocks.GONE if status == 404 else blocks.UNDELIVERED
    assert blocks._post_status("removed-block", {}) == expected
    context["edge_uuid"] = "new-edge"
    assert blocks._post_status("another-block", {}) == blocks.SENT
    assert edges.list.call_count == 2
    assert api.call_api.call_args.args[0]["path_params"]["uuid"] == "new-edge"


def test_concurrent_blocks_share_one_inflight_identity_lookup(endpoint):
    context, edges, api = endpoint
    entered, release = Event(), Event()

    def list_edges():
        entered.set()
        assert release.wait(5)
        return [SimpleNamespace(fingerprint=context["fingerprint"], uuid="edge")]

    edges.list.side_effect = list_edges
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(blocks._post_status, "block-a", {})
        try:
            assert entered.wait(5)
            second = pool.submit(blocks._post_status, "block-b", {})
        finally:
            release.set()
        assert first.result(5) == second.result(5) == blocks.SENT
    edges.list.assert_called_once_with()
    assert api.call_api.call_count == 2


def test_late_rejection_cannot_evict_identity_for_rotated_credentials(endpoint):
    context, edges, api = endpoint
    entered, release = Event(), Event()

    def send(request):
        if request["path_params"]["block_uuid"] == "old-request":
            entered.set()
            assert release.wait(5)
            raise RejectedError(401)
        return MagicMock()

    api.call_api.side_effect = send
    with ThreadPoolExecutor(max_workers=1) as pool:
        old = pool.submit(blocks._post_status, "old-request", {})
        try:
            assert entered.wait(5)
            context["token"] = "rotated-token"
            context["edge_uuid"] = "new-edge"
            assert blocks._post_status("new-request", {}) == blocks.SENT
        finally:
            release.set()
        assert old.result(5) == blocks.UNDELIVERED
    assert blocks._post_status("next-request", {}) == blocks.SENT
    assert edges.list.call_count == 2
    assert api.call_api.call_args.args[0]["path_params"]["uuid"] == "new-edge"


def test_block_and_deployment_reports_share_identity_and_refresh_after_rotation(endpoint):
    context, edges, api = endpoint
    deployment = driver_updates.StatusReporter("request-a")
    assert deployment.send("staged")
    assert blocks._post_status("block-a", {}) == blocks.SENT
    assert edges.list.call_count == 1
    context.update(token="new-token", edge_uuid="new-edge")
    assert deployment.send("running")
    assert edges.list.call_count == 2
    assert api.call_api.call_args.args[0]["path_params"]["uuid"] == "new-edge"
