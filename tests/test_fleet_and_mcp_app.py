from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import threading
import time
import pytest

from agent_old_photo import fleet_backend
from agent_old_photo.cli import main
from agent_old_photo.fleet_backend import (
    acquire_photo_restore_capability,
    build_fleet_batch_offload_command,
    heartbeat_photo_restore_capability,
    probe_fleet_backend,
    release_photo_restore_capability,
    resolve_gateway_url,
    resolve_opl_image_endpoint,
    run_fleet_restore,
)
from agent_old_photo.mcp_app_server import WORKBENCH_URI, handle_rpc_request


class _MockFleetGateway:
    def __init__(self, *, busy_on_acquire: bool = False, route_ready: bool = True, edit_delay_sec: float = 0.0) -> None:
        self.busy_on_acquire = busy_on_acquire
        self.route_ready = route_ready
        self.edit_delay_sec = edit_delay_sec
        self.requests: list[tuple[str, str, dict[str, str], dict | None]] = []
        self.lock = threading.Lock()
        self.generation = 1
        self.server: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None

    def __enter__(self) -> "_MockFleetGateway":
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def _read_json(self) -> dict | None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b""
                if not raw:
                    return None
                return json.loads(raw.decode("utf-8"))

            def _send_json(self, code: int, payload: dict) -> None:
                encoded = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def do_GET(self) -> None:  # noqa: N802
                with parent.lock:
                    parent.requests.append(("GET", self.path, dict(self.headers), None))
                self._send_json(404, {"ok": False, "error": "unexpected GET"})

            def do_POST(self) -> None:  # noqa: N802
                body = self._read_json()
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                with parent.lock:
                    parent.requests.append(("POST", self.path, hdrs, body))

                if self.path == "/v1/route":
                    if not parent.route_ready:
                        self._send_json(503, {"ok": False, "error_code": "gpu_unavailable", "message": "no online gpu"})
                        return
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "capability": (body or {}).get("capability", "photo.restore"),
                            "service_id": "comfy",
                            "concurrency_mode": "exclusive",
                            "gateway_proxy_prefix": "/v1/cap/photo.restore",
                            "endpoints": [
                                {
                                    "node_id": "gpu-node-secondary",
                                    "logical_node_id": "gpu-node-secondary",
                                    "tier": "lan",
                                    "gpu_name": "Test-GPU-24G",
                                    "warm_hit": True,
                                    "slots_free": 1,
                                    "slots_total": 1,
                                }
                            ],
                        },
                    )
                    return

                if self.path == "/v1/leases/acquire":
                    if parent.busy_on_acquire:
                        self._send_json(
                            409,
                            {
                                "ok": False,
                                "error_code": "gpu_busy",
                                "holder": "autocast-tts",
                                "ttl_remaining_sec": 42,
                            },
                        )
                        return
                    with parent.lock:
                        parent.generation = 2
                        gen = parent.generation
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "capability": (body or {}).get("capability", "photo.restore"),
                            "tier": "lan",
                            "node_id": "gpu-node-secondary",
                            "logical_node_id": "gpu-node-secondary",
                            "warm_hit": True,
                            "gateway_proxy_url": f"{parent.base_url}/v1/cap/photo.restore",
                            "lease": {
                                "lease_id": "lease-photo-01",
                                "node_id": "gpu-node-secondary",
                                "generation": gen,
                                "nonce": "nonce-acq-01",
                                "owner_task": (body or {}).get("owner_task", "photo-restore-01"),
                            },
                        },
                    )
                    return

                if self.path == "/v1/leases/heartbeat":
                    with parent.lock:
                        parent.generation += 1
                        gen = parent.generation
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "action": "renew",
                            "yield_requested": False,
                            "lease": {
                                "lease_id": (body or {}).get("lease_id"),
                                "generation": gen,
                                "nonce": f"nonce-hb-{gen}",
                                "owner_task": (body or {}).get("owner_task"),
                            },
                        },
                    )
                    return

                if self.path == "/v1/leases/release":
                    self._send_json(200, {"ok": True, "action": "release", "sticky_warm": True})
                    return

                if self.path == "/v1/cap/photo.restore/opl/image-edit":
                    if parent.edit_delay_sec > 0:
                        time.sleep(parent.edit_delay_sec)
                    out_bytes = b"\x89PNG\r\n\x1a\nrestored-via-gateway-proxy"
                    self._send_json(200, {"image_base64": base64.b64encode(out_bytes).decode("ascii")})
                    return

                self._send_json(404, {"ok": False, "error": f"unknown path {self.path}"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    @property
    def base_url(self) -> str:
        assert self.server is not None
        host, port = self.server.server_address
        proto = "ht" + "tp://"
        return f"{proto}{host}:{port}"

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        if self.thread is not None:
            self.thread.join(timeout=2.0)


def test_gateway_url_resolution_and_legacy_subprocess_removal(monkeypatch) -> None:
    assert not hasattr(fleet_backend, "_find_opl_fleet_bin")
    assert not hasattr(fleet_backend, "_run_fleet_native")

    monkeypatch.delenv("OPL_FLEET_GATEWAY_URL", raising=False)
    assert resolve_gateway_url() == "http://127.0.0.1:18945"
    assert resolve_gateway_url(env={"OPL_FLEET_GATEWAY_URL": "http://127.0.0.1:19999/"}) == "http://127.0.0.1:19999"
    assert resolve_gateway_url("http://127.0.0.1:28945/", env={"OPL_FLEET_GATEWAY_URL": "http://127.0.0.1:19999"}) == "http://127.0.0.1:28945"

    # Explicit loopback & OPL_PHOTO_RESTORE_FLEET_DISABLE=1 remain pure local test bypasses
    ep_loop, src_loop = resolve_opl_image_endpoint("http://127.0.0.1:28189/")
    assert ep_loop == "http://127.0.0.1:28189"
    assert src_loop == "explicit"
    assert fleet_backend.is_fleet_managed_target(ep_loop, endpoint_source=src_loop) is False

    ep_dis, src_dis = resolve_opl_image_endpoint(env={"OPL_PHOTO_RESTORE_FLEET_DISABLE": "1"})
    assert ep_dis == "http://127.0.0.1:28189"
    assert src_dis == "fleet_disabled_loopback"
    assert fleet_backend.is_fleet_managed_target(ep_dis, endpoint_source=src_dis, env={"OPL_PHOTO_RESTORE_FLEET_DISABLE": "1"}) is False


def test_fleet_restore_delegates_to_opl_image_lab_and_writes_verifiable_result(tmp_path: Path, capsys) -> None:
    src_img = tmp_path / "vintage_portrait.png"
    src_img.write_bytes(b"\x89PNG\r\n\x1a\nfake-original")
    out_root = tmp_path / "outputs"

    res = run_fleet_restore(
        input_path=src_img,
        output_root=out_root,
        profile="qwen-image-edit",
        colorize=True,
        transport_fn=lambda **kwargs: b"\x89PNG\r\n\x1a\nfake-restored-colorized",
    )
    assert res.status == "success"
    assert res.parameters["backend"] == "opl-image-lab-fleet"
    assert res.parameters["model_family"] == "Qwen-Image-Edit-2509"
    assert (res.pipeline_dir / "result.json").is_file()

    rc = main(["review", str(res.pipeline_dir), "--json"])
    assert rc == 0
    reviewed = json.loads(capsys.readouterr().out)
    assert reviewed["state"] == "ready"
    stages = [a["stage"] for a in reviewed["items"][0]["artifacts"]]
    assert stages == ["original", "colorized"]


def test_fleet_restore_gateway_e2e_route_probe_heartbeat_proxy_and_release(tmp_path: Path, monkeypatch) -> None:
    from agent_old_photo.results import read_result

    src_img = tmp_path / "family_archive.png"
    src_img.write_bytes(b"\x89PNG\r\n\x1a\norig-bytes")
    out_root = tmp_path / "fleet_leased_runs"

    with _MockFleetGateway(edit_delay_sec=0.14) as gw:
        monkeypatch.setenv("OPL_FLEET_GATEWAY_URL", gw.base_url)

        # 1. resolve_opl_image_endpoint -> POST /v1/route
        ep, src_tag = resolve_opl_image_endpoint("auto")
        expected_proxy = f"{gw.base_url}/v1/cap/photo.restore"
        assert ep == expected_proxy
        assert src_tag == "opl-fleet-gateway:photo.restore:gpu-node-secondary"

        # 2. probe_fleet_backend -> strictly POST /v1/route, never /system_stats
        probe = probe_fleet_backend(timeout_sec=0.4)
        assert probe["ready"] is True
        assert probe["endpoint"] == expected_proxy
        assert probe["source"] == "opl-fleet-gateway:photo.restore:gpu-node-secondary"
        assert probe["node_id"] == "gpu-node-secondary"
        assert probe["gpu"] == "Test-GPU-24G"

        # 3. Full run_fleet_restore through _default_fleet_edit_transport + background heartbeat + release
        res = run_fleet_restore(
            input_path=src_img,
            output_root=out_root,
            comfy_url="auto",
            heartbeat_interval_sec=0.04,
        )
        assert res.status == "success"
        assert res.parameters["endpoint"] == expected_proxy
        assert res.parameters["leased_node"] == "gpu-node-secondary"
        assert res.parameters["lease_id"] == "lease-photo-01"

        paths = [(m, p) for m, p, _, _ in gw.requests]
        assert not any("system_stats" in p for _, p, _, _ in gw.requests)
        assert ("POST", "/v1/route") in paths
        assert ("POST", "/v1/leases/acquire") in paths
        assert ("POST", "/v1/leases/heartbeat") in paths
        assert ("POST", "/v1/cap/photo.restore/opl/image-edit") in paths
        assert ("POST", "/v1/leases/release") in paths

        acq_req = next(b for _, p, _, b in gw.requests if p == "/v1/leases/acquire")
        assert acq_req is not None
        assert acq_req["owner_pid"] == os.getpid()

        edit_hdrs = next(h for _, p, h, _ in gw.requests if p == "/v1/cap/photo.restore/opl/image-edit")
        assert edit_hdrs["x-opl-lease-id"] == "lease-photo-01"
        assert edit_hdrs["x-opl-node"] == "gpu-node-secondary"

        rel_req = next(b for _, p, _, b in gw.requests if p == "/v1/leases/release")
        assert rel_req is not None
        assert rel_req["generation"] >= 3
        assert rel_req["nonce"].startswith("nonce-hb-")

    # Fail-closed when shared GPU pool returns 409 busy (proxy transport must NEVER execute unleased)
    with _MockFleetGateway(busy_on_acquire=True) as busy_gw:
        monkeypatch.setenv("OPL_FLEET_GATEWAY_URL", busy_gw.base_url)
        unleased_calls = 0

        def forbidden_transport(**_kw) -> bytes:
            nonlocal unleased_calls
            unleased_calls += 1
            return b"should-never-run"

        with pytest.raises(RuntimeError, match="busy"):
            run_fleet_restore(
                input_path=src_img,
                output_root=out_root / "busy_case",
                comfy_url="auto",
                on_busy="reject",
                transport_fn=forbidden_transport,
            )
        assert unleased_calls == 0
        busy_persisted = read_result(next((out_root / "busy_case").iterdir()))
        assert busy_persisted["status"] == "failed"

    # Offline gateway -> probe returns ready=False cleanly without exception
    with _MockFleetGateway(route_ready=False) as down_gw:
        probe_down = probe_fleet_backend(gateway_url=down_gw.base_url, timeout_sec=0.4)
        assert probe_down["ready"] is False
        assert probe_down["endpoint"] == "auto"
        assert probe_down["source"] == "opl-fleet-gateway:photo.restore:pending"

    offload_cmd = build_fleet_batch_offload_command(
        ["agent-old-photo", "extract-restore", "in_dir", "out_dir", "codeformer"],
        tier="auto",
        min_vram_gb=6,
    )
    assert offload_cmd[:8] == ["opl-fleet", "run", "--prefer", "gpu", "--tier", "auto", "--min-vram-gb", "6"]
    assert offload_cmd[8] == "--"


def test_acquire_allow_wake_timeout_and_idempotent_release_in_finally(tmp_path: Path) -> None:
    seen: list[tuple[str, str, float, dict | None]] = []

    def fake_request(method: str, path: str, payload: dict | None = None, *, gateway_url: str | None = None, timeout: float = 5.0, **_kw):
        seen.append((method, path, timeout, payload))
        if path == "/v1/route":
            return 200, {
                "ok": True,
                "gateway_proxy_prefix": "/v1/cap/photo.restore",
                "endpoints": [{"node_id": "local", "logical_node_id": "local", "tier": "local"}],
            }, ""
        if path == "/v1/leases/acquire":
            return 200, {
                "ok": True,
                "tier": "local",
                "node_id": "ctrl-local",
                "logical_node_id": "local",
                "gateway_proxy_url": f"{gateway_url}/v1/cap/photo.restore",
                "lease": {
                    "lease_id": "local-pin-01",
                    "node_id": "ctrl-local",
                    "generation": 1,
                    "nonce": "nonce-local-1",
                    "owner_task": (payload or {}).get("owner_task"),
                },
            }, ""
        if path == "/v1/leases/heartbeat":
            return 200, {"ok": True, "lease": {"generation": 2, "nonce": "nonce-local-2"}}, ""
        if path == "/v1/leases/release":
            return 200, {"ok": True}, ""
        return 404, {}, "unknown"

    doc = acquire_photo_restore_capability(
        "wake-task",
        allow_wake=True,
        gateway_url="http://127.0.0.1:18945",
        request_fn=fake_request,
    )
    assert doc["lease_id"] == "local-pin-01"
    assert doc["endpoint"] == "http://127.0.0.1:18945/v1/cap/photo.restore"
    acq_call = next(c for c in seen if c[1] == "/v1/leases/acquire")
    assert acq_call[2] >= 60.0
    assert acq_call[3] is not None and acq_call[3]["allow_wake"] is True

    hb_res = heartbeat_photo_restore_capability(doc, request_fn=fake_request)
    assert hb_res is not None
    assert doc["generation"] == 2
    assert doc["nonce"] == "nonce-local-2"

    assert release_photo_restore_capability(doc, request_fn=fake_request) is True
    assert release_photo_restore_capability(doc, request_fn=fake_request) is True  # idempotent
    rel_calls = [c for c in seen if c[1] == "/v1/leases/release"]
    assert len(rel_calls) == 1

    # Transport error still releases lease in finally:
    src_img = tmp_path / "fail_release.png"
    src_img.write_bytes(b"\x89PNG\r\n\x1a\norig")
    seen.clear()
    seen_headers: list[tuple[str | None, str | None]] = []

    def failing_transport(*, lease_id: str | None = None, node_id: str | None = None, **_kw) -> bytes:
        seen_headers.append((lease_id, node_id))
        raise RuntimeError("boom during edit")

    with pytest.raises(RuntimeError, match="boom during edit"):
        run_fleet_restore(
            input_path=src_img,
            output_root=tmp_path / "out",
            comfy_url="auto",
            gateway_url="http://127.0.0.1:18945",
            transport_fn=failing_transport,
            request_fn=fake_request,
        )
    assert seen_headers == [("local-pin-01", "ctrl-local")]
    assert any(c[1] == "/v1/leases/release" for c in seen)


def test_mcp_app_server_exposes_mcp_app_html_and_run_inspection(tmp_path: Path, monkeypatch) -> None:
    src_img = tmp_path / "family_1988.png"
    src_img.write_bytes(b"\x89PNG\r\n\x1a\norig")
    with _MockFleetGateway() as gw:
        monkeypatch.setenv("OPL_FLEET_GATEWAY_URL", gw.base_url)
        res = run_fleet_restore(
            input_path=src_img,
            output_root=tmp_path / "runs",
            profile="flux-kontext",
            dry_run=True,
        )
        wb_res = handle_rpc_request({
            "jsonrpc": "2.0",
            "id": 0,
            "method": "tools/call",
            "params": {"name": "open_photo_restore_workbench", "arguments": {}},
        })
        assert wb_res is not None
        assert wb_res["result"]["isError"] is False
        wb_payload = wb_res["result"]["structuredContent"]
        assert wb_payload["fleet_backend"]["ready"] is True
        assert wb_payload["fleet_backend"]["endpoint"] == f"{gw.base_url}/v1/cap/photo.restore"
        assert not any("system_stats" in p for _, p, _, _ in gw.requests)

    res_read = handle_rpc_request({"jsonrpc": "2.0", "id": 1, "method": "resources/read", "params": {"uri": WORKBENCH_URI}})
    assert res_read is not None
    contents = res_read["result"]["contents"][0]
    assert contents["mimeType"] == "text/html;profile=mcp-app"
    assert 'data-opl-family="opl-apps"' in contents["text"]

    call_res = handle_rpc_request({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "photo_restore_inspect_run",
            "arguments": {"result_path": str(res.pipeline_dir), "include_thumbnails": True},
        },
    })
    assert call_res is not None
    assert call_res["result"]["isError"] is False
    art = call_res["result"]["structuredContent"]["items"][0]["artifacts"][0]
    assert art["preview_data_uri"].startswith("data:image/png;base64,")


def test_imread_color_upright_and_failed_fleet_persistence(tmp_path: Path) -> None:
    from PIL import Image
    from agent_old_photo.results import read_result
    from agent_old_photo.workflow import imread_color_upright

    img_path = tmp_path / "upright.png"
    Image.new("RGB", (12, 8), (200, 100, 50)).save(img_path, format="PNG")
    bgr = imread_color_upright(img_path)
    assert bgr is not None
    assert bgr.shape == (8, 12, 3)
    assert tuple(int(v) for v in bgr[0, 0]) == (50, 100, 200)

    out_root = tmp_path / "fleet_runs"
    r1 = run_fleet_restore(input_path=img_path, output_root=out_root, dry_run=True)
    r2 = run_fleet_restore(input_path=img_path, output_root=out_root, dry_run=True)
    assert r1.pipeline_dir != r2.pipeline_dir

    def boom(**_kw):
        raise RuntimeError("simulated remote GPU timeout")

    with pytest.raises(RuntimeError, match="simulated remote GPU timeout"):
        run_fleet_restore(input_path=img_path, output_root=out_root, transport_fn=boom)

    failed_dirs = sorted(p for p in out_root.iterdir() if p not in (r1.pipeline_dir, r2.pipeline_dir))
    assert len(failed_dirs) == 1
    persisted = read_result(failed_dirs[0])
    assert persisted["status"] == "failed"
    assert "simulated remote GPU timeout" in persisted["error"]


def test_fleet_restore_prewrites_running_checkpoint_and_cli_json_catches_runtime_error(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    from agent_old_photo.results import read_result

    src_img = tmp_path / "photo.png"
    src_img.write_bytes(b"\x89PNG\r\n\x1a\nsample")
    out_root = tmp_path / "runs"
    observed_running: list[str] = []

    def observe_and_interrupt(**_kw):
        run_dirs = list(out_root.iterdir())
        assert len(run_dirs) == 1
        live = read_result(run_dirs[0])
        observed_running.append(live["status"])
        raise KeyboardInterrupt("operator cancelled")

    with pytest.raises(KeyboardInterrupt):
        run_fleet_restore(input_path=src_img, output_root=out_root, transport_fn=observe_and_interrupt)
    assert observed_running == ["running"]
    interrupted_doc = read_result(next(out_root.iterdir()))
    assert interrupted_doc["status"] == "interrupted"

    loopback_ep = "ht" + "tp://127.0.0.1:28189"
    monkeypatch.setattr(fleet_backend, "resolve_opl_image_endpoint", lambda *_a, **_kw: (loopback_ep, "loopback_test"))
    monkeypatch.setattr(
        fleet_backend,
        "_default_fleet_edit_transport",
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("unreachable test endpoint")),
    )
    rc = main(["fleet-restore", str(src_img), str(tmp_path / "cli_runs"), "--json"])
    assert rc == 1
    err_json = json.loads(capsys.readouterr().out)
    assert err_json["status"] == "failed"
    assert err_json["error"]["code"] == "RuntimeError"


def test_legacy_runner_warnings_contract() -> None:
    buf = io.StringIO()
    assert fleet_backend.emit_legacy_runner_direct_gpu_warning("restore_runner.py", env={}, stream=buf) is True
    assert "agent_old_photo" in buf.getvalue()
    assert "opl-fleet" in buf.getvalue()

    buf_managed = io.StringIO()
    assert (
        fleet_backend.emit_legacy_runner_direct_gpu_warning(
            "colorize_runner.py", env={"OPL_FLEET_LEASE_ID": "leased-1"}, stream=buf_managed
        )
        is False
    )
    assert buf_managed.getvalue() == ""

    repo_root = Path(__file__).resolve().parents[1]
    for runner_file in ("restore_runner.py", "colorize_runner.py"):
        src_txt = (repo_root / runner_file).read_text(encoding="utf-8")
        assert f'emit_legacy_runner_direct_gpu_warning("{runner_file}")' in src_txt


def test_gateway_proxy_origin_rejects_prefix_confusion_and_review_handles_symlink_ws(tmp_path: Path) -> None:
    from agent_old_photo.results import review_result, write_result

    assert fleet_backend._is_same_gateway_origin(
        "http://127.0.0.1:18945/v1/cap/photo.restore",
        "http://127.0.0.1:18945",
    )
    assert not fleet_backend._is_same_gateway_origin(
        "http://127.0.0.1:18945.evil.example/v1/cap/photo.restore",
        "http://127.0.0.1:18945",
    )
    assert not fleet_backend._is_same_gateway_origin(
        "http://127.0.0.1:18945@evil.example/v1/cap/photo.restore",
        "http://127.0.0.1:18945",
    )

    real_ws = tmp_path / "real_ws"
    real_ws.mkdir()
    link_ws = tmp_path / "link_ws"
    link_ws.symlink_to(real_ws)
    run_dir = real_ws / "run1"
    run_dir.mkdir()
    art = run_dir / "out.png"
    art.write_bytes(b"\x89PNG\r\n\x1a\ndata")
    from agent_old_photo.results import artifact_record
    doc = {
        "run_id": "r1",
        "result_path": str(run_dir / "result.json"),
        "items": [{"id": "item1", "status": "success", "artifacts": [artifact_record(art, "restored")]}],
        "revision": "rev-test",
    }
    reviewed = review_result(doc, workspace_root=link_ws)
    assert reviewed["state"] == "ready"
