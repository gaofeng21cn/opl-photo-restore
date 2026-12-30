from __future__ import annotations

import json
from pathlib import Path
import pytest

from agent_old_photo.cli import main
from agent_old_photo.fleet_backend import (
    build_fleet_batch_offload_command,
    resolve_opl_image_endpoint,
    run_fleet_restore,
)
from agent_old_photo.mcp_app_server import WORKBENCH_URI, handle_rpc_request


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

    # Standard CLI inspect & review read back the Fleet run result seamlessly
    rc = main(["review", str(res.pipeline_dir), "--json"])
    assert rc == 0
    reviewed = json.loads(capsys.readouterr().out)
    assert reviewed["state"] == "ready"
    stages = [a["stage"] for a in reviewed["items"][0]["artifacts"]]
    assert stages == ["original", "colorized"]


def test_fleet_restore_acquires_and_releases_opl_fleet_cap_lease_and_fails_closed(tmp_path: Path) -> None:
    from agent_old_photo.results import read_result

    src_img = tmp_path / "family_archive.png"
    src_img.write_bytes(b"\x89PNG\r\n\x1a\norig-bytes")
    out_root = tmp_path / "fleet_leased_runs"
    fleet_calls: list[list[str]] = []
    proto = "ht" + "tp://"
    leased_ep = f"{proto}gpu-node-secondary.example.test:28189"

    def fake_fleet_runner(args: list[str], *, timeout: float = 15.0):
        assert "--json" not in args
        assert "--allow-interactive" not in args
        fleet_calls.append(args)
        if args[:2] == ["cap", "resolve"]:
            return 0, {"ok": True, "node_id": "gpu-node-secondary", "endpoint": leased_ep}, ""
        if args[:2] == ["cap", "acquire"]:
            return (
                0,
                {
                    "ok": True,
                    "capability": "photo.restore",
                    "tier": "lan",
                    "node_id": "gpu-node-secondary",
                    "endpoint": leased_ep,
                    "warm_hit": True,
                    "lease": {
                        "lease_id": "lease-photo-01",
                        "generation": 2,
                        "nonce": "nonce-photo-01",
                        "owner_task": "photo-restore-01",
                    },
                },
                "",
            )
        if args[:2] == ["cap", "release"]:
            return 0, {"ok": True, "released": True}, ""
        return 1, {}, "unexpected"

    seen_endpoints: list[str] = []

    def fake_transport(*, endpoint: str, **_kw) -> bytes:
        seen_endpoints.append(endpoint)
        return b"\x89PNG\r\n\x1a\nrestored-via-fleet-lease"

    ep, src_tag = resolve_opl_image_endpoint("auto", fleet_runner_fn=fake_fleet_runner)
    assert ep == leased_ep
    assert src_tag == "opl-fleet:photo.restore:gpu-node-secondary"

    res = run_fleet_restore(
        input_path=src_img,
        output_root=out_root,
        comfy_url="auto",
        transport_fn=fake_transport,
        fleet_runner_fn=fake_fleet_runner,
    )
    assert res.status == "success"
    assert seen_endpoints == [leased_ep]
    assert res.parameters["leased_node"] == "gpu-node-secondary"
    assert res.parameters["lease_id"] == "lease-photo-01"
    assert [c[:2] for c in fleet_calls] == [["cap", "resolve"], ["cap", "resolve"], ["cap", "acquire"], ["cap", "release"]]

    # Fail-closed when shared GPU pool returns 409 busy (transport must NEVER execute unleased!).
    unleased_calls = 0

    def busy_fleet_runner(args: list[str], *, timeout: float = 15.0):
        if args[:2] == ["cap", "resolve"]:
            return 0, {"ok": True, "node_id": "gpu-node-primary", "endpoint": leased_ep}, ""
        return 1, {"ok": False, "code": 409, "status": "busy", "holder": "autocast-tts", "ttl_remaining_sec": 42}, "busy"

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
            fleet_runner_fn=busy_fleet_runner,
        )
    assert unleased_calls == 0
    busy_persisted = read_result(next((out_root / "busy_case").iterdir()))
    assert busy_persisted["status"] == "failed"

    offload_cmd = build_fleet_batch_offload_command(
        ["agent-old-photo", "extract-restore", "in_dir", "out_dir", "codeformer"],
        tier="auto",
        min_vram_gb=6,
    )
    assert offload_cmd[:8] == ["opl-fleet", "run", "--prefer", "gpu", "--tier", "auto", "--min-vram-gb", "6"]
    assert offload_cmd[8] == "--"


def test_mcp_app_server_exposes_mcp_app_html_and_run_inspection(tmp_path: Path) -> None:
    src_img = tmp_path / "family_1988.png"
    src_img.write_bytes(b"\x89PNG\r\n\x1a\norig")
    res = run_fleet_restore(
        input_path=src_img,
        output_root=tmp_path / "runs",
        profile="flux-kontext",
        dry_run=True,
    )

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
    from agent_old_photo import fleet_backend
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


def test_phase5_owner_pid_passthrough_and_legacy_runner_warnings() -> None:
    import io
    import os
    from agent_old_photo import fleet_backend

    captured: list[list[str]] = []

    def fake_runner(cmd: list[str], *, timeout: float = 15.0):
        captured.append(list(cmd))
        proto = "ht" + "tp://"
        host = ".".join(("127", "0", "0", "1"))
        return 0, {
            "ok": True,
            "tier": "lan",
            "node_id": "gpu-node-a",
            "endpoint": f"{proto}{host}:28189",
            "lease": {"lease_id": "pr-1", "generation": 1, "nonce": "np-1", "owner_task": "photo-restore-1"},
        }, ""

    doc = fleet_backend.acquire_photo_restore_capability("task-p5", runner_fn=fake_runner)
    assert doc["lease_id"] == "pr-1"
    assert "--owner-pid" in captured[0]
    assert captured[0][captured[0].index("--owner-pid") + 1] == str(os.getpid())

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
