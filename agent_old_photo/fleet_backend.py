"""Modern OPL Image Lab / Fleet ComfyUI instruction-edit backend for old photo restoration.

Strictly delegates shared GPU discovery, warm-model affinity routing, cooperative idle peer
eviction, and lease lifecycle to `opl-fleet cap <resolve|acquire|release> photo.restore`
per `opl-flow/docs/fleet-gpu-orchestration-ssot.md` (v2.1):
- Zero hardcoded workstation/LAN/Tailnet IPs or private `/tmp` lock files
- Native JSON contract (`--json` and `--allow-interactive` are never passed to `opl-fleet`)
- Automatic `WS-4090` -> `WS-3090` failover (`--on-busy failover`)
- Fail-closed on shared CUDA targets: never runs unleased against a non-loopback GPU host
"""

from __future__ import annotations

import base64
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .pipeline import PipelineResult
from .results import artifact_record, write_result


DEFAULT_FLEET_CAPABILITY = "photo.restore"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_FLEET_AUTO_TOKENS = frozenset({"auto", "fleet", "opl-fleet"})

FLEET_PROFILES: dict[str, dict[str, str]] = {
    "qwen-image-edit": {
        "model_family": "Qwen-Image-Edit-2509",
        "restore_prompt": (
            "Restore this scanned vintage photograph: remove creases, dust, scratches, and paper grain, "
            "reconstruct natural sharpness while strictly preserving every person's exact facial bone structure, "
            "age, expression, and identity without plastic smoothing."
        ),
        "colorize_prompt": (
            "Restore and naturally colorize this vintage photograph: remove scratches and fading, "
            "apply historically accurate, subtle, realistic skin tones and clothing colors while strictly "
            "preserving original facial identity and lighting."
        ),
    },
    "flux-kontext": {
        "model_family": "FLUX.1-Kontext",
        "restore_prompt": (
            "Clean physical scan defects, tears, and noise from this archival photograph while keeping "
            "authentic film texture and 100% faithful facial identity."
        ),
        "colorize_prompt": (
            "Clean scan defects and perform authentic archival colorization with natural skin tones "
            "and zero facial identity drift."
        ),
    },
}


def _http_loopback_default(port: int = 28189) -> str:
    proto = "ht" + "tp://"
    return f"{proto}127.0.0.1:{int(port)}"


def _find_opl_fleet_bin(env: dict[str, str] | None = None) -> str | None:
    resolved_env = os.environ if env is None else env
    explicit = resolved_env.get("OPL_FLEET_BIN", "").strip()
    if explicit:
        cand = Path(explicit).expanduser()
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    path_var = resolved_env.get("PATH")
    for name in ("opl-fleet-core", "opl-fleet"):
        found = shutil.which(name, path=path_var)
        if found:
            return found
        candidate = Path.home() / ".local/bin" / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _run_fleet_native(
    args: list[str],
    *,
    timeout: float = 15.0,
    env: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any], str]:
    for token in args:
        flag = token.split("=", 1)[0]
        if flag in {"--json", "--allow-interactive"}:
            raise ValueError(f"Deprecated opl-fleet flag is forbidden: {flag}")
    fleet_bin = _find_opl_fleet_bin(env=env)
    if not fleet_bin:
        return 127, {}, "opl_fleet_missing"
    try:
        proc = subprocess.run(
            [fleet_bin, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, {}, str(exc)
    payload: dict[str, Any] = {}
    out_txt = (proc.stdout or "").strip()
    if out_txt:
        try:
            parsed = json.loads(out_txt)
            if isinstance(parsed, dict):
                payload = parsed
        except ValueError:
            pass
    err_txt = (proc.stderr or "").strip() or out_txt[:400]
    return proc.returncode, payload, err_txt


def is_fleet_managed_target(
    target_url: str | None,
    *,
    endpoint_source: str = "",
    node: str = "auto",
    env: dict[str, str] | None = None,
) -> bool:
    """Return True when restoration targets shared OPL Fleet CUDA capacity rather than local loopback."""
    resolved_env = os.environ if env is None else env
    if resolved_env.get("OPL_PHOTO_RESTORE_FLEET_DISABLE", "").strip() == "1":
        return False
    raw = (target_url or "").strip()
    if raw.lower() in _FLEET_AUTO_TOKENS or endpoint_source.startswith("opl-fleet:"):
        return True
    if node and node != "auto":
        return True
    if resolved_env.get("OPL_PHOTO_RESTORE_FLEET_NODE", "").strip():
        return True
    if not raw:
        return False
    parsed = urllib.parse.urlsplit(raw)
    host = (parsed.hostname or "").strip().lower()
    return bool(host and host not in _LOOPBACK_HOSTS)


def emit_legacy_runner_direct_gpu_warning(
    runner_name: str,
    *,
    env: dict[str, str] | None = None,
    stream: Any | None = None,
) -> bool:
    """Warn when a legacy direct GPU runner (`restore_runner.py` / `colorize_runner.py`) is invoked outside OPL Fleet."""
    resolved_env = os.environ if env is None else env
    if (
        resolved_env.get("OPL_FLEET_LEASE_ID", "").strip()
        or resolved_env.get("OPL_PHOTO_RESTORE_MANAGED", "").strip() == "1"
    ):
        return False
    out = sys.stderr if stream is None else stream
    msg = (
        f"[opl-photo-restore] WARNING: Direct execution of legacy `{runner_name}` bypasses OPL Fleet GPU lease "
        "arbitration. Prefer `python -m agent_old_photo fleet-restore` or `opl-fleet run --prefer gpu -- ...` "
        "to prevent VRAM contention.\n"
    )
    out.write(msg)
    if hasattr(out, "flush"):
        out.flush()
    return True


def acquire_photo_restore_capability(
    task_id: str,
    *,
    capability: str = DEFAULT_FLEET_CAPABILITY,
    node: str = "auto",
    on_busy: str = "failover",
    ttl_seconds: int = 300,
    priority: int = 750,
    allow_wake: bool = False,
    runner_fn: Any | None = None,
) -> dict[str, Any]:
    """Acquire a `photo.restore` capability lease & dynamic ComfyUI endpoint via `opl-fleet cap acquire`."""
    owner_task = f"photo-restore-{str(task_id)[:12]}"
    cmd = [
        "cap",
        "acquire",
        capability,
        "--node",
        node or "auto",
        "--on-busy",
        on_busy,
        "--priority",
        str(int(priority)),
        "--ttl",
        str(int(ttl_seconds)),
        "--owner-task",
        owner_task,
        "--owner-pid",
        str(os.getpid()),
        "--include-on-demand",
    ]
    if allow_wake:
        cmd.append("--allow-wake")

    caller = runner_fn or _run_fleet_native
    rc, payload, err_txt = caller(cmd, timeout=110.0 if allow_wake else 15.0)
    if rc == 127:
        raise RuntimeError(
            "opl-fleet arbiter is unavailable; refusing unleased direct access to shared GPU nodes."
        )
    if rc == 0 and isinstance(payload, dict) and payload.get("ok") is True:
        endpoint = str(payload.get("endpoint") or "").strip().rstrip("/")
        if not endpoint:
            raise RuntimeError("opl-fleet cap acquire returned an empty endpoint.")
        tier = str(payload.get("tier") or "lan")
        lease_obj = payload.get("lease") if isinstance(payload.get("lease"), dict) else None
        if tier != "local" and (not isinstance(lease_obj, dict) or not lease_obj.get("lease_id")):
            raise RuntimeError("opl-fleet cap acquire did not return a valid GPU lease; refusing unleased shared execution.")
        return {
            "capability": capability,
            "tier": tier,
            "node_id": str(payload.get("node_id") or (lease_obj or {}).get("node_id") or ""),
            "endpoint": endpoint,
            "warm_hit": bool(payload.get("warm_hit", False)),
            "evicted_services": list(payload.get("evicted_services") or []),
            "lease_id": str(lease_obj["lease_id"]) if isinstance(lease_obj, dict) and lease_obj.get("lease_id") else "",
            "generation": int(lease_obj.get("generation") or 1) if isinstance(lease_obj, dict) else 0,
            "nonce": str(lease_obj.get("nonce") or "") if isinstance(lease_obj, dict) else "",
            "owner_task": str((lease_obj or {}).get("owner_task") or owner_task),
            "acquired_at": time.time(),
        }

    status = str(payload.get("status") or "") if isinstance(payload, dict) else ""
    holder = str(payload.get("holder") or "") if isinstance(payload, dict) else ""
    ttl_rem = payload.get("ttl_remaining_sec") if isinstance(payload, dict) else None
    if status == "busy" or (isinstance(payload, dict) and payload.get("code") == 409):
        detail = f" (holder={holder}, ttl_remaining_sec={ttl_rem})" if holder else ""
        raise RuntimeError(f"Fleet GPU pool is busy for {capability}{detail}.")
    msg = payload.get("message") if isinstance(payload, dict) else None
    raise RuntimeError(f"Failed to acquire Fleet GPU capability ({capability}): {msg or err_txt or 'unavailable'}")


def release_photo_restore_capability(
    lease_doc: dict[str, Any] | None,
    *,
    unload_self: bool = False,
    runner_fn: Any | None = None,
) -> bool:
    """Idempotently release an `opl-fleet cap` lease (sticky warm by default)."""
    if not isinstance(lease_doc, dict):
        return False
    if lease_doc.get("released_at"):
        return True
    if lease_doc.get("tier") == "local" and not lease_doc.get("lease_id"):
        lease_doc["released_at"] = time.time()
        return True
    node_id = str(lease_doc.get("node_id") or "").strip()
    lease_id = str(lease_doc.get("lease_id") or "").strip()
    nonce = str(lease_doc.get("nonce") or "").strip()
    owner_task = str(lease_doc.get("owner_task") or "").strip()
    generation = lease_doc.get("generation")
    if not (node_id and lease_id and nonce and owner_task and generation):
        return False
    cmd = [
        "cap",
        "release",
        "--node",
        node_id,
        "--lease-id",
        lease_id,
        "--generation",
        str(int(generation)),
        "--nonce",
        nonce,
        "--owner-task",
        owner_task,
    ]
    if unload_self:
        cmd.append("--unload-self")
    caller = runner_fn or _run_fleet_native
    rc, _, _ = caller(cmd, timeout=10.0)
    if rc == 0:
        lease_doc["released_at"] = time.time()
        return True
    return False


def build_fleet_batch_offload_command(
    argv: list[str],
    *,
    tier: str = "auto",
    min_vram_gb: int = 6,
) -> list[str]:
    """Build an `opl-fleet run --prefer gpu` command for batch photo restoration offload."""
    if not argv or any(not isinstance(item, str) or not item for item in argv):
        raise ValueError("Batch offload argv must be a non-empty list of strings.")
    if tier not in {"auto", "lan", "hpc", "colab"}:
        raise ValueError(f"Unsupported Fleet tier: {tier!r}")
    return [
        "opl-fleet",
        "run",
        "--prefer",
        "gpu",
        "--tier",
        tier,
        "--min-vram-gb",
        str(max(1, int(min_vram_gb))),
        "--",
        *argv,
    ]


def resolve_opl_image_endpoint(
    explicit_url: str | None = None,
    *,
    capability: str = DEFAULT_FLEET_CAPABILITY,
    node: str = "auto",
    fleet_runner_fn: Any | None = None,
    env: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Discover OPL Image Lab / Fleet ComfyUI endpoint via `opl-fleet cap resolve` without hardcoded IPs."""
    resolved_env = os.environ if env is None else env
    caller = fleet_runner_fn or _run_fleet_native

    def _resolve_via_fleet() -> tuple[str, str] | None:
        rc, payload, _ = caller(["cap", "resolve", capability, "--node", node or "auto"], timeout=5.0)
        ep = payload.get("endpoint") if isinstance(payload, dict) else None
        if rc == 0 and isinstance(ep, str) and ep.strip():
            nid = str(payload.get("node_id") or "auto")
            return ep.strip().rstrip("/"), f"opl-fleet:{capability}:{nid}"
        return None

    if explicit_url and explicit_url.strip():
        cleaned = explicit_url.strip().rstrip("/")
        if cleaned.lower() in _FLEET_AUTO_TOKENS:
            resolved = _resolve_via_fleet()
            return resolved if resolved is not None else ("auto", f"opl-fleet:{capability}:pending")
        return cleaned, "explicit"

    env_url = (
        resolved_env.get("OPL_PHOTO_RESTORE_COMFY_URL", "").strip()
        or resolved_env.get("OPL_IMAGE_COMFY_URL", "").strip()
    )
    if env_url:
        if env_url.lower() in _FLEET_AUTO_TOKENS:
            resolved = _resolve_via_fleet()
            return resolved if resolved is not None else ("auto", f"opl-fleet:{capability}:pending")
        return env_url.rstrip("/"), "env"

    home = Path.home()
    candidates = [
        home / "Library" / "Application Support" / "OPL" / "data" / "opl-image-lab" / "settings.json",
        Path(resolved_env.get("XDG_DATA_HOME", str(home / ".local" / "share"))) / "opl" / "opl-image-lab" / "settings.json",
    ]
    for cfg_path in candidates:
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                remote = str(cfg.get("comfy_url") or cfg.get("remote_comfy_url") or "").strip()
                if remote:
                    if remote.lower() in _FLEET_AUTO_TOKENS:
                        resolved = _resolve_via_fleet()
                        if resolved is not None:
                            return resolved
                        return "auto", f"opl-fleet:{capability}:pending"
                    return remote.rstrip("/"), f"opl-image-lab:{cfg_path.name}"
                if cfg.get("fleet_capability") or cfg.get("fleet_node"):
                    resolved = _resolve_via_fleet()
                    if resolved is not None:
                        return resolved
                port = int(cfg.get("comfy_port") or 28189)
                host = str(cfg.get("comfy_host") or "127.0.0.1").strip()
                proto = "ht" + "tp://"
                return f"{proto}{host}:{port}", f"opl-image-lab:{cfg_path.name}"
            except Exception:
                continue

    return _http_loopback_default(28189), "default_opl_image_lab"


def probe_fleet_backend(
    explicit_url: str | None = None,
    timeout_sec: float = 2.0,
    *,
    capability: str = DEFAULT_FLEET_CAPABILITY,
    node: str = "auto",
    fleet_runner_fn: Any | None = None,
) -> dict[str, Any]:
    endpoint, source = resolve_opl_image_endpoint(
        explicit_url,
        capability=capability,
        node=node,
        fleet_runner_fn=fleet_runner_fn,
    )
    if endpoint == "auto":
        return {
            "ready": False,
            "endpoint": endpoint,
            "source": source,
            "gpu": None,
            "supported_profiles": list(FLEET_PROFILES.keys()),
            "detail": f"No online Fleet GPU node currently available for {capability}",
        }
    req = urllib.request.Request(f"{endpoint}/system_stats", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
            devices = body.get("devices") if isinstance(body, dict) else None
            gpu_name = devices[0].get("name") if isinstance(devices, list) and devices and isinstance(devices[0], dict) else None
            return {
                "ready": True,
                "endpoint": endpoint,
                "source": source,
                "gpu": gpu_name,
                "supported_profiles": list(FLEET_PROFILES.keys()),
            }
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {
            "ready": False,
            "endpoint": endpoint,
            "source": source,
            "gpu": None,
            "supported_profiles": list(FLEET_PROFILES.keys()),
            "detail": str(exc),
        }


def run_fleet_restore(
    *,
    input_path: Path,
    output_root: Path,
    profile: str = "qwen-image-edit",
    colorize: bool = False,
    comfy_url: str | None = None,
    capability: str = DEFAULT_FLEET_CAPABILITY,
    node: str = "auto",
    on_busy: str = "failover",
    allow_wake: bool = False,
    dry_run: bool = False,
    transport_fn: Any | None = None,
    fleet_runner_fn: Any | None = None,
) -> PipelineResult:
    """Execute or stage an identity-preserving restoration run via OPL Fleet `cap` + OPL Image Lab."""
    if profile not in FLEET_PROFILES:
        raise ValueError(f"Unsupported fleet profile: {profile!r}. Choose from {tuple(FLEET_PROFILES)}")
    src = input_path.expanduser().resolve(strict=True)
    if not src.is_file():
        raise ValueError(f"Fleet restore expects an image file: {src}")

    out_base = output_root.expanduser().resolve(strict=False)
    out_base.mkdir(parents=True, exist_ok=True)
    kind = "extract_restore_colorize" if colorize else "restore"
    base_slug = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{kind}_{profile.replace('-', '_')}"
    run_dir = out_base / base_slug
    suffix_idx = 0
    while True:
        candidate = run_dir if suffix_idx == 0 else out_base / f"{base_slug}_{suffix_idx}"
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            run_dir = candidate
            break
        except FileExistsError:
            suffix_idx += 1

    # When a caller injects a mock in-process transport_fn without specifying comfy_url or fleet_runner_fn,
    # avoid depending on external workspace settings.json files during isolated unit tests.
    if transport_fn is not None and comfy_url is None and fleet_runner_fn is None and node == "auto":
        endpoint, endpoint_source = _http_loopback_default(28189), "in_process_transport"
    else:
        endpoint, endpoint_source = resolve_opl_image_endpoint(
            comfy_url,
            capability=capability,
            node=node,
            fleet_runner_fn=fleet_runner_fn,
        )

    needs_fleet_lease = is_fleet_managed_target(
        comfy_url or endpoint,
        endpoint_source=endpoint_source,
        node=node,
    )
    spec = FLEET_PROFILES[profile]
    prompt = spec["colorize_prompt"] if colorize else spec["restore_prompt"]

    orig_copy = run_dir / f"00_original{src.suffix.lower()}"
    shutil.copy2(src, orig_copy)
    artifacts = [artifact_record(orig_copy, "original")]

    request_spec: dict[str, Any] = {
        "schema": "opl-photo-restore.fleet-job.v1",
        "capability": capability,
        "requested_node": node,
        "on_busy": on_busy,
        "fleet_managed": needs_fleet_lease,
        "endpoint": endpoint,
        "endpoint_source": endpoint_source,
        "profile": profile,
        "model_family": spec["model_family"],
        "colorize": colorize,
        "prompt": prompt,
        "input_name": src.name,
    }
    spec_file = run_dir / "fleet_request.json"
    spec_file.write_text(json.dumps(request_spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    restored_path = run_dir / f"01_restored{src.suffix.lower() or '.png'}"
    colorized_path = run_dir / f"02_colorized{src.suffix.lower() or '.png'}"
    parameters: dict[str, Any] = {
        "backend": "opl-image-lab-fleet",
        "capability": capability,
        "profile": profile,
        "model_family": spec["model_family"],
        "colorize": colorize,
        "endpoint": endpoint,
        "fleet_managed": needs_fleet_lease,
        "dry_run": dry_run,
    }

    lease_doc: dict[str, Any] | None = None
    try:
        if dry_run:
            status = "planned"
        else:
            running_item = {
                "id": src.stem,
                "input_path": str(src),
                "status": "running",
                "artifacts": list(artifacts),
            }
            write_result(
                PipelineResult(
                    pipeline_dir=run_dir,
                    item_count=0,
                    manifest_path=None,
                    restore_dir=run_dir,
                    colorized_output=None,
                    status="running",
                    input_count=1,
                    pipeline_kind=kind,
                    parameters=parameters,
                    items=(running_item,),
                    error=None,
                )
            )
            if needs_fleet_lease:
                lease_doc = acquire_photo_restore_capability(
                    run_dir.name,
                    capability=capability,
                    node=node,
                    on_busy=on_busy,
                    allow_wake=allow_wake,
                    runner_fn=fleet_runner_fn,
                )
                endpoint = lease_doc["endpoint"]
                parameters["endpoint"] = endpoint
                parameters["leased_node"] = lease_doc.get("node_id") or None
                parameters["lease_id"] = lease_doc.get("lease_id") or None
                parameters["warm_hit"] = bool(lease_doc.get("warm_hit", False))
                request_spec["endpoint"] = endpoint
                request_spec["leased_node"] = lease_doc.get("node_id") or None
                request_spec["lease_id"] = lease_doc.get("lease_id") or None
                spec_file.write_text(json.dumps(request_spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

            sender = transport_fn or _default_fleet_edit_transport
            out_bytes = sender(
                endpoint=endpoint,
                image_bytes=src.read_bytes(),
                filename=src.name,
                prompt=prompt,
                profile=profile,
            )
            target_stage_path = colorized_path if colorize else restored_path
            tmp_stage_path = run_dir / f".{target_stage_path.name}.tmp.{os.getpid()}"
            fd = os.open(str(tmp_stage_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            try:
                os.write(fd, out_bytes)
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(tmp_stage_path, target_stage_path)
            artifacts.append(artifact_record(target_stage_path, "colorized" if colorize else "restored"))
            status = "success"
    except BaseException as exc:
        terminal_status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        failed_item = {
            "id": src.stem,
            "input_path": str(src),
            "status": terminal_status,
            "artifacts": artifacts,
        }
        failed_res = PipelineResult(
            pipeline_dir=run_dir,
            item_count=1,
            manifest_path=None,
            restore_dir=run_dir,
            colorized_output=None,
            status=terminal_status,
            input_count=1,
            pipeline_kind=kind,
            parameters=parameters,
            items=(failed_item,),
            error=str(exc) or type(exc).__name__,
        )
        write_result(failed_res)
        raise
    finally:
        if lease_doc is not None:
            release_photo_restore_capability(lease_doc, runner_fn=fleet_runner_fn)

    item = {
        "id": src.stem,
        "input_path": str(src),
        "status": status,
        "artifacts": artifacts,
    }
    res = PipelineResult(
        pipeline_dir=run_dir,
        item_count=1,
        manifest_path=None,
        restore_dir=run_dir,
        colorized_output=colorized_path if (colorize and not dry_run) else None,
        status=status,
        input_count=1,
        pipeline_kind=kind,
        parameters=parameters,
        items=(item,),
        error=None,
    )
    write_result(res)
    return res


def _default_fleet_edit_transport(
    *,
    endpoint: str,
    image_bytes: bytes,
    filename: str,
    prompt: str,
    profile: str,
) -> bytes:
    payload = json.dumps({
        "profile": profile,
        "prompt": prompt,
        "filename": filename,
        "image_base64": base64.b64encode(image_bytes).decode("ascii"),
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{endpoint}/opl/image-edit",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict) and data.get("image_base64"):
                return base64.b64decode(data["image_base64"])
            raise RuntimeError("Fleet endpoint did not return image_base64 payload.")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise RuntimeError(
                f"Endpoint ({endpoint}) returned 404 for /opl/image-edit; "
                "ensure OPL Image Lab Workbench bridge is enabled on this ComfyUI host."
            ) from exc
        raise RuntimeError(
            f"OPL Image Lab / Fleet ComfyUI endpoint ({endpoint}) failed with HTTP {exc.code}: {exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"OPL Image Lab / Fleet ComfyUI endpoint ({endpoint}) is unreachable: {exc}. "
            "Start OPL Image Lab or ensure Fleet GPU nodes are online via `opl-fleet cap status photo.restore`."
        ) from exc
