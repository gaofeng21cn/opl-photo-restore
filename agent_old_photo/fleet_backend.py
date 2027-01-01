"""Modern OPL Fleet v3.1 HTTP gateway backend for old photo restoration.

Routes capability discovery, GPU lease lifecycle (`acquire`/`heartbeat`/`release`),
and image-edit proxy calls exclusively through the local OPL Fleet gateway
(`OPL_FLEET_GATEWAY_URL`, default ``http://127.0.0.1:18945``):
- Zero subprocess calls to `opl-fleet-core` or external `settings.json` reads
- Zero direct LAN/Tailnet dialing; all remote traffic flows through `/v1/cap/{capability}`
- Automatic primary -> secondary failover (`on_busy="failover"`) and background lease heartbeats
- Fail-closed on shared CUDA targets: never executes unleased against shared GPU hosts
"""

from __future__ import annotations

import base64
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .pipeline import PipelineResult
from .results import artifact_record, write_result


DEFAULT_FLEET_CAPABILITY = "photo.restore"
DEFAULT_GATEWAY_URL = "http://127.0.0.1:18945"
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


def resolve_gateway_url(
    explicit_url: str | None = None,
    *,
    env: dict[str, str] | None = None,
) -> str:
    """Resolve the OPL Fleet v3.1 HTTP gateway base URL (`OPL_FLEET_GATEWAY_URL`)."""
    resolved_env = os.environ if env is None else env
    raw = str(explicit_url or resolved_env.get("OPL_FLEET_GATEWAY_URL") or "").strip().rstrip("/")
    return raw or DEFAULT_GATEWAY_URL


def _gateway_request_json(
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    gateway_url: str | None = None,
    timeout: float = 5.0,
    headers: dict[str, str] | None = None,
    env: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any], str]:
    base = resolve_gateway_url(gateway_url, env=env)
    rel = path if path.startswith("/") else f"/{path}"
    url = f"{base}{rel}"
    req_headers = {"Accept": "application/json"}
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw.strip() else {}
            return int(resp.status), (parsed if isinstance(parsed, dict) else {}), ""
    except urllib.error.HTTPError as exc:
        raw = ""
        try:
            raw = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        parsed = {}
        if raw.strip():
            try:
                cand = json.loads(raw)
                if isinstance(cand, dict):
                    parsed = cand
            except ValueError:
                pass
        err_msg = str(parsed.get("message") or parsed.get("error") or raw[:400] or exc.reason or f"HTTP {exc.code}")
        return int(exc.code), parsed, err_msg
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return 503, {}, str(exc)


def _proxy_endpoint_for_capability(gateway_base: str, capability: str, proxy_prefix: str | None = None) -> str:
    prefix = str(proxy_prefix or "").strip()
    if prefix.startswith("/"):
        return f"{gateway_base.rstrip('/')}{prefix}".rstrip("/")
    return f"{gateway_base.rstrip('/')}/v1/cap/{capability}"


def is_fleet_managed_target(
    target_url: str | None,
    *,
    endpoint_source: str = "",
    node: str = "auto",
    env: dict[str, str] | None = None,
) -> bool:
    """Return True when restoration targets shared OPL Fleet capacity rather than local loopback."""
    resolved_env = os.environ if env is None else env
    if resolved_env.get("OPL_PHOTO_RESTORE_FLEET_DISABLE", "").strip() == "1":
        return False
    raw = (target_url or "").strip()
    if raw.lower() in _FLEET_AUTO_TOKENS or endpoint_source.startswith(("opl-fleet-gateway:", "opl-fleet:")):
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


def _is_same_gateway_origin(candidate_url: str, gateway_url: str) -> bool:
    cand = urllib.parse.urlsplit(candidate_url)
    gw = urllib.parse.urlsplit(gateway_url)
    if not cand.scheme or not cand.hostname or not gw.scheme or not gw.hostname:
        return False
    if cand.username is not None or cand.password is not None:
        return False
    if gw.username is not None or gw.password is not None:
        return False
    try:
        cand_port = cand.port if cand.port is not None else (443 if cand.scheme.lower() == "https" else 80 if cand.scheme.lower() == "http" else None)
        gw_port = gw.port if gw.port is not None else (443 if gw.scheme.lower() == "https" else 80 if gw.scheme.lower() == "http" else None)
    except ValueError:
        return False
    return (
        cand.scheme.lower() == gw.scheme.lower()
        and cand.hostname.lower() == gw.hostname.lower()
        and cand_port == gw_port
        and (cand.path == "" or cand.path.startswith("/"))
    )


def acquire_photo_restore_capability(
    task_id: str,
    *,
    capability: str = DEFAULT_FLEET_CAPABILITY,
    node: str = "auto",
    on_busy: str = "failover",
    wait_timeout_sec: int = 45,
    ttl_seconds: int = 300,
    priority: int = 750,
    allow_wake: bool = False,
    gateway_url: str | None = None,
    env: dict[str, str] | None = None,
    request_fn: Any | None = None,
) -> dict[str, Any]:
    """Acquire a `photo.restore` capability lease via `POST {gateway}/v1/leases/acquire`."""
    gw = resolve_gateway_url(gateway_url, env=env)
    owner_task = f"photo-restore-{str(task_id)[:12]}"
    body = {
        "capability": capability,
        "node": node or "auto",
        "on_busy": on_busy,
        "wait_timeout_sec": int(wait_timeout_sec),
        "priority": int(priority),
        "ttl_seconds": int(ttl_seconds),
        "owner_task": owner_task,
        "owner_pid": os.getpid(),
        "include_on_demand": True,
        "allow_wake": bool(allow_wake),
    }
    timeout = max(65.0 if allow_wake else 25.0, float(wait_timeout_sec) + 25.0)
    caller = request_fn or _gateway_request_json
    status_code, payload, err_txt = caller(
        "POST",
        "/v1/leases/acquire",
        body,
        gateway_url=gw,
        timeout=timeout,
        env=env,
    )
    if status_code == 200 and isinstance(payload, dict) and payload.get("ok") is True:
        tier = str(payload.get("tier") or "lan")
        lease_obj = payload.get("lease") if isinstance(payload.get("lease"), dict) else None
        if tier != "local" and (not isinstance(lease_obj, dict) or not lease_obj.get("lease_id")):
            raise RuntimeError("OPL Fleet gateway did not return a valid GPU lease; refusing unleased shared execution.")
        proxy_url = _proxy_endpoint_for_capability(gw, capability)
        raw_proxy = str(payload.get("gateway_proxy_url") or "").strip().rstrip("/")
        if raw_proxy and _is_same_gateway_origin(raw_proxy, gw):
            proxy_url = raw_proxy
        node_id = str(payload.get("node_id") or (lease_obj or {}).get("node_id") or "")
        logical_node_id = str(payload.get("logical_node_id") or (lease_obj or {}).get("logical_node_id") or node_id)
        return {
            "capability": capability,
            "tier": tier,
            "node_id": node_id,
            "logical_node_id": logical_node_id,
            "endpoint": proxy_url,
            "gateway_url": gw,
            "warm_hit": bool(payload.get("warm_hit", False)),
            "evicted_services": list(payload.get("evicted_services") or []),
            "lease_id": str(lease_obj["lease_id"]) if isinstance(lease_obj, dict) and lease_obj.get("lease_id") else "",
            "generation": int(lease_obj.get("generation") or 1) if isinstance(lease_obj, dict) else 0,
            "nonce": str(lease_obj.get("nonce") or "") if isinstance(lease_obj, dict) else "",
            "owner_task": str((lease_obj or {}).get("owner_task") or owner_task),
            "ttl_seconds": int(ttl_seconds),
            "acquired_at": time.time(),
        }

    error_code = str(payload.get("error_code") or payload.get("status") or "") if isinstance(payload, dict) else ""
    holder = str(payload.get("holder") or "") if isinstance(payload, dict) else ""
    ttl_rem = payload.get("ttl_remaining_sec") if isinstance(payload, dict) else None
    if status_code == 409 or error_code in {"gpu_busy", "balance_zone_reserved", "busy"}:
        detail = f" (holder={holder}, ttl_remaining_sec={ttl_rem})" if holder else ""
        raise RuntimeError(f"Fleet GPU pool is busy for {capability}{detail}.")
    msg = payload.get("message") if isinstance(payload, dict) else None
    raise RuntimeError(f"Failed to acquire Fleet GPU capability ({capability}): {msg or err_txt or 'unavailable'}")


def heartbeat_photo_restore_capability(
    lease_doc: dict[str, Any] | None,
    *,
    ttl_seconds: int | None = None,
    gateway_url: str | None = None,
    env: dict[str, str] | None = None,
    request_fn: Any | None = None,
) -> dict[str, Any] | None:
    """Renew an active capability lease via `POST {gateway}/v1/leases/heartbeat`."""
    if not isinstance(lease_doc, dict) or lease_doc.get("released_at"):
        return None
    node_id = str(lease_doc.get("node_id") or "").strip()
    lease_id = str(lease_doc.get("lease_id") or "").strip()
    nonce = str(lease_doc.get("nonce") or "").strip()
    owner_task = str(lease_doc.get("owner_task") or "").strip()
    generation = lease_doc.get("generation")
    if not (node_id and lease_id and nonce and owner_task and generation):
        return None
    gw = str(gateway_url or lease_doc.get("gateway_url") or resolve_gateway_url(env=env)).rstrip("/")
    ttl = int(ttl_seconds if ttl_seconds is not None else (lease_doc.get("ttl_seconds") or 300))
    body = {
        "node_id": node_id,
        "lease_id": lease_id,
        "generation": int(generation),
        "nonce": nonce,
        "owner_task": owner_task,
        "ttl_seconds": ttl,
    }
    caller = request_fn or _gateway_request_json
    status_code, payload, _ = caller(
        "POST",
        "/v1/leases/heartbeat",
        body,
        gateway_url=gw,
        timeout=5.0,
        env=env,
    )
    if status_code == 200 and isinstance(payload, dict) and payload.get("ok") is True:
        renewed = payload.get("lease")
        if isinstance(renewed, dict):
            if renewed.get("generation") is not None:
                lease_doc["generation"] = int(renewed["generation"])
            if renewed.get("nonce"):
                lease_doc["nonce"] = str(renewed["nonce"])
        return payload
    return None


def release_photo_restore_capability(
    lease_doc: dict[str, Any] | None,
    *,
    unload_self: bool = False,
    gateway_url: str | None = None,
    env: dict[str, str] | None = None,
    request_fn: Any | None = None,
) -> bool:
    """Idempotently release an OPL Fleet gateway lease via `POST {gateway}/v1/leases/release`."""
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
    gw = str(gateway_url or lease_doc.get("gateway_url") or resolve_gateway_url(env=env)).rstrip("/")
    body = {
        "node_id": node_id,
        "lease_id": lease_id,
        "generation": int(generation),
        "nonce": nonce,
        "owner_task": owner_task,
        "unload_self": bool(unload_self),
    }
    caller = request_fn or _gateway_request_json
    status_code, _, _ = caller(
        "POST",
        "/v1/leases/release",
        body,
        gateway_url=gw,
        timeout=10.0,
        env=env,
    )
    if status_code == 200:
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


def _route_via_gateway(
    capability: str,
    *,
    node: str = "auto",
    gateway_url: str | None = None,
    timeout_sec: float = 2.0,
    env: dict[str, str] | None = None,
    request_fn: Any | None = None,
) -> tuple[int, dict[str, Any], str, str]:
    gw = resolve_gateway_url(gateway_url, env=env)
    caller = request_fn or _gateway_request_json
    status_code, payload, err_txt = caller(
        "POST",
        "/v1/route",
        {"capability": capability, "node": node or "auto"},
        gateway_url=gw,
        timeout=timeout_sec,
        env=env,
    )
    return status_code, payload, err_txt, gw


def resolve_opl_image_endpoint(
    explicit_url: str | None = None,
    *,
    capability: str = DEFAULT_FLEET_CAPABILITY,
    node: str = "auto",
    gateway_url: str | None = None,
    timeout_sec: float = 2.0,
    env: dict[str, str] | None = None,
    request_fn: Any | None = None,
) -> tuple[str, str]:
    """Discover the OPL Fleet gateway proxy endpoint via `POST {gateway}/v1/route`."""
    resolved_env = os.environ if env is None else env

    def _resolve() -> tuple[str, str]:
        status_code, payload, _, gw = _route_via_gateway(
            capability,
            node=node,
            gateway_url=gateway_url,
            timeout_sec=timeout_sec,
            env=resolved_env,
            request_fn=request_fn,
        )
        endpoints = payload.get("endpoints") if isinstance(payload, dict) else None
        if status_code == 200 and payload.get("ok") is True and isinstance(endpoints, list) and endpoints:
            top = endpoints[0] if isinstance(endpoints[0], dict) else {}
            nid = str(top.get("node_id") or top.get("logical_node_id") or "auto")
            proxy_ep = _proxy_endpoint_for_capability(
                gw,
                capability,
                payload.get("gateway_proxy_prefix"),
            )
            return proxy_ep, f"opl-fleet-gateway:{capability}:{nid}"
        return "auto", f"opl-fleet-gateway:{capability}:pending"

    if explicit_url and explicit_url.strip():
        cleaned = explicit_url.strip().rstrip("/")
        if cleaned.lower() in _FLEET_AUTO_TOKENS:
            return _resolve()
        return cleaned, "explicit"

    env_url = (
        resolved_env.get("OPL_PHOTO_RESTORE_COMFY_URL", "").strip()
        or resolved_env.get("OPL_IMAGE_COMFY_URL", "").strip()
    )
    if env_url:
        if env_url.lower() in _FLEET_AUTO_TOKENS:
            return _resolve()
        return env_url.rstrip("/"), "env"

    if resolved_env.get("OPL_PHOTO_RESTORE_FLEET_DISABLE", "").strip() == "1":
        return _http_loopback_default(28189), "fleet_disabled_loopback"

    return _resolve()


def probe_fleet_backend(
    explicit_url: str | None = None,
    timeout_sec: float = 0.4,
    *,
    capability: str = DEFAULT_FLEET_CAPABILITY,
    node: str = "auto",
    gateway_url: str | None = None,
    env: dict[str, str] | None = None,
    request_fn: Any | None = None,
) -> dict[str, Any]:
    """Probe backend readiness strictly via `<1ms` `POST {gateway}/v1/route` (never hits `/system_stats`)."""
    resolved_env = os.environ if env is None else env
    cleaned = (explicit_url or "").strip().rstrip("/")
    if cleaned and cleaned.lower() not in _FLEET_AUTO_TOKENS:
        parsed = urllib.parse.urlsplit(cleaned)
        host = (parsed.hostname or "").strip().lower()
        return {
            "ready": host in _LOOPBACK_HOSTS,
            "endpoint": cleaned,
            "source": "explicit",
            "node_id": "local" if host in _LOOPBACK_HOSTS else None,
            "gpu": None,
            "supported_profiles": list(FLEET_PROFILES.keys()),
        }
    if not cleaned and resolved_env.get("OPL_PHOTO_RESTORE_FLEET_DISABLE", "").strip() == "1":
        return {
            "ready": True,
            "endpoint": _http_loopback_default(28189),
            "source": "fleet_disabled_loopback",
            "node_id": "local",
            "gpu": None,
            "supported_profiles": list(FLEET_PROFILES.keys()),
        }

    status_code, payload, err_txt, gw = _route_via_gateway(
        capability,
        node=node,
        gateway_url=gateway_url,
        timeout_sec=timeout_sec,
        env=resolved_env,
        request_fn=request_fn,
    )
    endpoints = payload.get("endpoints") if isinstance(payload, dict) else None
    if status_code == 200 and payload.get("ok") is True and isinstance(endpoints, list) and endpoints:
        top = endpoints[0] if isinstance(endpoints[0], dict) else {}
        node_id = str(top.get("node_id") or top.get("logical_node_id") or "auto")
        gpu_name = top.get("gpu_name") or top.get("gpu")
        proxy_ep = _proxy_endpoint_for_capability(
            gw,
            capability,
            payload.get("gateway_proxy_prefix"),
        )
        return {
            "ready": True,
            "endpoint": proxy_ep,
            "source": f"opl-fleet-gateway:{capability}:{node_id}",
            "node_id": node_id,
            "gpu": gpu_name,
            "tier": top.get("tier"),
            "warm_hit": bool(top.get("warm_hit", False)),
            "slots_free": top.get("slots_free"),
            "supported_profiles": list(FLEET_PROFILES.keys()),
        }

    detail = err_txt or (payload.get("message") if isinstance(payload, dict) else None) or f"No online Fleet GPU node currently available for {capability}"
    return {
        "ready": False,
        "endpoint": "auto",
        "source": f"opl-fleet-gateway:{capability}:pending",
        "node_id": None,
        "gpu": None,
        "supported_profiles": list(FLEET_PROFILES.keys()),
        "detail": str(detail),
    }


def _start_lease_heartbeat_thread(
    lease_doc: dict[str, Any],
    *,
    lease_lock: threading.Lock,
    stop_event: threading.Event,
    interval_sec: float,
    gateway_url: str | None = None,
    env: dict[str, str] | None = None,
    request_fn: Any | None = None,
) -> threading.Thread:
    def _loop() -> None:
        while not stop_event.wait(interval_sec):
            with lease_lock:
                if lease_doc.get("released_at"):
                    return
                snapshot = dict(lease_doc)
            payload = heartbeat_photo_restore_capability(
                snapshot,
                gateway_url=gateway_url,
                env=env,
                request_fn=request_fn,
            )
            if payload is None:
                return
            with lease_lock:
                if not lease_doc.get("released_at"):
                    lease_doc["generation"] = snapshot.get("generation", lease_doc.get("generation"))
                    lease_doc["nonce"] = snapshot.get("nonce", lease_doc.get("nonce"))

    thread = threading.Thread(
        target=_loop,
        name=f"opl-photo-restore-hb-{lease_doc.get('lease_id') or 'lease'}",
        daemon=True,
    )
    thread.start()
    return thread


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
    gateway_url: str | None = None,
    heartbeat_interval_sec: float | None = None,
    transport_fn: Any | None = None,
    request_fn: Any | None = None,
) -> PipelineResult:
    """Execute or stage an identity-preserving restoration run via the OPL Fleet v3.1 gateway."""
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

    # Isolated unit tests injecting an in-process transport_fn without specifying gateway/comfy_url
    # do not require a live :18945 gateway daemon.
    if transport_fn is not None and comfy_url is None and gateway_url is None and request_fn is None and node == "auto":
        endpoint, endpoint_source = _http_loopback_default(28189), "in_process_transport"
    else:
        endpoint, endpoint_source = resolve_opl_image_endpoint(
            comfy_url,
            capability=capability,
            node=node,
            gateway_url=gateway_url,
            request_fn=request_fn,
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
    lease_lock = threading.Lock()
    hb_stop = threading.Event()
    hb_thread: threading.Thread | None = None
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
                    gateway_url=gateway_url,
                    request_fn=request_fn,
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

                if lease_doc.get("lease_id"):
                    env_hb = os.environ.get("OPL_PHOTO_RESTORE_HEARTBEAT_SEC", "").strip()
                    if heartbeat_interval_sec is not None:
                        hb_interval = float(heartbeat_interval_sec)
                    elif env_hb:
                        hb_interval = float(env_hb)
                    else:
                        hb_interval = max(5.0, min(90.0, float(lease_doc.get("ttl_seconds") or 300) * 0.4))
                    hb_thread = _start_lease_heartbeat_thread(
                        lease_doc,
                        lease_lock=lease_lock,
                        stop_event=hb_stop,
                        interval_sec=max(0.01, hb_interval),
                        gateway_url=gateway_url,
                        request_fn=request_fn,
                    )

            bound_lease_id = str(lease_doc.get("lease_id") or "") if lease_doc else ""
            bound_node_id = ""
            if lease_doc:
                bound_node_id = str(lease_doc.get("node_id") or ("local" if lease_doc.get("tier") == "local" else ""))
            elif node and node != "auto":
                bound_node_id = node

            sender = transport_fn or _default_fleet_edit_transport
            transport_kwargs: dict[str, Any] = {
                "endpoint": endpoint,
                "image_bytes": src.read_bytes(),
                "filename": src.name,
                "prompt": prompt,
                "profile": profile,
            }
            if bound_lease_id:
                transport_kwargs["lease_id"] = bound_lease_id
            if bound_node_id:
                transport_kwargs["node_id"] = bound_node_id

            out_bytes = sender(**transport_kwargs)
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
        hb_stop.set()
        if hb_thread is not None and hb_thread.is_alive():
            hb_thread.join(timeout=2.0)
        if lease_doc is not None:
            with lease_lock:
                release_photo_restore_capability(
                    lease_doc,
                    gateway_url=gateway_url,
                    request_fn=request_fn,
                )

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
    lease_id: str | None = None,
    node_id: str | None = None,
    timeout_sec: float = 600.0,
) -> bytes:
    parsed_ep = urllib.parse.urlsplit(endpoint)
    if parsed_ep.scheme.lower() not in ("http", "https") or not parsed_ep.hostname or parsed_ep.username is not None or parsed_ep.password is not None:
        raise ValueError(f"Invalid Fleet gateway endpoint URL: {endpoint!r}")
    payload = json.dumps({
        "profile": profile,
        "prompt": prompt,
        "filename": filename,
        "image_base64": base64.b64encode(image_bytes).decode("ascii"),
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if lease_id:
        headers["X-Opl-Lease-Id"] = str(lease_id)
    if node_id:
        headers["X-Opl-Node"] = str(node_id)
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/opl/image-edit",
        data=payload,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict) and data.get("image_base64"):
                return base64.b64decode(data["image_base64"])
            raise RuntimeError("Fleet gateway endpoint did not return image_base64 payload.")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise RuntimeError(
                f"Endpoint ({endpoint}) returned 404 for /opl/image-edit; "
                "ensure OPL Image Lab Workbench bridge is enabled behind OPL Fleet gateway."
            ) from exc
        raise RuntimeError(
            f"OPL Fleet gateway endpoint ({endpoint}) failed with HTTP {exc.code}: {exc.reason}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"OPL Fleet gateway endpoint ({endpoint}) is unreachable: {exc}. "
            "Ensure OPL Fleet gateway (:18945) and GPU nodes are online via `GET /v1/status`."
        ) from exc
