#!/usr/bin/env python3
"""Local read-only tracking dashboard for Instabox GPU sandboxes and local loopy runs.

Never creates, starts, or wakes paused sandboxes. Uses `instabox metrics` (which never
wakes a sandbox) and only queries `ps` / `disk` on sandboxes already in `running` state.
Exposes a single optional `Stop` kill-switch for running boxes.

The server has no login. It binds 127.0.0.1 by default, checks the Host header on
every request, and accepts the Stop request only from its own page. Secrets in
command lines are redacted before they leave the process.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import ipaddress
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse, urlsplit

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "bench" / "results"
SAFE_TARGET_RE = re.compile(r"^[a-zA-Z0-9._-]{1,128}$")
LOCAL_PROC_KEYWORDS = ("loopy", "llama-server", "llama-bench", "llama-cli")

REDACTED = "[redacted]"
# Words that mark a flag, an environment variable, or a JSON key as a secret.
# "token" skips "tokens" and "tokenizer", so --max-tokens 512 stays readable.
_SECRET_WORD = (
    r"(?:api[-_]?key|access[-_]?key|auth[-_]?key|private[-_]?key|token(?!s|iz)"
    r"|secret|passw(?:or)?d|credential|authorization)"
)
# One value: a quoted string, or everything up to the next space.
_SECRET_VALUE = r"""(?:"[^"]*"|'[^']*'|[^\s"']+)"""
# --api-key VALUE, --api-key=VALUE, and other flags with a secret word in the name.
_SECRET_FLAG_RE = re.compile(
    rf"(?i)(?<![\w-])(--?[a-z0-9][\w-]*{_SECRET_WORD}[\w-]*|--?{_SECRET_WORD}[\w-]*)(=|\s+){_SECRET_VALUE}"
)
# LOOPY_API_KEY=VALUE, HF_TOKEN=VALUE, and other assignments with a secret word in the name.
_SECRET_ENV_RE = re.compile(rf"(?i)(?<![\w-])(\w*{_SECRET_WORD}\w*=){_SECRET_VALUE}")
# Authorization: Bearer VALUE, as in a curl command.
_AUTH_HEADER_RE = re.compile(r"""(?i)\b(authorization:\s*\w+\s+)[^\s"']+""")
_BEARER_RE = re.compile(r"(?i)\b(bearer\s+)[\w.~+/=-]+")
# Hugging Face tokens that appear on their own.
_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")
_SECRET_JSON_KEY_RE = re.compile(rf"(?i){_SECRET_WORD}")


def redact_cmdline(text: str) -> str:
    """Replace secret values in a command line with a marker."""
    if not isinstance(text, str) or not text:
        return text
    text = _SECRET_FLAG_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)
    text = _SECRET_ENV_RE.sub(lambda m: f"{m.group(1)}{REDACTED}", text)
    text = _AUTH_HEADER_RE.sub(lambda m: f"{m.group(1)}{REDACTED}", text)
    text = _BEARER_RE.sub(lambda m: f"{m.group(1)}{REDACTED}", text)
    text = _HF_TOKEN_RE.sub(REDACTED, text)
    return text


def scrub_secrets(obj: Any) -> Any:
    """Redact secrets anywhere in a JSON-like value before it is sent to a browser.

    A string, list, or object stored under a key with a secret word in its name
    is replaced whole. Numbers and booleans pass through, so counts stay visible.
    Every other string goes through redact_cmdline.
    """
    if isinstance(obj, dict):
        out: dict[Any, Any] = {}
        for k, v in obj.items():
            if _SECRET_JSON_KEY_RE.search(str(k)) and isinstance(v, (str, dict, list)) and v:
                out[k] = REDACTED
            else:
                out[k] = scrub_secrets(v)
        return out
    if isinstance(obj, list):
        return [scrub_secrets(v) for v in obj]
    if isinstance(obj, str):
        return redact_cmdline(obj)
    return obj


LOOPBACK_NAMES = frozenset({"localhost", "127.0.0.1", "::1"})
# A host name, IPv4 address, or bracketed IPv6 address, with an optional port.
_HOST_HEADER_RE = re.compile(r"^(?:\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9._-]+)(?::\d{1,5})?$")


def _norm_host(name: str) -> str:
    """Lowercase a host name, drop brackets and a trailing dot, and normalize IP text."""
    name = name.strip().lower().rstrip(".")
    if name.startswith("[") and name.endswith("]"):
        name = name[1:-1]
    try:
        return str(ipaddress.ip_address(name))
    except ValueError:
        return name


def _is_ip(name: str) -> bool:
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False


class HostPolicy:
    """Which Host header values the server accepts.

    A page on another site can point its own DNS name at this machine and then
    read the dashboard from a browser here (DNS rebinding). Such a request still
    carries the other site's name in Host, so refusing unknown names stops it.
    The port is not checked, so an SSH port forward on another port still works.
    """

    def __init__(self, bind_host: str = "127.0.0.1", extra: tuple[str, ...] | list[str] = ()) -> None:
        bind = _norm_host(bind_host)
        names: set[str] = set()
        self.any_ip = False
        try:
            ip = ipaddress.ip_address(bind)
        except ValueError:
            ip = None
        if bind in ("", "*") or (ip is not None and ip.is_unspecified):
            # Bound to every interface. The address is not known ahead of time, so
            # accept any IP literal. A rebinding attack needs a DNS name.
            self.any_ip = True
            names |= LOOPBACK_NAMES
            for local in (socket.gethostname(), platform.node()):
                if local:
                    names.add(_norm_host(local))
        elif bind == "localhost" or (ip is not None and ip.is_loopback):
            names |= LOOPBACK_NAMES
            names.add(bind)
        else:
            names.add(bind)
        for name in extra:
            if name and name.strip():
                names.add(_norm_host(name))
        self.names = frozenset(names)

    def allows(self, host_header: str | None) -> bool:
        if not host_header or not _HOST_HEADER_RE.match(host_header.strip()):
            return False
        try:
            hostname = urlsplit("//" + host_header.strip()).hostname
        except ValueError:
            return False
        if not hostname:
            return False
        name = _norm_host(hostname)
        if name in self.names:
            return True
        return self.any_ip and _is_ip(name)


def origin_allowed(origin: str | None, host_header: str | None) -> bool:
    """True when a request comes from the dashboard's own page.

    Browsers send Origin on cross-site POSTs. A missing Origin is allowed, since
    older browsers and command line clients do not send it. When it is present
    it must name the same host and port as the request's own Host header.
    """
    if origin is None:
        return True
    if not host_header:
        return False
    try:
        parts = urlsplit(origin.strip())
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return False
    return parts.netloc.lower() == host_header.strip().lower()


def is_json_content_type(value: str | None) -> bool:
    """True for application/json, with or without parameters such as charset."""
    if not value:
        return False
    return value.split(";", 1)[0].strip().lower() == "application/json"


def run_cmd(cmd: list[str], timeout_s: float = 12.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError:
        return 127, "", f"command not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", f"command timed out after {timeout_s:.0f}s: {' '.join(cmd)}"


def run_instabox_json(args: list[str], timeout_s: float = 12.0) -> dict[str, Any]:
    rc, out, err = run_cmd(["instabox", *args, "--json"], timeout_s=timeout_s)
    parsed: Any = None
    if out.strip():
        try:
            parsed = json.loads(out)
        except json.JSONDecodeError:
            parsed = None
    return {
        "ok": rc == 0,
        "rc": rc,
        "data": parsed,
        "raw": out.strip() if parsed is None else None,
        "stderr": err.strip(),
    }


def extract_list(payload: Any, keys: tuple[str, ...]) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for k in keys:
            val = payload.get(k)
            if isinstance(val, list):
                return val
    return []


def first_present(obj: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in obj and obj[k] is not None:
            return obj[k]
    return default


def normalize_metric_sample(sample: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(sample, dict):
        return {}
    gpu_block = sample.get("gpu") if isinstance(sample.get("gpu"), dict) else {}
    mem_block = sample.get("memory") if isinstance(sample.get("memory"), dict) else {}
    cpu_block = sample.get("cpu") if isinstance(sample.get("cpu"), dict) else {}

    def num(val: Any) -> float | None:
        if isinstance(val, (int, float)):
            return float(val)
        return None

    gpu_pct = num(
        first_present(
            sample,
            "gpuPercent",
            "gpu_percent",
            "gpuUtilPercent",
            "gpu_util_percent",
            "gpuUtilization",
            "gpu_utilization",
        )
        or first_present(gpu_block, "utilPercent", "utilizationPercent", "percent", "util")
    )
    gpu_mem_pct = num(
        first_present(
            sample,
            "gpuMemPercent",
            "gpu_mem_percent",
            "gpuMemoryPercent",
            "gpu_memory_percent",
            "vramPercent",
            "vram_percent",
        )
        or first_present(gpu_block, "memPercent", "memoryPercent", "vramPercent")
    )
    gpu_mem_used_mib = num(
        first_present(
            sample,
            "gpuMemUsedMib",
            "gpu_mem_used_mib",
            "gpuMemoryUsedMib",
            "gpu_memory_used_mib",
        )
        or first_present(gpu_block, "memUsedMib", "memoryUsedMib", "usedMib")
    )
    gpu_mem_total_mib = num(
        first_present(
            sample,
            "gpuMemTotalMib",
            "gpu_mem_total_mib",
            "gpuMemoryTotalMib",
            "gpu_memory_total_mib",
        )
        or first_present(gpu_block, "memTotalMib", "memoryTotalMib", "totalMib")
    )
    if gpu_mem_pct is None and gpu_mem_used_mib is not None and gpu_mem_total_mib and gpu_mem_total_mib > 0:
        gpu_mem_pct = (gpu_mem_used_mib / gpu_mem_total_mib) * 100.0

    cpu_pct = num(
        first_present(sample, "cpuPercent", "cpu_percent", "cpuUtilization", "cpu_utilization")
        or first_present(cpu_block, "percent", "utilPercent", "utilization")
    )
    mem_pct = num(
        first_present(sample, "memPercent", "mem_percent", "memoryPercent", "memory_percent")
        or first_present(mem_block, "percent", "usedPercent")
    )
    mem_used_mib = num(
        first_present(sample, "memUsedMib", "mem_used_mib", "memoryUsedMib", "memory_used_mib")
        or first_present(mem_block, "usedMib")
    )
    mem_total_mib = num(
        first_present(sample, "memTotalMib", "mem_total_mib", "memoryTotalMib", "memory_total_mib")
        or first_present(mem_block, "totalMib")
    )
    if mem_pct is None and mem_used_mib is not None and mem_total_mib and mem_total_mib > 0:
        mem_pct = (mem_used_mib / mem_total_mib) * 100.0

    return {
        "ts": first_present(sample, "timestamp", "ts", "time", "recordedAt", "recorded_at"),
        "cpu_pct": cpu_pct,
        "mem_pct": mem_pct,
        "mem_used_mib": mem_used_mib,
        "mem_total_mib": mem_total_mib,
        "gpu_pct": gpu_pct,
        "gpu_mem_pct": gpu_mem_pct,
        "gpu_mem_used_mib": gpu_mem_used_mib,
        "gpu_mem_total_mib": gpu_mem_total_mib,
    }


def collect_local_machine() -> dict[str, Any]:
    sys_name = platform.system()
    chip = platform.processor() or platform.machine()
    mem_bytes: int | None = None
    if sys_name == "Darwin":
        rc, out, _ = run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"], timeout_s=3.0)
        if rc == 0 and out.strip():
            chip = out.strip()
        rc, out, _ = run_cmd(["sysctl", "-n", "hw.memsize"], timeout_s=3.0)
        if rc == 0 and out.strip().isdigit():
            mem_bytes = int(out.strip())
    elif sys_name == "Linux":
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        mem_bytes = kb * 1024
                        break
        except OSError:
            pass

    load_avg = None
    try:
        la = os.getloadavg()
        load_avg = [round(x, 2) for x in la]
    except OSError:
        pass

    my_pid = os.getpid()
    procs: list[dict[str, Any]] = []
    rc, out, _ = run_cmd(["ps", "-eo", "pid=,pcpu=,pmem=,etime=,args="], timeout_s=4.0)
    if rc == 0:
        for line in out.splitlines():
            parts = line.strip().split(None, 4)
            if len(parts) < 5:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue
            if pid == my_pid:
                continue
            cmdline = parts[4]
            low = cmdline.lower()
            if "dashboard.py" in low:
                continue
            if any(k in low for k in LOCAL_PROC_KEYWORDS):
                procs.append(
                    {
                        "pid": pid,
                        "cpu_pct": parts[1],
                        "mem_pct": parts[2],
                        "elapsed": parts[3],
                        # Redact first, then cut, so a cut cannot hide a flag from the redactor.
                        "command": redact_cmdline(cmdline)[:220],
                    }
                )

    results: list[dict[str, Any]] = []
    if RESULTS_DIR.exists():
        for p in sorted(RESULTS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if p.is_file() and not p.name.startswith("."):
                st = p.stat()
                results.append(
                    {
                        "name": p.name,
                        "size_bytes": st.st_size,
                        "modified_utc": dt.datetime.fromtimestamp(st.st_mtime, tz=dt.timezone.utc).isoformat(),
                    }
                )

    return {
        "hostname": platform.node(),
        "os": f"{sys_name} {platform.release()}",
        "arch": platform.machine(),
        "chip": chip,
        "cpu_count": os.cpu_count(),
        "mem_gib": round(mem_bytes / (1024**3), 1) if mem_bytes else None,
        "load_avg": load_avg,
        "processes": procs,
        "result_files": results[:12],
    }


def collect_instabox_state(since: str) -> dict[str, Any]:
    instabox_bin = shutil.which("instabox")
    if not instabox_bin:
        return {
            "installed": False,
            "binary": None,
            "version": None,
            "authenticated": False,
            "auth_error": "instabox CLI not found in PATH",
            "user": None,
            "usage": None,
            "queue": [],
            "boxes": [],
        }

    _, ver_out, _ = run_cmd(["instabox", "version"], timeout_s=5.0)
    version = ver_out.strip() or None

    who = run_instabox_json(["whoami"], timeout_s=8.0)
    if not who["ok"]:
        err_msg = None
        if isinstance(who["data"], dict) and isinstance(who["data"].get("error"), dict):
            err_msg = who["data"]["error"].get("message")
        err_msg = err_msg or who["stderr"] or "not logged in"
        return {
            "installed": True,
            "binary": instabox_bin,
            "version": version,
            "authenticated": False,
            "auth_error": err_msg,
            "user": None,
            "usage": None,
            "queue": [],
            "boxes": [],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        f_ls = pool.submit(run_instabox_json, ["ls"])
        f_usage = pool.submit(run_instabox_json, ["usage"])
        f_queue = pool.submit(run_instabox_json, ["gpu", "queue"])
        ls_res = f_ls.result()
        usage_res = f_usage.result()
        queue_res = f_queue.result()

    raw_boxes = extract_list(ls_res["data"], ("machines", "sandboxes", "items"))
    queue_items = extract_list(queue_res["data"], ("queue", "requests", "items"))

    def inspect_box(box: dict[str, Any]) -> dict[str, Any]:
        name = str(first_present(box, "name", "id", default="unknown"))
        box_id = str(first_present(box, "id", "machineId", "name", default=name))
        state = str(first_present(box, "state", "status", default="unknown")).lower()
        gpu_raw = first_present(box, "gpu", "gpuType", "gpu_type")
        gpu_count = first_present(box, "gpuCount", "gpu_count")
        if isinstance(gpu_raw, dict):
            gpu_label = f"{gpu_raw.get('type', 'gpu')} x{gpu_raw.get('count', 1)}"
        elif gpu_raw:
            gpu_label = f"{gpu_raw} x{gpu_count}" if gpu_count else str(gpu_raw)
        else:
            gpu_label = None

        # `instabox metrics` never wakes a paused sandbox.
        m_res = run_instabox_json(["metrics", box_id, "--since", since], timeout_s=10.0)
        raw_samples = extract_list(m_res["data"], ("samples", "metrics", "points", "items"))
        samples = [normalize_metric_sample(s) for s in raw_samples if isinstance(s, dict)]

        procs: list[dict[str, Any]] = []
        disk_info: Any = None
        if state == "running":
            ps_res = run_instabox_json(["ps", box_id], timeout_s=10.0)
            if ps_res["ok"] and isinstance(ps_res["data"], list):
                procs = ps_res["data"][:20]
            disk_res = run_instabox_json(["disk", box_id], timeout_s=10.0)
            if disk_res["ok"]:
                disk_info = disk_res["data"]

        return {
            "id": box_id,
            "name": name,
            "state": state,
            "gpu": gpu_label,
            "vcpus": first_present(box, "vcpus", "vcpu"),
            "mem_mib": first_present(box, "memMib", "memoryMib", "mem_mib"),
            "auto_suspend": first_present(box, "autoSuspend", "auto_suspend", "autoSuspendSeconds"),
            "delete_after": first_present(box, "deleteAt", "deleteAfter", "delete_after"),
            "created_at": first_present(box, "createdAt", "created_at"),
            "template": first_present(box, "template", "templateId", "snapshot"),
            "metrics_ok": m_res["ok"],
            "metrics": samples,
            "latest_metric": samples[-1] if samples else None,
            "processes": procs,
            "disk": disk_info,
            "raw": box,
        }

    boxes: list[dict[str, Any]] = []
    if raw_boxes:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(raw_boxes))) as pool:
            boxes = list(pool.map(inspect_box, [b for b in raw_boxes if isinstance(b, dict)]))

    # Remote process lists and raw machine JSON can carry tokens too.
    return {
        "installed": True,
        "binary": instabox_bin,
        "version": version,
        "authenticated": True,
        "auth_error": None,
        "user": scrub_secrets(who["data"]),
        "usage": scrub_secrets(usage_res["data"]) if usage_res["ok"] else None,
        "queue": scrub_secrets(queue_items),
        "boxes": scrub_secrets(boxes),
    }


class StateCache:
    def __init__(self, since: str, ttl_s: float = 4.0) -> None:
        self.since = since
        self.ttl_s = ttl_s
        self._lock = threading.Lock()
        self._ts = 0.0
        self._payload: dict[str, Any] | None = None

    def get(self, force: bool = False) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            if not force and self._payload is not None and (now - self._ts) < self.ttl_s:
                return self._payload
        payload = {
            "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "since": self.since,
            "instabox": collect_instabox_state(self.since),
            "local": collect_local_machine(),
        }
        with self._lock:
            self._payload = payload
            self._ts = time.monotonic()
        return payload

    def invalidate(self) -> None:
        with self._lock:
            self._ts = 0.0

    def known_targets(self) -> set[str]:
        """Ids and names of the boxes in the last state the dashboard served."""
        with self._lock:
            payload = self._payload
        targets: set[str] = set()
        if not payload:
            return targets
        boxes = (payload.get("instabox") or {}).get("boxes") or []
        for box in boxes:
            if not isinstance(box, dict):
                continue
            for key in ("id", "name"):
                val = box.get(key)
                if isinstance(val, str) and val and val != "unknown":
                    targets.add(val)
        return targets


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>loopy GPU & Machine Tracker</title>
  <style>
    :root {
      --bg: #0c0f14;
      --panel: #141922;
      --panel-alt: #1a212d;
      --border: #263042;
      --text: #e6edf7;
      --muted: #8b99b0;
      --green: #3ddc97;
      --amber: #f5b942;
      --red: #f25f5c;
      --blue: #58a6ff;
      --purple: #b388ff;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 20px;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      font-size: 14px;
      line-height: 1.45;
    }
    .wrap { max-width: 1180px; margin: 0 auto; }
    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 18px;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--border);
    }
    h1 { margin: 0; font-size: 20px; font-weight: 650; letter-spacing: -0.01em; }
    .sub { color: var(--muted); font-size: 12px; margin-top: 2px; font-family: var(--mono); }
    .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    button, select {
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 10px;
      font-size: 12px;
      cursor: pointer;
    }
    button:hover { border-color: var(--blue); }
    button.danger { border-color: #6b2b2b; color: #ff9c9a; }
    button.danger:hover { background: #3b1719; border-color: var(--red); }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      font-family: var(--mono);
      border: 1px solid var(--border);
      background: var(--panel-alt);
    }
    .dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }
    .dot.green { background: var(--green); }
    .dot.amber { background: var(--amber); }
    .dot.red { background: var(--red); }
    .dot.blue { background: var(--blue); }
    .dot.gray { background: var(--muted); }
    .summary-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 12px;
      margin-bottom: 20px;
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
    }
    .card-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
    .card-val { font-size: 22px; font-weight: 650; margin-top: 4px; font-family: var(--mono); }
    .card-sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
    .section-title {
      font-size: 13px;
      font-weight: 650;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      margin: 22px 0 10px;
    }
    .banner {
      background: #1d1a11;
      border: 1px solid #59461a;
      color: #f6d58e;
      border-radius: 8px;
      padding: 12px 14px;
      margin-bottom: 16px;
      font-size: 13px;
    }
    .banner code {
      background: rgba(255,255,255,0.08);
      padding: 2px 6px;
      border-radius: 4px;
      font-family: var(--mono);
    }
    .box-grid { display: grid; grid-template-columns: 1fr; gap: 14px; }
    .box-head {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 12px;
    }
    .box-name { font-size: 16px; font-weight: 650; font-family: var(--mono); }
    .meta-row { display: flex; flex-wrap: wrap; gap: 12px; color: var(--muted); font-size: 12px; font-family: var(--mono); margin-bottom: 12px; }
    .metrics-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }
    .metric-box {
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
    }
    .metric-top { display: flex; justify-content: space-between; align-items: baseline; font-size: 12px; }
    .metric-num { font-family: var(--mono); font-weight: 650; font-size: 15px; }
    .bar { height: 6px; background: #0c0f14; border-radius: 999px; overflow: hidden; margin: 7px 0 8px; }
    .bar > span { display: block; height: 100%; border-radius: 999px; }
    svg.spark { width: 100%; height: 34px; display: block; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; font-family: var(--mono); }
    th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; }
    td.cmd { max-width: 520px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    details { margin-top: 10px; }
    summary { cursor: pointer; color: var(--muted); font-size: 12px; }
    pre {
      background: #090b0f;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 10px;
      overflow-x: auto;
      font-size: 11px;
      font-family: var(--mono);
      color: #b7c4d9;
    }
    .two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 14px; }
    .empty { color: var(--muted); font-style: italic; padding: 8px 0; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>loopy GPU &amp; Machine Tracker</h1>
        <div class="sub" id="subtitle">Loading status...</div>
      </div>
      <div class="controls">
        <span class="pill" id="auth-pill"><span class="dot gray"></span>checking</span>
        <select id="interval-sel" title="Auto-refresh interval">
          <option value="10">Refresh: 10s</option>
          <option value="15" selected>Refresh: 15s</option>
          <option value="30">Refresh: 30s</option>
          <option value="0">Refresh: Paused</option>
        </select>
        <button id="refresh-btn">Refresh now</button>
      </div>
    </header>

    <div id="auth-banner"></div>

    <div class="summary-grid" id="summary-grid"></div>

    <div class="section-title">Instabox Machines</div>
    <div class="box-grid" id="boxes-container"></div>

    <div class="section-title">GPU Queue</div>
    <div class="card" id="queue-container"></div>

    <div class="section-title">Local Machine</div>
    <div class="two-col" id="local-container"></div>
  </div>

  <script>
    let timer = null;

    function esc(v) {
      return String(v ?? "").replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    }

    function fmtPct(v) {
      return (typeof v === "number" && Number.isFinite(v)) ? v.toFixed(1) + "%" : "N/A";
    }

    function stateDot(st) {
      if (st === "running") return "green";
      if (st === "paused" || st === "suspended" || st === "starting" || st === "queued") return "amber";
      if (st === "error" || st === "failed") return "red";
      return "gray";
    }

    function sparkline(values, color) {
      const nums = values.filter(v => typeof v === "number" && Number.isFinite(v));
      if (nums.length < 2) {
        return `<svg class="spark" viewBox="0 0 200 34"><line x1="0" y1="30" x2="200" y2="30" stroke="#263042" stroke-width="1"/></svg>`;
      }
      const w = 200, h = 34, pad = 2;
      const maxV = Math.max(100, ...nums);
      const pts = nums.map((v, i) => {
        const x = (i / (nums.length - 1)) * w;
        const y = h - pad - (Math.max(0, Math.min(maxV, v)) / maxV) * (h - pad * 2);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      }).join(" ");
      return `<svg class="spark" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
        <polyline fill="none" stroke="${color}" stroke-width="1.8" points="${pts}" />
      </svg>`;
    }

    function metricCard(label, latest, series, color, sub) {
      const pct = (typeof latest === "number" && Number.isFinite(latest)) ? Math.max(0, Math.min(100, latest)) : 0;
      return `<div class="metric-box">
        <div class="metric-top"><span>${esc(label)}</span><span class="metric-num">${fmtPct(latest)}</span></div>
        <div class="bar"><span style="width:${pct.toFixed(1)}%; background:${color}"></span></div>
        ${sparkline(series, color)}
        ${sub ? `<div class="sub">${esc(sub)}</div>` : ""}
      </div>`;
    }

    async function stopBox(boxId, boxName) {
      if (!confirm(`Stop Instabox machine "${boxName}"? Running processes will terminate.`)) return;
      const res = await fetch("/api/stop", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({target: boxId})
      });
      const data = await res.json();
      if (!data.ok) {
        alert("Stop failed: " + (data.stderr || data.error || "unknown error"));
      }
      await loadState(true);
    }

    function render(data) {
      const ib = data.instabox || {};
      const loc = data.local || {};
      const updated = new Date(data.updated_at_utc).toLocaleTimeString();
      document.getElementById("subtitle").textContent =
        `CLI: ${ib.version || "not installed"} | Window: ${data.since} | Updated: ${updated} | Read-only polling (never wakes paused boxes)`;

      const pill = document.getElementById("auth-pill");
      const banner = document.getElementById("auth-banner");
      if (!ib.installed) {
        pill.innerHTML = `<span class="dot red"></span>CLI missing`;
        banner.innerHTML = `<div class="banner">Instabox CLI is not in PATH. Install it with <code>npm install -g instabox</code> then run <code>instabox login</code>.</div>`;
      } else if (!ib.authenticated) {
        pill.innerHTML = `<span class="dot amber"></span>not logged in`;
        banner.innerHTML = `<div class="banner">Instabox CLI is installed (${esc(ib.version)}), but not logged in yet. Run <code>instabox login</code> in your terminal or export <code>INSTABOX_API_KEY=ibk_...</code>, then click Refresh.</div>`;
      } else {
        const uname = (ib.user && (ib.user.email || ib.user.username || ib.user.name)) || "authenticated";
        pill.innerHTML = `<span class="dot green"></span>${esc(uname)}`;
        banner.innerHTML = "";
      }

      const boxes = ib.boxes || [];
      const running = boxes.filter(b => b.state === "running").length;
      const usage = ib.usage || {};
      const costObj = usage.cost || {};
      const monthUsd = costObj.costUSD ?? costObj.monthUsd ?? costObj.thisMonthUsd ?? costObj.totalUsd ?? costObj.usd;
      const creditUsd = costObj.remainingUSD ?? costObj.creditsUSD ?? costObj.creditBalanceUsd ?? usage.creditBalanceUsd ?? costObj.creditsUsd;
      const tier = (usage.org && usage.org.tier) || usage.tier || "—";

      document.getElementById("summary-grid").innerHTML = `
        <div class="card">
          <div class="card-label">Instabox Machines</div>
          <div class="card-val">${running} / ${boxes.length}</div>
          <div class="card-sub">${running} running · ${boxes.length - running} idle/stopped</div>
        </div>
        <div class="card">
          <div class="card-label">Monthly Cost / Plan</div>
          <div class="card-val">${monthUsd != null ? "$" + Number(monthUsd).toFixed(2) : "—"}</div>
          <div class="card-sub">Tier: ${esc(tier)}${creditUsd != null ? " · Credits: $" + Number(creditUsd).toFixed(2) : ""}</div>
        </div>
        <div class="card">
          <div class="card-label">GPU Queue</div>
          <div class="card-val">${(ib.queue || []).length}</div>
          <div class="card-sub">Pending GPU reservations</div>
        </div>
        <div class="card">
          <div class="card-label">Local Inference Procs</div>
          <div class="card-val">${(loc.processes || []).length}</div>
          <div class="card-sub">${esc(loc.chip || loc.arch)} · ${loc.mem_gib ? loc.mem_gib + " GiB RAM" : ""}</div>
        </div>
      `;

      const boxesEl = document.getElementById("boxes-container");
      if (!ib.authenticated) {
        boxesEl.innerHTML = `<div class="card empty">Sign in with <code>instabox login</code> to view remote GPU machines and live metrics.</div>`;
      } else if (boxes.length === 0) {
        boxesEl.innerHTML = `<div class="card empty">No Instabox sandboxes exist ($0 active GPU spend).</div>`;
      } else {
        boxesEl.innerHTML = boxes.map(b => {
          const lm = b.latest_metric || {};
          const ms = b.metrics || [];
          const gpuSub = (lm.gpu_mem_used_mib != null && lm.gpu_mem_total_mib != null)
            ? `${(lm.gpu_mem_used_mib/1024).toFixed(1)} / ${(lm.gpu_mem_total_mib/1024).toFixed(1)} GiB`
            : "";
          const memSub = (lm.mem_used_mib != null && lm.mem_total_mib != null)
            ? `${(lm.mem_used_mib/1024).toFixed(1)} / ${(lm.mem_total_mib/1024).toFixed(1)} GiB`
            : "";
          const procsHtml = (b.processes && b.processes.length)
            ? `<table><thead><tr><th>PID</th><th>CPU%</th><th>MEM%</th><th>Command</th></tr></thead><tbody>` +
              b.processes.slice(0, 10).map(p =>
                `<tr><td>${esc(p.pid)}</td><td>${esc(p.cpuPercent ?? p.cpu_percent)}</td><td>${esc(p.memPercent ?? p.mem_percent)}</td><td class="cmd">${esc(p.command)}</td></tr>`
              ).join("") + `</tbody></table>`
            : `<div class="empty">${b.state === "running" ? "No non-kernel user processes reported." : "Sandbox not running (processes not polled to keep it asleep)."}</div>`;

          return `<div class="card">
            <div class="box-head">
              <div>
                <span class="box-name">${esc(b.name)}</span>
                <span class="pill" style="margin-left:8px"><span class="dot ${stateDot(b.state)}"></span>${esc(b.state)}</span>
                ${b.gpu ? `<span class="pill" style="margin-left:6px"><span class="dot purple"></span>${esc(b.gpu)}</span>` : ""}
              </div>
              <div>
                ${b.state === "running" ? `<button class="danger" data-stop-id="${esc(b.id)}" data-stop-name="${esc(b.name)}">Stop box</button>` : ""}
              </div>
            </div>
            <div class="meta-row">
              <span>id: ${esc(b.id)}</span>
              ${b.vcpus != null ? `<span>vCPUs: ${esc(b.vcpus)}</span>` : ""}
              ${b.mem_mib != null ? `<span>RAM: ${(b.mem_mib/1024).toFixed(1)} GiB</span>` : ""}
              ${b.auto_suspend != null ? `<span>auto-suspend: ${esc(b.auto_suspend)}</span>` : ""}
              ${b.delete_after != null ? `<span>delete-after: ${esc(b.delete_after)}</span>` : ""}
            </div>
            <div class="metrics-grid">
              ${metricCard("GPU Compute", lm.gpu_pct, ms.map(x => x.gpu_pct), "var(--purple)", "")}
              ${metricCard("GPU VRAM", lm.gpu_mem_pct, ms.map(x => x.gpu_mem_pct), "var(--blue)", gpuSub)}
              ${metricCard("CPU", lm.cpu_pct, ms.map(x => x.cpu_pct), "var(--green)", "")}
              ${metricCard("System RAM", lm.mem_pct, ms.map(x => x.mem_pct), "var(--amber)", memSub)}
            </div>
            ${procsHtml}
            <details><summary>Raw machine &amp; disk JSON</summary><pre>${esc(JSON.stringify({machine: b.raw, disk: b.disk}, null, 2))}</pre></details>
          </div>`;
        }).join("");
      }

      const qEl = document.getElementById("queue-container");
      const q = ib.queue || [];
      if (q.length === 0) {
        qEl.innerHTML = `<div class="empty">No active GPU queue requests.</div>`;
      } else {
        qEl.innerHTML = `<pre>${esc(JSON.stringify(q, null, 2))}</pre>`;
      }

      const localProcs = (loc.processes || []).length
        ? `<table><thead><tr><th>PID</th><th>CPU%</th><th>MEM%</th><th>Elapsed</th><th>Command</th></tr></thead><tbody>` +
          loc.processes.map(p =>
            `<tr><td>${esc(p.pid)}</td><td>${esc(p.cpu_pct)}</td><td>${esc(p.mem_pct)}</td><td>${esc(p.elapsed)}</td><td class="cmd">${esc(p.command)}</td></tr>`
          ).join("") + `</tbody></table>`
        : `<div class="empty">No local loopy or llama.cpp processes running.</div>`;

      const resFiles = (loc.result_files || []).length
        ? `<table><thead><tr><th>File</th><th>Size</th><th>Modified (UTC)</th></tr></thead><tbody>` +
          loc.result_files.map(f =>
            `<tr><td>${esc(f.name)}</td><td>${(f.size_bytes / 1024).toFixed(1)} KB</td><td>${esc(f.modified_utc.replace("T", " ").slice(0, 19))}</td></tr>`
          ).join("") + `</tbody></table>`
        : `<div class="empty">No files in bench/results yet.</div>`;

      document.getElementById("local-container").innerHTML = `
        <div class="card">
          <div class="card-label">Host Hardware &amp; Processes</div>
          <div class="meta-row" style="margin-top:8px">
            <span>host: ${esc(loc.hostname)}</span>
            <span>os: ${esc(loc.os)}</span>
            <span>chip: ${esc(loc.chip)}</span>
            ${loc.load_avg ? `<span>load: ${esc(loc.load_avg.join(" / "))}</span>` : ""}
          </div>
          ${localProcs}
        </div>
        <div class="card">
          <div class="card-label">Saved Benchmark Artifacts (bench/results)</div>
          <div style="margin-top:8px">${resFiles}</div>
        </div>
      `;
    }

    async function loadState(force = false) {
      try {
        const res = await fetch(force ? "/api/state?force=1" : "/api/state");
        const data = await res.json();
        render(data);
      } catch (err) {
        document.getElementById("subtitle").textContent = "Dashboard error: " + err;
      }
    }

    function scheduleRefresh() {
      if (timer) clearInterval(timer);
      const sec = Number(document.getElementById("interval-sel").value);
      if (sec > 0) {
        timer = setInterval(() => {
          if (!document.hidden) loadState(false);
        }, sec * 1000);
      }
    }

    document.getElementById("refresh-btn").addEventListener("click", () => loadState(true));
    // Box ids and names are read from data attributes, so they never run as script.
    document.getElementById("boxes-container").addEventListener("click", (ev) => {
      const btn = ev.target.closest("button[data-stop-id]");
      if (btn) stopBox(btn.dataset.stopId, btn.dataset.stopName);
    });
    document.getElementById("interval-sel").addEventListener("change", scheduleRefresh);

    loadState(false);
    scheduleRefresh();
  </script>
</body>
</html>
"""


def make_handler(cache: StateCache, host_policy: HostPolicy | None = None) -> type[BaseHTTPRequestHandler]:
    policy = host_policy or HostPolicy("127.0.0.1")
    json_type = "application/json; charset=utf-8"

    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _send_error_json(self, status: int, message: str) -> None:
            self._send(status, json_type, json.dumps({"ok": False, "error": message}).encode("utf-8"))

        def _host_ok(self) -> bool:
            """Refuse requests whose Host header is not one of this server's names."""
            if policy.allows(self.headers.get("Host")):
                return True
            self._send_error_json(
                HTTPStatus.FORBIDDEN,
                "host not allowed; open the dashboard by the address it was started on, or pass --allowed-host",
            )
            return False

        def do_HEAD(self) -> None:
            if not self._host_ok():
                return
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
            elif parsed.path == "/api/state":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", json_type)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
            else:
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()

        def do_GET(self) -> None:
            if not self._host_ok():
                return
            parsed = urlparse(self.path)
            if parsed.path == "/" or parsed.path == "/index.html":
                self._send(HTTPStatus.OK, "text/html; charset=utf-8", DASHBOARD_HTML.encode("utf-8"))
                return
            if parsed.path == "/api/state":
                qs = parse_qs(parsed.query)
                force = qs.get("force", ["0"])[0] in ("1", "true", "yes")
                state = cache.get(force=force)
                self._send(
                    HTTPStatus.OK,
                    json_type,
                    json.dumps(state).encode("utf-8"),
                )
                return
            self._send(HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", b"Not Found")

        def do_POST(self) -> None:
            # Stop is the only request that changes anything, so every check
            # below must pass before the command runs.
            if not self._host_ok():
                return
            parsed = urlparse(self.path)
            if parsed.path != "/api/stop":
                self._send_error_json(HTTPStatus.NOT_FOUND, "not found")
                return
            # Only the dashboard's own page may ask for a stop.
            if not origin_allowed(self.headers.get("Origin"), self.headers.get("Host")):
                self._send_error_json(HTTPStatus.FORBIDDEN, "cross-origin request refused")
                return
            fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if fetch_site and fetch_site not in ("same-origin", "none"):
                self._send_error_json(HTTPStatus.FORBIDDEN, "cross-origin request refused")
                return
            # A plain HTML form cannot send this content type, and a script on
            # another site needs a CORS preflight for it, which this server never answers.
            if not is_json_content_type(self.headers.get("Content-Type")):
                self._send_error_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "content type must be application/json")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "invalid content length")
                return
            if length < 0 or length > 4096:
                self._send_error_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request body too large")
                return
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_error_json(HTTPStatus.BAD_REQUEST, "invalid json")
                return
            target = body.get("target") if isinstance(body, dict) else None
            if not isinstance(target, str):
                self._send_error_json(HTTPStatus.BAD_REQUEST, "invalid target")
                return
            target = target.strip()
            # A leading dash would be read as an option by the CLI.
            if not SAFE_TARGET_RE.match(target) or target.startswith("-"):
                self._send_error_json(HTTPStatus.BAD_REQUEST, "invalid target")
                return
            # Only stop boxes this dashboard listed in its last state.
            if target not in cache.known_targets():
                self._send_error_json(HTTPStatus.NOT_FOUND, "unknown target; refresh the dashboard and try again")
                return
            # run_cmd passes an argument list and never uses a shell.
            rc, out, err = run_cmd(["instabox", "stop", target], timeout_s=30.0)
            cache.invalidate()
            resp = {
                "ok": rc == 0,
                "rc": rc,
                "stdout": redact_cmdline(out.strip()),
                "stderr": redact_cmdline(err.strip()),
            }
            self._send(HTTPStatus.OK, json_type, json.dumps(resp).encode("utf-8"))

    return DashboardHandler


class DualStackHTTPServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6

    def server_bind(self) -> None:
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()


def is_loopback_bind(host: str) -> bool:
    name = _norm_host(host)
    if name == "localhost":
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def dashboard_url(host: str, port: int) -> str:
    """The URL to open for a given bind address."""
    name = _norm_host(host)
    try:
        ip = ipaddress.ip_address(name)
    except ValueError:
        return f"http://{name}:{port}"
    if ip.is_unspecified:
        return f"http://127.0.0.1:{port}"
    if ip.version == 6:
        return f"http://[{ip}]:{port}"
    return f"http://{ip}:{port}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Local dashboard for tracking Instabox GPUs and loopy runs.")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address (default: 127.0.0.1, this machine only). The dashboard has no login, "
        "so bind another address such as 0.0.0.0 or :: only on a network you trust.",
    )
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        metavar="NAME",
        help="Extra host name the server accepts in the Host header, for example a DNS name "
        "that points at this machine. Repeat for more names.",
    )
    parser.add_argument("--port", type=int, default=8787, help="Port to listen on (default: 8787)")
    parser.add_argument("--since", default="1h", help="Metrics history window for instabox metrics (default: 1h)")
    parser.add_argument("--open", action="store_true", help="Open the dashboard in the default browser")
    parser.add_argument("--once", action="store_true", help="Print one JSON snapshot to stdout and exit")
    args = parser.parse_args()

    cache = StateCache(since=args.since)
    if args.once:
        print(json.dumps(cache.get(force=True), indent=2))
        return 0

    policy = HostPolicy(args.host, args.allowed_host)
    handler = make_handler(cache, policy)
    if ":" in args.host:
        server: ThreadingHTTPServer = DualStackHTTPServer((args.host, args.port), handler)
    else:
        server = ThreadingHTTPServer((args.host, args.port), handler)
    url = dashboard_url(args.host, args.port)
    print(f"loopy tracker dashboard listening on {url} (bind {args.host}:{args.port}, Ctrl-C to stop)", flush=True)
    if not is_loopback_bind(args.host):
        print(
            "warning: the dashboard has no login. Anyone who can reach this port can see "
            "process lists and stop running boxes.",
            file=sys.stderr,
            flush=True,
        )
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
