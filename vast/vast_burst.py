#!/usr/bin/env python3
"""Reusable Vast.ai burst runner for Windmill lab jobs (pure Python 3 stdlib).

Lifecycle:
  1. Load Vast API key from ~/.config/vast/api_key (or VAST_API_KEY env var).
  2. Read machine config JSON (either pinned `offer_id` or marketplace `search` filter).
  3. If --dry-run (default): query matching offers, validate local inputs/job script,
     print estimated cost & plan, and exit 0 WITHOUT renting anything.
  4. Otherwise: rent instance (or attach to --attach-instance-id), wait for running + SSH,
     upload inputs + job script, execute remote job while streaming logs and periodically
     rsyncing /workspace/results/ back to --pull-dir.
  5. Always in `finally` (including on SIGTERM/SIGINT cancel or max-hours timeout):
     perform a final best-effort rsync pull and destroy the instance (when --destroy-on-exit).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

API_BASE = "https://console.vast.ai/api/v0"
DEFAULT_SSH_KEY = os.path.expanduser("~/.ssh/id_ed25519_vast")
DEFAULT_API_KEY_FILE = os.path.expanduser("~/.config/vast/api_key")


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [vast-burst] {msg}", flush=True)


def load_api_key(key_file: str = DEFAULT_API_KEY_FILE) -> str:
    env_k = os.environ.get("VAST_API_KEY", "").strip()
    if env_k:
        return env_k
    p = pathlib.Path(os.path.expanduser(key_file))
    if p.exists():
        k = p.read_text().strip().splitlines()[0].strip()
        if k:
            return k
    return ""


class VastClient:
    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise RuntimeError(
                f"Vast API key not found. Put your key (chmod 600) in {DEFAULT_API_KEY_FILE} "
                "or set VAST_API_KEY."
            )
        self._key = api_key

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None, timeout: int = 45) -> Any:
        url = f"{API_BASE}{path}"
        headers = {
            "Authorization": f"Bearer {self._key}",
            "Accept": "application/json",
            "User-Agent": "lab-vast-burst/1.0",
        }
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace").strip()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"Vast API {method} {path} -> HTTP {e.code}: {detail}") from None

    def search_offers(self, search: dict[str, Any], limit: int = 10) -> list[dict[str, Any]]:
        q: dict[str, Any] = {
            "rentable": {"eq": True},
            "rented": {"eq": False},
            "type": search.get("type", "on-demand"),
            "order": [["dph_total", "asc"]],
            "limit": limit,
        }
        if search.get("verified", True):
            q["verified"] = {"eq": True}
        if "gpu_name" in search:
            q["gpu_name"] = {"eq": search["gpu_name"]}
        if "num_gpus" in search:
            q["num_gpus"] = {"eq": int(search["num_gpus"])}
        if "min_cuda" in search:
            q["cuda_max_good"] = {"gte": float(search["min_cuda"])}
        if "min_disk_gb" in search:
            q["disk_space"] = {"gte": float(search["min_disk_gb"])}
        if "min_inet_down_mbps" in search:
            q["inet_down"] = {"gte": float(search["min_inet_down_mbps"])}
        if "min_inet_up_mbps" in search:
            q["inet_up"] = {"gte": float(search["min_inet_up_mbps"])}
        if "min_reliability" in search:
            q["reliability"] = {"gte": float(search["min_reliability"])}
        if "max_dph" in search:
            q["dph_total"] = {"lte": float(search["max_dph"])}
        if "min_cpu_cores" in search:
            q["cpu_cores_effective"] = {"gte": float(search["min_cpu_cores"])}
        if "min_cpu_ram_gb" in search:
            q["cpu_ram"] = {"gte": float(search["min_cpu_ram_gb"]) * 1024.0}
        if "offer_id" in search:
            q["id"] = {"eq": int(search["offer_id"])}

        # Vast API supports POST /bundles/ (preferred) with GET fallback
        try:
            res = self._req("POST", "/bundles/", q)
        except RuntimeError:
            qs = urllib.parse.urlencode({"q": json.dumps(q)})
            res = self._req("GET", f"/bundles/?{qs}")
        offers = res.get("offers", res) if isinstance(res, dict) else res
        if not isinstance(offers, list):
            return []
        excl_hosts = set(int(x) for x in search.get("exclude_host_ids", []))
        if excl_hosts:
            offers = [o for o in offers if int(o.get("host_id") or 0) not in excl_hosts]
        return offers

    def create_instance(self, offer_id: int, payload: dict[str, Any]) -> int:
        res = self._req("PUT", f"/asks/{offer_id}/", payload)
        inst_id = res.get("new_contract") or res.get("instance_id") or res.get("id")
        if not inst_id:
            raise RuntimeError(f"Unexpected create_instance response: {res}")
        return int(inst_id)

    def get_instance(self, instance_id: int) -> dict[str, Any]:
        res = self._req("GET", f"/instances/{instance_id}/")
        if isinstance(res, dict) and "instances" in res:
            inst = res["instances"]
            if isinstance(inst, dict):
                return inst
            if isinstance(inst, list) and inst:
                return inst[0]
        return res if isinstance(res, dict) else {}

    def destroy_instance(self, instance_id: int) -> dict[str, Any]:
        return self._req("DELETE", f"/instances/{instance_id}/")


def fmt_offer(o: dict[str, Any]) -> str:
    oid = o.get("id")
    ngpu = o.get("num_gpus")
    gname = o.get("gpu_name")
    dph = o.get("dph_total", o.get("dph_base", 0.0))
    cuda = o.get("cuda_max_good", "?")
    rel = o.get("reliability", o.get("reliability2", 0.0))
    down = o.get("inet_down", 0.0)
    up = o.get("inet_up", 0.0)
    geo = o.get("geolocation", "?")
    disk = o.get("disk_space", 0.0)
    return (
        f"offer={oid} | {ngpu}x {gname} | ${dph:.3f}/hr | CUDA<={cuda} | "
        f"rel={100*float(rel):.1f}% | net={down:.0f}/{up:.0f}Mbps | disk={disk:.0f}GB | {geo}"
    )


def ssh_base_args(ssh_key: str, ssh_port: int) -> list[str]:
    return [
        "-i", ssh_key,
        "-p", str(ssh_port),
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "Compression=no",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=6",
        "-o", "ConnectTimeout=30",
    ]


def rsync_cmd(ssh_key: str, ssh_port: int) -> str:
    opts = " ".join(shlex.quote(x) for x in ssh_base_args(ssh_key, ssh_port))
    return f"ssh {opts}"


def _ssh_candidates(inst: dict[str, Any]) -> list[tuple[str, int, str]]:
    """Return ordered (host, port, kind) SSH endpoints: direct mapped port 22 first, then Vast proxy."""
    out: list[tuple[str, int, str]] = []
    pub_ip = str(inst.get("public_ipaddr") or "").strip()
    ports = inst.get("ports") or {}
    if pub_ip and isinstance(ports, dict):
        p22 = ports.get("22/tcp") or []
        if isinstance(p22, list):
            for entry in p22:
                hp = int((entry or {}).get("HostPort") or 0)
                if hp > 0:
                    out.append((pub_ip, hp, "direct"))
                    break
    ssh_host = str(inst.get("ssh_host") or "").strip()
    ssh_port = int(inst.get("ssh_port") or 0)
    if ssh_host and ssh_port > 0:
        out.append((ssh_host, ssh_port, "proxy"))
    return out


def wait_for_running_and_ssh(
    client: VastClient,
    instance_id: int,
    ssh_key: str,
    pull_timeout_s: int = 900,
    ssh_timeout_s: int = 240,
) -> tuple[str, int, dict[str, Any]]:
    t0 = time.time()
    t_running: float | None = None
    last_status = None
    last_cands = ""
    inst: dict[str, Any] = {}

    while time.time() - t0 < pull_timeout_s:
        inst = client.get_instance(instance_id)
        status = inst.get("actual_status") or inst.get("cur_state") or "unknown"
        cands = _ssh_candidates(inst)
        cands_str = ", ".join(f"{k}:{h}:{p}" for h, p, k in cands)
        if status != last_status or cands_str != last_cands:
            log(f"instance {instance_id}: status={status} endpoints=[{cands_str}]")
            last_status = status
            last_cands = cands_str
            if status == "running":
                if t_running is None:
                    t_running = time.time()
            else:
                t_running = None
        if status == "running" and cands:
            for host, port, kind in cands:
                try:
                    probe = subprocess.run(
                        ["ssh", *ssh_base_args(ssh_key, port), f"root@{host}", "echo READY"],
                        capture_output=True, text=True, timeout=45,
                    )
                except subprocess.TimeoutExpired:
                    continue
                if probe.returncode == 0 and "READY" in probe.stdout:
                    log(f"SSH ready ({kind}) on root@{host}:{port} ({time.time() - t0:.0f}s)")
                    return host, port, inst
            if t_running is not None and (time.time() - t_running) > ssh_timeout_s:
                raise RuntimeError(
                    f"Instance {instance_id} stayed running without SSH for {ssh_timeout_s}s "
                    f"(endpoints=[{cands_str}])"
                )
        time.sleep(10)

    raise RuntimeError(
        f"Timed out waiting for instance {instance_id} SSH after {pull_timeout_s}s "
        f"(last status={last_status}, endpoints=[{last_cands}])"
    )


def pull_results(ssh_key: str, ssh_host: str, ssh_port: int, remote_dir: str, pull_dir: str) -> bool:
    pathlib.Path(pull_dir).mkdir(parents=True, exist_ok=True)
    cmd = [
        "rsync", "-az", "--partial",
        "-e", rsync_cmd(ssh_key, ssh_port),
        f"root@{ssh_host}:{remote_dir.rstrip('/')}/",
        f"{pull_dir.rstrip('/')}/",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        log(f"WARN: rsync pull rc={r.returncode}: {r.stderr.strip()[:240]}")
        return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Reusable Windmill Vast.ai burst runner")
    ap.add_argument("--machine-json", required=True, help="Path to machine spec JSON")
    ap.add_argument("--job-script", required=True, help="Local bash script to run as /workspace/job.sh")
    ap.add_argument("--pull-dir", required=True, help="Local directory to sync /workspace/results/ into")
    ap.add_argument("--upload", action="append", default=[], help="Local file/dir to rsync to /workspace/in/ (repeatable)")
    ap.add_argument("--offer-id", type=int, default=0, help="Pin exact Vast offer ID (overrides machine JSON)")
    ap.add_argument("--attach-instance-id", type=int, default=0, help="Attach to existing Vast instance ID instead of renting")
    ap.add_argument("--max-hours", type=float, default=32.0, help="Hard billing/runtime ceiling in hours")
    ap.add_argument("--sync-interval-s", type=int, default=300, help="Seconds between periodic result rsync pulls")
    ap.add_argument("--ssh-key", default=DEFAULT_SSH_KEY, help="Path to no-password SSH private key")
    ap.add_argument("--api-key-file", default=DEFAULT_API_KEY_FILE, help="Path to Vast API key file")
    ap.add_argument("--destroy-on-exit", action="store_true", default=True)
    ap.add_argument("--no-destroy-on-exit", dest="destroy_on_exit", action="store_false")
    ap.add_argument("--dry-run", action="store_true", default=False, help="Validate & query offers without renting")
    ap.add_argument("--meta-out", default="", help="Optional JSON path to write structured run metadata")
    args = ap.parse_args()

    machine_path = pathlib.Path(os.path.expanduser(args.machine_json))
    job_path = pathlib.Path(os.path.expanduser(args.job_script))
    ssh_key = os.path.expanduser(args.ssh_key)

    if not machine_path.exists():
        raise SystemExit(f"ERROR: machine JSON not found: {machine_path}")
    if not job_path.exists():
        raise SystemExit(f"ERROR: job script not found: {job_path}")
    if not pathlib.Path(ssh_key).exists():
        raise SystemExit(f"ERROR: SSH key not found: {ssh_key}")

    cfg = json.loads(machine_path.read_text())
    upload_list = list(cfg.get("upload_paths", [])) + list(args.upload)
    for u in upload_list:
        up = pathlib.Path(os.path.expanduser(u))
        if not up.exists():
            raise SystemExit(f"ERROR: upload path missing: {up}")

    image = cfg.get("image", "nvidia/cuda:12.8.1-devel-ubuntu24.04")
    disk_gb = int(cfg.get("disk_gb", 120))
    label = cfg.get("label", f"lab-{job_path.stem}")
    remote_in = cfg.get("remote_in_dir", "/workspace/in")
    remote_res = cfg.get("remote_results_dir", "/workspace/results")
    env_map = dict(cfg.get("env", {}))

    api_key = load_api_key(args.api_key_file)
    meta: dict[str, Any] = {
        "dry_run": args.dry_run,
        "machine_json": str(machine_path),
        "job_script": str(job_path),
        "pull_dir": args.pull_dir,
        "image": image,
        "disk_gb": disk_gb,
        "max_hours": args.max_hours,
        "destroy_on_exit": args.destroy_on_exit,
    }

    if args.dry_run:
        log("=== DRY RUN (no instance will be rented or billed) ===")
        log(f"machine_json : {machine_path}")
        log(f"job_script   : {job_path} ({job_path.stat().st_size} bytes)")
        log(f"image / disk : {image} / {disk_gb} GB")
        log(f"pull_dir     : {args.pull_dir}")
        log(f"upload_paths : {len(upload_list)} item(s)")
        for u in upload_list:
            log(f"  - {u}")
        log(f"ssh_key      : {ssh_key} (OK)")

        if not api_key:
            log(f"WARN: No Vast API key found at {args.api_key_file}; skipping live offer query.")
            log("To enable live queries & bursting, save your Vast API key (chmod 600) to ~/.config/vast/api_key")
        else:
            client = VastClient(api_key)
            search = dict(cfg.get("search", {}))
            pinned = args.offer_id or int(cfg.get("offer_id", 0) or 0)
            if pinned > 0:
                search = {"offer_id": pinned, "verified": False}
            offers = client.search_offers(search, limit=8)
            log(f"Live Vast API query returned {len(offers)} matching offer(s):")
            for idx, o in enumerate(offers[:5]):
                dph = float(o.get("dph_total", 0.0))
                log(f"  [{idx+1}] {fmt_offer(o)} | max_cap({args.max_hours:.0f}h)=${dph*args.max_hours:.2f}")
            meta["matched_offers"] = len(offers)
            if offers:
                meta["top_offer"] = {
                    "id": offers[0].get("id"),
                    "gpu_name": offers[0].get("gpu_name"),
                    "num_gpus": offers[0].get("num_gpus"),
                    "dph_total": offers[0].get("dph_total"),
                }

        if args.meta_out:
            pathlib.Path(args.meta_out).write_text(json.dumps(meta, indent=2) + "\n")
        log("Dry run complete.")
        return 0

    # Live execution path
    client = VastClient(api_key)
    instance_id: int | None = None
    created_by_us = False
    ssh_host = ""
    ssh_port = 0
    ssh_ready = False
    dph_total = 0.0
    t_start = time.time()
    stop_event = threading.Event()
    remote_proc: subprocess.Popen[str] | None = None

    def _handle_sig(signum: int, _frame: Any) -> None:
        log(f"Received signal {signum}; interrupting immediately for pull + destroy...")
        stop_event.set()
        if remote_proc and remote_proc.poll() is None:
            try:
                remote_proc.terminate()
            except Exception:
                pass
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    rc = 1
    try:
        if args.attach_instance_id > 0:
            instance_id = args.attach_instance_id
            log(f"Attaching to existing instance {instance_id}...")
        else:
            pinned = args.offer_id or int(cfg.get("offer_id", 0) or 0)
            if pinned > 0:
                chosen_id = pinned
                offers = client.search_offers({"offer_id": pinned, "verified": False}, limit=1)
                if offers:
                    log(f"Pinned offer: {fmt_offer(offers[0])}")
                    dph_total = float(offers[0].get("dph_total", 0.0))
            else:
                offers = client.search_offers(dict(cfg.get("search", {})), limit=8)
                if not offers:
                    raise RuntimeError(f"No Vast offers matched search spec: {cfg.get('search')}")
                chosen = offers[0]
                chosen_id = int(chosen["id"])
                dph_total = float(chosen.get("dph_total", 0.0))
                log(f"Selected best offer: {fmt_offer(chosen)}")

            # Always expose port 22 directly (direct SSH + proxy fallback, avoids blocked proxy port 22!)
            env_with_ssh = {"-p 22:22": "1", **env_map}
            payload: dict[str, Any] = {
                "client_id": "me",
                "image": image,
                "disk": disk_gb,
                "runtype": "ssh_direc",
                "label": label,
                "env": env_with_ssh,
            }
            log(f"Creating instance from offer {chosen_id} (image={image}, disk={disk_gb}GB)...")
            instance_id = client.create_instance(chosen_id, payload)
            created_by_us = True
            log(f"Created instance_id={instance_id} (destroy_on_exit={args.destroy_on_exit})")

        meta["instance_id"] = instance_id
        ssh_host, ssh_port, inst = wait_for_running_and_ssh(client, instance_id, ssh_key)
        ssh_ready = True
        dph_total = float(inst.get("dph_total", dph_total) or dph_total)
        meta.update({
            "ssh_host": ssh_host,
            "ssh_port": ssh_port,
            "gpu_name": inst.get("gpu_name"),
            "num_gpus": inst.get("num_gpus"),
            "dph_total": dph_total,
        })

        # When attaching to an existing instance, check if remote supervisor is already running!
        already_running = False
        log_offset = 0
        if args.attach_instance_id > 0:
            chk = subprocess.run(
                ["ssh", *ssh_base_args(ssh_key, ssh_port), f"root@{ssh_host}",
                 "if [ -f /workspace/job.pid ] && kill -0 $(cat /workspace/job.pid) 2>/dev/null; then "
                 "sz=$(stat -c%s /workspace/job.log 2>/dev/null || echo 0); echo RUNNING:$sz; else echo IDLE; fi"],
                capture_output=True, text=True, timeout=45,
            )
            out_chk = chk.stdout.strip().splitlines()[-1] if chk.stdout.strip() else ""
            if out_chk.startswith("RUNNING:"):
                already_running = True
                sz = int(out_chk.split(":", 1)[1] or "0")
                log_offset = max(0, sz - 4096)
                log(f"Remote supervisor ALREADY RUNNING on instance {instance_id} (tailing from offset={log_offset}/{sz}, new max_hours={args.max_hours:.1f}h)!")

        if not already_running:
            # Prepare remote workspace dirs
            subprocess.run(
                ["ssh", *ssh_base_args(ssh_key, ssh_port), f"root@{ssh_host}",
                 f"mkdir -p {shlex.quote(remote_in)} {shlex.quote(remote_res)}"],
                check=True,
            )

            # Upload job script + staged inputs in parallel (multi-TCP overcomes trans-Pacific RTT!)
            def _upload_one(src_path: pathlib.Path, dst_spec: str) -> None:
                log(f"Uploading {src_path} -> {dst_spec}")
                subprocess.run(
                    [
                        "rsync", "-az", "--partial",
                        "--skip-compress=gguf/gz/tgz/bz2/xz/zst/safetensors/pt/bin",
                        "-e", rsync_cmd(ssh_key, ssh_port),
                        str(src_path), dst_spec,
                    ],
                    check=True,
                )
                log(f"Uploaded {src_path.name} OK")

            upload_jobs: list[tuple[pathlib.Path, str]] = [(job_path, f"root@{ssh_host}:/workspace/job.sh")]
            for u in upload_list:
                up = pathlib.Path(os.path.expanduser(u))
                upload_jobs.append((up, f"root@{ssh_host}:{remote_in.rstrip('/')}/"))

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(upload_jobs))) as pool:
                futs = [pool.submit(_upload_one, s, d) for s, d in upload_jobs]
                for fut in futs:
                    fut.result()

            # Also push any existing partial results from pull_dir so remote job auto-resumes!
            pdir = pathlib.Path(args.pull_dir)
            if pdir.exists() and any(pdir.iterdir()):
                log(f"Pre-seeding remote {remote_res}/ from existing {pdir} for auto-resume...")
                subprocess.run(
                    ["rsync", "-az", "--partial", "-e", rsync_cmd(ssh_key, ssh_port),
                     f"{str(pdir).rstrip('/')}/", f"root@{ssh_host}:{remote_res.rstrip('/')}/"],
                    check=True,
                )

        # Start periodic result-pull thread
        def _sync_loop() -> None:
            while not stop_event.wait(args.sync_interval_s):
                pull_results(ssh_key, ssh_host, ssh_port, remote_res, args.pull_dir)

        sync_thread = threading.Thread(target=_sync_loop, daemon=True)
        sync_thread.start()

        max_s = max(60.0, args.max_hours * 3600.0)
        if not already_running:
            # Execute remote job script inside a detached remote supervisor (immune to transient SSH drops!)
            log(f"Launching /workspace/job.sh under SSH-drop-resilient remote supervisor (max_hours={args.max_hours:.1f}h)...")
            sup_script = (
                "#!/usr/bin/env bash\n"
                f"export IN_DIR={shlex.quote(remote_in)}\n"
                f"export RESULTS_DIR={shlex.quote(remote_res)}\n"
                "bash /workspace/job.sh\n"
                "ec=$?\n"
                "echo $ec > /workspace/job.exit.tmp\n"
                "mv /workspace/job.exit.tmp /workspace/job.exit\n"
            )
            launch_cmd = (
                "chmod +x /workspace/job.sh; rm -f /workspace/job.exit /workspace/job.exit.tmp /workspace/job.pid; "
                f"printf %s {shlex.quote(sup_script)} > /workspace/run_supervisor.sh; "
                "chmod +x /workspace/run_supervisor.sh; "
                "nohup setsid bash /workspace/run_supervisor.sh >/workspace/job.log 2>&1 </dev/null & "
                "pid=$!; echo $pid > /workspace/job.pid; echo $pid"
            )
            r_launch = subprocess.run(
                ["ssh", *ssh_base_args(ssh_key, ssh_port), f"root@{ssh_host}", launch_cmd],
                capture_output=True, text=True, check=True, timeout=60,
            )
            log(f"Remote supervisor started (pid={r_launch.stdout.strip()})")

        consec_ssh_err = 0
        override_path = pathlib.Path(args.pull_dir) / ".max_hours_override"
        eff_max_hours = args.max_hours
        while True:
            if stop_event.is_set():
                rc = 130
                break
            if override_path.exists():
                try:
                    new_h = float(override_path.read_text().strip())
                    if new_h > 0 and new_h != eff_max_hours:
                        log(f"Live deadline updated via {override_path.name}: {eff_max_hours:.1f}h -> {new_h:.1f}h")
                        eff_max_hours = new_h
                        max_s = max(60.0, eff_max_hours * 3600.0)
                except Exception:
                    pass
            if (time.time() - t_start) > max_s:
                log(f"HARD CAP REACHED ({eff_max_hours:.1f}h) — stopping!")
                rc = 124
                break

            # Poll remote log chunk + exit status over a fresh short-lived SSH call (auto-recovers on any proxy reset!)
            poll_cmd = (
                f"tail -c +{log_offset + 1} /workspace/job.log 2>/dev/null || true; "
                "printf '\\n__VAST_STATE__ '; "
                "if [ -f /workspace/job.exit ]; then echo EXIT:$(cat /workspace/job.exit); "
                "elif [ -f /workspace/job.pid ] && kill -0 $(cat /workspace/job.pid) 2>/dev/null; then echo RUNNING; "
                "else echo GONE; fi"
            )
            try:
                pr = subprocess.run(
                    ["ssh", *ssh_base_args(ssh_key, ssh_port), f"root@{ssh_host}", poll_cmd],
                    capture_output=True, text=True, timeout=75,
                )
            except subprocess.TimeoutExpired:
                pr = None

            if pr is None or pr.returncode != 0:
                consec_ssh_err += 1
                log(f"WARN: transient SSH poll error ({consec_ssh_err}/30); retrying in 15s without tearing down instance...")
                if consec_ssh_err >= 30:
                    raise RuntimeError("Lost SSH connectivity for 30 consecutive polls (~7.5m)")
                time.sleep(15)
                continue

            consec_ssh_err = 0
            marker = "\n__VAST_STATE__ "
            if marker in pr.stdout:
                chunk, state = pr.stdout.rsplit(marker, 1)
                state = state.strip()
            else:
                chunk, state = pr.stdout, "RUNNING"

            if chunk:
                sys.stdout.write(chunk)
                sys.stdout.flush()
                log_offset += len(chunk.encode("utf-8"))

            if state.startswith("EXIT:"):
                rc = int(state.split(":", 1)[1].strip() or "1")
                break
            if state == "GONE":
                log("WARN: remote supervisor process exited without writing /workspace/job.exit")
                rc = 1
                break
            time.sleep(15)

        stop_event.set()
        sync_thread.join(timeout=30)
        log(f"Remote job exited with rc={rc}")
    finally:
        # Never let a duplicate SIGTERM from process-group teardown interrupt DELETE
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        stop_event.set()
        if ssh_ready and ssh_host and ssh_port > 0:
            log(f"Final rsync pull -> {args.pull_dir} ...")
            try:
                pull_results(ssh_key, ssh_host, ssh_port, remote_res, args.pull_dir)
            except Exception as exc:
                log(f"WARN: final rsync pull failed: {exc}")

        if instance_id is not None and args.destroy_on_exit:
            log(f"Destroying Vast instance {instance_id} (created_by_us={created_by_us})...")
            destroyed = False
            for attempt in range(1, 5):
                try:
                    client.destroy_instance(instance_id)
                    destroyed = True
                    log(f"Instance {instance_id} destroyed cleanly (attempt {attempt}).")
                    break
                except Exception as exc:
                    log(f"WARN: destroy attempt {attempt} failed: {exc}")
                    time.sleep(5)
            meta["destroyed"] = destroyed
            if not destroyed:
                log(f"CRITICAL: Failed to destroy instance {instance_id} — destroy manually in Vast console!")
        elif instance_id is not None:
            log(f"Leaving instance {instance_id} running (--no-destroy-on-exit).")
            meta["destroyed"] = False

        wall_s = time.time() - t_start
        est_cost = (wall_s / 3600.0) * dph_total if dph_total > 0 else 0.0
        meta["wall_s"] = round(wall_s, 1)
        meta["est_cost_usd"] = round(est_cost, 3)
        meta["rc"] = rc
        log(f"Done: rc={rc}, wall={wall_s/60:.1f}m, est_cost=${est_cost:.2f}")
        if args.meta_out:
            pathlib.Path(args.meta_out).write_text(json.dumps(meta, indent=2) + "\n")

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
