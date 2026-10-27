"""Recover the existing queue and adopt a still-running worker without duplication."""
from __future__ import annotations
import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from io_support import install, read_json, write_json, TRANSIENT

ROOT = Path(r"D:\KAGGLE\CarbonGlobe2026")


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


class ExistingWorker:
    def __init__(self, pid, suite, job):
        command = f"[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new(); Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}' | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
        result = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command], capture_output=True,
            text=True, encoding="utf-8", timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
        data = json.loads(result.stdout.lstrip("\ufeff")) if result.returncode == 0 and result.stdout.strip() else {}
        line = (data.get("CommandLine") or "").casefold()
        if data.get("ProcessId") != pid or "run_v2_closeout.py" not in line or " worker " not in line or str(suite).casefold() not in line or job.casefold() not in line:
            raise ProcessLookupError("No matching existing worker at PID " + str(pid))
        self.k = ctypes.WinDLL("kernel32", use_last_error=True)
        self.k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.k.OpenProcess.restype = wintypes.HANDLE
        self.k.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        self.k.GetExitCodeProcess.restype = wintypes.BOOL
        self.k.CloseHandle.argtypes = [wintypes.HANDLE]
        self.handle = self.k.OpenProcess(0x1000 | 0x100000, False, pid)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        self.pid, self.returncode = pid, None

    def poll(self):
        value = wintypes.DWORD()
        if not self.k.GetExitCodeProcess(self.handle, ctypes.byref(value)):
            raise ctypes.WinError(ctypes.get_last_error())
        self.returncode = None if value.value == 259 else int(value.value)
        return self.returncode

    def close(self):
        self.k.CloseHandle(self.handle)


def supervise(suite, output):
    v2 = install(ROOT)
    cfg = read_json(suite / "config.json")
    journal = read_json(suite / "plan.json")
    incident = {"at": now(), "prior_supervisor_pid": journal.get("supervisor_pid"), "prior_error": journal.pop("error", None),
                "repair": "Retry atomic progress writes and use delete-sharing readers. Adopt the existing worker if still alive."}
    journal.setdefault("recovery_history", []).append(incident)
    journal.update(status="recovering", supervisor_pid=os.getpid(), recovered_at=now())
    lock = suite / "supervisor.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode());os.close(descriptor)
    awake = False

    def publish():
        for attempt in range(12):
            try:
                v2.publish(suite, output, journal)
                return
            except PermissionError as error:
                if getattr(error, "winerror", None) not in TRANSIENT:
                    raise
                if attempt == 11:
                    with (output / "显示更新重试.log").open("a", encoding="utf-8") as f:
                        f.write(f"[{now()}] Display update skipped after retries; worker continues: {error}\n")
                    return
                time.sleep(.1)

    try:
        awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
        hashes = read_json(suite / "source_sha256.json")
        for relative, expected in hashes.items():
            if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
                raise ValueError("Training source differs from original snapshot: " + relative)
        write_json(output / "恢复接管记录.json", {"started_at": now(), "supervisor_pid": os.getpid(), "source_sha256_unchanged": True,
            "training_algorithm_unchanged": True, "incident": incident, "adopted_jobs": [], "status": "recovering"})
        record = read_json(output / "恢复接管记录.json")
        publish()
        for job in journal["jobs"]:
            run = suite / "runs" / job["name"]
            if (run / "metrics.json").exists():
                job["status"] = "complete"
                continue
            child = None
            if job.get("pid"):
                try:
                    child = ExistingWorker(job["pid"], suite, job["name"])
                except ProcessLookupError:
                    child = None
            journal.update(status="training", current_job=job["name"])
            job["status"] = "running"
            log_stream = None
            if child is not None:
                job["adopted_at"] = now()
                record["adopted_jobs"].append({"job": job["name"], "pid": child.pid, "adopted_at": now(), "restarted": False})
                print(f"[{now()}] Adopted existing worker {child.pid}: {job['name']}; no restart.", flush=True)
            else:
                for relative, expected in hashes.items():
                    if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
                        raise ValueError("Training source changed: " + relative)
                command = [sys.executable, "-u", str(Path(__file__).resolve()), "worker", "--suite", str(suite), "--job", job["name"], "--outputs", str(output)]
                log_stream = (output / (job["name"] + "_console.log")).open("a", encoding="utf-8")
                child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log_stream, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW)
                job.update(pid=child.pid, started_at=now(), resilient_logging=True)
                print(f"[{now()}] Started resilient worker {child.pid}: {job['name']}", flush=True)
            record.update(status="training", updated_at=now())
            write_json(output / "恢复接管记录.json", record)
            write_json(suite / "plan.json", journal)
            while child.poll() is None:
                publish()
                time.sleep(5)
            if log_stream:
                log_stream.close()
            if isinstance(child, ExistingWorker):
                child.close()
            job.update(returncode=child.returncode, finished_at=now(), status="complete" if child.returncode == 0 else "failed")
            write_json(suite / "plan.json", journal)
            if child.returncode != 0 or not (run / "metrics.json").exists():
                raise RuntimeError(f"Worker {job['name']} exited without verified completion, code={child.returncode}")
        journal["status"] = "archiving"
        publish()
        before = read_json(suite / "originals_before.json")
        after = v2.source_metadata(cfg)
        if before["sources"] != after:
            raise ValueError("Original data metadata changed")
        for path, expected in before["preserved"].items():
            if v2.sha256(path) != expected:
                raise ValueError("Previously frozen model changed: " + path)
        write_json(suite / "originals_after.json", {"sources": after, "preserved_sha256_verified": True, "source_metadata_unchanged": True, "checked_at": now()})
        v2.archive_suite(cfg, suite, output, journal)
        journal.update(status="complete", finished_at=now(), current_job=None)
        record.update(status="complete", finished_at=now())
        write_json(suite / "plan.json", journal)
        write_json(output / "恢复接管记录.json", record)
        publish()
        v2.notify("V2全量收尾实验已完成：12个模型、跨时期检验和版本归档。请查看完整实验报告。")
    except Exception as error:
        journal.update(status="failed", error=str(error), updated_at=now())
        write_json(suite / "plan.json", journal)
        (output / "恢复任务异常.txt").write_text(traceback.format_exc(), encoding="utf-8")
        publish()
        v2.notify("V2恢复队列出现异常，已有训练结果保留，请检查恢复任务日志。")
        raise
    finally:
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["supervise", "worker"])
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--job")
    args = parser.parse_args()
    suite, output = args.suite.resolve(), args.outputs.resolve()
    if not suite.is_relative_to((ROOT / "artifacts/runs").resolve()):
        raise ValueError("Unexpected suite path")
    if args.stage == "supervise":
        supervise(suite, output)
    else:
        v2 = install(ROOT, suite)
        job = next((j for j in read_json(suite / "plan.json")["jobs"] if j["name"] == args.job), None)
        if job is None:
            raise ValueError("Unknown job")
        v2.worker(read_json(suite / "config.json"), suite, job)


if __name__ == "__main__":
    main()
