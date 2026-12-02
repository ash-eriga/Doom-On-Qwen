#!/usr/bin/env python3
"""Allocate an A100 or G4 Colab VM with patient backoff, run the Doom validation, download artifacts, stop VM."""
import os, subprocess, sys, time, shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COLAB = os.environ.get("COLAB_BIN", str(ROOT.parent / "colab-cli-venv" / "bin" / "colab"))
SESSION = os.environ.get("COLAB_SESSION", "doom160-validation")
CONFIG = str(ROOT / "sessions.json")
GPUS = os.environ.get("COLAB_GPUS", "A100,G4").split(",")
RETRY_SECONDS = int(os.environ.get("COLAB_RETRY_SECONDS", "240"))
MAX_ATTEMPTS = int(os.environ.get("COLAB_MAX_ATTEMPTS", "80"))
ART = ROOT / "doomjob-artifacts.tgz"

def run(cmd, timeout=None, check=False):
    print("[orch]", shlex.join(cmd), flush=True)
    r = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    if r.stdout:
        print(r.stdout[-4000:], flush=True)
    print("[orch] exit", r.returncode, flush=True)
    if check and r.returncode:
        raise RuntimeError(f"command failed {r.returncode}: {cmd}")
    return r

def colab(*args, timeout=None):
    return run([COLAB, "--config", CONFIG, *args], timeout=timeout)

def ssh(*args, timeout=None):
    return colab("ssh", "-s", SESSION, "--", *args, timeout=timeout)

def allocate():
    # Remove stale local record but do not blindly stop a live user session with another name.
    for attempt in range(1, MAX_ATTEMPTS + 1):
        gpu = GPUS[(attempt - 1) % len(GPUS)]
        print(f"[orch] allocation attempt {attempt}/{MAX_ATTEMPTS}: {gpu}", flush=True)
        colab("stop", "-s", SESSION, timeout=30)  # harmless if absent; avoids reusing a wrong/shape runtime
        r = colab("new", "-s", SESSION, "--gpu", gpu, timeout=420)
        if r.returncode == 0:
            return gpu
        time.sleep(RETRY_SECONDS)
    raise RuntimeError("no A100/G4 allocation after max attempts")

def main():
    gpu = os.environ.get("COLAB_USE_EXISTING_GPU") or allocate()
    print(f"[orch] allocated {gpu}; verifying hardware", flush=True)
    ssh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", timeout=60, )
    ssh("mkdir -p /content/doomjob", timeout=60)
    colab("upload", "-s", SESSION, str(ROOT / "doom_remote_run.sh"), "/content/doomjob/doom_remote_run.sh", timeout=60)
    # Start detached so the long validation survives local websocket disconnects.
    ssh("chmod +x /content/doomjob/doom_remote_run.sh; rm -f /content/doomjob/run.log /content/doomjob/pid /content/doomjob/done; nohup bash -c 'bash /content/doomjob/doom_remote_run.sh > /content/doomjob/run.log 2>&1; echo $? > /content/doomjob/done' >/dev/null 2>&1 & echo $! > /content/doomjob/pid", timeout=60)
    print("[orch] remote job started; polling once per minute", flush=True)
    last_copy = 0.0
    while True:
        time.sleep(60)
        st = ssh("if [ -f /content/doomjob/done ]; then echo DONE=$(cat /content/doomjob/done); elif [ -f /content/doomjob/pid ] && kill -0 $(cat /content/doomjob/pid) 2>/dev/null; then echo RUNNING; else echo LOST; fi; tail -5 /content/doomjob/run.log 2>/dev/null", timeout=60)
        text = st.stdout or ""
        if "DONE=0" in text:
            print("[orch] validation finished successfully", flush=True)
            break
        if "DONE=" in text:
            print("[orch] validation finished with failure", flush=True)
            break
        if "LOST" in text:
            print("[orch] remote process lost; keeping VM for inspection", flush=True)
            return 3
        # Refresh a partial artifact archive occasionally if the remote script created one; do not pull the large checkpoint.
        if time.time() - last_copy > 900:
            last_copy = time.time()
            ssh("cd /content && tar -czf /content/doomjob-partial.tgz -C /content/doomjob run.log doom160-22s.json frames 2>/dev/null || true", timeout=90)
            try:
                colab("download", "-s", SESSION, "/content/doomjob-partial.tgz", str(ROOT / "doomjob-partial.tgz"), timeout=120)
            except Exception:
                pass
    ssh("ls -lh /content/doomjob-artifacts.tgz /content/doomjob/run.log 2>&1", timeout=60)
    if ART.exists():
        ART.unlink()
    dl = colab("download", "-s", SESSION, "/content/doomjob-artifacts.tgz", str(ART), timeout=600)
    colab("stop", "-s", SESSION, timeout=60)
    if dl.returncode == 0:
        print(f"[orch] artifacts downloaded: {ART}", flush=True)
        return 0 if "DONE=0" in text else 2
    print("[orch] artifact download failed", flush=True)
    return 4

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"[orch] fatal: {e!r}", flush=True)
        sys.exit(1)
