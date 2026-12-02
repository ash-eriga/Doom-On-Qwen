"""E1M5 (LF_EVERY=2, baked schedule) on Modal: emit the 23-layer weights, then a short GPU proof.

    modal run doom_e1m5.py::emit                          # CPU: packed.pt -> volume e1m5/
    modal run doom_e1m5.py::proof --tokens 300000         # GPU: start, checkpoint
    modal run doom_e1m5.py::proof --tokens 600000         # same name: resume, continue
"""
from pathlib import Path

import modal

COMMIT = "4958446"  # qwenputer-doom asm-renderer-cost
REPO = "/root/qwenputer-doom"
LXSRC = "/root/Doom-On-Qwen/lxsrc"
ELF = "/root/doom-e1m5-every2.elf"
ELF_SHA = "f8b1858481e158b36378c49a18ada0bdf25ff927ca6e73c51a0103062c9ff320"
# exists only on the local side; inside the container the script sits at /root and the
# file is already baked in at ELF
_here = Path(__file__).resolve()
LOCAL_ELF = (_here.parents[2] / "guestprof" / "doom-e1m5-every2.elf") if len(_here.parents) > 2 else None
if LOCAL_ELF is not None and not LOCAL_ELF.exists():
    LOCAL_ELF = None

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "build-essential", "unzip")
    .pip_install("torch==2.11.0", index_url="https://download.pytorch.org/whl/cu130")
    .pip_install("transformers==5.22.*", "fla-core==0.5.2", "flash-linear-attention==0.5.2",
                 "accelerate", "safetensors", "numpy", "pillow",
                 "nvidia-cuda-nvcc==13.0.*", "nvidia-cuda-crt==13.0.*", "nvidia-nvvm==13.0.*",
                 "nvidia-cuda-cccl==13.0.*", "nvidia-cuda-runtime==13.0.*")
    .run_commands("pip install --no-deps torchcodec")
    .run_commands(
        f"git clone -q --branch asm-renderer-cost https://github.com/ash-eriga/qwenputer-doom {REPO}"
        f" && cd {REPO} && git checkout -q {COMMIT}",
        f"cd {REPO} && RES=doom160 STEPS='lxsrc assets' bash port-asm/integration/gpu/setup_gpu.sh --no-check",
    )
    # checkpoint fix (elfbuild branch e1m5, commit e4530ce): skip the full-attention cache layer
    .add_local_file(str(Path(__file__).with_name("ckpt-fix.patch")), "/root/ckpt-fix.patch", copy=True)
    .run_commands(f"cd {REPO} && git apply /root/ckpt-fix.patch")
    .add_local_file(str(LOCAL_ELF) if LOCAL_ELF else ELF, ELF)
)

vol = modal.Volume.from_name("doom160-runs", create_if_missing=True)
app = modal.App("doom-e1m5", image=image)


def sh(cmd, cwd=REPO):
    import subprocess
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


@app.function(cpu=8, memory=32768, timeout=3600, volumes={"/vol": vol})
def emit_remote() -> str:
    import hashlib
    import os
    import time

    assert hashlib.sha256(open(ELF, "rb").read()).hexdigest() == ELF_SHA, "ELF sha256 mismatch"
    os.makedirs("/vol/e1m5", exist_ok=True)
    os.makedirs("/tmp/e1m5-work", exist_ok=True)  # emit() does not create it
    t = time.time()
    sh(["python", "-u", "port-asm/emit_small.py", ELF, "--lxsrc", LXSRC,
        "--data", "/tmp/e1m5-data", "--work", "/tmp/e1m5-work"])
    dt = time.time() - t
    h = hashlib.sha256()
    with open("/tmp/e1m5-work/packed.pt", "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    sz = os.path.getsize("/tmp/e1m5-work/packed.pt")
    sh(["cp", "/tmp/e1m5-work/packed.pt", "/vol/e1m5/packed.pt"])
    with open("/vol/e1m5/SHA256SUMS", "w") as f:
        f.write(f"{h.hexdigest()}  packed.pt\n{ELF_SHA}  doom-e1m5-every2.elf\n")
    vol.commit()
    return f"emit {dt:.0f}s size {sz} sha256 {h.hexdigest()}"


@app.function(gpu="RTX-PRO-6000", timeout=24 * 3600, volumes={"/vol": vol},
              retries=modal.Retries(max_retries=4, initial_delay=10.0))
def run(name: str, tokens: int, ckpt_every: int, boot_frame: int) -> str:
    import os
    import subprocess
    import threading
    import time

    d = f"/vol/e1m5/{name}"
    os.makedirs(f"{d}/frames", exist_ok=True)
    attempt = 0
    while os.path.exists(f"{d}/log-{attempt}.txt"):
        attempt += 1
    cmd = ["python", "-u", "port-asm/integration/gpu/mega_check.py",
           "--elf", ELF, "--packed", "/vol/e1m5/packed.pt", "--lxsrc", LXSRC,
           "--wad", "build/gpu/playpal.wad", "--fb-w", "160", "--fb-h", "100", "--keys", "",
           "--pair-layers", "auto", "--skip-math", "--stock", "2000", "--boot-frame", str(boot_frame),
           "--every", "65536", "--tokens", str(tokens), "--compare-frames", "1000",
           "--png-dir", f"{d}/frames", "--png-max", "1000", "--png-scale", "2",
           "--checkpoint", f"{d}/ckpt.pt", "--resume",
           "--checkpoint-every", str(ckpt_every), "--out", f"{d}/result-{attempt}.json"]
    stop = threading.Event()

    def committer():
        while not stop.wait(60):
            try:
                vol.commit()
            except Exception as e:  # noqa: BLE001
                print(f"commit failed: {e}", flush=True)

    threading.Thread(target=committer, daemon=True).start()
    tail = []
    t0 = time.time()
    with open(f"{d}/log-{attempt}.txt", "w") as log:
        log.write(f"attempt {attempt} start {time.strftime('%F %T')} cmd {' '.join(cmd)}\n")
        p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        for line in p.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
            tail = (tail + [line])[-40:]
        rc = p.wait()
        log.write(f"rc={rc} end {time.strftime('%F %T')} wall {time.time() - t0:.0f}s\n")
    stop.set()
    vol.commit()
    if rc != 0 and not any(l.strip() in ("PASSED", "FAILED") for l in tail):
        raise RuntimeError(f"rc={rc} without a play verdict; retrying from checkpoint")
    return f"rc={rc} wall {time.time() - t0:.0f}s\n" + "".join(tail)


@app.local_entrypoint()
def emit():
    print(emit_remote.remote())


@app.local_entrypoint()
def proof(name: str = "proof", tokens: int = 300_000, ckpt_every: int = 150_000,
          boot_frame: int = 1):
    print(run.remote(name, tokens, ckpt_every, boot_frame))
