#!/usr/bin/env python3
"""Hardware-agnostic reproduction driver for the E1M5 Doom-in-Qwen run.

CPU stages (default) clone/build the engine, verify the ELF, emit packed.pt, and step the LX
reference machine to frame 2. GPU modes then run mega_check.py with the published run's flags.

Examples:
    python reproduce.py --wad /path/doom1.wad --mode cpu
    python reproduce.py --wad /path/doom1.wad --mode short
    python reproduce.py --wad /path/doom1.wad --mode full

The Python environment needs the pinned torch/transformers/fla stack for the emit and GPU
stages; see README.md. No Modal account or cloud service is used.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

ELF_SHA256 = "2e5098dde743805e5b6d757bcfb9c77f351e1c9b1d171576d9141308733d0ef4"
PACKED_SHA256 = "025813c972be4d57da694cc5830f74d3f0b0b53b533256a0a203f2aaa02e4712"
WAD_MD5 = "f0cefca49926d00903cf57551d901abe"
# Updated to the engine commit pinned by this repository's submodule.
ENGINE_COMMIT = "a2277f0cf1dbdc7a6b5e39b7447b4109571dfb1c"
ENGINE_URL = "https://github.com/ash-eriga/qwenputer-doom.git"


def run(cmd, cwd=None, env=None):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run([str(x) for x in cmd], cwd=cwd, env=env, check=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def need_imports(python: str):
    code = "import torch,transformers,fla,numpy,PIL"
    r = subprocess.run([python, "-c", code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if r.returncode:
        raise SystemExit(
            "missing Python dependencies. Install the pinned stack, for example:\n"
            "  python3 -m pip install 'torch==2.11.0' --index-url "
            "https://download.pytorch.org/whl/cu130\n"
            "  python3 -m pip install 'transformers==5.22.*' fla-core==0.5.2 "
            "flash-linear-attention==0.5.2 accelerate safetensors numpy pillow\n"
            "  python3 -m pip install --no-deps torchcodec\n"
            "GPU modes also need nvcc matching torch's CUDA (the megakernel is compiled at run time):\n"
            "  python3 -m pip install 'nvidia-cuda-nvcc==13.0.*' 'nvidia-cuda-crt==13.0.*' "
            "'nvidia-nvvm==13.0.*' 'nvidia-cuda-cccl==13.0.*' 'nvidia-cuda-runtime==13.0.*'\n"
            "  (or set LX_CUDA_HOME to a CUDA 13 toolkit)\n"
            "Use the CPU torch index instead for a CPU-only emit."
        )


def clone_engine(work: Path, url: str, commit: str) -> Path:
    engine = work / "qwenputer-doom"
    if not (engine / ".git").exists():
        run(["git", "clone", url, engine])
    run(["git", "fetch", url], cwd=engine)
    run(["git", "checkout", "--detach", commit], cwd=engine)
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=engine, text=True).strip()
    if actual != commit:
        raise SystemExit(f"engine checkout is {actual}, expected {commit}")
    return engine


def prepare_guest(engine: Path, wad: Path):
    if md5(wad) != WAD_MD5:
        raise SystemExit(f"{wad}: not shareware doom1.wad v1.9 (MD5 {WAD_MD5})")
    build = engine / "build"
    build.mkdir(exist_ok=True)
    target = build / "doom1.wad"
    if not target.exists() or md5(target) != WAD_MD5:
        shutil.copyfile(wad, target)
    if not (engine / "doomgeneric").exists():
        run(["./get-doomgeneric.sh"], cwd=engine)
    dg = engine / "doomgeneric"
    already = subprocess.run(["git", "apply", "--reverse", "--check", "../port-lf/doomgeneric-lf.patch"],
                             cwd=dg, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if already.returncode != 0:
        run(["git", "apply", "../port-lf/doomgeneric-lf.patch"], cwd=dg)


def build_elf(engine: Path) -> Path:
    env = os.environ.copy()
    env.update({"MAP": "5", "EVERY": "2", "RAM_SIZE": "0x1fb340", "ZONE": "0x46000",
                "EXTRA_CFLAGS": "-DQWEN_SCHEDULE_TABLE"})
    run(["./port-lf/build_fast.sh"], cwd=engine, env=env)
    elf = engine / "build" / "doom-lf-fast.elf"
    got = sha256(elf)
    print(f"ELF sha256 {got}")
    if got != ELF_SHA256:
        raise SystemExit("ELF sha256 mismatch; use the documented reference toolchain or a release ELF")
    return elf


def emit_weights(engine: Path, lxsrc: Path, work: Path, python: str) -> Path:
    data, out = work / "emit-data", work / "emit-work"
    data.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    packed = out / "packed.pt"
    if packed.exists() and sha256(packed) == PACKED_SHA256:
        print("packed.pt already present and sha256-correct")
        return packed
    need_imports(python)
    run([python, "-u", "port-asm/emit_small.py", work / "elf" / "doom-e1m5-every2.elf",
         "--lxsrc", lxsrc, "--data", data, "--work", out], cwd=engine)
    got = sha256(packed)
    print(f"packed.pt sha256 {got}")
    if got != PACKED_SHA256:
        raise SystemExit("packed.pt sha256 mismatch")
    return packed


def reference_smoke(root: Path, engine: Path, lxsrc: Path, elf: Path, wad: Path, work: Path,
                    python: str):
    frames = work / "reference-frames"
    run([python, root / "tools" / "lx_reference_frames.py", "--engine", engine,
         "--lxsrc", lxsrc, "--elf", elf, "--wad", wad, "--out", frames,
         "--first", "2", "--last", "2"])
    manifest = {}
    for line in (root / "oracle" / "e1m5-frames.md5").read_text().splitlines():
        digest, name = line.split()
        manifest[name] = digest
    got = md5(frames / "frame-0002.png")
    print(f"frame-0002 md5 {got}")
    if got != manifest["frame-0002.png"]:
        raise SystemExit("CPU reference frame 2 does not match the oracle")


def gpu_run(engine: Path, lxsrc: Path, packed: Path, wad: Path, work: Path, python: str,
            tokens: int, name: str):
    outdir = work / name
    (outdir / "frames").mkdir(parents=True, exist_ok=True)
    cmd = [python, "-u", "port-asm/integration/gpu/mega_check.py",
           "--elf", work / "elf" / "doom-e1m5-every2.elf", "--packed", packed,
           "--lxsrc", lxsrc, "--wad", wad,
           "--fb-w", "160", "--fb-h", "100", "--keys", "",
           "--pair-layers", "auto", "--skip-math", "--stock", "2000",
           "--boot-frame", "1", "--every", "65536", "--tokens", str(tokens),
           "--compare-frames", "1000", "--png-dir", outdir / "frames",
           "--png-max", "1000", "--png-scale", "2", "--checkpoint", outdir / "ckpt.pt",
           "--resume", "--checkpoint-every", "1000000", "--out", outdir / "result.json"]
    run(cmd, cwd=engine)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cpu", "short", "full", "gpu-args"], default="cpu")
    ap.add_argument("--work", type=Path, default=Path(".reproduce-work"))
    ap.add_argument("--wad", type=Path, required=True,
                    help="shareware doom1.wad v1.9 (MD5 f0cefca49926d00903cf57551d901abe)")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--engine-url", default=os.environ.get("ENGINE_URL", ENGINE_URL))
    ap.add_argument("--engine-commit", default=os.environ.get("ENGINE_COMMIT", ENGINE_COMMIT))
    ap.add_argument("--lxsrc", type=Path, default=Path(__file__).resolve().parent / "lxsrc")
    ap.add_argument("--build-elf", action="store_true",
                    help="also rebuild the guest from source and require the same sha256")
    ap.add_argument("--skip-gpu", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()

    root = Path(__file__).resolve().parent
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    print(f"work directory: {work}")
    engine = clone_engine(work, a.engine_url, a.engine_commit)
    if a.mode in ("short", "full"):
        # fail before the weight emit, not after it: a CUDA device and an nvcc matching torch's CUDA
        check = ("import sys; sys.path.insert(0, 'port-asm/integration/gpu/megakernel'); "
                 "import torch, mk_build; assert torch.cuda.is_available(), 'no CUDA device visible'; "
                 "print('GPU', torch.cuda.get_device_name(0), '| nvcc', mk_build.cuda_home())")
        if subprocess.run([a.python, "-c", check], cwd=engine).returncode:
            raise SystemExit("GPU mode needs a CUDA device and nvcc matching torch's CUDA; "
                             "see the README's install block (nvidia-cuda-nvcc wheels or LX_CUDA_HOME)")
    elfdir = work / "elf"
    elfdir.mkdir(exist_ok=True)
    elf = elfdir / "doom-e1m5-every2.elf"
    committed = root / "guest" / "doom-e1m5-every2.elf"
    if sha256(committed) != ELF_SHA256:
        raise SystemExit("committed guest ELF sha256 mismatch")
    shutil.copyfile(committed, elf)
    print(f"ELF ready: {elf} (committed artifact, sha256 {ELF_SHA256})")
    if a.build_elf:
        prepare_guest(engine, a.wad.resolve())
        built = build_elf(engine)
        got = sha256(built)
        print(f"locally rebuilt ELF sha256 {got}")
    packed = emit_weights(engine, a.lxsrc.resolve(), work, a.python)
    reference_smoke(root, engine, a.lxsrc.resolve(), elf, a.wad.resolve(), work, a.python)

    if a.mode == "gpu-args":
        print("GPU argument parsing is covered by mega_check.py --help; no GPU work was requested.")
    elif a.mode == "short":
        gpu_run(engine, a.lxsrc.resolve(), packed, a.wad.resolve(), work, a.python, 700_000, "gpu-short")
    elif a.mode == "full":
        gpu_run(engine, a.lxsrc.resolve(), packed, a.wad.resolve(), work, a.python, 49_800_000, "gpu-full")
    print("CPU reproduction stages PASSED" if a.mode == "cpu" else "reproduction stage finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
