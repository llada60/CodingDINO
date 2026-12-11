# SPDX-License-Identifier: Apache-2.0
"""Deploy local offline chroots and recorded UID reservations for Harness v1."""

import argparse
import asyncio
import base64
import grp
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import secrets
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import traceback
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".pixi/runtime"
SANDBOXES = ROOT / "runtime/sandboxes"
PREFIX = ROOT / ".pixi/envs/sandbox"
VENDOR = ROOT / "research/vision2code_agentic_rl/src/vision2code_agentic_rl/harness/vision2code_harness_v1/vendor"
if sys.path[0] == str(ROOT / "tools"):
    sys.path.pop(0)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def elevate():
    """Use existing sudo permission only for trusted chroot deployment/execution."""
    if os.geteuid() == 0:
        return
    environment = {
        "PATH": str(Path(sys.executable).parent) + ":/usr/bin:/bin",
        "PYTHONPATH": os.environ["PYTHONPATH"],
        "LD_LIBRARY_PATH": str(Path(sys.executable).parent.parent / "lib"),
        "NEMO_RL_UID_GID_POOL_CONFIG": os.environ.get(
            "NEMO_RL_UID_GID_POOL_CONFIG", str(STATE / "identity-pool.json")
        ),
        "OPENHANDS_FORCE_VISION": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "LOG_LEVEL": "CRITICAL",
        "PYTHONDONTWRITEBYTECODE": "1",
        "FONTCONFIG_FILE": str(Path(sys.executable).parent.parent / "etc/fonts/fonts.conf"),
        "FONTCONFIG_PATH": str(Path(sys.executable).parent.parent / "etc/fonts"),
        "V2C_BLENDER": os.environ["V2C_BLENDER"],
        "PIXI_ENVIRONMENT_NAME": os.environ["PIXI_ENVIRONMENT_NAME"],
        "V2C_OUTPUT_UID": str(os.getuid()),
        "V2C_OUTPUT_GID": str(os.getgid()),
    }
    # Keep configured API credentials in the host process environment, never in
    # command-line arguments or the isolated worker environment.
    command = ["sudo", "-n", "--preserve-env=VLLM_API_KEY,OPENAI_API_KEY", "env", *[f"{key}={value}" for key, value in environment.items()],
               sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
    os.execvp(command[0], command)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def dependencies(root, files, local_prefixes=()):
    """Copy only shared libraries needed by verified, trusted runtime binaries."""
    copied = set()
    for path in files:
        if not path.is_file() or path.open("rb").read(4) != b"\x7fELF":
            continue
        output = subprocess.run(["/usr/bin/ldd", str(path)], text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout
        for value in re.findall(r"(?:=>\s+|^\s*)(/[^\s]+)", output, re.MULTILINE):
            source = Path(value)
            if source in copied or any(source.is_relative_to(p) for p in local_prefixes):
                continue
            copied.add(source)
            target = root / source.relative_to("/")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source.resolve(), target)
            # The setup interpreter may resolve X11/codec dependencies from its
            # Conda prefix. Put those libraries on the jailed loader's search path.
            canonical = root / "lib/x86_64-linux-gnu" / source.name
            if canonical != target:
                canonical.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source.resolve(), canonical)
    # ctypes loads seccomp dynamically, so ldd does not list it.
    source = Path("/lib/x86_64-linux-gnu/libseccomp.so.2")
    target = root / source.relative_to("/")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source.resolve(), target)


def devices(root):
    directory = root / "dev"
    directory.mkdir(exist_ok=True)
    for name, minor in (("null", 3), ("zero", 5), ("random", 8), ("urandom", 9)):
        path = directory / name
        os.mknod(path, stat.S_IFCHR | 0o666, os.makedev(1, minor))
        path.chmod(0o666)


def reserve_identities():
    """Record new site reservations explicitly, without claiming historical provenance."""
    config = STATE / "identity-pool.json"
    if config.exists():
        return
    reserved = STATE / "identity-reservations"
    reserved.mkdir(parents=True, exist_ok=True)
    unavailable = {p.pw_uid for p in pwd.getpwall()} | {g.gr_gid for g in grp.getgrall()}
    for status in Path("/proc").glob("[0-9]*/status"):
        try:
            for line in status.read_text().splitlines():
                if line.startswith(("Uid:", "Gid:", "Groups:")):
                    unavailable.update(map(int, line.split()[1:]))
        except (FileNotFoundError, ProcessLookupError):
            continue
    pairs = []
    for _ in range(16):
        uid = 60000000 + secrets.randbelow(10000000)
        while uid in unavailable:
            uid = 60000000 + secrets.randbelow(10000000)
        unavailable.add(uid)
        evidence = reserved / str(uid)
        evidence.mkdir(mode=0o700)
        os.chown(evidence, uid, uid)
        value = evidence.stat()
        pairs.append(dict(uid=uid, gid=uid, source="pixi_site_reservation",
                          evidence_path=str(evidence), inode=value.st_ino, device=value.st_dev))
    manifest = STATE / "identities.json"
    write_json(manifest, {"provenance": "New local reservations requested for this Pixi deployment", "pairs": pairs})
    for name in ("leases", "audit"):
        path = STATE / name
        path.mkdir(mode=0o700, exist_ok=True)
        path.chmod(0o700)
    write_json(config, dict(manifest_path=str(manifest), manifest_sha256=sha256(manifest),
                            lease_root=str(STATE / "leases"),
                            allowed_sources=["pixi_site_reservation"], minimum_uid=60000000,
                            acquire_timeout_seconds=180, poll_interval_seconds=0.1,
                            cleanup_timeout_seconds=15))


def shell():
    target = SANDBOXES / "shell"
    marker = target / "manifest.json"
    if marker.exists():
        value = json.loads(marker.read_text())
        if value.get("layout_version") == 2:
            return
        if any((STATE / "leases").iterdir()):
            raise RuntimeError("Cannot upgrade a sandbox while identities are leased")
        shell_libraries(target / "rootfs")
        write_json(marker, {**value, "layout_version": 2})
        return
    if target.exists():
        raise RuntimeError(f"Incomplete sandbox at {target}; inspect it before retrying")
    if not (PREFIX / "bin/python3.12").is_file():
        raise FileNotFoundError("Run pixi install --locked -e sandbox first")
    target.mkdir(parents=True)
    root = target / "rootfs"
    shutil.copytree(PREFIX, root / "opt/runtime", symlinks=True)
    # Preserve Conda's recorded prefix inside the private filesystem; this is a
    # symlink to its copied runtime, never a bind mount of the host environment.
    alias = root / PREFIX.relative_to("/")
    alias.parent.mkdir(parents=True, exist_ok=True)
    alias.symlink_to("/opt/runtime", target_is_directory=True)
    bins = root / "usr/bin"
    bins.mkdir(parents=True)
    for path in (PREFIX / "bin").iterdir():
        (bins / path.name).symlink_to("/opt/runtime/bin/" + path.name)
    (bins / "sh").symlink_to("/opt/runtime/bin/bash") if not (bins / "sh").is_symlink() else None
    (root / "bin").symlink_to("/usr/bin", target_is_directory=True)
    for name in ("tmp", "etc", "proc", "python-packages", "extra-packages"):
        (root / name).mkdir()
    (root / "tmp").chmod(0o1777)
    # The host can load every extension; gather the same ELF dependencies for chroot.
    files = [PREFIX / "bin/python3.12", PREFIX / "bin/bash", PREFIX / "bin/rg",
             *PREFIX.glob("lib/**/*.so"), *PREFIX.glob("bin/*")]
    dependencies(root, files, (PREFIX,))
    shell_libraries(root)
    devices(root)
    (target / "jobs").mkdir(mode=0o700)
    write_json(target / "manifest.json", dict(kind="pixi_offline_shell", python="3.12", layout_version=2,
                                               pixi_lock_sha256=sha256(ROOT / "pixi.lock")))


def shell_libraries(root):
    """Make Conda SONAMEs resolvable even without a mounted /proc/self/exe."""
    canonical = root / "lib/x86_64-linux-gnu"
    canonical.mkdir(parents=True, exist_ok=True)
    for source in (PREFIX / "lib").glob("*.so*"):
        if not source.is_file():
            continue
        link = canonical / source.name
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to("/opt/runtime/lib/" + source.name)


def blender():
    spec = json.loads((ROOT / "tools/pixi_sources.json").read_text())["blender"]
    target = SANDBOXES / "blender5"
    marker = target / "runtime_manifest.json"
    if marker.exists():
        if json.loads(marker.read_text()).get("layout_version") == 2:
            return
        if any((STATE / "leases").iterdir()):
            raise RuntimeError("Cannot upgrade a sandbox while identities are leased")
        original = target / "opt/blender"
        dependencies(target, [original / "blender", *original.glob("**/*.so"),
                              *original.glob("lib/*.so.*")], (original,))
        write_json(marker, {**spec, "layout_version": 2})
        return
    if target.exists():
        raise RuntimeError(f"Incomplete sandbox at {target}; inspect it before retrying")
    cache = STATE / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "blender-5.0.1-linux-x64.tar.xz"
    if not archive.exists() or sha256(archive) != spec["sha256"]:
        pending = archive.with_suffix(".pending")
        print("Downloading pinned Blender 5.0.1", flush=True)
        urllib.request.urlretrieve(spec["url"], pending)
        if sha256(pending) != spec["sha256"]:
            raise RuntimeError("Blender download checksum mismatch")
        pending.replace(archive)
    with tempfile.TemporaryDirectory(dir=cache, prefix="unpack-") as temporary:
        with tarfile.open(archive) as source:
            source.extractall(temporary, filter="data")
        original = Path(temporary) / spec["directory"]
        version = subprocess.check_output([str(original / "blender"), "--version"], text=True)
        if f"Blender {spec['version']}" not in version or spec["build_hash"] not in version:
            raise RuntimeError(f"Blender release differs from harness pin: {version}")
        target.mkdir(parents=True)
        shutil.copytree(original, target / "opt/blender", symlinks=True)
        dependencies(target, [original / "blender", *original.glob("**/*.so"),
                              *original.glob("lib/*.so.*")], (original,))
    for name in ("jobs", "tmp", "etc", "proc"):
        (target / name).mkdir()
    devices(target)
    write_json(target / "runtime_manifest.json", {**spec, "layout_version": 2})


async def check():
    from vision2code.runtime import jail_runtime
    from vision2code._vendor.blender.compat import BlenderConfig
    from vision2code._vendor.blender.executor import BlenderExecutor

    proof = jail_runtime.environment({"base": str(SANDBOXES / "shell"), "reuse_jails": False})
    print(json.dumps({"shell_isolation": proof}, indent=2), flush=True)
    if proof["status"] != "ready":
        raise RuntimeError("Shell isolation probe failed")
    raw = jail_runtime.execute(
        {"files": {"scene.py": base64.b64encode(b"# shell filesystem check\n").decode()}, "readonly": [],
         "source_extensions": [".py"],
         "command": "python3.12 -c 'import numpy; from PIL import Image; print(numpy.zeros((2, 2)).shape)'"},
        {"base": str(SANDBOXES / "shell"), "timeout_sec": 30,
         "trusted_worker_source": str(VENDOR / "vision2code/agents/shell_worker.py")},
    )
    if raw.get("status") != "ok" or raw.get("exit_code") != 0:
        raise RuntimeError(f"Pooled analysis-shell test failed: {raw}")
    print(json.dumps({"analysis_shell": raw["output"].strip()}), flush=True)
    source = "import bpy\nbpy.ops.mesh.primitive_cube_add()\n"
    spec = json.loads((ROOT / "tools/pixi_sources.json").read_text())["blender"]
    config = BlenderConfig(jail=SANDBOXES / "blender5", version=spec["version"],
                           build_hash=spec["build_hash"], resolution=128, samples=2,
                           threads=2, auxiliary_views=False)
    out = STATE / "checks/blender-cube"
    report = await BlenderExecutor(config).execute(
        {"id": "cube", "scope": "object", "requirements": {}, "targets": [], "image_size": [128, 128]},
        source, out, workspace={"scene.py": source}, entrypoint="scene.py",
    )
    print(json.dumps({"blender_status": report.get("status"), "report": str(out)}, indent=2))
    if report.get("status") != "ok" or not (out / "color.png").is_file():
        raise RuntimeError(f"Blender sandbox test failed: {report}")
    write_json(STATE / "checks/verified.json", {"shell": proof, "blender": report})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["setup", "check", "doctor", "infer"])
    args = parser.parse_args(sys.argv[1:2])
    extra = sys.argv[2:]
    elevate()
    os.environ.setdefault("NEMO_RL_UID_GID_POOL_CONFIG", str(STATE / "identity-pool.json"))
    if args.action == "setup":
        STATE.mkdir(parents=True, exist_ok=True)
        reserve_identities()
        shell()
        blender()
        asyncio.run(check())
    elif args.action == "check":
        asyncio.run(check())
    elif args.action == "doctor":
        os.execv(sys.executable, [sys.executable, str(ROOT / "tools/pixi_runtime.py"),
                                 "doctor", *extra])
    else:
        if not (STATE / "checks/verified.json").is_file():
            raise RuntimeError("Run pixi run setup-sandboxes before inference")
        from vision2code_agentic_rl.inference.run_inference import build_parser, main as infer

        output = build_parser().parse_args(extra).output.resolve()
        if not output.is_relative_to(ROOT / "outputs"):
            raise ValueError("The local privileged launcher writes only under this repo's outputs/")
        sys.argv = ["run_inference", *extra]
        try:
            infer()
        finally:
            # Atomic metadata is created mode 0600. Return ownership of these
            # host-side artifacts to the invoking user without following links.
            uid = int(os.environ.get("V2C_OUTPUT_UID", os.getuid()))
            gid = int(os.environ.get("V2C_OUTPUT_GID", os.getgid()))
            if output.exists():
                for path in [output, *output.rglob("*")]:
                    os.chown(path, uid, gid, follow_symlinks=False)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
