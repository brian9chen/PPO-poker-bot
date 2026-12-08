#!/usr/bin/env python3
# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Sync immutable source, submit Slurm jobs, and retrieve verified run artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tempfile

REPO = Path(__file__).resolve().parents[2]
STATE = REPO / "runs/duke_release.json"


def remote(host, args, **kwargs):
    result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, shlex.join(args)],
                            text=True, capture_output=True, **kwargs)
    if result.returncode:
        raise SystemExit(result.stderr.strip() or result.stdout.strip() or f"SSH failed: {result.returncode}")
    return (result.stdout + (result.stderr if args[0] == "sbatch" else "")).strip()


def sync(host, root):
    names = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=REPO).split(b"\0")
    files = sorted(name.decode() for name in names if name and (REPO / name.decode()).is_file())
    hashes = {name: hashlib.sha256((REPO / name).read_bytes()).hexdigest() for name in files}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    release = f"{root}/releases/{digest[:16]}"
    remote(host, ["mkdir", "-p", release, f"{root}/logs"])
    manifest = {"sha256": digest, "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                "files": hashes, "release": release, "root": root, "host": host}
    with tempfile.TemporaryDirectory() as directory:
        listing = Path(directory) / "files"
        listing.write_text("\n".join(files) + "\n")
        subprocess.run(["rsync", "-az", "-e", "ssh -o BatchMode=yes", "--files-from", str(listing),
                        str(REPO) + "/", f"{host}:{release}/"], check=True)
        source = Path(directory) / "source.json"
        source.write_text(json.dumps(manifest, indent=2) + "\n")
        subprocess.run(["rsync", "-az", "-e", "ssh -o BatchMode=yes", str(source), f"{host}:{release}/source.json"], check=True)
    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(manifest, indent=2) + "\n")
    print(release)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="duke")
    parser.add_argument("--root")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("sync")
    sub.add_parser("status")
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--pilot", action="store_true")
    evaluation.add_argument("--minutes", type=int, default=10)
    evaluation.add_argument("--test-only", action="store_true")
    for name in ("setup", "smoke", "benchmark", "pilot", "train", "resume", "warmstart", "recovery"):
        item = sub.add_parser(name)
        item.add_argument("--workers", type=int, default=16)
        item.add_argument("--device", choices=("cpu", "cuda", "auto") if name == "recovery" else ("cpu", "cuda"), default="cuda")
        item.add_argument("--gpu-type", default="a5000")
        item.add_argument("--hours", type=int, default=2 if name != "train" else 8)
        item.add_argument("--memory-gb", type=int, default=32)
        item.add_argument("--updates", type=int)
        item.add_argument("--checkpoint")
        item.add_argument("--test-only", action="store_true")
        if name == "recovery":
            item.add_argument("--bootstrap", action="store_true")
            item.add_argument("--seed", type=int, default=42)
            item.add_argument("--config", default="configs/ppo_recovery.json")
            item.add_argument("--grouped-prior", action="store_true")
    fetch = sub.add_parser("fetch")
    fetch.add_argument("run", help="path relative to remote runs/")
    fetch.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root or f"/usr/xtmp/{remote(args.host, ['id', '-un'])}/ppo-poker-bot"
    if args.command == "sync":
        sync(args.host, root)
        return
    if args.command == "status":
        print(remote(args.host, ["squeue", "--me", "-o", "%.18i %.12P %.24j %.2t %.12M %R"]))
        print(remote(args.host, ["du", "-sh", f"{root}/envs", f"{root}/cache", f"{root}/runs"]))
        return
    if args.command == "fetch":
        if Path(args.run).is_absolute() or ".." in Path(args.run).parts:
            parser.error("run must be relative to runs/")
        output = args.output or REPO / "runs/duke" / args.run
        output.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-az", "-e", "ssh -o BatchMode=yes", "--exclude=.*", f"{args.host}:{root}/runs/{args.run}/", str(output) + "/"], check=True)
        for path in output.rglob("artifacts.json"):
            manifest = json.loads(path.read_text())
            for name, expected in manifest["files"].items():
                if Path(name).name != name:
                    raise ValueError("invalid artifact filename")
                if hashlib.sha256((path.parent / name).read_bytes()).hexdigest() != expected:
                    raise ValueError(f"artifact hash mismatch: {path.parent / name}; fetch again after checkpoint completes")
        print(f"Retrieved and verified: {output}")
        return
    state = json.loads(STATE.read_text())
    release = state["release"]
    if state["host"] != args.host or state["root"] != root:
        parser.error("sync to this host/root before submitting")
    if args.command == "evaluate":
        if args.minutes < 1:
            parser.error("minutes must be positive")
        protocol_path = REPO / "configs/evaluation.json"
        if hashlib.sha256(protocol_path.read_bytes()).hexdigest() != state['files'].get('configs/evaluation.json'):
            parser.error("sync the evaluation protocol before submitting")
        protocol = json.loads(protocol_path.read_text())
        cases = len(protocol['policies']) * len(protocol['opponents'])
        command = ["sbatch", "--test-only" if args.test_only else "--parsable", "--chdir", release,
                   "--job-name", "poker-eval-pilot" if args.pilot else "poker-eval", "--partition", "compsci",
                   "--nodes=1", "--ntasks=1", "--cpus-per-task=1", "--mem=4G", f"--time={args.minutes}",
                   f"--output={root}/logs/evaluation-%A_%a.log", f"--export=ALL,POKER_ROOT={root}"]
        if not args.pilot:
            command.append(f"--array=0-{cases - 1}%4")
        command += ["scripts/slurm/run.sh", "evaluate"]
        if args.pilot:
            command.append("--pilot")
        print(remote(args.host, command))
        return
    if args.workers < 1 or args.hours < 1 or args.memory_gb < 1:
        parser.error("workers, memory, and hours must be positive")
    gpu = args.device in ("cuda", "auto") or args.command in ("setup", "smoke", "benchmark", "pilot")
    command = ["sbatch", "--test-only" if args.test_only else "--parsable", "--chdir", release,
               "--job-name", f"poker-{args.command}", "--partition", "compsci-gpu" if gpu else "compsci",
               "--nodes=1", "--ntasks=1", f"--cpus-per-task={max(4, args.workers + 1)}", f"--mem={args.memory_gb}G",
               f"--time={args.hours}:00:00", "--signal=USR1@180", f"--output={root}/logs/{args.command}-%A_%a.log",
               f"--export=ALL,POKER_ROOT={root}"]
    if gpu:
        command.append("--gres=gpu:1" if args.gpu_type == "any" else f"--gres=gpu:{args.gpu_type}:1")
    if args.command == "train" and not args.test_only:
        command.append("--array=0-2%3")
    elif args.command == "train":
        print("Single-task scheduler estimate; production submits a three-task array.")
    if args.command == "setup":
        command.append("scripts/slurm/setup.sh")
    else:
        command += ["scripts/slurm/run.sh", args.command]
        if args.command in ("pilot", "train", "resume", "warmstart", "recovery"):
            if args.command == "recovery":
                command += ["--seed", str(args.seed), "--config", args.config]
                if args.checkpoint:
                    command += ["--init-policy", args.checkpoint]
                if args.bootstrap:
                    command.append("--bootstrap")
                if args.grouped_prior:
                    command.append("--grouped-prior")
            if args.command == "warmstart":
                checkpoint = args.checkpoint or "models/trained_policy.pt"
                if Path(checkpoint).is_absolute() or ".." in Path(checkpoint).parts or checkpoint not in state["files"]:
                    parser.error("warmstart checkpoint must be a synced release-relative file")
                for name in (checkpoint, "configs/ppo_draw_warmstart.json"):
                    if hashlib.sha256((REPO / name).read_bytes()).hexdigest() != state["files"].get(name):
                        parser.error("sync the warmstart checkpoint and configuration before submitting")
                command += ["--init-policy", checkpoint]
            if args.command == "resume":
                if not args.checkpoint:
                    parser.error("resume requires --checkpoint")
                command += ["--resume", args.checkpoint]
            command += ["--num-workers", str(args.workers), "--device", args.device]
            if args.updates is not None:
                command += ["--updates", str(args.updates)]
    print(remote(args.host, command))


if __name__ == "__main__":
    main()
