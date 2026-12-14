#!/usr/bin/env python3
"""Check a Pika-6 pair and print comparable server, VAE, step and wall timings."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ARCHIVE = Path(__file__).resolve().parents[1] / "experiments/2026-12-14-m4-480p"


def require(condition, why):
    if not condition:
        raise ValueError(why)


def read(folder, mode):
    meta = json.loads((folder / f"{mode}.json").read_text())
    log = (folder / f"{mode}.log").read_text()
    video = folder / f"{mode}.mp4"
    with video.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == meta["mp4_sha256"],
                f"{mode}: MP4 checksum mismatch")
    job = meta["job"]
    require(meta["run"] == mode and job["status"] == "completed" and job["id"] in log,
            f"{mode}: job mismatch")
    require(meta["profile_ops"] is False, f"{mode}: profiling enabled")
    require(job["size"] == meta["request"]["size"] and job["seed"] == int(meta["request"]["seed"]),
            f"{mode}: job does not match request")
    if mode == "B":
        require(meta["config"] == json.loads((ARCHIVE / "B.json").read_text())["config"]
                and "Pika-Sparse" in log and "residual=1" in log and "tau=0.70" in log,
                "B: unexpected sparse policy")
    else:
        require(meta["config"] == "dense" and "density=1.0000" in log and "Pika-Sparse" not in log,
                "Dense: full attention not confirmed")
    matches = re.findall(r"H3 decode (\d+) frames wall ([\d.]+)s gpu [\d.]+s nonfinite (\d+)", log)
    require(len(matches) == 1 and matches[0][0] == "107" and matches[0][2] == "0",
            f"{mode}: check decoded frame count or nonfinite values")
    steps = re.findall(r"H3 step (\d)/6 wall ([\d.]+)s", log)
    require([i for i, _ in steps] == list("123456"), f"{mode}: missing step")
    samples = [json.loads(x) for x in (folder / f"{mode}-power.jsonl").read_text().splitlines()]
    require(samples and all("AC Power" in x["source"] for x in samples), f"{mode}: check power")
    wall = meta["finish"]["unix"] - meta["start"]["unix"]
    awake = meta["finish"]["awake"] - meta["start"]["awake"]
    require(abs(wall - awake) < 1, f"{mode}: check sleep or clock change")
    profile = re.search(r"H3 video profile (.*)", log)
    require(profile, f"{mode}: missing GPU profile")
    timings = {k: x["seconds"] for k, x in job["phases"].items()}
    timings["VAE core"] = float(matches[0][1])
    timings["steps 1-2"] = sum(float(t) for _, t in steps[:2])
    timings["steps 3-6"] = sum(float(t) for _, t in steps[2:])
    timings["client"] = wall
    print(f"{mode}: {profile[1]}, {len(samples)} AC samples, wall - awake = {wall - awake:+.3f}s")
    return meta, profile[1], timings


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pair", type=Path, nargs="?", default=ARCHIVE)
    ap.add_argument("--baseline480", type=Path, help="Directory with a matching 480p Dense run")
    args = ap.parse_args()
    dense, device, d = read(args.pair, "Dense")
    sparse, other_device, b = read(args.pair, "B")
    common = ("model", "encoder_bits", "binary", "metallib", "model_json")
    require(device == other_device and all(dense[k] == sparse[k] for k in (*common, "request")),
            "Device, build, model or request differs between runs")
    print(f"{'Seconds':13} {'Dense':>10} {'B':>10} {'Dense - B':>10}")
    for k in ("total", "denoise", "steps 1-2", "steps 3-6", "decode", "VAE core", "client"):
        print(f"{k:13} {d[k]:10.3f} {b[k]:10.3f} {d[k] - b[k]:10.3f}")
    print(f"Server time saved: {100 * (1 - b['total']/d['total']):.2f}% "
          f"(speedup {d['total']/b['total']:.3f}x)")
    if args.baseline480:
        base, hw, ref = read(args.baseline480, "Dense")
        require(hw == device and all(base[k] == dense[k] for k in common)
                and dense["request"]["size"] == "1344x768"
                and base["request"] == dict(dense["request"], size="832x480"),
                "480p baseline must share device, build, model and prompt with 768p pair")
        print(f"768p B / 480p Dense: {b['total']/ref['total']:.3f}x "
              f"({b['total']-ref['total']:+.3f}s)")


if __name__ == "__main__":
    main()
