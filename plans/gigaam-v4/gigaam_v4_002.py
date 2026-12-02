#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.15.0",
#   "torchaudio==2.11.1",
#   "numpy==2.5.5",
#   "transformers==4.57.6",
#   "omegaconf==2.4.0",
#   "sentencepiece==0.2.3",
#   "safetensors==0.8.0",
#   "soundfile==0.14.0",
#   "huggingface-hub==0.36.2",
#   "tqdm==4.70.1",
# ]
# [tool.uv.sources]
# torch = [{ index = "pytorch-cpu", marker = "sys_platform != 'darwin'" }]
# torchaudio = [{ index = "pytorch-cpu", marker = "sys_platform != 'darwin'" }]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Reproduce CPU/F32 GigaAM-v4 parity against the pinned PyTorch author model.

No assets are downloaded by this program. See gigaam_v4_002.md for preparation,
the existing-environment invocation, report fields and exit statuses.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REFERENCE_REVISION = "e84a6071ff36230bcf8f9de380cb0cf60b4c950e"
CHECKPOINT_REVISION = "180301a192bb45bc2b2ca122e0d4aab24ffe7a96"
F32_SHA256 = "6cd32ae7ded4ec470075ac7acb79c248b64818f118c6913a96c4a81ae11cd745"
CHECKPOINT_SHA256 = {
    "config.json": "05bc09964ee47e29c1e926ef01d70978e3d686d102f1ca0324067bead88682ca",
    "modeling_gigaam.py": "dc0b2b56e98c55dddcce2ec6400ea8df3958883a700c153a869577bcf4f52db8",
    "model.safetensors": "2c38690c38edbd9dfc2190f1a2dacdcfbea2a692078457fc145a6034c031840a",
    "e2e_tokenizer.model": "f547bcb38e071694ef1ddb25d9d40c86b4ab88cd0b16ab9fd52f27dd52c48e39",
    "raw_tokenizer.model": "dcbe2598d1b374065091832970593a06065d498a43fbb1787de73e180d0556bc",
}
WAV_SHA256 = {
    "ru": "d325bb1879c0edc110b8bb04c8debef74f3575651632183ca249d1002281078e",
    "fleurs-en": "7835bd6ffb54ce38a2a9bcde3905ba424faed94d50a474f21a9cbe9209b869df",
    "ru-short": "9c3842abea451bf1254572400e885f7db89677ec0d350057da88c3401c257959",
}
STRICT_CASES = ("ru", "fleurs-en")
HELPER_PATH = "scripts/lib/gigaam_v4_hf.py"
TOLERANCE_PATH = "tests/tolerances/gigaam-v4.json"
MANIFEST_PATH = "tests/golden/gigaam/gigaam-v4-e2e-rnnt.manifest.json"
PACKAGES = (
    "torch", "torchaudio", "numpy", "transformers", "omegaconf", "sentencepiece",
    "safetensors", "soundfile", "huggingface-hub", "tqdm",
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"required asset is missing: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_file(path: Path, expected: str) -> dict[str, Any]:
    observed = sha256(path)
    if observed != expected:
        raise ValueError(f"SHA256 mismatch for {path}: expected {expected}, observed {observed}")
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": observed, "verified": True}


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def git(root: Path, *arguments: str) -> str:
    result = subprocess.run(["git", "-C", str(root), *arguments], capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError(f"git {' '.join(arguments)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def preflight(args: argparse.Namespace, names: list[str], report: dict[str, Any]) -> dict[str, Any]:
    root = args.reference_root
    head = git(root, "rev-parse", "HEAD")
    if head != REFERENCE_REVISION:
        raise ValueError(f"reference HEAD must be {REFERENCE_REVISION}, found {head}")
    used = [HELPER_PATH, TOLERANCE_PATH, MANIFEST_PATH, *(f"samples/{name}.wav" for name in names)]
    dirty = git(root, "diff", "--name-only", "HEAD", "--", *used)
    if dirty:
        raise ValueError(f"pinned reference inputs have local modifications: {dirty}")
    report["sources"] = {
        "reference_root": str(root),
        "reference_revision": head,
        "checkpoint_repo": "ai-sage/GigaAM-v4",
        "checkpoint_revision": CHECKPOINT_REVISION,
        "checkpoint": {name: verified_file(args.checkpoint / name, digest) for name, digest in CHECKPOINT_SHA256.items()},
        "native_model": verified_file(args.model, F32_SHA256),
        "audio": {name: verified_file(root / "samples" / f"{name}.wav", WAV_SHA256[name]) for name in names},
        "executable": {"path": str(args.executable), "sha256": sha256(args.executable)},
        "helper_sha256": sha256(root / HELPER_PATH),
        "tolerance_sha256": sha256(root / TOLERANCE_PATH),
    }
    manifest = json.loads((root / MANIFEST_PATH).read_text(encoding="utf-8"))
    if manifest["source_model"]["hf_revision"] != CHECKPOINT_REVISION:
        raise ValueError("reference manifest no longer names the expected checkpoint revision")
    if [case["audio"] for case in manifest["cases"]] != list(STRICT_CASES):
        raise ValueError("reference manifest's strict audio cases changed")
    values = json.loads((root / TOLERANCE_PATH).read_text(encoding="utf-8"))
    limits = {}
    for boundary in ("frontend.mel.out", "enc.out"):
        limits[boundary] = {key: float(values[boundary][key]) for key in ("max_abs", "mean_abs")}
        if not all(math.isfinite(value) and value > 0 for value in limits[boundary].values()):
            raise ValueError(f"invalid published tolerances for {boundary}")
    report["tolerances"] = limits
    return limits


def load_reference(root: Path, checkpoint: Path):
    # Import the original pinned helper; do not copy its state-loading or model
    # implementation. Checkpoint code and tensors have already been hashed.
    spec = importlib.util.spec_from_file_location("vibe_gigaam_v4_reference", root / HELPER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not import the pinned GigaAM reference helper")
    helper = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = helper
    spec.loader.exec_module(helper)
    if helper.REVISION != CHECKPOINT_REVISION or helper.REPO_ID != "ai-sage/GigaAM-v4":
        raise ValueError("reference helper's source pin changed")
    helper.check_revision(CHECKPOINT_REVISION)
    model, _ = helper.load_model(checkpoint, device="cpu")
    return model


def reference_case(model, audio: Path, output: Path, np, sf, torch) -> dict[str, Any]:
    output.mkdir()
    pcm, rate = sf.read(str(audio), dtype="float32", always_2d=False)
    if rate != 16000 or pcm.ndim != 1 or not 320 <= pcm.size <= 400000:
        raise ValueError(f"expected mono 16 kHz audio, 320..400000 samples: {audio}")
    if not np.isfinite(pcm).all():
        raise ValueError(f"nonfinite input samples: {audio}")
    signal = torch.from_numpy(pcm).unsqueeze(0)
    length = torch.tensor([signal.shape[-1]], dtype=torch.long)
    started = time.monotonic()
    with torch.inference_mode():
        mel, mel_length = model.preprocessor(signal, length)
        encoded, encoded_length = model.encoder(mel, mel_length)
        text, ids, frames = model.decodings["e2e"].decode(model.heads["e2e"], encoded, encoded_length)[0]
    # Both files use the native dump's layout. This is a transpose, not a
    # resampling, truncation or modification of the reference values.
    mel_array = np.ascontiguousarray(mel[0].detach().cpu().numpy(), dtype=np.float32)
    encoder_array = np.ascontiguousarray(encoded[0].transpose(0, 1).detach().cpu().numpy(), dtype=np.float32)
    np.save(output / "mel.npy", mel_array, allow_pickle=False)
    np.save(output / "encoder.npy", encoder_array, allow_pickle=False)
    result = {
        "text": str(text), "token_ids": [int(value) for value in ids], "token_frames": [int(value) for value in frames],
        "samples": int(pcm.size), "sample_rate": rate,
        "mel_shape": list(mel_array.shape), "encoder_shape": list(encoder_array.shape),
        "seconds": time.monotonic() - started,
    }
    write_json(output / "reference.json", result)
    return result


def native_case(args: argparse.Namespace, audio: Path, output: Path) -> dict[str, Any]:
    output.mkdir()
    env = os.environ.copy()
    env["GIGAAM_DUMP_DIR"] = str(output)
    command = [str(args.executable), str(args.model), str(audio), "--cpu", "--threads", "1", "--tokens"]
    started = time.monotonic()
    result = subprocess.run(command, env=env, capture_output=True, text=True, encoding="utf-8", timeout=args.timeout)
    (output / "stdout.txt").write_text(result.stdout, encoding="utf-8")
    (output / "stderr.txt").write_text(result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"native example exited {result.returncode}; see {output / 'stderr.txt'}")
    if "backend=cpu" not in result.stderr:
        raise RuntimeError("native example did not confirm the requested CPU backend")
    token_reports = []
    for line in result.stderr.splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and "token_ids" in item and "token_frames" in item:
            token_reports.append(item)
    if len(token_reports) != 1:
        raise RuntimeError(f"expected one native token JSON record, found {len(token_reports)}")
    tokens = token_reports[0]
    for key in ("token_ids", "token_frames"):
        if not isinstance(tokens[key], list) or any(type(value) is not int or value < 0 for value in tokens[key]):
            raise ValueError(f"invalid native {key}")
    if len(tokens["token_ids"]) != len(tokens["token_frames"]):
        raise ValueError("native token and frame counts differ")
    return {
        "text": result.stdout.rstrip("\r\n"),
        "token_ids": tokens["token_ids"], "token_frames": tokens["token_frames"],
        "seconds": time.monotonic() - started, "returncode": result.returncode, "command": command,
    }


def load_native_tensor(directory: Path, name: str, np):
    shape_path = directory / f"{name}.shape.json"
    data_path = directory / f"{name}.bin"
    shape = json.loads(shape_path.read_text(encoding="utf-8"))
    dims = shape["shape"]
    if shape.get("dtype") != "float32" or not isinstance(dims, list) or len(dims) != 2:
        raise ValueError(f"invalid native tensor descriptor: {shape_path}")
    if any(type(size) is not int or size <= 0 for size in dims):
        raise ValueError(f"invalid native tensor dimensions: {dims}")
    if data_path.stat().st_size != math.prod(dims) * 4:
        raise ValueError(f"native tensor file size does not match its shape: {data_path}")
    return np.fromfile(data_path, dtype="<f4").reshape(dims)


def tensor_comparison(reference, native, limits: dict[str, float], np) -> dict[str, Any]:
    shapes = {"reference_shape": list(reference.shape), "native_shape": list(native.shape)}
    if reference.shape != native.shape:
        return {**shapes, "within_tolerance": False, "error": "shape mismatch", "limits": limits}
    if not np.isfinite(reference).all() or not np.isfinite(native).all():
        return {**shapes, "within_tolerance": False, "error": "nonfinite tensor values", "limits": limits}
    difference = np.abs(native.astype(np.float64) - reference.astype(np.float64))
    maximum = float(difference.max())
    mean = float(difference.mean())
    index = tuple(int(value) for value in np.unravel_index(int(difference.argmax()), difference.shape))
    return {
        **shapes, "max_abs": maximum, "mean_abs": mean, "p99_abs": float(np.quantile(difference, 0.99)),
        "limits": limits, "within_tolerance": maximum <= limits["max_abs"] and mean <= limits["mean_abs"],
        "max_error_index": list(index), "reference_value_at_max": float(reference[index]),
        "native_value_at_max": float(native[index]),
    }


def evaluate_case(args, name: str, model, limits, np, sf, torch) -> dict[str, Any]:
    case_dir = args.output / name
    case_dir.mkdir()
    result: dict[str, Any] = {"case": name, "strict": name in STRICT_CASES, "status": "ERROR"}
    try:
        audio = args.reference_root / "samples" / f"{name}.wav"
        reference = reference_case(model, audio, case_dir / "reference", np, sf, torch)
        native = native_case(args, audio, case_dir / "native")
        comparisons = {}
        for filename, boundary in (("mel", "frontend.mel.out"), ("encoder", "enc.out")):
            expected = np.load(case_dir / "reference" / f"{filename}.npy", allow_pickle=False)
            observed = load_native_tensor(case_dir / "native", filename, np)
            comparisons[boundary] = tensor_comparison(expected, observed, limits[boundary], np)
        exact = {key: reference[key] == native[key] for key in ("text", "token_ids", "token_frames")}
        passed = all(exact.values()) and all(item["within_tolerance"] for item in comparisons.values())
        result.update({
            "status": "PASS" if passed else ("FAIL" if result["strict"] else "EXPLORATORY_DEVIATION"),
            "passed": passed, "exact": exact, "tensors": comparisons,
            "reference": reference, "native": native,
        })
    except Exception as error:
        result.update({"passed": False, "error_type": type(error).__name__, "error": str(error)})
    write_json(case_dir / "result.json", result)
    return result


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("reference-root", "checkpoint", "model", "executable", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--extra-case", action="append", choices=["ru-short"], default=[],
                        help="report this additional clip as exploratory, with unchanged published limits")
    parser.add_argument("--timeout", type=float, default=600, help="native subprocess timeout per case, seconds")
    args = parser.parse_args()
    for name in ("reference_root", "checkpoint", "model", "executable", "output"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    return args


def main() -> int:
    args = arguments()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        print(f"error: --output must be a new or empty directory: {args.output}", file=sys.stderr)
        return 2
    args.output.mkdir(parents=True, exist_ok=True)
    names = [*STRICT_CASES, *dict.fromkeys(args.extra_case)]
    report: dict[str, Any] = {
        "schema": "vibe-gigaam-v4-parity-v1", "started_at": now(), "status": "ERROR",
        "strict_cases": list(STRICT_CASES), "exploratory_cases": names[len(STRICT_CASES):],
        "scope": "CPU F32, offline E2E RNN-T; exact text/IDs/frames and mel/encoder output boundaries",
        "environment": {"python": sys.version, "platform": platform.platform(), "machine": platform.machine()},
        "cases": [],
    }
    exit_code = 2
    try:
        limits = preflight(args, names, report)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import numpy as np
        import soundfile as sf
        import torch

        report["environment"]["packages"] = {name: importlib.metadata.version(name) for name in PACKAGES}
        torch.manual_seed(0)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True, warn_only=True)
        report["environment"].update({"device": "cpu", "dtype": "float32", "torch_threads": 1,
                                       "torch_interop_threads": 1, "deterministic_warn_only": True})
        model = load_reference(args.reference_root, args.checkpoint)
        for name in names:
            print(f"parity: {name}", flush=True)
            case = evaluate_case(args, name, model, limits, np, sf, torch)
            report["cases"].append(case)
            print(f"{name}: {case['status']}", flush=True)
        strict_ok = all(case["passed"] for case in report["cases"] if case["strict"])
        extra_ok = all(case["passed"] for case in report["cases"] if not case["strict"])
        report["strict_status"] = "PASS" if strict_ok else "FAIL"
        report["exploratory_status"] = "NOT_RUN" if not args.extra_case else ("PASS" if extra_ok else "DEVIATION")
        if any(case["status"] == "ERROR" for case in report["cases"]):
            report["status"], exit_code = "ERROR", 2
        elif not strict_ok:
            report["status"], exit_code = "FAIL", 1
        elif not extra_ok:
            report["status"], exit_code = "PASS_WITH_EXPLORATORY_DEVIATIONS", 3
        else:
            report["status"], exit_code = "PASS", 0
    except Exception as error:
        report.update({"error_type": type(error).__name__, "error": str(error)})
    report.update({"finished_at": now(), "exit_code": exit_code})
    write_json(args.output / "report.json", report)
    print(json.dumps({"status": report["status"], "exit_code": exit_code, "report": str(args.output / "report.json")}))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
