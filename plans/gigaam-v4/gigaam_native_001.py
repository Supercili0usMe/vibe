# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Download verified fixtures and run GigaAM native CPU smoke tests.

Run with uv. Assets and built binaries are mandatory for `smoke`: nothing is
silently skipped when a model, tool, fixture or test is missing.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.request import Request, urlopen


REPO = Path(__file__).resolve().parents[2]
SERVER = REPO / "server"
FIXTURE_COMMIT = "e84a6071ff36230bcf8f9de380cb0cf60b4c950e"
FIXTURE_BASE = f"https://raw.githubusercontent.com/nikita-ashihmin/transcribe.cpp/{FIXTURE_COMMIT}/samples"
MODEL = "gigaam-v4-e2e-rnnt-Q8_0.gguf"
VAD = "ggml-silero-v6.2.0.bin"
ASSETS = {
    MODEL: (
        f"https://huggingface.co/70sh1/gigaam-v4-e2e-rnnt-gguf/resolve/main/{MODEL}",
        255076352,
        "debd6179b9948beba5c60c0944285e577f732610dd50dee1233884e4b46e3e29",
    ),
    VAD: (
        f"https://huggingface.co/ggml-org/whisper-vad/resolve/main/{VAD}",
        885098,
        "2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987",
    ),
    "ru.wav": (
        f"{FIXTURE_BASE}/ru.wav",
        144044,
        "d325bb1879c0edc110b8bb04c8debef74f3575651632183ca249d1002281078e",
    ),
    "fleurs-en.wav": (
        f"{FIXTURE_BASE}/fleurs-en.wav",
        337964,
        "7835bd6ffb54ce38a2a9bcde3905ba424faed94d50a474f21a9cbe9209b869df",
    ),
}
# Author HF reference: ai-sage/GigaAM-v4@180301a192bb45bc2b2ca122e0d4aab24ffe7a96,
# float32, one CPU thread. The Q8_0 artifact reproduces these complete strings.
CASES = (
    ("ru", "ru.wav", "Важно различать глаголы и дополнения."),
    (
        "en",
        "fleurs-en.wav",
        "However, due to the slow communication channels styles in the West could lag behind by 25 to 30 years.",
    ),
)
SERVER_TEST = "engine::gigaam::tests::native_gigaam_reaches_the_server_and_emits_the_final_segments"


def verify(path: Path, size: int, expected_sha: str) -> None:
    if path.stat().st_size != size:
        raise ValueError(f"{path}: expected {size} bytes, found {path.stat().st_size}")
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected_sha:
        raise ValueError(f"{path}: SHA-256 mismatch: expected {expected_sha}, found {actual}")


def prepare(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, (url, size, sha) in ASSETS.items():
        destination = directory / name
        if destination.exists():
            verify(destination, size, sha)
            print(f"Verified {name}", flush=True)
            continue
        print(f"Downloading {name}", flush=True)
        temporary = None
        try:
            request = Request(url, headers={"User-Agent": "Vibe-GigaAM-native-validation/1"})
            with urlopen(request, timeout=60) as response:
                with tempfile.NamedTemporaryFile(dir=directory, suffix=".partial", delete=False) as target:
                    temporary = Path(target.name)
                    received = 0
                    while block := response.read(1024 * 1024):
                        received += len(block)
                        if received > size:
                            raise ValueError(f"{name}: download exceeds the pinned size")
                        target.write(block)
            verify(temporary, size, sha)
            temporary.replace(destination)
            print(f"Verified {name}", flush=True)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def checked(command: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    print(f"Running: {subprocess.list2cmdline(command)}", flush=True)
    result = subprocess.run(command, cwd=SERVER, env=env, capture_output=True, text=True, encoding="utf-8", check=False)
    if result.stdout:
        print(result.stdout, end="", flush=True)
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr, flush=True)
    if result.returncode:
        raise RuntimeError(f"command failed with exit code {result.returncode}: {command[0]}")
    return result


def release_directory() -> Path:
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", SERVER / "target"))
    if not target_dir.is_absolute():
        target_dir = SERVER / target_dir
    build_target = os.environ.get("CARGO_BUILD_TARGET")
    if build_target:
        target_dir /= build_target
    return target_dir / "release"


def smoke(directory: Path) -> None:
    for name, (_, size, sha) in ASSETS.items():
        verify(directory / name, size, sha)
    extension = ".exe" if os.name == "nt" else ""
    release = release_directory()
    example = release / "examples" / f"transcribe{extension}"
    server = release / f"vibe-server{extension}"
    for executable in (example, server):
        if not executable.is_file():
            raise FileNotFoundError(f"build the native example and server first: {executable}")

    model, vad = str(directory / MODEL), str(directory / VAD)
    for language, filename, expected in CASES:
        audio = str(directory / filename)
        # A complete one-chunk inference, with the example's strict equality
        # assertion and cancellation check. CPU is explicit on every platform.
        result = checked([
            str(example), model, audio, "--cpu", "--threads", "1",
            "--language", language, "--expect", expected,
        ])
        if "backend=cpu" not in result.stderr:
            raise RuntimeError("the native example did not confirm CPU inference")

        # Exercise the actual server CLI and its VAD adapter as well. A
        # substring match would miss missing prefixes or duplicated sentences.
        result = checked([
            str(server), "transcribe", model, audio, "--no-gpu",
            "--threads", "1", "--language", language, "--vad-model", vad,
        ])
        if result.stdout.strip() != expected:
            raise AssertionError(f"{filename}: server transcript mismatch: expected {expected!r}, got {result.stdout.strip()!r}")

        # `--ignored --exact` runs the real-model test rather than leaving it
        # ignored in the ordinary unit-test step. Require one executed test so
        # a renamed filter cannot silently produce a green, zero-test run.
        environment = dict(os.environ)
        environment.update({
            "VIBE_TEST_GIGAAM_MODEL": model,
            "VIBE_TEST_GIGAAM_AUDIO": audio,
            "VIBE_TEST_VAD_MODEL": vad,
            "VIBE_TEST_GIGAAM_LANGUAGE": language,
            "VIBE_TEST_GIGAAM_EXPECTED": expected,
        })
        result = checked([
            "cargo", "test", "--locked", "--release", "-p", "vibe-server", "--bin", "vibe-server",
            SERVER_TEST, "--", "--ignored", "--exact", "--nocapture",
        ], environment)
        if not re.search(r"test result: ok\. 1 passed; 0 failed; 0 ignored;", result.stdout):
            raise RuntimeError("the explicit server integration test did not execute exactly once")
        print(f"PASS: {language} exact transcript, CPU runtime, VAD, callbacks and cancellation", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "smoke"))
    parser.add_argument("--assets", type=Path, required=True, help="directory for the four verified fixtures")
    args = parser.parse_args()
    directory = args.assets.resolve()
    if args.command == "prepare":
        prepare(directory)
    else:
        smoke(directory)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, AssertionError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        raise SystemExit(1) from error
