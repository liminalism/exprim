#!/usr/bin/env python3
"""Long-running Google Colab / Linux libFuzzer orchestrator for `exprim`.

Features:
- Installs nightly Rust + cargo-fuzz + build deps (`--setup`).
- Resumes corpora from a Google Drive directory (`--drive-dir`) and checkpoints
  corpora, crash artifacts, `status.json`, and `crashes.md` after every round.
- Weighted round-robin schedule prioritizing structure-aware full-surface and
  resource-limit stress targets alongside raw-byte PDF, font, and codec targets.
- Passes `fuzz/pdf.dict` automatically to raw PDF targets.
- Defaults to AddressSanitizer (`--sanitizer=address`) with `-rss_limit_mb=4096`
  and `-timeout=10`, with `--sanitizer=none` for maximum throughput.
- Auto-minimizes newly discovered crashes via `cargo +nightly fuzz tmin` (60s cap).
- Optional Stage 2 differential check (`--diff-mupdf`) comparing `exprim`
  against PyMuPDF (`fitz`) over evolved PDF corpora to flag silent blanking.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class TargetSpec:
    name: str
    weight: int
    use_pdf_dict: bool
    max_len: int
    tier: int
    is_pdf_corpus: bool = False


ALL_TARGETS: List[TargetSpec] = [
    # Tier 1: high-leverage structure-aware + full-surface + new subsystems
    TargetSpec("structured_pdf_full", 3, False, 65536, 1, False),
    TargetSpec("structured_limits_stress", 2, False, 4096, 1, False),
    TargetSpec("session_multipage", 2, True, 1048576, 1, True),
    TargetSpec("print_and_prepress", 2, True, 1048576, 1, True),
    TargetSpec("doctor_full", 1, True, 1048576, 1, True),
    TargetSpec("image_jpx", 1, False, 262144, 1, False),
    TargetSpec("font_parse", 1, False, 262144, 1, False),
    # Tier 2: existing focused targets
    TargetSpec("open_render", 1, True, 1048576, 2, True),
    TargetSpec("content_compile", 1, True, 524288, 2, True),
    TargetSpec("structure_load", 1, True, 524288, 2, True),
    TargetSpec("text_extract", 1, True, 524288, 2, True),
    TargetSpec("image_jpeg", 1, False, 262144, 2, False),
    TargetSpec("image_jbig2", 1, False, 262144, 2, False),
    TargetSpec("image_ccitt", 1, False, 262144, 2, False),
    TargetSpec("icc_profile", 1, False, 262144, 2, False),
    TargetSpec("structure_decode", 1, True, 262144, 2, False),
    TargetSpec("syntax_lexer", 1, True, 262144, 2, False),
]

TARGET_BY_NAME: Dict[str, TargetSpec] = {t.name: t for t in ALL_TARGETS}
STOP_REQUESTED = False


def handle_signal(signum: int, _frame: object) -> None:
    global STOP_REQUESTED
    print(f"\n[run_fuzz] received signal {signum}; finishing checkpoint and stopping...", flush=True)
    STOP_REQUESTED = True


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(
    cmd: List[str],
    cwd: Path,
    env: Optional[Dict[str, str]] = None,
    dry_run: bool = False,
    check: bool = True,
    timeout: Optional[int] = None,
) -> subprocess.CompletedProcess[str]:
    print(f"[cmd] ({cwd}) $ {' '.join(cmd)}", flush=True)
    if dry_run:
        return subprocess.CompletedProcess(cmd, 0, "", "")
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        check=check,
        timeout=timeout,
        text=True,
    )


def ensure_cargo_in_path(env: Dict[str, str]) -> Dict[str, str]:
    cargo_bin = str(Path.home() / ".cargo" / "bin")
    path = env.get("PATH", "")
    if cargo_bin not in path.split(os.pathsep):
        env["PATH"] = cargo_bin + os.pathsep + path
    return env


def setup_environment(repo_dir: Path, env: Dict[str, str], install_mupdf: bool, dry_run: bool) -> None:
    print("[setup] checking Rust nightly, cargo-fuzz, and seed corpora...", flush=True)
    if not shutil.which("rustup", path=env.get("PATH")):
        run_cmd(
            ["bash", "-lc", "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable"],
            cwd=repo_dir,
            env=env,
            dry_run=dry_run,
        )
    run_cmd(["rustup", "toolchain", "install", "nightly", "--profile", "minimal", "--no-self-update"], cwd=repo_dir, env=env, dry_run=dry_run)
    run_cmd(["rustup", "component", "add", "llvm-tools-preview", "--toolchain", "nightly"], cwd=repo_dir, env=env, dry_run=dry_run, check=False)

    if not shutil.which("cargo-fuzz", path=env.get("PATH")):
        run_cmd(["cargo", "install", "cargo-fuzz", "--locked"], cwd=repo_dir, env=env, dry_run=dry_run)

    # Ensure compact deterministic seeds exist.
    run_cmd(
        ["cargo", "run", "--manifest-path", "fuzz/Cargo.toml", "--no-default-features", "--bin", "gen_seeds"],
        cwd=repo_dir,
        env=env,
        dry_run=dry_run,
    )

    if install_mupdf:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "pymupdf"], cwd=repo_dir, env=env, dry_run=dry_run)


def sync_dir_additive(src: Path, dst: Path, dry_run: bool) -> int:
    if not src.exists():
        return 0
    copied = 0
    if not dry_run:
        dst.mkdir(parents=True, exist_ok=True)
    for item in src.rglob("*"):
        if not item.is_file():
            continue
        rel = item.relative_to(src)
        target = dst / rel
        if target.exists() and target.stat().st_size == item.stat().st_size:
            continue
        if not dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)
        copied += 1
    return copied


def list_artifacts(artifacts_root: Path) -> List[Path]:
    if not artifacts_root.exists():
        return []
    found: List[Path] = []
    for p in sorted(artifacts_root.rglob("*")):
        if not p.is_file():
            continue
        name = p.name
        if name.startswith(("crash-", "oom-", "timeout-", "slow-unit-", "minimized-from-")):
            found.append(p)
    return found


def minimize_new_crashes(
    fuzz_dir: Path,
    target: str,
    before: set[Path],
    tmin_secs: int,
    sanitizer: str,
    env: Dict[str, str],
    dry_run: bool,
) -> List[Path]:
    target_art = fuzz_dir / "artifacts" / target
    after = set(list_artifacts(target_art))
    new_files = sorted(after - before)
    if not new_files or tmin_secs <= 0:
        return new_files

    for art in new_files:
        if art.name.startswith(("minimized-from-", "timeout-", "slow-unit-")):
            continue
        cmd = [
            "cargo",
            "+nightly",
            "fuzz",
            "tmin",
            f"--sanitizer={sanitizer}",
            target,
            str(art),
            "--",
            f"-max_total_time={tmin_secs}",
        ]
        try:
            run_cmd(cmd, cwd=fuzz_dir, env=env, dry_run=dry_run, check=False, timeout=tmin_secs + 30)
        except subprocess.TimeoutExpired:
            print(f"[tmin] timed out minimizing {art.name}; keeping original artifact.", flush=True)
    return sorted(set(list_artifacts(target_art)) - before)


def build_fuzz_cmd(
    target: TargetSpec,
    fuzz_dir: Path,
    duration_secs: int,
    workers: int,
    sanitizer: str,
    rss_limit_mb: int,
    timeout_secs: int,
) -> List[str]:
    cmd = [
        "cargo",
        "+nightly",
        "fuzz",
        "run",
        f"--sanitizer={sanitizer}",
        target.name,
        "--",
        f"-max_total_time={duration_secs}",
        f"-rss_limit_mb={rss_limit_mb}",
        f"-timeout={timeout_secs}",
        f"-max_len={target.max_len}",
        "-print_final_stats=1",
    ]
    if target.use_pdf_dict:
        cmd.append(f"-dict={fuzz_dir / 'pdf.dict'}")
    if workers > 1:
        cmd.extend([
            f"-fork={workers}",
            "-ignore_crashes=1",
            "-ignore_timeouts=1",
            "-ignore_ooms=1",
        ])
    else:
        cmd.append("-keep_going=1")
    return cmd


def write_status_and_crash_reports(
    fuzz_dir: Path,
    drive_dir: Optional[Path],
    status: Dict[str, object],
    dry_run: bool,
) -> None:
    artifacts_root = fuzz_dir / "artifacts"
    artifacts = list_artifacts(artifacts_root)
    status["updated_at"] = utc_now()
    status["artifact_count"] = len(artifacts)

    corpus_counts: Dict[str, int] = {}
    corpus_root = fuzz_dir / "corpus"
    if corpus_root.exists():
        for sub in sorted(corpus_root.iterdir()):
            if sub.is_dir():
                corpus_counts[sub.name] = sum(1 for f in sub.iterdir() if f.is_file())
    status["corpus_counts"] = corpus_counts

    lines = [
        "# Exprim Fuzzing Crash & Finding Summary",
        "",
        f"- Updated: `{status['updated_at']}`",
        f"- Completed rounds: `{status.get('rounds_completed', 0)}`",
        f"- Total artifacts: `{len(artifacts)}`",
        "",
    ]
    if not artifacts:
        lines.append("No crash/timeout/OOM artifacts recorded yet.")
    else:
        lines.append("| Target | Artifact | Bytes | SHA-256 (short) | Local Repro |")
        lines.append("| --- | --- | ---: | --- | --- |")
        for art in artifacts:
            rel = art.relative_to(artifacts_root)
            target = rel.parts[0] if len(rel.parts) > 1 else "unknown"
            size = art.stat().st_size
            digest = sha256_file(art)[:12]
            if target == "structured_pdf_full":
                repro = f"`corpus_check {art.name} --structured --check-oracles --dump-pdf repro.pdf`"
            elif target == "structured_limits_stress":
                repro = f"`corpus_check {art.name} --stress --check-oracles --dump-pdf repro.pdf`"
            elif target in {"session_multipage", "print_and_prepress", "doctor_full", "open_render"}:
                repro = f"`corpus_check {art.name} --check-oracles`"
            else:
                repro = f"`cargo +nightly fuzz run {target} fuzz/artifacts/{rel.as_posix()}`"
            lines.append(f"| `{target}` | `{art.name}` | {size} | `{digest}` | {repro} |")

    report_md = "\n".join(lines) + "\n"
    report_json = json.dumps(status, indent=2) + "\n"

    if dry_run:
        return

    (fuzz_dir / "status.json").write_text(report_json, encoding="utf-8")
    (fuzz_dir / "crashes.md").write_text(report_md, encoding="utf-8")

    if drive_dir is not None:
        drive_dir.mkdir(parents=True, exist_ok=True)
        (drive_dir / "status.json").write_text(report_json, encoding="utf-8")
        (drive_dir / "crashes.md").write_text(report_md, encoding="utf-8")
        sync_dir_additive(fuzz_dir / "corpus", drive_dir / "corpus", dry_run=False)
        sync_dir_additive(fuzz_dir / "artifacts", drive_dir / "artifacts", dry_run=False)


def run_mupdf_diff_sweep(
    repo_dir: Path,
    fuzz_dir: Path,
    drive_dir: Optional[Path],
    targets: List[TargetSpec],
    env: Dict[str, str],
    dry_run: bool,
) -> List[Dict[str, object]]:
    """Stage 2: compare `exprim` vs PyMuPDF (`fitz`) over evolved PDF corpora."""
    pdf_dirs = [fuzz_dir / "corpus" / t.name for t in targets if t.is_pdf_corpus]
    if not pdf_dirs:
        pdf_dirs = [fuzz_dir / "corpus" / "session_multipage"]

    print(f"[diff-mupdf] sweeping {len(pdf_dirs)} PDF corpus dir(s)...", flush=True)
    if dry_run:
        for d in pdf_dirs:
            print(f"[diff-mupdf] would run corpus_check + fitz comparison on {d}", flush=True)
        return []

    try:
        import fitz  # type: ignore[import-not-found]
    except ImportError:
        print("[diff-mupdf] PyMuPDF (`fitz`) not installed; run `pip install pymupdf` or pass --setup.", flush=True)
        return []
    try:
        fitz.TOOLS.mupdf_display_errors(False)
        fitz.TOOLS.mupdf_display_warnings(False)
    except Exception:
        pass

    work_dir = fuzz_dir / "diff_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    findings: List[Dict[str, object]] = []

    for corpus_dir in pdf_dirs:
        if not corpus_dir.exists():
            continue
        out_json = work_dir / f"{corpus_dir.name}_exprim.json"
        run_cmd(
            [
                "cargo",
                "run",
                "--manifest-path",
                "fuzz/Cargo.toml",
                "--no-default-features",
                "--release",
                "--bin",
                "corpus_check",
                "--",
                str(corpus_dir),
                "--out-json",
                str(out_json),
                "--dpi",
                "72",
                "--max-pages",
                "3",
            ],
            cwd=repo_dir,
            env=env,
            check=False,
        )
        if not out_json.exists():
            continue
        records = json.loads(out_json.read_text(encoding="utf-8"))
        for rec in records:
            pdf_path = corpus_dir / rec["file"]
            if not pdf_path.exists() or not rec.get("opened"):
                continue
            findings.extend(compare_one_pdf_with_fitz(fitz, pdf_path, rec))

    out_path = fuzz_dir / "diff_findings.json"
    out_path.write_text(json.dumps(findings, indent=2) + "\n", encoding="utf-8")
    if drive_dir is not None:
        drive_dir.mkdir(parents=True, exist_ok=True)
        (drive_dir / "diff_findings.json").write_text(json.dumps(findings, indent=2) + "\n", encoding="utf-8")
    print(f"[diff-mupdf] complete: {len(findings)} silent-blanking candidate(s) written to {out_path}", flush=True)
    return findings


def compare_one_pdf_with_fitz(fitz_mod: object, pdf_path: Path, rec: Dict[str, object]) -> List[Dict[str, object]]:
    findings: List[Dict[str, object]] = []
    try:
        doc = fitz_mod.open(str(pdf_path))  # type: ignore[attr-defined]
    except Exception:
        return findings

    try:
        page_total = len(doc)
        for page_rec in rec.get("pages", []):  # type: ignore[union-attr]
            if page_rec.get("has_dropped_content"):
                continue
            if page_rec.get("non_white_ratio", 1.0) >= 0.0005:
                continue
            p_idx = int(page_rec["page"])
            if p_idx >= page_total:
                continue
            try:
                page = doc[p_idx]
                pix = page.get_pixmap(dpi=72, alpha=False)
            except Exception:
                continue
            samples = pix.samples
            n_px = max(1, pix.width * pix.height)
            # Fast path: if every pixel is pure white (0xFF), skip detailed scan.
            if samples.count(b"\xff\xff\xff") == n_px:
                continue
            # Count pixels where any channel is < 252 using memoryview slices.
            mv = memoryview(samples)
            non_white = sum(
                1 for r, g, b in zip(mv[0::3], mv[1::3], mv[2::3])
                if r < 252 or g < 252 or b < 252
            )
            mupdf_ratio = non_white / n_px
            if mupdf_ratio > 0.01:
                findings.append(
                    {
                        "file": str(pdf_path),
                        "page": p_idx,
                        "exprim_non_white_ratio": page_rec["non_white_ratio"],
                        "mupdf_non_white_ratio": round(mupdf_ratio, 5),
                        "exprim_report_blank": page_rec["blank"],
                        "exprim_has_dropped_content": page_rec["has_dropped_content"],
                    }
                )
    except Exception:
        return findings
    finally:
        doc.close()
    return findings


def resolve_targets(spec: str) -> List[TargetSpec]:
    key = spec.strip().lower()
    if key in ("default", "all"):
        return list(ALL_TARGETS)
    if key == "tier1":
        return [t for t in ALL_TARGETS if t.tier == 1]
    if key == "tier2":
        return [t for t in ALL_TARGETS if t.tier == 2]
    chosen: List[TargetSpec] = []
    for raw in spec.split(","):
        name = raw.strip()
        if not name:
            continue
        if name not in TARGET_BY_NAME:
            valid = ", ".join(TARGET_BY_NAME.keys())
            raise SystemExit(f"unknown fuzz target '{name}'. valid targets: {valid}")
        chosen.append(TARGET_BY_NAME[name])
    if not chosen:
        raise SystemExit("no fuzz targets selected")
    return chosen


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    default_repo = Path(__file__).resolve().parents[2]
    default_workers = max(1, min(os.cpu_count() or 2, 8))

    p = argparse.ArgumentParser(description="Colab / Linux long-running fuzzer orchestrator for exprim.")
    p.add_argument("--repo-dir", type=Path, default=default_repo, help="Path to exprim repository root.")
    p.add_argument("--drive-dir", type=Path, default=None, help="Persistent checkpoint directory (e.g. Google Drive).")
    p.add_argument("--cache-target-on-drive", action="store_true", help="Point CARGO_TARGET_DIR inside --drive-dir.")
    p.add_argument("--setup", action="store_true", help="Install rustup nightly, cargo-fuzz, and generate seed corpora.")
    p.add_argument("--setup-only", action="store_true", help="Run --setup (and optionally pre-build targets) then exit without fuzzing.")
    p.add_argument("--prebuild", action="store_true", help="Pre-build all selected fuzz targets before fuzzing (or during --setup-only).")
    p.add_argument("--targets", default="default", help="Target preset (`default`, `tier1`, `tier2`) or comma-separated names.")
    p.add_argument("--round-secs", type=int, default=900, help="Base seconds per target round (multiplied by weight).")
    p.add_argument("--flat-weights", action="store_true", help="Ignore target weights; run every target for --round-secs.")
    p.add_argument("--total-hours", type=float, default=8.0, help="Total campaign wall-clock hours (0 = one pass over targets).")
    p.add_argument("--workers", type=int, default=default_workers, help="Parallel libFuzzer fork workers.")
    p.add_argument("--sanitizer", choices=["address", "none"], default="address", help="libFuzzer sanitizer mode.")
    p.add_argument("--rss-limit-mb", type=int, default=4096, help="libFuzzer -rss_limit_mb limit.")
    p.add_argument("--timeout", type=int, default=10, help="libFuzzer per-input timeout in seconds.")
    p.add_argument("--tmin-secs", type=int, default=60, help="Max seconds to auto-minimize each newly discovered crash.")
    p.add_argument("--diff-mupdf", action="store_true", help="Run Stage 2 PyMuPDF differential sweep after fuzzing.")
    p.add_argument("--wsl", action="store_true", help="When invoked from Windows, re-exec inside WSL Linux automatically.")
    p.add_argument("--smoke", action="store_true", help="Quick 15s/target single-pass smoke run on all Tier-1 targets.")
    p.add_argument("--dry-run", action="store_true", help="Print planned commands without executing.")
    return p.parse_args(argv)


def windows_path_to_wsl(path: Path) -> str:
    s = str(path.resolve())
    if len(s) >= 2 and s[1] == ":":
        drive = s[0].lower()
        rest = s[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return s.replace("\\", "/")


def reexec_in_wsl(repo_dir: Path, raw_argv: List[str]) -> int:
    wsl_repo = windows_path_to_wsl(repo_dir)
    filtered = [a for a in raw_argv if a != "--wsl"]
    quoted = " ".join(shlex.quote(a) for a in filtered)
    script = (
        f'export PATH="$HOME/.cargo/bin:$PATH"; '
        f'export CARGO_TARGET_DIR="${{CARGO_TARGET_DIR:-$HOME/.cache/exprim-fuzz-target}}"; '
        f"cd {shlex.quote(wsl_repo)} && python3 fuzz/colab/run_fuzz.py {quoted}"
    )
    print(f"[wsl] delegating to WSL Linux in {wsl_repo}...", flush=True)
    proc = subprocess.run(["wsl", "bash", "-lc", script], check=False)
    return proc.returncode


def running_in_wsl_on_windows_mount(repo_dir: Path) -> bool:
    if sys.platform != "linux":
        return False
    try:
        version = Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False
    return "microsoft" in version and str(repo_dir).startswith("/mnt/")


def main(argv: Optional[List[str]] = None) -> int:
    global STOP_REQUESTED
    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(raw_argv)

    if sys.platform == "win32":
        if args.wsl:
            return reexec_in_wsl(args.repo_dir, raw_argv)
        if not args.dry_run:
            print(
                "[run_fuzz] ERROR: cargo-fuzz / libFuzzer cannot link or run on native Windows MSVC.\n"
                "  - To run locally from Windows via WSL Linux, pass --wsl:\n"
                "      python3 fuzz/colab/run_fuzz.py --wsl --setup --smoke --drive-dir /tmp/exprim-fuzz\n"
                "  - To run on Google Colab, run this script inside a Colab Linux shell/notebook\n"
                "    (see fuzz/colab/exprim_fuzz.ipynb).\n"
                "  - To run stable-Rust oracle checks natively on Windows without libFuzzer:\n"
                "      cargo test --manifest-path fuzz/Cargo.toml --no-default-features --lib",
                file=sys.stderr,
            )
            return 2

    if args.smoke:
        args.targets = "tier1"
        args.round_secs = 15
        args.flat_weights = True
        args.total_hours = 0.0

    repo_dir = args.repo_dir.resolve()
    fuzz_dir = repo_dir / "fuzz"
    targets = resolve_targets(args.targets)

    env = ensure_cargo_in_path(os.environ.copy())
    env.setdefault("ASAN_OPTIONS", "detect_leaks=0:abort_on_error=1:symbolize=1")
    if args.drive_dir is not None and args.cache_target_on_drive:
        env["CARGO_TARGET_DIR"] = str((args.drive_dir / "cargo-target").resolve())
    elif running_in_wsl_on_windows_mount(repo_dir):
        env.setdefault("CARGO_TARGET_DIR", str(Path.home() / ".cache" / "exprim-fuzz-target"))

    if args.setup or args.setup_only:
        setup_environment(repo_dir, env, install_mupdf=args.diff_mupdf, dry_run=args.dry_run)

    if args.prebuild:
        build_cmd = ["cargo", "+nightly", "fuzz", "build", f"--sanitizer={args.sanitizer}"]
        if args.targets.strip().lower() not in ("default", "all"):
            build_cmd.extend(t.name for t in targets)
        run_cmd(build_cmd, cwd=fuzz_dir, env=env, dry_run=args.dry_run)

    if args.setup_only:
        print("[run_fuzz] setup complete (--setup-only).", flush=True)
        return 0

    # Restore previous corpus from Drive before starting.
    if args.drive_dir is not None:
        restored = sync_dir_additive(args.drive_dir / "corpus", fuzz_dir / "corpus", dry_run=args.dry_run)
        print(f"[drive] restored {restored} corpus file(s) from {args.drive_dir / 'corpus'}", flush=True)

    start_wall = time.monotonic()
    deadline = start_wall + args.total_hours * 3600.0 if args.total_hours > 0 else None
    status: Dict[str, object] = {
        "started_at": utc_now(),
        "sanitizer": args.sanitizer,
        "workers": args.workers,
        "targets": [t.name for t in targets],
        "rounds_completed": 0,
        "history": [],
    }

    cycle = 0
    deadline_reached = False
    while not STOP_REQUESTED and not deadline_reached:
        cycle += 1
        for target in targets:
            if STOP_REQUESTED:
                break
            dur = args.round_secs if args.flat_weights else args.round_secs * target.weight
            if deadline is not None:
                remaining = int(deadline - time.monotonic())
                if remaining <= 10:
                    deadline_reached = True
                    break
                dur = min(dur, remaining)

            before_art = set(list_artifacts(fuzz_dir / "artifacts" / target.name))
            cmd = build_fuzz_cmd(
                target=target,
                fuzz_dir=fuzz_dir,
                duration_secs=dur,
                workers=args.workers,
                sanitizer=args.sanitizer,
                rss_limit_mb=args.rss_limit_mb,
                timeout_secs=args.timeout,
            )
            t0 = time.monotonic()
            proc = run_cmd(cmd, cwd=fuzz_dir, env=env, dry_run=args.dry_run, check=False)
            elapsed = round(time.monotonic() - t0, 1)

            new_crashes = minimize_new_crashes(
                fuzz_dir=fuzz_dir,
                target=target.name,
                before=before_art,
                tmin_secs=args.tmin_secs,
                sanitizer=args.sanitizer,
                env=env,
                dry_run=args.dry_run,
            )

            status["rounds_completed"] = int(status["rounds_completed"]) + 1  # type: ignore[arg-type]
            history = status["history"]
            assert isinstance(history, list)
            history.append(
                {
                    "cycle": cycle,
                    "target": target.name,
                    "duration_s": elapsed,
                    "exit_code": proc.returncode,
                    "new_artifacts": [p.name for p in new_crashes],
                    "finished_at": utc_now(),
                }
            )
            write_status_and_crash_reports(fuzz_dir, args.drive_dir, status, dry_run=args.dry_run)

        if deadline is None or time.monotonic() >= deadline:
            break

    if args.diff_mupdf and not STOP_REQUESTED:
        findings = run_mupdf_diff_sweep(repo_dir, fuzz_dir, args.drive_dir, targets, env, dry_run=args.dry_run)
        status["mupdf_diff_candidates"] = len(findings)
        write_status_and_crash_reports(fuzz_dir, args.drive_dir, status, dry_run=args.dry_run)

    print(f"[run_fuzz] finished. rounds={status['rounds_completed']} artifacts={status.get('artifact_count', 0)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
