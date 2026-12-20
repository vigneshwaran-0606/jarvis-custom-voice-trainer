#!/usr/bin/env python3
"""Distro-agnostic Linux helper for Jarvis custom Piper ONNX voice packs.

Subcommands:
  prep      Clean/normalize a reference recording to 24 kHz mono 16-bit WAV
            and optionally bundle sample_kit.zip (ref.wav + ref_text.txt + consent.json).
  validate  Verify a finished .zip voice pack against Jarvis PersonaPackManager rules.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import re
import shutil
import subprocess
import sys
import wave
import zipfile
from pathlib import PurePosixPath
from pathlib import Path

# Mirror Jarvis PersonaPackManager.kt & CustomPersonaProfile.kt limits
MAX_ZIP_ENTRIES = 4000
MAX_SINGLE_FILE_BYTES = 350 * 1024 * 1024
MAX_TOTAL_BYTES = 550 * 1024 * 1024
SAFE_DIR_RE = re.compile(r"^[a-zA-Z0-9_-]{1,80}$")
SAFE_FILE_RE = re.compile(r"^[a-zA-Z0-9._-]{1,120}$")


def print_ffmpeg_help() -> None:
    print(
        "[ERROR] ffmpeg/ffprobe not found on PATH. Install with your distro package manager:\n"
        "  Debian / Ubuntu / Mint : sudo apt update && sudo apt install -y ffmpeg\n"
        "  Fedora / RHEL / Alma   : sudo dnf install -y ffmpeg\n"
        "  Arch / Manjaro / Endeav: sudo pacman -S --needed ffmpeg\n"
        "  openSUSE               : sudo zypper install ffmpeg",
        file=sys.stderr,
    )


def analyze_wav(wav_path: Path) -> tuple[float, int, float, int]:
    """Returns (duration_sec, sample_rate, rms_dbfs, clipped_samples) using stdlib only."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        rate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    dur = nframes / float(max(1, rate))
    if channels != 1 or sampwidth != 2:
        raise ValueError(f"Expected mono 16-bit PCM WAV, got {channels}ch / {sampwidth*8}-bit.")

    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return dur, rate, -120.0, 0

    sq_sum = 0.0
    clipped = 0
    for s in samples:
        v = s / 32768.0
        sq_sum += v * v
        if abs(s) >= 32760:
            clipped += 1
    rms = math.sqrt(sq_sum / len(samples))
    dbfs = 20.0 * math.log10(max(rms, 1e-6))
    return dur, rate, dbfs, clipped


def cmd_prep(args: argparse.Namespace) -> int:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        print_ffmpeg_help()
        return 1

    src = Path(args.input).expanduser().resolve()
    if not src.is_file():
        print(f"[ERROR] Input audio not found: {src}", file=sys.stderr)
        return 1

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_out = out_dir / "ref.wav"

    # High-pass 80 Hz rumble filter, gentle edge silence trim, EBU loudness normalize
    af = (
        "highpass=f=80,"
        "silenceremove=start_periods=1:start_silence=0.15:start_threshold=-45dB,"
        "areverse,"
        "silenceremove=start_periods=1:start_silence=0.20:start_threshold=-45dB,"
        "areverse,"
        "loudnorm=I=-18:TP=-1.5:LRA=11"
    )
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src),
        "-ac", "1", "-ar", str(args.sample_rate), "-sample_fmt", "s16",
        "-af", af,
        str(wav_out),
    ]
    res = subprocess.run(cmd)
    if res.returncode != 0 or not wav_out.is_file():
        print("[ERROR] ffmpeg conversion failed.", file=sys.stderr)
        return 1

    dur, rate, dbfs, clipped = analyze_wav(wav_out)
    print(f"[OK] Saved clean reference: {wav_out}")
    print(f"     Duration={dur:.2f}s | Rate={rate} Hz | RMS={dbfs:.1f} dBFS | Clipped={clipped}")

    if dur < 3.0:
        print("[WARN] Clip is under 3s — record at least 6-15s for steadier voice cloning.")
    elif dur > 30.0:
        print("[WARN] Clip is over 30s — trim to your cleanest 8-20s phrase for best stability.")
    elif dur > 12.0:
        print("[INFO] >12s clip is great for Qwen3-TTS; dhee-indic-f5 recommends 3-10s cleanest speech.")
    if clipped > 20:
        print("[WARN] Audio shows clipping — re-record slightly further from the mic.")
    if dbfs < -30.0:
        print("[WARN] Signal sounds very quiet — check mic gain or background noise.")

    ref_text = ""
    if args.ref_text_file:
        ref_text = Path(args.ref_text_file).expanduser().read_text(encoding="utf-8").strip()
    elif args.ref_text:
        ref_text = args.ref_text.strip()

    if ref_text:
        (out_dir / "ref_text.txt").write_text(ref_text + "\n", encoding="utf-8")
        print(f"[OK] Saved transcript: {out_dir / 'ref_text.txt'}")

    if args.make_kit:
        if not ref_text:
            print("[ERROR] --make-kit requires --ref-text or --ref-text-file matching the audio.", file=sys.stderr)
            return 1
        if not args.consent:
            print("[ERROR] --make-kit requires --consent to confirm speaker permission.", file=sys.stderr)
            return 1
        kit_path = out_dir / "sample_kit.zip"
        consent_obj = {
            "explicit_speaker_consent": True,
            "note": "User confirmed explicit permission to clone this voice for personal offline use.",
        }
        with zipfile.ZipFile(kit_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(wav_out, arcname="ref.wav")
            zf.writestr("ref_text.txt", ref_text + "\n")
            zf.writestr("consent.json", json.dumps(consent_obj, indent=2) + "\n")
        print(f"[OK] Created upload kit: {kit_path} ({kit_path.stat().st_size / 1024:.1f} KB)")
        print("     Upload sample_kit.zip to Kaggle (or Colab) and run jarvis_piper_voice_trainer.ipynb.")

    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    zip_path = Path(args.zip).expanduser().resolve()
    if not zip_path.is_file():
        print(f"[ERROR] File not found: {zip_path}", file=sys.stderr)
        return 1
    if not zipfile.is_zipfile(zip_path):
        print("[ERROR] File is not a valid ZIP archive (extract .tar.bz2 and re-zip first).", file=sys.stderr)
        return 1

    errors: list[str] = []
    warnings: list[str] = []
    total_bytes = 0
    files: dict[str, int] = {}

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) == 0:
            errors.append("ZIP archive is empty.")
        if len(infos) > MAX_ZIP_ENTRIES:
            errors.append(f"Too many ZIP entries ({len(infos)} > {MAX_ZIP_ENTRIES}).")

        for info in infos:
            p = PurePosixPath(info.filename)
            if p.is_absolute() or ".." in p.parts:
                errors.append(f"Unsafe path in ZIP (zip-slip blocked): {info.filename}")
                continue
            if info.is_dir():
                continue
            if info.file_size > MAX_SINGLE_FILE_BYTES:
                errors.append(f"File exceeds 350 MB limit: {info.filename} ({info.file_size/1e6:.1f} MB)")
            total_bytes += info.file_size
            files[info.filename] = info.file_size

        if total_bytes > MAX_TOTAL_BYTES:
            errors.append(f"Total unpacked size exceeds 550 MB limit ({total_bytes/1e6:.1f} MB).")

        # Locate pack dir (folder containing *.onnx + tokens.txt)
        dirs_with_onnx: dict[str, list[str]] = {}
        dirs_with_tokens: set[str] = set()
        for fname in files:
            p = PurePosixPath(fname)
            parent = str(p.parent) if str(p.parent) != "." else ""
            if p.name.lower().endswith(".onnx"):
                dirs_with_onnx.setdefault(parent, []).append(p.name)
            elif p.name == "tokens.txt":
                dirs_with_tokens.add(parent)

        candidates = [d for d in dirs_with_onnx if d in dirs_with_tokens]
        if not candidates:
            errors.append("No folder inside ZIP contains both a *.onnx model and tokens.txt.")
            pack_dir = None
        else:
            pack_dir = min(candidates, key=len)
            folder_name = PurePosixPath(pack_dir).name if pack_dir else zip_path.stem
            if not SAFE_DIR_RE.match(folder_name):
                warnings.append(
                    f"Folder name '{folder_name}' will be sanitized on import (allowed: [a-zA-Z0-9_-], max 80 chars)."
                )
            onnx_names = sorted(dirs_with_onnx[pack_dir])
            if len(onnx_names) > 1:
                warnings.append(
                    f"Multiple .onnx files found ({onnx_names}); Jarvis picks the first alphabetically."
                )
            onnx_name = onnx_names[0]
            if not SAFE_FILE_RE.match(onnx_name):
                errors.append(f"ONNX filename '{onnx_name}' violates [a-zA-Z0-9._-] (max 120 chars).")

            prefix = f"{pack_dir}/" if pack_dir else ""
            tokens_key = f"{prefix}tokens.txt"
            try:
                tokens_raw = zf.read(tokens_key).decode("utf-8").splitlines()
            except UnicodeDecodeError as exc:
                errors.append(f"tokens.txt is not valid UTF-8: {exc}")
                tokens_raw = []

            seen_syms: dict[str, int] = {}
            seen_ids: dict[int, int] = {}
            valid_tokens = 0
            multi_char_tokens: list[str] = []
            for lineno, line in enumerate(tokens_raw, 1):
                if not line:
                    continue
                parts = line.rsplit(" ", 1)
                if len(parts) != 2 or not parts[0] or not parts[1].isdigit():
                    errors.append(f"tokens.txt line {lineno} malformed: {line!r} (expected '<char> <int>').")
                    continue
                sym, id_str = parts
                tok_id = int(id_str)
                if len(sym) != 1:
                    multi_char_tokens.append(f"{sym} {tok_id}")
                if sym in seen_syms:
                    errors.append(f"tokens.txt duplicate symbol {sym!r} at lines {seen_syms[sym]} and {lineno}.")
                else:
                    seen_syms[sym] = lineno
                if tok_id in seen_ids:
                    errors.append(f"tokens.txt duplicate ID {tok_id} at lines {seen_ids[tok_id]} and {lineno}.")
                else:
                    seen_ids[tok_id] = lineno
                valid_tokens += 1

            if valid_tokens == 0:
                errors.append("tokens.txt is empty or contains no valid token entries.")
            if multi_char_tokens:
                sample = ", ".join(multi_char_tokens[:8])
                extra = f" (+{len(multi_char_tokens) - 8} more)" if len(multi_char_tokens) > 8 else ""
                errors.append(
                    f"tokens.txt has {len(multi_char_tokens)} multi-character phoneme(s) incompatible with "
                    f"sherpa-onnx v1.13.8 ({sample}{extra}). Run 'prep_and_validate.py fix-tokens' to strip them."
                )

            espeak_prefix = f"{prefix}espeak-ng-data/"
            espeak_files = [k for k in files if k.startswith(espeak_prefix)]
            if not espeak_files:
                errors.append("Missing espeak-ng-data/ directory (required by sherpa-onnx v1.13.8 Piper frontend).")
            else:
                has_en_dict = any(k.endswith("/en_dict") for k in espeak_files)
                has_phontab = any(k.endswith("/phontab") for k in espeak_files)
                if not has_phontab:
                    errors.append("espeak-ng-data/phontab missing (required by espeak-ng frontend).")
                if not has_en_dict:
                    if "en_" in (pack_dir or zip_path.stem).lower():
                        errors.append("espeak-ng-data/en_dict missing for English voice pack.")
                    else:
                        warnings.append("espeak-ng-data/en_dict not found (verify language dict matches voice).")

            # Optional ONNX metadata check when `onnx` package is installed
            try:
                import onnx  # type: ignore
                model_key = f"{prefix}{onnx_name}"
                model_proto = onnx.load_from_string(zf.read(model_key))
                meta = {p.key: p.value for p in model_proto.metadata_props}
                print(f"[INFO] ONNX metadata: {meta}")
                for req_k, expected in [("model_type", "vits"), ("comment", "piper"), ("has_espeak", "1")]:
                    if meta.get(req_k) != expected:
                        errors.append(f"ONNX metadata '{req_k}' is '{meta.get(req_k)}', expected '{expected}'.")
                for req_k in ("sample_rate", "n_speakers"):
                    if req_k not in meta:
                        errors.append(f"ONNX metadata missing '{req_k}'.")
            except ImportError:
                warnings.append("Python 'onnx' package not installed locally; skipped ONNX metadata check.")
            except Exception as exc:
                errors.append(f"Failed parsing ONNX model: {exc}")

    print(f"=== Validation Report: {zip_path.name} ===")
    print(f"  Entries : {len(files)} files | Unpacked: {total_bytes/1024/1024:.1f} MB | ZIP: {zip_path.stat().st_size/1024/1024:.1f} MB")
    if pack_dir is not None:
        print(f"  PackDir : {pack_dir or '(root -> will use zip filename)'}")
    for w in warnings:
        print(f"  [WARN]  {w}")
    for e in errors:
        print(f"  [FAIL]  {e}")

    if errors:
        print("[RESULT] FAIL — fix the errors above before importing into Jarvis.")
        return 1
    print("[RESULT] PASS — ready for Jarvis 'IMPORT VOICE PACK (.zip)' on any Android phone!")
    return 0


def cmd_fix_tokens(args: argparse.Namespace) -> int:
    src = Path(args.zip).expanduser().resolve()
    if not src.is_file() or not zipfile.is_zipfile(src):
        print(f"[ERROR] Valid ZIP not found: {src}", file=sys.stderr)
        return 1
    dst = Path(args.output).expanduser().resolve() if args.output else src.with_name(f"{src.stem}-fixed.zip")
    if dst == src:
        print("[ERROR] Output ZIP must differ from input ZIP to preserve your original.", file=sys.stderr)
        return 1

    with zipfile.ZipFile(src, "r") as zin:
        infos = zin.infolist()
        for info in infos:
            p = PurePosixPath(info.filename)
            if p.is_absolute() or ".." in p.parts:
                print(f"[ERROR] Unsafe path in ZIP: {info.filename}", file=sys.stderr)
                return 1
        tok_candidates = [i.filename for i in infos if not i.is_dir() and PurePosixPath(i.filename).name == "tokens.txt"]
        if not tok_candidates:
            print("[ERROR] No tokens.txt found inside ZIP.", file=sys.stderr)
            return 1
        tok_arc = min(tok_candidates, key=len)

        with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zout:
            for item in infos:
                data = zin.read(item.filename)
                if item.filename == tok_arc:
                    kept: list[str] = []
                    dropped: list[str] = []
                    seen_syms: set[str] = set()
                    seen_ids: set[int] = set()
                    for line in data.decode("utf-8").splitlines():
                        if not line:
                            continue
                        parts = line.rsplit(" ", 1)
                        if len(parts) != 2 or not parts[0] or not parts[1].isdigit():
                            dropped.append(line)
                            continue
                        sym, id_str = parts
                        tok_id = int(id_str)
                        if len(sym) != 1 or sym in seen_syms or tok_id in seen_ids:
                            dropped.append(line)
                            continue
                        seen_syms.add(sym)
                        seen_ids.add(tok_id)
                        kept.append(f"{sym} {tok_id}")
                    print(f"[OK] {tok_arc}: kept {len(kept)} single-char tokens | dropped {len(dropped)}: {dropped}")
                    data = ("\n".join(kept) + "\n").encode("utf-8")
                zout.writestr(item, data)

    print(f"[OK] Wrote patched pack: {dst} ({dst.stat().st_size / 1024 / 1024:.1f} MB)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Jarvis Custom Piper Voice Helper (all Linux distros)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prep", help="Clean and normalize a reference audio clip to mono WAV")
    p_prep.add_argument("-i", "--input", required=True, help="Source recording (.m4a, .mp3, .wav, .ogg, .flac)")
    p_prep.add_argument("-o", "--output-dir", default="voice_sample_out", help="Output directory")
    p_prep.add_argument("--sample-rate", type=int, default=24000, help="Output WAV sample rate (default: 24000)")
    p_prep.add_argument("--ref-text", default="", help="Exact transcript of the recording")
    p_prep.add_argument("--ref-text-file", default="", help="Path to UTF-8 text file containing exact transcript")
    p_prep.add_argument("--make-kit", action="store_true", help="Bundle sample_kit.zip for Kaggle/Colab upload")
    p_prep.add_argument("--consent", action="store_true", help="Confirm explicit speaker permission")
    p_prep.set_defaults(func=cmd_prep)

    p_val = sub.add_parser("validate", help="Validate a Piper .zip voice pack for Jarvis Android")
    p_val.add_argument("zip", help="Path to .zip voice pack")
    p_val.set_defaults(func=cmd_validate)

    p_fix = sub.add_parser("fix-tokens", help="Strip multi-char phonemes from tokens.txt in a .zip pack")
    p_fix.add_argument("zip", help="Path to source .zip voice pack")
    p_fix.add_argument("-o", "--output", default="", help="Output .zip path (default: <name>-fixed.zip)")
    p_fix.set_defaults(func=cmd_fix_tokens)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
