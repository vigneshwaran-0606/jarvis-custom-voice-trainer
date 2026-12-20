# Jarvis Custom Voice Trainer

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vigneshwaran-0606/jarvis-custom-voice-trainer/blob/main/jarvis_piper_voice_trainer.ipynb)

Turn a clean 15–30 second reference recording (with explicit speaker permission) into an offline **Piper `.onnx` `.zip` voice pack** compatible with **Sherpa-ONNX v1.13.8** and Jarvis's **IMPORT VOICE PACK (.zip)** button on Android.

## Files
- **`jarvis_piper_voice_trainer.ipynb`** — Hardened cloud GPU notebook (Kaggle / Google Colab). Builds `espeakbridge.so`, uses fast rolling checkpoints with auto-resume, filters `tokens.txt` to single-codepoint symbols (preventing Sherpa-ONNX v1.13.8 multi-character phoneme crashes), self-tests with `sherpa-onnx==1.13.8`, and validates the final `.zip`.
- **`prep_and_validate.py`** — Linux CLI helper with three subcommands:
  - `prep` — cleans/normalizes reference audio (80 Hz high-pass, edge-silence trim, EBU loudness normalization, mono 24 kHz 16-bit WAV) and optionally builds `sample_kit.zip`.
  - `validate` — checks zip safety, size limits, `tokens.txt` (UTF-8, unique, single-codepoint symbols), `espeak-ng-data/phontab` + `en_dict`, and ONNX metadata (when `onnx` is installed).
  - `fix-tokens` — strips multi-character phonemes from older `.zip` packs without retraining.
- **`read_aloud_prompts.txt`** — Recording tips and short sample scripts for `dhee_indic_f5` and `qwen3_tts`.

## Quick Start (No Coding Needed)

### 1. Prepare a clean reference clip
Use only your own voice or a speaker who has given explicit permission. Read a prompt from `read_aloud_prompts.txt` in a quiet room (~15–20 cm from the mic).

Optional PC/Linux step to bundle `sample_kit.zip` with audio quality diagnostics:
```bash
python3 prep_and_validate.py prep \
  -i my_sample.m4a \
  --ref-text "Exact spoken words" \
  --make-kit --consent
```

### 2. Run on a free T4 GPU
- **Kaggle Notebooks (recommended for background runs):**
  1. Create a new notebook → **File → Import Notebook** → upload `jarvis_piper_voice_trainer.ipynb`.
  2. Set **Accelerator → GPU T4 x2** and **Internet → ON**.
  3. Under **Add Input → Upload**, attach `sample_kit.zip` (or your raw `.wav`/`.m4a`/`.mp3`).
  4. Edit only **Cell 1** (`I_HAVE_EXPLICIT_CONSENT = True`, `VOICE_SLUG`, and `REF_TEXT` if not using `sample_kit.zip`).
  5. Click **Save Version → Save & Run All**.
- **Google Colab:**
  1. Click the **Open In Colab** badge above.
  2. Set **Runtime → Change runtime type → T4 GPU**.
  3. Upload `sample_kit.zip` or your audio clip in the left **Files** panel.
  4. Edit **Cell 1** and run **Runtime → Run all**.

### 3. Validate & import into Jarvis
Download `vits-piper-en_US-<VOICE_SLUG>-medium.zip` (~60–65 MB). Optionally verify locally:
```bash
python3 prep_and_validate.py validate ~/Downloads/vits-piper-en_US-my_voice-medium.zip
```
On Android: **Jarvis → `⋮` → Add External Voice (ONNX) → IMPORT VOICE PACK (.zip)**.

## Recommended Defaults (Cell 1) & Playback Mode
- Keep `CORPUS_MODE = "short"`, `SEGMENT_SIZE = 16384` (drop to `8192` only on CUDA OOM), and `MAX_EPOCHS = 350` (smoke test: `150–250`; deeper: `500–600+`).
- **Natural human voices:** Turn **Combo Mode OFF** in Jarvis and keep pitch/speed at `1.00x`.
- **Sci-fi / fantasy voices:** Turn **Combo Mode ON** to blend the synced deep twin layer with your chosen Voice FX preset.

## Fixing Older Packs Without Retraining
```bash
python3 prep_and_validate.py fix-tokens old_pack.zip
```

## Privacy & Upstream Licenses
- Cell 10 deletes raw reference audio and synthetic WAVs from the cloud workspace after validation passes.
- `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (default `qwen3_tts`): Apache-2.0 (ungated, no Hugging Face token needed).
- `dheeyantra/dhee-indic-f5` (optional `dhee_indic_f5`): CC-BY-NC-4.0 (personal non-commercial use; requires accepting gated `ai4bharat/IndicF5` terms + `HF_TOKEN`).
- `OHF-Voice/piper1-gpl`: GPL-3.0.
