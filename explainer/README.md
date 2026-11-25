# CASMI explained

A seven-part, 3Blue1Brown-style narrated explainer covering the Enveda CASMI 2026 competition, mass
spectrometry, molecular notation, inverse and forward models, DreaMS, FRIGID and MS-GPT, and this repo's
pipeline. Animation is [manim](https://www.manim.community/) and the narration is
[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), a free Apache-2.0 text-to-speech model that runs locally.

Watch: `artifacts/explainer/casmi_explained.mp4`. It is chaptered and has a soft English subtitle track, and
`casmi_explained.srt` sits beside it.

## Build

```bash
cd explainer
uv venv -p 3.12 .venv && VIRTUAL_ENV=.venv uv pip install manim rdkit faster-whisper
# narration needs a Python with `kokoro` installed (default: the local `tts` uv tool; override EXPLAINER_TTS_PYTHON)
cd ..
scripts/host/cpujob --mem 3G --threads 2 --name explainer-ep01 -- explainer/.venv/bin/python explainer/build.py render ep01
explainer/.venv/bin/python explainer/build.py stitch
scripts/host/cpujob --mem 3G --threads 2 --name explainer-qa -- explainer/.venv/bin/python explainer/qa_speech.py all --quality h
```

Narration clips are cached by text under `artifacts/explainer/audio/`, so editing one line re-synthesises only
that line. `STYLE.md` describes how an episode is written; `lib/` holds the shared visual vocabulary.
