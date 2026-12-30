# Multi-Agent AI Video & Voiceover Generator

A B.Tech final-year project demonstrating a four-agent pipeline:
1. **Director & Script Agent** — Groq Llama creates 4–5 structured scenes.
2. **Voiceover Agent** — edge-tts creates one MP3 per scene and Mutagen measures duration.
3. **Visual Generation Agent** — Hugging Face FLUX.1-schnell generates images; Pexels is the fallback.
4. **Video Editor Agent** — MoviePy 2.x + Pillow creates a zooming image sequence, subtitles, narration and MP4.

The Streamlit UI displays progress logs, script JSON, video playback and download.

## Run locally

Use Python 3.10 or 3.11, then:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set:
- `GROQ_API_KEY` from https://console.groq.com/keys
- `HF_TOKEN` from https://huggingface.co/settings/tokens
- `PEXELS_API_KEY` is optional and only used as an image fallback.

Run with `streamlit run app.py`.

## Deploy on Render

Create a **Python Web Service** from this repository:
- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT`
- Region: Singapore is a sensible default for users in India.
- Add `GROQ_API_KEY` and `HF_TOKEN` under the service's Environment settings. `PEXELS_API_KEY` is optional.

Never commit real API keys or a `.env` file. Generated workspace files are temporary on ephemeral hosting unless persistent storage is configured.

## Engineering notes

- This is modular Python orchestration rather than LangGraph; each agent has one clear responsibility.
- Scene duration is measured from generated MP3 metadata.
- Subtitles are scene-level narration captions, not word-synchronised captions.
- Image generation may be slow, rate-limited or unavailable depending on Hugging Face inference access. Pexels fallback requires its optional key.
- Telugu and Hindi subtitle rendering may need a suitable TTF file configured with `SUBTITLE_FONT`.
- This is a student-project baseline. Add retries, caching, moderation, word-level subtitle timing, music ducking and job queuing before production use.
