import os
import streamlit as st
from dotenv import load_dotenv

from agents import DirectorAgent, VoiceoverAgent, VisualAgent, VideoEditorAgent
from pipeline import VideoPipeline

load_dotenv()
st.set_page_config(page_title="Multi-Agent Video Studio", page_icon="🎬", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1150px; padding-top: 2rem;}
.hero {padding: 1.4rem 1.6rem; border-radius: 18px; background: linear-gradient(120deg,#172554,#312e81); color:white; margin-bottom:1.2rem;}
.hero h1 {margin:0 0 .35rem 0;}
.hero p {margin:0; opacity:.86;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>🎬 Multi-Agent AI Video Studio</h1><p>Turn one idea into a narrated, illustrated video with subtitles.</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Video settings")
    voice_label = st.selectbox("Voice selection", ["English — US Female", "English — US Male", "Telugu — India Female", "Telugu — India Male", "Hindi — India Female", "Hindi — India Male"])
    aspect_label = st.radio("Aspect ratio", ["16:9 YouTube", "9:16 Reels / Shorts"])
    st.caption("Generation uses Groq, Hugging Face and edge-tts. Pexels is used if image generation fails.")

voices = {
    "English — US Female": "en-US-AriaNeural",
    "English — US Male": "en-US-GuyNeural",
    "Telugu — India Female": "te-IN-ShrutiNeural",
    "Telugu — India Male": "te-IN-MohanNeural",
    "Hindi — India Female": "hi-IN-SwaraNeural",
    "Hindi — India Male": "hi-IN-MadhurNeural",
}

prompt = st.text_area("Video topic prompt", placeholder="Create a 30-second explainer video on how quantum computing works.", height=110)
col1, col2 = st.columns([1, 3])
with col1:
    generate = st.button("✨ Generate video", type="primary", use_container_width=True)
with col2:
    st.caption("Tip: Include the target duration, audience and tone in your prompt.")

if generate:
    if not prompt.strip():
        st.error("Enter a video topic prompt first.")
        st.stop()
    missing = [k for k in ("GROQ_API_KEY", "HF_TOKEN") if not os.getenv(k)]
    if missing:
        st.error("Missing environment variables: " + ", ".join(missing) + ". Add them in the Render Environment settings and restart the app.")
        st.stop()

    log_area = st.empty()
    logs = []
    def log(message):
        logs.append(message)
        log_area.code("\\n".join(logs), language="text")

    try:
        pipeline = VideoPipeline(
            director=DirectorAgent(),
            voiceover=VoiceoverAgent(voice=voices[voice_label]),
            visual=VisualAgent(),
            editor=VideoEditorAgent(),
            aspect_ratio="16:9" if aspect_label.startswith("16:9") else "9:16",
            log=log,
        )
        with st.spinner("Agents are working. This may take a few minutes…"):
            result = pipeline.run(prompt)
        st.success("Your video is ready!")
        st.subheader("Generated script")
        st.json(result["script"])
        st.subheader("Final video")
        video_path = result["video_path"]
        st.video(video_path)
        with open(video_path, "rb") as f:
            st.download_button("⬇️ Download MP4", f, file_name="output_video.mp4", mime="video/mp4")
        st.caption(f"Saved at: {video_path}")
    except Exception as exc:
        st.error(f"Generation failed: {exc}")
        st.info("Check the Render logs and API-key permissions. You can retry after correcting the issue.")
else:
    st.info("Enter a prompt and choose the voice and format, then select **Generate video**.")
