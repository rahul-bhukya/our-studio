"""Four independent agents. Each class has one responsibility."""
import asyncio
import io
import json
import os
from pathlib import Path

import edge_tts
import requests
from groq import Groq
from huggingface_hub import InferenceClient
from mutagen.mp3 import MP3
from PIL import Image


class DirectorAgent:
    """Turns the user's brief into validated, machine-readable scene plans."""
    def __init__(self, model="llama-3.3-70b-versatile"):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set.")
        self.client = Groq(api_key=api_key)
        self.model = model

    def create_script(self, prompt: str) -> dict:
        system = """You are a professional explainer-video director and scriptwriter.
Return ONLY valid JSON, with exactly this top-level shape:
{"scenes":[{"scene_number":1,"narration_text":"...","visual_image_prompt":"..."}]}
Create 4 or 5 scenes. Make narration concise and natural for the requested duration.
Each image prompt must describe a clear cinematic still image, with no text, captions,
logos, watermarks, or UI. Keep visual style consistent across scenes. Do not add markdown."""
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.65,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": prompt}],
        )
        raw = response.choices[0].message.content or ""
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Director returned invalid JSON: {exc}") from exc
        scenes = data.get("scenes")
        if not isinstance(scenes, list) or not 4 <= len(scenes) <= 5:
            raise ValueError("Director output must contain 4 or 5 scenes.")
        for i, scene in enumerate(scenes, start=1):
            if not isinstance(scene, dict):
                raise ValueError(f"Scene {i} is not an object.")
            for key in ("narration_text", "visual_image_prompt"):
                if not isinstance(scene.get(key), str) or not scene[key].strip():
                    raise ValueError(f"Scene {i} is missing {key}.")
            scene["scene_number"] = i
        return {"scenes": scenes}


class VoiceoverAgent:
    """Creates one MP3 per scene and reads its measured duration."""
    def __init__(self, voice: str, rate="+0%", volume="+0%"):
        self.voice, self.rate, self.volume = voice, rate, volume

    async def _save(self, text: str, path: Path):
        communicate = edge_tts.Communicate(text=text, voice=self.voice,
                                           rate=self.rate, volume=self.volume)
        await communicate.save(str(path))

    def create_audio(self, scenes: list, output_dir: Path) -> list:
        output_dir.mkdir(parents=True, exist_ok=True)
        results = []
        for scene in scenes:
            path = output_dir / f"scene_{scene['scene_number']:02d}.mp3"
            asyncio.run(self._save(scene["narration_text"], path))
            if not path.exists() or path.stat().st_size == 0:
                raise RuntimeError(f"edge-tts did not create audio for scene {scene['scene_number']}.")
            duration = float(MP3(str(path)).info.length)
            if duration <= 0:
                raise RuntimeError(f"Invalid audio duration for scene {scene['scene_number']}.")
            results.append({"path": path, "duration": duration})
        return results


class VisualAgent:
    """Generates scene images; falls back to Pexels on HF failure."""
    def __init__(self, model="black-forest-labs/FLUX.1-schnell"):
        token = os.getenv("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN is not set.")
        self.client = InferenceClient(model=model, token=token, timeout=60)
        self.pexels_key = os.getenv("PEXELS_API_KEY")

    def _pexels_image(self, query: str, path: Path):
        if not self.pexels_key:
            raise RuntimeError("Hugging Face failed and PEXELS_API_KEY is not configured.")
        response = requests.get(
            "https://api.pexels.com/v1/search",
            headers={"Authorization": self.pexels_key},
            params={"query": query, "per_page": 1, "orientation": "landscape"},
            timeout=25,
        )
        response.raise_for_status()
        photos = response.json().get("photos", [])
        if not photos:
            raise RuntimeError(f"No Pexels image found for: {query}")
        img_response = requests.get(photos[0]["src"]["large"], timeout=30)
        img_response.raise_for_status()
        path.write_bytes(img_response.content)

    def create_image(self, prompt: str, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            image = self.client.text_to_image(
                prompt=prompt + ", cinematic educational illustration, high detail, no text",
                num_inference_steps=4,
            )
            if not isinstance(image, Image.Image):
                image = Image.open(io.BytesIO(image))
            image.convert("RGB").save(path, quality=95)
        except Exception as hf_error:
            try:
                self._pexels_image(prompt, path)
                with Image.open(path) as check:
                    check.verify()
            except Exception as px_error:
                raise RuntimeError(
                    f"Image generation failed. Hugging Face: {hf_error}; Pexels fallback: {px_error}"
                ) from px_error


class VideoEditorAgent:
    """Composes stills, exact-length voice clips, zoom motion and subtitles."""
    def __init__(self, fps=24):
        self.fps = fps

    @staticmethod
    def _fit_cover(image: Image.Image, width: int, height: int) -> Image.Image:
        image = image.convert("RGB")
        scale = max(width / image.width, height / image.height)
        size = (round(image.width * scale), round(image.height * scale))
        image = image.resize(size, Image.Resampling.LANCZOS)
        left, top = (image.width - width) // 2, (image.height - height) // 2
        return image.crop((left, top, left + width, top + height))

    @staticmethod
    def _subtitle_image(text: str, width: int, height: int):
        from PIL import ImageDraw, ImageFont
        canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        candidates = [os.getenv("SUBTITLE_FONT"),
                      "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                      "C:/Windows/Fonts/arialbd.ttf"]
        font = None
        for candidate in candidates:
            if candidate and Path(candidate).exists():
                try:
                    font = ImageFont.truetype(candidate, max(24, width // 30))
                    break
                except Exception:
                    pass
        if font is None:
            font = ImageFont.load_default()
        max_text_width = int(width * 0.88)
        lines, line = [], ""
        for word in text.split():
            trial = (line + " " + word).strip()
            if draw.textbbox((0, 0), trial, font=font)[2] <= max_text_width or not line:
                line = trial
            else:
                lines.append(line)
                line = word
        if line:
            lines.append(line)
        line_height = draw.textbbox((0, 0), "Ag", font=font)[3] + 10
        max_lines = max(1, int((height * 0.23) // line_height))
        if len(lines) > max_lines:
            lines = lines[:max_lines]
            lines[-1] = lines[-1].rstrip(" .") + "…"
        panel_h = line_height * len(lines) + 28
        y0 = height - panel_h - int(height * 0.045)
        draw.rounded_rectangle((int(width*.045), y0, int(width*.955), height-int(height*.025)),
                               radius=18, fill=(0, 0, 0, 175))
        y = y0 + 14
        for line in lines:
            box = draw.textbbox((0, 0), line, font=font)
            x = (width - (box[2] - box[0])) // 2
            draw.text((x, y), line, font=font, fill="white",
                      stroke_width=1, stroke_fill=(0, 0, 0, 255))
            y += line_height
        return canvas

    def render(self, scenes: list, audio: list, images: list, output_path: Path, aspect_ratio: str):
        import numpy as np
        from moviepy import AudioFileClip, ImageClip, CompositeVideoClip, concatenate_videoclips

        width, height = (1280, 720) if aspect_ratio == "16:9" else (720, 1280)
        clips, audio_clips = [], []
        final = None
        try:
            for scene, audio_info, image_path in zip(scenes, audio, images):
                duration = float(audio_info["duration"])
                with Image.open(image_path) as source:
                    base = self._fit_cover(source, width, height)
                pixels = np.asarray(base)
                def zoom_frame(t, arr=pixels, w=width, h=height, d=duration):
                    from PIL import Image as PILImage
                    factor = 1.0 + 0.10 * min(max(t / max(d, 0.001), 0), 1)
                    nw, nh = int(w * factor), int(h * factor)
                    frame = PILImage.fromarray(arr).resize((nw, nh), PILImage.Resampling.LANCZOS)
                    x, y = (nw - w) // 2, (nh - h) // 2
                    return np.asarray(frame.crop((x, y, x + w, y + h)))
                image_clip = ImageClip(pixels).with_duration(duration).transform(
                    lambda get_frame, t, fn=zoom_frame: fn(t))
                subtitle = self._subtitle_image(scene["narration_text"], width, height)
                subtitle_clip = ImageClip(np.asarray(subtitle)).with_duration(duration)
                audio_clip = AudioFileClip(str(audio_info["path"]))
                scene_clip = CompositeVideoClip([image_clip, subtitle_clip], size=(width, height))
                scene_clip = scene_clip.with_audio(audio_clip).with_duration(duration)
                clips.append(scene_clip)
                audio_clips.append(audio_clip)
            final = concatenate_videoclips(clips, method="compose")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            final.write_videofile(str(output_path), fps=self.fps, codec="libx264",
                                  audio_codec="aac", preset="medium", threads=4, logger=None)
        finally:
            if final:
                final.close()
            for clip in clips:
                try: clip.close()
                except Exception: pass
            for clip in audio_clips:
                try: clip.close()
                except Exception: pass
        return output_path
