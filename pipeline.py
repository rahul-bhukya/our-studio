"""Orchestrates the agents in a deterministic, easy-to-follow pipeline."""
import json
from pathlib import Path
from agents import DirectorAgent, VoiceoverAgent, VisualAgent, VideoEditorAgent


class VideoPipeline:
    def __init__(self, director: DirectorAgent, voiceover: VoiceoverAgent,
                 visual: VisualAgent, editor: VideoEditorAgent,
                 aspect_ratio="16:9", log=print, work_dir="workspace"):
        self.director, self.voiceover = director, voiceover
        self.visual, self.editor = visual, editor
        self.aspect_ratio, self.log = aspect_ratio, log
        self.work_dir = Path(work_dir)

    def run(self, prompt: str) -> dict:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.log("AGENT 1/4 — Director & Script Agent: generating scene plan…")
        script = self.director.create_script(prompt)
        script_path = self.work_dir / "script.json"
        script_path.write_text(json.dumps(script, ensure_ascii=False, indent=2), encoding="utf-8")
        self.log(f"AGENT 1/4 — complete: {len(script['scenes'])} scenes.")

        self.log("AGENT 2/4 — Voiceover Agent: generating narration audio…")
        audio = self.voiceover.create_audio(script["scenes"], self.work_dir / "audio")
        total = sum(x["duration"] for x in audio)
        self.log(f"AGENT 2/4 — complete: {len(audio)} MP3 files; {total:.1f}s total narration.")

        self.log("AGENT 3/4 — Visual Generation Agent: creating scene images…")
        images = []
        for scene in script["scenes"]:
            path = self.work_dir / "images" / f"scene_{scene['scene_number']:02d}.jpg"
            self.visual.create_image(scene["visual_image_prompt"], path)
            images.append(path)
            self.log(f"AGENT 3/4 — image {scene['scene_number']}/{len(script['scenes'])} ready.")
        self.log("AGENT 3/4 — complete.")

        self.log("AGENT 4/4 — Video Editor Agent: adding motion, subtitles and audio…")
        output = self.work_dir / "output_video.mp4"
        self.editor.render(script["scenes"], audio, images, output, self.aspect_ratio)
        self.log(f"AGENT 4/4 — complete: {output.resolve()}")
        return {"script": script, "script_path": str(script_path), "video_path": str(output)}
