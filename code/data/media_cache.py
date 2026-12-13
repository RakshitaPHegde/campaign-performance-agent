"""Creative media inspector with persistent JSON cache supporting offline OpenCV metadata and optional vision LLMs."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import cv2

from agent.llm_client import LLMClient
from config import DATASET_DIR, MEDIA_CACHE_PATH


def _extract_video_keyframes(video_path: Path, num_frames: int = 6) -> tuple[list[tuple[bytes, str]], float]:
    """Sample evenly spaced frames from an MP4 and return JPEG bytes plus duration in seconds."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = total_frames / fps if fps > 0 else 0.0
    frames: list[tuple[bytes, str]] = []
    if total_frames > 0:
        indices = [int(i * (total_frames - 1) / max(1, num_frames - 1)) for i in range(num_frames)]
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok:
                ok_enc, buf = cv2.imencode(".jpg", frame)
                if ok_enc:
                    frames.append((buf.tobytes(), "image/jpeg"))
    cap.release()
    return frames, round(duration_sec, 2)


def inspect_media_offline(media_path: str) -> dict[str, Any] | None:
    """Extract factual technical and visual metadata from local .jpg or .mp4 files using OpenCV (no LLM)."""
    if not media_path:
        return None
    full_path = DATASET_DIR / media_path
    if not full_path.exists():
        return None

    ext = full_path.suffix.lower()
    size_bytes = full_path.stat().st_size
    if ext in (".jpg", ".jpeg", ".png"):
        img = cv2.imread(str(full_path))
        if img is None:
            return {"media_type": "image", "media_path": media_path, "inspection_mode": "offline_cv2_metadata", "readable": False}
        h, w = img.shape[:2]
        mean_bgr = [round(float(x), 1) for x in img.mean(axis=(0, 1))]
        return {
            "media_type": "image",
            "media_path": media_path,
            "inspection_mode": "offline_cv2_metadata",
            "width_px": int(w),
            "height_px": int(h),
            "aspect_ratio": round(w / h, 3) if h > 0 else None,
            "file_size_bytes": size_bytes,
            "mean_bgr": mean_bgr,
        }
    if ext == ".mp4":
        cap = cv2.VideoCapture(str(full_path))
        if not cap.isOpened():
            return {"media_type": "video", "media_path": media_path, "inspection_mode": "offline_cv2_metadata", "readable": False}
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        cap.release()
        duration_sec = round(total_frames / fps, 2) if fps > 0 else None
        return {
            "media_type": "video",
            "media_path": media_path,
            "inspection_mode": "offline_cv2_metadata",
            "width_px": w,
            "height_px": h,
            "fps": round(fps, 2),
            "frame_count": total_frames,
            "duration_sec": duration_sec,
            "file_size_bytes": size_bytes,
        }
    return None


class MediaCache:
    """Lazy, thread-safe JSON cache of media inspections keyed by media_path."""

    def __init__(self, cache_path: Path = MEDIA_CACHE_PATH) -> None:
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        if self.cache_path.exists():
            self._data: dict[str, dict[str, Any]] = json.loads(self.cache_path.read_text(encoding="utf-8"))
        else:
            self._data = {}

    def save(self) -> None:
        with self._lock:
            self.cache_path.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8")

    def get_or_inspect(
        self,
        *,
        media_path: str,
        llm: LLMClient | None,
        case_id: str,
    ) -> dict[str, Any] | None:
        if not media_path:
            return None
        with self._lock:
            if media_path in self._data:
                return self._data[media_path]

        if llm is None or llm.config.provider == "offline":
            desc = inspect_media_offline(media_path)
            if desc is not None:
                with self._lock:
                    self._data[media_path] = desc
                    self.cache_path.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8")
            return desc

        full_path = DATASET_DIR / media_path
        if not full_path.exists():
            return None

        ext = full_path.suffix.lower()
        if ext in (".jpg", ".jpeg", ".png"):
            prompt = (
                "Inspect this advertisement image carefully. Return JSON with keys: "
                "\"media_type\": \"image\", "
                "\"scene_summary\": concise factual description of people, objects, setting, composition, and item counts, "
                "\"on_screen_text\": exact text visible in the image (or \"\"), "
                "\"visual_elements\": list of key objects/details."
            )
            desc = llm.inspect_image_or_frames_json(
                case_id=case_id,
                purpose="media_inspect_image",
                prompt=prompt,
                images=[(full_path.read_bytes(), "image/jpeg")],
            )
        elif ext == ".mp4":
            frames, duration_sec = _extract_video_keyframes(full_path, num_frames=6)
            video_bytes = full_path.read_bytes() if llm.config.provider == "gemini" else None
            prompt = (
                f"Inspect this advertisement video (approx duration {duration_sec}s). Return JSON with keys: "
                "\"media_type\": \"video\", "
                "\"duration_sec\": number, "
                "\"opening_scene\": description of the opening 00:00-00:03, "
                "\"timeline_beats\": list of {\"timestamp\": \"MM:SS-MM:SS\", \"visual\": ..., \"on_screen_text\": ...}, "
                "\"audio_or_story_summary\": brief summary of the narrative and CTA."
            )
            desc = llm.inspect_image_or_frames_json(
                case_id=case_id,
                purpose="media_inspect_video",
                prompt=prompt,
                images=frames,
                video_bytes=video_bytes,
                video_mime="video/mp4",
            )
        else:
            return None

        with self._lock:
            self._data[media_path] = desc
            self.cache_path.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8")
        return desc
