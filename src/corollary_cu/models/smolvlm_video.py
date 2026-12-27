from __future__ import annotations

import asyncio
import tempfile
import time
from pathlib import Path
from typing import Any, Optional, Sequence
from PIL import Image

import numpy as np

from ..capture.file_source import encode_h264_mp4
from ..types import Frame


class SmolVLMVideoRunner:
    """Native video-input VLM runner (HuggingFace SmolVLM2) for real video-token experiments.

    This runner feeds an actual MP4 video object into a video-native VLM's chat template,
    distinct from sending N independent `image_url` images. CPU-friendly at 256M params.
    """

    def __init__(self, model_dir: str, dtype: str = "bfloat16"):
        self.model_dir = model_dir
        self.dtype_str = dtype
        self.model = None
        self.processor = None
        self.device = "cpu"

    def load(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        dtype = torch.bfloat16 if self.dtype_str == "bfloat16" else torch.float32
        self.processor = AutoProcessor.from_pretrained(self.model_dir)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_dir, torch_dtype=dtype,
        ).to(self.device)
        self.model.eval()

    def infer_sync(
        self,
        frames: Sequence[np.ndarray],
        prompt: str,
        fps: float = 4.0,
        max_new_tokens: int = 64,
        keep_mp4: Optional[str] = None,
        force_video_path: bool = True,
    ) -> dict[str, Any]:
        if self.model is None:
            self.load()
        import torch
        out_path = Path(keep_mp4 or tempfile.mktemp(suffix=".mp4", prefix="corollary_vid_"))
        encode_h264_mp4([np.asarray(f) for f in frames], fps=fps, out_path=out_path)

        def run_once(use_path: bool):
            media_item = {"type": "video", "path": str(out_path)} if use_path else {"type": "video", "video": [Image.fromarray(np.asarray(f)) for f in frames]}
            messages = [{"role": "user", "content": [media_item, {"type": "text", "text": prompt}]}]
            return self.processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            )

        t0 = time.perf_counter()
        try:
            inputs = run_once(force_video_path)
        except Exception:
            inputs = run_once(False)
        prep_ms = (time.perf_counter() - t0) * 1000.0
        if hasattr(inputs, "to"):
            inputs = inputs.to(self.device)
        n_in = int(inputs["input_ids"].shape[1])
        pixel_shapes = {k: list(v.shape) for k, v in inputs.items() if k != "input_ids" and hasattr(v, "shape")}
        t1 = time.perf_counter()
        with torch.no_grad():
            gen = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
        gen_ms = (time.perf_counter() - t1) * 1000.0
        new_tokens = gen[:, n_in:] if gen.shape[1] >= n_in else gen
        text = self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
        return {
            "text": text,
            "input_tokens": n_in,
            "output_tokens": int(new_tokens.shape[1]),
            "prep_ms": prep_ms,
            "generate_ms": gen_ms,
            "total_ms": prep_ms + gen_ms,
            "pixel_tensor_shapes": pixel_shapes,
            "mp4_bytes": out_path.stat().st_size,
            "mp4_path": str(out_path),
        }

    async def infer_async(self, *args, **kw) -> dict[str, Any]:
        return await asyncio.to_thread(self.infer_sync, *args, **kw)
