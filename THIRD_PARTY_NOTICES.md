# Third-Party Notices & Upstream Provenance

All original CorollaryCU source code in this repository is licensed under the Apache License 2.0 (see `LICENSE`). The following third-party software, model weights, and benchmark components are used either as external dependencies or (for benchmarks) downloaded separately at pinned commits by `scripts/setup_external_benchmarks.py`:

| Project | Version / Commit pin | License | How used here |
|---|---|---|---|
| **AOI / DynaCU-Bench** (Li & Shi, arXiv:2606.29472) | GitHub `19PINE-AI/aoi` commit `5ee56ceee768fe6a3f3cfa9aaab6c81dfa31407d` (verified via `scripts/setup_external_benchmarks.py` and `.pinned_commit` marker) | Code: **MIT**; DynaCU data/tasks: **CC BY 4.0** | Benchmark C/D1 imports `DynaCUEnv` / task HTML; AOI ablation re-implemented following upstream `config/system.yaml` & prompt logic (we do **not** vendor upstream HTML or AOI source in this repo). Attribution: Li, Z. & Shi, X. (2026), *Acting While Thinking* (AOI). |
| **NightWatch** (Su et al., arXiv:2611.28947) | GitHub `SuJQ0722/NightWatch` commit `60e47da9f00d6e4186fd9d6fb8348cd449d3c2dc` (verified `.pinned_commit` marker) | **Apache-2.0** | Uses upstream `NightWatchEnv` `pixel_rules` / `ChangeDetector` logic and `base.yaml` parameters for local baselines. NightWatch-0.8B weights are **not** run locally (GPU requirement) and **not** redistributed here. |
| **Qwen3-VL-2B-Instruct** (GGUF Q4_K_M + mmproj) | Alibaba Qwen3-VL-2B-Instruct (GGUF build used locally, recorded in `benchmarks/results/hardware_manifest.json`) | **Apache-2.0** | Local real-model evaluation in EXP B, C, E, and runtime demos. Weights downloaded on demand via `scripts/setup_local_models.py`, not committed to git. |
| **SmolVLM2-256M-Video-Instruct** (optional) | HuggingFaceTB/SmolVLM2-256M-Video-Instruct | **Apache-2.0** | Optional offline video-understanding benchmark arm (not run in final full evaluation on this 4 GB RAM box; adapter implemented and unit-smoke-tested interface). |
| **llama.cpp** | tag `b13732` (commit recorded in hardware manifest) | **MIT** | Local OpenAI-compatible VLM server and `/v1/systemone` reference server. Built from pinned tag on demand. |
| **Tesseract / tesserocr** | system tesseract 5.x, `chi_sim` + `eng` data | **Apache-2.0** | Local zero-key OCR sideband and current-frame ROI label verification. |
| **Playwright / Chromium** | Python Playwright 1.x, local Chromium (`--headless=new`) | **Apache-2.0 / BSD-3-Clause** | Browser driver, CDP `Page.startScreencast` capture, DOM-only postcondition verification. |

## External pins helper note

`benchmarks/external_pins.json` stores the **full 40-character commit SHAs** actually downloaded and SHA-verified on this machine. `scripts/setup_external_benchmarks.py` downloads GitHub zipball archives by exact commit SHA into `external/` (outside git tracking) and checks content integrity.
