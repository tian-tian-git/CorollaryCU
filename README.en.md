# CorollaryCU — Biomimetic Multi-Clock Computer-Use Runtime

**Principle:** *Narrate the past for intent; show only the present for location. Discount what your own motor command predicted. Bind coordinates at the last millisecond.*

CorollaryCU is a model-agnostic closed-loop runtime for computer-use agents. Instead of streaming raw 60 fps screenshots blindly into an autoregressive VLM, it builds three cooperating clocks:

1. **60 Hz Retinal / Collicular Fast Loop (`CorollaryEngine`)**: receives a *corollary discharge* (`MotorEvent`) before the agent's own scroll/pan executes. Uses non-overlapping template spatial remapping with pixel-residual verification to separate self-induced motion (`reafference`) from external changes (`exafference`), adapts to global luminance shifts, habituates recurrent ambient noise, and raises an orienting reflex that cancels stale in-flight planning (closing the HTTP stream).
2. **Budgeted Sensory Sideband**: dedicated 2-thread C++ Tesseract (`tesserocr`) worker pool with dual-polarity ROI OCR, content-hash caching, strict semaphore-before-submit timeouts (no queue backlogs), and **separate per-channel monotonic write guards** so a slow old scan never overwrites fresher tracks. Candidate tracks use miss hysteresis plus **live current-frame OCR label re-verification** so stale labels cannot redirect clicks to decoys.
3. **Three-Tier Action Dispatcher**:
   - **Procedural skills** (promoted *only* after L4/L5 verified success; auto-revoked on repeated failures),
   - **Pre-compiled contingency graphs** (hard schema/risk/coverage validators, fire-time late parameter binding from live tracks, double deadline checks that suppress late routing, atomic background tree refresh),
   - **Interruptible deliberative planner** feeding **Decoupled Grounding** (`DecoupledGrounder.ground_current` accepts *no* historical screenshots — history is text narration only).
4. **Evidence & Safety Gate**: every action passes `PreCommitGuard` (validity ≠ mere age; live candidate rebinding), `RiskClassifier`, and hash-bound expiring `ApprovalLedger` tokens (changing coordinates by 1px invalidates the token). Outcomes are graded explicitly on **L1 (dispatched) → L2 (acked) → L3 (local effect) → L4 (target postcondition) → L5 (authoritative business verifier)**. Model-claimed `"done"` without L5 verification is never labeled verified success.

## Supported Model / Tool Protocols

- Generic OpenAI-compatible `/v1/chat/completions` (SSE TTFT vs first-chunk timing, cancellation, `input_video` native video via llama.cpp).
- Local `llama.cpp` `b13732` (tested on CPU with Qwen3-VL-2B Q4_K_M GGUF).
- Anthropic `computer_toolset_20260801` (all 17 members including `zoom`, batch halt semantics returning `HALT_TEXT` for every skipped `tool_use` in one user message, ≤4 cache breakpoints, chunked screenshot pruning, `drop_block` or thinking-stripping handling).
- OpenAI Responses `computer` tool loop (`computer_call_output`, `previous_response_id`, `pending_safety_checks` never auto-acknowledged without a human callback).
- OpenAI Decisions API (`POST /v1/decisions`, explicit `input` cache breakpoints, dynamic evidence in `questions[].instructions`, `NONE` abstention choice).
- TypeSafe System One / llama.cpp `/v1/systemone` (`state` + `images` + `questions` dictionary with `choice` `criteria` / `noul`).

## Quickstart

```bash
pip install -e ".[all]"
python -m playwright install chromium
corollary-cu doctor
PYTHONPATH=src python -m pytest tests -q

# Zero-key local runtime demo
corollary-cu run --backend sim --scenario moving_target --task "Click 'Approve Plan Omega'"

# Full observatory (live sim runtime + live real Chromium CDP video stream demo + recorded A/B theater)
corollary-cu serve --host 127.0.0.1 --port 8765
```

## Honesty & Reproducibility

- No frontier cloud model scores are claimed: the sandbox's built-in gateway credential returned HTTP 403 for model endpoints. Real VLM experiments use **Qwen3-VL-2B Q4_K_M** running locally on CPU via llama.cpp, plus upstream-pinned AOI (`5ee56cee`, MIT code / CC BY 4.0 data) and NightWatch (`60e47da9`, Apache-2.0) harness components.
- Local NightWatch baseline corresponds to its published non-learned `pixel_rules` ablation (upstream `ChangeDetector` and thresholds), not the GPU-trained `NightWatch-0.8B` weights. Paper numbers for that model are cited strictly as literature values.
- Pre-registration JSON (original SHA256 plus explicit appended `amendments`, never overwriting history), exact McNemar tests, Wilson CIs, intention-to-treat denominators, and raw JSONL audit logs are in `benchmarks/`.

License: Apache-2.0 (see `THIRD_PARTY_NOTICES.md` for third-party credits).

## Verified Mechanism Results (local confirmatory runs, exact ITT denominators)

- **D1 (`fast_vlm` latency L≈1.05s, N=160/arm, pre-registered seeds 1000–1159)**: `corollary_full` achieved **160/160 (100%)** popup confirmation, mean RMST **748.2ms**, **0.00** self-motion false interrupts, and 1.0 planner calls on average. NightWatch upstream `pixel_rules` and fixed-1s both achieved **0/160**: `pixel_rules` entered a self-scroll interrupt doom loop (mean **91.4** false interrupts and **126.2** model calls per episode, ~4.2s of discarded model compute). Honest ablation: `corollary_no_cd_ablation` also reaches 100% task completion because the local pre-authorized reflex tier handles the popup, while disabling corollary discharge raises self-motion false interrupts from **0 → 2.0/episode** and stale actions from **0 → 1.0/episode**. `corollary_full` vs `fixed_1s` paired McNemar exact p = **1.37e-48**.
- **D2 readiness convergence (N=160/arm)**: pixel-quiescence rules prematurely declare completion during a quiet plateau in **40%–100%** of episodes (and time out on **100%** of perpetually animated ambient backgrounds). `corollary_postcondition_settle` achieves **0/160 premature observations (0%)**, **160/160 convergence**, mean overshoot **77.4ms**, mean completion **947.8ms**.
- **D3 fire-time coordinate binding (N=300 paired seeds)**: blind old coordinates and precompiled static coordinates hit moving targets **1.3%** of the time; pixel-void-and-replan hits **2.0%** while adding ~2s replanning latency. `corollary_live_track_predict_guard` hits **300/300 (100%)** with **1.41px** mean position error at the **same dispatch timestamp** as blind fire (McNemar 296:0, p=1.57e-89). Pre-registered hypothesis that sinusoidal acceleration would narrow this advantage was **falsified** (still 300/300) because live tracking runs during slow thinking; recorded openly.
- **EXP A real desktop X11 verification**: pyautogui OS-mouse click found via pure pixel ROI OCR verified `L5_BUSINESS` (both post-click screen ROI OCR and independent CDP business `innerText` check passed). `L5_BUSINESS` cannot be assigned without both (enforced by unit test).
