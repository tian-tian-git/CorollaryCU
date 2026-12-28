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
<!-- BEGIN_EN_MODEL_RESULTS -->

## Verified Model-Input & Protocol Results (EXP B, EXP C, EXP E — non-smoke, strict ITT)

Local model: **Qwen3-VL-2B-Instruct Q4_K_M** on llama.cpp `b13732` CPU (temperature 0). All llama-server runs use `-np 1 -c 4096 -b 2048 -ub 2048 --cache-ram 0 --ctx-checkpoints 0` (AM-12: llama.cpp `b13732`'s default `--cache-ram 8192` grew `RssAnon` to 3.03GB over ~38 requests on a 4GB RAM host and evicted mmap'd weights; disabling external RAM state cache kept `RssAnon` flat at ~1.8–2.0GB with zero thrashing). **51 offline/AST tests pass.** No frontier cloud model score is claimed (gateway returned HTTP 403).

### EXP B — Native video vs uniform images vs corollary event keyframes (12 scenes, 48/48 calls, 0 errors)
| Arm | Overall success (ITT n=12) | transient_code | sequence_order | count_events | motion_reversal | Mean prompt tok | Mean prefill | Mean total |
|---|---|---|---|---|---|---|---|---|
| `single_current` | **1/12 (8.3%)** | 0/3 | 0/3 | 0/3 | 1/3 | 284.8 | 4.91s | 5.15s |
| `uniform_8_images` | **4/12 (33.3%)** | 3/3 | 0/3 | 0/3 | 1/3 | 1953.5 | 39.66s | 40.02s |
| `native_video_input_video` | **4/12 (33.3%)** | 3/3 | 0/3 | 0/3 | 1/3 | 516.5 | 9.56s | 9.94s |
| `corollary_event_keyframes` | **7/12 (58.3%)** | 3/3 | 3/3 | 0/3 | 1/3 | 1217.5 | 24.02s | 24.31s |

- **Native `input_video` vs 8 separate images**: identical per-seed outcomes (McNemar 0:0, p=1.0), but **3.78× fewer prompt tokens** (516.5 vs 1953.5), **4.15× faster prefill** (9.56s vs 39.66s), **4.03× lower end-to-end latency** (9.94s vs 40.02s). Native video encoding genuinely saves tokens and time *when the server/model natively encodes video*.
- **Pure-CPU corollary event keyframes (≤5 frames, 0 model calls for selection) vs single last frame**: **7/12 vs 1/12**, paired exact McNemar 6:0, **p=0.03125**. Event-flux peaks hit the exact card-transition frames (`[0,6,12,18,23]`) on `sequence_order` (3/3 vs 0/3 for both uniform-8 and 4fps native video). vs native video the keyframe advantage is 3:0 discordant (p=0.25 — direction positive, underpowered at N=12, reported honestly).
- `count_events` failed in **all** arms (0/3 each): event counting of 3–5 brief pulses is beyond this 2B model regardless of input format.

### EXP C — Clicking the Past (24 paired seeds, 72/72 valid calls, 0 errors, `parse_ok` 24/24 in all arms)
| Arm | Hit current target B | Clicked old-position A decoy | Mean prompt tok | Mean wall |
|---|---|---|---|---|
| `prev_and_current_images` | 7/24 (29.2%) | 15/24 (62.5%) | 504.2 | 10.71s |
| `current_only` | 24/24 (100.0%) | 0/24 (0.0%) | 248.0 | 5.52s |
| `decoupled_two_stage` | 24/24 (100.0%) | 0/24 (0.0%) | 746.0 | 15.29s |

Even with explicit instruction ("FIRST image earlier, LAST image CURRENT"), feeding `[h1, h3]` into grounding causes **62.5% (15/24)** clicks onto the old position A (McNemar `hit_B` 17:0 vs both single-current-grounding arms, exact **p=1.53e-5**; `clicked_A_past` 15:0, **p=6.10e-5**). **Decoupled two-stage** (history sees planner only for a semantic label, current frame alone sees localizer) achieves **24/24 hit-B and 0/24 past-clicks** with 0 planner fallbacks — matching `current_only` seed-for-seed (0:0, p=1.0). Honest cost: two-stage decoupling adds latency/tokens when the target label is already given explicitly (15.29s / 746 tok vs 5.52s / 248 tok for `current_only`).

### EXP E — Official DynaCU bounded-time prefix subset (non-smoke, not full 100-task benchmark)
- Budget `(max_dynamic=5, max_static=3)` = **21 pre-registered episodes** locked by the AM-11 deterministic grid at 08:04:28 before outcomes, uniform `wall_cap_s = 90s` (outer harness hard timeout `135s`), uniform 640×360 model input scaled back to 1280×720 viewport, `max_tokens=56`, 3Hz background stream, `StreamHub(12)`. After a platform suspension, a first resumed batch (AM-13) was caught by raw-output audit to have an `UnboundLocalError` scoping bug (missing `nonlocal` on token counters, turning completed model responses into phantom `model_error` steps); **all 21 rows were quarantined** and all 21 episodes were rerun **fresh from episode 1** under AM-14 on the identical locked parameters (fixed code + AST regression test pushed to GitHub commit `003cd53b` before the run).
- Completed dynamic tasks: `C-E2, D-E3, D-M1, E-E1, E-E3`; static controls: `S-E1, S-E2, S-E3`. Exact ITT denominators `n` below reflect completed episodes of that subset:

Dynamic subset:
| Arm | DOM-verified success (ITT) | Mean wall | Mean VLM calls | Mean interrupted | DOM prompt violations |
|---|---|---|---|---|---|
| `fixed_aoi_2s` | 2/5 (40.0%) | 62.0s | 3.80 | 0.00 | 0 |
| `nightwatch_pixel_rules` | 1/5 (20.0%) | 40.3s | 22.00 | 21.80 | 0 |
| `corollary_obs_guard` | 2/5 (40.0%) | 54.4s | 10.40 | 7.80 | 0 |

- Screenshot-only audit: total DOM prompt violations across all reported arms = **0**. Policy-induced self-interruptions are scored inside ITT as failures, never washed out by infra retries. Mechanism finding: `nightwatch_pixel_rules` self-interrupted **21.80 of 22.00** VLM calls on average, executing only **0.20 steps/episode** (`non_reasoning_s` mean 36.79s, DOM success 1/5). `corollary_obs_guard` tied `fixed_aoi_2s` on dynamic success (**2/5 vs 2/5**, McNemar p=1.0, higher than pixel_rules 1/5 by 1:0 discordant at p=1.0 — NOT claimed significant at n=5) and matched it on static success (**1/3** non-degradation), while voiding stale pre-dispatch actions on average. Own limitation: on `D-M1` (relentless external novelty), `corollary_obs_guard` also hit 25/25 interruptions with 0 steps — calling for interrupt-backoff hysteresis. Literature GPU frontier scores (AOI 39.5% / NightWatch 43.7% at 45–240s) are **not** comparable to this local 2B bounded subset.
<!-- END_EN_MODEL_RESULTS -->