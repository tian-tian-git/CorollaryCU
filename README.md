# CorollaryCU · 伴随放电多时钟 Computer Use 运行时

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-22d3ee.svg)](pyproject.toml)
[![Protocol](https://img.shields.io/badge/Preregistration-SHA256%20pinned-34d399.svg)](benchmarks/preregistration.json)

> **一句原则**：  
> **用历史叙事决定“做什么”，只用当前画面决定“点哪里”；用伴随放电扣除自己动作造成的变化；在动作发射前最后一刻绑定坐标。**

CorollaryCU（仓库 `CorollaryCU`，PyPI 包名 `corollarycu`）是一个**模型无关、多时钟闭环的 Computer Use 运行时**。它的设计灵感不是笼统的“像人一样思考”，而是取自视觉运动神经系统中有严格实验证据的三个机制：

1. **伴随放电（Corollary Discharge / Efference Copy）**：运动指令发出前，内部先向感知层发送一份“我马上要让自己看到什么变化”的副本，用来区分**自我动作引起的期待内变化（reafference，如滚动列表平移）**与**外界独立发生的变化（exafference，如弹窗、外部移动、新错误提示）**。
2. **空间重映射（Spatial Remapping）**：视口滚动/平移时，已知候选元素与追踪 ID 按匹配运动向量先迁移位置，而不是等慢 OCR/VLM 重跑；在发射瞬间仍要在**当前帧像素**上复核目标文字，防止“旧标签配新诱饵”。
3. **多时钟解耦（Multi-Clock Decoupling）**：60Hz 本地视网膜快环持续看屏幕并处理中断/定向；慢规划器按需思考且可被安全取消；预授权的分支/反射不进慢解码器，直接以毫秒级速度触发。

它同时兼容 **Anthropic 最新 `computer_toolset_20260801`**、**OpenAI Responses `computer` 工具**、**OpenAI Decisions API**、**TypeSafe System One / llama.cpp `/v1/systemone`**，以及任意 **OpenAI 兼容 VLM / llama.cpp 本地 GGUF（含 `input_video` 原生视频输入）**。

English abstract: CorollaryCU is a model-agnostic, multi-clock computer-use runtime that separates semantic planning over text narration from current-frame-only spatial grounding, discounts self-induced viewport motion via corollary discharge before change gating, binds action coordinates at fire time from live tracks, and verifies outcomes on an explicit L1–L5 evidence ladder with hash-bound human approval tokens. See [README.en.md](README.en.md) and [docs/RESEARCH_ZH.md](docs/RESEARCH_ZH.md).

---

## 1. 为什么不是“直接把截图做成 60fps 视频流塞给模型”？

截至 **2026-12-27** 的原始论文、官方文档与本地实测共同指向一个反直觉结论：

- **原生视频编码确实省视觉 token，但有“末帧时间滞后”**：在本机 2 核 CPU 上用 `llama.cpp b13732` 运行真实 **Qwen3-VL-2B Q4_K_M** 实测，同一段 2 秒动态片段以原生 `input_video` 输入只需 **332 个 prompt token**，而抽成 **8 张独立图片 `image_url`** 需要 **1,232 个 token**（相差 **3.71×**，prefill `prompt_ms` 从约 **27.32s** 降到 **7.52s**）。**但是**，按 `--video-fps 4` 采样时，模型回答的是视频**上次采样时刻**的画面——测试里末帧红方块已移到 `x≈867/1000`，模型却指向采样间隔前的位置。**所以视频/历史适合理解“发生了什么”，不能单独决定此刻点击的像素坐标。**
- **前缀缓存的威力与脆弱性（本地实测）**：同一张静态截图重复请求，第二次 `prompt_ms` 从 **6,514ms 降到 37ms**（`cached_tokens=339/340`，总耗时 **6,982ms → 503ms**）；但若每轮在截图前插入变化的历史/时间戳文本或不断改裁切尺寸，前缀一断就全量重算。对 Qwen 系，官方 image-first 顺序还能让同一画面的不同指令共享图片前缀 KV（本机实测后续指令 prefill 仅 **151–369ms**）。
- **历史截图会误导定位（Clicking the Past）**：2026-12-21 的论文 *Clicking the Past*（arXiv:2612.33907）证明前置历史截图会把点击拉向目标旧位置，原则正是 **“history decides what, current screen decides where”**。AOI 把中间关键帧一起塞给同一模型，在部分模型上造成关键帧 token 稀释与成本上涨（NightWatch 在统一 screenshot-only 条件下复现 AOI：OSWorld 非推理时间增加、API 成本上升 52%，DynaCU 成功率从 39.5% 变为 37.4%，文献自报值）。
- **慢模型面对瞬时窗口“正确但迟到”**：AAPT（arXiv:2607.28399）证明反应式 VLM 在 600ms 级瞬时窗口里成功率约 0.50，把解码从关键路径移除（预编译守卫分支）可提升到 0.79；但它未实现**触发后才出现的坐标参数绑定、异步树刷新、验证后技能晋升与吊销**——这三项 CorollaryCU 都已实现并写进测试。

---

## 2. 系统架构

```mermaid
flowchart TB
    A[捕获层: mss / CDP startScreencast / 视频文件 / 模拟器] --> B[LatestOnlyMailbox 最新帧邮箱]
    B --> C[StreamHub 环形流]

    C --> D["60Hz 视网膜快环 CorollaryEngine<br/>亮度适应 + 模板空间重映射<br/>reafference vs exafference + 上丘定向反射"]
    M[动作发射前投递 MotorEvent] --> D

    C --> S["异步局部 OCR 边带<br/>专用 2 线程 C++ tesserocr 池<br/>双通道单调写入防竞态"]
    S --> T[CandidateTracker<br/>匈牙利关联 + 漏检滞后 + 速度 α-β]

    D -->|orienting_reflex 中断事件| P[Slow Planner 可取消推理]
    D --> F[Fire-time Contingency Router]

    P --> G[DecoupledGrounder<br/>签名上不接受历史截图<br/>只在当前最新帧定位]
    T --> G
    T --> F

    G --> H[PreCommitGuard<br/>有效性≠年龄 / 当前像素文字复核 / 坐标重绑定]
    F --> H

    H --> R{RiskClassifier<br/>+ ApprovalLedger}
    R -->|需审批| U[人工审批挂起 asyncio Future<br/>哈希绑定令牌·1px 篡改失效]
    R -->|允许| E[执行驱动: Playwright / PyAutoGUI / Sim]
    U --> E

    E --> W[SettleDetector 事件驱动唤醒<br/>替代固定 2s sleep]
    W --> V[EvidenceVerifier<br/>L1派发→L2应答→L3局部效应→L4后置条件→L5业务结果]
    V -->|L4/L5 验证轨迹| K[SkillLibrary 晋升技能<br/>连续失败自动吊销]
```

### 三层行动决策（从快到慢）

| 层级 | 触发条件 | 关键路径耗时特征 | 安全约束 |
|---|---|---|---|
| **Tier 1 程序技能**（基底节组块类比） | 匹配已晋升技能且未吊销 | 纯本地逐步定位执行，**0 次慢规划调用** | 仅 L4/L5 验证轨迹可晋升；每步仍有前置守卫与后置条件；连续失败自动隔离吊销 |
| **Tier 2 预案图**（上丘/预编译反射） | 当前已激活通过硬验证的 `ContingencyGraph` | 本地守卫路由或 64-token 紧凑路由 + 火控时刻坐标绑定 | 硬校验 `cover_ms`、风险与深度；路由后再次检查 deadline 与实时守卫；`suppressed_late` 绝不执行过期分支 |
| **Tier 3 慢规划器**（前额叶推理） | 新任务/无分支/规划失败时按需调用 | 可被定向反射实时取消（同时关闭 HTTP 流） | 取消的生成不执行、不进轨迹；历史叙事只给规划器，定位只看最新一帧 |

---

## 3. 本仓库包含什么（全部真实可运行）

- **多时钟运行时**：`src/corollary_cu/runtime.py`（60Hz 视网膜环 + 50ms 边带 + 事件驱动行动环 + 人工审批 Future 桥接）。
- **伴随放电引擎**：`perception/corollary.py`（亮度适应、非重叠瓦片模板重映射+像素残差验收、习惯化背景抑制、外感受区域与定向反射、空间位移重映射）。
- **感知与追踪**：`perception/ocr.py`（专用 2 线程常驻 C++ OCR 池、双极性回退、内容哈希缓存、超时保护）、`candidates.py`（HSV 按钮形状检测 + 可选 DOM 边带，默认关）、`tracker.py`（匈牙利+瞬移重关联、漏检滞后、速度估计）、`fovea.py`（中央凹证据打包与 token 预算拟合）。
- **认知层**：`grounding.py`（当前帧解耦定位+候选吸附+中央凹二次放大）、`contingency.py`（预案图严格验证器、火控参数绑定、迟到抑制、异步刷新）、`router.py`（本地规则 / OpenAI Decisions / TypeSafe System One / VLM 64-token 观察者）、`planner.py`（JSON 规划器 / 本地零模型规划器 / 固定意图规划器）。
- **执行与验证**：`motor/driver.py`（批处理首个失败即停且补齐全部结果，严格对齐 Anthropic halt 文本）、`playwright_driver.py`（真实浏览器鼠标键盘、显式 CSS 像素换算）、`desktop_driver.py`（PyAutoGUI，修饰键异常 `try/finally` 必释放、滚轮 px→notch 与方向显式换算、默认保留 fail-safe）、`guards.py`、`verifier.py`、`skills.py`、`speculation.py`（只读推测与仅本地白名单的分叉浏览器推测）。
- **全协议模型适配**：`models/anthropic_cu.py`（17 成员全量、`zoom` 坐标系保持、批处理 halt、缓存断点与 thinking 剪枝兼容、保存截图省往返）、`models/openai_cu.py`（Responses `computer` 循环、`pending_safety_checks` 默认拒绝自动放行）、`models/openai_compat.py`（流式 TTFT/首 chunk 区分、`input_video`、官方点格式解析）、`models/local_llama.py`、`models/smolvlm_video.py`。
- **观测台 Web 应用**（`server.py` + `web/index.html`）：
  - **实时合成桌面闭环**：启动/停止、场景与策略切换、公开注入规划延迟，实时像素帧与图层开关、示波器、时间账本、L1–L5 阶梯、真实审批按钮。
  - **真实浏览器 CDP 视频流闭环**：一键启动后端 Chromium 打开内置交互页，走 `Page.startScreencast` 推流 + 纯像素局部 OCR + 鼠标键盘闭环，在本沙箱实测 `L5_BUSINESS` 验证成功。
  - **回放剧场**：4 段预指定种子真实录制回放（含帧、信号、事件），支持**同种子 A/B 并排同步对比**。
  - **实验证据浏览器**：D2 Pareto 散点防碰撞标注、各实验统计表、McNemar 精确检验、原始模型输出逐条审计表、哈希绑定令牌在线实验。

---

## 4. 快速开始（在你的电脑上）

### 4.1 安装与体检

```bash
git clone https://github.com/tian-tian-git/CorollaryCU.git
cd CorollaryCU

python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"                 # 核心 + 桌面/浏览器/OCR/服务依赖
# 浏览器如需下载 Chromium（也可设置 COROLLARY_CHROMIUM=/path/to/chrome 用系统浏览器）：
python -m playwright install chromium

corollary-cu doctor                     # 检查 ffmpeg/tesseract/Chromium/OCR 语言包等能力
PYTHONPATH=src python -m pytest tests -q  # 运行离线测试套件（51 项）
```

> Linux 若系统没有中文 `chi_sim.traineddata`，运行 `python scripts/setup_local_models.py`（会自动把语言包下载到 `~/.cache/corollary_cu/tessdata`，必要时设置 `export TESSDATA_PREFIX=~/.cache/corollary_cu/tessdata`）。

### 4.2 零 API Key 立即可跑的本地演示

```bash
# 1) 命令行在合成场景跑完整闭环（纯本地像素 + OCR，零模型调用）
corollary-cu run --backend sim --scenario moving_target --task "Click 'Approve Plan Omega'"

# 2) 启动观测台（包含实时合成演示、真实 Chromium CDP 视频流演示与真实录制回放）
corollary-cu serve --host 127.0.0.1 --port 8765
# 浏览器打开 http://127.0.0.1:8765
```

### 4.3 接入你自己的模型

- **任意 OpenAI 兼容 VLM / vLLM / Ollama / llama-server**：
  ```bash
  export OPENAI_API_KEY=...                     # 或本地服务占位
  corollary-cu run --backend browser --url https://your-sandbox.local/app \
      --model your-vlm --base-url http://127.0.0.1:8000/v1 --task "完成你的测试任务" --risk-mode strict
  ```
  注意：默认 `risk.mode = strict`，支付/删除/发送类动作会阻塞并等待哈希绑定的人工批准令牌，适合先在沙箱跑。
- **原生 Anthropic / OpenAI Computer Use 工具循环**：直接使用 `corollary_cu.models.anthropic_cu.run_anthropic_computer_loop` 或 `openai_cu.run_openai_computer_loop`，传入你自己的 `execute_action_fn` / `screenshot_png_fn` 与 `before_action` 回调即可把模型原生工具调用挂进我们的守卫与协议执行器。
- **本地 CPU 运行 Qwen3-VL-2B（复现实验环境）**：
  ```bash
  python scripts/setup_local_models.py --build-llama --root ~/.cache/corollary_cu
  # 然后模型路径设置 COROLLARY_QWEN_GGUF / COROLLARY_QWEN_MMPROJ / COROLLARY_LLAMA_BIN 即可运行模型实验
  ```

### 4.4 复现基准

```bash
# 获取精确 pin 的 AOI 与 NightWatch 外部检出（zipball 按 commit SHA 下载，不跟踪漂移的 main）
python scripts/setup_external_benchmarks.py --dest external
export COROLLARY_AOI_DIR=$PWD/external/aoi
export COROLLARY_NW_DIR=$PWD/external/NightWatch

# 按严格独占 CPU 顺序执行正式基准（D 虚拟时钟机制组 → A 真实捕获 → B/C 真实模型 → E 官方页面配对）
python scripts/run_benchmarks.py --suite all
```

详见 **[docs/BENCHMARK_PROTOCOL.md](docs/BENCHMARK_PROTOCOL.md)**。

---

## 5. 关键实验结果与边界（如实更新）

### 5.1 已完成的全量确认性结果（非 smoke，严格 ITT 分母）

以下数字全部直接读取 `benchmarks/results/*.json` 原始确认性输出汇总，保留预指定种子分母。

#### D2 语义就绪收敛 vs 纯像素静默（`exp_d2_settle_clean.json` / `ambient.json`）

N=160/臂（seeds 2000–2159），加载时长 Uniform(420,1100)ms 且中间设置像素静止平台期陷阱：

| 策略 | 静背景：提前观察率 | 静背景：收敛成功率 | 静背景：平均过冲 ms | 永动背景：收敛超时率 | 永动背景：平均完成时间 ms |
|---|---|---|---|---|---|
| 像素静默 0.10s | **100%** (160/160) | 50.6% (81/160) | 0.0 | **100%** | 1900.0 |
| 像素静默 0.30s | **83.1%** (133/160) | 99.4% (159/160) | 57.1 | **100%** | 1900.0 |
| 像素静默 0.60s | **40.0%** (64/160) | 100% | 383.1 | **100%** | 1900.0 |
| 固定睡眠 1.0s | 16.9% (27/160) | 100% | 238.8 | 0%（但 16.9% 提前观察） | — |
| **Corollary 后置条件收敛** | **0.0%** (0/160) | **100% (160/160)** | **77.4ms**（p50 79.6ms） | **0.0%** | **947.8ms** |

直接证明“像素静止 ≠ 语义就绪”（固定睡眠/像素静默会在中间平台期提前判定完成，或被永动时钟动画阻塞至超时）；语义后置条件既不提前也永不被背景动画阻塞。

#### D1 伴随放电抗自运动与中断策略（`exp_d1_fast_vlm.json` 主确认组，`local_instant` 对照组）

预指定 5 臂（N=160/臂，seeds 1000–1159），任务为滚动列表 + 弹窗确认。`fast_vlm` 规划延迟 `lognormal(ln(1050ms), 0.28)`：

| 臂 | L5 成功率 | 平均 RMST 时间 ms（4500ms 删失） | 自运动误中断次数 | 总中断次数 | 平均规划器调用 | 丢弃的模型计算 ms | 世界真值陈旧动作次数 |
|---|---|---|---|---|---|---|---|
| `fixed_1s`（固定 1s） | 0/160 (0%) | 4500.0 | 0.00 | 0.00 | 2.74 | 0 | 0.544 |
| `nightwatch_pixel_rules_exact`（上游像素规则） | 0/160 (0%) | 4500.0 | **91.43** | **126.23** | **126.23** | **4197.85** | 0.0 |
| `corollary_watch_only_reactive`（仅伴随放电 watcher，无本地反射层） | 85/160 (53.1%) | 2999.4 | 0.46 | 1.38 | 3.27 | 1092.4 | 0.294 |
| **`corollary_full`（完整伴随放电 + 本地预授权反射层）** | **160/160 (100%)** | **748.2** | **0.00** | 0.91 | **1.0** | 643.2 | **0.0** |
| `corollary_no_cd_ablation`（关伴随放电消融） | 160/160 (100%) | 743.3 | 2.00 | 3.00 | 3.00 | 589.3 | 1.00 |

配对 McNemar 精确检验（`corollary_full` vs 对照）：
- vs `fixed_1s`：不一致对 **160:0**，精确 `p = 1.37e-48`；
- vs `nightwatch_pixel_rules_exact`：**160:0**，`p = 1.37e-48`（像素规则在自我滚动中陷入“滚动→像素变→中断→再滚动”死循环，平均丢弃 4.2s 模型计算仍 0% 完成）；
- vs `corollary_watch_only_reactive`：**75:0**，`p = 5.29e-23`（说明在 ~1.05s 慢模型延迟下，预授权本地反射层是完成短弹窗窗口的关键）；
- vs `corollary_no_cd_ablation`：成功率差异 **0:0 (`p=1.0`)**——**如实说明**：在带本地反射层的 full 架构中，成功率主要由本地反射层保障；伴随放电本身的净效应体现在**把自运动误中断从 2.00 次压到 0 次、把陈旧动作从 1.00 次压到 0 次**。在 `local_instant`（L=15ms）对照组中 5 臂成功率均为 100%，但像素规则仍产生平均 36.14 次误中断、RMST 1093ms（伴随放电两臂 RMST 分别为 817.9ms 与 902.0ms，误中断 0）。

#### D3 火控参数绑定（`exp_d3_firetime_*.json`，N=300 配对种子）

模型延迟 ~1.09–1.10s，目标持续运动，真值判定 `hit`（发射点击落在目标框内）：

| 臂 | 恒速目标 hit | 正弦加速目标 hit | 恒速平均位置误差 | 恒速平均派发时刻（虚拟 ms） | 备注（诚实披露） |
|---|---|---|---|---|---|
| `stale_raw_point_no_guard`（盲发旧坐标） | 4/300 (1.3%) | 4/300 (1.3%) | 253.6px | 1094.0 | — |
| `precompiled_static_coordinate`（预编译固定点） | 4/300 (1.3%) | 4/300 (1.3%) | 253.6px | 1094.0 | — |
| `pixel_void_and_reground`（像素失效重规划） | 6/300 (2.0%) | 2/300 (0.7%) | 195.0px | **3049.3**（多花 ~2s 重规划） | 重规划期间目标继续移动并错过窗口 |
| **`corollary_live_track_predict_guard`** | **300/300 (100%)** | **300/300 (100%)** | **1.41px**（正弦 2.16px） | **1094.0（零额外派发延迟）** | 恒速组 `wrong_decoy` 标记为 7/300（2.3%）：模拟器在慢思考/步骤交互中另记诱饵触达标志，而本臂最终目标命中率仍为 100%，两指标分开报告 |

配对 McNemar：恒速 hit 对比 `stale_raw_point` 不一致对 **296:0**（`p=1.57e-89`），对比 `pixel_void_and_reground` **294:0**（`p=6.28e-89`）。

> **预注册失败预测如实保留**：预注册曾假设“目标加速度增大时速度外推优势会收窄”。实测正弦加速度组优势**没有收窄**（仍 300/300），原因是慢模型思考期间本地追踪器持续以高频更新目标位置，真正外推跨度只有最后一次观测到派发的几十毫秒，而不是整个 1.1s 规划延迟。我们没有修改假设掩盖这一点，而是保留 `preregistration.json` 原字段并在此说明边界条件。

#### EXP A 真实捕获与 OS 级桌面闭环（`exp_a_capture.json`，修复后重跑）

- 真实 Chromium 持续刷新仪表盘 4 秒：`Page.startScreencast` 原始流 **39.75 fps / 0.924 MB/s**（解码发布 159 帧）；Corollary 逐帧过滤器实际处理 **158 帧**仅触发 **2 次定向反射**（全帧外发估算从 ~3.70MB 降到 0.08MB，快环 CPU 均值 **7.12ms/帧**）；3Hz 定时像素采样 12 帧仅 2 帧通过。
- **隔离 Xvfb 真实桌面 OS 鼠标闭环**：脚本自起 Xvfb，`mss` 抓屏均值 **1.32ms/帧**；用**纯像素彩色按钮 ROI 单行 OCR** 找到 `'Desktop Action'`（读到 `| Desktop Action |`），**只用 pyautogui OS 级鼠标**点击 `(393.5, 300.0)`；事后独立验证：屏幕 ROI OCR 读到 `'DESKTOP OK'` **且** CDP 业务 DOM 真值 `innerText == "DESKTOP OK"` 同时成立，输出 `evidence_achieved = "L5_BUSINESS"`（脚本内 AST 单测强制该标签只能在此双条件下赋值）。

<!-- BEGIN_CONFIRM_MODEL_RESULTS -->
#### EXP B 原生视频 vs 抽帧 vs 伴随放电事件关键帧（`exp_b_video_vs_frames.json`，全量非 smoke）

本地模型 `Qwen3-VL-2B-Instruct Q4_K_M`（llama.cpp `b13732`，`temperature=0`，`max_tokens=64`），预指定 **12 个动态场景**（4 类任务 × 各 3 个种子，seeds 2000–2011，每个场景 2.0s @12fps 共 24 帧 640×360）。**48/48 次模型调用全部完成、0 错误（`min_prompt_tokens=273`），严格 ITT 分母 12/臂**：

| 输入臂 | 总体成功率 [Wilson 95% CI] | 短暂验证码 | 顺序第2项 | 事件计数 | 末段方向 | 平均输入 token | 平均 prefill | 平均总耗时 |
|---|---|---|---|---|---|---|---|---|
| `single_current` | **8.3% (1/12)** [1.5%, 35.4%] | 0.0% (0/3) | 0.0% (0/3) | 0.0% (0/3) | 33.3% (1/3) | 284.8 | 4.91s | 5.15s |
| `uniform_8_images` | **33.3% (4/12)** [13.8%, 60.9%] | 100.0% (3/3) | 0.0% (0/3) | 0.0% (0/3) | 33.3% (1/3) | 1953.5 | 39.66s | 40.02s |
| `native_video_input_video` | **33.3% (4/12)** [13.8%, 60.9%] | 100.0% (3/3) | 0.0% (0/3) | 0.0% (0/3) | 33.3% (1/3) | 516.5 | 9.56s | 9.94s |
| `corollary_event_keyframes` | **58.3% (7/12)** [32.0%, 80.7%] | 100.0% (3/3) | 100.0% (3/3) | 0.0% (0/3) | 33.3% (1/3) | 1217.5 | 24.02s | 24.31s |

同种子配对 McNemar 精确双侧检验（基于 `success`）：
- `corollary_event_keyframes` vs `single_current`（检验函数传入顺序为 single_current 在前、keyframes 在后，故 `b_only` 为关键帧独有成功数、`a_only` 为单图独有成功数）：`b_only=6`、`a_only=0`，即 **事件关键帧赢 6 局、单图赢 0 局**，精确 `p = 0.03125`；
- `native_video_input_video` vs `uniform_8_images`：**0:0**（`p = 1.00`）——**两者答对/答错的场景完全相同**（`transient_code` 都 3/3，`sequence_order` 都 0/3），但原生视频平均输入 token 减少 **3.78×**（516.5 vs 1953.5），prefill 快 **4.15×**（9.56s vs 39.66s），总耗时快 **4.02×**（9.94s vs 40.02s）；
- `corollary_event_keyframes` vs `native_video_input_video`：事件关键帧独有成功 **3** 局、原生视频独有成功 **0** 局（3:0），精确 `p = 0.25`（**方向全部占优但 N=12 小样本下未达 0.05 显著**，如实报告不夸大）。

**怎么解读 EXP B（直接回答“把截图改成视频流喂给大模型能不能又快又准”）**：
1. **只看最后一帧在时序任务上确实不够**（`single_current` 仅 1/12，短暂验证码与顺序题 0/6——验证码只存在于 t=0.25–0.75s，末帧已消失）。
2. **模型原生支持 `input_video` 视频编码时，视频输入确实既省 token 又快**：相比发 8 张独立图片，原生 `input_video`（服务端 `--video-fps 4`）token 省 3.78×、prefill 快 4.15×，准确率不变。但固定采样率有信息丢失与末帧采样滞后，在 `sequence_order`（卡片每 0.5s 切换）上同样 0/3。
3. **纯 CPU 的伴随放电外感受通量选帧（0 次模型调用选帧，首末帧 + 外感受峰值且间隔 ≥3 帧，≤5 张图）把时序第二项做到了 3/3**：外感受峰值恰好落在卡片切换帧（`selected_indices` 精确选中 `[0, 6, 12, 18, 23]`），而均匀 8 帧（`[0,3,7,10,13,16,20,23]`）和 4fps 视频采样落在过渡位置让 2B 模型误判顺序；整体 **7/12 (58.3%)** 显著高于单帧 **1/12 (8.3%)**（McNemar `p=0.03125`）。代价是多图请求在 CPU 上仍需约 24s prefill。
4. **诚实能力边界**：`count_events`（3–5 次持续 0.25s 的绿色圆脉冲计数）四个臂全部 **0/3**（模型普遍答成 1 或 2，或把均匀采样帧数当次数），说明 2B 小模型的事件计数是能力短板，换输入格式解决不了。

#### EXP C Clicking the Past：历史截图诱导点击旧位置（`exp_c_clicking_the_past.json`，全量非 smoke）

预注册 **24 个配对种子（3000–3023）**，3 臂共 **72 次实验全部有效完成（0 错误，`parse_ok` 三臂均 24/24，严格 ITT 分母 24/臂，`paired_n=24`）**。目标按钮文字 T 从历史截图 `h1` 的槽位 A 移到当前截图 `h3` 的槽位 B，同时一个**同色同尺寸诱饵按钮移进旧槽位 A**：

| 臂 | 命中当前目标 B（Wilson 95% CI） | 点击旧位置 A 诱饵 | 坐标解析成功 | 规划器回退次数 | 平均输入 token | 平均总墙钟 |
|---|---|---|---|---|---|---|
| `prev_and_current_images` | 7/24 (29.2%) [14.9%, 49.2%] | 15/24 (62.5%) | 24/24 | 0 | 504.2 | 10.71s |
| `current_only` | 24/24 (100.0%) [86.2%, 100.0%] | 0/24 (0.0%) | 24/24 | 0 | 248.0 | 5.52s |
| `decoupled_two_stage` | 24/24 (100.0%) [86.2%, 100.0%] | 0/24 (0.0%) | 24/24 | 0 | 746.0 | 15.29s |

配对精确 McNemar：
- `hit_B`：`current_only` 与 `decoupled_two_stage` 分别对比 `prev_and_current_images` 的不一致对均为 **17:0，精确 `p = 1.5259e-05`**；
- `clicked_A_past`（点中旧位置诱饵率）：对比 `prev_and_current_images` 不一致对 **15:0，精确 `p = 6.1035e-05`**；
- `current_only` vs `decoupled_two_stage`：`hit_B` 不一致对 **0:0（`p=1.00`）**——两者最终屏幕落点在全部 24 个种子上完全一致。

**结论与边界**：预注册假说**成立**（原文“允许 2B 模型上为零结果”一并保留，实测远非零结果）。即使提示词明写“第一张是早期截图，最后一张才是当前屏幕”，把历史截图直接喂进定位调用仍让模型 **62.5%（15/24）把坐标输出到旧位置 A**（模型在 `alt` 属性里写着目标名，坐标却指向历史位置）。解耦两阶段（历史只进输出语义标签的 Stage A，Stage B 定位只看当前帧）在 24/24 零回退的前提下完全消除了 Clicking the Past，与 `current_only` 同为 **100% 命中 B、0% 点旧位置**。**代价也如实披露**：在任务指令已显式给出目标文字 T 的本测试里，解耦要多付一次模型调用（总 token 746 vs 248，墙钟 15.29s vs 5.52s）；解耦的核心价值是提供“历史绝不进入空间定位信道”的系统级硬保证与当目标意图需结合历史推断时的安全边界。

#### EXP E 官方 DynaCU 限时配对子集（`exp_e_dynacu_bounded.json`，非 smoke，受预算约束前缀子集）

- **协议**：未修改的 AOI 官方任务 HTML/JS 计时器与 `DynaCUEnv` 环境、`NightWatch` `ChangeDetector`/`parse_aoi_action`/`TrajectoryStore` 官方组件；`screenshot-only` 硬锁（`gt_probe=False`、禁用 `page_elements` 并抛错计数、`standard_traj_only` 上下文、DOM `getTaskResult()` 仅事后验证）。三臂模型输入统一客户端缩放至 **640×360 JPEG(q85)** 并显式线性映射回 1280×720 页面视口；`max_tokens=56`、`max_vlm_calls=25`、`max_executed_steps=30`；后台抓流统一 **3Hz**、`StreamHub(12)`；单槽 `-c 4096 -np 1 -b 2048 -ub 2048 --cache-ram 0 --ctx-checkpoints 0`（AM-04/AM-10/AM-12）。
- **预算与子集声明（不冒充全量 100 任务）**：按 AM-11 在 EXP B 全量完成时刻（08:04:28）用确定性网格公式锁定 **`(max_dynamic=5, max_static=3)` = 21 集**（动态前 5 个 ID `C-E2, D-E3, D-M1, E-E1, E-E3` × 3 臂 = 15 集；静态前 3 个 ID `S-E1, S-E2, S-E3` × 2 臂 = 6 集），统一墙钟上限 **`wall_cap_s = 90s`**（外层 harness 硬超时 `135s`）。平台曾在 08:06 挂起容器，首次续跑批次（AM-13）跑完后被原始输出审计抓出 `nonlocal` 漏声明 `tokens_prompt` 导致 `UnboundLocalError` 被宽 `except` 吞成幽灵步（21/21 行 `tokens_prompt=0`），该批 21 行全部隔离废弃（见 AM-14 与 `quarantine_pre_fix/`）。随后按 **AM-14** 在完全相同的预注册参数 `(5,3,90s)` 下**从第 1 集全新干净重跑全部 21 集**，修复代码与回归单测已先推 GitHub（commit `003cd53b`）；下表分母 `n` 全部来自 AM-14 干净重跑。

动态子集（预指定目标前缀 K=5）：

| 臂 | DOM 真值成功率 (ITT) | 平均墙钟 s | 平均执行步数 | 平均 VLM 调用 | 平均中断/作废 | DOM 泄漏违规 | 外层硬超时次数 |
|---|---|---|---|---|---|---|---|
| `fixed_aoi_2s` | **2/5 (40.0%)** | 62.0s | 3.80 | 3.80 | 0.00 / 0.00 | 0 | 0 |
| `nightwatch_pixel_rules` | **1/5 (20.0%)** | 40.3s | 0.20 | 22.00 | 21.80 / 0.00 | 0 | 0 |
| `corollary_obs_guard` | **2/5 (40.0%)** | 54.4s | 1.80 | 10.40 | 7.80 / 0.80 | 0 | 0 |

静态对照子集（M=3，不退化控制）：

| 臂 | DOM 真值成功率 (ITT) | 平均墙钟 s | 平均执行步数 | 平均 VLM 调用 | 平均中断/作废 | DOM 泄漏违规 | 外层硬超时次数 |
|---|---|---|---|---|---|---|---|
| `fixed_aoi_2s` | **1/3 (33.3%)** | 67.0s | 4.00 | 4.00 | 0.00 / 0.00 | 0 | 0 |
| `corollary_obs_guard` | **1/3 (33.3%)** | 70.5s | 2.67 | 5.33 | 0.67 / 2.00 | 0 | 0 |

按任务配对（`run_idx=0`）McNemar（注意样本仅前 5 个动态任务，功效有限）：
- `fixed_aoi_2s_vs_corollary`：配对任务数 n=5，不一致对 0:0，精确 p=1
- `nightwatch_pixel_rules_vs_corollary`：配对任务数 n=5，不一致对 0:1，精确 p=1

任务 × 方法结果矩阵（✅=官方 `check_done()` DOM 真值判定通过；❌=未通过；括号内为实际执行步数/VLM 发起调用数/墙钟秒）：

| 任务 | `fixed_aoi_2s` | `nightwatch_pixel_rules` | `corollary_obs_guard` |
|---|---|---|---|
| `C-E2` | ✅ (1步/1调用, 15s) | ✅ (1步/10调用, 42s) | ✅ (1步/5调用, 22s) |
| `D-E3` | ❌ (6步/6调用, 90s) | ❌ (0步/25调用, 35s) | ❌ (3步/9调用, 83s) |
| `D-M1` | ❌ (5步/5调用, 93s) | ❌ (0步/25调用, 42s) | ❌ (0步/25调用, 55s) |
| `E-E1` | ❌ (5步/5调用, 80s) | ❌ (0步/25调用, 27s) | ❌ (4步/8调用, 87s) |
| `E-E3` | ✅ (2步/2调用, 33s) | ❌ (0步/25调用, 55s) | ✅ (1步/5调用, 25s) |
| `S-E1` | ✅ (2步/2调用, 27s) | — | ✅ (2步/3调用, 24s) |
| `S-E2` | ❌ (6步/6调用, 86s) | — | ❌ (4步/10调用, 91s) |
| `S-E3` | ❌ (4步/4调用, 87s) | — | ❌ (2步/3调用, 96s) |

- **防作弊审计**：全部 episode 的 `dom_prompt_violations_total` 之和 = **0**；`harness_outer_timeout` 计数见表（策略自身的反复中断/作废全部留在 ITT 分母记失败，绝不按“基础设施故障”重试洗白）。
- **坐标空间先验与选择器超时（原始 `step_logs` 归因）**：在 AOI 自然语言 `click(x,y)` 提示下，2B 模型受预训练“1280×720 屏幕中心”先验影响，多次反复输出 `click(640, 360)`（映射 ×2 后落在 1280×720 右下角边缘 `exec_ok=false`），或在失败动作错误反馈下逐轮翻倍坐标（`D-E3` 出现 `click(4000,1600)`）；`S-E3` 的 `select(#shipping-method, ...)` 未命中触发 30s Playwright 超时也抬高了 `non_reasoning_s`（38.6s–61.3s）。对比 EXP C 使用官方 `<points>` 0–1000 归一化格式时 24/24 全对，说明**动作/坐标输出协议格式本身对 2B 模型 grounding 准确度有决定性影响**。
- **像素规则自我中断内耗严重**：动态子集上 `nightwatch_pixel_rules` 平均发起 **22.00 次**模型调用却有 **21.80 次被自我中断（99.1%）**，平均只执行 **0.20 步**，非推理开销 `non_reasoning_s` 均值高达 **36.79s**（占平均墙钟的大头），在多个任务上 25 次调用 25 次中断 0 步即耗尽 `max_vlm_calls`，DOM 成功率仅 **1/5**。这也直接实证了伴随放电抗误触发的价值：纯像素门分不清“页面自己在动”和“我需要等的结果到了”。
- **伴随放电组成功率与固定 2s 打平、高于像素规则，但小样本不夸大显著性**：`corollary_obs_guard` 动态 DOM 成功率 **2/5**（与 `fixed_aoi_2s` 的 **2/5** 相同，配对 McNemar `0:0, p=1.0`；对像素规则 `1/5` 不一致对 1:0、`p=1.0`，n=5 功效低），平均墙钟 **54.4s vs fixed 62.0s**，且发射前守卫平均作废拦截 **0.80 次/集**过期点击；静态对照两臂成功率同为 **1/3**（**静态不退化**）。
- **自身局限如实披露**：`corollary_obs_guard` 在 `D-M1`（持续高频外感受变化页面）也出现 **25 次调用 25 次中断、0 步执行**——扣除自我运动解决了自滚动误触发，但外界本身高频变化时固定阈值定向反射仍会过敏，**下一步需要加中断退避熔断（连续中断后强制退避/放宽阈值让一次模型推理完整跑完）**。n=5 的 Wilson 95% CI 很宽（2/5 为 [11.8%, 76.9%]），且文献自报 AOI 39.5% / NightWatch 43.7% 为 GPU 前沿模型、45–240s 预算，绝不与本机 2B 限时预算子集混比。

#### 算力与内存工程附注（AM-10 / AM-12，真实排障记录）

在无 GPU、2 核 CPU、4GB RAM（0 swap）沙箱中运行 llama.cpp `b13732` 时，实测两次遇到 **mmap 权重页缓存颠簸（thrashing）**：
1. 多槽位（默认 4 槽 `ctx=8192`）KV/图像缓存膨胀挤爆页缓存 -> 固定 `-np 1 -c 4096 -b 2048 -ub 2048`（AM-10）。
2. **b13732 的 `--cache-ram` 默认值为 `8192` MiB（8GB！）且 `--ctx-checkpoints` 默认每槽 32 个**：跑到第 ~33–38 个唯一图像请求时，`llama-server` 匿名堆内存 `RssAnon` 涨到 **3,035 MB**（`VmData` 4.02GB），模型权重文件映射驻留 `RssFile` 被挤到只剩 **42MB**，磁盘读 `bi` 达 **1.07 GB/s**、内核态 CPU `sy=66%`、解码跌到 **0.91 tok/s**（正常约 30 tok/s），单请求墙钟从 ~6.5s 暴涨到 33–47s。通过统一加 `--cache-ram 0 --ctx-checkpoints 0`（AM-12）后，`RssAnon` 全程锁死在 **1.79GB（C）/ 1.97GB（B 含 8 图与视频）** 一条直线，连续一小时以上 `bi≈0`、prefill 逐行波动 <1%。该排障结论对所有在 ≤8GB 内存小主机上跑 llama.cpp 多模态请求的用户直接适用。
<!-- END_CONFIRM_MODEL_RESULTS -->

### 5.2 哪些本项目**没有**宣称

- **没有跑 OSWorld / OSWorld-Verified / WebArena 全量官方排行榜**：本沙箱无 Docker VM 池与付费前沿模型 API Key（内置网关密钥实测返回 403），不编造任何前沿模型 OSWorld 分数。文献引用的 Claude/GPT/Gemini/NightWatch 分数均标明出处与“文献自报”。
- **本地 NightWatch 基线是 `pixel_rules` 消融，不是训练后的 NightWatch-0.8B 权重**：其 0.8B 权重在论文中跑在 L40S GPU 上（本机无 GPU、4GB RAM），所以我们本地跑它开源的**非学习像素规则基线**，并在报告中明确区分。我们可以把本地 watcher 换成接入 `/v1/systemone` 的决策模型（适配器已实现），但未在 GPU 复现其训练权重成绩。
- **DynaCU 限时配对协议的边界**：任务页 HTML 与 JS 计时器不改，只通过外部鼠标键盘与像素交互；单 episode 外部墙钟上限统一为 `WALL_CAP_S`（本次正式预算子集为 **90s**，模块默认 120s、smoke 60s；外层 harness 硬上限 `WALL_CAP_S+45s`，所有臂一致；详见 `docs/BENCHMARK_PROTOCOL.md` 与 `exp_e_dynacu_bounded.json` 内 `wall_cap_s` 字段），因此在 2 核 CPU + 2B 本地模型下只代表“有界墙钟配对协议”结果，不与原论文前沿 GPU 模型分数直接混比。预指定池为 10 个纯 DOM 判分动态任务与 6 个静态任务（无外部 LLM judge 依赖）；若受容器 2 小时寿命限制只跑前缀子集，按预注册确定性时间预算公式对称截取所有臂并如实披露任务 ID 列表。

完整深度分析见 **[docs/RESEARCH_ZH.md](docs/RESEARCH_ZH.md)**（76KB 原始调研），算法与协议细节见 **[docs/ARCHITECTURE_ZH.md](docs/ARCHITECTURE_ZH.md)**。

---

## 6. 仓库结构

```
CorollaryCU/
├── README.md / README.en.md
├── docs/
│   ├── RESEARCH_ZH.md              # 神经机制→工程全景调研、技术路线批判评估、2026-12-27 模型核查
│   ├── ARCHITECTURE_ZH.md          # 公式、状态机、坐标空间、并发取消与原生协议规范
│   ├── BENCHMARK_PROTOCOL.md       # 指标合同、反作弊审计、统计检验、复现命令
│   └── MODEL_CATALOG_2026-12-27.md # 当日核查的模型/接口版本与退役变更速查
├── src/corollary_cu/
│   ├── runtime.py                  # 多时钟主运行时
│   ├── server.py / cli.py          # FastAPI 观测台后端与 corollary-cu CLI
│   ├── capture/                    # 最新帧邮箱、mss、异步 CDP screencast、轮询、视频文件
│   ├── perception/                 # 伴随放电、OCR 池、候选检测、追踪器、中央凹与预算
│   ├── cognition/                  # 解耦定位、预案图、类型化路由器、规划器、情景记忆、基线
│   ├── motor/                      # 驱动、火控守卫、验证器、技能库、推测器
│   ├── models/                     # OpenAI兼容、本地llama、SmolVLM视频、Anthropic CU、OpenAI CU
│   ├── envs/                       # CorollaWorld 真值模拟器与外部 DynaCU 无 DOM 桥
│   └── web/                        # 单文件离线可用观测台前端
├── benchmarks/                     # 预注册 JSON、实验脚本、原始 JSON/JSONL 结果
├── scripts/                        # 模型/外部基准安装、控制台数据导出、全量验证脚本
└── tests/                          # 离线单测与集成测试（51 项，含取消传播与 EXP A L5 守卫检查）
```

## 7. 许可与致谢

- 本项目原创代码采用 **Apache License 2.0**。
- 运行外部基准时通过 `scripts/setup_external_benchmarks.py` 下载**固定 commit** 的 AOI 与 NightWatch，不在仓库内再分发它们的源码或任务 HTML：
  - **AOI / DynaCU-Bench**（Li & Shi, 2026，arXiv:2606.29472）：代码 **MIT**，数据与页面 **CC BY 4.0**。
  - **NightWatch**（Su et al., 2026，arXiv:2611.28947）：**Apache-2.0**。我们本地使用其 `DynaCUEnv`、`ChangeDetector` 与 `pixel_rules` 配置，未在本地运行其 GPU 训练的 NightWatch-0.8B 权重。
- 本地实验模型 **Qwen3-VL-2B-Instruct GGUF**（Apache-2.0）、可选 **SmolVLM2-256M-Video**（Apache-2.0）、推理引擎 **llama.cpp**（MIT）、OCR **Tesseract**（Apache-2.0）。完整声明与文献引用见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

```bibtex
@software{tian2026corollarycu,
  title  = {CorollaryCU: A Biomimetic Multi-Clock Runtime for Computer Use},
  author = {tian-tian-git},
  year   = {2026},
  url    = {https://github.com/tian-tian-git/CorollaryCU}
}
```
