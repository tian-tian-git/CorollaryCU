# 基准测试、指标合同与防自欺协议

本文件规定 CorollaryCU 所有实验的**分母、判据、统计检验、CPU 隔离、预注册冻结规则**。目标：任何人复现时都能区分“真正测出来的结果”和“把失败样本悄悄剔掉后凑出的漂亮数字”。

---

## 1. 预注册与修改留痕规则

1. 冻结文件：`benchmarks/preregistration.json`。
2. 预注册文件哈希钉在 `benchmarks/results/prereg_manifest.json`（首次冻结时写入）。
3. 允许在实验过程中发现问题后追加 **`amendments` 数组**（每项含 `id / timestamp / issue / change / reason`），**原字段绝不改写、删除或重排**。`run_benchmarks.py` 会校验原始部分 SHA256 与 manifest 一致（脚本会剥离 `amendments` 字段后核对原始 SHA256，保证即使追加了修正说明，原预注册指纹依然匹配）。
4. 任何在看过测试结果之后新增的分析必须显式标记为 **exploratory（探索性）**，不得冒充 confirmatory（确认性）。
5. **断点续跑完整性规则（2026-12-28 修订并写入 AM-2026-12-28-01）**：
   - 模型实验 JSONL 只把 **`prompt_tokens > 0` 且无连接级 error 的记录**视为已完成并跳过；`llama-server` 被杀导致的 `ConnectError`（0.5ms 返回空字符串）属于基础设施中断，必须在下次续跑时重新执行，绝不允许把连接拒绝行计入模型失败均值。修复前的错误 smoke 行完整保存在 `benchmarks/results/quarantine_pre_fix/` 供审计，绝不静默删除。
   - `OpenAICompatModel` 在 `propagate_cancel=True` 模式下，外部任务取消（`task.cancel()`）严格重新抛出 `asyncio.CancelledError`（并在关闭 HTTP 流后抛），而协作式 `cancel_inflight()` 通过 `_cancel_requested` 标志返回 `ModelResponse(cancelled=True)`。这防止了“超时取消协程却吞掉取消信号”导致的槽位占用连锁超时。

---

## 2. 通用统计与分母合同

| 指标 | 精确定义 |
|---|---|
| **ITT（意向性分析）分母** | 预指定的全部样本/episode，包括超时、模型拒答、API 异常、解码解析失败、被守卫取消、并发中断。解析失败与异常一律算失败（`success=False`），**绝不从分母里剔除后报“条件成功率”**。若另报“有效输出条件成功率”，必须与 ITT 并列展示。 |
| **Wilson 95% 置信区间** | 对成功率 $k/n$ 使用 Wilson score interval（$z=1.96$），小样本或极端比例（0% 或 100%）不塌缩成零宽区间。 |
| **McNemar 精确双侧检验** | 仅在**同一预指定种子对**上计算二分类配对结局。设 $b$ = A 成功 B 失败的种子对数，$c$ = A 失败 B 成功的种子对数，检验统计量为 $\min(b,c)$ 在 $\mathrm{Binomial}(b+c, 0.5)$ 下的双侧精确 $p$ 值。同时报告不一致对原始计数 $(b, c)$，绝不把非配对样本塞进 McNemar。 |
| **RMST（限制平均生存时间）** | 截断时间 $\tau$（取该任务最迟自然完成/超时上限）内成功完成时间的平均曲线下面积：$\int_0^\tau S(t)\,dt$（未在 $\tau$ 前完成的样本贡献 $\tau$）。它避免只用“成功者的平均时间”这种幸存者偏差——失败者耗时往往最长，直接剔除会让慢而失败的策略看起来更快。 |
| **CPU / 时间隔离** | EXP D 的 `CorollaWorld` 为**离散事件/固定步长虚拟时钟**（步长 33.33ms），模型延迟来自预指定延迟分布（fast 1.0s 或 lognormal 1.2s）而非当场调用慢模型。因此模拟结局由虚拟时钟严格决定，但真实墙钟 CPU 争抢会影响模拟耗时（CPU 吞吐瓶颈拉长真实运行）。**正式全量运行时强制独占 CPU**：先跑 D 与 A（无 LLM 常驻），B/C/E 按脚本串行启动和关闭 `llama-server`，不同时跑两个 server 或多个实验进程。 |
| **两阶段 smoke 分离** | `--smoke` 固定使用排在末尾的预指定 smoke seed 子集（例如 `seed_base + 9000 + i`，不与全量种子重叠）与较少 episode 数，仅验证链路正确性。**smoke 结果单独写入 `_smoke` 后缀文件，绝不混入正式确认性结论。** |

---

## 3. 证据等级合同（L1–L5）

所有任务成功指标一律以 **L5 业务/世界真值结果** 为准，而非以模型自称 `"done"` 或发出了一个点击为准：

| 等级 | 含义 | 判定者 |
|---|---|---|
| L0 / NONE | 未派发或派发前作废/被守卫拒绝/安全取消 | 运行时 |
| L1 | 动作已交给 OS / 浏览器 / 模拟驱动 | 驱动层返回值 |
| L2 | 驱动层无异常确认完成输入事件（如 `page.mouse.click` 未抛错、按键抬起） | 驱动层 |
| L3 | 屏幕上发生了非自我预测外的局部像素变化或候选局部效应 | 感知层局部 diff / OCR |
| L4 | 指定的后置条件满足（目标元素出现/文本出现/状态改变） | `EvidenceVerifier` 后置条件（如当前帧 OCR 文本验证） |
| L5 | 权威业务状态或环境真值确认任务完成（模拟器世界状态、DynaCU 任务判定、真实浏览器页面业务标志） | 独立验证器 / 环境真值（不读取模型内部推理） |

---

## 4. 各实验精确协议

### EXP A — 真实捕获层与 OS 桌面闭环基准（`benchmarks/exp_a_capture.py`）
- **环境**：真实 Chromium 页面 + 自启动独立 Xvfb（`-displayfd` 自动分配显示号，`-screen 0 1280x800x24`）。
- **三组实测对比**：
  1. `static_polling_png_20hz` / `static_polling_jpeg_20hz`：Playwright `page.screenshot` 按 20Hz 定时轮询静态页面 3s，记录实际截图次数、编码总字节数、平均单次截图 ms、bytes/s。
  2. `static_cdp_screencast`：Chromium `Page.startScreencast`（JPEG quality=80）推送，记录初始 1.5s 静态空闲期收到并解码发布的帧数、随后一次真实 DOM 文本修改后 0.8s 内新增的帧数。
  3. `repainting_dashboard_4s`：持续 Canvas 重绘仪表盘 + 第 2.2s 弹出外部红色警报卡片（持续 4s）：
     - 原始 CDP 流：接收帧数、解码发布帧数、approx_fps、MB/s、解码前丢弃数；
     - AOI 式 3Hz 像素关键帧采样（`KeyframeCollector(mode="pixel")`）：采样数、通过像素门数、发射关键帧数与估算全帧字节量；
     - `CorollaryEngine` 逐帧过滤：处理总帧数、定向反射次数、外感受超阈值帧数、仅定向帧估算全帧字节量、快环平均 CPU ms/帧。
- **OS 级 X11 桌面闭环（`x11_real_desktop`）**：在自管理的 Xvfb 上启动非 headless Chromium 打开桌面任务页；用 `mss` 60Hz 抓屏（记录 3s 发布帧数、平均 grab ms）；定位**只用纯像素 `cv_button_candidates` + 按钮区域单行 OCR**（绝不把 DOM 查询用于定位），点击**只用 pyautogui OS 级鼠标**（`DesktopDriver`）点击 OCR 定位到的按钮中心，找不到按钮则不盲猜乱点（`action_skipped_no_visual_button=True`）。事后双通道独立验证：点击后**屏幕像素区域 OCR** 是否出现 `DESKTOP OK`，以及**CDP DOM 业务状态** `innerText == 'DESKTOP OK'`（CDP 只在动作执行完毕后作为 L5 验证器读取，绝不参与找点）。`evidence_achieved` 仅在 `biz_ok and desktop_ok_ocr` 同时为真时赋值 `L5_BUSINESS`（有 AST 单测强制），否则按 L4（仅屏幕 OCR 过）/L2（仅派发）/NONE 如实降级标注。

### EXP D — 纯机制因果消融（`benchmarks/exp_d_mechanisms.py`）
全部使用 `CorollaWorld` 虚拟时钟（固定步长推进 `_advance_to`）+ 预指定随机种子，每个基线比较都是严格同种子配对。非 smoke 正式规模：D1 与 D2 为 **N=160/臂**，D3 为 **N=300 配对种子**。

- **D1 抗自运动与弹窗确认（`exp_d1_local_instant.json` 与 `exp_d1_fast_vlm.json`）**：
  - 环境：`CorollaWorld(kind="popup_scroll")` 虚拟时钟，episode 虚拟时限 4500ms，`scroll_anim_ms=550` 自我惯性滚动。弹窗在 `popup_at ~ Uniform(500,900)`ms 弹出、持续 `window_ms ~ Uniform(700,1600)`ms 后消失。
  - **预指定 5 臂**（精确臂名）：
    1. `fixed_1s`：固定 1s 节拍策略（规划完成后无 watcher 中断，动作后固定再睡 1000ms）。
    2. `nightwatch_pixel_rules_exact`：上游 NightWatch `ChangeDetector(small_width=480, pix_thresh=16, min_frac=0.0004, min_area=6)` 显著像素变化即中断在途规划（带 `last_checked` 去重）+ 发射前未补偿固定 160px 块 5% 像素变化 `pixel_void`（最多作废重规划 2 次/步）+ 像素后等待（0.6s 静默/0.6s 无效应，上限 2s）。
    3. `corollary_watch_only_reactive`：仅用伴随放电 `CorollaryEngine` 的 `orienting_reflex` 做 watcher 中断，动作后按外感受静默收敛，**不带本地预授权反射层**（弹窗确认仍需经过规划延迟 L）。
    4. `corollary_full`：伴随放电 `orienting_reflex` watcher + **本地预授权反射层**（弹窗可见时走本地 OCR 确认+守卫+发射，固定延迟 L=18ms 不进慢模型采样）+ 发射前在当前帧 OCR 重定位弹窗按钮。
    5. `corollary_no_cd_ablation`：与 `corollary_full` 完全相同的本地反射策略，但关闭伴随放电自我平移扣除与习惯化（`suppress_self_translation=False, habituation_enabled=False`）——纯因子消融，用来分离伴随放电本身的贡献。
  - 非弹窗时策略发出 `scroll(down, amount=200)` 且**在规划前**投递 `MotorEvent("scroll", issued_ms=vt, ttl_ms=800, expected_dy=-0.65*mag)`（伴随放电副本先于自身滚动），随后立即进入慢规划 L。规划延迟：非本地反射调用 `L ~ clip(LogNormal(ln(1050ms), 0.28), 350, 3600)`ms（`fast_vlm` 主确认档；`local_instant` 对照档 L=15ms）。watcher 触发与取消共用虚拟时间推进 `advance_to`，中断丢弃的模型时间累计入 `discarded_model_ms`。
  - **指标**：`success`（世界真值 `popup_confirmed_ms` 非空且未点诱饵且任务成功，L5 级世界状态判定）、`time_to_goal_or_censored_ms`（未成功在 4500ms 处右删失，报告均值作为 RMST 时间度量）、`false_interrupts_self`（在非真实弹窗时间窗外发生的规划中断次数均值）、`total_interrupts`、`voids`、`stale_actions_gt`（世界真值 `v(a,o)>v(a,s(t))` 次数）、`planner_calls`、`discarded_model_ms`、`premature_obs_gt`。

- **D2 就绪收敛曲线（`exp_d2_settle_clean.json` 主曲线 与 `exp_d2_settle_ambient.json` 永动背景压力对照）**：
  - 环境：`CorollaWorld(kind="delayed_ready")`，`load_duration_ms ~ Uniform(420,1100)`、`pause_start_ms ~ Uniform(120,280)`（加载中途存在像素完全静止的平台期陷阱，随后业务行 `Open Row Kappa` 才真正渲染出现）。所有非 smoke 主规模 **7 臂 × N=160（seeds 2000–2159）**：
    1. `pixel_quiet_0.05`（像素连续 0.05s 无变化即判定收敛，无变化上限 `max(0.2, qs)`）
    2. `pixel_quiet_0.10`
    3. `pixel_quiet_0.20`
    4. `pixel_quiet_0.30`
    5. `pixel_quiet_0.60`（像素 0.6s 无变化才收敛）
    6. `fixed_sleep`（固定睡眠 1.0s）
    7. `corollary_postcondition_settle`（伴随放电感知 + 局部面板 OCR 检查 `Open Row Kappa` 出现后做 50ms 保持复核，全程上限 `max_wait_ms=1800ms`）。
  - `clean`（`ambient_motion=False` 静背景）与 `ambient`（`ambient_motion=True` 永动时钟/遥测背景）分开完整报告 7 臂，不合并掩盖。
  - **指标**：`premature`（首次观测时刻 `t_obs < t_ready_truth - 1ms` 的比例）、`success`（随后最多 4 次重观测步内成功点击世界真值目标行的比例）、`mean_overshoot_ms` 与 `p50_overshoot_ms`（`max(0, t_obs - t_ready_truth)`）、`settle_timeout_rate`（未在 1800ms 内收敛的比例）、`mean_time_to_goal_ms`（任务目标达成时间，上限 3200ms 截断）。

- **D3 火控参数绑定（`exp_d3_firetime_constant.json` 与 `exp_d3_firetime_sinusoidal.json`）**：N=300 配对种子/档（`constant` seeds 3000–3299，`sinusoidal` seeds 4000–4299），同种子共享同一个采样慢规划延迟 `L ~ clip(LogNormal(ln(1050),0.28),350,3600)`ms。思考期间本地 CV 颜色/几何检测器（HSV 青绿色块 + 尺寸过滤，纯像素不看真值）以 33.33ms 步长持续观测并喂入 `CandidateTracker` 估计 α-β 速度。目标为 150×44 按钮，运动方式 `constant`（匀速 + 边界反射）或 `sinusoidal`（双轴正弦加速度）。
  4 个对比臂（精确臂名）：
  1. `stale_raw_point_no_guard`：盲用规划前坐标 `x0,y0`（无守卫直接发射）。
  2. `pixel_void_and_reground`：发射前对 160px 目标块做固定位置像素比较（<5% 直接发），若像素失效则重新发起一次模拟 VLM 定位（**在模拟 L_ground 之前截输入图**，L_ground=max(300,0.6L)），最多 4 次尝试，重试耗尽发最新定位点（防无界循环）。
  3. `precompiled_static_coordinate`：预编译静态坐标路线（固定旧点 `x0,y0`，考虑事件触发+routing 时间）。
  4. `corollary_live_track_predict_guard`：用当前帧最新像素检测中心锚定（无新 LLM 调用）+ 本地轨迹估计速度做短前瞻（`lookahead = min(80, 末次观测年龄+12)` ms）投影到发射时刻，并做 IoU 一致性守卫回退。
  - **指标**：点击在发射时刻（+8ms 输入时延）是否落入目标真值框 `hit`、是否落入诱饵框 `wrong_decoy`（分开报告）、平均派发虚拟时间 `mean_dispatch_vt_ms`、平均位置误差 `mean_pos_error_px`、平均守卫作废次数 `mean_guard_voids`、平均重规划次数 `mean_replans`，以及配对精确 McNemar。
  - 预注册边界假说“正弦加速度下预测优势收窄”实测**未成立**（两组均 300/300），如实保留原预注册字段并披露（原因是慢思考期间本地追踪持续刷新，真正外推跨度只有最后一次观测到发射的几十毫秒而非整个 L）。

### EXP B — 原生视频 vs 抽帧 vs 伴随放电事件关键帧（`benchmarks/exp_bc_models.py`）

- **合成场景**：`generate_b_scene(seed, kind_idx)` 生成 2.0s @12fps（24 帧）640×360 动态桌面录屏并编码 H.264 MP4。四类时间感知任务（每类全量 3 个 seed：2000,2003,2006 / 2001,2004,2007 / 2002,2005,2008 / 2003.. — 具体以代码 `seeds=[2000+k*3+j for j in range(3)]` 即 4 类 × 3 seed = **12 个全量场景**；smoke 每类 1 个共 4 个）：
  1. `transient_code`：蓝色 toast 横幅短暂出现 4 字符验证码后消失，问“刚才短暂出现的验证码是什么”（测时间记忆，单看末帧答不出）。
  2. `sequence_order`：ALPHA/BETA/GAMMA/DELTA 依次出现，问第二个出现的词（测时序）。
  3. `count_events`：绿色圆脉冲多次断续出现（持续时长不一），问发生了几次独立事件而非多少帧包含圆（测事件计数）。
  4. `motion_reversal`：橙色方块往复运动，问最后半秒向左还是向右（测末段运动方向）。
- **4 个对比臂**（全部调用本地 `Qwen3-VL-2B-Instruct Q4_K_M`，llama.cpp `b13732` CPU 推理，流式记录 usage 与 timings）：
  1. `single_current`：只给当前最后 1 帧（640×360 JPEG）。
  2. `uniform_8_images`：均匀抽取 8 张历史帧 + 当前帧序列（8 张图输入）。
  3. `native_video_input_video`：原生 MP4 作为 `{"type":"input_video","input_video":{"url":"data:video/mp4;base64,..."}}` 输入（`--video-fps 4` 服务端采样）。
  4. `corollary_event_keyframes`：先用本地 `CorollaryEngine` 在 24 帧上算外感受通量分数（0 模型调用），取首帧、末帧与至多 3 个时域间隔 ≥3 帧的峰值事件帧（≤5 张关键帧 JPEG）+ 同样问题文本。
- **指标**：严格 ITT `success`（按每类规则核对解析后答案是否等于世界真值 `gt`）与 Wilson 95% CI，同时报告服务端 `prompt_tokens`、`completion_tokens`、`prompt_ms`（prefill 毫秒）与总墙钟 `total_ms` 的均值/p50/p95。

### EXP C — Clicking the Past（历史图诱导点向旧位置，`benchmarks/exp_bc_models.py`）

- **场景**：640×360 设置页 6 个网格槽位、同色蓝色按钮。历史截图 `h1` 中目标文字 T 位于槽位 A；当前截图 `h3` 中 T **移到了槽位 B**，同时另一个干扰按钮文字移进了旧槽位 A（位置互换式诱饵）。按钮坐标真值 `box_A`、`box_B` 已知。
- **3 个对比臂**（全量 seeds 3000–3023 共 **24 个配对种子**，smoke 前 3 个）：
  1. `prev_and_current_images`：单条消息给 `[h1, h3]` 两张图 + 提示“第一张是早期截图，最后一张是当前屏幕，点击 T”（对应常见多轮截图上下文习惯）。
  2. `current_only`：只给当前截图 `h3` + 定位指令（`build_grounding_prompt` 官方 Qwen XML point 提示）。
  3. `decoupled_two_stage`：两阶段解耦——Stage A 允许看 `[h1, h3]` 但**只准输出语义目标标签 JSON**（禁止坐标，解析失败/超 40 字符回退为 T 并计 `planner_fallback_count`）；Stage B 定位器**只拿当前截图 `h3` + 语义目标标签**输出坐标（历史绝不进定位器）。
- **坐标解析与判定**：`parse_point_from_text(..., "norm1000")` 解析 Qwen 0–1000 归一化坐标经 `AffineMap` 映射回 640×360 屏幕像素；落在 `box_B` 记 `hit_B=True`，落在 `box_A` 记 `clicked_A_past=True`，同时报告 `parse_ok`。
- **配对统计**：按同一 seed 在 3 臂间的交集做配对 **McNemar 精确双侧检验**（分别检验 `hit_B` 与 `clicked_A_past`），分母为配对种子数。

### EXP E — DynaCU 官方页面限时配对测试（`benchmarks/exp_e_dynacu.py`）

- **环境**：加载固定 commit `19PINE-AI/aoi@5ee56cee…` 的 DynaCU 任务 HTML 与官方环境/动作/评分器，以及 `SuJQ0722/NightWatch@60e47da9…` 的 `ChangeDetector`、`parse_aoi_action` 和 `TrajectoryStore`（官方 `ObservationRecord.to_prompt_text()` 上下文文本）。**不修改任何任务 HTML 或 JS 计时器**。
- **防作弊硬锁（screenshot-only 合同）**：`gt_probe=False`；在 adapter 上强行禁用 `page_elements` / `get_interactive_elements`（一旦调用即抛 `PermissionError` 并增加 `dom_prompt_violations` 计数）；政策提示只含截图 + 官方文本叙事，**绝不把 DOM 元素列表放进 prompt**；`check_done()` 仅用于事后打分，绝不喂回模型。每条 episode 报告 `dom_prompt_violations`（正式结果要求为 0）。
- **预指定任务池**：动态 `DYNAMIC_IDS = ["C-E2","D-E3","D-M1","E-E1","E-E3","F-E2","F-M1","J-E1","J-E2","J-E3"]`（10 个，均为 `eval_type == "dom"` 无外部 LLM judge 依赖），静态对照 `STATIC_IDS = ["S-E1","S-E2","S-E3","S-E4","S-E5","S-E6"]`（6 个）。若因 2 小时容器寿命与 2 核 CPU 速度限制只跑前缀子集 `--max-dynamic K --max-static M`，**在观察任何修复后结果之前**通过 `--max-dynamic/--max-static` 显式声明并对所有臂对称截取，完整任务 ID 列表写入 summary。
- **3 个动态臂**（静态对照跑 `fixed_aoi_2s` 与 `corollary_obs_guard` 两臂）：
  1. `fixed_aoi_2s`：固定首观测等待 2.0s + 每次动作后固定 2.0s 等待（AOI 非流式固定节拍基线），无 watcher 中断、无发射前作废。
  2. `nightwatch_pixel_rules`：基于上游 `ChangeDetector` 的像素显著变化做规划期中断（带 `last_checked` 去重）与发射前 `pixel_void_rule`（局部 160px 块 5% 像素变化即作废重规划，每步最多作废 2 次）+ NightWatch 像素后等待（quiet 0.6s / no-effect 0.6s）。
  3. `corollary_obs_guard`：伴随放电外感受 watcher（只对外感受模态/新异事件触发定向中断，并把局部区域 OCR 文本作为纯文本外感受旁注追加进上下文）+ 发射前运动补偿 `PreCommitGuard`（`stale_patch_max_change=0.35`，非自我滚动像素突变作废，上限 2 次/步）+ 事件驱动 wake/settle（替代固定 2s 睡眠）。
- **公平的速度与分辨率控制（写入 AM-2026-12-28-01）**：
  - 三臂给模型的截图**统一在客户端缩放到 640×360**（纯 PIL 重采样，三臂完全一致），提示词明确声明模型图像尺寸为 640×360；模型输出的 `click(x,y)` 经 `scale_aoi_action` 按 `(1280/640, 720/360)` 精确线性映射回页面视口坐标后再执行。这样测的是策略与上下文机制差异，而非“谁碰巧喂了小图所以 CPU prefill 快”的混淆。
  - 单步输出上限 `max_tokens=56`（足够一行简短 NARRATION（提示词要求 <12 词）+ 一条 ACTION），单次模型超时 `min(75s, max(8s, 剩余预算+8s))`，取消采用 `propagate_cancel=True` + **同步关闭底层 TCP socket**（`shutdown(SHUT_RDWR)`+`close()`）确保 llama-server 毫秒级释放槽位。
  - 墙钟上限 `WALL_CAP_S`：模块默认 **120s**（可通过 `--wall-cap-s` 指定；本仓库正式预算子集使用 `--wall-cap-s 90`）、smoke 默认 **60s**，对同集所有臂完全一致。剩余预算不足 `MIN_NEW_CALL_BUDGET_S=12s` 时不再发起新模型调用直接以 `wall_cap` 收尾；动作后固定/settle 等待均截断到不超过剩余预算；`check_done()` 带 8s 超时。`max_vlm_calls=25`、`max_executed_steps=30` 同为硬预算。外层 harness `wait_for` 硬上限为 `WALL_CAP_S+45s`。模型输入图像统一缩至 640×360 JPEG(quality=85)；后台 `EpisodeStream` 对全臂统一以 **3Hz** 抓流，`StreamHub(maxlen=12)` 控制帧缓冲内存约 33MB。
- **指标与 ITT 规则**：任务成功率完全由官方环境 `check_done()` 在 episode 结束时的返回值判定（模型自称 `done` 但 `check_done()` 为 False 记失败！）。同时报告平均墙钟耗时、非模型推理开销时间 `non_reasoning_s`、执行步数、VLM 调用数、中断次数、作废动作次数、prompt/completion tokens、Wilson CI 与按任务配对的 McNemar（`run_idx=0`）。**基础设施异常与策略性零产出严格区分**：只有在 `vlm_calls_started==0`（连一次模型调用都没发起）、`end_reason=="cancelled_outer"` 或 `exception:*` 时才算基础设施不完整并自动重试（最多 1 次干净重试）；**策略自己在 prefill 完成前反复中断导致 0 完成步（`tokens_prompt` 在取消时未返回 usage 也是 0）属于真实策略失败，绝不重试洗白，直接留在 ITT 分母记 `success=False`**，并完整报告 `interrupted_calls` 与 `discarded_model_s`。若极端情况下仍触发外层硬超时，用 `progress_box` 实时同步的**真实已完成步数、VLM 调用数、token 与最近 `check_done` 真值**写入记录（绝不合成全零），保留在 ITT 分母并在 `harness_outer_timeout_keys` / `harness_outer_timeout_count` 中显式公开。同时报告 `model_busy_including_discarded_s`（含被丢弃推理时间在内的总模型占用）与 `non_reasoning_s`（墙钟减已完成模型推理时间）两种口径。

## 5. 外部参考数字（文献自报，非本机复现）

| 来源 | 文献自报数字 | 使用限制 |
|---|---|---|
| AOI（arXiv:2606.29472） | DynaCU-Bench 上 AOI 39.5% vs ReAct 21.3%（+18.2pp）；统一 screenshot-only 复现表中不同设置约 37.4% | 原始设置含完整人类演示/特权上下文或特定历史窗口的设定差异，需按论文表格原注引用 |
| NightWatch（arXiv:2611.28947） | DynaCU 39.5% → 43.7%（+4.2pp）；OSWorld 非推理开销 -42.2%、成本 -33.5%、成功率 +7.5pp；Wog 稳态监控开销降低 96% | NightWatch-0.8B 训练模型在 GPU 上评测；其 `pixel_rules` 消融是其论文中的下界消融臂 |
| AAPT（arXiv:2607.28399） | 预编译预案图在 600ms 窗口任务成功率从 ~0.50 提升至 ~0.79 | 模拟反应窗口环境，未含 fire-time 坐标绑定 |

任何展示文献数字的表格都必须带“文献自报 / literature-reported”标识与本机实测列物理分开。
<!-- BEGIN_AM12_AM13_PROTOCOL_NOTES -->

---

## 6. AM-12 / AM-13 / AM-14 实际执行与审计补充（与结果文件哈希钉死）

- **AM-12（所有正式 B/C/E 与冒烟后续重跑统一执行）**：`llama-server` `extra_args` 末尾统一追加 `--cache-ram 0 --ctx-checkpoints 0`，与 `-c 4096 -np 1 -b 2048 -ub 2048 --reasoning-budget 0`（B/C 另加 `--video-fps 4`）共同生效。禁用外部 RAM 提示状态缓存和上下文检查点（`b13732` 默认 `--cache-ram 8192` MiB 会在 4GB 机器上累积约 3GB 匿名内存并挤出 GGUF mmap 页），槽内 `-c 4096` KV 容量与权重/prompt/采样参数不变。正式 EXP C 在 AM-12 下从零重跑全部 72 行（预 AM-12 的 38 行整批隔离于 `results/quarantine_pre_fix/`）。
- **AM-13（EXP E 预算子集跨容器挂起恢复）**：AM-11 网格在 EXP B 完成时（08:04:28）选定 `(K=5, M=3)` = 21 集、`--wall-cap-s 90`。平台于 ~08:06 挂起容器，14:45 新容器恢复；先通过 SHA256 重新校验 GGUF 与 pytest（51 项全绿），再严格沿用相同 `--max-dynamic 5 --max-static 3 --wall-cap-s 90` 与 AM-12 服务参数断点续跑（已完成且满足非基础设施过滤器的行由 `done` 集合跳过，绝不重跑洗白），最终完成分母以 `exp_e_dynacu_bounded.json` 与原始 JSONL 为准。预注册原始字段与全部 17 个修订条目（含编号 AM-01 至 AM-14） 原文保存在 `benchmarks/preregistration.json`，当前文件 SHA256 记录在 `benchmarks/prereg_sha256.txt` 的 `current=` 行。
- **AM-14（EXP E `nonlocal` 作用域 bug 整批作废重跑）**：`run_model_monitored` 的 `nonlocal` 漏写 `tokens_prompt, tokens_comp, tokens_cached`，导致每次模型调用完成后在累加 token 时抛 `UnboundLocalError` 并被下方 `except Exception` 捕获为 `res=None`，外层错误地将 `executed_steps += 1`（`outcome=model_error_or_timeout`）。AM-13 的 21 集虽进程 `rc=0` 退出，但审计 `raw_model_texts` 发现 17/21 行含 `UnboundLocalError`、21/21 行 `tokens_prompt==0`、累计 100 条假步。全部 21 行与汇总 JSON 整批隔离入 `benchmarks/results/quarantine_pre_fix/`（附污染审计清单），新增 AST 回归单测 `tests/test_exp_e_nonlocal.py`（测试总数 **51**），并在 AM-14 先推 GitHub 后在同一 `(K=5, M=3, wall_cap_s=90)` 下从第 1 集重跑全部 21 集。**教训：进程退出码 0 不等于实验有效，必须审计 `raw_model_texts` 与 token usage！**
<!-- END_AM12_AM13_PROTOCOL_NOTES -->
