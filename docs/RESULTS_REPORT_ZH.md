# CorollaryCU：AI 如何解决 Computer Use 的截图与视频流速度瓶颈——深度调研、原型实现与预注册实验报告

> **报告日期**：2026-12-28（文献与官方 API 版本核查冻结日 **2026-12-27**）  
> **作者**：tian-tian-git（独立研究）  
> **GitHub 开源仓库**：[github.com/tian-tian-git/CorollaryCU](https://github.com/tian-tian-git/CorollaryCU)（Apache-2.0）  
> **本地模型实测**：Qwen3-VL-2B-Instruct Q4_K_M（+ Q8_0 视觉投影）跑在 llama.cpp `b13732`（commit `c75707e2f`）2 核 CPU、4GB RAM 无 GPU 环境，`temperature=0`  
> **预注册 SHA256**：原始冻结 `3d8015be…08e84a`（一字未改），当前含全部 17 个修订条目（含 AM-01 至 AM-14 编号修订） `current=53f770b5a886be31…`  
> **测试门禁**：**51 项自动化测试全部通过**（含原生协议离线 MockTransport 测试、取消传播测试、AST 防作弊检查）

---

## 1. 一句话回答最初的问题

> **原始问题**：“了解人工智能如何解决 Computer Use 的截图模式，可以变成视频流投喂给大模型分析同时大模型分析思考的时间还很快？”

**答案分三层，每一层都被我们自己的实测数据交叉验证：**

1. **“原生视频编码”确实比“发一叠截图图片”又省又快——但只在模型/服务端原生支持视频编码时成立。**  
   在本地同一台 2 核 CPU 机器、同一个 Qwen3-VL-2B 模型上：一段 2 秒屏幕录屏以原生 `input_video`（H.264 MP4，服务端按 4fps 内部解码合并）输入，平均只需 **516.5 个 prompt token**，prefill 平均 **9.56s**；而均匀抽成 8 张独立 `image_url` JPEG 需要 **1953.5 个 token**（**多 3.78 倍**），prefill 高达 **39.66s**（**慢 4.15 倍**）。两者在这 12 个场景上的最终答对率完全相同（都是 **4/12**，配对 McNemar `0:0, p=1.0`）。  
   相比之下，直接重复发送 `page.screenshot` PNG 轮询还要叠加截图编码和传输开销——H.264 帧间压缩把网络字节压到几十 KB，**但“字节少”不等于“模型内部 token 少”**；只有把视频帧交给模型原生时序编码器合并，视觉 token 才会真正减少。

2. **但“把屏幕做成视频流一直喂给大模型”并不能让点击又快又准——因为大模型“看懂视频”和“在当前屏幕点对坐标”是两件事。**  
   我们的 EXP B 与 EXP C 全量实验直接展示了三个结构性陷阱：
   - **采样时刻滞后与切换丢失**：`input_video` 按固定 `--video-fps` 抽帧生成时间戳，模型看到的是“上次采样时刻”的世界；在 `sequence_order`（卡片每 0.5s 切换、问第二个出现的词）上，原生视频和均匀 8 图**双双 0/3 全错**，反而是纯 CPU 伴随放电引擎用外感受变化峰值挑出的 **≤5 张关键帧做到 3/3 全对**（整体 **7/12**，显著高于只看末帧的 **1/12**，McNemar `p=0.03125`）。
   - **Clicking the Past（历史画面把鼠标拉向过去）**：EXP C 中，即使提示词明写“第一张是早期截图，最后一张才是当前屏幕”，同时喂 `[历史图, 当前图]` 仍让模型 **62.5%（15/24）点进旧位置 A 的诱饵按钮**（精确 McNemar `p=6.1×10⁻⁵`），且双图输入 token 更多、速度更慢（平均 10.7s vs 单帧 5.5s）。**历史适合决定“做什么”，当前画面才决定“点哪里”。**
   - **瞬时窗口“正确但迟到”**：如果弹窗只停留 0.7–1.6s 而模型每次推理要 1s 以上，把更多帧塞进慢模型也救不了它。EXP D1 证明纯像素规则在自我滚动中会陷入“滚动→像素变→中断→再滚动”死循环（平均 91.4 次误中断、126.2 次模型调用、0% 成功）；把预授权的本地守卫反射放在慢解码器之外才能 160/160 完成。

3. **真正接近人类视觉运动速度的架构 = 本地毫秒级多时钟感知 + 语义/空间信道解耦 + 发射前最后一刻坐标绑定 + 预授权快路径 + 独立证据验证（CorollaryCU 已实现）。**  
   人眼不是一台把 60fps 原画无差别倒进大脑高级皮层的摄像机：视网膜做非均匀中央凹/周边采样与亮度增益适应，上丘/丘脑做显著性门控和定向反射，**伴随放电（corollary discharge）**在眼睛/手转动前先给感知系统发一份“我自己要动了”的副本以区分自我运动与外界变化，LIP/FEF 做空间重映射，小脑前向模型预测动作后果，基底节把熟练动作组块化。  
   CorollaryCU 把这些**可计算的原理**实现为模型无关的外层运行时：60Hz 本地视网膜快环 + 2 线程 ROI OCR 旁带 + 事件驱动动作时钟，兼容 Anthropic 最新 `computer_toolset_20260801`（17 成员全协议）、OpenAI Responses `computer` 工具、OpenAI Decisions API、TypeSafe/llama.cpp `/v1/systemone` 决策端点以及本地 Qwen3-VL 原生视频。

---

## 2. 证据分级与调研方法（不拿营销话术冒充事实）

本报告所有结论按四级证据标注：
- **E0 设计推演**：尚未实测的架构假说（文中明确写“假说/建议”）。
- **E1 一手记录 / 文献自报**：官方 API 文档原文参数、论文作者自报分数（标“文献自报”，绝不混作本机复现）。
- **E2 本地直接核验**：亲手编译/运行/抓包/源码审计结果（如 `input_video` token 探针、CDP `startScreencast` 静态零推流、llama.cpp `--cache-ram` 内存剖析）。
- **E3 预注册可复算证据**：预先冻结种子、分母、判据与检验方法的全量实验，附原始 JSON/JSONL、Wilson 95% CI 与精确 McNemar。

重点核查并通读/审计源码的外部项目（运行时从固定 commit 拉取，仓库内不再分发上游代码/页面，许可证分开标注）：
- **AOI / DynaCU-Bench**（arXiv:2606.29472，`19PINE-AI/aoi@5ee56cee…`，代码 MIT、页面数据 CC BY 4.0）。审计发现：上游代码注释与文件头不完全一致——`standard` 模式实际附加 `[PAGE ELEMENTS]` DOM 列表，真正纯截图无 DOM 列表的是 `standard_traj_only`；本项目因此硬锁禁用 DOM 列表并抛错计数。
- **NightWatch**（arXiv:2611.28947，`SuJQ0722/NightWatch@60e47da9…`，Apache-2.0）。本地基线使用其开源的非学习 `pixel_rules`（上游 `ChangeDetector` 原参数 + `last_checked` 去重 + `max_invalidations_per_step=2`），**不是**它在 L40S GPU 上训练的 NightWatch-0.8B 权重，二者在文中严格区分。
- **Clicking the Past**（arXiv:2612.33907，2026-12-21）：原则原文 *"use screen history to decide what to click, and the current screen alone to decide where to click"*——`DecoupledGrounder.ground_current` 在方法签名层面就不接受 `history_images` 参数。
- **AAPT**（arXiv:2607.28399，2026-07-30）：证明预编译扁平条件策略树（T2，仅 64-token observer 路由）在 600ms 争议窗口成功率从反应式 ~0.50 提升到 ~0.79（文献自报），但作者明确指出**未实现发射时刻坐标参数绑定、异步树刷新、验证后技能晋升与撤销**。这三点 CorollaryCU 全部补齐并写入单元测试（`ParamSource` 发射时解析、决策年龄双重检查 `suppressed_late`、`schedule_async_refresh` 原子换树、`SkillLibrary` L4/L5 晋升与失败吊销）。
- **版本核查亮点（截至 2026-12-27 官方文档直读）**：
  - Anthropic GA 工具集为 `computer_toolset_20260801`（17 个成员含 `cursor_position`、`zoom`、`hold_key`；批量动作首个失败后其余返回固定字符串 `"Not executed: an earlier computer action in this turn failed."` 且每个 `tool_use` 都必须在同一条 user 消息收到 `tool_result`；`toolset_name="computer"`；`zoom` 后模型仍输出全屏坐标；缓存断点 ≤4；成批剪截图 + `thinking-binding-controls-2026-08-01` `drop_block`）。
  - OpenAI 当前官方指南示例为 `gpt-6.2-sol` 与 `gpt-6-astra`（旧 `computer-use-preview` 已退役，不作默认）；`pending_safety_checks` 无人工回调批准绝不自动确认。
  - OpenAI Decisions API（`POST /v1/decisions`）当前仅支持 `gpt-6-luna`（厂商称“快约 10 倍”属厂商宣传口径，未付费复现，如实标注）；已实现共享前缀 ≥1024 token 显式缓存断点与 `NONE` 弃权项。
  - Gemini 官方 computer use 直链 `ai.google.dev` 在本沙箱被权限/TLS 拦截未能直读，涉及 `gemini-3.8-flash` 推荐的信息明确标注为“多源二手转述，需在你的网络环境二次核验”。

---

## 3. 全部确认性实验结果（非 smoke，严格 ITT 分母）

> **分母合同**：所有分配样本/episode 全部留在分母（超时、拒答、解析失败、模型报错、策略性自中断全部按失败计）；二分类比例附 Wilson 95% 置信区间；配对结局用精确双侧 McNemar。冒烟测试（smoke）单独放在 `CONFIRMATORY_RESULTS.json` 的 `_smoke_reference_only` 键下，绝不混入本节。

### 3.1 EXP A — 真实捕获与 X11 OS 桌面闭环（`exp_a_capture.json`）

- 静态页面 20Hz 轮询截图：PNG 平均 36.39ms/次（19.0 次/s）；JPEG(q80) 平均 26.67ms/次（20.0 次/s）。
- **静态页面 CDP `Page.startScreencast` 推送**：初始 1.5s 完全静止期只推 **1 帧**，随后做一次真实 DOM 文本修改后 0.8s 内只新增 **1 帧**——浏览器合成器原生就是事件驱动的，静态界面零空白推流！（注：Playwright 同步 API 下 `time.sleep` 不泵事件循环，早期同步写法动画期收 0 帧，改 `asyncio` 后恢复正常，代码已全异步实现。）
- 持续重绘仪表盘 4s：CDP 原始流 39.75 fps / 0.924 MB/s（159 帧）；Corollary 过滤器处理 158 帧只产生 **2 次定向反射**，快环 CPU 均值 **7.12ms/帧**。
- **真实 X11 OS 鼠标闭环（`L5_BUSINESS`）**：自起隔离 Xvfb，`mss` 平均 1.316ms/帧；纯像素按钮 ROI OCR 定位 `"| Desktop Action |"` → **只用 pyautogui OS 鼠标**点击 `[393.5, 300.0]` → 屏幕 OCR 读到 `"| DESKTOP OK |"` 且事后独立 CDP DOM `innerText` 为 `"DESKTOP OK"`，`evidence_achieved = "L5_BUSINESS"`。（早期代码硬编码写 L5 标签、找不到按钮就盲点固定坐标，已全部修复并加 AST 单测锁死！）

### 3.2 EXP D1 — 伴随放电抗自运动与弹窗中断（N=160/臂，seeds 1000–1159）

`fast_vlm` 主确认档规划延迟 `L ~ clip(LogNormal(ln 1050ms, 0.28), 350, 3600)`ms，虚拟时钟，弹窗窗口 Uniform(700,1600)ms：

| 臂 | L5 成功率 | RMST 时间 ms（4500ms 截断） | 误中断均值 | 总中断均值 | 规划器调用均值 | 丢弃模型 ms | 世界真值陈旧动作均值 |
|---|---|---|---|---|---|---|---|
| `fixed_1s` | 0/160 (0.0%) | 4500.0 | 0.000 | 0.00 | 2.74 | 0.0 | 0.544 |
| `nightwatch_pixel_rules_exact` | 0/160 (0.0%) | 4500.0 | 91.425 | 126.23 | 126.23 | 4197.9 | 0.000 |
| `corollary_watch_only_reactive` | 85/160 (53.1%) | 2999.4 | 0.463 | 1.38 | 3.27 | 1092.4 | 0.294 |
| `corollary_full` | 160/160 (100.0%) | 748.2 | 0.000 | 0.91 | 1.00 | 643.2 | 0.000 |
| `corollary_no_cd_ablation` | 160/160 (100.0%) | 743.3 | 2.000 | 3.00 | 3.00 | 589.3 | 1.000 |

配对 McNemar（`corollary_full` vs 对照）：对 `fixed_1s` **160:0**（`p=1.37e-48`）、对 `nightwatch_pixel_rules_exact` **160:0**（`p=1.37e-48`）、对 `corollary_watch_only_reactive` **75:0**（`p=5.29e-23`）、对 `corollary_no_cd_ablation` **0:0（`p=1.0`）**。

- **诚实消融解释**：full 架构的 100% 完成主要由**本地预授权反射层**保障（弹窗确认不等慢模型重新解码）；伴随放电本身的净贡献是把自运动误中断从 **2.00 → 0.00**、陈旧动作从 **1.00 → 0.00**（成功率上无显著差异，如实报告，绝不把功劳全算在 CD 头上）。
- `local_instant`（L=15ms）对照下 5 臂成功率均为 160/160，但像素规则仍有 **36.14** 次平均误中断和更高 RMST（1093ms vs corollary 臂约 818–902ms）。

### 3.3 EXP D2 — 语义后置条件收敛 vs 像素静默（N=160/臂，seeds 2000–2159）

加载时长 Uniform(420,1100)ms，中间存在**像素完全静止的平台期陷阱**（随后 `Open Row Kappa` 才出现）：

| 臂 | 静背景：提前观察率 | 静背景：成功率 | 静背景：平均过冲 ms | 永动背景：提前观察率 | 永动背景：收敛超时率 |
|---|---|---|---|---|---|
| `pixel_quiet_0.05` | 160/160 (100.0%) | 65/160 | 0.0 | 0.0% | 100.0% |
| `pixel_quiet_0.10` | 160/160 (100.0%) | 81/160 | 0.0 | 0.0% | 100.0% |
| `pixel_quiet_0.20` | 156/160 (97.5%) | 133/160 | 4.6 | 0.0% | 100.0% |
| `pixel_quiet_0.30` | 133/160 (83.1%) | 159/160 | 57.1 | 0.0% | 100.0% |
| `pixel_quiet_0.60` | 64/160 (40.0%) | 160/160 | 383.1 | 0.0% | 100.0% |
| `fixed_sleep` | 27/160 (16.9%) | 160/160 | 238.8 | 16.9% | 0.0% |
| `corollary_postcondition_settle` | 0/160 (0.0%) | 160/160 | 77.4 | 0.0% | 0.0% |

- **静背景核心对比**：`corollary_postcondition_settle` 提前观察 **0/160**、成功 **160/160**、平均过冲 **77.4ms**（p50 79.6ms）、平均达成时间 **947.8ms**；固定睡眠 1.0s 提前观察 **16.9%**（过冲 238.8ms），`pixel_quiet_0.60` 提前观察 **40%**（过冲 383.1ms）。
- 永动背景压力组（`ambient`，时钟/遥测永动）：所有 `pixel_quiet_*` 臂 **100% 收敛超时**（被背景动画永远卡住），而 `corollary_postcondition_settle` 依然 **0% 提前、100% 成功、77.4ms 过冲**——用目标局部 OCR 后置条件替代“整屏像素不动”，同时摆脱了平台期陷阱和背景永动噪声。

### 3.4 EXP D3 — 发射时刻参数绑定（N=300 配对种子/档）

| 臂 | 恒速目标 hit | 正弦加速度目标 hit | 恒速平均位置误差 | 恒速平均派发虚拟时刻 |
|---|---|---|---|---|
| `stale_raw_point_no_guard` | 4/300 (1.3%) | 4/300 (1.3%) | 253.60px | 1094.0ms |
| `precompiled_static_coordinate` | 4/300 (1.3%) | 4/300 (1.3%) | 253.60px | 1094.0ms |
| `pixel_void_and_reground` | 6/300 (2.0%) | 2/300 (0.7%) | 195.01px | 3049.3ms |
| `corollary_live_track_predict_guard` | 300/300 (100.0%) | 300/300 (100.0%) | 1.41px | 1094.0ms |

- 配对 McNemar 恒速 hit：296:0（`p=1.57e-89`）对盲发旧点；294:0（`p=6.28e-89`）对像素失效重规划。
- **预注册假说被证伪，原文保留**：预注册假设“正弦加速度下外推优势会收窄”，实测正弦组依然 **300/300** 未收窄。原因：慢模型思考 1.1s 期间本地追踪器一直在刷新目标位置，真正外推跨度只有最后一次观测到发射之间的几十毫秒，而不是整个 1.1s。我们不改预注册原文掩盖失败预测。
- 恒速 corollary 臂模拟器另记 `wrong_decoy` 标志 7/300（2.33%，模拟器在交互中记录诱饵触达标志，与最终 `hit` 指标分开如实报告）。

### 3.5 EXP B — 原生视频 vs 抽帧 vs 伴随放电事件关键帧（全量 12 场景 × 4 臂 = 48 行，0 错误，非 smoke）


| 臂 | 总体成功率 [Wilson 95%] | 短暂验证码 | 顺序第2项 | 事件计数 | 末段方向 | 平均输入 token | 平均 prefill | 平均总耗时 |
|---|---|---|---|---|---|---|---|---|
| `single_current` | **1/12 (8.3%)** [1.5%, 35.4%] | 0/3 | 0/3 | 0/3 | 1/3 | 284.8 | 4.91s | 5.15s |
| `uniform_8_images` | **4/12 (33.3%)** [13.8%, 60.9%] | 3/3 | 0/3 | 0/3 | 1/3 | 1953.5 | 39.66s | 40.02s |
| `native_video_input_video` | **4/12 (33.3%)** [13.8%, 60.9%] | 3/3 | 0/3 | 0/3 | 1/3 | 516.5 | 9.56s | 9.94s |
| `corollary_event_keyframes` | **7/12 (58.3%)** [32.0%, 80.7%] | 3/3 | 3/3 | 0/3 | 1/3 | 1217.5 | 24.02s | 24.31s |

- 配对 McNemar（`success`，N=12 配对种子）：`事件关键帧` vs `单帧` = **6:0（p=0.03125）**；`原生视频` vs `8图` = **0:0（p=1.0）**；`事件关键帧` vs `原生视频` = **3:0（p=0.25，方向占优但小样本未达 0.05 显著）**；`事件关键帧` vs `8图` = **3:0（p=0.25）**。
- 原生 `input_video` 相对 8 图：token 省 **3.78×**、prefill 快 **4.15×**、总耗时快 **4.03×** 且逐种子成败完全一致——**原生视频输入在“省 token + 省 prefill”上是真实有效的技术，问题在于它不能独自解决末帧时效与点击位置绑定**。

### 3.6 EXP C — Clicking the Past（24 配对种子 × 3 臂 = 72 行全有效，非 smoke）

| 臂 | 命中当前目标 B | 点击旧位置 A 诱饵 | 解析成功 | 规划回退 | 平均输入 token | 平均墙钟 |
|---|---|---|---|---|---|---|
| `prev_and_current_images` | 7/24 (29.2%) | 15/24 (62.5%) | 24/24 | 0 | 504.2 | 10.71s |
| `current_only` | 24/24 (100.0%) | 0/24 (0.0%) | 24/24 | 0 | 248.0 | 5.52s |
| `decoupled_two_stage` | 24/24 (100.0%) | 0/24 (0.0%) | 24/24 | 0 | 746.0 | 15.29s |

- 配对 McNemar：`hit_B`（`current_only` 或 `decoupled` vs `prev_and_current_images`）不一致对 **17:0，p = 1.53×10⁻⁵**；`clicked_A_past` **15:0，p = 6.10×10⁻⁵**；`current_only` vs `decoupled` **0:0，p = 1.0**。
- 结论：**解耦定位在 24 个场景上 100% 消除了历史旧位置点击**，且 Stage A 语义规划 24/24 输出合法目标标签零回退。代价是双调用延迟（15.3s vs 5.5s），在我们的解耦实现中 Stage B 只看当前帧与标签，且已通过本地 ROI OCR 复核标签防“旧标签配新诱饵”。

### 3.7 EXP E — 官方 DynaCU 限时配对子集（非 smoke，预注册预算前缀子集）

- **性质声明**：这是官方 DynaCU 未修改页面/计时器/验证器上的**有界墙钟配对协议**（统一 `wall_cap_s = 90s`、模型输入统一 640×360 映射回 1280×720、`max_tokens=56`、3Hz 后台抓流），按 AM-11 确定性网格在观察结果前锁定 `(K=5, M=3)` = **21 集目标子集**（AM-13 续跑批因 nonlocal bug 被审计整批隔离，最终采用 **AM-14 修复后从第 1 集干净重跑的全部 21 集**，0 幽灵步）。**它不是 DynaCU 全量 100 任务排行榜复现，也不与 GPU 前沿模型 45–240s 分数直接比较。**
- 实际完成动态任务 ID：`C-E2, D-E3, D-M1, E-E1, E-E3`；静态对照 ID：`S-E1, S-E2, S-E3`。

动态子集：
| 臂 | 官方 DOM 真值成功率 (ITT) | 平均墙钟 s | 平均执行步 | 平均 VLM 调用 | 平均中断/作废 | DOM 泄漏违规 | 外层硬超时 |
|---|---|---|---|---|---|---|---|
| `fixed_aoi_2s` | **2/5 (40.0%)** | 62.0 | 3.80 | 3.80 | 0.00 / 0.00 | 0 | 0 |
| `nightwatch_pixel_rules` | **1/5 (20.0%)** | 40.3 | 0.20 | 22.00 | 21.80 / 0.00 | 0 | 0 |
| `corollary_obs_guard` | **2/5 (40.0%)** | 54.4 | 1.80 | 10.40 | 7.80 / 0.80 | 0 | 0 |

静态对照：
| 臂 | 官方 DOM 真值成功率 (ITT) | 平均墙钟 s | 平均执行步 | 平均 VLM 调用 | 平均中断/作废 | DOM 泄漏违规 | 外层硬超时 |
|---|---|---|---|---|---|---|---|
| `fixed_aoi_2s` | **1/3 (33.3%)** | 67.0 | 4.00 | 4.00 | 0.00 / 0.00 | 0 | 0 |
| `corollary_obs_guard` | **1/3 (33.3%)** | 70.5 | 2.67 | 5.33 | 0.67 / 2.00 | 0 | 0 |

逐任务原始结果矩阵（✅=官方 `check_done()` 通过；步=实际执行步数，调=VLM 发起调用次数）：

| 任务 | fixed_aoi_2s | nightwatch_pixel_rules | corollary_obs_guard |
|---|---|---|---|
| `C-E2` | ✅ 步1/调1 (15s) | ✅ 步1/调10 (42s) | ✅ 步1/调5 (22s) |
| `D-E3` | ❌ 步6/调6 (90s) | ❌ 步0/调25 (35s) | ❌ 步3/调9 (83s) |
| `D-M1` | ❌ 步5/调5 (93s) | ❌ 步0/调25 (42s) | ❌ 步0/调25 (55s) |
| `E-E1` | ❌ 步5/调5 (80s) | ❌ 步0/调25 (27s) | ❌ 步4/调8 (87s) |
| `E-E3` | ✅ 步2/调2 (33s) | ❌ 步0/调25 (55s) | ✅ 步1/调5 (25s) |
| `S-E1` | ✅ 步2/调2 (27s) | — | ✅ 步2/调3 (24s) |
| `S-E2` | ❌ 步6/调6 (86s) | — | ❌ 步4/调10 (91s) |
| `S-E3` | ❌ 步4/调4 (87s) | — | ❌ 步2/调3 (96s) |

**EXP E 最突出的机制发现——在真实官方网页上亲眼看到 `pixel_rules` 自杀式中断**：
- **像素规则在真实官方页面上内耗惊人**：`nightwatch_pixel_rules` 在 5 个动态任务上平均发起 22.00 次 VLM 调用却被自我中断 21.80 次，平均只执行 0.20 步，非推理开销均值 36.79s；例如在 `D-E3` 上它在约 35.2 秒内 25 次调用 25 次中断、0 步执行就耗尽 `max_vlm_calls=25`（`end_reason=max_vlm_calls`，如实记为 ITT 失败，不按“基础设施失败”重试洗掉）。原因：动态页面的持续视觉变化让纯像素门不断取消自己的慢推理；同时它的 DOM 成功率只有 1/5。
- **伴随放电组的对比结果与自身短板都如实写**：`corollary_obs_guard` 动态 DOM 成功率为 2/5（与固定 2s 基线的 2/5 相同，配对 McNemar p=1.0；高于像素规则 1/5 但不一致对仅 1:0、p=1.0，小样本不夸大显著性），平均墙钟 54.4s（固定基线 62.0s），发射前守卫平均作废拦截 0.80 次/集过期点击；静态对照成功率同为 1/3（不退化）。**但 `corollary_obs_guard` 在 `D-M1` 高频外感受页面同样出现了 25 次调用 25 次中断、0 步执行**——证明扣除自我运动虽消除了滚动误触发，面对持续外部新异刺激仍需加“中断退避熔断”让慢模型至少跑完一次完整推理。
- 所有报告的 episode 的 **DOM prompt 泄漏违规计数为 0**。在 2 核 CPU + 2B 本地小模型 + 90s 限时条件下，官方动态任务的最终 DOM 业务达成率对所有臂都非常低（大量在 wall_cap 结束）——这真实反映了小模型规划 grounding 在复杂网页上的能力上限；**本项目不编造也不夸大自己在 DynaCU 上的任务成功率**。
- **原始 `step_logs` 揭示 2B 模型在 AOI 自由文本动作语法下的坐标先验陷阱**：多条失败 episode 中模型反复输出 `click(640, 360)`（例如 `S-E2` 连出 4 次相同文本、`D-E3` 坐标从 `(500,180)` 被放大成 `(1000,360)` 后模型下一轮跟着输出 `(1000,400)` 再放大成 `(2000,800)`）。在 640×360 模型输入图里 `(640,360)` 是右下角，经 `scale_aoi_action` ×2 映射到 1280×720 页面就变成 `(1280,720)` 边缘导致 `exec_ok=false`；部分模型输出（如 `click(488, 698)`）甚至超出声明的 640×360 尺寸却仍按像素坐标解析。这直接解释了为什么 **EXP C 用 Qwen 官方 `<points>` 0–1000 归一化格式能 24/24 全对**，而 AOI 自然语言 `click(x,y)` 语法会让受预训练 1280×720 屏幕先验影响的小模型 grounding 失准（且 `select(#shipping-method, ...)` 未命中选择器会阻塞 30s Playwright 超时空耗墙钟，见 `S-E3` `non_reasoning_s` 高达 38.6s/61.3s）。

---

## 4. 负面结果、未达显著项与边界总清单（同样重要，单独集中展示）

1. **D1 `no_cd` 消融成功率打平**：`corollary_full` 与 `corollary_no_cd_ablation` 成功率都是 160/160（`p=1.0`）。伴随放电减少的是误中断与陈旧动作，不是在这个特定任务上决定成功率成败的唯一因素。
2. **D3 正弦边界假说被证伪**：预注册预测正弦加速度会缩小预测优势，实测仍 300/300（保留原文并公开说明原因）。
3. **EXP B 事件关键帧 vs 原生视频仅 3:0（`p=0.25`）**：虽然 3 个独有赢局都在 `sequence_order`、0 个独有输局，但样本量 12 下精确 McNemar 功效不足，不宣称“显著优于视频流”；`count_events` 四臂全部 0/3。
4. **EXP C 两阶段解耦更慢**：在任务已给出目标文字的场景中，`decoupled_two_stage` 平均耗时（15.3s）反而高于直接单帧定位（5.5s）。解耦买的是“历史不污染坐标定位信道”的安全性，不是无条件加速。
5. **未测试付费前沿云模型分数**：沙箱内置网关对模型接口返回 HTTP 403（`api_key_path_forbidden`），没有伪造 Claude/GPT/Gemini 的任何实测分数；所有 Claude/GPT/Gemini 适配器均通过离线 `httpx.MockTransport` 协议单测验证。仓库已提供完整适配代码，你填入自己的 API Key 即可在原生 `computer_toolset_20260801` / Responses `computer` 上跑多时钟运行时。
6. **本地未跑 NightWatch-0.8B GPU 权重**：只跑了它论文中的非学习 `pixel_rules` 基线（上游原代码原参数），与 GPU 训练模型严格区分。
7. **EXP E 只是预算受限前缀子集**（AM-11 预先固定的 21 集规则、非全量 100 任务），并如实披露跨容器挂起后的 AM-13 批次因 `nonlocal` 漏声明 token 计数器触发 `UnboundLocalError` 被整批隔离、最终采用 **AM-14 修复后从第 1 集干净重跑的全部 21 集**（策略性 0 步绝不重试洗白）。

---

## 5. 沙箱工程排障实录：4GB 内存无 GPU 跑多模态基准踩过的 7 个深坑（对其他开发者极有用）

1. **llama.cpp `b13732` 默认 `--cache-ram 8192`（8GB！）在 4GB 机器上是内存定时炸弹**：
   - 现象：C 跑到第 ~33 行后单请求耗时从 6.5s 突然跳到 33–47s，`vmstat` 显示磁盘读 `bi ≈ 1.07 GB/s`、内核态 `sy=66%`、解码跌到 **0.91 tok/s**。
   - 根因（`/proc/<pid>/status` 与 `smaps_rollup` 铁证）：`b13732` 默认开启高达 **8192 MiB** 的外部 RAM 提示状态缓存与每槽 32 个上下文检查点。连续处理 ~38 个带唯一新图片的请求后，`llama-server` 的匿名内存 `RssAnon` 涨到 **3,035 MB**，把 mmap 的模型权重页挤到只剩 **42MB** 驻留内存（`RssFile`），每次解码都在从磁盘换入权重。
   - 解法：所有服务启动统一加 `--cache-ram 0 --ctx-checkpoints 0`（AM-12，先登记预注册再重跑），并保持 `-np 1 -c 4096 -b 2048 -ub 2048`。修复后 `RssAnon` 连续一小时锁死在 **1.79GB（C）/ 1.97GB（B）**，`bi≈0`，prefill 时间逐行波动 <1%。**在 4–8GB 小内存机器上自托管 llama.cpp 多模态服务的人，请务必检查这一项默认配置！**
2. **永远不要并发跑两个 `llama-server`**：两个进程 mmap + KV 同时争抢 4GB RAM 会直接引发内核页错误风暴甚至触发平台 OOM 重启容器。我们的编排器每次启动子步骤前扫描 `/proc` 确保 0 个残留 `llama-server`。
3. **FUSE 挂载盘（`/mnt` portal）的写入陷阱**：在 `/mnt` 上用 `open(..., 'a')`（`O_APPEND`）写新文件会出现 staging 文件暂时不可见、第三次打开报 `FileNotFoundError` 丢已写行；对全新文件 `Path.write_text()` 也可能静默抛错。解法：**先写本地 ext4 `/tmp` 并 flush**，再用 `shutil.copyfile` 定期全量镜像到 `/mnt`（独立 sidecar 守护进程），断点恢复从 `/tmp` 与 `/mnt` 合并按 `key` 去重。
4. **httpx 流式请求“优雅关闭”会卡死服务端槽位**：`async with client.stream(...)` 在 `__aexit__` 调 `aclose()` 时，若 SSE 缓冲区仍有活跃数据，关闭可能阻塞十几分钟，导致 llama-server 的 slot 一直被占（实测挂过 14 分钟）。解法：取消时先同步拿底层 TCP socket 执行 `shutdown(SHUT_RDWR)` + `close()`，让服务端毫秒级收到 FIN/RST 释放槽位；用 `_cancel_requested` 标志区分外部 `task.cancel()`（抛 `CancelledError`）与策略内部 `cancel_inflight()`（返回 `cancelled=True` 响应）。
5. **`asyncio.CancelledError` 是 `BaseException` 不是 `Exception`**：`finally` 块里 `await` 被取消的子任务若只写 `except Exception: pass`，会直接漏过清理逻辑，导致后台抓屏协程和浏览器连接泄漏污染后续 episode。所有清理 `await` 必须 `except BaseException` 并包 `asyncio.wait_for` 超时上限。
6. **截图帧缓冲 `StreamHub(maxlen=160)` 能吃掉 442MB 裸像素**：160 张未压缩 1280×720 RGB 数组 ≈ 442MB，加上 10Hz PNG 抓屏又吃掉近 1 个 CPU 核编码，直接把 2 核机器上的 llama 解码拖垮。改为 **3Hz 统一抓流 + `StreamHub(maxlen=12)`（约 33MB）** 后内存与 CPU 立刻回落。
7. **后台异步路径里的隐性 `NameError` 与模型坐标误导**：例如 `router.py` 漏 `import asyncio`（已在测试覆盖修复）；提示词里写“图宽 640 高 360”裸数字时，2B 模型有时会直接抄 `640, 360` 当坐标——必须在 prompt 里用官方 Qwen3-VL XML `<points x1="..." y1="...">` 0–1000 归一化格式或显式声明像素坐标空间并做 `AffineMap` 显式换算。
8. **退出码 `rc=0` 不代表实验数据有效（AM-14 实战教训）**：EXP E 续跑 21 集以 `rc=0` 正常退出，但审计 `raw_model_texts` 和 `tokens_prompt` 发现 `run_model_monitored` 的 `nonlocal` 漏写了 `tokens_prompt` 等计数器——每次模型正常返回后累加 `tokens_prompt += ...` 立刻抛 `UnboundLocalError`，被下方的 `except Exception` 当作模型调用失败捕获，外层又把 `executed_steps += 1`（`outcome=model_error_or_timeout`）！结果 21 集一行真实动作都没点到页面上，却记录了 100 个“执行步”！**必须把整批数据隔离重跑、在预注册里公开记录，并写 AST 单测禁止嵌套函数累加未声明 `nonlocal` 的外层变量；更根本的工程习惯是：运行任何代理基准，交付前必须抽查原始模型输出文本与 token 统计非零且非异常字符串。**

---

## 6. 面向未来 6–18 个月：哪些路线最值得投入？

按“杠杆大小 × 可落地性”排序（E0/E1 综合判断，非承诺）：

1. **双通道输入 + 注意力掩码训练（最值得模型团队做的 E0 假说）**：训练时直接给模型 `[低频视频流 tokens（带时间戳）] + [高频当前帧锚 tokens（标 CURRENT）]`，在训练目标中约束**定位 token 只能 attend 当前帧的空间表征**，规划 token 才 attend 历史视频 KV——把 Decoupled Grounding 从两次 API 调用变成一次前向里的结构注意力掩码，从模型权重层面根绝 Clicking the Past。可用 Qwen3-VL 开源权重做 LoRA SFT 快速验证。
2. **类型化快速决策端点 + 客观探针的混合 watcher**：用本地小决策模型（llama.cpp `/v1/systemone` 跑 d3/OpenJev 系 GGUF）或云端 Decisions 做低延迟“是否语义就绪/是否继续”判断，但 NightWatch 已证明未做 GUI 时序校准的通用决策模型在 settledness 上偏弱——必须与确定性守卫/OCR 后置条件组合，不盲信黑盒概率。
3. **可验证沙箱分叉推测（Browser Fork / Eidolon 思路）**：把高风险候选分支放进隔离浏览器 context 或 VM 快照试跑比对，命中后再回真实环境做发射前守卫复核提交，既拿到推测执行的速度，又不在真实账号上盲猜乱点（本项目 `BrowserForkSpeculator` 已实现 loopback/file 白名单隔离框架）。
4. **自托管推理引擎级协同**：若部署 vLLM/SGLang/自编译 llama.cpp，可叠加 FocusUI（PosPad 位置连续性 token 压缩，保留 30% token 在 ScreenSpot-Pro 仅降 3.2%，文献自报）、STaR-KV（20% KV 预算降峰值显存近 40%，文献自报）与固定提示前缀（图片放最前、历史文本放后面）保持 KV cache 命中。牢记 AQuaUI 的教训：**省 token 数不等于端到端更快**，小模型上额外剪枝索引开销可能净亏，必须测端到端墙钟。
5. **混合协议优先、像素兜底**：Anthropic 同时提供 `computer_toolset_20260801` 与 `browser_toolset_20260801`、OpenAI 推 `browser`/`computer` 与沙箱代码执行——能用结构化 accessibility/DOM 操作稳定完成的动作优先走程序接口，Canvas/游戏/自绘界面再切回纯像素 + 伴随放电守卫闭环。

---

## 7. 如何在你自己的机器上复现与使用

### 7.1 零成本离线验证（不需要任何 API Key）
```bash
git clone https://github.com/tian-tian-git/CorollaryCU.git
cd CorollaryCU
pip install -e ".[all]" pytest pytest-asyncio
python -m playwright install chromium
PYTHONPATH=src python -m pytest tests -q     # 51 项离线/AST 单测应全部通过

# 零 Key 本地模拟运行时演示
corollary-cu run --backend sim --scenario moving_target --task "Click 'Approve Plan Omega'"
corollary-cu serve --host 127.0.0.1 --port 8765   # 打开 http://127.0.0.1:8765 看观测台
```

### 7.2 一键拉取外部基准与本地模型跑实测
仓库提供 `scripts/bootstrap_and_run_models.py`（自动恢复预编译 llama.cpp b13732 含全部 `.so`、ModelScope 分段并发下载并 SHA256 校验 GGUF、tessdata、固定 commit AOI/NightWatch 解压到本地 ext4、单 server 防重叠守卫）：
```bash
# 跑 EXP C 全量 (24 种子 × 3 臂) + EXP B 全量 (12 场景 × 4 臂)
python scripts/bootstrap_and_run_models.py --suite bc

# 跑 EXP E 官方页面有界子集（自行指定对称预算，例如 3 动态 + 2 静态）
python scripts/bootstrap_and_run_models.py --suite e --max-dynamic 3 --max-static 2 --wall-cap-s 90

# 纯虚拟时钟机制实验（D1/D2/D3）与真实捕获实验（A，不需要 VLM 常驻）
python benchmarks/exp_d_mechanisms.py
python benchmarks/exp_a_capture.py
```

### 7.3 接入你自己的付费前沿模型（适配器已实现并离线单测过）
```python
# Anthropic computer_toolset_20260801 原生循环（含批量遇错即停、cache 断点、zoom 坐标不变量）
from corollary_cu.models.anthropic_cu import run_anthropic_computer_loop
# result = await run_anthropic_computer_loop(task="...", model="claude-opus-5-6",
#     execute_action_fn=your_guarded_driver_fn, before_action=your_guard_hook)

# OpenAI Responses computer 工具循环（pending_safety_checks 默认不自动批准）
from corollary_cu.models.openai_cu import OpenAIComputerCodec
```
把你的动作执行函数接到本项目的 `PreCommitGuard` + `ApprovalLedger`（哈希绑定一次性审批令牌）与 `EvidenceVerifier`（L1–L5）上，即可获得伴随放电与解耦接地的全部护栏。默认 `risk.mode = "strict"`：外部写入、购买、数据发送、不可逆操作未经人工哈希令牌审批一律拒绝执行。

---

## 8. 许可与致谢

- CorollaryCU 原创代码：**Apache-2.0**（`LICENSE`、`THIRD_PARTY_NOTICES.md`）。
- AOI（代码 MIT / 页面数据 CC BY 4.0，Li & Shi, 2026, arXiv:2606.29472）与 NightWatch（Apache-2.0，Su et al., 2026, arXiv:2611.28947）通过固定 commit 在运行时拉取，不在本仓库二次分发源码或页面。
- Qwen3-VL-2B-Instruct GGUF（Apache-2.0）、llama.cpp（MIT）、Tesseract（Apache-2.0）。所有原始结果 JSON/JSONL 与预注册修订历史均在仓库 `benchmarks/` 下开放审计。
