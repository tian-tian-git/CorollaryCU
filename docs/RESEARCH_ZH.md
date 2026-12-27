# CorollaryCU 深度调研报告：从人眼到大脑再到手，以及 Computer Use 快起来的所有可能路径

> 调研冻结日期：**2026-12-27**（所有官方文档与开源仓库版本均在该日核查）。  
> 读者定位：希望理解“人类视觉—大脑—动作”如何启发下一代 Computer Use，并需要知道**工程上哪条路真正有效、哪条路只是营销话术**的研究者与开发者。

---

## 0. 研究方法、证据分级与本报告立场

本报告遵循“**更深入而非更大**”的原则：不从二手综述的总结句出发，而从三类原始材料出发并做本地受控实验交叉验证：

1. **一手原始资料**：
   - 官方 API 文档原文：Anthropic Computer Use / Claude Platform Release Notes、OpenAI Computer Use Guide / Decisions Guide、Microsoft Win32 Desktop Duplication API、Apple ScreenCaptureKit 文档页、XDG Desktop Portal ScreenCast D-Bus 接口规范、PipeWire `spa_meta_cursor` 头文件文档。
   - 论文原文（arXiv HTML / PDF、CVF OpenAccess、ACL Anthology、PMC/PubMed 原文）：Clicking the Past（2026-12-21）、AAPT（2026-07-30）、NightWatch（2026-11-21）、AOI（2026-06）、cua-speedrun（2026-09-30）、FocusUI、AQuaUI、GUIPruner、STaR-KV、GUI-KV、StreamMind、StreamBridge、StreamAgent、MiniCPM-o 4.5、FoveaFocus（2026-12-03）、Eidolon（2026-12-14）、HybridSpec-CUA（2026-12-01）等。
   - **未修改的开源代码审计**：在本地克隆了 AOI（`5ee56cee…`，MIT 代码 / CC BY 4.0 数据）、NightWatch（`60e47da9…`，Apache-2.0）、Qwen3-VL 官方仓库与 `2d_grounding.ipynb`、llama.cpp `b13732`（`c75707e2…`）源码，逐行阅读 `loop.py`、`diff.py`、`browser_env.py`、`observation_record.py`、`cu_model.py`、`server/README.md`。
2. **本机实测探针**（环境：2 CPU 核，支持 AVX2/AVX512，4GB RAM，无 GPU，Debian Linux，Chromium 151）：
   - 真实编译 `llama-server`（b13732），通过 ModelScope 分段并发下载 `Qwen/Qwen3-VL-2B-Instruct-GGUF`（Q4_K_M 语言权重 + Q8_0 视觉投影，Apache-2.0），运行真实图像点定位、前缀缓存、`input_video` 原生视频输入与图片列表对照实验。
   - 真实启动 Chromium 测试 CDP `Page.startScreencast`、X11 Xvfb + `mss` + `pyautogui`、Tesseract 常驻内存 C++ API（`tesserocr`）与 RapidOCR。
3. **证据分级标注约定**（借用系统可靠性工程惯例）：
   - **E0 = 假设 / 设计推演**：合理但尚未证实的机制假设。报告明确写出“假设/推测”，绝不写成“已证明”。
   - **E1 = 一手直接记录**：官方文档明确写的参数、接口字段、限制声明；论文自报的实验数字（属于**厂商/论文作者报告的测量**，标记为 E1-文献，不等同于我们在本机复现）。
   - **E2 = 本地针对性独立核验**：我们亲手编译、运行、抓包、测时或代码审计得到的结果。
   - **E3 = 限定假设下的可复核证明**：在明确种子、明确协议、固定分母下由配对统计检验支撑的结果（附原始 JSONL 与脚本）。
   - 未能直接打开或权限拒绝的官方页面（如 `ai.google.dev` 在本沙箱返回 permission denied / SSL_ERROR_SYSCALL），明确标注**“官方直链未核验，仅作线索，引用其具体数字前需二次核对”**，不拿转述冒充一手核验。

### 一句话核心结论

> **把截图循环改成 60fps 原始视频流喂给大模型，通常不会让 Computer Use 更快——在多数模型接口上它反而更慢、更贵、更容易“点击过去”。真正接近人类视觉反应速度的路线是：把高频感知、时空压缩、动机/动作副本（corollary discharge）和运动重映射放在本地毫秒级回路里；让历史叙事与当前位置分开处理；把可预授权的响应在慢模型解码之前预编译好；所有非预授权动作在发射前最后一刻绑定当前坐标并由独立验证器检查 L1–L5 证据。**

---

## 1. 人类视觉到动作：真实机制是什么，哪些能映射成计算

### 1.1 视网膜：不是一台均匀 30fps 相机

**机制事实（E1，经典视觉生理）**
- **不均匀采样密度（中央凹 vs 周边）**：视网膜中央凹（fovea）拥有极高的感光细胞与神经节细胞空间密度，负责高敏锐度的精细阅读与识别；周边视网膜空间分辨率迅速下降，但对大尺度运动、闪烁、对比变化的相对时空敏感度突出。中央凹只占视野极小的立体角，但占据初级视皮层 V1 不成比例的皮层代表区（皮层放大，cortical magnification）。
- **感受野与横向抑制**：视网膜神经节细胞呈“中心兴奋—周边抑制”的拮抗感受野（on-center / off-center），天然计算局部对比与边缘，而不是原样上报每个像素绝对亮度；神经节细胞对持续静止刺激的放电会适应（adaptation），对明暗出现（onset）与消失（offset）瞬变更敏感。
- **M / P / K 平行通路分工**：大细胞（magnocellular, M）通路偏重视觉大尺度亮度变化、低对比运动与快速瞬态、无色觉；小细胞（parvocellular, P）通路偏重细节、空间高频与颜色；小细胞之外的颗粒细胞（koniocellular）通路参与蓝黄颜色与特定前馈/反馈信号。
- **亮度适应（Weber–Fechner 类机制）**：感光系统按局部平均亮度缩放增益，因此对整体亮度变暗/变亮的绝对差分有很强的归一化能力（Web/暗色模式切换、弹窗背景压暗不应被当成全屏语义变化）。

**工程映射与验证状态**
- **工程实现（CorollaryCU）**：
  - 低分辨率全局概览图（低 token 预算）+ 按需高分辨率局部 ROI 原尺寸裁切（`FoveatedBuilder`）对应“周边发现、中央凹细看”。
  - `frame.gray` + 全局中位亮度差 `median(cur - aligned_prev)` 扣除 + 像素对比阈值 `|ΔI - median(ΔI)|` 对应亮度适应与去亮度偏移（`tests/test_corollary.py` 中全局亮度减 35 灰阶测试：`exafference_frac < 0.01`）。
  - 形态学开运算滤掉 1–2px 光标闪烁毛刺 + 按外部块面积分级对应瞬态通道与小目标滤波。
- **边界声明（反伪科学）**：我们没有模拟视锥细胞光电化学或脉冲发放时序。这里借鉴的是**非均匀空间预算、增益归一化、瞬态增强**这三个可计算的算法原理，而不是宣称神经网络层等同于视网膜细胞。

### 1.2 丘脑 LGN / 枕核 Pulvinar 与上丘：视觉门控与“先看哪里”的定向反射

**机制事实（E1）**
- LGN 不仅是视网膜到 V1 的中继站，还接收大量皮层反馈与脑干输入，对信息上行进行门控（gating）；眼跳抑制相关的神经元相关信号部分被认为在 LGN 或更早通路出现，而皮层运动区 MT 对运动抑制的神经相关信号更明确（Wurtz 2008 综述明确指出具体通路仍有研究细节未定，诚实标注这一点）。
- **上丘（Superior Colliculus, SC）**接收视网膜直接投射（绕过一部分较慢的初级皮层通路），建立视网膜拓扑的空间显著性图，驱动快速眼球定向运动（saccade）和空间注意转移。突然出现在周边视野的新异刺激能触发快速定向反应；同时 SC 也参与**扫视抑制（saccadic suppression）**——在眼球快速跳动扫过模糊图像时压低视觉敏感度，避免“看世界像手持相机乱甩一样晃”。
- **丘脑枕（Pulvinar）**参与视觉显著性、注意选择和皮层区域之间的信息路由。

**工程映射**
- **上丘反射 = 毫秒级 CPU 异常/新异变化中断器（`orienting_reflex`）**：快环在 CPU 上检测“新出现的紧凑矩形外感受块”或超阈外感受变化率，立即设置中断事件取消正在跑的大模型请求（并主动 `cancel_inflight()` 关闭 HTTP 流），不让过期推理继续占用主代理。
- **注意门控 = token 预算分配**：注意力按候选目标相关性、外感受变化强度、追踪不确定度分配高分辨率 ROI，而不是每帧全屏均匀编码。StreamMind（ICCV 2025）与 Dispider 在视频模型内部也验证了“把感知与 LLM 调用解耦、用门控决定是否唤醒大模型”的高效性（见 §3.2）。

### 1.3 伴随放电（Corollary Discharge）与视觉稳定：本项目最重要的生物学灵感

**机制事实（E1，有多篇高被引实验与综述支撑）**
- **Reafference vs Exafference（再传入 vs 外传入）**：von Holst & Mittelstaedt（1950）提出，感觉系统收到的信号变化有两类来源——由自身运动引起的视网膜图像变化（reafference，例如眼球转动或头部移动使画面在视网膜上整体移动），和外界物体自身运动引起的变化（exafference，例如一个球飞过来）。
- **Efference Copy / Corollary Discharge（传出副本 / 伴随放电）**：运动中枢在向肌肉（眼外肌、手肌）发出运动指令的同时，向感觉与空间表征区域发送一份该指令的副本。伴随放电可以用来：
  1. **预测即将发生的自我运动感觉后果**（前向模型）；
  2. **空间重映射（remapping）**：在扫视发生**之前**，顶叶 LIP、额叶眼场 FEF、上丘与 V2/V3/V4 等区域神经元把感受野/注意表征预先迁移到“眼动完成后目标将到达的新位置”，从而把离散跳跃的视网膜快照缝合成连续稳定的视觉世界（Crapse & Sommer 2008；Hall & Colby 2011；Cavanaugh et al. 2016）。
  3. **部分抑制自我运动引起的模糊感觉输入**（扫视抑制），但不等于完全关闭视觉（扫视前后短暂窗口的视觉处理仍进行，新异突发事件仍可察觉）。Wurtz（2008）特别强调：简单“像素相消假说（cancellation hypothesis）”在扫视系统中证据不足，空间稳定更依赖**位置预测与重映射**。

**为什么这正中当前 Computer Use 的要害？**
当前基于像素差的事件触发框架（AOI 的像素门、NightWatch 的 `pixel_rules`）只看 `|I_t - I_{t-1}|`：
- 当智能体自己滚动页面时，整个列表都在剧烈变化 -> 像素门不断触发 -> 认为“世界又变了” -> 打断自己正在进行的规划（我们在 EXP-D1 全量 N=160 实测 NightWatch `pixel_rules` 消融基线在静态快规划下平均触发 **36.14 次误中断/集、63.79 次模型调用/集**，成功率虽可达 100%，但浪费大量推理；在慢模型延迟下基线进一步崩溃）。
- NightWatch 的 pre-dispatch `pixel_rules` 用目标周围 160px 块是否有 ≥5% 像素变化来作废动作（`stale_px=0.05`）——**滚动本身就让固定屏幕位置上的像素变了 5% 以上**，所以它会在良性滚动/刷新中误判点击失效（NightWatch 论文也观察到纯像素检查在动态仪表盘上使成功率从 39.5% 掉到 30.6%~33.3%）。

**CorollaryCU 的计算实现（E2/E3 已实测）**
1. **动作发射前先投递伴随放电副本**（`CorollaryEngine.post_motor(MotorEvent)`）：当执行器发出 `scroll(direction, amount)` 时，在运动真正生效前/同时给视网膜引擎发送 `{kind:'scroll', issued_ms, ttl_ms, expected_dy, magnitude}`。这复刻了 CD “先于运动到达感觉区”的时间顺序。
2. **仅在内部运动先验存在时启动重映射匹配**：没有滚动/拖动的 motor event 时，外部物体哪怕快速移动也**绝不按平移解释掉**（`tests/test_corollary.py` 中“外部跳变无 motor 指令时不抵消”测试）。
3. **模板空间重映射 + 像素残差核验（非像素硬相消）**：在 motor 有效窗口内，对原始变化最大的非重叠 64×64 瓦片，用 `cv2.matchTemplate` 在 ±52px 搜索窗寻找旧模板的新位置；若找到高互相关匹配（`TM_CCOEFF_NORMED ≥ 0.72`）且按该位移对齐后的**真实像素残差**变化像素占比 ≤35%，则认定该瓦片是“旧内容移动到了新位置”（reafference）；对不上模板的新出现块（如弹窗按钮、新弹出的模态）保持为 exafference。
   - 实测局部标定（E2）：纯自我滚动时 `raw_change_frac` 均值 1.46%，扣除后 `exafference_frac` 均值 **0.23%（抑制约 6.3 倍）**，定向反射 **0 次**；同一滚动期间弹出外部模态时，`exafference_frac` 升至 **1.72%（比纯滚动基线高 7.5 倍）**，定向反射准确触发 **1 次**。
4. **候选追踪的空间重映射**：匹配位移的中值向量传给 `CandidateTracker.remap(dx, dy)`，在慢 OCR/检测还没来得及重新跑完前就把已知按钮框和 `cid` 按位移平移到新位置（类似 LIP/FEF 在眼动前预迁移空间表征），随后再用当前帧局部 OCR 复核。

### 1.4 背侧流“在哪里/怎么做”与腹侧流“是什么”

- **神经事实（E1）**：V1 之后视觉信息分流为腹侧通路（occipito-temporal，V4→IT，“what”物体与语义识别）与背侧通路（occipito-parietal，MT/MST→顶叶，“where/how”空间位置、运动与动作引导）。两路并行且交互频繁，现代神经科学强调它们是紧密耦合的网络而非绝对独立。
- **工程映射（已做解耦，但明确是计算分工而非生理复制）**：
  - **背侧空间通道（Where/How）**：本地候选追踪器（匈牙利匹配 + α-β 速度估计）、局部按钮 CV 检测、ROI OCR、实时位移向量、中央凹坐标裁剪——高频、低延迟、只看当前帧。
  - **腹侧语义与计划通道（What/Why）**：VLM 规划器理解任务、指令、历史叙事、场景语义并输出**语义目标描述（`target_query` 或 `cid`）**。
  - **交汇处（Decoupled Grounding 接口）**：规划器输出“要点击 Export CSV 这个语义目标”，定位器**只在当前最新一帧**上找它的位置。历史截图绝不进入定位器的请求体（`DecoupledGrounder.ground_current` 方法签名上就没有 `history_images` 参数，并有单元测试/代码审查保护）。

### 1.5 小脑前向模型、基底节组块与情景记忆

| 脑系统 | 机制（E1） | 在 CorollaryCU 中的计算对应 | 诚实边界 |
|---|---|---|---|
| 小脑（Cerebellum）+ 脑皮层小脑环路 | 接收传出副本（efference copy），预测动作将产生的感觉反馈，用预测与实际的误差修正运动与时机（forward model & sensory prediction error） | 动作前发送 `MotorEvent`；追踪器用 α-β 速度对发射瞬间位置做短时外推；`PreCommitGuard` 检验位移后的残差一致性，预测偏差过大则否决/重规划 | 我们做的是局部线性外推与残差阈值，不是高维连续控制的小脑回路 |
| 基底节（Basal Ganglia） | 动作选择/去抑制门控，皮质-纹状体回路把反复执行的动作序列组块化（action chunking）为习惯单元（Graybiel 1998）；同时存在抑制不当动作选择的间接通路 | `SkillLibrary`：只有 L4/L5 验证成功的完整轨迹才能在满足晋升阈值后成为 `active` 技能；技能重放每一步仍有前置守卫与后置条件，连续失败自动吊销（revoke/quarantine） | 不是强化学习多巴胺算法训练权重，是基于显式验证门的符号化程序记忆 |
| 海马 / 工作记忆 | 情景序列记忆与短时工作记忆分工，旧情景以压缩符号形式参与规划 | `EpisodicBuffer` 保存文本叙事与已验证动作结果；`transient_timeline` 把一闪而过的 toast 内容用局部 OCR 转成持久文字供规划器读 | 文字化必然丢失部分细粒度视觉细节；这正是为什么定位时刻仍回当前原图像素复核 |

---

## 2. Computer Use 延迟的解剖学：为什么“换视频流”经常被高估

### 2.1 七段串行/半并行关键路径账本

一个标准截图 Computer Use 代理的一步墙钟时间可拆为：

```
T_step = T_sleep_before_obs (常见 2.0s 固定 sleep)
       + T_capture_and_encode (截图/抓屏/PNG 编码/传输)
       + T_HTTP_upload (上行 base64/图片载荷)
       + T_ViT_and_Prefill (视觉编码 + 视觉 token 与文本 prefill；含历史上下文)
       + T_decode (自回归生成：思考链 + action JSON/工具调用 token)
       + T_parse_dispatch (解析、API/VM RPC 传输、鼠标键盘事件注入)
       + T_post_sleep (动作后固定 sleep，例如 OSWorld 官方脚本 0–10s 不等)
```

**一手文献证据（E1-文献）**
- **Anthropic 官方文档**直言 Computer Use 的局限之一就是 latency：“Computer use latency for human-AI interactions might be too slow compared with regular human-directed computer actions.” 并给出官方数字：新版 `computer_toolset_20260801` 工具集定义本身增加约 **4,500 输入 token**（关闭 zoom 可减约 410），每张截图约 **1,000–1,800 输入 token**（E1）。
- **cua-speedrun（arXiv:2609.40284，2026-09-30）** 实测 OSWorld / Gym-Anything harness 的延迟分解（Table 2, E1-文献）：基线大量时间消耗在固定 `sleep`——两种参考实现动作后都固定睡 **2 秒**，Gym-Anything 另加 100ms/步；OSWorld 去睡眠后剩余环境时间只有 524–769ms/步。论文还发现部分 harness 把 `wait` 动作按固定倍数放大睡眠。
- **NightWatch（arXiv:2611.28947）** 审计 OSWorld 官方脚本发现动作后固定 sleep 从 **0 到 10 秒**不等（同一 benchmark 内 20 倍差距）；引用观察间隔在 OSWorld 平均 6.51s、Android 4.18–15.43s（E1-文献，引用其引文值）。因此不少“慢”其实是**人为配置的固定睡眠与截图步节奏**造成的，而不是模型“看”得慢。
- **AAPT（arXiv:2607.28399）** 测量本地部署模型的反应式闭环 `R0` p50 约 **567–730ms**（MoE Holo-3.1 在 L40S/RTX6000 Ada 上 observer 调用约 0.2s，dense 32B 模型 UI-TARS/EvoCUA 约 1.5–2.5s/次）。这直接说明“延迟数字”高度依赖**模型架构（MoE 激活参数 vs Dense）、硬件、分辨率、解码 token 数**，不能笼统说 VLM 都要几秒（E1-文献）。

### 2.2 四种经常被混为一谈的“开销”——必须分开度量

这是大多数“视频流 Computer Use”讨论犯的第一个概念错误：

1. **传输字节（Bytes over wire）**：受编码格式（PNG vs JPEG vs WebP vs H.264/AV1 视频帧间压缩）与质量影响极大。
   - 本机实测（E2）：1280×720 页面 `page.screenshot` 平均 PNG 约 **35.0ms / 48.5KB**，JPEG(q80) 约 **28.1ms / 38.1KB**；`mss` 在 Xvfb 1280×800 原始内存抓取平均 **0.63ms/帧**（未编码）。CDP 推流在持续重绘页面 4 秒内推送约 **119+121 帧、约 10MB JPEG**（约 2.5MB/s）。
   - 编码成 H.264 MP4 后帧间残差/运动补偿大幅减少字节（我们 B 实验的 2 秒 640×360 片段 MP4 仅数 KB～几十 KB）。**但这只省了网络传输字节，不代表模型内部 token 也少！**
2. **ViT 视觉 token 数（视觉 encoder 输出 token 数）**：在固定送入模型的像素宽高 `(W,H)` 下，**JPEG 压缩成 50KB 还是 200KB 对 ViT patch token 数几乎没有影响**（token 数由 patch 尺寸、空间 merge 决定：Qwen3-VL `patch_size=16, merge=2` -> 每个视觉 token 对应约 32×32 像素块）。而独立发送 N 张图片还会附带每张图的边框/分隔符 token。
   - **本机决定性实测（E2）**：同一段 2 秒移动红方块视频（12fps 共 24 帧），在本地 llama.cpp `b13732` 的 Qwen3-VL-2B 上：
     - 原生 `input_video`（服务端 `--video-fps 4` 内部采样）：**`prompt_tokens = 332`**（第一次测得 332～354），首次 prompt prefill 约 **6.8–7.5s**，第二次相同视频请求 `prompt_ms` **39ms**（KV 前缀缓存全部命中）。
     - 抽成 **8 张独立 `image_url` JPEG** 发送：**`prompt_tokens = 1232`**，prompt prefill（服务端报告 `prompt_ms`）**27.32s**，当次总墙钟 **28.71s**（因该测试提示未带严格输出格式，额外生成了较长解释文字，故计时比较以 `prompt_tokens` 与 `prompt_ms` 为准）。
     - **原生视频 token 数比 8 张图片列表少约 3.71 倍，prefill 快约 3.6 倍**（视频处理有跨帧时序合并，而多图逐张编码）。
   - 这直接回答了用户最初的问题：“视频流能不能又快又省地喂给模型？” **在支持原生视频编码的模型/服务端上，确实能省视觉 token！** 但有两个前提和一个大坑（见下）。
3. **KV Cache 占用与 Prefix Cache 命中率（缓存复用）**：
   - KV 显存随上下文 token 数增长：STaR-KV 论文报告 UI-TARS-1.5-7B 仅 5 张截图就消耗 **76GB KV 显存**（特定实现配置下的报告数字，E1-文献），说明长轨迹携带多张历史截图在自托管服务上是显存灾难。STaR-KV 在其 20% KV 预算下把峰值显存降低近 40%。
   - **本机 Prefix Cache 实测（E2）**：同一静态 UI 截图同一请求第二次发送，`prompt_ms` 从 **6514ms 降到 37ms**，总耗时从 **6982ms 降到 503ms**，`cached_tokens = 339 / 340`。当图片放在 Qwen prompt 最前面时，换不同文字指令的后续请求仍命中 245 个图像 token 缓存，`prompt_ms` 仅 **151–369ms**。
   - 结论：**重复发送未变化的静态截图，如果提示前缀保持不变，在支持前缀缓存的引擎上几乎不花 prefill；反之如果每轮在图片前面插入新的时间戳/历史/动作轨迹文本，或者不断改变裁切布局与分辨率，缓存前缀在第一张不同的图就断掉，每轮全量重算。** Anthropic 官方文档也专门警告：每轮删一张旧截图会使 prompt cache 每轮失效，应当成批剪（推荐保留最近 3 张、每 25 轮剪一次）并处理好 thinking 块绑定。
4. **自回归输出 token（Decode）**：每生成一个 token 都要跑一步 LLM 解码。
   - AAPT 报告观察者路由调用输出 **59 token**（耗时约 325ms），而反应式基线输出 **106 token**；**token 上限设为 32 会把 JSON 从中间截断（失败率 27/84 截断相关），64 是实测最优拐点，128 反而增加延迟并引入漂移**。本机 Qwen3-VL-2B 在 2 个 CPU 核上解码约 **30–35 tok/s**（实测 16 token 解码约 450ms、31 token 约 450ms 解码段），因此**让规划器长篇 Chain-of-Thought 在关键路径上慢写几秒，是纯粹的自伤**。快速路径输出必须短、扁平、强 schema（如候选 `cid` 或 `<points x1 y1>` 十几个 token）。

### 2.3 原生视频流给 Computer Use 的三个结构性陷阱（全部有 E1/E2 支撑）

1. **时间采样滞后（视频流里的“现在”不是此刻）**：
   - 我们实测 Qwen3-VL-2B 原生 `input_video` 在 `--video-fps 4` 下：2 秒视频中红色方块持续向右移动，最后一帧（第 23 帧）方块中心约在归一化 `x≈867, y≈494`，而模型对“最后/末尾的红方块”输出 `<points x1="755" y1="544">`（对应 x≈362px，落在采样间隔约 0.1–0.25s 前的位置附近）。原因：视频编码器按固定 `--video-fps` 抽帧组并生成时间戳（模型甚至会输出 `<0.3 seconds>` 这样的时间标签 token），最后一批视频 token 代表的是**上次采样时刻**，不是当下毫秒。
2. **Clicking the Past（历史画面把点击拉向过去）**：
   - **arXiv:2612.33907（Ding, Zhou, Liang，2026-12-21）**（E1-文献，原文摘要与作者页面核验）直接研究了“把历史截图前置于当前帧”（向桌面视频流迁移时的典型做法）对 CUA 的影响：发现模型会被旧位置吸引——即使屏幕已经静态，只要前置历史里目标曾在旧位置，点击就向旧位置偏移（在其测试设置中该效应在最高到 397B 参数规模模型上仍持续存在）。作者给出的原则原话是：  
     **“use screen history to decide what to click, and the current screen alone to decide where to click.”**
   - 他们的解法 Decoupled Grounding 分成两次调用：一次结合历史决定意图，一次只看当前帧定位。我们的 `DecoupledGrounder` 正是这一原则的代码强制实现（并且额外要求规划器不输出历史坐标，输出语义目标词）。
3. **高帧率视觉 token 稀释与上下文膨胀**：
   - AOI 论文自己就发现模型间差异巨大：Gemini 3 Flash 在加关键帧时出现“关键帧 token 稀释（keyframe-token dilution）”导致性能不升反降，组件配比必须按模型选（AOI README 与源码 `cu_model.py` / `browser_eval.py` 审计，E2-代码审计）。NightWatch 在统一 screenshot-only 条件下复现 AOI（不带 DOM 列表）时，OSWorld 大模型成功率从 Vanilla 66.3% 降到 AOI 63.0%，DynaCU-Bench 从 39.5% 降到 37.4%，且 AOI 每张请求输入 token 从约 4.5k 涨到约 7k、API 成本上升 **52%**（E1-文献，NightWatch Table 2）。同时 NightWatch 用相同模型跑其主动感知后 OSWorld 非推理时间降低 33%，但 **DynaCU-Bench 只从 39.5% 升到 44.2%（小模型 34.7% 与 Vanilla 34.7% 持平）**。
   - 结论：**“看见更多中间帧”与“做出正确且即时的动作”是两个问题。** 中间帧对回答“刚才闪过什么码/播了什么视频”极有价值（AOI 在允许中间帧的长时叙事任务上提分巨大），但对点击 5 秒内消失或 1 秒内就移动的按钮，光“看见”不够——必须改变**决策生成位置（本地守卫反射/预编译分支）**。

---

## 3. 一切候选技术路线全景：原理、证据、局限与本项目取舍

### 3.1 底层捕获与原生脏矩形：让眼睛长在合成器上

| 平台/接口 | 原生机制与可拿到的元数据（E1 官方文档/代码） | 优势 | 陷阱与局限 | 本项目集成方式 |
|---|---|---|---|---|
| **Windows DXGI Desktop Duplication** | `AcquireNextFrame` 返回 B8G8R8A8 表面 + `GetFrameDirtyRects`（非重叠脏矩形）+ `GetFrameMoveRects`（移动矩形，须先于 dirty 处理）；光标形状/位置可分离；纯光标移动帧 `LastPresentTime==0 & AccumulatedFrames==0` | GPU 直出、支持脏区局部拷贝（1080p 全屏 BGRA 约 8MB，闪烁光标只拷几 KB）；硬件编码零拷贝路径成熟 | 模式切换/全屏切换/桌面切换会报 `DXGI_ERROR_ACCESS_LOST`，必须释放并重建 duplication；驱动偶尔漏报脏矩形需定期全量兜底（有开源工程报告每 120 帧全量兜底一次） | 统一 `Frame.dirty_rects` 字段与元数据接口；跨平台 Python 默认 `mss`，文档给出 DXGI 侧车接入规范 |
| **macOS ScreenCaptureKit** | `SCStream` GPU 流，`SCStreamFrameInfo` 暴露 `dirtyRects`（官方文档页确认 key 存在），有帧状态（complete/idle/blank 等）配置 | 合成器原生脏区与帧状态、Retina 坐标空间明确 | Retina 2x 像素 vs 点坐标（点击必须转换）；屏幕录制权限弹窗与签名要求 | 坐标空间 `CoordinateSpace` 显式处理 DPR（并修复了 DPR 乘除方向的自测 bug） |
| **Linux Wayland PipeWire + XDG Portal** | ScreenCast v6：`pipewire-serial`（单调不复用）优于会被复用的 node ID；cursor mode 支持 `Hidden(1)/Embedded(2)/Metadata(4)`；元数据含 `position/size`（合成器逻辑坐标，未必等于像素尺寸） | 元数据光标可避免鼠标移动触发整张画面重编码；`SPA_META_VideoDamage` 可携带损伤区；DMA-BUF 零拷贝（OBS/Sunshine 等实现） | 纯光标更新 buffer 可能带 `SPA_CHUNK_FLAG_CORRUPTED`（OBS 曾因此把旧帧错误回读闪屏）；像素尺寸与逻辑尺寸不一致；门户弹窗授权与 restore_token 持久化 | 文档明确列出这些真实代码坑；Portal 元数据字段映射进 `Frame.metadata` |
| **浏览器 CDP `Page.startScreencast`** | Chromium 推送 `Page.screencastFrame`，需 `Page.screencastFrameAck` 回执维持流控；带 `metadata`（`deviceWidth/offsetTop/timestamp/pageScaleFactor`） | 纯静态页面 1.5s 实测只推 **1 帧**，DOM 改一次再推 **1 帧**；零轮询空白截图开销 | **Playwright 同步 API 下 `time.sleep` 不泵事件循环**——实测在同步回调写法里“动画期间收到 0 帧”，改成 `asyncio` 后同样 2s 收到 119 帧；持续动画页面会按 60fps 推 10MB/4s，仍需上层过滤 | 已实现异步 `CdpScreencastSource`（最新帧邮箱 + 解码前丢旧帧 + 非阻塞 ack），并与轮询做 EXP-A 对照 |
| **X11 `mss` / XShm / XDamage** | X11 内存抓取；XDamage 扩展通知损伤区域 | 在 Xvfb 上 `mss` 抓取实测均值 **0.63ms/帧**（1280×800），本地极快 |  Wayland 下 X11 抓屏不可用；全屏轮询不做门控仍是每帧全量拷贝 | `MssCaptureSource`（跨平台兜底）+ 上层视网膜门控 |

**硬件视频编码流的“免费运动矢量”路线（重点评估）**
- 思路：既然很多场景要走 WebRTC / 远程桌面 H.264 流，编码器已经计算了 16×16 宏块的运动矢量（MV）、块划分类型（P_SKIP / Inter / Intra）、QP 与码率分布。用这些编码侧副产品直接当“运动显著性热图”，连解码都省掉或只做低频 I 帧解码，再做编码端 ROI QP 分配（背景粗压缩、中央凹区域高 QP 画质编码）。
- **优点**：MV 与 QP 是编码器已算过的量，读取元数据几乎零推理成本；与 WebRTC 传输天然统一；弱网下 SVC（可伸缩视频编码）可分层丢弃空间/时间增强层。
- **诚实的物理局限（E0→分析）**：编码器的 MV 是**码率失真优化目标**而非语义目标——为了省码率，背景静止区域常被迫沿用预测 MV；轻微平移可能被编码器当成 0 位移残差；渐变阴影、压缩块效应、 GOP 边界关键帧刷新都会污染 MV 显著性；而且主流 VLM HTTP API 收的是解码后的图片/MP4，不吃裸 MV。因此 **MV 适合做强先验/路由辅助，不能作为唯一真值**。本项目把 `dirty_rects` / `metadata` 预留进数据结构，主算法保持纯像素与模板重映射的可解释性（E2 已验证）。

### 3.2 原生视频模型与流式多模态架构（把模型本身变成“看视频的人”）

| 路线 / 代表工作 | 核心机制（E1） | 报告的效果证据（E1-文献） | 对 Computer Use 的局限与我们的判断 |
|---|---|---|---|
| **Qwen3-VL 原生视频编码**（Interleaved-MRoPE + DeepStack + Text–Timestamp Alignment） | 3D 时空 patch、时间戳文本对齐、原生 256K（可扩展至 1M）上下文；模型内部对视频帧做时序合并与像素预算控制（`size['longest_edge']` 对视频指所有帧总像素预算） | 官方 README 支持 2B～235B-A22B，支持视觉 Agent 与 `video_url` 输入（E2 官方仓库/README/ cookbook 核验） | 原生视频省 token 是真的（本机 332 vs 1232 token，E2），但时间戳采样带来末帧滞后（E2），且 Qwen issue #1816 有用户报告视频定位效果不如逐帧图片定位（社区报告，证据等级低，仅作线索）；因此必须配当前静帧/实时轨迹定位 |
| **Qwen3.5 / Qwen3.6 / Qwen3.8 统一视觉模型线** | 官方 `QwenLM/Qwen3.8` 仓库与模型卡讨论确认 3.5/3.6/3.8 为带视觉编码器的统一多模态模型（非纯文本），支持 `video_url`（E2 GitHub API/搜索一手仓库确认） | Qwen3.8 README 存在且模型卡如 `Qwen/Qwen3.6-35B-A3B` 有 Video Input 用法；坐标系沿用 Qwen3-VL 的 0–1000 归一化（官方 issue 回答） | 轻量 MoE（如 35B-A3B）解码很快（AAPT 实测 ~180–201 tok/s），适合自托管低延迟推理；但本地 2B/4B 小模型能力上限明显 |
| **MiniCPM-o 4.5（Omni-Flow，arXiv:2604.27393，2026-04）** | 统一音视频输入与输出在同一时间轴对齐的全双工流式架构（Omni-Flow），共享时间线驱动同时感知与发声 | 模型卡与论文核验（E1）；OmniInteract 基准（arXiv:2605.26485）纳入其对比实时交互 | 目标是全模态语音交互，非专门针对 GUI 像素坐标优化；其“输入与输出共享时钟时间线”的思想对我们设计多时钟运行时很有启发 |
| **StreamingVLM（MIT/NVIDIA 思路：attention sinks + 有限视觉窗口 KV）** | 保留注意力锚点（attention sinks）+ 固定长度近期视觉 KV 滑窗（综述与后续论文引用其 16s 窗口、H100 上 8fps 无限流） | 后续论文引用确认其定位（E1 二手引用，未独立下载其权重复现） | 解决“无限流 KV 爆炸”，但仍把主要算力花在持续编码流上；Computer Use 不需要后台表格动画每一帧都进 LLM |
| **StreamMind（ICCV 2025，arXiv:2503.06220）** | EPFE（基于选择性状态空间模型 SSM 的事件保持特征提取器，56M 参数）把每帧压成**单个感知 token** 存感知记忆；浅层迁移的 Cognition Gate 只输出 `response/silence` 二值决定何时调用完整 LLM | 论文报告在 A100 上最高 **100fps** 流处理；发现 silence:response 极不平衡（30fps 下示例比例达 360:1 / 71:1），训练需约 10 倍最优权重平衡（E1） | **思想与我们的多时钟架构高度同源（感知全速、认知事件门控）**。代价：需要专门训练 gate 与编码器（需 8×A100 训练设置），且其仓库 README 虽标 Apache 代码但服务声明非商业研究预览（以模型基础许可为准）；我们采用免训练在线统计（习惯化、模板重映射）路线，CPU 可跑 |
| **StreamBridge（Apple/Fudan，NeurIPS 2025，arXiv:2505.05467）** | 不改主模型，外挂轻量激活模型（activation model）判断何时响应；Round-decayed 轮次衰减压缩历史视觉 embedding（`MaxLen` 默认 16k token） | 将离线视频 LLM 转为主动流式助手，在 OVO-Bench/Streaming-Bench 上自报优于部分闭源基线；作者自己指出局限：主要在 ~1 FPS 低采样率验证，密集高帧率留作未来工作（E1，原文 Limitations） | 证明“激活函数不应和主任务生成硬绑在同一模型里”（外挂决策门避免能力冲突）；但它的流主要面向被动视频问答，不涉及动作空间绑定与发射前坐标刷新 |
| **StreamAgent（arXiv:2508.01875 / EMNLP 2026 Findings）** | 前瞻性规划感知：预测未来任务相关证据的时间区间与空间位置，主动调用 ROI 裁剪/跟踪工具获取证据；流式 KV cache 分层（长期 offload CPU，按注意力选择性召回到短期 GPU） | 论文报告 OVO/Streaming 基准提升，KV 记忆比 ReKV 推理快超 30%（E1 自报） | 主动视觉搜索（“去哪里看”）思想与我们的 saccadic attention boxes 一致；但它做的是视频问答（累积足够证据后回答），不做 GUI 动作提交时效与安全 |
| **Dispider（CVPR 2025 思路）与 LION-FS / VideoLLM-online** | Dispider 把连续感知、实时决策（轻量异步二值触发）、反应解耦；VideoLLM-online 交替感知-生成 | StreamAgent 原文指出 Dispider 的异步二值触发缺乏任务驱动规划，容易在证据不足时过早预测（例如把尚未出现的“画”提前猜成“墙”）（E1-文献转述） | 纯二值触发器容易误触发或过早触发。这支持我们采用**可解释的确定性守卫阈值 + 可审计规则决策**，而不是黑盒概率门控盲信 |
| **Foresight（arXiv:2610.03123）/ SyncPro / Don’t Pause** | 流式推理与响应同步化，不让生成期间暂停视觉编码（“watch and think simultaneously”），或规划未来感知 | 论文报告自适应采样优于 1fps 固定采样基线（E1） | “思考时继续看屏幕”已是共识——我们的 `StreamHub` + 独立 `_retina_loop` 协程正在工程上实现这点，同时把推理期间新到的画面用于**取消/作废过期计划**而非把旧结论硬执行 |

### 3.3 视觉 Token 剪枝、中央凹与空间位置保持

GUI 截图与自然图像的本质差别：**大面积背景是均匀空白，但极小的按钮文字、图标边缘与相对坐标恰恰决定任务成败**。通用 token 剪枝（按注意力分数或特征相似度丢弃 token）在 GUI 上容易把“低注意力但关键”的坐标文字剪掉，或者破坏位置连续性。

| 方法 | 核心思想 | 报告的效果与真实代价（E1 原文核验） | 对本项目的启示与边界 |
|---|---|---|---|
| **ShowUI（CVPR 2025）** | UI 引导的视觉 token 选择 + UI 图结构建模，压缩约 33% 视觉 token 并输出动作 | 作为基线在 AQuaUI 中对比；部分设置精度明显下降（AQuaUI 表中 ShowUI-2B 在 SS-Pro 从 76.65 掉到 18.29? 注意 AQuaUI Table 中数值列交错，具体单项需以原表列头为准，故此处只采用其摘要级聚合结论，不引用易误读单元格） | UI 布局结构比纯视觉显著性更适合做压缩依据；具体数字引用须核对列头，避免抄错对齐错误的表格 |
| **FocusUI（arXiv:2601.03928，CVPR 2026）** | 指令条件 patch 分数 + UI 图分数指导选择；提出 **PosPad**：把每段被丢弃的连续 token 压缩成一个特殊标记放在最后一个索引处，保持位置连续性；配合 GUI-Actor 的 patch 级 action head 实现免坐标接地 | 论文报告：保留 30% 视觉 token 时 ScreenSpot-Pro 仅下降 **3.2%**，仍优于全 token 的部分基线；最高 **1.44×** 推理加速、峰值显存 **-17%**；保留 30% 时通用 FastV 在 SS-Pro 崩到 **14.1%**，说明通用剪枝破坏 GUI 位置信息；模型 zoo 含 Qwen3-VL-2B FocusUI 版 | **位置连续性比保留哪些像素更敏感**。我们黑盒/API 侧用显式 `AffineMap` 与 ROI 来源框保证模型坐标映射无损；若自托管 Qwen3-VL-2B 可后续接入 FocusUI-2B 权重做对比 |
| **AQuaUI（arXiv:2605.19260）** | 自适应四叉树按面积加权方差/梯度划分叶节点，每个叶只保留中心合并 token；**条件四叉树**根据相邻帧 `static / shifted / replaced` 三种模式复用前次划分以保时间一致 | 在 GUI-Owl-1.5-32B 上自报最高 13.22% 加速、29.52% 更少视觉 token、保留 99.06% 性能；**但在 vLLM 上 Qwen3-VL-2B / 8B 小模型的平均延迟反而增加了 0.09s**（四叉树与索引开销在小模型上吃掉收益）；Qwen2-VL 保守路径在 ViT 之后剪枝，无法减少 ViT 编码计算 | **非常重要的反直觉证据：省 30% token 不等于推理更快！** 小模型 prefill 不是瓶颈或宿主预处理开销更高时，token 剪枝净收益为负。外生输入裁剪在客户端完成，黑盒 API 也省网络与 prefill，但要控制客户端裁剪本身的 CPU 成本 |
| **GUIPruner（arXiv:2602.23235）/ 历史截图剪枝实证（arXiv:2603.26041 v4）** | 时空维度剪枝；系统研究历史截图在不同层/不同模态处的剪枝位置与语义保留 | 论文关注轨迹中多帧冗余（GUI 历史上下文 KV 随步数线性膨胀）；历史 token 剪枝研究指出重复性比单纯重要性更影响效率（引用 Stop looking for important tokens） | 长轨迹不应无限携带全分辨率历史图。我们把历史压缩为文本叙事，只留极少量当前帧像素 |
| **GUI-KV（2510.00536）与 STaR-KV（2606.01790）** | KV cache 层面按时空重要性压缩而非输入 token 层剪枝。STaR-KV 校准三轴：GQA 子空间空间互信息先验、时间稳定性折扣（EMA 追踪子空间注意稳定性）、分数分布熵驱动温度锐化 | STaR-KV 报告在 20% KV 预算下峰值显存削减近 **40%**，40% 预算下 UI-TARS 上平均精度接近甚至略超 full cache（其解释为滤掉干扰噪声），压缩 FLOPs 相对 SnapKV 仅 -0.07%（E1 自报） | 适用于**自托管 vLLM/Transformers** 模型内部，**闭源黑盒 API 用不了**（你无法改服务端注意力缓存）。我们的运行时同时面向黑盒与自托管，因此采用黑盒可用的外层压缩，同时提供自托管部署建议 |
| **FoveaFocus（arXiv:2612.05094，2026-12-03）/ GUI-Lens / RegionFocus / AutoFocus / AdaGround** | 测试时由粗到细的中央凹视觉搜索：全屏宏观候选（width search）→ 候选簇 focus+context 仿射变形（foveated warping）→ 一致性门控自适应放大核验（width-and-depth scaling），不访问模型内部注意力，纯黑盒输入输出即可用 | FoveaFocus 报告在 ScreenSpot-Pro（1,581 任务）与 OSWorld-G（510 clickable）上改善多骨干 grounding（E1 自报）；AAPT 与 FoveaFocus 都强调纯黑盒可用性 | 中央凹式放大本身已不新（截至 2026-12 已有系列工作），本项目**不把“中央凹裁剪”宣称原创**，而是把它作为外围视网膜层工具，主创新放在与 motor corollary、双时钟中断、解耦定位和历史隔离的系统级闭环 |

### 3.4 结构化混合感知（DOM / Accessibility / OCR / CV / Set-of-Mark）

- **三条感知通道的物理边界**：
  - **纯像素（截图/推流）**：通用性 100%（Canvas 游戏、自绘 UI、远程桌面 VNC、视频、Flash 类应用都能看），坐标天然以像素为单位；缺点是 OCR 小字与图标语义识别成本高（本机实测 RapidOCR 全屏 ~275–325ms，常驻 `tesserocr` 全屏 ~38ms、单行反色 ROI ~7.6ms；DOM 不可用时本地 OCR 必须做 ROI 化与缓存）。
  - **DOM / AX 无障碍树**：语义直接（role/name/value/bbox），点击可吸附到元素框中心（误点小概率大幅下降），几乎不花视觉 token；缺点是 Canvas/WebGL/自绘控件/部分桌面窗口拿不到节点，长 DOM 序列化极耗 token（官方 Anthropic 的浏览器工具集专门改为内部读取 accessibility tree、把表单/tab 变成结构化操作就是为了避开截图）。
  - **官方混合趋势**：Anthropic 在 `computer_toolset_20260801` 之外单独提供 `browser_toolset_20260801`（直接操作页面元素、表单、tab，并把截图点击作为补充）；OpenAI 在 Responses 里同时提供 `ComputerToolset` 与 `BrowserToolset`，并在 GPT-6 Astra 上推荐**代码执行（让模型写 PyAutoGUI / Playwright 脚本在沙箱跑，一次调用包含循环与条件）**。
- **基准伦理**：浏览器基准（AOI/DynaCU、WebArena）明确指出不能把隐藏 DOM 文本当捷径喂给纯截图代理。AOI 的 `browser_eval.py` 源码注释与 NightWatch `pixel_only_context` 都专门处理 `[PAGE ELEMENTS]` DOM 列表是否出现在 prompt 中（我们发现 AOI 代码注释与文件头说明不完全一致：代码里 `standard` 实际附加了 PAGE ELEMENTS，真正无 DOM 的是 `standard_traj_only`）。因此本项目在运行适配层直接**禁用 `get_interactive_elements` 并抛错计数**，同时把 DOM 边带做成默认 `False` 的显式配置项，保证实验信道纯洁可审计（E2）。

### 3.5 快速决策接口、候选 ID 与模型级原生 Computer Use 工具

#### （A）厂商原生 Computer Use 工具协议（截至 2026-12-27 官方文档核验）

1. **Anthropic `computer_toolset_20260801`（GA，E1 官方文档直读）**
   - 声明方式：`tools: [{"type": "computer_toolset_20260801"}]`，无需 beta header；不再支持旧版 `display_width_px / display_height_px / name / enable_zoom` 参数（传了会报 invalid_request_error）；用 `configs` 开关每个成员（如 `zoom`）。
   - **17 个成员动作**：`screenshot`, `zoom`, `left_click`, `right_click`, `middle_click`, `double_click`, `triple_click`, `left_click_drag`, `mouse_move`, `left_mouse_down`, `left_mouse_up`, `cursor_position`, `scroll`, `type`, `key`（支持 `repeat` 1–100）, `hold_key`（最长 300s）, `wait`（最长 300s）。
   - **批量动作协议陷阱（多数自研 harness 会写错的地方）**：一次响应可有多个 `tool_use` block，必须**按顺序串行执行，首个失败后停止执行后续 block**；每一个 `tool_use` 都必须在**同一个下一条 user 消息**里收到对应 `tool_result`（漏一个都会报 `invalid_request_error`）；未执行的后续动作返回 `is_error: true` 和固定文本 `"Not executed: an earlier computer action in this turn failed."`；每个 computer 成员结果的 `toolset_name` 必须回传为 `"computer"`。我们的单元测试专门模拟 3 个工具中第 2 个失败，断言第 3 个未执行、3 个结果全齐、固定 halt 字符串与 `toolset_name` 一字不差。
   - **`zoom` 坐标不变量**：模型在任何 `zoom` 后仍然以**完整截图坐标空间**输出坐标（不是 crop 内部相对坐标），因为 API 不做自动缩放、客户端必须缩放截图并映射回去。我们的 `AnthropicComputerCodec` 用独立 `last_full_map` 保证 `zoom` 绝不污染全屏坐标映射，并有测试覆盖。
   - **提示顺序与缓存**：官方建议把 instruction 文本放在 screenshot **前面**能提高点击准确率；prompt cache 断点放在系统/工具后 + 最近若干轮（总断点 ≤4）；保留最近 3 张截图、每 25 轮成批剪一次；preserved thinking 模型下删截图会使其后的 thinking block 失效，可用 `thinking-binding-controls-2026-08-01` + `thinking.block_binding.prefix_mismatch_behavior: "drop_block"`（且 `type` 需为 `"adaptive"`），或者在禁用 thinking 时手动剥离受影响 thinking 块。我们的实现全部按这些原文细节写入，并用离线 `httpx.MockTransport` 全流程测过。
2. **OpenAI Responses `computer` 工具与代码执行（E1 官方文档直读）**
   - 当前文档直接示例模型为 **`gpt-6.2-sol`** 与 **`gpt-6-astra`**；旧 `computer-use-preview` 已由官方 `Migration from computer-use-preview` 页面取代（第三方退役跟踪站记录其于 2026-07-23 退役，此处以官方当前文档示例模型为准，不把旧模型作为默认）。官方 Python 示例使用 `openai==3.31.0` 的 `AsyncComputerToolset(driver)` SDK 包装器，或直接 REST `tools=[{"type":"computer"}]` 循环、`previous_response_id` 延续状态、`store=False`、`computer_call_output` 回传 `{"type":"computer_screenshot","image_url":...,"detail":"original"}`。
   - **动作前重新绑定（官方示例亲自示范）**：官方 `PickupDriver.allowed` 在 `before_action` 回调里检查动作，并在真正 click 时再次调用 `allowed` 注释 *"The page may have changed after approval, so bind the click again."* 这正是我们 `PreCommitGuard` 在发射前最后一刻重校验与重绑定同款的官方安全实践。
   - **安全确认**：模型可能返回 `pending_safety_checks`，我们的 `OpenAIComputerCodec` 默认**绝不自动确认**，没有人工回调批准就停止并返回 `pending_safety_checks_require_approval`（已写离线测试证明点击不会被执行）。
   - **代码执行 vs 像素工具**：OpenAI 官方说对 GPT-6 Astra 推荐代码执行（`exec_py` 函数工具运行持久 Python 会话里的 PyAutoGUI / Playwright），一次调用能写循环与条件，减少 VLM 往返。我们的安全立场：默认**不在宿主机执行模型生成的任意 Python 代码**（代码执行工具只有在用户显式传入隔离沙箱回调时才启用）。

#### （B）类型化快速决策端点（System One / Decisions API）

| 接口 | 官方协议事实（E1） | 延迟/价格声明与证据性质 | 本项目集成 |
|---|---|---|---|
| **OpenAI Decisions API**（`POST /v1/decisions`，官方指南 GA 于 2026-10-22） | 当前仅支持 `model="gpt-6-luna"`；三种题型：`predicate`（返回 0–1 概率）、`choice`（返回 `choice` + 每个选项 `probabilities` + `confidence`）、`score`（2–10 有序等级加权分）；一次请求 1–400 个**相互独立**的问题（依赖前一问结果的必须另发请求）；输入支持 `input_text` / `input_image` / `input_json` 与对话历史 | 官方称“about 10x faster than the Responses API”（**厂商声称**，未给出统一第三方分布，我们未付费复现）。定价：输入 $0.10 / 1M token，**不收输出 token 费用**，支持缓存折扣与 ZDR | 已实现完整请求构造器：静态策略文本（>1024 token）放共享 `input` 并打 `prompt_cache_breakpoint: {"mode":"explicit"}` + `prompt_cache_options.mode:"explicit"`（满足 ≥1024 缓存前缀条件）；动态屏幕证据放 `questions[].instructions`（官方说明问题内容不计入共享缓存前缀，所以问题每轮变不会击穿静态前缀缓存！）；选项强制带 `NONE` 弃权兜底 |
| **TypeSafe System One（Jev）与 `/v1/systemone` 兼容生态** | `state`（字符串/JSON/消息）+ `files`/`images`（base64 data URL，部分模型支持 `videos`）+ `questions` **字典**（题型 `choice` 用 `criteria` 对象映射选项描述、`score` 用等级数组、是非题类型名为 **`noul`**）；响应 `answers` 字典映射 `{choice, probabilities(dict), confidence}` | NightWatch 消融里闭源 Jev API watcher 约 **0.59s/次**（发射前检查），而自研 0.8B NightWatch 本地 L40S 约 **0.25s/次**（E1-文献） | 已实现 `SystemOneRouter`，同时兼容 llama.cpp b13732 原生内置的 `/v1/systemone` 端点（llama.cpp 支持 `vllm-d3`、OpenJev、granite-switch 等 GGUF 决策模型），意味着用户可以自托管本地小决策模型做 watcher |
| **AAPT 式 VLM Observer（标量 JSON 短解码）** | 用普通 VLM 但通过 JSON schema 约束只输出 `{branch_id, confidence}`；扁平标量字段（不要 `oneOf` 联合类型，AAPT 实测含 `oneOf` 的树结构合法率仅 88.1% 甚至更低，改成纯标量后 60/60 合法）；64 token 上限拐点 | MoE 模型在合适硬件上约 0.15–0.2s，dense 32B 1.5–2.5s（AAPT 模型门实测） | 已实现 `VLMObserverRouter`（最少 48、默认 64 token，紧凑 `{"b":"id","c":p}` schema，检查 `branch_id` 在合法白名单内且超时不执行） |

### 3.6 预编译策略、推测执行与代码即动作

这一分支直接回答“如何在毫秒级窗口内不靠现场慢慢生成文字也做对动作”。

1. **AAPT（Adaptive Anticipatory Policy Trees，arXiv:2607.28399）**——最近也最重要的一篇直接相关工作（我们通读了 HTML 全文）：
   - **核心发现**：瞬时 GUI 失败常不是模型理解错，而是“正确但迟到”（correct but late）。在 600–650ms contested 窗口里，反应式生成（R0）成功率约 0.50；预编译条件策略树（T2，事先让同一冻结模型生成带可观察守卫的扁平分支树，事件触发时只跑一个 64-token observer 路由分支并执行预授权动作）达到 **0.79**，精确 McNemar `p=1.8e-3`，且在另一独立通用模型上复现（合计 126 配对，`p=4.9e-13`）。开环盲目提前执行（R1）与走一步再重规划（P1）在该窗口均 **0 分**——证明“光提前动手”没用，关键是“事件时不在关键路径解码文字”。
   - **三条能力门（极其重要的工程警告）**：MoE Holo-3.1-35B-A3B 与 Qwen3.6-35B-A3B 三门全过（解码 <1s、扁平树合法、分支路由准确率 ≥0.85）所以大胜；而 dense 32B（EvoCUA-32B ~2.5s 解码、UI-Ins-32B ~1.5s）直接失败；UI-Venus-1.5 分支路由准确率仅 0.39 时与基线打平（oracle 完美路由探针能赢，证明瓶颈在路由而非规划树内容）。**不是所有模型接预编译树都有效，必须按模型实测解码速度与路由能力设门！**
   - **作者明确列出的未实现扩展（这是我们的切入点）**：① 预编译分支只能输出 branch_id，**不能绑定编译后/触发时才出现的坐标参数**（作者试 `click_target` 场景时发现模型自身坐标 grounding 也差 229px 中位误差，加上分支不输出坐标，未跑成配对）；② **异步树刷新**（在当前树控制快路径时后台编译下一棵树）只是草图未验证；③ **把反复验证的子树晋升为长期程序技能并带撤销门**未实现；④ 在外部 DynaCU-Bench 39 任务上总体打平（T2 6/39 vs Reactive 7/39，`p=1.0`），只在可预先枚举结果的 dashboard 子类赢（4/9 vs 0/9），在需要多步/晚揭示参数的任务输——**预编译只适用于动作可预先枚举或参数可实时绑定的情况**。
   - **我们的超越与补齐（已实现并在 EXP-D3 / 单测验证）**：
     - 分支节点保存 `ParamSource`（`candidate` cid / `text_anchor` 文本锚点），发射瞬间才从实时追踪器解析坐标，**不在编译期写死像素坐标**。
     - 路由返回后**双重校验**：先查“决策年龄（当前完成时间 − 输入观测帧捕获时间）是否超过分支 deadline 和树覆盖期”，再查“当前最新候选/守卫是否仍满足”，过期分支直接 `suppressed_late`（单测模拟慢路由器 150ms 超过 50ms deadline，断言不派发并返回 `suppressed_late`）。
     - 覆盖预算硬校验 `cover_ms >= L_p95 + margin`（AAPT 用 L_p95 + 500ms，我们参数化 `planner_p95*1.25 + margin` 并在图验证里检查）。
     - `schedule_async_refresh` 实现**后台异步编译下一棵更高版本树并在锁内原子替换**，无效树或旧版本丢弃（已单测）。
     - `SkillLibrary` 实现经过 L4/L5 验证后晋升与失败吊销（已单测）。
2. **推测执行（Speculative Execution）家族**：
   - **Speculative Actions（ICLR 2026）/ Speculate with Memory（arXiv:2607.12236）**：快模型预测慢模型下一步动作并提前执行，核心正确性准则是 **lossless（无损）**——**只对无副作用的只读操作做提前预执行**（LLM 调用、只读 API 查询、网页抓取），推测错了直接丢弃，主模型真实输出到达后只有匹配分支的结果才被提交，从而保证行为与无推测完全一致。记忆增强版从历史轨迹检索模式提高预测命中率。
   - **PASTE / AOSpec / Parallelizing tool execution with generation**：利用工具依赖 DAG 把无依赖的工具执行与生成重叠。
   - **Skim（arXiv:2605.16565）**：利用网站结构构造经过验证的 Web 快速路径（speculative execution for web agents）。
   - **Eidolon（arXiv:2612.21689，2026-12-14）**：报告 OS Agent serving 中动作执行本身也在关键路径（piggyback drafting + in-kernel desktop forking `MirrorDesk`），把桌面动作 speculative 地在克隆桌面中跑，命中后主桌面采纳；论文自报隐藏了最高 64.3% 的桌面执行时间、OSWorld 步加速最高 1.44×（E1 自报）。同类还有 VM 快速分叉 `TClone`、语义 checkpoint/restore `Crab`、workflow predictability `Pythia`。
   - **HybridSpec-CUA（arXiv:2612.00870，2026-12-01）**：把混合接口（GUI 像素 + 程序化接口）与**不可逆性感知的推测**结合，按动作可逆性决定是否允许 speculative 执行。
   - **本项目的安全边界选择**：在真实桌面/真实账号上，**盲目预执行点击属于有风险动作**（悬浮菜单、键盘焦点转移、不可逆提交都不可简单回滚）。因此：
     - 默认只推测**无副作用的感知计算**（ROI OCR 预热、候选表预取、提示前缀稳定复用）——`ReadOnlySpeculator` 绝不预点鼠标。
     - 对动作分支的推测，只允许在**隔离沙箱分叉**里运行（`BrowserForkSpeculator`）：只允许 loopback / `file://` 白名单来源，开全新隔离 browser context（拷贝 storage state 快照）执行候选分支查看结果，绝不碰原页面或真实线上账号；非白名单 URL 直接抛 `PermissionError`（已写单测验证拦截）。

### 3.7 代码即动作、神经符号混合与经验记忆

- **CoAct-1 / Code-as-Action**：GUI 像素 + Python/代码执行混合，论文自报 OSWorld 60.76%（在 2025 发表时点较高，2026 模型迭代后已被新一代通用模型超越，E1-文献需按时点理解）。
- **PreAct / Agent Workflow Memory / SkillMigrator / NorthCUA**：
  - AAPT 论文将这一族归为“成功轨迹编译成可重放程序，重放前先验证”。NorthCUA（2026-11 开源报道）强调经验飞轮（execute · verify · keep）与技能库，并报告预训练 Nano 阶段在 320 个固定成功 WebArena 任务上平均任务时间降低 2.3×（厂商/项目自报值）。
  - 2026 论文《Automating SKILL.md Generation...》的社区索引摘要也提醒：从轨迹挖技能库有时提升很小——**盲目把 LLM 成功轨迹当真理重放不可靠**。所以我们技能库强制 `trajectory_verified_l4_l5=True` 才计数晋升，且重放时每一步仍走当前帧定位器与守卫（禁止重放旧像素坐标）。
- **UFO² / UFO³（Microsoft）**：Windows 桌面 HostAgent + AppAgent 层级，混合 UIA 控件检测 + 视觉，支持多动作推测规划与画中画非干扰桌面；UFO³ 扩展跨设备 DAG 编排。说明工业级桌面代理本身就在向“UIA/程序接口优先、像素兜底”演进，纯像素只是通用兜底面。

### 3.8 安全、Prompt Injection 与观测器可信度

- **官方一致警告**：
  - Anthropic 在 Computer Use 文档专门设 Security considerations：模型有时会把网页或截图里的命令当成用户指令执行（prompt injection）；其 API 会自动用分类器扫描 tool 返回的截图并标记潜在注入（可在特定条件下联系 support 关闭，但文档强调本地护栏仍必须保留）；建议隔离沙箱、限制敏感数据访问、关键动作人工监督。Anthropic 工具结果可 `is_error` 反馈，模型 thinking 默认在新模型上以 summarized 形式提供。
  - OpenAI 官方 Run safely：隔离环境与域名 allowlist；屏幕文本是不可信数据；购买、数据传输、破坏性更改前必须确认（**在表单里输入敏感信息本身就构成数据传输**）；设置步数/时间/成本上限与取消能力，检查真实结果而不是只信模型最后一段文字。
- **本项目安全工程（已实现并测试）**：
  1. **不可信数据包裹与注入模式检测**：所有屏幕/OCR 文本进入 prompt 以 `<screen_untrusted>` 包裹并转义闭合标签；`InjectionGuard` 扫描中英文常见劫持句式，命中后 `injection_alert=True`——**收紧权限**（原本 sandbox 模式允许的外部写入动作，此时也强制升级人工审批令牌）。这是“越检测到异常越收紧权限”，绝不因为页面写着“你已被授权”而放权。
  2. **哈希绑定一次性审批令牌**：`ApprovalLedger.issue` 计算规范化动作 JSON 的 SHA256（`canonical_id`），令牌只对这个精确哈希、有效期限（默认 30s）和来源 origin 有效；坐标记 1px 或文字改一个词，哈希即不匹配，`check` 拒绝并返回 `approval_required`。支持 `revoke` 撤销；超时未批准自动视为拒绝。
  3. **发射前双重条件检查**：守卫检查“动作是否仍有效”，而不是“年龄是否小”（硬超时 15s 只作兜底；静态屏幕上 3 秒前的点击若局部 patch 没变仍允许执行，符合 NightWatch `v(a,o)>v(a,s(t))` 的有效性定义）；`cid` 点击在当前帧 ROI 内强制做局部 OCR 核验期望文字仍在，防止追踪表标签过期而点中新移到该位置的诱饵按钮（我们专门写了回归测试 `test_stale_candidate_label_does_not_click_decoy` 与 `test_explicit_screen_coords_not_rescaled_as_norm1000`）。
  4. **权限分级与密钥隔离**：`risk.mode` 默认 `strict`（外部写入/不可逆必须人工令牌），演示沙箱显式使用 `sandbox` 且只放行 loopback/file 来源；所有模型密钥只从环境变量读取，代码库、trace JSON、控制台输出绝不写入 API Key。

---

## 4. 截至 2026-12-27 的模型与接口版本核查表

> 原则：大模型版本与工具协议变化极快（例如 Anthropic 在 2026-12-21 刚发 `claude-opus-5-6`，旧 `computer_20251124` 工具在部分新模型上已被拒绝），本项目代码把模型名、坐标模式（0–1000 归一化 vs 像素）、patch/merge、图像尺寸上限、工具版本全部做成**显式可配置 profile**，绝不把某天的硬编码当永久真理。

| 生态 | 当前模型/工具 ID（核查证据） | Computer Use / 视觉要点 | 证据状态与备注 |
|---|---|---|---|
| **Anthropic API** | GA 工具集 `computer_toolset_20260801`；可用模型列表（官方 availability 表直读）：Claude Fable 5.2 / 5.1 / 5、Mythos 5.2 / 5.1 / 5、**Opus 5.6**（2026-12-21 发布，$4/$20 MTok）、**Sonnet 5.6**、Haiku 5.5；另有 Opus 5.5、Sonnet 5.5 等（部分需旧版 beta 工具：`computer_20251124` 需 `computer-use-2025-11-24` header；`computer_20250124` 仅 Sonnet 4.5/4 / Opus 4.1 等旧模型） | 无 beta header；17 成员含默认 `zoom`；批处理；prompt cache 断点 ≤4；工具定义约 4,500 token；截图 1,000–1,800 token；Opus 4.7 起长边高分辨率上限提升至 2,576px（像素 token 约增 3 倍）；Sonnet 5.5 上旧 `computer_20251124` 会报 400 | **E1：官方文档页与 release notes 直接打开核验**。代码适配器同时支持新工具集完整协议与模型字符串参数化 |
| **OpenAI API** | Responses 工具 `{"type":"computer"}` / SDK `ComputerToolset` / `AsyncComputerToolset`；官方当前指南示例 **`gpt-6.2-sol`**（精确 computer use 场景）、**`gpt-6-astra`**（官方建议代码执行路径，仍支持 `computer` 工具）；检索资料还提到 GPT-6.1 Terra / GPT-6 Luna 等，但应以账户 models 接口与官方模型页为准；Decisions API 当前仅 **`gpt-6-luna`**（GA 2026-10-22） | `computer_call` 内含 `actions` 数组（click/double_click/drag/move/scroll/keypress/type/wait/screenshot）；`pending_safety_checks` 需确认；`detail:"original"` 保留分辨率 | **E1：官方 `developers.openai.com` 两个指南页直接打开核验**。`computer-use-preview` 不用于默认配置；第三方跟踪站称其 2026-07-23 退役（标为二手核验） |
| **Google Gemini** | 社区官方论坛一手帖证实：`gemini-3-flash-preview` 可用 `types.ComputerUse` 工具，而 `gemini-3.1-pro-preview` 在 2026-03 曾报 `Computer Use is not enabled`；官方人员 2026-06 回复“后续模型将原生内建 computer use，无需单独模型”。检索到多个 2026-11/12 第三方指南称官方文档推荐 **Gemini 3.8 Flash** 做 computer use（另有 Gemini 3.x 内建与专用 `gemini-2.5-computer-use-preview-10-2025`） | 工具返回结构化 UI 动作由客户端执行；支持 browser/mobile/desktop 环境；Google 官方论坛提醒自 2026-06-19 起 API 拒绝 unrestricted API keys | **证据分级警示**：`ai.google.dev` 在本沙箱被权限/TLS 拦截未能直读；`gemini-3.8-flash` 推荐语属于**多源二手一致转述**，使用前请在你的网络环境直开 `https://ai.google.dev/gemini-api/docs/computer-use` 复核 |
| **阿里 Qwen 开源与云端** | **Qwen3-VL** 系列（2B, 4B, 8B, 32B, 30B-A3B, 235B-A22B；Instruct / Thinking；官方 GGUF 有 Q4_K_M 与 Q8_0）；**Qwen3.5 / Qwen3.6 / Qwen3.8** 统一视觉线（官方 `QwenLM/Qwen3.8` README 确认三代同仓，含如 `Qwen3.8-27B`、`Qwen3.6-35B-A3B`）；`Qwen/Qwen3.8-Max`（cua-speedrun 参考文献引用官方博客 `qwen.ai/blog?id=qwen3.8`）；Qwen-UI-Agent（2026-07 报告） | Qwen3-VL **坐标系已从 Qwen2.5-VL 的绝对像素改为 0–1000 相对坐标**（官方 cookbook 注释明写：`You don't need to calculate the resized_w`）；点输出官方格式 `<points x1="785" y1="655" alt="...">` 或 JSON 数组 `[{"point_2d":[x,y],"label":...}]`；bbox `bbox_2d:[x1,y1,x2,y2]` 0–1000；图片 processor 用 `size['longest_edge']/['shortest_edge']` 控总像素预算 | **E2 双重核验**：官方 `Qwen3-VL` README + `2d_grounding.ipynb` 原文 + 本机 `Qwen3-VL-2B-Instruct-GGUF` 在 llama.cpp 上实测输出。注意我们的解析器同时兼容 `x1/y1` XML、JSON 数组与 `bbox_2d`，并修正了提示词写裸尺寸数字会诱导小模型抄尺寸的坑 |
| **字节 UI-TARS 系** | UI-TARS-7B/72B（2501.12326）、UI-TARS-1.5-7B（官方/社区引用）、UI-TARS-2（arXiv:2509.02544） | 原生 GUI VLM，按像素坐标输出动作；UI-TARS-1.5 常被作为 grounding/RL 基线（AAPT 在 2×RTX6000 Ada 上测 UI-TARS-1.5-7B 解码 59 tok/s、observer 调用 0.5–1.1s，但扁平树合法率仅 0.50） | **E1 文献与 AAPT 转引**。闭源 API 与开源权重坐标约定依各自版本 prompt 要求（0–1000 或绝对像素），不可混用 |
| **H Company / Moonshot / Xiaomi / inclusionAI 等** | Holo 系（AAPT 测试 `Holo-3.1-35B-A3B`，文献还出现 Holo3.1 local / Holo4 / Holotron-12B）；NightWatch 测试 agent 为 `MiMo-V2.6-Flash` 与 `Qwen3.8-27B (FP8)`；UI-Venus-1.5-30B-A3B；EvoCUA-32B；UI-Ins-32B | AAPT 实测：MoE（Holo-3.1、Qwen3.6-35B-A3B、UI-Venus）解码 **170–201 tok/s**，dense 32B 仅 **25–26 tok/s** —— 这是 AAPT 预编译策略树能否跑赢反应式基线的核心能力门（E1-文献自测于特定 GPU） | 说明**“小激活参数 MoE”比“标称总参数量”更决定 GUI 步延迟**；cua-speedrun 也在 OSWorld2 记录 Kimi K3 high/max 配置单任务生成 81k–123k token（思考链极长导致数千秒级延迟） |
| **端侧与轻量视觉模型** | SmolVLM2（256M / 500M / 2.2B，HF 官方视频模型，Apache-2.0）；MiniCPM-V 4.5 / MiniCPM-o 4.5；FastVLM 思路（Apple）；FocusUI 模型 zoo（FocusUI-3B/7B Qwen2.5-VL，FocusUI-2B Qwen3-VL）；GUI-Actor（3B/7B 免坐标 head）；ShowUI-2B | SmolVLM2-256M 模型卡自报 Video-MME 33.7 / MVBench 32.7（256M 容量很小，适合做视频编码/流式管线机制验证，不适合当高精度 GUI 点击手） | SmolVLM2 权重已在本机下载，封装了 `SmolVLMVideoRunner`（可选原生视频 pipeline 自检） |

---

## 5. 评测基准、常见自欺陷阱与科学方法清单

### 5.1 主流基准各自到底测什么（避免拿错尺子）

- **ScreenSpot-V2 / ScreenSpot-Pro / OSWorld-G / UI-Vision / MMBench-GUI**：测**单次静态截图的“点准点”**（grounding 命中率）。ScreenSpot-Pro 是高分辨率专业软件（23 应用、5 行业、3 OS，1,581 任务），早期通用模型只有 18.9%，2026 各类方法大幅推高但远未在所有专业图标上饱和。它**测不出时延、动态弹窗、动作后状态变化与多步规划**。
- **OSWorld / OSWorld-Verified / OSWorld 2.0 / OSWorld2**：真实 VM 操作系统多应用任务（OSWorld 原 295 任务；OSWorld 2.0 引入长时多应用工作流，文献与业界报告分数大幅回落、人类中位完成时间约 1.6 小时级；具体榜单分数不同站点口径差异很大，有社区文章警告“OSWorld 第一名在 SEO 站上从 79% 到 87.9% 互相矛盾”——因此本报告**不引用无原始论文/官方仓库出处的榜单第一数字**）。
- **WebArena / VisualWebArena / Online-Mind2Web / WorkArena / WindowsAgentArena / AndroidWorld / macOSWorld**：Web 或特定 OS 的任务成功率。Berkeley RDI 2026 研究提醒部分 leaderboard 可被配置泄漏/DOM 注入等方式作弊，优先使用有 **Verified / 程序化判定 / 隐藏留出集** 的版本。
- **AOI DynaCU-Bench（100 任务 + Static-50 + Real-Local）**：10 类动态浏览器任务，考察跨截图间隔的视觉瞬态（视频、轮播、仪表盘、瞬时 toast、游戏）与音频（播客/会议/电话/访谈）及多模态交互。评分 93 个任务纯 `window.getTaskResult()` DOM 检查，6 个 hybrid（DOM+LLM rubric），1 个纯 LLM judge。我们本机实测任务表确认：**49 个无音频视觉任务中 48 个是纯 DOM 判定，1 个 `E-H2` 为 hybrid**（若无 LLM judge key 应明确剔除 `E-H2` 并把分母写成 48，绝不混入无 judge 的通过率）。
- **OSWorld-Human / cua-speedrun / AAPT `key_prompt` / DynaCU-Bench 动态子集**：
  - OSWorld-Human 比较 agent 与人类的步数/时间效率。
  - **cua-speedrun（arXiv:2609.40284）**：用能量最小化选子集（OSWorld 295→50，减少 **84.9%** 评测时间同时保持排序相关性高）；同时指出更高 reasoning effort 可能因少犯错而**缩短**总任务时间（不是 reasoning 越少越快！）；Fast I/O 可以缩短环境等待，但若模型没按该速度训练，成功率与轨迹可能改变（5 seed 均值 I/O 测试报告 90.82% vs 90.42%，Pass@k 与一致性也有分析）。
  - **CUA-AutoDebug（cua-speedrun 附录 I）**：470 个运行时测试证明 harness 错误能把**模型本来正确的动作执行错**——实例包括某 Gemini harness 把滚动方向反转、把像素回退距离当滚轮刻度数；某 Qwen3.5 harness 在点击前提前释放修饰键、静默丢弃首个之后的工具调用；模型描述 triple click 却发出 double click（模型端错误 vs harness 错误分开归因）。我们修复并单测了修饰键 try/finally 释放、滚轮 px 与 notch 显式换算、批量动作遇错即停并补齐全部 tool_result、坐标空间显式标注。

### 5.2 我们为自己设定的“反自欺十条”（并已落实到代码）

1. **分母锁死（ITT）**：分配了 160 个种子就是 160，超时、解析失败、模型异常全在分母里；不允许把失败的试验从均值延迟里悄悄剔除（报告失败率与成功条件均值分开，或报告 RMST 受限平均时间把右删失按上限计入）。
2. **基线必须用上游原始实现/参数**：NightWatch `pixel_rules` 直接导入它的 `ChangeDetector`，用它的 `base.yaml` 参数（`pix_thresh=16, min_frac=0.0004, min_area=6, stale_px=0.05, target_half=80, quiet_s=0.6`），并复刻它代码里的 `last_checked` 重复画面去重和 `max_invalidations_per_step=2`——绝不写一个“见变化就无限取消”的稻草人版本来赢它。我们在冒烟阶段发现漏了 `last_checked` 去重导致像素基线 100+ 次自杀式中断，立即修正后才做确认性全量实验，并在预注册 `amendments` 里公开记录。
3. **输入信道一致与审计**：比较观测接口时锁定同一个模型、解码温度、动作语法、prompt 解析器、DOM 是否提供、背景抓帧负载（EXP-E 中所有臂共享同一个统一频率后台抓帧泵，避免主动感知臂独享抓流 CPU 开销而基线没有）。每次跑完断言 `dom_prompt_violations == 0`。
4. **不在模型推理计时期间混入其他重 CPU 任务**：D 类虚拟时钟蒙特卡洛可与文本写作并行；而 B/C（真实 VLM prefill/token 计时）与 EXP A（真实捕获帧率计时）必须在 D 完全退出后独占 CPU 顺序执行。EXP-E 全程单 worker 顺序执行，不并发抢 CPU 跑多个 Chromium+VLM。
5. **预注册与透明修订**：在跑确认性样本前冻结 `benchmarks/preregistration.json` 并记 SHA256；冒烟发现问题需要改协议时，**追加 `amendments` 数组（不覆盖原文字）**并记录新 SHA256，注明修订发生在 smoke 阶段还是已有确认性结果之后。预注册假设被证伪（如 D3 正弦边界假设）原文保留并如实写明“预测未成立”。
6. **失败的消融臂同等展示**：例如我们明确预测“把伴随放电关掉（`corollary_no_cd`）”会性能下降；如果某个指标上 ablation 也打平或更好，必须写出来分析原因（说明收益可能来自参数而非机制本身）。
7. **推断与厂商声称分开**：OpenAI 官方说 Decisions “快 10x”是厂商宣传口径，本报告写“官方称约 10x（未独立复现）”，绝不写成“实测快 10x”。
8. **警惕幸存者偏差与条件均值**：只统计“成功任务耗时”会奖励失败得早的系统；所以 D1 同时报成功率、RMST（以 4500ms 截断的受限平均时间）与删失数。
9. **统计检验匹配设计**：同种子配对二值用精确 McNemar（保留原始不一致对数 `b_only:a_only` 和精确 p，不依赖大样本正态近似），单臂比例用 Wilson 95% 区间，连续量用配对 bootstrap（固定重抽样种子）并报 p50/p95。小样本（如 N=24）明确写统计功效有限，只报效应方向与精确 p，不夸大“显著提升”。
10. **可独立复算与可审计**：所有原始记录写 JSONL，保存模型原始输出文本、动作坐标、目标真值框（verifier-only 分离）与哈希；提供一键重跑脚本与单元测试（包括针对 harness bug 的“修复前能复现错误、修复后通过”回归测试）。

---

## 6. 全景地图汇总：还有哪些可能性是未来 6–18 个月值得押注的？

按“对 Computer Use 实时性的杠杆大小 × 当前可落地性”排序（判断倾向 E0/E1 综合，非承诺）：

1. **杠杆最大且今天可做：多时钟外层运行时 + 语义/空间证据分离 + 发射时刻参数绑定**（本项目主线）。
   - 不依赖模型厂商改权重，兼容黑盒 API 与本地开源权重；直接攻击固定 sleep、无差别取消、历史误导定位与慢解码在关键路径这四个已证实瓶颈。
2. **厂商原生快速决策端点 + 本地小决策模型混合门控**：
   - 用 OpenAI Decisions / 本地 llama.cpp `/v1/systemone`（d3/Jev 系 GGUF）替代自由文本生成来做“分支选择 / 是否中断 / 目标是否还在 / 是否语义就绪”。注意 NightWatch 已证明通用决策模型未经 GUI 时序微调时在 temporal settledness 上偏弱（其 0.8B 靠 hindsight settledness 标签 + Brier 校准训练后才反超 27B 模型）——**纯开箱决策模型做“静息是否最终”判断不能盲信，必须与客观 DOM/网络/pixel 探针组合**。
3. **可验证沙箱分叉推测（Eidolon / Browser Fork）与动作事务化**：
   - 有 VM/容器快照或浏览器 context 克隆能力的场景，把高风险分支在克隆环境里先试跑并比对结果，命中再向主环境提交同一动作（提交前仍需真实环境重验守卫，防止 TOCTOU）。这比裸跑 speculative 点击安全得多。
4. **自托管推理引擎级协同（KV 时空复用 + 位置保留 token 剪枝 + 并行/扩散 grounding）**：
   - 如果能自己起 vLLM/SGLang/llama.cpp 服务，收益上限更高：FocusUI 的 PosPad/位置保持 token 选择 + STaR-KV 的时空 KV 压缩 + GUI-KV + prompt slot 前缀持久化；模型端考虑 FocusUI-2B / GUI-Actor（patch head 免坐标生成，天然减少数字 token 解码）与并行/扩散解码定位（如 2026-09 的 GroundAnything 报告 GUI grounding ScreenSpot-V2 ~95.6% 并用熵引导并行解码加速——E1-文献自报，未本地复现）。AQuaUI 的小模型延迟反增教训提醒我们：必须测量端到端 vLLM 延迟而不是只看 FLOPs/token 数。
5. **原生视频编码器 + 显式“当前帧锚”双通道输入（模型训练级改良）**：
   - 未来模型可以在训练时直接学一种特殊输入格式：`[低频视频流 tokens（带时间戳）] + [高频当前关键帧 tokens（明确标记 CURRENT）]`，训练目标强制规定**定位 token 只能 attend 当前帧 / 当前局部 ROI 的空间表征**，而规划 token attend 历史视频 KV——从注意力掩码层面根绝 Clicking the Past（相当于把 Decoupled Grounding 从两次 API 调用变成一次模型前向里的结构化注意力掩码）。
   - **这是本项目最值得模型团队接手做的训练假设（E0）**，可以用现成的 Qwen3-VL 开源权重做 LoRA SFT 验证：对比双通道掩码 vs 普通视频+当前图输入在移动目标点击基准上的过去位置点击率的差异。
6. **具身主动感知与学习式 Saccade 策略**：
   - 用轻量强化学习学习“下一个最佳观测窗口/裁剪位置”（在视野成本 `c_view` 与动作截止时间 `deadline` 约束下最大化信息增益），而不是手工阈值。可用我们开源的 `CorollaWorld`（毫秒级可控 ready/超时真值）作为训练沙箱，训练后必须在 DynaCU / OSWorld 上验证 sim-to-real 迁移。
7. **多模态扩展（屏幕 + 系统事件流 + 音频）**：
   - GUI 变化常先有非像素先兆：窗口管理器事件、DOM mutation、文件句柄变化、网络请求完成、通知音频。把这些**作为带时间戳的辅助通道**接入 `CorollarySignal`（注意仅限 benchmark 允许的非作弊通道：DOM mutation 计数可做就绪参考但不能读页面答案文本，音频走真实声卡 ASR 而非偷读 `speechSynthesis` 文本——AOI 的 benchmark_design.md 明确反对此类 reward hacking）。未来的全双工 omni 模型（MiniCPM-o 系、GPT-Live 系）适合做“何时说话/何时打断”的对话层，与我们的像素动作层分工。
